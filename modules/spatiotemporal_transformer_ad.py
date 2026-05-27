"""Spatio-temporal parallel Transformer for multivariate anomaly detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .anomaly_transformer import (
    AnomalyAttention,
    AnomalyTransformerConfig,
    AttentionLayer,
    DataEmbedding,
    Encoder,
    EncoderLayer,
)
from .swat_kg import make_signal_node_id


def _parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _row_normalize(matrix: torch.Tensor) -> torch.Tensor:
    denom = matrix.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return matrix / denom


def load_spatial_prior_from_kg(
    kg_dir: str | Path,
    signal_names: list[str],
    signal_stages: list[str | None] | None = None,
    signal_families: list[str] | None = None,
    edge_classes: str = "explicit,causal",
    directed: bool = False,
    weight_mode: str = "confidence",
    semantic_stage_bonus: float = 0.15,
    semantic_family_bonus: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int], dict]:
    kg_dir = Path(kg_dir)
    edge_path = kg_dir / "edges_all.csv"
    if not edge_path.exists():
        raise FileNotFoundError(f"Missing KG edge export: {edge_path}")

    edges = pd.read_csv(edge_path)
    keep_edge_classes = set(_parse_csv_list(edge_classes))
    node_ids = [make_signal_node_id(name) for name in signal_names]
    node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
    num_nodes = len(node_ids)
    prior_scores = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    dominant_scores = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    relation_vocab: dict[str, int] = {"<none>": 0, "<self>": 1}
    relation_ids = torch.zeros((num_nodes, num_nodes), dtype=torch.long)
    relation_counts: dict[str, int] = {}
    kept_edges = 0

    relation_scale = {
        "physical_flow": 1.0,
        "control_logic": 0.95,
        "feedback_signal": 0.9,
        "causal_lag": 0.85,
        "belongs_to_stage": 0.7,
        "stage_sequence": 0.7,
    }

    for row in edges.itertuples(index=False):
        edge_class = getattr(row, "edge_class")
        if keep_edge_classes and edge_class not in keep_edge_classes:
            continue

        src_id = getattr(row, "src_id")
        dst_id = getattr(row, "dst_id")
        if src_id not in node_to_idx or dst_id not in node_to_idx:
            continue

        src_idx = node_to_idx[src_id]
        dst_idx = node_to_idx[dst_id]
        relation_type = str(getattr(row, "relation_type", ""))
        lag = int(getattr(row, "lag", 0) or 0)

        if weight_mode == "binary":
            base_value = 1.0
        elif weight_mode == "confidence":
            raw = getattr(row, "confidence", 1.0)
            base_value = float(raw) if pd.notna(raw) else 1.0
        elif weight_mode == "weight":
            raw = getattr(row, "weight", 1.0)
            base_value = abs(float(raw)) if pd.notna(raw) else 1.0
        else:
            raise ValueError(f"Unsupported weight_mode={weight_mode!r}.")

        lag_scale = 1.0 / (1.0 + max(abs(lag), 0))
        score = float(base_value) * float(relation_scale.get(relation_type, 0.8)) * float(lag_scale)
        prior_scores[src_idx, dst_idx] = max(float(prior_scores[src_idx, dst_idx]), score)
        if relation_type not in relation_vocab:
            relation_vocab[relation_type] = len(relation_vocab)
        relation_id = relation_vocab[relation_type]
        if score >= float(dominant_scores[src_idx, dst_idx]):
            dominant_scores[src_idx, dst_idx] = float(score)
            relation_ids[src_idx, dst_idx] = int(relation_id)
        if not directed:
            prior_scores[dst_idx, src_idx] = max(float(prior_scores[dst_idx, src_idx]), score)
            if score >= float(dominant_scores[dst_idx, src_idx]):
                dominant_scores[dst_idx, src_idx] = float(score)
                relation_ids[dst_idx, src_idx] = int(relation_id)

        relation_counts[relation_type] = relation_counts.get(relation_type, 0) + 1
        kept_edges += 1

    if signal_stages is not None:
        for i, src_stage in enumerate(signal_stages):
            if not src_stage:
                continue
            for j, dst_stage in enumerate(signal_stages):
                if i == j or not dst_stage:
                    continue
                if src_stage == dst_stage and prior_scores[i, j] > 0:
                    prior_scores[i, j] = prior_scores[i, j] + float(semantic_stage_bonus)

    if signal_families is not None:
        for i, src_family in enumerate(signal_families):
            if not src_family or src_family == "other":
                continue
            for j, dst_family in enumerate(signal_families):
                if i == j or not dst_family:
                    continue
                if src_family == dst_family and prior_scores[i, j] > 0:
                    prior_scores[i, j] = prior_scores[i, j] + float(semantic_family_bonus)

    prior_scores.fill_diagonal_(1.0)
    relation_ids.fill_diagonal_(relation_vocab["<self>"])
    adjacency_mask = prior_scores > 0
    prior = _row_normalize(prior_scores)
    summary = {
        "num_nodes": int(num_nodes),
        "num_nonzero_entries": int(adjacency_mask.sum().item()),
        "num_loaded_edges": int(kept_edges),
        "edge_classes": sorted(keep_edge_classes),
        "directed": bool(directed),
        "weight_mode": weight_mode,
        "relation_counts": relation_counts,
        "relation_vocab": relation_vocab,
    }
    return adjacency_mask, prior, relation_ids, relation_vocab, summary


@dataclass
class SpatioTemporalTransformerADConfig:
    anomaly_cfg: AnomalyTransformerConfig
    spatial_heads: int = 4
    spatial_layers: int = 2
    spatial_ff: int = 512
    spatial_dropout: float = 0.0
    interaction_mode: str = "none"
    interaction_heads: int = 0
    interaction_dropout: float = 0.0
    branch_fusion_mode: str = "gate"
    dynamic_prior_mix: float = 0.0
    dynamic_gate_init: float = -2.0
    relation_vocab_size: int = 8
    node_type_vocab_size: int = 8
    node_stage_vocab_size: int = 8
    node_family_vocab_size: int = 16


class TemporalAnomalyBranch(nn.Module):
    def __init__(self, cfg: AnomalyTransformerConfig):
        super().__init__()
        self.embedding = DataEmbedding(cfg.enc_in, cfg.d_model, cfg.dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        AnomalyAttention(
                            cfg.win_size,
                            mask_flag=bool(cfg.temporal_causal_mask),
                            attention_dropout=cfg.dropout,
                            output_attention=True,
                            use_periodic_prior=bool(cfg.use_periodic_prior),
                            periodic_mix=float(cfg.periodic_mix),
                            periodic_period=int(cfg.periodic_period),
                            periodic_lengthscale=float(cfg.periodic_lengthscale),
                        ),
                        cfg.d_model,
                        cfg.n_heads,
                    ),
                    cfg.d_model,
                    cfg.d_ff,
                    dropout=cfg.dropout,
                    activation=cfg.activation,
                )
                for _ in range(cfg.e_layers)
            ],
            norm_layer=nn.LayerNorm(cfg.d_model),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        h = self.embedding(x)
        h, series_list, prior_list, _ = self.encoder(h)
        return h, series_list, prior_list


class SpatioTemporalInteractionBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.temporal_to_spatial = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.spatial_to_temporal = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.temporal_norm1 = nn.LayerNorm(d_model)
        self.temporal_norm2 = nn.LayerNorm(d_model)
        self.spatial_norm1 = nn.LayerNorm(d_model)
        self.spatial_norm2 = nn.LayerNorm(d_model)
        self.temporal_ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.spatial_ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, temporal_hidden: torch.Tensor, spatial_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        temporal_cross, _ = self.temporal_to_spatial(
            query=temporal_hidden,
            key=spatial_hidden,
            value=spatial_hidden,
            need_weights=False,
        )
        temporal_hidden = self.temporal_norm1(temporal_hidden + temporal_cross)
        temporal_hidden = self.temporal_norm2(temporal_hidden + self.temporal_ffn(temporal_hidden))

        spatial_cross, _ = self.spatial_to_temporal(
            query=spatial_hidden,
            key=temporal_hidden,
            value=temporal_hidden,
            need_weights=False,
        )
        spatial_hidden = self.spatial_norm1(spatial_hidden + spatial_cross)
        spatial_hidden = self.spatial_norm2(spatial_hidden + self.spatial_ffn(spatial_hidden))
        return temporal_hidden, spatial_hidden


class SpatialGraphAnomalyLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float,
        relation_vocab_size: int,
        dynamic_prior_mix: float = 0.0,
        dynamic_gate_init: float = -2.0,
        relation_group_ids: dict[str, int] | None = None,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by spatial_heads.")
        self.num_heads = int(num_heads)
        self.head_dim = d_model // num_heads
        self.dynamic_prior_mix = float(dynamic_prior_mix)
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.sigma_proj = nn.Linear(d_model, num_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.relation_bias = nn.Embedding(relation_vocab_size, num_heads)
        self.dynamic_query_proj = nn.Linear(d_model, d_model)
        self.dynamic_key_proj = nn.Linear(d_model, d_model)
        self.dynamic_gate_logit = nn.Parameter(torch.tensor(float(dynamic_gate_init), dtype=torch.float32))
        self.relation_group_names = tuple(sorted((relation_group_ids or {}).keys()))
        relation_group_ids = relation_group_ids or {}
        self.relation_group_ids = {key: int(value) for key, value in relation_group_ids.items()}
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.relation_bias.weight)

    def forward(
        self,
        x: torch.Tensor,
        adjacency_mask: torch.Tensor,
        spatial_prior: torch.Tensor,
        relation_ids: torch.Tensor,
        return_relation_maps: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        batch_size, seq_len, num_nodes, d_model = x.shape
        merged = batch_size * seq_len

        residual = x.reshape(merged, num_nodes, d_model)
        q = self.query_proj(residual).reshape(merged, num_nodes, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.key_proj(residual).reshape(merged, num_nodes, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.value_proj(residual).reshape(merged, num_nodes, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        scores = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(float(self.head_dim))
        relation_bias = self.relation_bias(relation_ids).permute(2, 0, 1).unsqueeze(0)
        scores = scores + relation_bias
        mask = adjacency_mask.unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        series = self.dropout(torch.softmax(scores, dim=-1))

        sigma = self.sigma_proj(residual).reshape(merged, num_nodes, self.num_heads).permute(0, 2, 1)
        sigma = torch.sigmoid(sigma * 5.0) + 1e-5
        sigma = torch.pow(torch.tensor(3.0, device=sigma.device, dtype=sigma.dtype), sigma) - 1.0

        static_prior = spatial_prior.unsqueeze(0).expand(merged, -1, -1)
        dynamic_deviation_map = torch.zeros((batch_size, seq_len), dtype=residual.dtype, device=residual.device)
        fused_prior = static_prior
        if self.dynamic_prior_mix > 0.0:
            dyn_q = F.normalize(self.dynamic_query_proj(residual), dim=-1)
            dyn_k = F.normalize(self.dynamic_key_proj(residual), dim=-1)
            dynamic_scores = torch.einsum("bid,bjd->bij", dyn_q, dyn_k)
            dynamic_scores = dynamic_scores.masked_fill(~adjacency_mask.unsqueeze(0), torch.finfo(dynamic_scores.dtype).min)
            dynamic_prior = torch.softmax(dynamic_scores, dim=-1)

            alpha = torch.sigmoid(self.dynamic_gate_logit) * self.dynamic_prior_mix
            fused_prior = (1.0 - alpha) * static_prior + alpha * dynamic_prior
            fused_prior = fused_prior * adjacency_mask.unsqueeze(0).to(fused_prior.dtype)
            fused_prior = fused_prior / fused_prior.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            deviation = torch.abs(dynamic_prior - static_prior) * adjacency_mask.unsqueeze(0).to(dynamic_prior.dtype)
            dynamic_deviation_map = deviation.mean(dim=-1).mean(dim=-1).reshape(batch_size, seq_len)

        base_prior = fused_prior.clamp_min(1e-8).log().unsqueeze(1)
        prior_logits = base_prior * sigma.unsqueeze(-1)
        prior_logits = prior_logits.masked_fill(~mask, torch.finfo(prior_logits.dtype).min)
        prior = torch.softmax(prior_logits, dim=-1)

        out = torch.einsum("bhij,bhjd->bhid", series, v)
        out = out.permute(0, 2, 1, 3).reshape(merged, num_nodes, d_model)
        out = self.out_proj(out)
        out = F.gelu(out)
        out = self.dropout(out)

        y = self.norm1(residual + out)
        y = self.norm2(y + self.ffn(y))

        series_map = self._association_map(series, prior.detach()).reshape(batch_size, seq_len)
        prior_map = self._association_map(prior, series.detach()).reshape(batch_size, seq_len)
        if return_relation_maps:
            relation_series_maps, relation_prior_maps = self._relationwise_association_maps(
                series,
                prior,
                relation_ids=relation_ids,
                batch_size=batch_size,
                seq_len=seq_len,
            )
        else:
            relation_series_maps, relation_prior_maps = self._relationwise_association_losses(
                series,
                prior,
                relation_ids=relation_ids,
            )
        return (
            y.reshape(batch_size, seq_len, num_nodes, d_model),
            series_map,
            prior_map,
            dynamic_deviation_map,
            relation_series_maps,
            relation_prior_maps,
        )

    @staticmethod
    def _association_map(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        res = p * (torch.log(p + 1e-4) - torch.log(q + 1e-4))
        return torch.sum(res, dim=-1).mean(dim=1).mean(dim=-1)

    @staticmethod
    def _association_scalar(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        res = p * (torch.log(p + 1e-4) - torch.log(q + 1e-4))
        return torch.sum(res, dim=-1).mean(dim=1).mean(dim=-1).mean()

    def _relationwise_association_maps(
        self,
        series: torch.Tensor,
        prior: torch.Tensor,
        relation_ids: torch.Tensor,
        batch_size: int,
        seq_len: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        relation_series_maps: dict[str, torch.Tensor] = {}
        relation_prior_maps: dict[str, torch.Tensor] = {}
        if not self.relation_group_ids:
            return relation_series_maps, relation_prior_maps

        for name in self.relation_group_names:
            relation_id = self.relation_group_ids[name]
            rel_mask = (relation_ids == int(relation_id)).unsqueeze(0).unsqueeze(0)
            series_masked = series * rel_mask.to(series.dtype)
            prior_masked = prior * rel_mask.to(prior.dtype)
            series_norm = series_masked / series_masked.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            prior_norm = prior_masked / prior_masked.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            relation_series_maps[name] = self._association_map(series_norm, prior_norm.detach()).reshape(batch_size, seq_len)
            relation_prior_maps[name] = self._association_map(prior_norm, series_norm.detach()).reshape(batch_size, seq_len)
        return relation_series_maps, relation_prior_maps

    def _relationwise_association_losses(
        self,
        series: torch.Tensor,
        prior: torch.Tensor,
        relation_ids: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        relation_series_losses: dict[str, torch.Tensor] = {}
        relation_prior_losses: dict[str, torch.Tensor] = {}
        if not self.relation_group_ids:
            return relation_series_losses, relation_prior_losses

        for name in self.relation_group_names:
            relation_id = self.relation_group_ids[name]
            rel_mask_2d = relation_ids == int(relation_id)
            valid_rows = rel_mask_2d.any(dim=-1)
            if not torch.any(valid_rows):
                zero = torch.tensor(0.0, device=series.device, dtype=series.dtype)
                relation_series_losses[name] = zero
                relation_prior_losses[name] = zero
                continue

            rel_mask = rel_mask_2d[valid_rows, :].unsqueeze(0).unsqueeze(0)
            series_sub = series[:, :, valid_rows, :]
            prior_sub = prior[:, :, valid_rows, :]
            series_masked = series_sub * rel_mask.to(series_sub.dtype)
            prior_masked = prior_sub * rel_mask.to(prior_sub.dtype)
            series_norm = series_masked / series_masked.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            prior_norm = prior_masked / prior_masked.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            relation_series_losses[name] = self._association_scalar(series_norm, prior_norm.detach())
            relation_prior_losses[name] = self._association_scalar(prior_norm, series_norm.detach())
        return relation_series_losses, relation_prior_losses


class SpatialGraphAnomalyBranch(nn.Module):
    def __init__(
        self,
        cfg: SpatioTemporalTransformerADConfig,
        adjacency_mask: torch.Tensor,
        spatial_prior: torch.Tensor,
        relation_ids: torch.Tensor,
        relation_group_ids: dict[str, int] | None,
        node_type_ids: torch.Tensor,
        node_stage_ids: torch.Tensor,
        node_family_ids: torch.Tensor,
    ):
        super().__init__()
        d_model = cfg.anomaly_cfg.d_model
        self.input_proj = nn.Linear(1, d_model)
        self.time_embedding = nn.Embedding(cfg.anomaly_cfg.win_size, d_model)
        self.node_type_embedding = nn.Embedding(cfg.node_type_vocab_size, d_model)
        self.node_stage_embedding = nn.Embedding(cfg.node_stage_vocab_size, d_model)
        self.node_family_embedding = nn.Embedding(cfg.node_family_vocab_size, d_model)
        self.layers = nn.ModuleList(
            SpatialGraphAnomalyLayer(
                d_model=d_model,
                num_heads=cfg.spatial_heads,
                d_ff=cfg.spatial_ff,
                dropout=cfg.spatial_dropout,
                relation_vocab_size=cfg.relation_vocab_size,
                dynamic_prior_mix=cfg.dynamic_prior_mix,
                dynamic_gate_init=cfg.dynamic_gate_init,
                relation_group_ids=relation_group_ids,
            )
            for _ in range(max(cfg.spatial_layers, 1))
        )
        self.pool_proj = nn.Linear(d_model, 1)
        self.register_buffer("adjacency_mask", adjacency_mask.to(torch.bool), persistent=False)
        self.register_buffer("spatial_prior", spatial_prior.to(torch.float32), persistent=False)
        self.register_buffer("relation_ids", relation_ids.to(torch.long), persistent=False)
        self.register_buffer("node_type_ids", node_type_ids.to(torch.long), persistent=False)
        self.register_buffer("node_stage_ids", node_stage_ids.to(torch.long), persistent=False)
        self.register_buffer("node_family_ids", node_family_ids.to(torch.long), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        return_relation_maps: bool = True,
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[dict[str, torch.Tensor]],
        list[dict[str, torch.Tensor]],
    ]:
        h = self.input_proj(x.unsqueeze(-1))
        time_ids = torch.arange(x.shape[1], device=x.device)
        time_emb = self.time_embedding(time_ids).unsqueeze(0).unsqueeze(2)
        semantic = (
            self.node_type_embedding(self.node_type_ids).unsqueeze(0).unsqueeze(0)
            + self.node_stage_embedding(self.node_stage_ids).unsqueeze(0).unsqueeze(0)
            + self.node_family_embedding(self.node_family_ids).unsqueeze(0).unsqueeze(0)
        )
        h = h + time_emb + semantic

        series_maps: list[torch.Tensor] = []
        prior_maps: list[torch.Tensor] = []
        dynamic_dev_maps: list[torch.Tensor] = []
        relation_series_maps: list[dict[str, torch.Tensor]] = []
        relation_prior_maps: list[dict[str, torch.Tensor]] = []
        for layer in self.layers:
            h, series_map, prior_map, dynamic_dev_map, relation_series_map, relation_prior_map = layer(
                h,
                self.adjacency_mask,
                self.spatial_prior,
                self.relation_ids,
                return_relation_maps=return_relation_maps,
            )
            series_maps.append(series_map)
            prior_maps.append(prior_map)
            dynamic_dev_maps.append(dynamic_dev_map)
            relation_series_maps.append(relation_series_map)
            relation_prior_maps.append(relation_prior_map)

        pool_weight = torch.softmax(self.pool_proj(h).squeeze(-1), dim=-1)
        pooled = torch.sum(pool_weight.unsqueeze(-1) * h, dim=2)
        return pooled, series_maps, prior_maps, dynamic_dev_maps, relation_series_maps, relation_prior_maps


class SpatioTemporalTransformerAD(nn.Module):
    def __init__(
        self,
        cfg: SpatioTemporalTransformerADConfig,
        adjacency_mask: torch.Tensor,
        spatial_prior: torch.Tensor,
        relation_ids: torch.Tensor,
        relation_group_ids: dict[str, int] | None,
        node_type_ids: torch.Tensor,
        node_stage_ids: torch.Tensor,
        node_family_ids: torch.Tensor,
    ):
        super().__init__()
        self.cfg = cfg
        self.temporal_branch = TemporalAnomalyBranch(cfg.anomaly_cfg)
        self.spatial_branch = SpatialGraphAnomalyBranch(
            cfg=cfg,
            adjacency_mask=adjacency_mask,
            spatial_prior=spatial_prior,
            relation_ids=relation_ids,
            relation_group_ids=relation_group_ids,
            node_type_ids=node_type_ids,
            node_stage_ids=node_stage_ids,
            node_family_ids=node_family_ids,
        )
        d_model = cfg.anomaly_cfg.d_model
        interaction_heads = int(cfg.interaction_heads) if int(cfg.interaction_heads) > 0 else int(cfg.anomaly_cfg.n_heads)
        self.interaction_mode = str(cfg.interaction_mode).lower()
        self.branch_fusion_mode = str(cfg.branch_fusion_mode).lower()
        if self.branch_fusion_mode not in {"gate", "temporal_only", "spatial_only"}:
            raise ValueError(
                f"Unsupported branch_fusion_mode={cfg.branch_fusion_mode!r}; "
                "expected 'gate', 'temporal_only', or 'spatial_only'."
            )
        self.interaction_block = None
        if self.interaction_mode not in {"none", "off", "disabled"}:
            self.interaction_block = SpatioTemporalInteractionBlock(
                d_model=d_model,
                num_heads=interaction_heads,
                d_ff=cfg.spatial_ff,
                dropout=cfg.interaction_dropout,
            )
        self.temporal_gate = nn.Linear(d_model, d_model)
        self.spatial_gate = nn.Linear(d_model, d_model)
        self.reconstruction_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, cfg.anomaly_cfg.c_out),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_relation_maps: bool = True,
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[dict[str, torch.Tensor]],
        list[dict[str, torch.Tensor]],
    ]:
        temporal_hidden, temporal_series, temporal_prior = self.temporal_branch(x)
        spatial_hidden, spatial_series, spatial_prior, dynamic_dev_maps, relation_series_maps, relation_prior_maps = self.spatial_branch(
            x,
            return_relation_maps=return_relation_maps,
        )
        if self.interaction_block is not None and self.branch_fusion_mode == "gate":
            temporal_hidden, spatial_hidden = self.interaction_block(temporal_hidden, spatial_hidden)
        if self.branch_fusion_mode == "temporal_only":
            fused = temporal_hidden
        elif self.branch_fusion_mode == "spatial_only":
            fused = spatial_hidden
        else:
            gate = torch.sigmoid(self.temporal_gate(temporal_hidden) + self.spatial_gate(spatial_hidden))
            fused = gate * temporal_hidden + (1.0 - gate) * spatial_hidden
        output = self.reconstruction_head(fused)
        return (
            output,
            temporal_series,
            temporal_prior,
            spatial_series,
            spatial_prior,
            dynamic_dev_maps,
            relation_series_maps,
            relation_prior_maps,
        )
