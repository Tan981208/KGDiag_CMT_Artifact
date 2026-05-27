"""Knowledge-graph constrained spatio-temporal Transformer for anomaly detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .anomaly_transformer import AnomalyTransformerConfig
from .swat_kg import make_signal_node_id


def _parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _row_normalize(matrix: torch.Tensor) -> torch.Tensor:
    denom = matrix.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return matrix / denom


def load_st_graph_from_kg(
    kg_dir: str | Path,
    signal_names: list[str],
    signal_stages: list[str | None] | None = None,
    signal_families: list[str] | None = None,
    edge_classes: str = "explicit,causal",
    directed: bool = False,
    weight_mode: str = "confidence",
    semantic_stage_bonus: float = 0.15,
    semantic_family_bonus: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int], dict]:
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
    lag_matrix = torch.zeros((num_nodes, num_nodes), dtype=torch.long)
    relation_vocab: dict[str, int] = {"<none>": 0, "<self>": 1, "<temporal>": 2}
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

        if relation_type not in relation_vocab:
            relation_vocab[relation_type] = len(relation_vocab)
        relation_id = relation_vocab[relation_type]

        def _update_edge(dst_i: int, src_i: int) -> None:
            prior_scores[dst_i, src_i] = max(float(prior_scores[dst_i, src_i]), score)
            if score >= float(dominant_scores[dst_i, src_i]):
                dominant_scores[dst_i, src_i] = float(score)
                relation_ids[dst_i, src_i] = int(relation_id)
            if lag > 0 and (int(lag_matrix[dst_i, src_i].item()) == 0 or lag < int(lag_matrix[dst_i, src_i].item())):
                lag_matrix[dst_i, src_i] = int(lag)

        _update_edge(dst_idx, src_idx)
        if not directed:
            _update_edge(src_idx, dst_idx)

        relation_counts[relation_type] = relation_counts.get(relation_type, 0) + 1
        kept_edges += 1

    if signal_stages is not None:
        for dst_idx, dst_stage in enumerate(signal_stages):
            if not dst_stage:
                continue
            for src_idx, src_stage in enumerate(signal_stages):
                if dst_idx == src_idx or not src_stage:
                    continue
                if dst_stage == src_stage and prior_scores[dst_idx, src_idx] > 0:
                    prior_scores[dst_idx, src_idx] = prior_scores[dst_idx, src_idx] + float(semantic_stage_bonus)

    if signal_families is not None:
        for dst_idx, dst_family in enumerate(signal_families):
            if not dst_family or dst_family == "other":
                continue
            for src_idx, src_family in enumerate(signal_families):
                if dst_idx == src_idx or not src_family:
                    continue
                if dst_family == src_family and prior_scores[dst_idx, src_idx] > 0:
                    prior_scores[dst_idx, src_idx] = prior_scores[dst_idx, src_idx] + float(semantic_family_bonus)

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
        "num_lag_edges": int((lag_matrix > 0).sum().item()),
    }
    return adjacency_mask, prior, relation_ids, lag_matrix, relation_vocab, summary


def build_st_local_graph(
    win_size: int,
    adjacency_mask: torch.Tensor,
    node_prior: torch.Tensor,
    relation_ids: torch.Tensor,
    lag_matrix: torch.Tensor,
    relation_vocab: dict[str, int],
    temporal_window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    num_nodes = int(adjacency_mask.shape[0])
    seq_len = int(win_size)
    total_tokens = seq_len * num_nodes
    temporal_rel_id = int(relation_vocab["<temporal>"])
    self_rel_id = int(relation_vocab["<self>"])

    def token_id(t: int, i: int) -> int:
        return t * num_nodes + i

    rows: list[list[int]] = []
    row_priors: list[list[float]] = []
    row_relations: list[list[int]] = []
    max_neighbors = 0
    total_neighbors = 0

    for t in range(seq_len):
        for dst_idx in range(num_nodes):
            neighbors: list[int] = []
            priors: list[float] = []
            relations: list[int] = []
            seen: set[int] = set()

            def add_neighbor(key_t: int, src_idx: int, prior_value: float, relation_id: int) -> None:
                if key_t < 0 or key_t >= seq_len:
                    return
                token = token_id(key_t, src_idx)
                if token in seen:
                    return
                seen.add(token)
                neighbors.append(token)
                priors.append(float(prior_value))
                relations.append(int(relation_id))

            add_neighbor(t, dst_idx, 1.0, self_rel_id)

            for delta in range(1, max(temporal_window, 0) + 1):
                add_neighbor(t - delta, dst_idx, 1.0 / (1.0 + float(delta)), temporal_rel_id)

            spatial_src = torch.nonzero(adjacency_mask[dst_idx], as_tuple=False).reshape(-1).tolist()
            for src_idx in spatial_src:
                if src_idx == dst_idx:
                    continue
                add_neighbor(
                    t,
                    int(src_idx),
                    float(node_prior[dst_idx, src_idx].item()),
                    int(relation_ids[dst_idx, src_idx].item()),
                )

            lag_src = torch.nonzero(lag_matrix[dst_idx] > 0, as_tuple=False).reshape(-1).tolist()
            for src_idx in lag_src:
                lag = int(lag_matrix[dst_idx, src_idx].item())
                if lag <= 0:
                    continue
                add_neighbor(
                    t - lag,
                    int(src_idx),
                    float(node_prior[dst_idx, src_idx].item()) / (1.0 + float(lag)),
                    int(relation_ids[dst_idx, src_idx].item()),
                )

            rows.append(neighbors)
            row_priors.append(priors)
            row_relations.append(relations)
            max_neighbors = max(max_neighbors, len(neighbors))
            total_neighbors += len(neighbors)

    neighbor_idx = torch.full((total_tokens, max_neighbors), -1, dtype=torch.long)
    neighbor_mask = torch.zeros((total_tokens, max_neighbors), dtype=torch.bool)
    neighbor_prior = torch.zeros((total_tokens, max_neighbors), dtype=torch.float32)
    neighbor_relation_ids = torch.zeros((total_tokens, max_neighbors), dtype=torch.long)

    for row_idx, (neighbors, priors, relations) in enumerate(zip(rows, row_priors, row_relations)):
        width = len(neighbors)
        if width == 0:
            continue
        neighbor_idx[row_idx, :width] = torch.tensor(neighbors, dtype=torch.long)
        neighbor_mask[row_idx, :width] = True
        prior_tensor = torch.tensor(priors, dtype=torch.float32)
        prior_tensor = prior_tensor / prior_tensor.sum().clamp_min(1e-6)
        neighbor_prior[row_idx, :width] = prior_tensor
        neighbor_relation_ids[row_idx, :width] = torch.tensor(relations, dtype=torch.long)

    summary = {
        "win_size": int(win_size),
        "num_nodes": int(num_nodes),
        "num_tokens": int(total_tokens),
        "max_neighbors": int(max_neighbors),
        "avg_neighbors": float(total_neighbors / max(total_tokens, 1)),
        "temporal_window": int(temporal_window),
    }
    return neighbor_idx, neighbor_mask, neighbor_prior, neighbor_relation_ids, summary


@dataclass
class STConstrainedTransformerADConfig:
    anomaly_cfg: AnomalyTransformerConfig
    temporal_window: int = 3
    relation_vocab_size: int = 8
    node_type_vocab_size: int = 8
    node_stage_vocab_size: int = 8
    node_family_vocab_size: int = 16


class STTokenEmbedding(nn.Module):
    def __init__(
        self,
        cfg: STConstrainedTransformerADConfig,
        num_nodes: int,
        node_type_ids: torch.Tensor,
        node_stage_ids: torch.Tensor,
        node_family_ids: torch.Tensor,
    ):
        super().__init__()
        d_model = cfg.anomaly_cfg.d_model
        self.num_nodes = int(num_nodes)
        self.value_proj = nn.Linear(1, d_model)
        self.time_embedding = nn.Embedding(cfg.anomaly_cfg.win_size, d_model)
        self.node_embedding = nn.Embedding(num_nodes, d_model)
        self.node_type_embedding = nn.Embedding(cfg.node_type_vocab_size, d_model)
        self.node_stage_embedding = nn.Embedding(cfg.node_stage_vocab_size, d_model)
        self.node_family_embedding = nn.Embedding(cfg.node_family_vocab_size, d_model)
        self.dropout = nn.Dropout(cfg.anomaly_cfg.dropout)
        self.register_buffer("node_type_ids", node_type_ids.to(torch.long), persistent=False)
        self.register_buffer("node_stage_ids", node_stage_ids.to(torch.long), persistent=False)
        self.register_buffer("node_family_ids", node_family_ids.to(torch.long), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, num_nodes = x.shape
        if num_nodes != self.num_nodes:
            raise ValueError(f"Expected num_nodes={self.num_nodes}, got {num_nodes}.")

        value = self.value_proj(x.unsqueeze(-1))
        time_ids = torch.arange(seq_len, device=x.device)
        node_ids = torch.arange(num_nodes, device=x.device)
        time_emb = self.time_embedding(time_ids).unsqueeze(0).unsqueeze(2)
        node_emb = self.node_embedding(node_ids).unsqueeze(0).unsqueeze(0)
        semantic = (
            self.node_type_embedding(self.node_type_ids.to(x.device)).unsqueeze(0).unsqueeze(0)
            + self.node_stage_embedding(self.node_stage_ids.to(x.device)).unsqueeze(0).unsqueeze(0)
            + self.node_family_embedding(self.node_family_ids.to(x.device)).unsqueeze(0).unsqueeze(0)
        )
        h = value + time_emb + node_emb + semantic
        h = self.dropout(h)
        return h.reshape(batch_size, seq_len * num_nodes, -1)


class STConstrainedAttentionLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float, relation_vocab_size: int):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.num_heads = int(num_heads)
        self.head_dim = d_model // num_heads
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.sigma_proj = nn.Linear(d_model, num_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.relation_bias = nn.Embedding(relation_vocab_size, num_heads)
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
        neighbor_idx: torch.Tensor,
        neighbor_mask: torch.Tensor,
        neighbor_prior: torch.Tensor,
        neighbor_relation_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, total_tokens, d_model = x.shape
        h = self.num_heads
        d = self.head_dim

        q = self.query_proj(x).reshape(batch_size, total_tokens, h, d).permute(0, 2, 1, 3)
        k = self.key_proj(x).reshape(batch_size, total_tokens, h, d).permute(0, 2, 1, 3)
        v = self.value_proj(x).reshape(batch_size, total_tokens, h, d).permute(0, 2, 1, 3)

        gather_idx = neighbor_idx.clamp_min(0)
        k_neighbors = k[:, :, gather_idx, :]
        v_neighbors = v[:, :, gather_idx, :]

        scores = (q.unsqueeze(3) * k_neighbors).sum(dim=-1) / math.sqrt(float(d))
        rel_bias = self.relation_bias(neighbor_relation_ids).permute(2, 0, 1).unsqueeze(0)
        scores = scores + rel_bias

        mask = neighbor_mask.unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        series = self.dropout(torch.softmax(scores, dim=-1))

        sigma = self.sigma_proj(x).reshape(batch_size, total_tokens, h).permute(0, 2, 1)
        sigma = torch.sigmoid(sigma * 5.0) + 1e-5
        sigma = torch.pow(torch.tensor(3.0, device=sigma.device, dtype=sigma.dtype), sigma) - 1.0

        prior_logits = neighbor_prior.clamp_min(1e-8).log().unsqueeze(0).unsqueeze(0)
        prior_logits = prior_logits * sigma.unsqueeze(-1)
        prior_logits = prior_logits.masked_fill(~mask, torch.finfo(prior_logits.dtype).min)
        prior = torch.softmax(prior_logits, dim=-1)

        out = (series.unsqueeze(-1) * v_neighbors).sum(dim=3)
        out = out.permute(0, 2, 1, 3).reshape(batch_size, total_tokens, d_model)
        out = self.out_proj(out)
        out = F.gelu(out)
        out = self.dropout(out)

        y = self.norm1(x + out)
        y = self.norm2(y + self.ffn(y))
        return y, series, prior


class STConstrainedTransformerAD(nn.Module):
    def __init__(
        self,
        cfg: STConstrainedTransformerADConfig,
        neighbor_idx: torch.Tensor,
        neighbor_mask: torch.Tensor,
        neighbor_prior: torch.Tensor,
        neighbor_relation_ids: torch.Tensor,
        node_type_ids: torch.Tensor,
        node_stage_ids: torch.Tensor,
        node_family_ids: torch.Tensor,
    ):
        super().__init__()
        self.cfg = cfg
        self.num_nodes = int(cfg.anomaly_cfg.enc_in)
        self.win_size = int(cfg.anomaly_cfg.win_size)
        self.embedding = STTokenEmbedding(
            cfg=cfg,
            num_nodes=self.num_nodes,
            node_type_ids=node_type_ids,
            node_stage_ids=node_stage_ids,
            node_family_ids=node_family_ids,
        )
        self.layers = nn.ModuleList(
            STConstrainedAttentionLayer(
                d_model=cfg.anomaly_cfg.d_model,
                num_heads=cfg.anomaly_cfg.n_heads,
                d_ff=cfg.anomaly_cfg.d_ff,
                dropout=cfg.anomaly_cfg.dropout,
                relation_vocab_size=cfg.relation_vocab_size,
            )
            for _ in range(max(int(cfg.anomaly_cfg.e_layers), 1))
        )
        self.output_proj = nn.Linear(cfg.anomaly_cfg.d_model, 1)
        self.register_buffer("neighbor_idx", neighbor_idx.to(torch.long), persistent=False)
        self.register_buffer("neighbor_mask", neighbor_mask.to(torch.bool), persistent=False)
        self.register_buffer("neighbor_prior", neighbor_prior.to(torch.float32), persistent=False)
        self.register_buffer("neighbor_relation_ids", neighbor_relation_ids.to(torch.long), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], None]:
        batch_size, seq_len, num_nodes = x.shape
        if seq_len != self.win_size or num_nodes != self.num_nodes:
            raise ValueError(
                f"Expected input shape [B, {self.win_size}, {self.num_nodes}], "
                f"got [B, {seq_len}, {num_nodes}]."
            )

        h = self.embedding(x)
        series_list: list[torch.Tensor] = []
        prior_list: list[torch.Tensor] = []
        for layer in self.layers:
            h, series, prior = layer(
                h,
                self.neighbor_idx,
                self.neighbor_mask,
                self.neighbor_prior,
                self.neighbor_relation_ids,
            )
            series_list.append(series)
            prior_list.append(prior)

        output = self.output_proj(h).reshape(batch_size, self.win_size, self.num_nodes)
        return output, series_list, prior_list, None
