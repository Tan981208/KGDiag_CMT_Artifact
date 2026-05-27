"""Anomaly Transformer aligned with the official THUML implementation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AnomalyTransformerConfig:
    win_size: int
    enc_in: int
    c_out: int
    d_model: int = 512
    n_heads: int = 8
    e_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.0
    activation: str = "gelu"
    output_attention: bool = True
    temporal_causal_mask: bool = False
    use_periodic_prior: bool = False
    periodic_mix: float = 0.0
    periodic_period: int = 0
    periodic_lengthscale: float = 1.0


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe.require_grad = False

        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, : x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.token_conv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class DataEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


class TriangularCausalMask:
    def __init__(self, batch_size: int, seq_len: int, device: torch.device | str = "cpu"):
        mask_shape = [batch_size, 1, seq_len, seq_len]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool, device=device), diagonal=1)

    @property
    def mask(self) -> torch.Tensor:
        return self._mask


class AnomalyAttention(nn.Module):
    def __init__(
        self,
        win_size: int,
        mask_flag: bool = True,
        scale: float | None = None,
        attention_dropout: float = 0.0,
        output_attention: bool = False,
        use_periodic_prior: bool = False,
        periodic_mix: float = 0.0,
        periodic_period: int = 0,
        periodic_lengthscale: float = 1.0,
    ):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        self.use_periodic_prior = bool(use_periodic_prior)
        self.periodic_mix = float(np.clip(float(periodic_mix), 0.0, 1.0))
        self.periodic_period = int(periodic_period)
        self.periodic_lengthscale = float(max(float(periodic_lengthscale), 1e-6))

        distances = torch.arange(win_size, dtype=torch.float32)
        abs_dist = torch.abs(distances[:, None] - distances[None, :])
        self.register_buffer("distances", abs_dist, persistent=False)
        if self.use_periodic_prior and self.periodic_period > 1 and self.periodic_mix > 0.0:
            period = float(self.periodic_period)
            ls2 = float(self.periodic_lengthscale) ** 2
            periodic_kernel = torch.exp(-(2.0 * torch.sin(math.pi * abs_dist / period) ** 2) / max(ls2, 1e-12))
        else:
            periodic_kernel = torch.zeros_like(abs_dist)
        self.register_buffer("periodic_kernel", periodic_kernel, persistent=False)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        sigma: torch.Tensor,
        attn_mask: TriangularCausalMask | None,
    ):
        batch_size, seq_len, n_heads, head_dim = queries.shape
        _, src_len, _, value_dim = values.shape
        scale = self.scale or 1.0 / math.sqrt(head_dim)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(batch_size, seq_len, device=queries.device)
            scores = scores.masked_fill(attn_mask.mask, -np.inf)

        attn = scale * scores

        sigma = sigma.transpose(1, 2)  # [B, L, H] -> [B, H, L]
        window_size = attn.shape[-1]
        sigma = torch.sigmoid(sigma * 5.0) + 1e-5
        sigma = torch.pow(torch.tensor(3.0, device=sigma.device, dtype=sigma.dtype), sigma) - 1.0
        sigma = sigma.unsqueeze(-1).repeat(1, 1, 1, window_size)

        gauss_dist = self.distances.to(queries.device).unsqueeze(0).unsqueeze(0).repeat(batch_size, n_heads, 1, 1)
        gauss_prior = 1.0 / (math.sqrt(2.0 * math.pi) * sigma) * torch.exp(-(gauss_dist ** 2) / (2.0 * (sigma ** 2)))
        prior = gauss_prior
        if self.use_periodic_prior and self.periodic_period > 1 and self.periodic_mix > 0.0:
            periodic = self.periodic_kernel.to(queries.device).unsqueeze(0).unsqueeze(0).repeat(batch_size, n_heads, 1, 1)
            periodic = periodic / periodic.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            mix = float(self.periodic_mix)
            prior = (1.0 - mix) * gauss_prior + mix * periodic
        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(batch_size, seq_len, device=queries.device)
            # Causal prior: remove future mass and renormalize over history.
            prior = prior.masked_fill(attn_mask.mask, 0.0)
            prior = prior / prior.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        series = self.dropout(torch.softmax(attn, dim=-1))
        values_out = torch.einsum("bhls,bshd->blhd", series, values)

        if self.output_attention:
            return values_out.contiguous(), series, prior, sigma
        return values_out.contiguous(), None


class AttentionLayer(nn.Module):
    def __init__(
        self,
        attention: AnomalyAttention,
        d_model: int,
        n_heads: int,
        d_keys: int | None = None,
        d_values: int | None = None,
    ):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.sigma_projection = nn.Linear(d_model, n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: TriangularCausalMask | None,
    ):
        batch_size, seq_len, _ = queries.shape
        _, src_len, _ = keys.shape
        n_heads = self.n_heads
        x = queries

        queries = self.query_projection(queries).view(batch_size, seq_len, n_heads, -1)
        keys = self.key_projection(keys).view(batch_size, src_len, n_heads, -1)
        values = self.value_projection(values).view(batch_size, src_len, n_heads, -1)
        sigma = self.sigma_projection(x).view(batch_size, seq_len, n_heads)

        out, series, prior, sigma = self.inner_attention(queries, keys, values, sigma, attn_mask)
        out = out.view(batch_size, seq_len, -1)
        return self.out_projection(out), series, prior, sigma


class EncoderLayer(nn.Module):
    def __init__(
        self,
        attention: AttentionLayer,
        d_model: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: torch.Tensor, attn_mask: TriangularCausalMask | None = None):
        new_x, attn, prior, sigma = self.attention(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn, prior, sigma


class Encoder(nn.Module):
    def __init__(self, attn_layers: list[EncoderLayer], norm_layer: nn.Module | None = None):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x: torch.Tensor, attn_mask: TriangularCausalMask | None = None):
        series_list = []
        prior_list = []
        sigma_list = []

        for attn_layer in self.attn_layers:
            x, series, prior, sigma = attn_layer(x, attn_mask=attn_mask)
            series_list.append(series)
            prior_list.append(prior)
            sigma_list.append(sigma)

        if self.norm is not None:
            x = self.norm(x)

        return x, series_list, prior_list, sigma_list


class AnomalyTransformer(nn.Module):
    def __init__(self, cfg: AnomalyTransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.output_attention = cfg.output_attention
        self.embedding = DataEmbedding(cfg.enc_in, cfg.d_model, cfg.dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        AnomalyAttention(
                            cfg.win_size,
                            mask_flag=bool(cfg.temporal_causal_mask),
                            attention_dropout=cfg.dropout,
                            output_attention=cfg.output_attention,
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
        self.projection = nn.Linear(cfg.d_model, cfg.c_out, bias=True)

    def forward(self, x: torch.Tensor):
        enc_out = self.embedding(x)
        enc_out, series, prior, sigmas = self.encoder(enc_out)
        enc_out = self.projection(enc_out)

        if self.output_attention:
            return enc_out, series, prior, sigmas
        return enc_out
