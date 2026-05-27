"""ACVAE model and losses.

Implements the core logic from the paper:
- VAE base loss
- Adversarial regularizer (decoder-side)
- Contrastive regularizer (encoder-side via re-encoding)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ACVAEConfig:
    input_dim: int
    seq_length: int
    latent_dim: int = 128
    backbone: str = "conv"
    hidden_channels: Tuple[int, ...] = (32, 64, 128, 256, 512)
    rnn_hidden_dim: int = 128
    rnn_layers: int = 2
    rnn_dropout: float = 0.1
    logvar_min: float = -8.0
    logvar_max: float = 4.0


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


def kl_diag_gauss(
    mu1: torch.Tensor,
    logvar1: torch.Tensor,
    mu2: torch.Tensor | None = None,
    logvar2: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """KL(N(mu1,var1) || N(mu2,var2)) for diagonal gaussians."""
    if mu2 is None:
        mu2 = torch.zeros_like(mu1)
    if logvar2 is None:
        logvar2 = torch.zeros_like(logvar1)

    v1 = torch.exp(logvar1)
    v2 = torch.exp(logvar2)
    kl = 0.5 * (logvar2 - logvar1 + (v1 + (mu1 - mu2).pow(2)) / (v2 + 1e-8) - 1.0)
    kl = kl.sum(dim=1)
    if reduction == "mean":
        return kl.mean()
    if reduction == "none":
        return kl
    raise ValueError(f"Unsupported reduction={reduction}")


def init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d, nn.Linear)):
        nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.GRU):
        for name, param in module.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)


class ConvEncoder(nn.Module):
    def __init__(self, input_dim: int, seq_length: int, latent_dim: int, hidden_channels=(32, 64, 128, 256, 512)):
        super().__init__()
        self.input_dim = input_dim
        self.seq_length = seq_length

        blocks = []
        in_c = input_dim
        for out_c in hidden_channels:
            blocks.extend(
                [
                    nn.Conv1d(in_c, out_c, kernel_size=4, stride=2, padding=1),
                    nn.GELU(),
                ]
            )
            in_c = out_c
        self.backbone = nn.Sequential(*blocks)

        with torch.no_grad():
            dummy = torch.zeros(1, input_dim, seq_length)
            feat = self.backbone(dummy)
        self.feat_shape = feat.shape[1:]
        feat_dim = int(feat.numel())

        self.fc_mu = nn.Linear(feat_dim, latent_dim)
        self.fc_logvar = nn.Linear(feat_dim, latent_dim)
        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        flat = feat.flatten(start_dim=1)
        mu = self.fc_mu(flat)
        logvar = self.fc_logvar(flat)
        return mu, logvar


class ConvDecoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        seq_length: int,
        latent_dim: int,
        feat_shape: Tuple[int, ...],
        hidden_channels: Tuple[int, ...],
    ):
        super().__init__()
        self.input_dim = input_dim
        self.seq_length = seq_length
        self.feat_shape = feat_shape
        feat_dim = feat_shape[0] * feat_shape[1]

        self.fc = nn.Sequential(
            nn.Linear(latent_dim, feat_dim),
            nn.GELU(),
        )

        channels = [feat_shape[0], *reversed(hidden_channels[:-1]), input_dim]
        blocks = []
        for in_c, out_c in zip(channels[:-1], channels[1:]):
            blocks.append(nn.ConvTranspose1d(in_c, out_c, kernel_size=4, stride=2, padding=1))
            if out_c != input_dim:
                blocks.append(nn.GELU())
        self.deconv = nn.Sequential(*blocks)
        self.apply(init_weights)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(z.size(0), self.feat_shape[0], self.feat_shape[1])
        x = self.deconv(x)
        if x.size(-1) != self.seq_length:
            x = F.interpolate(x, size=self.seq_length, mode="linear", align_corners=False)
        return x


class GRUEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        seq_length: int,
        latent_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = x.transpose(1, 2).contiguous()
        _, hidden = self.gru(seq)
        feat = self.norm(hidden[-1])
        mu = self.fc_mu(feat)
        logvar = self.fc_logvar(feat)
        return mu, logvar


class GRUDecoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        seq_length: int,
        latent_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.input_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
        )
        self.hidden_proj = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.out_proj = nn.Linear(hidden_dim, input_dim)
        self.apply(init_weights)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        decoder_input = self.input_proj(z).unsqueeze(1).expand(-1, self.seq_length, -1)
        hidden = self.hidden_proj(z).view(self.num_layers, z.size(0), self.hidden_dim).contiguous()
        seq, _ = self.gru(decoder_input, hidden)
        out = self.out_proj(seq)
        return out.transpose(1, 2).contiguous()


class TransformationNet(nn.Module):
    """Generate abnormal latent gaussian parameters from normal latent stats."""

    def __init__(self, latent_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim * 2),
        )
        self.apply(init_weights)

    def forward(self, mu: torch.Tensor, logvar: torch.Tensor):
        h = torch.cat([mu, logvar], dim=1)
        delta = self.net(h)
        d_mu, d_logvar = torch.chunk(delta, 2, dim=1)
        mu_a = mu + d_mu
        logvar_a = logvar + d_logvar
        return mu_a, logvar_a


class ACVAE(nn.Module):
    def __init__(self, cfg: ACVAEConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.backbone == "conv":
            self.encoder = ConvEncoder(cfg.input_dim, cfg.seq_length, cfg.latent_dim, cfg.hidden_channels)
            self.decoder = ConvDecoder(
                cfg.input_dim,
                cfg.seq_length,
                cfg.latent_dim,
                self.encoder.feat_shape,
                cfg.hidden_channels,
            )
        elif cfg.backbone == "gru":
            self.encoder = GRUEncoder(
                cfg.input_dim,
                cfg.seq_length,
                cfg.latent_dim,
                hidden_dim=cfg.rnn_hidden_dim,
                num_layers=cfg.rnn_layers,
                dropout=cfg.rnn_dropout,
            )
            self.decoder = GRUDecoder(
                cfg.input_dim,
                cfg.seq_length,
                cfg.latent_dim,
                hidden_dim=cfg.rnn_hidden_dim,
                num_layers=cfg.rnn_layers,
                dropout=cfg.rnn_dropout,
            )
        else:
            raise ValueError(f"Unsupported backbone={cfg.backbone!r}; expected 'conv' or 'gru'.")
        self.transform = TransformationNet(cfg.latent_dim)

    def encode(self, x: torch.Tensor):
        mu, logvar = self.encoder(x)
        logvar = torch.clamp(logvar, min=self.cfg.logvar_min, max=self.cfg.logvar_max)
        return mu, logvar

    def reconstruct(self, x: torch.Tensor, sample: bool = True):
        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar) if sample else mu
        x_rec = self.decoder(z)
        return x_rec, mu, logvar

    def forward_with_losses(
        self,
        x: torch.Tensor,
        lambda_value: float,
        mx: float,
        mz: float,
        adv_weight: float = 1.0,
        contrast_weight: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        # base VAE pass
        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar)
        x_rec = self.decoder(z)

        # adversarial branch via transformation network
        mu_a, logvar_a = self.transform(mu.detach(), logvar.detach())
        logvar_a = torch.clamp(logvar_a, min=self.cfg.logvar_min, max=self.cfg.logvar_max)
        z_a = reparameterize(mu_a, logvar_a)
        x_rec_a = self.decoder(z_a)

        # re-encoding for contrastive objective (shared encoder)
        mu_r, logvar_r = self.encode(x_rec.detach())
        mu_ar, logvar_ar = self.encode(x_rec_a.detach())

        l_mse = F.mse_loss(x_rec, x)
        l_kld = kl_diag_gauss(mu, logvar)
        l_vae = l_mse + l_kld

        kl_za = kl_diag_gauss(mu.detach(), logvar.detach(), mu_a, logvar_a)
        # Adversarial term: keep the synthetic latent distribution close,
        # while letting T and G make its reconstruction distinguishable.
        x_rec_d = self.decoder(z.detach())
        l_sep = F.mse_loss(x_rec_d, x_rec_a)
        l_d = kl_za + F.relu(torch.tensor(mx, device=x.device, dtype=x.dtype) - l_sep)

        kl_pos = kl_diag_gauss(mu, logvar, mu_r, logvar_r)
        kl_neg = kl_diag_gauss(mu, logvar, mu_ar, logvar_ar)
        l_e = kl_pos + F.relu(torch.tensor(mz, device=x.device, dtype=x.dtype) - kl_neg)

        lam = max(float(lambda_value), 1.0)
        l_total = (
            l_vae
            + float(adv_weight) * (1.0 / lam) * l_d
            + float(contrast_weight) * (1.0 - 1.0 / lam) * l_e
        )

        return {
            "loss": l_total,
            "loss_vae": l_vae.detach(),
            "loss_d": l_d.detach(),
            "loss_e": l_e.detach(),
            "kl_za": kl_za.detach(),
            "sep": l_sep.detach(),
            "kl_pos": kl_pos.detach(),
            "kl_neg": kl_neg.detach(),
            "recon": x_rec,
            "recon_a": x_rec_a,
        }

    @torch.no_grad()
    def score_windows(self, x: torch.Tensor, score_mode: str = "last"):
        x_rec, _, _ = self.reconstruct(x, sample=False)
        if score_mode == "last":
            err = (x[:, :, -1] - x_rec[:, :, -1]).pow(2)
        elif score_mode == "mean_window":
            err = (x - x_rec).pow(2).mean(dim=2)
        else:
            raise ValueError(f"Unsupported score_mode={score_mode}")

        score = err.sum(dim=1)
        return score, err
