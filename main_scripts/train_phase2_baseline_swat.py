"""Train Phase-2 anomaly detection baselines for Project9.

Supported self-contained baselines:
- tranad: two-stage Transformer reconstruction.
- omnianomaly: recurrent stochastic VAE.
- timesnet: FFT-period temporal blocks.
- dcdetector: temporal/channel dual-attention discrepancy detector.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for item in (ROOT, SCRIPT_DIR):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from modules.dataset import (
    get_window_dataloader,
    load_point_labels,
    make_window_labels,
    merge_window_point_scores,
    prepare_data,
)
from modules.utils import (
    apply_min_consecutive_rule,
    evaluate_binary_predictions,
    evaluate_scores,
    save_json,
    select_threshold,
)
from train_reconstruction_baseline_swat import adjusted_metrics, event_level_metrics


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["tranad", "omnianomaly", "timesnet", "dcdetector"], required=True)

    parser.add_argument("--file_path", type=str, required=True)
    parser.add_argument("--train_row_start", type=int, default=0)
    parser.add_argument("--train_row_end", type=int, required=True)
    parser.add_argument("--test_row_start", type=int, required=True)
    parser.add_argument("--test_row_end", type=int, default=0)
    parser.add_argument("--feature_col_start", type=int, default=1)
    parser.add_argument("--feature_col_end", type=int, required=True)
    parser.add_argument("--remove_zero_var", action="store_true", default=True)
    parser.add_argument("--sr_clean", action="store_true")
    parser.add_argument("--sr_window", type=int, default=3)
    parser.add_argument("--sr_quantile", type=float, default=0.995)
    parser.add_argument("--sr_replace_window", type=int, default=5)
    parser.add_argument("--scaler_fit", choices=["train", "joint"], default="train")

    parser.add_argument("--win_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--d_ff", type=int, default=256)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--beta_kl", type=float, default=1e-3)
    parser.add_argument("--score_aux_weight", type=float, default=0.5)
    parser.add_argument("--lambda_discrepancy", type=float, default=0.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")

    parser.add_argument("--point_merge", choices=["mean", "max"], default="mean")
    parser.add_argument("--window_score_agg", choices=["mean", "max"], default="max")
    parser.add_argument("--threshold_method", choices=["kde", "percentile", "iqr", "mad", "pot"], default="pot")
    parser.add_argument("--anomaly_ratio", type=float, default=0.5)
    parser.add_argument("--threshold_scale", type=float, default=1.0)
    parser.add_argument("--kde_alpha", type=float, default=0.04)
    parser.add_argument("--iqr_multiplier", type=float, default=1.5)
    parser.add_argument("--mad_multiplier", type=float, default=3.5)
    parser.add_argument("--pot_quantile", type=float, default=0.98)
    parser.add_argument("--pot_min_exceedances", type=int, default=30)
    parser.add_argument("--min_consecutive_points", type=int, default=3)
    parser.add_argument("--max_gap_points", type=int, default=0)
    parser.add_argument("--eval_adjust", action="store_true", default=True)
    parser.add_argument("--skip_plots", action="store_true")

    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work_dir", type=str, required=True)
    return parser.parse_args()


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1], :]


class TranADBaseline(nn.Module):
    def __init__(self, input_dim: int, win_size: int, d_model: int, n_heads: int, num_layers: int, d_ff: int, dropout: float):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model, max_len=win_size)
        layer1 = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout, batch_first=True)
        layer2 = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout, batch_first=True)
        self.encoder1 = nn.TransformerEncoder(layer1, num_layers=max(1, num_layers))
        self.encoder2 = nn.TransformerEncoder(layer2, num_layers=max(1, num_layers))
        self.out1 = nn.Linear(d_model, input_dim)
        self.out2 = nn.Linear(d_model, input_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h1 = self.encoder1(self.pos(self.input_proj(x)))
        rec1 = self.out1(h1)
        focus = x + (x - rec1).pow(2).detach()
        h2 = self.encoder2(self.pos(self.input_proj(focus)))
        rec2 = self.out2(h2)
        return rec2, {"recon1": rec1}


class OmniAnomalyBaseline(nn.Module):
    def __init__(self, input_dim: int, d_model: int, latent_dim: int, num_layers: int, dropout: float):
        super().__init__()
        recurrent_dropout = float(dropout) if int(num_layers) > 1 else 0.0
        self.encoder = nn.GRU(input_dim, d_model, num_layers=max(1, num_layers), batch_first=True, dropout=recurrent_dropout)
        self.mu = nn.Linear(d_model, latent_dim)
        self.logvar = nn.Linear(d_model, latent_dim)
        self.decoder = nn.GRU(latent_dim, d_model, num_layers=max(1, num_layers), batch_first=True, dropout=recurrent_dropout)
        self.out = nn.Linear(d_model, input_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h, _ = self.encoder(x)
        mu = self.mu(h)
        logvar = self.logvar(h).clamp(min=-10.0, max=10.0)
        if self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        dec, _ = self.decoder(z)
        rec = self.out(dec)
        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        return rec, {"kl": kl}


class TimesBlock(nn.Module):
    def __init__(self, d_model: int, top_k: int = 3):
        super().__init__()
        self.top_k = int(top_k)
        self.period_logits = nn.Parameter(torch.zeros(self.top_k))
        self.conv = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(1, 3), padding=(0, 1)),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=(3, 1), padding=(1, 0)),
            nn.GELU(),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = h.shape
        base_periods = [2, 4, 8, 16, 32, 64]
        periods = [p for p in base_periods if p <= seq_len]
        if not periods:
            periods = [max(1, seq_len)]
        periods = periods[: self.top_k]
        outs = []
        for period in periods:
            pad_len = (period - (seq_len % period)) % period
            padded = h if pad_len == 0 else torch.cat([h, h[:, -1:, :].repeat(1, pad_len, 1)], dim=1)
            blocks = padded.shape[1] // period
            z = padded.reshape(batch_size, blocks, period, d_model).permute(0, 3, 1, 2).contiguous()
            z = self.conv(z)
            z = z.permute(0, 2, 3, 1).reshape(batch_size, blocks * period, d_model)
            outs.append(z[:, :seq_len, :])
        norm_weights = torch.softmax(self.period_logits[: len(outs)], dim=0)
        mixed = torch.zeros_like(h)
        for weight, out in zip(norm_weights, outs):
            mixed = mixed + weight * out
        return mixed + h


class TimesNetBaseline(nn.Module):
    def __init__(self, input_dim: int, d_model: int, num_layers: int, dropout: float):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(TimesBlock(d_model=d_model, top_k=3) for _ in range(max(1, num_layers)))
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.out = nn.Linear(d_model, input_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h = self.input_proj(x)
        for block in self.blocks:
            h = self.norm(block(self.dropout(h)))
        return self.out(h), {}


class DCDetectorBaseline(nn.Module):
    def __init__(self, input_dim: int, win_size: int, d_model: int, n_heads: int, num_layers: int, d_ff: int, dropout: float):
        super().__init__()
        self.node_proj = nn.Linear(1, d_model)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model, max_len=win_size)
        self.temporal_layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout, batch_first=True)
            for _ in range(max(1, num_layers))
        )
        self.channel_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_t = nn.LayerNorm(d_model)
        self.norm_c = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model * 2, input_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size, seq_len, input_dim = x.shape
        temporal = self.pos(self.input_proj(x))
        for layer in self.temporal_layers:
            temporal = layer(temporal)
        node_h = self.node_proj(x.reshape(batch_size * seq_len, input_dim, 1))
        channel_h, _ = self.channel_attn(node_h, node_h, node_h)
        channel = channel_h.mean(dim=1).reshape(batch_size, seq_len, -1)
        temporal_n = self.norm_t(temporal)
        channel_n = self.norm_c(channel)
        discrepancy = (torch.softmax(temporal_n, dim=-1) - torch.softmax(channel_n, dim=-1)).pow(2).mean(dim=-1)
        rec = self.out(torch.cat([temporal, channel], dim=-1))
        return rec, {"discrepancy": discrepancy}


def build_model(args: argparse.Namespace, input_dim: int):
    if args.model == "tranad":
        return TranADBaseline(input_dim, args.win_size, args.d_model, args.n_heads, args.num_layers, args.d_ff, args.dropout)
    if args.model == "omnianomaly":
        return OmniAnomalyBaseline(input_dim, args.d_model, args.latent_dim, args.num_layers, args.dropout)
    if args.model == "timesnet":
        return TimesNetBaseline(input_dim, args.d_model, args.num_layers, args.dropout)
    if args.model == "dcdetector":
        return DCDetectorBaseline(input_dim, args.win_size, args.d_model, args.n_heads, args.num_layers, args.d_ff, args.dropout)
    raise ValueError(args.model)


def aggregate_window_scores(window_point_scores: np.ndarray, agg: str) -> np.ndarray:
    if agg == "max":
        return window_point_scores.max(axis=1).astype(np.float32)
    return window_point_scores.mean(axis=1).astype(np.float32)


def training_loss(args: argparse.Namespace, x: torch.Tensor, rec: torch.Tensor, aux: dict[str, torch.Tensor]) -> torch.Tensor:
    rec_loss = torch.mean((rec - x) ** 2)
    loss = rec_loss
    if "recon1" in aux:
        loss = rec_loss + float(args.score_aux_weight) * torch.mean((aux["recon1"] - x) ** 2)
    if "kl" in aux:
        loss = loss + float(args.beta_kl) * aux["kl"]
    if "discrepancy" in aux:
        loss = loss + float(args.lambda_discrepancy) * aux["discrepancy"].mean()
    return loss


def point_error(args: argparse.Namespace, x: torch.Tensor, rec: torch.Tensor, aux: dict[str, torch.Tensor]) -> torch.Tensor:
    score = torch.mean((rec - x) ** 2, dim=-1)
    if "recon1" in aux:
        score = score + float(args.score_aux_weight) * torch.mean((aux["recon1"] - x) ** 2, dim=-1)
    if "discrepancy" in aux:
        score = score + float(args.score_aux_weight) * aux["discrepancy"]
    return score


def train_model(model: nn.Module, loader, device: torch.device, args: argparse.Namespace) -> list[dict[str, float]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    history: list[dict[str, float]] = []
    for epoch in range(int(args.epochs)):
        model.train()
        losses = []
        start = time.time()
        for x in loader:
            x = x.float().to(device, non_blocking=(device.type == "cuda")).transpose(1, 2).contiguous()
            optimizer.zero_grad()
            rec, aux = model(x)
            loss = training_loss(args, x, rec, aux)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        row = {
            "epoch": float(epoch + 1),
            "loss": float(np.mean(losses)) if losses else 0.0,
            "seconds": float(time.time() - start),
        }
        history.append(row)
        print(f"Epoch {epoch + 1:03d} | loss={row['loss']:.7f} time={row['seconds']:.2f}s")
    return history


@torch.no_grad()
def collect_window_point_scores(model: nn.Module, loader, device: torch.device, args: argparse.Namespace) -> np.ndarray:
    model.eval()
    rows = []
    for x in loader:
        x = x.float().to(device, non_blocking=(device.type == "cuda")).transpose(1, 2).contiguous()
        rec, aux = model(x)
        score = point_error(args, x, rec, aux)
        rows.append(score.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(rows, axis=0) if rows else np.zeros((0, 0), dtype=np.float32)


def maybe_generate_plots(work_dir: Path, skip_plots: bool) -> None:
    if skip_plots:
        print("[Plot] Skipped (--skip_plots).")
        return
    plot_script = Path(__file__).with_name("plot_acvae_scores.py")
    try:
        subprocess.run([sys.executable, "-B", str(plot_script), "--result_dir", str(work_dir)], check=True)
    except Exception as exc:
        print(f"[Plot] Failed to generate figures: {exc}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda" and not torch.cuda.is_available():
        print("[Device] CUDA requested but unavailable; falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    train_scaled, test_scaled = prepare_data(
        file_path=args.file_path,
        train_row_start=args.train_row_start,
        train_row_end=args.train_row_end,
        test_row_start=args.test_row_start,
        test_row_end=args.test_row_end,
        feature_col_start=args.feature_col_start,
        feature_col_end=args.feature_col_end,
        remove_zero_var=args.remove_zero_var,
        sr_clean=args.sr_clean,
        sr_window=args.sr_window,
        sr_quantile=args.sr_quantile,
        sr_replace_window=args.sr_replace_window,
        scaler_fit=args.scaler_fit,
    )
    y_train_point, y_test_point = load_point_labels(
        file_path=args.file_path,
        train_row_start=args.train_row_start,
        train_row_end=args.train_row_end,
        test_row_start=args.test_row_start,
        test_row_end=args.test_row_end,
    )
    train_loader = get_window_dataloader(
        train_scaled,
        seq_length=args.win_size,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type == "cuda",
    )
    train_eval_loader = get_window_dataloader(
        train_scaled,
        seq_length=args.win_size,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type == "cuda",
    )
    test_loader = get_window_dataloader(
        test_scaled,
        seq_length=args.win_size,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type == "cuda",
    )
    if len(train_loader.dataset) == 0 or len(test_loader.dataset) == 0:
        raise RuntimeError("No windows generated. Check win_size and split settings.")

    input_dim = int(train_scaled.shape[1])
    model = build_model(args, input_dim).to(device)
    print(f"[Model] {args.model}")
    print(f"[Data] train={train_scaled.shape}, test={test_scaled.shape}, dim={input_dim}")
    print(f"[Windows] train={len(train_loader.dataset)}, test={len(test_loader.dataset)}")
    print(f"[Device] {device}")
    if device.type == "cuda":
        print(f"[CUDA] {torch.cuda.get_device_name(0)}")

    history = train_model(model, train_loader, device, args)
    train_window_point_scores = collect_window_point_scores(model, train_eval_loader, device, args)
    test_window_point_scores = collect_window_point_scores(model, test_loader, device, args)
    train_point_scores = merge_window_point_scores(train_window_point_scores, args.win_size, agg=args.point_merge, output_length=len(y_train_point))
    test_point_scores = merge_window_point_scores(test_window_point_scores, args.win_size, agg=args.point_merge, output_length=len(y_test_point))
    train_window_scores = aggregate_window_scores(train_window_point_scores, args.window_score_agg)
    test_window_scores = aggregate_window_scores(test_window_point_scores, args.window_score_agg)
    y_train_win = make_window_labels(y_train_point, args.win_size, score_mode="mean_window")
    y_test_win = make_window_labels(y_test_point, args.win_size, score_mode="mean_window")

    threshold_point = select_threshold(
        train_point_scores,
        method=args.threshold_method,
        anomaly_ratio=args.anomaly_ratio,
        threshold_scale=args.threshold_scale,
        kde_alpha=args.kde_alpha,
        iqr_multiplier=args.iqr_multiplier,
        mad_multiplier=args.mad_multiplier,
        pot_quantile=args.pot_quantile,
        pot_min_exceedances=args.pot_min_exceedances,
    )
    threshold_window = select_threshold(
        train_window_scores,
        method=args.threshold_method,
        anomaly_ratio=args.anomaly_ratio,
        threshold_scale=args.threshold_scale,
        kde_alpha=args.kde_alpha,
        iqr_multiplier=args.iqr_multiplier,
        mad_multiplier=args.mad_multiplier,
        pot_quantile=args.pot_quantile,
        pot_min_exceedances=args.pot_min_exceedances,
    )

    n_train_win = min(len(train_window_scores), len(y_train_win))
    n_test_win = min(len(test_window_scores), len(y_test_win))
    n_train_point = min(len(train_point_scores), len(y_train_point))
    n_test_point = min(len(test_point_scores), len(y_test_point))
    train_metrics = evaluate_scores(train_window_scores[:n_train_win], y_train_win[:n_train_win], threshold_window)
    test_metrics_window = evaluate_scores(test_window_scores[:n_test_win], y_test_win[:n_test_win], threshold_window)
    train_metrics_point = evaluate_scores(train_point_scores[:n_train_point], y_train_point[:n_train_point], threshold_point)
    test_metrics_point = evaluate_scores(test_point_scores[:n_test_point], y_test_point[:n_test_point], threshold_point)

    train_point_preds_consecutive = apply_min_consecutive_rule(
        (train_point_scores[:n_train_point] >= float(threshold_point)).astype(np.int32),
        min_consecutive_points=args.min_consecutive_points,
        max_gap_points=args.max_gap_points,
    )
    test_point_preds_consecutive = apply_min_consecutive_rule(
        (test_point_scores[:n_test_point] >= float(threshold_point)).astype(np.int32),
        min_consecutive_points=args.min_consecutive_points,
        max_gap_points=args.max_gap_points,
    )
    train_metrics_point_consecutive = evaluate_binary_predictions(y_train_point[:n_train_point], train_point_preds_consecutive, threshold=threshold_point)
    test_metrics_point_consecutive = evaluate_binary_predictions(y_test_point[:n_test_point], test_point_preds_consecutive, threshold=threshold_point)
    train_event_metrics_point_consecutive = event_level_metrics(y_train_point[:n_train_point], train_point_preds_consecutive)
    test_event_metrics_point_consecutive = event_level_metrics(y_test_point[:n_test_point], test_point_preds_consecutive)
    point_adjusted = (
        adjusted_metrics(
            y_test_point[:n_test_point],
            test_point_scores[:n_test_point],
            threshold_point,
            min_consecutive_points=args.min_consecutive_points,
            max_gap_points=args.max_gap_points,
        )
        if args.eval_adjust
        else None
    )

    np.save(work_dir / "train_window_scores.npy", train_window_scores.astype(np.float32))
    np.save(work_dir / "test_window_scores.npy", test_window_scores.astype(np.float32))
    np.save(work_dir / "train_point_scores.npy", train_point_scores.astype(np.float32))
    np.save(work_dir / "test_point_scores.npy", test_point_scores.astype(np.float32))
    np.save(work_dir / "train_window_point_scores.npy", train_window_point_scores.astype(np.float32))
    np.save(work_dir / "test_window_point_scores.npy", test_window_point_scores.astype(np.float32))
    torch.save(model.state_dict(), work_dir / f"{args.model}.pt")

    report = {
        "threshold_window": float(threshold_window),
        "threshold_point": float(threshold_point),
        "train_metrics": train_metrics,
        "train_metrics_point": train_metrics_point,
        "train_metrics_point_consecutive": train_metrics_point_consecutive,
        "train_event_metrics_point_consecutive": train_event_metrics_point_consecutive,
        "test_metrics_window": test_metrics_window,
        "test_metrics_point": test_metrics_point,
        "test_metrics_point_consecutive": test_metrics_point_consecutive,
        "test_event_metrics_point_consecutive": test_event_metrics_point_consecutive,
        "test_metrics_point_adjusted": point_adjusted,
        "training_history": history,
        "config": {
            **vars(args),
            "backbone": args.model,
            "score_mode": "mean_window",
            "implementation_note": "Self-contained Project9 baseline implementation for reproducible comparison.",
        },
        "shapes": {
            "train_scaled": list(train_scaled.shape),
            "test_scaled": list(test_scaled.shape),
            "train_windows": int(len(train_window_scores)),
            "test_windows": int(len(test_window_scores)),
        },
    }
    save_json(work_dir / "metrics.json", report)

    print("\n[Done] Saved outputs:")
    print(f"  - {work_dir / (args.model + '.pt')}")
    print(f"  - {work_dir / 'metrics.json'}")
    print(
        f"[Window] F1={test_metrics_window['f1']:.6f} ROC-AUC={test_metrics_window['roc_auc']:.6f} "
        f"PR-AUC={test_metrics_window['pr_auc']:.6f}"
    )
    print(
        f"[Point]  F1={test_metrics_point['f1']:.6f} ROC-AUC={test_metrics_point['roc_auc']:.6f} "
        f"PR-AUC={test_metrics_point['pr_auc']:.6f}"
    )
    print(
        f"[Event]  Precision={test_event_metrics_point_consecutive['event_precision']:.6f} "
        f"Recall={test_event_metrics_point_consecutive['event_recall']:.6f} "
        f"F1={test_event_metrics_point_consecutive['event_f1']:.6f}"
    )
    if point_adjusted is not None:
        print(
            f"[Point Adjusted] Accuracy={point_adjusted['accuracy']:.6f} "
            f"Precision={point_adjusted['precision']:.6f} Recall={point_adjusted['recall']:.6f} "
            f"F1={point_adjusted['f1']:.6f}"
        )
    maybe_generate_plots(work_dir, args.skip_plots)


if __name__ == "__main__":
    main()
