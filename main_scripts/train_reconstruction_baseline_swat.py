"""Train generic reconstruction baselines for Project9 anomaly diagnosis.

Supported models:
- lstm_vae: sequence VAE with an LSTM encoder/decoder.
- usad: unsupervised adversarially trained autoencoder.

The script keeps the same data interface and metric JSON layout as the
Transformer baselines so that SWaT, WADI, SMD, and OSCGrid runs can be compared
from one result table.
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
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lstm_vae", "usad"], default="lstm_vae")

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

    parser.add_argument("--win_size", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--beta_kl", type=float, default=1e-3)
    parser.add_argument("--usad_alpha", type=float, default=0.5)
    parser.add_argument("--usad_beta", type=float, default=0.5)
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


class LSTMVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        recurrent_dropout = float(dropout) if int(num_layers) > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.out = nn.Linear(hidden_dim, input_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, (h_n, _) = self.encoder(x)
        h = h_n[-1]
        mu = self.mu(h)
        logvar = self.logvar(h).clamp(min=-10.0, max=10.0)
        z = self.reparameterize(mu, logvar)
        dec_seed = torch.tanh(self.latent_to_hidden(z)).unsqueeze(1).repeat(1, x.shape[1], 1)
        decoded, _ = self.decoder(dec_seed)
        return self.out(decoded), mu, logvar


class USAD(nn.Module):
    def __init__(self, flat_dim: int, hidden_dim: int, latent_dim: int, dropout: float = 0.0):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder1 = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, flat_dim),
            nn.Sigmoid(),
        )
        self.decoder2 = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, flat_dim),
            nn.Sigmoid(),
        )

    def forward(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x_flat)
        w1 = self.decoder1(z)
        w2 = self.decoder2(z)
        w3 = self.decoder2(self.encoder(w1))
        return w1, w2, w3


def aggregate_window_scores(window_point_scores: np.ndarray, agg: str) -> np.ndarray:
    scores = np.asarray(window_point_scores, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError("window_point_scores must be [num_windows, win_size].")
    if agg == "max":
        return scores.max(axis=1).astype(np.float32)
    return scores.mean(axis=1).astype(np.float32)


def apply_adjustment(labels: np.ndarray, preds: np.ndarray) -> np.ndarray:
    gt = np.asarray(labels, dtype=np.int32)
    pred = np.asarray(preds, dtype=np.int32).copy()
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, -1, -1):
                if gt[j] == 0:
                    break
                pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return pred


def adjusted_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    min_consecutive_points: int = 1,
    max_gap_points: int = 0,
) -> dict[str, float]:
    preds = (np.asarray(scores) >= float(threshold)).astype(np.int32)
    preds = apply_min_consecutive_rule(
        preds,
        min_consecutive_points=min_consecutive_points,
        max_gap_points=max_gap_points,
    )
    labels = np.asarray(labels, dtype=np.int32)
    preds = apply_adjustment(labels, preds)
    out = evaluate_binary_predictions(labels, preds, threshold=threshold)
    out.update(
        {
            "accuracy": float(accuracy_score(labels, preds)),
            "min_consecutive_points": int(max(min_consecutive_points, 1)),
            "max_gap_points": int(max(max_gap_points, 0)),
        }
    )
    return out


def binary_segments(labels: np.ndarray) -> list[tuple[int, int]]:
    arr = np.asarray(labels, dtype=np.int32).reshape(-1)
    segs: list[tuple[int, int]] = []
    i = 0
    while i < len(arr):
        if arr[i] == 0:
            i += 1
            continue
        j = i + 1
        while j < len(arr) and arr[j] == 1:
            j += 1
        segs.append((i, j))
        i = j
    return segs


def event_level_metrics(labels: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    gt = np.asarray(labels, dtype=np.int32).reshape(-1)
    pd = np.asarray(preds, dtype=np.int32).reshape(-1)
    n = min(len(gt), len(pd))
    gt = gt[:n]
    pd = pd[:n]
    gt_segs = binary_segments(gt)
    pd_segs = binary_segments(pd)

    def overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return (a[0] < b[1]) and (b[0] < a[1])

    detected = 0
    true_alarm = 0
    delays: list[float] = []
    for g0, g1 in gt_segs:
        hits = [(p0, p1) for p0, p1 in pd_segs if overlap((g0, g1), (p0, p1))]
        if hits:
            detected += 1
            delays.append(float(max(min(h[0] for h in hits), g0) - g0))
    for p0, p1 in pd_segs:
        if any(overlap((p0, p1), g) for g in gt_segs):
            true_alarm += 1

    precision = float(true_alarm / len(pd_segs)) if pd_segs else 0.0
    recall = float(detected / len(gt_segs)) if gt_segs else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall + 1e-12)) if precision + recall > 0 else 0.0
    return {
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
        "num_gt_events": float(len(gt_segs)),
        "num_pred_events": float(len(pd_segs)),
        "num_detected_events": float(detected),
        "num_true_alarm_events": float(true_alarm),
        "num_missed_events": float(max(len(gt_segs) - detected, 0)),
        "mean_detection_delay": float(np.mean(delays)) if delays else float("nan"),
        "median_detection_delay": float(np.median(delays)) if delays else float("nan"),
    }


def train_lstm_vae(
    model: LSTMVAE,
    loader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    beta_kl: float,
) -> list[dict[str, float]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    history: list[dict[str, float]] = []
    mse = nn.MSELoss(reduction="mean")
    for epoch in range(int(epochs)):
        model.train()
        losses = []
        rec_losses = []
        kl_losses = []
        start = time.time()
        for x in loader:
            x = x.float().to(device, non_blocking=(device.type == "cuda")).transpose(1, 2).contiguous()
            optimizer.zero_grad()
            recon, mu, logvar = model(x)
            rec = mse(recon, x)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            loss = rec + float(beta_kl) * kl
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            rec_losses.append(float(rec.item()))
            kl_losses.append(float(kl.item()))
        row = {
            "epoch": float(epoch + 1),
            "loss": float(np.mean(losses)) if losses else 0.0,
            "rec_loss": float(np.mean(rec_losses)) if rec_losses else 0.0,
            "kl_loss": float(np.mean(kl_losses)) if kl_losses else 0.0,
            "seconds": float(time.time() - start),
        }
        history.append(row)
        print(
            f"Epoch {epoch + 1:03d} | loss={row['loss']:.7f} "
            f"rec={row['rec_loss']:.7f} kl={row['kl_loss']:.7f} "
            f"time={row['seconds']:.2f}s"
        )
    return history


def train_usad(
    model: USAD,
    loader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> list[dict[str, float]]:
    opt1 = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.decoder1.parameters()),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    opt2 = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.decoder2.parameters()),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    mse = nn.MSELoss(reduction="mean")
    history: list[dict[str, float]] = []
    for epoch in range(int(epochs)):
        n_epoch = epoch + 1
        model.train()
        loss1_values = []
        loss2_values = []
        start = time.time()
        for x in loader:
            x = x.float().to(device, non_blocking=(device.type == "cuda")).transpose(1, 2).contiguous()
            x_flat = x.reshape(x.shape[0], -1)

            opt1.zero_grad()
            w1, _, w3 = model(x_flat)
            loss1 = (1.0 / n_epoch) * mse(w1, x_flat) + (1.0 - 1.0 / n_epoch) * mse(w3, x_flat)
            loss1.backward()
            opt1.step()

            opt2.zero_grad()
            _, w2, w3 = model(x_flat)
            loss2 = (1.0 / n_epoch) * mse(w2, x_flat) - (1.0 - 1.0 / n_epoch) * mse(w3, x_flat)
            loss2.backward()
            opt2.step()

            loss1_values.append(float(loss1.item()))
            loss2_values.append(float(loss2.item()))
        row = {
            "epoch": float(n_epoch),
            "loss1": float(np.mean(loss1_values)) if loss1_values else 0.0,
            "loss2": float(np.mean(loss2_values)) if loss2_values else 0.0,
            "seconds": float(time.time() - start),
        }
        history.append(row)
        print(
            f"Epoch {n_epoch:03d} | loss1={row['loss1']:.7f} "
            f"loss2={row['loss2']:.7f} time={row['seconds']:.2f}s"
        )
    return history


@torch.no_grad()
def collect_lstm_vae_scores(model: LSTMVAE, loader, device: torch.device) -> np.ndarray:
    model.eval()
    scores = []
    for x in loader:
        x = x.float().to(device, non_blocking=(device.type == "cuda")).transpose(1, 2).contiguous()
        recon, _, _ = model(x)
        err = torch.mean((recon - x) ** 2, dim=-1)
        scores.append(err.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(scores, axis=0) if scores else np.zeros((0, 0), dtype=np.float32)


@torch.no_grad()
def collect_usad_scores(
    model: USAD,
    loader,
    device: torch.device,
    win_size: int,
    input_dim: int,
    alpha: float,
    beta: float,
) -> np.ndarray:
    model.eval()
    scores = []
    for x in loader:
        x = x.float().to(device, non_blocking=(device.type == "cuda")).transpose(1, 2).contiguous()
        x_flat = x.reshape(x.shape[0], -1)
        w1, _, w3 = model(x_flat)
        e1 = (w1.reshape(-1, win_size, input_dim) - x) ** 2
        e3 = (w3.reshape(-1, win_size, input_dim) - x) ** 2
        err = float(alpha) * e1.mean(dim=-1) + float(beta) * e3.mean(dim=-1)
        scores.append(err.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(scores, axis=0) if scores else np.zeros((0, 0), dtype=np.float32)


def maybe_generate_plots(work_dir: Path, skip_plots: bool) -> None:
    if skip_plots:
        print("[Plot] Skipped (--skip_plots).")
        return
    plot_script = Path(__file__).with_name("plot_acvae_scores.py")
    try:
        subprocess.run([sys.executable, "-B", str(plot_script), "--result_dir", str(work_dir)], check=True)
        print(f"[Plot] Generated figures in {work_dir}")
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
    print(f"[Model] {args.model}")
    print(f"[Data] train={train_scaled.shape}, test={test_scaled.shape}, dim={input_dim}")
    print(f"[Windows] train={len(train_loader.dataset)}, test={len(test_loader.dataset)}")
    print(f"[Device] {device}")
    if device.type == "cuda":
        print(f"[CUDA] {torch.cuda.get_device_name(0)}")

    if args.model == "lstm_vae":
        model = LSTMVAE(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            latent_dim=args.latent_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        ).to(device)
        history = train_lstm_vae(model, train_loader, device, args.epochs, args.lr, args.weight_decay, args.beta_kl)
        train_window_point_scores = collect_lstm_vae_scores(model, train_eval_loader, device)
        test_window_point_scores = collect_lstm_vae_scores(model, test_loader, device)
    else:
        flat_dim = int(args.win_size * input_dim)
        model = USAD(flat_dim=flat_dim, hidden_dim=args.hidden_dim, latent_dim=args.latent_dim, dropout=args.dropout).to(device)
        history = train_usad(model, train_loader, device, args.epochs, args.lr, args.weight_decay)
        train_window_point_scores = collect_usad_scores(
            model, train_eval_loader, device, args.win_size, input_dim, args.usad_alpha, args.usad_beta
        )
        test_window_point_scores = collect_usad_scores(
            model, test_loader, device, args.win_size, input_dim, args.usad_alpha, args.usad_beta
        )

    train_point_scores = merge_window_point_scores(
        train_window_point_scores,
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_train_point),
    )
    test_point_scores = merge_window_point_scores(
        test_window_point_scores,
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_test_point),
    )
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
    train_metrics_point_consecutive = evaluate_binary_predictions(
        y_train_point[:n_train_point],
        train_point_preds_consecutive,
        threshold=threshold_point,
    )
    test_metrics_point_consecutive = evaluate_binary_predictions(
        y_test_point[:n_test_point],
        test_point_preds_consecutive,
        threshold=threshold_point,
    )
    train_event_metrics_point_consecutive = event_level_metrics(
        y_train_point[:n_train_point],
        train_point_preds_consecutive,
    )
    test_event_metrics_point_consecutive = event_level_metrics(
        y_test_point[:n_test_point],
        test_point_preds_consecutive,
    )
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
