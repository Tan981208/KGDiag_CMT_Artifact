"""Train and evaluate Anomaly Transformer on SWaT data.

This implementation follows the official THUML code closely while keeping the
current repo's SWaT preprocessing and output format.
"""

from __future__ import annotations

import argparse
import os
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

from modules.anomaly_transformer import AnomalyTransformer, AnomalyTransformerConfig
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
from train_reconstruction_baseline_swat import event_level_metrics


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def adjust_learning_rate(
    optimizer,
    epoch: int,
    lr_: float,
    decay_every: int,
    decay_gamma: float,
    min_lr: float,
) -> None:
    if decay_every <= 0 or epoch <= 0 or (epoch % decay_every) != 0:
        return
    decay_steps = epoch // decay_every
    lr = max(float(min_lr), float(lr_) * (float(decay_gamma) ** decay_steps))
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    print(f"Updating learning rate to {lr}")


class EarlyStopping:
    def __init__(self, patience: int = 10, verbose: bool = False, delta: float = 0.0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.val_loss2_min = np.inf
        self.delta = delta

    def __call__(self, val_loss: float, val_loss2: float, model: nn.Module, path: Path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, val_loss2, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, val_loss2, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss: float, val_loss2: float, model: nn.Module, path: Path):
        if self.verbose:
            print(
                f"Validation primary loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}); "
                f"aux={val_loss2:.6f}. Saving model ..."
            )
        torch.save(model.state_dict(), path)
        self.val_loss_min = val_loss
        self.val_loss2_min = val_loss2


def parse_args():
    parser = argparse.ArgumentParser(description="Anomaly Transformer on SWaT")

    parser.add_argument("--file_path", type=str,
                        default=r"F:\SWaT Dataset\SWaT.A4 & A5_Jul 2019\SWaT_dataset_Jul 19 v2_label.xlsx")
    parser.add_argument("--train_row_start", type=int, default=4)
    parser.add_argument("--train_row_end", type=int, default=8000)
    parser.add_argument("--test_row_start", type=int, default=8000)
    parser.add_argument("--test_row_end", type=int, default=0)
    parser.add_argument("--feature_col_start", type=int, default=1)
    parser.add_argument("--feature_col_end", type=int, default=77)
    parser.add_argument("--remove_zero_var", action="store_true", default=True)
    parser.add_argument("--sr_clean", action="store_true")
    parser.add_argument("--sr_window", type=int, default=3)
    parser.add_argument("--sr_quantile", type=float, default=0.995)
    parser.add_argument("--sr_replace_window", type=int, default=5)
    parser.add_argument("--scaler_fit", choices=["train", "joint"], default="train")

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--lr_decay_every", type=int, default=5)
    parser.add_argument("--lr_decay_gamma", type=float, default=0.5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--k", type=float, default=3.0)
    parser.add_argument("--win_size", type=int, default=100)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--e_layers", type=int, default=3)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--temperature", type=float, default=50.0)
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
    parser.add_argument("--work_dir", type=str, default=r"F:\pythonProject9\main_scripts\work_dirs\anomaly_transformer")
    return parser.parse_args()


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


def my_kl_loss(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    res = p * (torch.log(p + 1e-4) - torch.log(q + 1e-4))
    return torch.mean(torch.sum(res, dim=-1), dim=1)


def normalize_prior(prior: torch.Tensor) -> torch.Tensor:
    denom = torch.sum(prior, dim=-1, keepdim=True).clamp_min(1e-12)
    return prior / denom


def compute_association_losses(series_list, prior_list) -> tuple[torch.Tensor, torch.Tensor]:
    series_loss = 0.0
    prior_loss = 0.0
    for series, prior in zip(series_list, prior_list):
        norm_prior = normalize_prior(prior)
        series_loss = series_loss + (
            torch.mean(my_kl_loss(series, norm_prior.detach()))
            + torch.mean(my_kl_loss(norm_prior.detach(), series))
        )
        prior_loss = prior_loss + (
            torch.mean(my_kl_loss(norm_prior, series.detach()))
            + torch.mean(my_kl_loss(series.detach(), norm_prior))
        )
    series_loss = series_loss / max(len(prior_list), 1)
    prior_loss = prior_loss / max(len(prior_list), 1)
    return series_loss, prior_loss


@torch.no_grad()
def validate(model: AnomalyTransformer, loader, device: torch.device, k: float) -> tuple[float, float]:
    criterion = nn.MSELoss()
    model.eval()
    loss_1 = []
    loss_2 = []

    for x in loader:
        x = x.float().to(device, non_blocking=(device.type == "cuda"))
        x = x.transpose(1, 2).contiguous()
        output, series, prior, _ = model(x)
        series_loss, prior_loss = compute_association_losses(series, prior)
        rec_loss = criterion(output, x)
        loss_1.append((rec_loss - k * series_loss).item())
        loss_2.append((rec_loss + k * prior_loss).item())

    return float(np.average(loss_1)), float(np.average(loss_2))


@torch.no_grad()
def collect_window_point_scores(
    model: AnomalyTransformer,
    loader,
    device: torch.device,
    temperature: float,
) -> np.ndarray:
    model.eval()
    criterion = nn.MSELoss(reduction="none")
    all_scores = []

    for x in loader:
        x = x.float().to(device, non_blocking=(device.type == "cuda"))
        x = x.transpose(1, 2).contiguous()
        output, series, prior, _ = model(x)

        rec_loss = torch.mean(criterion(x, output), dim=-1)
        series_loss = None
        prior_loss = None
        for layer_series, layer_prior in zip(series, prior):
            norm_prior = normalize_prior(layer_prior)
            layer_series_loss = my_kl_loss(layer_series, norm_prior.detach()) * temperature
            layer_prior_loss = my_kl_loss(norm_prior, layer_series.detach()) * temperature
            series_loss = layer_series_loss if series_loss is None else series_loss + layer_series_loss
            prior_loss = layer_prior_loss if prior_loss is None else prior_loss + layer_prior_loss

        metric = torch.softmax((-series_loss - prior_loss), dim=-1)
        energy = metric * rec_loss
        all_scores.append(energy.detach().cpu().numpy().astype(np.float32))

    if not all_scores:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(all_scores, axis=0)


def aggregate_window_scores(window_point_scores: np.ndarray, agg: str) -> np.ndarray:
    scores = np.asarray(window_point_scores, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError("window_point_scores must be a 2-D array.")
    if agg == "max":
        return scores.max(axis=1).astype(np.float32)
    if agg == "mean":
        return scores.mean(axis=1).astype(np.float32)
    raise ValueError(f"Unsupported agg={agg!r}.")


def apply_adjustment(labels: np.ndarray, preds: np.ndarray) -> np.ndarray:
    gt = np.asarray(labels, dtype=np.int32).copy()
    pred = np.asarray(preds, dtype=np.int32).copy()
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, -1, -1):
                if gt[j] == 0:
                    break
                if pred[j] == 0:
                    pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                if pred[j] == 0:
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
    accuracy = accuracy_score(labels, preds)
    out = evaluate_binary_predictions(labels, preds, threshold=threshold)
    out.update(
        {
        "accuracy": float(accuracy),
        "min_consecutive_points": int(max(min_consecutive_points, 1)),
        "max_gap_points": int(max(max_gap_points, 0)),
        }
    )
    return out


def main():
    args = parse_args()
    set_seed(args.seed)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but the current Python environment has CPU-only PyTorch.")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = work_dir / "anomaly_transformer_checkpoint.pt"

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
        data=train_scaled,
        seq_length=args.win_size,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type == "cuda",
    )
    test_loader = get_window_dataloader(
        data=test_scaled,
        seq_length=args.win_size,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type == "cuda",
    )
    if len(train_loader.dataset) == 0 or len(test_loader.dataset) == 0:
        raise RuntimeError("No windows generated. Check win_size and split settings.")

    input_dim = int(train_scaled.shape[1])
    cfg = AnomalyTransformerConfig(
        win_size=args.win_size,
        enc_in=input_dim,
        c_out=input_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        e_layers=args.e_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        output_attention=True,
    )
    model = AnomalyTransformer(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    early_stopping = EarlyStopping(patience=args.patience, verbose=True, delta=args.min_delta)
    criterion = nn.MSELoss()

    print("[Model] Anomaly Transformer")
    print(f"[Data] train={train_scaled.shape}, test={test_scaled.shape}, dim={input_dim}")
    print(f"[Windows] train={len(train_loader.dataset)}, test={len(test_loader.dataset)}")
    print(f"[Device] {device}")
    if device.type == "cuda":
        print(f"[CUDA] {torch.cuda.get_device_name(0)}")
    print(f"[Config] d_model={args.d_model} n_heads={args.n_heads} e_layers={args.e_layers} d_ff={args.d_ff}")
    print(
        f"[Train] lr={args.lr} epochs={args.epochs} batch_size={args.batch_size} "
        f"k={args.k} patience={args.patience} min_delta={args.min_delta} "
        f"lr_decay_every={args.lr_decay_every}"
    )

    time_now = time.time()
    train_steps = len(train_loader)
    for epoch in range(args.epochs):
        iter_count = 0
        loss1_list = []
        epoch_time = time.time()
        model.train()

        for i, x in enumerate(train_loader):
            optimizer.zero_grad()
            iter_count += 1
            x = x.float().to(device, non_blocking=(device.type == "cuda"))
            x = x.transpose(1, 2).contiguous()

            output, series, prior, _ = model(x)
            series_loss, prior_loss = compute_association_losses(series, prior)
            rec_loss = criterion(output, x)
            loss1 = rec_loss - args.k * series_loss
            loss2 = rec_loss + args.k * prior_loss
            loss1_list.append(loss1.item())

            loss1.backward(retain_graph=True)
            loss2.backward()
            optimizer.step()

            if (i + 1) % 100 == 0:
                speed = (time.time() - time_now) / max(iter_count, 1)
                left_time = speed * ((args.epochs - epoch) * train_steps - i)
                print(f"\tspeed: {speed:.4f}s/iter; left time: {left_time:.4f}s")
                iter_count = 0
                time_now = time.time()

        print(f"Epoch: {epoch + 1} cost time: {time.time() - epoch_time}")
        train_loss = float(np.average(loss1_list)) if loss1_list else 0.0
        vali_loss1, vali_loss2 = validate(model, test_loader, device, args.k)
        print(
            f"Epoch: {epoch + 1}, Steps: {train_steps} | "
            f"Train Loss: {train_loss:.7f} Vali Loss: {vali_loss1:.7f}"
        )
        early_stopping(vali_loss1, vali_loss2, model, checkpoint_path)
        if early_stopping.early_stop:
            print("Early stopping")
            break
        adjust_learning_rate(
            optimizer,
            epoch + 1,
            args.lr,
            args.lr_decay_every,
            args.lr_decay_gamma,
            args.min_lr,
        )

    if checkpoint_path.exists():
        try:
            state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)

    train_window_point_scores = collect_window_point_scores(model, train_loader, device, args.temperature)
    test_window_point_scores = collect_window_point_scores(model, test_loader, device, args.temperature)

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
    test_metrics_point = evaluate_scores(test_point_scores[:n_test_point], y_test_point[:n_test_point], threshold_point)
    train_metrics_point = evaluate_scores(train_point_scores[:n_train_point], y_train_point[:n_train_point], threshold_point)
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
    torch.save(model.state_dict(), work_dir / "anomaly_transformer.pt")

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
        "config": {
            **vars(args),
            "backbone": "anomaly_transformer",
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
    print(f"  - {work_dir / 'anomaly_transformer.pt'}")
    print(f"  - {work_dir / 'train_window_scores.npy'}")
    print(f"  - {work_dir / 'test_window_scores.npy'}")
    print(f"  - {work_dir / 'train_point_scores.npy'}")
    print(f"  - {work_dir / 'test_point_scores.npy'}")
    print(f"  - {work_dir / 'metrics.json'}")
    print("")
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
