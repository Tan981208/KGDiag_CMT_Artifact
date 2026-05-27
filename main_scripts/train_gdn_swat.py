"""Train a GDN-style graph forecasting baseline for Project9 datasets.

This is a compact implementation of the core GDN idea: learn sensor embeddings,
construct a top-k sensor graph, apply graph attention over temporal node states,
and score anomalies by next-step forecasting error.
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
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--embed_dim", type=int, default=16)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")

    parser.add_argument("--point_score_agg", choices=["mean", "max"], default="mean")
    parser.add_argument("--window_score_agg", choices=["mean", "max"], default="mean")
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


class GDNPredictor(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        hidden_dim: int,
        embed_dim: int,
        topk: int,
        dropout: float,
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.topk = max(1, min(int(topk), int(num_nodes)))
        self.node_embed = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.1)
        self.temporal = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)
        self.q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 2 + embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, 1),
        )
        self.dropout = nn.Dropout(float(dropout))

    def graph_mask(self) -> torch.Tensor:
        emb = nn.functional.normalize(self.node_embed, dim=-1)
        sim = torch.relu(emb @ emb.t())
        _, idx = torch.topk(sim, k=self.topk, dim=-1)
        mask = torch.zeros_like(sim, dtype=torch.bool)
        mask.scatter_(1, idx, True)
        mask.fill_diagonal_(True)
        return mask

    def forward(self, x_hist: torch.Tensor) -> torch.Tensor:
        batch_size, hist_len, num_nodes = x_hist.shape
        node_series = x_hist.permute(0, 2, 1).reshape(batch_size * num_nodes, hist_len, 1)
        _, h_n = self.temporal(node_series)
        h = h_n[-1].reshape(batch_size, num_nodes, -1)

        q = self.q(h)
        k = self.k(h)
        v = self.v(h)
        logits = torch.matmul(q, k.transpose(1, 2)) / np.sqrt(float(q.shape[-1]))
        mask = self.graph_mask().unsqueeze(0).to(logits.device)
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        attn = self.dropout(torch.softmax(logits, dim=-1))
        context = torch.matmul(attn, v)

        emb = self.node_embed.unsqueeze(0).expand(batch_size, -1, -1)
        pred = self.out(torch.cat([h, context, emb], dim=-1)).squeeze(-1)
        return pred


def feature_error_to_window_scores(feature_errors: np.ndarray, agg: str) -> np.ndarray:
    if agg == "max":
        return feature_errors.max(axis=1).astype(np.float32)
    return feature_errors.mean(axis=1).astype(np.float32)


def last_window_scores_to_point_scores(
    window_scores: np.ndarray,
    seq_length: int,
    output_length: int,
) -> np.ndarray:
    scores = np.zeros(int(output_length), dtype=np.float32)
    start = max(int(seq_length) - 1, 0)
    end = min(start + len(window_scores), int(output_length))
    if end > start:
        scores[start:end] = np.asarray(window_scores[: end - start], dtype=np.float32)
    return scores


def train_model(
    model: GDNPredictor,
    loader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> list[dict[str, float]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    mse = nn.MSELoss()
    history: list[dict[str, float]] = []
    for epoch in range(int(epochs)):
        model.train()
        losses = []
        start = time.time()
        for x in loader:
            x = x.float().to(device, non_blocking=(device.type == "cuda")).transpose(1, 2).contiguous()
            x_hist = x[:, :-1, :]
            target = x[:, -1, :]
            optimizer.zero_grad()
            pred = model(x_hist)
            loss = mse(pred, target)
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
def collect_feature_errors(model: GDNPredictor, loader, device: torch.device) -> np.ndarray:
    model.eval()
    rows = []
    for x in loader:
        x = x.float().to(device, non_blocking=(device.type == "cuda")).transpose(1, 2).contiguous()
        pred = model(x[:, :-1, :])
        target = x[:, -1, :]
        err = (pred - target) ** 2
        rows.append(err.detach().cpu().numpy().astype(np.float32))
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
    model = GDNPredictor(
        num_nodes=input_dim,
        hidden_dim=args.hidden_dim,
        embed_dim=args.embed_dim,
        topk=args.topk,
        dropout=args.dropout,
    ).to(device)
    print("[Model] gdn")
    print(f"[Data] train={train_scaled.shape}, test={test_scaled.shape}, dim={input_dim}")
    print(f"[Windows] train={len(train_loader.dataset)}, test={len(test_loader.dataset)}")
    print(f"[Device] {device}")
    if device.type == "cuda":
        print(f"[CUDA] {torch.cuda.get_device_name(0)}")

    history = train_model(model, train_loader, device, args.epochs, args.lr, args.weight_decay)
    train_feature_errors = collect_feature_errors(model, train_eval_loader, device)
    test_feature_errors = collect_feature_errors(model, test_loader, device)
    train_window_scores = feature_error_to_window_scores(train_feature_errors, args.window_score_agg)
    test_window_scores = feature_error_to_window_scores(test_feature_errors, args.window_score_agg)
    train_point_scores = last_window_scores_to_point_scores(train_window_scores, args.win_size, len(y_train_point))
    test_point_scores = last_window_scores_to_point_scores(test_window_scores, args.win_size, len(y_test_point))

    y_train_win = make_window_labels(y_train_point, args.win_size, score_mode="last")
    y_test_win = make_window_labels(y_test_point, args.win_size, score_mode="last")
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
    np.save(work_dir / "train_feature_errors.npy", train_feature_errors.astype(np.float32))
    np.save(work_dir / "test_feature_errors.npy", test_feature_errors.astype(np.float32))
    torch.save(model.state_dict(), work_dir / "gdn.pt")
    with torch.no_grad():
        graph_mask = model.graph_mask().detach().cpu().numpy().astype(np.int32)
    np.save(work_dir / "learned_graph_mask.npy", graph_mask)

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
        "graph_summary": {
            "num_nodes": int(input_dim),
            "topk": int(min(args.topk, input_dim)),
            "num_edges_in_mask": int(graph_mask.sum()),
        },
        "config": {
            **vars(args),
            "backbone": "gdn",
            "score_mode": "last",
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
    print(f"  - {work_dir / 'gdn.pt'}")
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
