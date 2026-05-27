"""Discover lagged causal edges for the SWaT knowledge graph.

This first version uses sparse lagged regression with bootstrap stability
selection on the normal training split. It produces a `edges_causal.csv`
compatible with `build_swat_kg.py`.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoCV
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.dataset import prepare_data
from modules.swat_kg import EDGE_COLUMNS, load_swat_feature_catalog, make_signal_node_id, slugify
from modules.utils import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Discover SWaT lagged causal edges.")
    parser.add_argument(
        "--file_path",
        type=str,
        default=r"F:\SWaT Dataset\SWaT.A4 & A5_Jul 2019\SWaT_dataset_Jul 19 v2_label.xlsx",
    )
    parser.add_argument("--train_row_start", type=int, default=4)
    parser.add_argument("--train_row_end", type=int, default=8000)
    parser.add_argument("--test_row_start", type=int, default=8000)
    parser.add_argument("--feature_col_start", type=int, default=1)
    parser.add_argument("--feature_col_end", type=int, default=77)
    parser.add_argument("--remove_zero_var", action="store_true", default=True)
    parser.add_argument(
        "--keep_zero_var",
        dest="remove_zero_var",
        action="store_false",
        help="Keep train-constant actuator/status signals when discovering edges.",
    )
    parser.add_argument("--sr_clean", action="store_true")
    parser.add_argument("--sr_window", type=int, default=3)
    parser.add_argument("--sr_quantile", type=float, default=0.995)
    parser.add_argument("--sr_replace_window", type=int, default=5)
    parser.add_argument("--scaler_fit", choices=["train", "joint"], default="train")
    parser.add_argument("--method", choices=["lasso", "lagged_corr"], default="lasso")
    parser.add_argument("--max_lag", type=int, default=10)
    parser.add_argument("--alphas", type=str, default="1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--max_iter", type=int, default=8000)
    parser.add_argument("--bootstrap_iters", type=int, default=12)
    parser.add_argument("--sample_fraction", type=float, default=0.8)
    parser.add_argument("--min_confidence", type=float, default=0.6)
    parser.add_argument("--min_weight", type=float, default=0.03)
    parser.add_argument("--top_per_target", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--work_dir",
        type=str,
        default=r"F:\pythonProject9\main_scripts\work_dirs\swat_kg",
    )
    return parser.parse_args()


def parse_alpha_grid(value: str) -> np.ndarray:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise ValueError("At least one alpha value is required.")
    alphas = np.asarray([float(v) for v in parts], dtype=np.float64)
    if np.any(alphas <= 0):
        raise ValueError("All alpha values must be positive.")
    return np.unique(alphas)


def build_lagged_design(data: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1")
    total_steps, dim = data.shape
    if total_steps <= max_lag:
        raise ValueError("Not enough timesteps to build the lagged design matrix.")

    rows = total_steps - max_lag
    x = np.zeros((rows, dim * max_lag), dtype=np.float32)
    for lag in range(1, max_lag + 1):
        start = (lag - 1) * dim
        end = lag * dim
        x[:, start:end] = data[max_lag - lag : total_steps - lag, :]
    y = data[max_lag:, :]
    return x, y


def bootstrap_indices(num_rows: int, sample_fraction: float, rng: np.random.Generator) -> np.ndarray:
    size = max(64, int(num_rows * sample_fraction))
    size = min(size, num_rows)
    return rng.choice(num_rows, size=size, replace=True)


def discover_edges(
    data: np.ndarray,
    signal_names: list[str],
    max_lag: int,
    alphas: np.ndarray,
    cv: int,
    max_iter: int,
    bootstrap_iters: int,
    sample_fraction: float,
    min_confidence: float,
    min_weight: float,
    top_per_target: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    x_raw, y_raw = build_lagged_design(data, max_lag=max_lag)
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    x = x_scaler.fit_transform(x_raw)
    y = y_scaler.fit_transform(y_raw)

    dim = y.shape[1]
    rng = np.random.default_rng(seed)
    effect_sum = np.zeros((dim, dim, max_lag), dtype=np.float64)
    nonzero_count = np.zeros((dim, dim, max_lag), dtype=np.int32)
    alpha_by_target = np.zeros(dim, dtype=np.float64)

    for dst_idx in range(dim):
        target = y[:, dst_idx]
        model_cv = LassoCV(alphas=alphas, cv=cv, max_iter=max_iter, random_state=seed)
        model_cv.fit(x, target)
        alpha = float(model_cv.alpha_)
        alpha_by_target[dst_idx] = alpha
        coef = np.abs(model_cv.coef_).reshape(max_lag, dim).T
        effect_sum[dst_idx] += coef
        nonzero_count[dst_idx] += (coef > 1e-8).astype(np.int32)

        for _ in range(bootstrap_iters):
            sample_idx = bootstrap_indices(x.shape[0], sample_fraction=sample_fraction, rng=rng)
            model = Lasso(alpha=alpha, max_iter=max_iter, random_state=seed)
            model.fit(x[sample_idx], target[sample_idx])
            coef_boot = np.abs(model.coef_).reshape(max_lag, dim).T
            effect_sum[dst_idx] += coef_boot
            nonzero_count[dst_idx] += (coef_boot > 1e-8).astype(np.int32)

    total_runs = bootstrap_iters + 1
    mean_effect = effect_sum / float(total_runs)
    confidence = nonzero_count / float(total_runs)

    score_rows: list[dict] = []
    edge_rows: list[dict] = []

    for dst_idx, dst_name in enumerate(signal_names):
        target_candidates: list[dict] = []
        for src_idx, src_name in enumerate(signal_names):
            if src_idx == dst_idx:
                continue
            best_lag_idx = int(np.argmax(mean_effect[dst_idx, src_idx]))
            weight = float(mean_effect[dst_idx, src_idx, best_lag_idx])
            conf = float(confidence[dst_idx, src_idx, best_lag_idx])
            lag = best_lag_idx + 1
            candidate = {
                "src_name": src_name,
                "dst_name": dst_name,
                "lag": lag,
                "weight": weight,
                "confidence": conf,
                "passes_threshold": bool(conf >= min_confidence and weight >= min_weight),
            }
            score_rows.append(candidate)
            if candidate["passes_threshold"]:
                target_candidates.append(candidate)

        target_candidates.sort(key=lambda item: (-item["confidence"], -item["weight"], item["src_name"]))
        for rank, item in enumerate(target_candidates[:top_per_target], start=1):
            edge_rows.append(
                {
                    "edge_id": f"edge::{slugify(item['src_name'])}::causal_lag_l{item['lag']}::{slugify(item['dst_name'])}",
                    "src_id": make_signal_node_id(item["src_name"]),
                    "dst_id": make_signal_node_id(item["dst_name"]),
                    "relation_type": "causal_lag",
                    "edge_class": "causal",
                    "lag": int(item["lag"]),
                    "weight": float(item["weight"]),
                    "confidence": float(item["confidence"]),
                    "source": "lagged_lasso_bootstrap",
                    "is_static": True,
                    "description": (
                        f"Lagged sparse-regression edge ranked {rank} for target {item['dst_name']} "
                        f"with lag={item['lag']}."
                    ),
                }
            )

    edges = pd.DataFrame(edge_rows, columns=EDGE_COLUMNS)
    if edges.empty:
        edges = pd.DataFrame(columns=EDGE_COLUMNS)

    score_frame = pd.DataFrame(score_rows)
    summary = {
        "method": "lagged_lasso_bootstrap",
        "num_signals": int(dim),
        "max_lag": int(max_lag),
        "bootstrap_iters": int(bootstrap_iters),
        "sample_fraction": float(sample_fraction),
        "min_confidence": float(min_confidence),
        "min_weight": float(min_weight),
        "top_per_target": int(top_per_target),
        "num_edges": int(len(edges)),
        "mean_selected_lag": float(edges["lag"].mean()) if not edges.empty else 0.0,
        "alpha_by_target": {signal_names[i]: float(alpha_by_target[i]) for i in range(dim)},
    }
    return edges, score_frame, summary


def discover_lagged_corr_edges(
    data: np.ndarray,
    signal_names: list[str],
    max_lag: int,
    min_confidence: float,
    min_weight: float,
    top_per_target: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1")
    arr = np.asarray(data, dtype=np.float64)
    if arr.shape[0] <= max_lag:
        raise ValueError("Not enough timesteps to build lagged correlation edges.")
    mean = np.nanmean(arr, axis=0, keepdims=True)
    std = np.nanstd(arr, axis=0, keepdims=True)
    std = np.where(std > 1e-8, std, 1.0)
    z = np.nan_to_num((arr - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    dim = z.shape[1]
    score_rows: list[dict] = []
    edge_rows: list[dict] = []

    lag_corrs: list[np.ndarray] = []
    for lag in range(1, max_lag + 1):
        x = z[max_lag - lag : z.shape[0] - lag, :]
        y = z[max_lag:, :]
        denom = max(x.shape[0] - 1, 1)
        corr = (x.T @ y) / float(denom)
        corr = np.clip(np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
        np.fill_diagonal(corr, 0.0)
        lag_corrs.append(corr)

    abs_stack = np.stack([np.abs(corr) for corr in lag_corrs], axis=2)
    best_lag_idx = np.argmax(abs_stack, axis=2)
    best_weight = np.take_along_axis(abs_stack, best_lag_idx[:, :, None], axis=2).squeeze(axis=2)
    signed_weight = np.zeros_like(best_weight)
    for src_idx in range(dim):
        for dst_idx in range(dim):
            signed_weight[src_idx, dst_idx] = lag_corrs[int(best_lag_idx[src_idx, dst_idx])][src_idx, dst_idx]

    for dst_idx, dst_name in enumerate(signal_names):
        target_candidates: list[dict] = []
        for src_idx, src_name in enumerate(signal_names):
            if src_idx == dst_idx:
                continue
            weight = float(best_weight[src_idx, dst_idx])
            signed = float(signed_weight[src_idx, dst_idx])
            lag = int(best_lag_idx[src_idx, dst_idx] + 1)
            conf = float(weight)
            candidate = {
                "src_name": src_name,
                "dst_name": dst_name,
                "lag": lag,
                "weight": signed,
                "abs_weight": weight,
                "confidence": conf,
                "passes_threshold": bool(conf >= min_confidence and weight >= min_weight),
            }
            score_rows.append(candidate)
            if candidate["passes_threshold"]:
                target_candidates.append(candidate)

        target_candidates.sort(key=lambda item: (-item["confidence"], -abs(float(item["weight"])), item["src_name"]))
        for rank, item in enumerate(target_candidates[:top_per_target], start=1):
            edge_rows.append(
                {
                    "edge_id": f"edge::{slugify(item['src_name'])}::lagged_corr_l{item['lag']}::{slugify(item['dst_name'])}",
                    "src_id": make_signal_node_id(item["src_name"]),
                    "dst_id": make_signal_node_id(item["dst_name"]),
                    "relation_type": "causal_lag",
                    "edge_class": "causal",
                    "lag": int(item["lag"]),
                    "weight": float(item["weight"]),
                    "confidence": float(item["confidence"]),
                    "source": "lagged_correlation",
                    "is_static": True,
                    "description": (
                        f"Lagged correlation edge ranked {rank} for target {item['dst_name']} "
                        f"with lag={item['lag']}."
                    ),
                }
            )

    edges = pd.DataFrame(edge_rows, columns=EDGE_COLUMNS)
    score_frame = pd.DataFrame(score_rows)
    summary = {
        "method": "lagged_correlation",
        "num_signals": int(dim),
        "max_lag": int(max_lag),
        "min_confidence": float(min_confidence),
        "min_weight": float(min_weight),
        "top_per_target": int(top_per_target),
        "num_edges": int(len(edges)),
        "mean_selected_lag": float(edges["lag"].mean()) if not edges.empty else 0.0,
        "mean_selected_confidence": float(edges["confidence"].mean()) if not edges.empty else 0.0,
    }
    return edges, score_frame, summary


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    feature_catalog = load_swat_feature_catalog(
        file_path=args.file_path,
        train_row_start=args.train_row_start,
        train_row_end=args.train_row_end,
        feature_col_start=args.feature_col_start,
        feature_col_end=args.feature_col_end,
        remove_zero_var=args.remove_zero_var,
    )
    kept_signals = feature_catalog.loc[feature_catalog["is_kept"], "signal_name"].tolist()

    train_scaled, _ = prepare_data(
        file_path=args.file_path,
        train_row_start=args.train_row_start,
        train_row_end=args.train_row_end,
        test_row_start=args.test_row_start,
        feature_col_start=args.feature_col_start,
        feature_col_end=args.feature_col_end,
        remove_zero_var=args.remove_zero_var,
        sr_clean=args.sr_clean,
        sr_window=args.sr_window,
        sr_quantile=args.sr_quantile,
        sr_replace_window=args.sr_replace_window,
        scaler_fit=args.scaler_fit,
    )

    if args.method == "lagged_corr":
        edges, score_frame, summary = discover_lagged_corr_edges(
            data=train_scaled,
            signal_names=kept_signals,
            max_lag=args.max_lag,
            min_confidence=args.min_confidence,
            min_weight=args.min_weight,
            top_per_target=args.top_per_target,
        )
    else:
        edges, score_frame, summary = discover_edges(
            data=train_scaled,
            signal_names=kept_signals,
            max_lag=args.max_lag,
            alphas=parse_alpha_grid(args.alphas),
            cv=args.cv,
            max_iter=args.max_iter,
            bootstrap_iters=args.bootstrap_iters,
            sample_fraction=args.sample_fraction,
            min_confidence=args.min_confidence,
            min_weight=args.min_weight,
            top_per_target=args.top_per_target,
            seed=args.seed,
        )

    edges.to_csv(work_dir / "edges_causal.csv", index=False, encoding="utf-8")
    score_frame.to_csv(work_dir / "causal_edge_scores.csv", index=False, encoding="utf-8")
    save_json(work_dir / "causal_summary.json", summary)

    print(f"Saved causal edges to: {work_dir / 'edges_causal.csv'}")
    print(f"[Counts] observed_signals={len(kept_signals)} causal_edges={len(edges)}")


if __name__ == "__main__":
    main()
