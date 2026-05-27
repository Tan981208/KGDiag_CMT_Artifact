from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path(r"F:\pythonProject9\KGDiag_CMT_Artifact\data\swat_a12")


def signal_to_id(name: str) -> str:
    token = re.sub(r"[^A-Za-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return f"signal::{token}"


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 4:
        return 0.0
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.nanstd(a) < 1e-8 or np.nanstd(b) < 1e-8:
        return 0.0
    a = (a - np.nanmean(a)) / (np.nanstd(a) + 1e-8)
    b = (b - np.nanmean(b)) / (np.nanstd(b) + 1e-8)
    return float(np.nanmean(a * b))


def best_lagged_corr(x: np.ndarray, y: np.ndarray, max_lag: int) -> tuple[int, float]:
    best_lag = 1
    best_score = 0.0
    for lag in range(1, max_lag + 1):
        score = corr(x[:-lag], y[lag:])
        if abs(score) > abs(best_score):
            best_lag = lag
            best_score = score
    return best_lag, best_score


def lagged_corr_matrices(values: pd.DataFrame, max_lag: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = values.to_numpy(dtype=float)
    arr = np.nan_to_num(arr, nan=np.nanmean(arr))
    arr = (arr - arr.mean(axis=0, keepdims=True)) / (arr.std(axis=0, keepdims=True) + 1e-8)
    n = arr.shape[1]
    best_lag = np.ones((n, n), dtype=int)
    best_corr = np.zeros((n, n), dtype=float)
    zero_corr = (arr.T @ arr) / max(1, arr.shape[0])
    np.fill_diagonal(zero_corr, 1.0)

    for lag in range(1, max_lag + 1):
        left = arr[:-lag]
        right = arr[lag:]
        mat = (left.T @ right) / max(1, len(left))
        update = np.abs(mat) > np.abs(best_corr)
        best_corr[update] = mat[update]
        best_lag[update] = lag

    np.fill_diagonal(best_corr, 0.0)
    return best_lag, best_corr, zero_corr


def load_kept_features(kg_dir: Path) -> list[str]:
    catalog = pd.read_csv(kg_dir / "feature_catalog.csv")
    kept = catalog[catalog["is_kept"].astype(str).str.lower().eq("true")]
    return kept["signal_name"].astype(str).tolist()


def build_edges(root: Path, max_lag: int, top_k: int, min_abs_corr: float, min_gain: float) -> pd.DataFrame:
    kg_dir = root / "kg"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    data = pd.read_csv(root / "swat2026_a12_project9.csv")
    train = data.iloc[int(summary["train_row_start"]) : int(summary["train_row_end"])].copy()

    features = [f for f in load_kept_features(kg_dir) if f in train.columns]
    values = train[features].apply(pd.to_numeric, errors="coerce").ffill().bfill()
    std = values.std(axis=0, ddof=0)
    features = [f for f in features if float(std[f]) > 1e-8]
    values = values[features]

    best_lag, best_corr, zero_corr_mat = lagged_corr_matrices(values, max_lag=max_lag)
    candidates = []
    for src_idx, src in enumerate(features):
        for dst_idx, dst in enumerate(features):
            if src_idx == dst_idx:
                continue
            lag = int(best_lag[src_idx, dst_idx])
            lag_corr = float(best_corr[src_idx, dst_idx])
            zero_corr = float(zero_corr_mat[src_idx, dst_idx])
            reverse_lag = int(best_lag[dst_idx, src_idx])
            reverse_corr = float(best_corr[dst_idx, src_idx])
            gain = abs(lag_corr) - abs(zero_corr)
            direction_margin = abs(lag_corr) - abs(reverse_corr)
            if abs(lag_corr) < min_abs_corr:
                continue
            if gain < min_gain and direction_margin < min_gain:
                continue
            candidates.append(
                {
                    "src_name": src,
                    "dst_name": dst,
                    "src_id": signal_to_id(src),
                    "dst_id": signal_to_id(dst),
                    "lag": int(lag),
                    "weight": float(lag_corr),
                    "confidence": float(min(1.0, max(0.0, abs(lag_corr)))),
                    "zero_lag_corr": float(zero_corr),
                    "reverse_best_lag": int(reverse_lag),
                    "reverse_best_corr": float(reverse_corr),
                    "gain_over_zero": float(gain),
                    "direction_margin": float(direction_margin),
                    "rank_score": float(abs(lag_corr) + 0.5 * max(gain, direction_margin, 0.0)),
                }
            )

    if not candidates:
        return pd.DataFrame()

    cand = pd.DataFrame(candidates)
    cand = cand.sort_values(["rank_score", "confidence"], ascending=False)

    # Keep diverse sources and destinations so the graph shows delayed process structure
    # rather than many near-duplicate edges around a single variable family.
    selected = []
    src_count: dict[str, int] = {}
    dst_count: dict[str, int] = {}
    pair_seen: set[tuple[str, str]] = set()
    for row in cand.to_dict("records"):
        pair = (row["src_id"], row["dst_id"])
        if pair in pair_seen:
            continue
        if src_count.get(row["src_id"], 0) >= 2:
            continue
        if dst_count.get(row["dst_id"], 0) >= 2:
            continue
        selected.append(row)
        pair_seen.add(pair)
        src_count[row["src_id"]] = src_count.get(row["src_id"], 0) + 1
        dst_count[row["dst_id"]] = dst_count.get(row["dst_id"], 0) + 1
        if len(selected) >= top_k:
            break

    edges = []
    for row in selected:
        edge_id = f"edge::{row['src_id'].split('::', 1)[1]}::causal_lag::{row['dst_id'].split('::', 1)[1]}::lag{row['lag']}"
        edges.append(
            {
                "edge_id": edge_id,
                "src_id": row["src_id"],
                "dst_id": row["dst_id"],
                "relation_type": "causal_lag",
                "edge_class": "causal",
                "lag": row["lag"],
                "weight": row["weight"],
                "confidence": row["confidence"],
                "source": "normal_train_lagged_correlation",
                "is_static": False,
                "description": (
                    f"Lagged normal-data dependency: {row['src_name']} at t-{row['lag']} "
                    f"predicts {row['dst_name']} at t; lag_corr={row['weight']:.3f}, "
                    f"zero_lag_corr={row['zero_lag_corr']:.3f}."
                ),
                "src_name": row["src_name"],
                "dst_name": row["dst_name"],
                "zero_lag_corr": row["zero_lag_corr"],
                "reverse_best_lag": row["reverse_best_lag"],
                "reverse_best_corr": row["reverse_best_corr"],
                "gain_over_zero": row["gain_over_zero"],
                "direction_margin": row["direction_margin"],
            }
        )
    return pd.DataFrame(edges)


def write_outputs(root: Path, causal_edges: pd.DataFrame) -> None:
    kg_dir = root / "kg"
    edge_cols = [
        "edge_id",
        "src_id",
        "dst_id",
        "relation_type",
        "edge_class",
        "lag",
        "weight",
        "confidence",
        "source",
        "is_static",
        "description",
    ]
    if causal_edges.empty:
        raise SystemExit("No causal_lag edges satisfied the validation thresholds.")

    causal_out = causal_edges[edge_cols]
    causal_out.to_csv(kg_dir / "edges_causal.csv", index=False)
    causal_edges.to_csv(kg_dir / "edges_causal_validation_report.csv", index=False)

    explicit = pd.read_csv(kg_dir / "edges_explicit.csv")
    implicit = pd.read_csv(kg_dir / "edges_implicit.csv")
    all_edges = pd.concat([explicit[edge_cols], causal_out, implicit[edge_cols]], ignore_index=True)
    all_edges.to_csv(kg_dir / "edges_all.csv", index=False)

    neo4j_edges = all_edges.rename(
        columns={
            "src_id": ":START_ID",
            "dst_id": ":END_ID",
            "relation_type": ":TYPE",
        }
    )
    neo4j_edges.to_csv(kg_dir / "neo4j_edges.csv", index=False)

    summary_path = kg_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["num_causal_edges"] = int(len(causal_out))
    summary["num_total_edges"] = int(len(all_edges))
    summary["causal_lag_source"] = "normal_train_lagged_correlation"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--max-lag", type=int, default=60)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--min-abs-corr", type=float, default=0.72)
    parser.add_argument("--min-gain", type=float, default=0.03)
    args = parser.parse_args()

    edges = build_edges(args.root, args.max_lag, args.top_k, args.min_abs_corr, args.min_gain)
    write_outputs(args.root, edges)
    print(f"wrote causal_lag edges: {len(edges)}")
    print(edges[["src_name", "dst_name", "lag", "weight", "zero_lag_corr", "reverse_best_corr"]].to_string(index=False))


if __name__ == "__main__":
    main()
