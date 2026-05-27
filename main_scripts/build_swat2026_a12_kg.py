"""Build a SWaT2026 A12 KG bundle from the prepared Project9 CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.swat_kg import (
    EDGE_COLUMNS,
    NODE_COLUMNS,
    build_explicit_edges,
    build_neo4j_edge_frame,
    build_neo4j_node_frame,
    build_observed_nodes,
    build_schema,
    build_stage_nodes,
    infer_node_type,
    infer_signal_family,
    infer_stage_id,
    make_signal_node_id,
    slugify,
)
from modules.utils import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file_path",
        default=r"F:\pythonProject9\main_scripts\work_dirs\swat2026_a12\swat2026_a12_project9.csv",
    )
    parser.add_argument("--train_row_start", type=int, default=0)
    parser.add_argument("--train_row_end", type=int, default=10800)
    parser.add_argument("--feature_col_start", type=int, default=1)
    parser.add_argument("--feature_col_end", type=int, default=87)
    parser.add_argument("--remove_zero_var", action="store_true", default=True)
    parser.add_argument("--min_abs_corr", type=float, default=0.55)
    parser.add_argument("--top_per_node", type=int, default=3)
    parser.add_argument(
        "--work_dir",
        default=r"F:\pythonProject9\main_scripts\work_dirs\swat2026_a12\kg",
    )
    return parser.parse_args()


def robust_corr(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float64)
    arr = arr - np.nanmedian(arr, axis=0, keepdims=True)
    scale = np.nanmedian(np.abs(arr), axis=0, keepdims=True)
    std = np.nanstd(arr, axis=0, keepdims=True)
    denom = np.where(scale > 1e-8, 1.4826 * scale, std)
    denom = np.where(denom > 1e-8, denom, 1.0)
    z = np.clip(arr / denom, -6.0, 6.0)
    corr = np.corrcoef(z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)
    return corr


def load_feature_catalog(args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(args.file_path)
    feature_names = [str(c).strip() for c in df.columns[args.feature_col_start : args.feature_col_end].tolist()]
    train_df = df.iloc[args.train_row_start : args.train_row_end, args.feature_col_start : args.feature_col_end].copy()
    train_df = train_df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    keep_mask = np.ones(len(feature_names), dtype=bool)
    if args.remove_zero_var:
        keep_mask = train_df.nunique(dropna=False).to_numpy() > 1
        if not keep_mask.any():
            keep_mask[:] = True

    rows = []
    for idx, signal_name in enumerate(feature_names):
        rows.append(
            {
                "candidate_index": int(idx + 1),
                "excel_column_index": int(args.feature_col_start + idx),
                "signal_name": signal_name,
                "signal_family": infer_signal_family(signal_name),
                "node_type": infer_node_type(signal_name),
                "stage_id": infer_stage_id(signal_name),
                "is_kept": bool(keep_mask[idx]),
                "source_header_stage": None,
            }
        )
    return pd.DataFrame(rows), train_df.loc[:, keep_mask].to_numpy(dtype=np.float32)


def build_implicit_edges(data: np.ndarray, observed_nodes: pd.DataFrame, min_abs_corr: float, top_per_node: int) -> pd.DataFrame:
    if data.shape[1] <= 1:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    corr = robust_corr(data)
    names = observed_nodes["display_name"].astype(str).tolist()
    node_ids = observed_nodes["node_id"].astype(str).tolist()
    stages = observed_nodes["stage_id"].fillna("").astype(str).tolist()
    rows = []
    seen: set[tuple[int, int]] = set()
    for i in range(corr.shape[0]):
        candidates = np.argsort(-np.abs(corr[i]))
        added = 0
        for j in candidates:
            if i == j or abs(float(corr[i, j])) < float(min_abs_corr):
                continue
            a, b = sorted((int(i), int(j)))
            if (a, b) in seen:
                continue
            seen.add((a, b))
            rel = "implicit_learned"
            same_stage = stages[i] and stages[i] == stages[j]
            confidence = min(1.0, abs(float(corr[i, j])) + (0.05 if same_stage else 0.0))
            rows.append(
                {
                    "edge_id": f"edge::{slugify(names[i])}::{rel}::{slugify(names[j])}",
                    "src_id": node_ids[i],
                    "dst_id": node_ids[j],
                    "relation_type": rel,
                    "edge_class": "implicit",
                    "lag": 0,
                    "weight": float(corr[i, j]),
                    "confidence": float(confidence),
                    "source": "normal_train_correlation",
                    "is_static": False,
                    "description": f"Robust normal-train correlation between {names[i]} and {names[j]}.",
                }
            )
            added += 1
            if added >= int(top_per_node):
                break
    return pd.DataFrame(rows, columns=EDGE_COLUMNS)


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    feature_catalog, train_values = load_feature_catalog(args)
    observed_nodes = build_observed_nodes(feature_catalog)
    stage_nodes = build_stage_nodes()
    nodes = pd.concat([observed_nodes, stage_nodes], ignore_index=True)[NODE_COLUMNS]

    explicit_edges = build_explicit_edges(observed_nodes)
    implicit_edges = build_implicit_edges(train_values, observed_nodes, args.min_abs_corr, args.top_per_node)
    edges = pd.concat([explicit_edges, implicit_edges], ignore_index=True)[EDGE_COLUMNS]

    nodes.to_csv(work_dir / "nodes.csv", index=False, encoding="utf-8")
    observed_nodes.to_csv(work_dir / "nodes_observed.csv", index=False, encoding="utf-8")
    stage_nodes.to_csv(work_dir / "nodes_stage.csv", index=False, encoding="utf-8")
    feature_catalog.to_csv(work_dir / "feature_catalog.csv", index=False, encoding="utf-8")
    explicit_edges.to_csv(work_dir / "edges_explicit.csv", index=False, encoding="utf-8")
    implicit_edges.to_csv(work_dir / "edges_implicit.csv", index=False, encoding="utf-8")
    pd.DataFrame(columns=EDGE_COLUMNS).to_csv(work_dir / "edges_causal.csv", index=False, encoding="utf-8")
    edges.to_csv(work_dir / "edges_all.csv", index=False, encoding="utf-8")
    build_neo4j_node_frame(nodes).to_csv(work_dir / "neo4j_nodes.csv", index=False, encoding="utf-8")
    build_neo4j_edge_frame(edges).to_csv(work_dir / "neo4j_edges.csv", index=False, encoding="utf-8")
    save_json(work_dir / "schema.json", build_schema())

    summary = {
        "graph_name": "SWaT2026 A12 KG",
        "file_path": str(args.file_path),
        "num_candidate_signals": int(len(feature_catalog)),
        "num_observed_signal_nodes": int(len(observed_nodes)),
        "num_stage_nodes": int(len(stage_nodes)),
        "num_explicit_edges": int(len(explicit_edges)),
        "num_implicit_edges": int(len(implicit_edges)),
        "num_total_edges": int(len(edges)),
        "remove_zero_var": bool(args.remove_zero_var),
    }
    save_json(work_dir / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
