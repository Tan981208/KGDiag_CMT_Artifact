"""Build a data-driven SMD feature graph for the project9 STP pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.swat_kg import EDGE_COLUMNS, NODE_COLUMNS, make_signal_node_id, slugify


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source_dir",
        type=str,
        default=r"F:\Omnianomaly\OmniAnomaly-master\ServerMachineDataset",
    )
    parser.add_argument(
        "--work_dir",
        type=str,
        default=r"F:\pythonProject9\main_scripts\work_dirs\smd_kg",
    )
    parser.add_argument("--machine", type=str, default="all", help="Machine id or all.")
    parser.add_argument("--max_machines", type=int, default=0)
    parser.add_argument("--max_rows_per_machine", type=int, default=20000)
    parser.add_argument("--top_k", type=int, default=6)
    parser.add_argument("--min_abs_corr", type=float, default=0.35)
    parser.add_argument("--strong_abs_corr", type=float, default=0.75)
    return parser.parse_args()


def machine_id(path: Path) -> str:
    return path.stem


def list_machines(source_dir: Path, selected: str, max_machines: int) -> list[str]:
    machines = sorted(machine_id(p) for p in (source_dir / "train").glob("*.txt"))
    if selected.lower() != "all":
        if selected not in machines:
            raise FileNotFoundError(f"Machine {selected!r} not found under {source_dir / 'train'}.")
        return [selected]
    if max_machines > 0:
        machines = machines[: int(max_machines)]
    return machines


def load_train_sample(path: Path, max_rows: int) -> np.ndarray:
    arr = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if max_rows > 0 and len(arr) > max_rows:
        idx = np.linspace(0, len(arr) - 1, int(max_rows), dtype=np.int64)
        arr = arr[idx]
    return arr


def metric_group(index: int) -> str:
    return f"G{(index // 10) + 1}"


def build_nodes(feature_names: list[str]) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(feature_names):
        group = metric_group(i)
        rows.append(
            {
                "node_id": make_signal_node_id(name),
                "display_name": name,
                "node_type": "sensor",
                "signal_family": "smd_metric",
                "stage_id": group,
                "entity_class": "observed_signal",
                "is_observed": True,
                "source": "smd_data_driven",
                "description": f"SMD anonymous server metric {i + 1}; group {group} is an index bucket, not a physical subsystem.",
            }
        )
    return pd.DataFrame(rows, columns=NODE_COLUMNS)


def edge_id(src: str, dst: str, relation: str) -> str:
    return f"edge::{slugify(src)}::{slugify(relation)}::{slugify(dst)}"


def relation_from_corr(corr: float, strong_abs_corr: float) -> str:
    abs_corr = abs(float(corr))
    if abs_corr >= float(strong_abs_corr):
        return "control_logic"
    if corr >= 0:
        return "physical_flow"
    return "feedback_signal"


def build_edges(feature_names: list[str], corr: np.ndarray, top_k: int, min_abs_corr: float, strong_abs_corr: float) -> pd.DataFrame:
    rows: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    n = len(feature_names)
    for src_idx in range(n):
        scores = []
        for dst_idx in range(n):
            if src_idx == dst_idx:
                continue
            value = float(corr[src_idx, dst_idx])
            if not np.isfinite(value) or abs(value) < float(min_abs_corr):
                continue
            scores.append((abs(value), value, dst_idx))
        scores.sort(reverse=True, key=lambda item: item[0])
        for _, value, dst_idx in scores[: int(top_k)]:
            src = feature_names[src_idx]
            dst = feature_names[dst_idx]
            relation = relation_from_corr(value, strong_abs_corr)
            key = (src, dst, relation)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "edge_id": edge_id(src, dst, relation),
                    "src_id": make_signal_node_id(src),
                    "dst_id": make_signal_node_id(dst),
                    "relation_type": relation,
                    "edge_class": "explicit",
                    "lag": 0,
                    "weight": float(value),
                    "confidence": float(min(max(abs(value), 0.0), 1.0)),
                    "source": "smd_train_correlation",
                    "is_static": True,
                    "description": "Data-driven SMD metric dependency from normal training correlation.",
                }
            )
    return pd.DataFrame(rows, columns=EDGE_COLUMNS)


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    machines = list_machines(source_dir, args.machine, args.max_machines)
    samples = [load_train_sample(source_dir / "train" / f"{machine}.txt", args.max_rows_per_machine) for machine in machines]
    if not samples:
        raise RuntimeError("No training samples loaded.")
    dim = samples[0].shape[1]
    if any(sample.shape[1] != dim for sample in samples):
        raise RuntimeError("SMD machine feature dimensions are inconsistent.")

    data = np.vstack(samples).astype(np.float64, copy=False)
    feature_names = [f"metric_{i:02d}" for i in range(1, dim + 1)]
    corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

    nodes = build_nodes(feature_names)
    edges = build_edges(feature_names, corr, args.top_k, args.min_abs_corr, args.strong_abs_corr)
    nodes.to_csv(work_dir / "nodes.csv", index=False)
    edges.to_csv(work_dir / "edges_all.csv", index=False)
    pd.DataFrame(corr, index=feature_names, columns=feature_names).to_csv(work_dir / "feature_correlation.csv")

    summary = {
        "source_dir": str(source_dir),
        "machines": machines,
        "num_machines": len(machines),
        "num_features": dim,
        "num_nodes": int(len(nodes)),
        "num_edges": int(len(edges)),
        "top_k": int(args.top_k),
        "min_abs_corr": float(args.min_abs_corr),
        "strong_abs_corr": float(args.strong_abs_corr),
        "relation_counts": edges["relation_type"].value_counts().to_dict() if len(edges) else {},
        "note": "SMD has anonymous metrics, so this KG is data-driven correlation structure from normal train data.",
    }
    (work_dir / "kg_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved SMD KG to: {work_dir}")
    print(f"nodes={len(nodes)} edges={len(edges)} relations={summary['relation_counts']}")


if __name__ == "__main__":
    main()
