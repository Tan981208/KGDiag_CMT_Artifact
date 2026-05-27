"""Post-hoc relation attribution analysis for STP anomaly detection runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


RELATIONS = ("physical_flow", "control_logic", "feedback_signal", "causal_lag")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_dir", required=True, help="Directory containing test_point_relation_attribution.csv.")
    parser.add_argument("--out_dir", default="", help="Output directory. Defaults to result_dir/relation_analysis.")
    parser.add_argument(
        "--expected_events",
        default="",
        help="Optional CSV with start_idx,end_idx,expected_relation for explanation accuracy.",
    )
    return parser.parse_args()


def finite_mean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else 0.0


def safe_metric(fn, y: np.ndarray, score: np.ndarray) -> float:
    try:
        if np.unique(y).size < 2:
            return float("nan")
        return float(fn(y, score))
    except Exception:
        return float("nan")


def binary_segments(bits: np.ndarray) -> list[tuple[int, int]]:
    arr = np.asarray(bits, dtype=np.int32)
    out: list[tuple[int, int]] = []
    i = 0
    while i < arr.size:
        if arr[i] == 0:
            i += 1
            continue
        j = i + 1
        while j < arr.size and arr[j] == 1:
            j += 1
        out.append((i, j))
        i = j
    return out


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


def relation_columns(df: pd.DataFrame) -> dict[str, str]:
    cols = {}
    for rel in RELATIONS:
        name = f"spatial_{rel}_contrib"
        if name in df.columns:
            cols[rel] = name
    if not cols:
        raise ValueError("No spatial relation contribution columns found.")
    return cols


def point_summary(df: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
    y = df["label"].to_numpy(dtype=np.int32)
    pred = df["pred"].to_numpy(dtype=np.int32)
    rows = []
    for rel, col in cols.items():
        values = df[col].to_numpy(dtype=np.float64)
        normal = values[y == 0]
        anomaly = values[y == 1]
        pooled = np.concatenate([normal, anomaly]) if normal.size or anomaly.size else values
        pooled_std = float(np.nanstd(pooled)) if pooled.size else 0.0
        delta = finite_mean(anomaly) - finite_mean(normal)
        rows.append(
            {
                "relation": rel,
                "mean_normal": finite_mean(normal),
                "mean_anomaly": finite_mean(anomaly),
                "delta_anomaly_minus_normal": float(delta),
                "pooled_std": pooled_std,
                "cohens_d_like": float(delta / max(pooled_std, 1e-8)),
                "mean_predicted_alarm": finite_mean(values[pred == 1]),
                "mean_true_positive": finite_mean(values[(pred == 1) & (y == 1)]),
                "roc_auc_label_vs_contrib": safe_metric(roc_auc_score, y, values),
                "pr_auc_label_vs_contrib": safe_metric(average_precision_score, y, values),
            }
        )
    return pd.DataFrame(rows).sort_values("delta_anomaly_minus_normal", ascending=False)


def dominant_distribution(df: pd.DataFrame, subset_name: str, mask: np.ndarray) -> pd.DataFrame:
    sub = df.loc[mask].copy()
    if sub.empty or "dominant_relation" not in sub.columns:
        return pd.DataFrame(columns=["subset", "dominant_relation", "count", "ratio"])
    counts = sub["dominant_relation"].fillna("").astype(str).value_counts()
    total = max(int(counts.sum()), 1)
    return pd.DataFrame(
        {
            "subset": subset_name,
            "dominant_relation": counts.index,
            "count": counts.values.astype(int),
            "ratio": counts.values.astype(float) / float(total),
        }
    )


def load_expected_events(path: str) -> pd.DataFrame:
    if not path:
        return pd.DataFrame()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(p)
    required = {"start_idx", "end_idx", "expected_relation"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Expected event CSV missing columns: {sorted(missing)}")
    return df


def expected_relation_for_segment(expected: pd.DataFrame, start_idx: int, end_idx: int) -> str:
    if expected.empty:
        return ""
    hits = expected[
        (expected["start_idx"].astype(int) < int(end_idx))
        & (expected["end_idx"].astype(int) > int(start_idx))
    ]
    if hits.empty:
        return ""
    return str(hits.iloc[0]["expected_relation"])


def event_summary(df: pd.DataFrame, cols: dict[str, str], expected: pd.DataFrame) -> pd.DataFrame:
    label_bits = df["label"].to_numpy(dtype=np.int32)
    pred_bits = df["pred"].to_numpy(dtype=np.int32)
    pred_segments = binary_segments(pred_bits)
    rows = []
    for kind, segments in (("gt_event", binary_segments(label_bits)), ("pred_event", pred_segments)):
        for local_start, local_end in segments:
            sub = df.iloc[local_start:local_end]
            rel_means = {rel: finite_mean(sub[col].to_numpy(dtype=np.float64)) for rel, col in cols.items()}
            ordered_relations = sorted(rel_means.items(), key=lambda item: item[1], reverse=True)
            dominant = ordered_relations[0][0] if ordered_relations else ""
            relation_rank = {rel: rank + 1 for rank, (rel, _) in enumerate(ordered_relations)}
            start_idx = int(sub["time_idx"].iloc[0]) if "time_idx" in sub.columns and not sub.empty else local_start
            end_idx = int(sub["time_idx"].iloc[-1]) + 1 if "time_idx" in sub.columns and not sub.empty else local_end
            expected_relation = expected_relation_for_segment(expected, start_idx, end_idx)
            expected_rank = int(relation_rank.get(expected_relation, 0)) if expected_relation else 0
            expected_score = float(rel_means.get(expected_relation, 0.0)) if expected_relation else 0.0
            row = {
                "event_type": kind,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "local_start": int(local_start),
                "local_end": int(local_end),
                "length": int(local_end - local_start),
                "label_positive_ratio": finite_mean(sub["label"].to_numpy(dtype=np.float64)),
                "pred_positive_ratio": finite_mean(sub["pred"].to_numpy(dtype=np.float64)),
                "dominant_relation": dominant,
                "expected_relation": expected_relation,
                "expected_match": bool(expected_relation and expected_relation == dominant),
                "expected_top2_match": bool(expected_relation and 0 < expected_rank <= 2),
                "expected_rank": expected_rank,
                "expected_relation_mean_contrib": expected_score,
            }
            for rel, value in rel_means.items():
                row[f"{rel}_mean_contrib"] = float(value)
            if kind == "gt_event":
                row["is_detected"] = any(overlaps((local_start, local_end), seg) for seg in pred_segments)
            else:
                row["is_true_alarm"] = bool(sub["label"].sum() > 0)
            rows.append(row)
    return pd.DataFrame(rows)


def explanation_accuracy_summary(events: pd.DataFrame) -> dict[str, dict[str, float]]:
    if events.empty or "expected_relation" not in events.columns:
        return {}
    out: dict[str, dict[str, float]] = {}
    subsets = {
        "all_expected_events": events[events["expected_relation"].astype(str) != ""],
        "gt_expected_events": events[
            (events["event_type"].astype(str) == "gt_event") & (events["expected_relation"].astype(str) != "")
        ],
        "detected_gt_expected_events": events[
            (events["event_type"].astype(str) == "gt_event")
            & (events["expected_relation"].astype(str) != "")
            & (events.get("is_detected", False).astype(str).str.lower() == "true")
        ],
        "true_alarm_expected_events": events[
            (events["event_type"].astype(str) == "pred_event")
            & (events["expected_relation"].astype(str) != "")
            & (events.get("is_true_alarm", False).astype(str).str.lower() == "true")
        ],
    }
    for name, sub in subsets.items():
        if sub.empty:
            out[name] = {
                "num_events": 0.0,
                "top1_accuracy": float("nan"),
                "top2_accuracy": float("nan"),
                "mean_expected_rank": float("nan"),
            }
            continue
        out[name] = {
            "num_events": float(len(sub)),
            "top1_accuracy": float(sub["expected_match"].astype(bool).mean()),
            "top2_accuracy": float(sub["expected_top2_match"].astype(bool).mean())
            if "expected_top2_match" in sub.columns
            else float("nan"),
            "mean_expected_rank": float(sub["expected_rank"].replace(0, np.nan).mean())
            if "expected_rank" in sub.columns
            else float("nan"),
        }
    return out


def main() -> None:
    args = parse_args()
    result_dir = Path(args.result_dir)
    out_dir = Path(args.out_dir) if args.out_dir else result_dir / "relation_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    attr_path = result_dir / "test_point_relation_attribution.csv"
    if not attr_path.exists():
        raise FileNotFoundError(attr_path)

    df = pd.read_csv(attr_path)
    cols = relation_columns(df)
    expected = load_expected_events(args.expected_events)

    point = point_summary(df, cols)
    y = df["label"].to_numpy(dtype=np.int32)
    pred = df["pred"].to_numpy(dtype=np.int32)
    dist = pd.concat(
        [
            dominant_distribution(df, "all_points", np.ones(len(df), dtype=bool)),
            dominant_distribution(df, "label_anomaly", y == 1),
            dominant_distribution(df, "predicted_alarm", pred == 1),
            dominant_distribution(df, "true_positive", (y == 1) & (pred == 1)),
        ],
        ignore_index=True,
    )
    events = event_summary(df, cols, expected)
    explanation_summary = explanation_accuracy_summary(events)

    point.to_csv(out_dir / "relation_point_summary.csv", index=False)
    dist.to_csv(out_dir / "dominant_relation_distribution.csv", index=False)
    events.to_csv(out_dir / "relation_event_summary.csv", index=False)

    expected_acc = explanation_summary.get("gt_expected_events", {}).get("top1_accuracy", float("nan"))
    report = {
        "result_dir": str(result_dir),
        "num_points": int(len(df)),
        "num_label_anomaly_points": int(y.sum()),
        "num_predicted_alarm_points": int(pred.sum()),
        "relations": list(cols.keys()),
        "dominant_by_delta": str(point.iloc[0]["relation"]) if not point.empty else "",
        "expected_event_relation_accuracy": expected_acc,
        "explanation_accuracy_summary": explanation_summary,
        "outputs": {
            "relation_point_summary": str(out_dir / "relation_point_summary.csv"),
            "dominant_relation_distribution": str(out_dir / "dominant_relation_distribution.csv"),
            "relation_event_summary": str(out_dir / "relation_event_summary.csv"),
        },
    }
    with (out_dir / "relation_attribution_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    readme = [
        "# Relation Attribution Report",
        "",
        "Relation contribution is computed as relation-wise association discrepancy between learned attention and KG prior.",
        "",
        "For each relation r:",
        "",
        "D_r(t) = KL(A_t^r || P^r) + KL(P^r || A_t^r)",
        "",
        "The exported *_contrib columns are calibrated components used by the final anomaly score.",
        "",
        f"Dominant relation by anomaly-normal delta: {report['dominant_by_delta']}",
    ]
    (out_dir / "RELATION_ATTRIBUTION_README.md").write_text("\n".join(readme), encoding="utf-8")

    print(point.to_string(index=False))
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
