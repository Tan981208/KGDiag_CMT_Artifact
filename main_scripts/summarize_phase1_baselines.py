"""Summarize Phase-1 baseline metrics into CSV and Markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(col) for col in df.columns]
    rows = []
    for _, row in df.iterrows():
        rows.append(["" if pd.isna(row[col]) else str(row[col]) for col in df.columns])
    widths = []
    for idx, header in enumerate(headers):
        values = [row[idx] for row in rows]
        widths.append(max([len(header), *(len(value) for value in values)]))
    header_line = "| " + " | ".join(header.ljust(widths[idx]) for idx, header in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[idx] for idx in range(len(headers))) + " |"
    body = [
        "| " + " | ".join(value.ljust(widths[idx]) for idx, value in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body])


def get_nested(data: dict, path: str):
    cur = data
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def collect_rows(result_root: Path) -> list[dict]:
    rows: list[dict] = []
    for metrics_path in sorted(result_root.rglob("metrics.json")):
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rel = metrics_path.relative_to(result_root)
        parts = rel.parts
        dataset = parts[0] if len(parts) >= 3 else metrics.get("config", {}).get("dataset", "")
        baseline = parts[1] if len(parts) >= 3 else metrics.get("config", {}).get("backbone", "")
        row = {
            "dataset": dataset,
            "baseline": baseline,
            "backbone": get_nested(metrics, "config.backbone"),
            "point_f1": get_nested(metrics, "test_metrics_point.f1"),
            "point_precision": get_nested(metrics, "test_metrics_point.precision"),
            "point_recall": get_nested(metrics, "test_metrics_point.recall"),
            "point_roc_auc": get_nested(metrics, "test_metrics_point.roc_auc"),
            "point_pr_auc": get_nested(metrics, "test_metrics_point.pr_auc"),
            "point_consecutive_f1": get_nested(metrics, "test_metrics_point_consecutive.f1"),
            "event_f1": get_nested(metrics, "test_event_metrics_point_consecutive.event_f1"),
            "event_recall": get_nested(metrics, "test_event_metrics_point_consecutive.event_recall"),
            "event_precision": get_nested(metrics, "test_event_metrics_point_consecutive.event_precision"),
            "mean_detection_delay": get_nested(metrics, "test_event_metrics_point_consecutive.mean_detection_delay"),
            "window_f1": get_nested(metrics, "test_metrics_window.f1"),
            "window_roc_auc": get_nested(metrics, "test_metrics_window.roc_auc"),
            "window_pr_auc": get_nested(metrics, "test_metrics_window.pr_auc"),
            "threshold_point": metrics.get("threshold_point"),
            "metrics_path": str(metrics_path),
        }
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_root", required=True)
    parser.add_argument("--out_csv", default="")
    parser.add_argument("--out_md", default="")
    args = parser.parse_args()

    result_root = Path(args.result_root)
    rows = collect_rows(result_root)
    if not rows:
        raise RuntimeError(f"No metrics.json found under {result_root}")
    df = pd.DataFrame(rows)
    sort_cols = [col for col in ["dataset", "baseline"] if col in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    out_csv = Path(args.out_csv) if args.out_csv else result_root / "phase1_baseline_summary.csv"
    out_md = Path(args.out_md) if args.out_md else result_root / "phase1_baseline_summary.md"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    display_cols = [
        "dataset",
        "baseline",
        "point_f1",
        "point_roc_auc",
        "point_pr_auc",
        "point_consecutive_f1",
        "event_f1",
        "event_recall",
        "mean_detection_delay",
    ]
    display = df[[col for col in display_cols if col in df.columns]].copy()
    for col in display.columns:
        if col not in {"dataset", "baseline"}:
            display[col] = pd.to_numeric(display[col], errors="coerce").round(6)
    markdown = dataframe_to_markdown(display)
    out_md.write_text(markdown, encoding="utf-8")
    print(f"[Done] rows={len(df)}")
    print(f"  csv: {out_csv}")
    print(f"  md : {out_md}")
    print(markdown)


if __name__ == "__main__":
    main()
