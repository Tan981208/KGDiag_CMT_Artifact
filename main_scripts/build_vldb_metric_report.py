"""Build a compact VLDB-style metric report from STP result directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, help="Pairs of name=path or plain paths.")
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def nested(data: dict[str, Any], path: str, default=None):
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def parse_run(text: str) -> tuple[str, Path]:
    if "=" in text:
        name, path = text.split("=", 1)
        return name.strip(), Path(path.strip())
    path = Path(text)
    return path.name, path


def safe_float(value, default: float = float("nan")) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def relation_separability(result_dir: Path) -> tuple[str, float]:
    candidates = [
        result_dir / "relation_analysis" / "relation_point_summary.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        table = pd.read_csv(path)
        if table.empty or "relation" not in table.columns:
            continue
        if "cohens_d_like" in table.columns:
            table["_sep"] = pd.to_numeric(table["cohens_d_like"], errors="coerce").abs()
        elif "delta_anomaly_minus_normal" in table.columns and "pooled_std" in table.columns:
            delta = pd.to_numeric(table["delta_anomaly_minus_normal"], errors="coerce")
            std = pd.to_numeric(table["pooled_std"], errors="coerce").abs().clip(lower=1e-8)
            table["_sep"] = (delta / std).abs()
        else:
            continue
        best = table.sort_values("_sep", ascending=False).iloc[0]
        return str(best["relation"]), safe_float(best["_sep"])
    metrics = load_json(result_dir / "metrics.json")
    ranking = nested(metrics, "relation_point_summary.ranking_by_abs_delta", [])
    if ranking:
        return str(ranking[0].get("relation", "")), safe_float(ranking[0].get("abs_delta"))
    return "", float("nan")


def explanation_metrics(result_dir: Path) -> dict[str, float]:
    report = load_json(result_dir / "relation_analysis" / "relation_attribution_report.json")
    raw = nested(report, "explanation_accuracy_summary.gt_expected_events", {})
    true_alarm = nested(report, "explanation_accuracy_summary.true_alarm_expected_events", {})

    calib = load_json(result_dir / "relation_explanation_calibration" / "relation_explanation_calibration.json")
    if not calib:
        calib = load_json(result_dir / "relation_explanation_calibration_holdout" / "relation_explanation_calibration.json")
    calib_all = calib.get("all_metrics", {})
    if not calib_all and isinstance(calib.get("best"), dict):
        calib_all = calib.get("best", {})
    return {
        "expl_top1_raw": safe_float(raw.get("top1_accuracy")),
        "expl_top2_raw": safe_float(raw.get("top2_accuracy")),
        "expl_rank_raw": safe_float(raw.get("mean_expected_rank")),
        "expl_top1_calibrated": safe_float(calib_all.get("top1_accuracy")),
        "expl_top2_calibrated": safe_float(calib_all.get("top2_accuracy")),
        "expl_rank_calibrated": safe_float(calib_all.get("mean_expected_rank")),
        "true_alarm_expl_top1": safe_float(true_alarm.get("top1_accuracy")),
        "true_alarm_expl_top2": safe_float(true_alarm.get("top2_accuracy")),
    }


def root_cause_metrics(result_dir: Path) -> dict[str, float]:
    summary = load_json(result_dir / "root_cause_analysis" / "root_cause_hitk_summary.json")
    graph_summary = load_json(result_dir / "graph_localization" / "graph_localization_summary.json")
    return {
        "root_hit@3": safe_float(summary.get("hit@3")),
        "root_neighbor_hit@3": safe_float(summary.get("neighbor_hit@3")),
        "root_relation_filtered_hit@3": safe_float(summary.get("relation_filtered_hit@3")),
        "root_relation_filtered_neighbor_hit@3": safe_float(summary.get("relation_filtered_neighbor_hit@3")),
        "root_relation_filtered_mrr": safe_float(summary.get("relation_filtered_mrr")),
        "graph_hit@1": safe_float(graph_summary.get("graph_hit@1")),
        "graph_hit@3": safe_float(graph_summary.get("graph_hit@3")),
        "graph_hit@5": safe_float(graph_summary.get("graph_hit@5")),
        "graph_neighbor_hit@3": safe_float(graph_summary.get("graph_neighbor_hit@3")),
        "graph_stage_hit@3": safe_float(graph_summary.get("graph_stage_hit@3")),
        "graph_ndcg@3": safe_float(graph_summary.get("graph_ndcg@3")),
        "graph_mrr": safe_float(graph_summary.get("graph_mrr")),
        "graph_neighbor_mrr": safe_float(graph_summary.get("graph_neighbor_mrr")),
        "local_hit@3": safe_float(graph_summary.get("local_hit@3")),
        "graph_lift_hit@3": safe_float(graph_summary.get("graph_lift_hit@3")),
    }


def summarize_run(name: str, result_dir: Path) -> dict[str, Any]:
    metrics = load_json(result_dir / "metrics.json")
    event_precision = safe_float(nested(metrics, "test_event_metrics_point_consecutive.event_precision"))
    event_recall = safe_float(nested(metrics, "test_event_metrics_point_consecutive.event_recall"))
    event_f1 = safe_float(nested(metrics, "test_event_metrics_point_consecutive.event_f1"))
    num_pred = safe_float(nested(metrics, "test_event_metrics_point_consecutive.num_pred_events"), 0.0)
    num_true_alarm = safe_float(nested(metrics, "test_event_metrics_point_consecutive.num_true_alarm_events"), 0.0)
    num_gt = safe_float(nested(metrics, "test_event_metrics_point_consecutive.num_gt_events"), 0.0)
    false_alarm_events = max(num_pred - num_true_alarm, 0.0)
    false_alarm_event_rate = false_alarm_events / num_pred if num_pred > 0 else 0.0
    alarm_fragmentation = num_pred / max(num_true_alarm, 1.0)
    raw_mean_delay = safe_float(nested(metrics, "test_event_metrics_point_consecutive.mean_detection_delay"))
    signed_mean_delay = safe_float(
        nested(metrics, "test_event_metrics_point_consecutive.mean_signed_detection_delay"),
        default=raw_mean_delay,
    )
    raw_median_delay = safe_float(nested(metrics, "test_event_metrics_point_consecutive.median_detection_delay"))
    signed_median_delay = safe_float(
        nested(metrics, "test_event_metrics_point_consecutive.median_signed_detection_delay"),
        default=raw_median_delay,
    )
    relation, sep = relation_separability(result_dir)
    row = {
        "run": name,
        "result_dir": str(result_dir),
        "point_f1": safe_float(nested(metrics, "test_metrics_point.f1")),
        "adjusted_point_f1": safe_float(nested(metrics, "test_metrics_point_adjusted.f1")),
        "point_pr_auc": safe_float(nested(metrics, "test_metrics_point.pr_auc")),
        "event_precision": event_precision,
        "event_recall": event_recall,
        "event_f1": event_f1,
        "num_gt_events": num_gt,
        "num_pred_events": num_pred,
        "num_true_alarm_events": num_true_alarm,
        "false_alarm_event_rate": false_alarm_event_rate,
        "alarm_fragmentation": alarm_fragmentation,
        "mean_detection_delay": max(raw_mean_delay, 0.0),
        "median_detection_delay": max(raw_median_delay, 0.0),
        "mean_signed_detection_delay": signed_mean_delay,
        "median_signed_detection_delay": signed_median_delay,
        "early_alarm_ratio": safe_float(nested(metrics, "test_event_metrics_point_consecutive.early_alarm_ratio")),
        "dominant_relation": relation,
        "relation_separability": sep,
        "num_nodes": safe_float(nested(metrics, "graph_summary.num_nodes")),
        "num_edges_or_entries": safe_float(nested(metrics, "graph_summary.num_nonzero_entries")),
    }
    row.update(explanation_metrics(result_dir))
    row.update(root_cause_metrics(result_dir))
    return row


def markdown_table(table: pd.DataFrame, columns: list[str]) -> str:
    def fmt(value) -> str:
        if isinstance(value, float):
            if pd.isna(value):
                return "nan"
            return f"{value:.4f}"
        if value is None:
            return ""
        return str(value)

    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(fmt(row.get(col)) for col in columns) + " |")
    return "\n".join(lines)


def key_claims_markdown(table: pd.DataFrame) -> str:
    lines = ["# VLDB Key Claims", ""]
    if table.empty:
        return "\n".join(lines)

    best_event = table.sort_values("event_f1", ascending=False).iloc[0]
    best_point = table.sort_values("point_f1", ascending=False).iloc[0]
    lines.extend(
        [
            "## Detection",
            "",
            (
                f"- Best event-level run: **{best_event['run']}** with "
                f"Event-F1={safe_float(best_event.get('event_f1')):.4f}, "
                f"Precision={safe_float(best_event.get('event_precision')):.4f}, "
                f"Recall={safe_float(best_event.get('event_recall')):.4f}."
            ),
            (
                f"- Best point-level run: **{best_point['run']}** with "
                f"Point-F1={safe_float(best_point.get('point_f1')):.4f}, "
                f"PR-AUC={safe_float(best_point.get('point_pr_auc')):.4f}."
            ),
            "",
        ]
    )

    graph_rows = table[pd.to_numeric(table.get("graph_hit@3"), errors="coerce").notna()]
    if not graph_rows.empty:
        best_graph = graph_rows.sort_values(["graph_hit@3", "graph_mrr", "event_f1"], ascending=False).iloc[0]
        lines.extend(
            [
                "## Graph Localization",
                "",
                (
                    f"- Best graph localization run: **{best_graph['run']}** with "
                    f"Graph Hit@3={safe_float(best_graph.get('graph_hit@3')):.4f}, "
                    f"Neighbor Hit@3={safe_float(best_graph.get('graph_neighbor_hit@3')):.4f}, "
                    f"Stage Hit@3={safe_float(best_graph.get('graph_stage_hit@3')):.4f}, "
                    f"MRR={safe_float(best_graph.get('graph_mrr')):.4f}."
                ),
                "",
            ]
        )

    low_false_alarm = table.sort_values(["false_alarm_event_rate", "event_f1"], ascending=[True, False]).iloc[0]
    lines.extend(
        [
            "## Operations",
            "",
            (
                f"- Lowest false-alarm event rate among reported runs: **{low_false_alarm['run']}** with "
                f"FalseAlarmEventRate={safe_float(low_false_alarm.get('false_alarm_event_rate')):.4f} and "
                f"AlarmFragmentation={safe_float(low_false_alarm.get('alarm_fragmentation')):.4f}."
            ),
            "",
            "## Notes",
            "",
            "- `mean_detection_delay` is non-negative time-to-detect. `mean_signed_detection_delay` keeps early-alarm direction.",
            "- Re-run post-hoc calibration after the delay patch to populate `early_alarm_ratio` for old result directories.",
            "- Use augmented KG runs to quantify explicit-only vs explicit+causal+implicit graph gains.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in args.runs:
        name, path = parse_run(item)
        if not (path / "metrics.json").exists():
            raise FileNotFoundError(path / "metrics.json")
        rows.append(summarize_run(name, path))
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "vldb_metric_report.csv", index=False)
    with (out_dir / "vldb_metric_report.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False, allow_nan=True)

    md_cols = [
        "run",
        "point_f1",
        "event_f1",
        "event_precision",
        "event_recall",
        "false_alarm_event_rate",
        "alarm_fragmentation",
        "mean_detection_delay",
        "mean_signed_detection_delay",
        "early_alarm_ratio",
        "expl_top1_raw",
        "expl_top1_calibrated",
        "expl_top2_calibrated",
        "graph_hit@3",
        "graph_neighbor_hit@3",
        "graph_stage_hit@3",
        "graph_ndcg@3",
        "graph_mrr",
        "root_relation_filtered_hit@3",
        "root_relation_filtered_neighbor_hit@3",
        "dominant_relation",
        "relation_separability",
        "num_nodes",
    ]
    markdown = markdown_table(table, md_cols)
    (out_dir / "vldb_metric_report.md").write_text(markdown + "\n", encoding="utf-8")

    operational_cols = [
        "run",
        "event_f1",
        "event_precision",
        "event_recall",
        "num_pred_events",
        "num_true_alarm_events",
        "false_alarm_event_rate",
        "alarm_fragmentation",
        "mean_detection_delay",
        "mean_signed_detection_delay",
        "early_alarm_ratio",
    ]
    operational = markdown_table(table, operational_cols)
    table[operational_cols].to_csv(out_dir / "vldb_operational_report.csv", index=False)
    (out_dir / "vldb_operational_report.md").write_text(operational + "\n", encoding="utf-8")
    (out_dir / "vldb_key_claims.md").write_text(key_claims_markdown(table), encoding="utf-8")
    print(markdown)
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
