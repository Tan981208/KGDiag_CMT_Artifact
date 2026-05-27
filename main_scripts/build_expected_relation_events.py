"""Build expected relation labels for anomaly interpretation events."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


RELATIONS = ("physical_flow", "control_logic", "feedback_signal", "causal_lag")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interpretation_csv", required=True)
    parser.add_argument("--kg_edges_csv", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--test_row_start", type=int, default=0, help="Offset added to test-local event indices.")
    parser.add_argument("--mode", choices=["kg_projection"], default="kg_projection")
    parser.add_argument("--min_confidence", type=float, default=0.0)
    return parser.parse_args()


def make_signal_node_id(name: str) -> str:
    token = str(name).strip()
    return "signal::" + re.sub(r"[^a-zA-Z0-9_]+", "_", token).strip("_").lower()


def split_csv_list(value) -> list[str]:
    if pd.isna(value):
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]


def feature_names_from_row(row: pd.Series) -> list[str]:
    if "feature_names" in row and str(row.get("feature_names", "")).strip():
        return split_csv_list(row["feature_names"])
    if "feature_ids_1based" in row and str(row.get("feature_ids_1based", "")).strip():
        names = []
        for item in split_csv_list(row["feature_ids_1based"]):
            try:
                names.append(f"metric_{int(item):02d}")
            except Exception:
                pass
        return names
    return []


def relation_scores_for_features(edges: pd.DataFrame, features: list[str]) -> dict[str, float]:
    nodes = {make_signal_node_id(name) for name in features}
    scores = {rel: 0.0 for rel in RELATIONS}
    if not nodes:
        return scores

    src_in = edges["src_id"].astype(str).isin(nodes)
    dst_in = edges["dst_id"].astype(str).isin(nodes)
    internal = edges[src_in & dst_in]
    incident = edges[(src_in | dst_in) & ~(src_in & dst_in)]

    def add(frame: pd.DataFrame, factor: float) -> None:
        for _, edge in frame.iterrows():
            rel = str(edge.get("relation_type", ""))
            if rel not in scores:
                continue
            weight = edge.get("confidence", edge.get("weight", 1.0))
            try:
                weight_value = abs(float(weight))
            except Exception:
                weight_value = 1.0
            scores[rel] += float(factor) * weight_value

    add(internal, 1.0)
    add(incident, 0.25)
    return scores


def dominant_relation(scores: dict[str, float]) -> tuple[str, float, float]:
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ordered or ordered[0][1] <= 0.0:
        return "", 0.0, 0.0
    total = sum(value for _, value in ordered)
    top_rel, top_score = ordered[0]
    second = ordered[1][1] if len(ordered) > 1 else 0.0
    confidence = float(top_score / max(total, 1e-8))
    margin = float((top_score - second) / max(total, 1e-8))
    return top_rel, confidence, margin


def main() -> None:
    args = parse_args()
    events = pd.read_csv(args.interpretation_csv)
    edges = pd.read_csv(args.kg_edges_csv)

    rows = []
    for idx, row in events.iterrows():
        if "start_idx" in row and "end_idx" in row:
            local_start = int(row["start_idx"])
            local_end = int(row["end_idx"])
        else:
            local_start = int(row.get("test_start", row.get("local_start", 0)))
            local_end = int(row.get("test_end_exclusive", row.get("local_end", local_start + 1)))
        features = feature_names_from_row(row)
        scores = relation_scores_for_features(edges, features)
        expected, confidence, margin = dominant_relation(scores)
        if confidence < float(args.min_confidence):
            expected = ""
        out = {
            "event_id": int(idx),
            "start_idx": int(args.test_row_start) + int(local_start),
            "end_idx": int(args.test_row_start) + int(local_end),
            "local_start": int(local_start),
            "local_end": int(local_end),
            "length": int(max(local_end - local_start, 0)),
            "expected_relation": expected,
            "expected_relation_confidence": float(confidence),
            "expected_relation_margin": float(margin),
            "feature_names": ",".join(features),
            "num_features": int(len(features)),
            "label_source": "kg_projection_from_interpretation_features",
        }
        for rel in RELATIONS:
            out[f"{rel}_kg_score"] = float(scores.get(rel, 0.0))
        rows.append(out)

    result = pd.DataFrame(rows)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    summary = {
        "interpretation_csv": str(args.interpretation_csv),
        "kg_edges_csv": str(args.kg_edges_csv),
        "out_csv": str(out_path),
        "num_events": int(len(result)),
        "relation_counts": result["expected_relation"].value_counts(dropna=False).to_dict() if len(result) else {},
        "note": "Expected relation is a weak label obtained by projecting affected features onto KG relation edges.",
    }
    (out_path.with_suffix(".json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(result.to_string(index=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
