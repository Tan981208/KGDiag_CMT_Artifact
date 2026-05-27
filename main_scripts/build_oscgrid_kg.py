"""Build an OscGrid-oriented knowledge graph export bundle for project9."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.swat_kg import EDGE_COLUMNS, NODE_COLUMNS, make_signal_node_id, slugify
from modules.utils import save_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build OscGrid KG files.")
    p.add_argument(
        "--split_json",
        type=str,
        default=r"F:\pythonProject9\main_scripts\work_dirs\oscgrid\oscgrid_binary_project9_split.json",
    )
    p.add_argument(
        "--file_path",
        type=str,
        default="",
        help="Optional override csv path. If empty, read from split_json.file_path.",
    )
    p.add_argument("--feature_col_start", type=int, default=-1, help="Optional override.")
    p.add_argument("--feature_col_end", type=int, default=-1, help="Optional override.")
    p.add_argument(
        "--work_dir",
        type=str,
        default=r"F:\pythonProject9\main_scripts\work_dirs\oscgrid_kg",
    )
    p.add_argument(
        "--include_physics_proxy",
        action="store_true",
        help="Add experimental Ohm/KCL/KVL proxy edges. Disabled by default to preserve the ordinary KG.",
    )
    return p.parse_args()


def infer_signal_family(name: str) -> str:
    up = str(name).upper().strip()
    if up.startswith("I"):
        return "current"
    if " BB" in up:
        if up.startswith("UAB") or up.startswith("UBC") or up.startswith("UCA"):
            return "voltage_line_bb"
        return "voltage_phase_bb"
    if " CL" in up:
        if up.startswith("UAB") or up.startswith("UBC") or up.startswith("UCA"):
            return "voltage_line_cl"
        return "voltage_phase_cl"
    if up.startswith("U"):
        return "voltage"
    return "signal"


def infer_stage_id(name: str) -> str:
    up = str(name).upper().strip()
    if " BB" in up:
        return "BUSBAR"
    if " CL" in up:
        return "CABLELINE"
    if up.startswith("I"):
        return "CURRENT"
    return "GRID"


def edge_id(src: str, dst: str, relation_type: str) -> str:
    return f"edge::{slugify(src)}::{slugify(relation_type)}::{slugify(dst)}"


def add_edge(
    rows: list[dict],
    src: str,
    dst: str,
    relation_type: str,
    edge_class: str,
    lag: int,
    weight: float,
    confidence: float,
    source: str,
    is_static: bool,
    description: str,
) -> None:
    if src.startswith("signal::") or src.startswith("stage::"):
        src_id = src
    else:
        src_id = make_signal_node_id(src)
    if dst.startswith("signal::") or dst.startswith("stage::"):
        dst_id = dst
    else:
        dst_id = make_signal_node_id(dst)
    rows.append(
        {
            "edge_id": edge_id(src, dst, relation_type),
            "src_id": src_id,
            "dst_id": dst_id,
            "relation_type": relation_type,
            "edge_class": edge_class,
            "lag": int(lag),
            "weight": float(weight),
            "confidence": float(confidence),
            "source": source,
            "is_static": bool(is_static),
            "description": description,
        }
    )


def make_stage_node_id(stage: str) -> str:
    return f"stage::{slugify(stage)}"


def build_nodes(feature_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    observed_rows = []
    for name in feature_names:
        observed_rows.append(
            {
                "node_id": make_signal_node_id(name),
                "display_name": name,
                "node_type": "sensor",
                "signal_family": infer_signal_family(name),
                "stage_id": infer_stage_id(name),
                "entity_class": "observed_signal",
                "is_observed": True,
                "source": "oscgrid_prior",
                "description": "OscGrid observed channel.",
            }
        )
    observed = pd.DataFrame(observed_rows, columns=NODE_COLUMNS)

    stage_names = ["BUSBAR", "CABLELINE", "CURRENT", "GRID"]
    stage_rows = []
    for stage in stage_names:
        stage_rows.append(
            {
                "node_id": make_stage_node_id(stage),
                "display_name": stage,
                "node_type": "stage",
                "signal_family": "stage",
                "stage_id": stage,
                "entity_class": "stage",
                "is_observed": False,
                "source": "oscgrid_prior",
                "description": f"OscGrid stage context: {stage}.",
            }
        )
    stages = pd.DataFrame(stage_rows, columns=NODE_COLUMNS)
    return observed, stages


def build_edges(feature_names: list[str], include_physics_proxy: bool = False) -> pd.DataFrame:
    edges: list[dict] = []
    feat_set = set(feature_names)

    def present(names: list[str]) -> list[str]:
        return [n for n in names if n in feat_set]

    current = present(["IA", "IB", "IC"])
    phase_bb = present(["UA BB", "UB BB", "UC BB", "UN BB"])
    line_bb = present(["UAB BB", "UBC BB", "UCA BB"])
    phase_cl = present(["UA CL", "UB CL", "UC CL", "UN CL"])
    line_cl = present(["UAB CL", "UBC CL", "UCA CL"])

    def add_complete_graph(nodes: list[str], relation: str, w: float, c: float, desc: str):
        for i in range(len(nodes)):
            for j in range(len(nodes)):
                if i == j:
                    continue
                add_edge(edges, nodes[i], nodes[j], relation, "explicit", 0, w, c, "engineering_prior", True, desc)

    add_complete_graph(current, "physical_flow", 0.95, 0.95, "Three-phase current coupling.")
    add_complete_graph(phase_bb, "physical_flow", 0.90, 0.90, "Busbar phase-voltage coupling.")
    add_complete_graph(phase_cl, "physical_flow", 0.90, 0.90, "Cable-line phase-voltage coupling.")
    add_complete_graph(line_bb, "control_logic", 0.80, 0.80, "Busbar line-voltage coupling.")
    add_complete_graph(line_cl, "control_logic", 0.80, 0.80, "Cable-line line-voltage coupling.")

    # Same-phase transfer between busbar and cable line.
    phase_pairs = [("UA BB", "UA CL"), ("UB BB", "UB CL"), ("UC BB", "UC CL"), ("UN BB", "UN CL")]
    for src, dst in phase_pairs:
        if src in feat_set and dst in feat_set:
            add_edge(
                edges,
                src,
                dst,
                "physical_flow",
                "explicit",
                0,
                1.00,
                0.95,
                "engineering_prior",
                True,
                "Same-phase transfer from busbar to cable line.",
            )
            add_edge(
                edges,
                dst,
                src,
                "feedback_signal",
                "explicit",
                0,
                0.60,
                0.60,
                "engineering_prior",
                True,
                "Feedback from cable line to busbar.",
            )
            add_edge(
                edges,
                src,
                dst,
                "causal_lag",
                "causal",
                1,
                0.70,
                0.70,
                "engineering_prior",
                True,
                "Lagged effect from busbar to cable line.",
            )

    # Map line voltage to phase voltage by topology.
    mappings = {
        "UAB": ("UA", "UB"),
        "UBC": ("UB", "UC"),
        "UCA": ("UC", "UA"),
    }
    for prefix, (a, b) in mappings.items():
        for suffix in ("BB", "CL"):
            line = f"{prefix} {suffix}"
            pa = f"{a} {suffix}"
            pb = f"{b} {suffix}"
            if line in feat_set and pa in feat_set:
                add_edge(
                    edges,
                    pa,
                    line,
                    "control_logic",
                    "explicit",
                    0,
                    0.85,
                    0.85,
                    "engineering_prior",
                    True,
                    "Phase voltage contributes to line voltage.",
                )
                if include_physics_proxy:
                    add_edge(
                        edges,
                        line,
                        pa,
                        "feedback_signal",
                        "explicit",
                        0,
                        1.00,
                        1.00,
                        "physics_proxy",
                        True,
                        "KVL proxy: line voltage reflects phase-voltage difference.",
                    )
                add_edge(
                    edges,
                    line,
                    pa,
                    "feedback_signal",
                    "explicit",
                    0,
                    0.55,
                    0.55,
                    "engineering_prior",
                    True,
                    "Line voltage reflects phase condition.",
                )
            if line in feat_set and pb in feat_set:
                add_edge(
                    edges,
                    pb,
                    line,
                    "control_logic",
                    "explicit",
                    0,
                    0.85,
                    0.85,
                    "engineering_prior",
                    True,
                    "Phase voltage contributes to line voltage.",
                )
                if include_physics_proxy:
                    add_edge(
                        edges,
                        line,
                        pb,
                        "feedback_signal",
                        "explicit",
                        0,
                        1.00,
                        1.00,
                        "physics_proxy",
                        True,
                        "KVL proxy: line voltage reflects phase-voltage difference.",
                    )
                add_edge(
                    edges,
                    line,
                    pb,
                    "feedback_signal",
                    "explicit",
                    0,
                    0.55,
                    0.55,
                    "engineering_prior",
                    True,
                    "Line voltage reflects phase condition.",
                )

    # Current to phase-voltage weak coupling.
    current_to_phase = [("IA", "UA"), ("IB", "UB"), ("IC", "UC")]
    for ic, up in current_to_phase:
        if ic not in feat_set:
            continue
        for suffix in ("BB", "CL"):
            uv = f"{up} {suffix}"
            if uv in feat_set:
                if include_physics_proxy:
                    add_edge(
                        edges,
                        uv,
                        ic,
                        "physical_flow",
                        "explicit",
                        0,
                        0.92,
                        0.80,
                        "physics_proxy",
                        True,
                        "Ohm-law proxy: same-phase voltage constrains current under load/fault conditions.",
                    )
                    add_edge(
                        edges,
                        ic,
                        uv,
                        "physical_flow",
                        "explicit",
                        0,
                        0.88,
                        0.80,
                        "physics_proxy",
                        True,
                        "Ohm-law proxy: same-phase current constrains voltage under load/fault conditions.",
                    )
                add_edge(
                    edges,
                    ic,
                    uv,
                    "feedback_signal",
                    "explicit",
                    0,
                    0.50,
                    0.50,
                    "engineering_prior",
                    True,
                    "Current and voltage co-vary under load/fault conditions.",
                )

    if include_physics_proxy:
        # KCL-style three-phase balance proxies. OscGrid exposes aggregate phase
        # currents rather than directed branch currents, so these are soft balance constraints.
        for src, dst in [("IA", "IB"), ("IB", "IC"), ("IC", "IA")]:
            if src in feat_set and dst in feat_set:
                add_edge(
                    edges,
                    src,
                    dst,
                    "control_logic",
                    "explicit",
                    0,
                    0.78,
                    0.75,
                    "physics_proxy",
                    True,
                    "KCL proxy: three-phase current balance relation.",
                )

        # Neutral-voltage balance proxies: abnormal neutral shifts often indicate
        # phase imbalance or grounding faults.
        for suffix in ("BB", "CL"):
            neutral = f"UN {suffix}"
            if neutral not in feat_set:
                continue
            for phase in (f"UA {suffix}", f"UB {suffix}", f"UC {suffix}"):
                if phase in feat_set:
                    add_edge(
                        edges,
                        neutral,
                        phase,
                        "feedback_signal",
                        "explicit",
                        0,
                        1.00,
                        1.00,
                        "physics_proxy",
                        True,
                        "Neutral voltage reflects phase imbalance under Kirchhoff constraints.",
                    )
                    add_edge(
                        edges,
                        phase,
                        neutral,
                        "control_logic",
                        "explicit",
                        0,
                        0.72,
                        0.70,
                        "physics_proxy",
                        True,
                        "Phase voltage contributes to neutral balance under Kirchhoff constraints.",
                    )

    # Belongs-to-stage edges for Neo4j interpretation.
    for name in feature_names:
        stage = infer_stage_id(name)
        add_edge(
            edges,
            make_signal_node_id(name),
            make_stage_node_id(stage),
            "belongs_to_stage",
            "explicit",
            0,
            1.0,
            1.0,
            "engineering_prior",
            True,
            f"{name} belongs to stage {stage}.",
        )

    # stage sequence
    add_edge(
        edges,
        make_stage_node_id("BUSBAR"),
        make_stage_node_id("CABLELINE"),
        "stage_sequence",
        "explicit",
        0,
        0.8,
        0.8,
        "engineering_prior",
        True,
        "Busbar-side quantities propagate to cable-line side quantities.",
    )

    edge_frame = pd.DataFrame(edges, columns=EDGE_COLUMNS)
    edge_frame = edge_frame.drop_duplicates(subset=["edge_id"], keep="first").reset_index(drop=True)
    return edge_frame


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    split_path = Path(args.split_json)
    if not split_path.exists():
        raise FileNotFoundError(f"split_json not found: {split_path}")
    split = json.loads(split_path.read_text(encoding="utf-8"))

    file_path = args.file_path or split.get("file_path", "")
    if not file_path:
        raise ValueError("No file_path provided and split_json.file_path is empty.")
    data_path = Path(file_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    feature_names = split.get("feature_columns")
    if not feature_names:
        feature_col_start = int(args.feature_col_start if args.feature_col_start >= 0 else split.get("feature_col_start", 1))
        feature_col_end = int(args.feature_col_end if args.feature_col_end >= 0 else split.get("feature_col_end", 0))
        if feature_col_end <= feature_col_start:
            raise ValueError("Invalid feature_col_start/feature_col_end.")
        df_head = pd.read_csv(data_path, nrows=1)
        feature_names = df_head.columns.tolist()[feature_col_start:feature_col_end]

    feature_catalog_rows = []
    for idx, name in enumerate(feature_names):
        feature_catalog_rows.append(
            {
                "candidate_index": int(idx + 1),
                "excel_column_index": int(idx + 1),
                "signal_name": str(name),
                "signal_family": infer_signal_family(name),
                "node_type": "sensor",
                "stage_id": infer_stage_id(name),
                "is_kept": True,
                "source_header_stage": None,
            }
        )
    feature_catalog = pd.DataFrame(feature_catalog_rows)

    observed_nodes, stage_nodes = build_nodes([str(x) for x in feature_names])
    nodes = pd.concat([observed_nodes, stage_nodes], ignore_index=True)[NODE_COLUMNS]
    edges = build_edges([str(x) for x in feature_names], include_physics_proxy=bool(args.include_physics_proxy))[EDGE_COLUMNS]

    nodes.to_csv(work_dir / "nodes.csv", index=False, encoding="utf-8")
    observed_nodes.to_csv(work_dir / "nodes_observed.csv", index=False, encoding="utf-8")
    stage_nodes.to_csv(work_dir / "nodes_stage.csv", index=False, encoding="utf-8")
    feature_catalog.to_csv(work_dir / "feature_catalog.csv", index=False, encoding="utf-8")
    edges.to_csv(work_dir / "edges_all.csv", index=False, encoding="utf-8")
    edges.loc[edges["edge_class"] == "explicit"].to_csv(work_dir / "edges_explicit.csv", index=False, encoding="utf-8")
    edges.loc[edges["edge_class"] == "causal"].to_csv(work_dir / "edges_causal.csv", index=False, encoding="utf-8")

    summary = {
        "graph_name": "OscGrid Knowledge Graph",
        "data_file_path": str(data_path),
        "num_features": int(len(feature_names)),
        "num_nodes_total": int(len(nodes)),
        "num_observed_nodes": int(len(observed_nodes)),
        "num_stage_nodes": int(len(stage_nodes)),
        "num_edges_total": int(len(edges)),
        "edge_relation_counts": edges["relation_type"].value_counts().to_dict(),
        "edge_class_counts": edges["edge_class"].value_counts().to_dict(),
        "include_physics_proxy": bool(args.include_physics_proxy),
        "edge_source_counts": edges["source"].value_counts().to_dict(),
        "node_type_counts": nodes["node_type"].value_counts().to_dict(),
        "signal_family_counts": observed_nodes["signal_family"].value_counts().to_dict(),
        "stage_counts": observed_nodes["stage_id"].value_counts().to_dict(),
    }
    schema = {
        "node_labels": [
            {"node_type": "sensor", "description": "OscGrid analog measurement channel."},
            {"node_type": "stage", "description": "Stage/context node for OscGrid electrical groups."},
        ],
        "edge_types": [
            {"relation_type": "physical_flow", "edge_class": "explicit", "description": "Electrical coupling and Ohm-law proxy edges."},
            {"relation_type": "control_logic", "edge_class": "explicit", "description": "KVL/KCL-style algebraic consistency and phase-balance proxy edges."},
            {"relation_type": "feedback_signal", "edge_class": "explicit", "description": "Reverse/diagnostic reflection edges such as neutral and line-voltage feedback."},
            {"relation_type": "causal_lag", "edge_class": "causal"},
            {"relation_type": "belongs_to_stage", "edge_class": "explicit"},
            {"relation_type": "stage_sequence", "edge_class": "explicit"},
        ],
    }
    save_json(work_dir / "summary.json", summary)
    save_json(work_dir / "schema.json", schema)

    print(f"Saved OscGrid KG bundle to: {work_dir}")
    print(
        f"[Counts] features={summary['num_features']} "
        f"nodes={summary['num_nodes_total']} "
        f"edges={summary['num_edges_total']}"
    )


if __name__ == "__main__":
    main()
