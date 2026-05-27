"""SWaT knowledge graph construction utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


STAGE_IDS = ("P1", "P2", "P3", "P4", "P5", "P6")
NODE_COLUMNS = [
    "node_id",
    "display_name",
    "node_type",
    "signal_family",
    "stage_id",
    "entity_class",
    "is_observed",
    "source",
    "description",
]
EDGE_COLUMNS = [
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


def canonical_signal_name(name: object) -> str:
    text = " ".join(str(name).strip().split())
    return text


def slugify(text: str) -> str:
    lowered = canonical_signal_name(text).lower()
    lowered = lowered.replace("%", "pct")
    lowered = re.sub(r"[^a-z0-9]+", "_", lowered)
    return lowered.strip("_")


def make_signal_node_id(signal_name: str) -> str:
    return f"signal::{slugify(signal_name)}"


def make_stage_node_id(stage_id: str) -> str:
    return f"stage::{stage_id.lower()}"


def normalize_stage_headers(values: Iterable[object]) -> list[str | None]:
    stages: list[str | None] = []
    current: str | None = None
    for value in values:
        token = canonical_signal_name(value)
        if re.fullmatch(r"P[1-6]", token):
            current = token
        stages.append(current)
    return stages


def infer_signal_family(signal_name: str) -> str:
    text = canonical_signal_name(signal_name)
    compact = text.replace(" ", "").upper()
    if "STATUS" in text.upper():
        return "status"
    if "STATE" in compact:
        return "state"
    for family in ("AIT", "FIT", "LIT", "DPIT", "PIT", "MV", "LSH", "LSL", "LS", "UV"):
        if compact.startswith(family):
            return family.lower()
    return "other"


def infer_node_type(signal_name: str) -> str:
    family = infer_signal_family(signal_name)
    if family in {"ait", "fit", "lit", "dpit", "pit", "lsh", "lsl", "ls", "uv"}:
        return "sensor"
    if family == "mv":
        return "actuator"
    if family in {"state", "status"}:
        return "state"
    return "signal"


def infer_stage_id(signal_name: str, header_stage: str | None = None) -> str | None:
    if header_stage in STAGE_IDS:
        return header_stage

    compact = canonical_signal_name(signal_name).replace(" ", "").upper()
    stage_match = re.match(r"P([1-6])(?:_|)STATE", compact)
    if stage_match:
        return f"P{stage_match.group(1)}"

    digit_match = re.search(r"(\d+)", compact)
    if digit_match:
        leading = digit_match.group(1)[0]
        if leading in "123456":
            return f"P{leading}"
    return None


def load_swat_feature_catalog(
    file_path: str | Path,
    train_row_start: int = 4,
    train_row_end: int = 8000,
    feature_col_start: int = 1,
    feature_col_end: int = 77,
    remove_zero_var: bool = True,
) -> pd.DataFrame:
    file_path = Path(file_path)
    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)
        signal_names = [canonical_signal_name(v) for v in df.columns[feature_col_start:feature_col_end].tolist()]
        staged_headers = [infer_stage_id(name) for name in signal_names]
    else:
        raw_df = pd.read_excel(file_path, header=None)
        staged_headers = normalize_stage_headers(raw_df.iloc[0, feature_col_start:feature_col_end].tolist())
        signal_names = [canonical_signal_name(v) for v in raw_df.iloc[1, feature_col_start:feature_col_end].tolist()]
        df = pd.read_excel(file_path)

    train_df = df.iloc[train_row_start:train_row_end, feature_col_start:feature_col_end].copy()
    train_df = train_df.replace({"Inactive": 0, "Active": 1}).infer_objects(copy=False)
    train_df = train_df.apply(pd.to_numeric, errors="coerce")
    if train_df.isnull().any().any():
        train_df = train_df.fillna(train_df.mean(numeric_only=True))

    keep_mask = np.ones(len(signal_names), dtype=bool)
    if remove_zero_var:
        keep_mask = train_df.nunique(dropna=False).values > 1
        if not keep_mask.any():
            keep_mask[:] = True

    rows: list[dict] = []
    for offset, signal_name in enumerate(signal_names):
        stage_id = infer_stage_id(signal_name, staged_headers[offset])
        signal_family = infer_signal_family(signal_name)
        node_type = infer_node_type(signal_name)
        rows.append(
            {
                "candidate_index": offset + 1,
                "excel_column_index": feature_col_start + offset,
                "signal_name": signal_name,
                "signal_family": signal_family,
                "node_type": node_type,
                "stage_id": stage_id,
                "is_kept": bool(keep_mask[offset]),
                "source_header_stage": staged_headers[offset],
            }
        )

    return pd.DataFrame(rows)


def build_stage_nodes() -> pd.DataFrame:
    rows = []
    for stage_id in STAGE_IDS:
        rows.append(
            {
                "node_id": make_stage_node_id(stage_id),
                "display_name": stage_id,
                "node_type": "stage",
                "signal_family": "stage",
                "stage_id": stage_id,
                "entity_class": "stage",
                "is_observed": False,
                "source": "engineering_prior",
                "description": f"SWaT process stage {stage_id}.",
            }
        )
    return pd.DataFrame(rows, columns=NODE_COLUMNS)


def build_observed_nodes(feature_catalog: pd.DataFrame) -> pd.DataFrame:
    kept = feature_catalog.loc[feature_catalog["is_kept"]].copy()
    rows = []
    for row in kept.itertuples(index=False):
        rows.append(
            {
                "node_id": make_signal_node_id(row.signal_name),
                "display_name": row.signal_name,
                "node_type": row.node_type,
                "signal_family": row.signal_family,
                "stage_id": row.stage_id,
                "entity_class": "observed_signal",
                "is_observed": True,
                "source": "dataset_preprocessing",
                "description": f"{row.node_type} node retained after SWaT preprocessing.",
            }
        )
    return pd.DataFrame(rows, columns=NODE_COLUMNS)


def _prior_edge_specs() -> list[dict]:
    return [
        {
            "src": "MV 101",
            "dst": "FIT 101",
            "relation_type": "physical_flow",
            "description": "The inlet valve opening governs stage-1 inflow.",
        },
        {
            "src": "FIT 101",
            "dst": "LIT 101",
            "relation_type": "physical_flow",
            "description": "Inlet flow influences stage-1 tank level.",
        },
        {
            "src": "LIT 101",
            "dst": "P1_STATE",
            "relation_type": "feedback_signal",
            "description": "Stage-1 level contributes to stage control state.",
        },
        {
            "src": "P1_STATE",
            "dst": "P101 Status",
            "relation_type": "control_logic",
            "description": "Stage state governs pump status in stage 1.",
        },
        {
            "src": "P101 Status",
            "dst": "FIT 201",
            "relation_type": "physical_flow",
            "description": "Pump status drives transfer into stage 2.",
        },
        {
            "src": "MV201",
            "dst": "FIT 201",
            "relation_type": "control_logic",
            "description": "Valve state shapes stage-2 inflow.",
        },
        {
            "src": "FIT 201",
            "dst": "AIT 201",
            "relation_type": "physical_flow",
            "description": "Influent quality analyzer depends on stage-2 inflow.",
        },
        {
            "src": "FIT 201",
            "dst": "AIT 202",
            "relation_type": "physical_flow",
            "description": "Influent quality analyzer depends on stage-2 inflow.",
        },
        {
            "src": "FIT 201",
            "dst": "AIT 203",
            "relation_type": "physical_flow",
            "description": "Influent quality analyzer depends on stage-2 inflow.",
        },
        {
            "src": "P203 Status",
            "dst": "FIT 201",
            "relation_type": "control_logic",
            "description": "Pump status modulates stage-2 flow delivery.",
        },
        {
            "src": "P205 Status",
            "dst": "FIT 201",
            "relation_type": "control_logic",
            "description": "Pump status modulates stage-2 flow delivery.",
        },
        {
            "src": "FIT 201",
            "dst": "FIT 301",
            "relation_type": "physical_flow",
            "description": "Stage-2 outflow feeds stage 3.",
        },
        {
            "src": "FIT 301",
            "dst": "DPIT 301",
            "relation_type": "physical_flow",
            "description": "Filter flow affects differential pressure.",
        },
        {
            "src": "FIT 301",
            "dst": "LIT 301",
            "relation_type": "physical_flow",
            "description": "Stage-3 inflow contributes to tank level.",
        },
        {
            "src": "FIT 301",
            "dst": "AIT 301",
            "relation_type": "physical_flow",
            "description": "Analyzer is driven by stage-3 process flow.",
        },
        {
            "src": "FIT 301",
            "dst": "AIT 302",
            "relation_type": "physical_flow",
            "description": "Analyzer is driven by stage-3 process flow.",
        },
        {
            "src": "FIT 301",
            "dst": "AIT 303",
            "relation_type": "physical_flow",
            "description": "Analyzer is driven by stage-3 process flow.",
        },
        {
            "src": "LIT 301",
            "dst": "P3_STATE",
            "relation_type": "feedback_signal",
            "description": "Stage-3 level feeds the stage controller state.",
        },
        {
            "src": "P3_STATE",
            "dst": "P301 Status",
            "relation_type": "control_logic",
            "description": "Stage controller state governs pump status.",
        },
        {
            "src": "P301 Status",
            "dst": "FIT 301",
            "relation_type": "control_logic",
            "description": "Pump status affects stage-3 transport flow.",
        },
        {
            "src": "MV 302",
            "dst": "FIT 301",
            "relation_type": "control_logic",
            "description": "Valve state affects stage-3 transport flow.",
        },
        {
            "src": "MV 304",
            "dst": "FIT 301",
            "relation_type": "control_logic",
            "description": "Valve state affects stage-3 transport flow.",
        },
        {
            "src": "AIT 301",
            "dst": "AIT 402",
            "relation_type": "physical_flow",
            "description": "Stage-3 chemistry propagates into stage 4.",
        },
        {
            "src": "FIT 301",
            "dst": "FIT 401",
            "relation_type": "physical_flow",
            "description": "Stage-3 outflow feeds stage 4.",
        },
        {
            "src": "LIT 301",
            "dst": "LIT 401",
            "relation_type": "physical_flow",
            "description": "Hydraulic state propagates from stage 3 to 4.",
        },
        {
            "src": "FIT 401",
            "dst": "FIT 501",
            "relation_type": "physical_flow",
            "description": "Stage-4 outflow feeds stage 5.",
        },
        {
            "src": "FIT 401",
            "dst": "UV401",
            "relation_type": "feedback_signal",
            "description": "Stage-4 flow measurement is used by the UV de-chlorination interlock.",
        },
        {
            "src": "FIT 401",
            "dst": "FIT 502",
            "relation_type": "physical_flow",
            "description": "Stage-4 outflow feeds stage 5.",
        },
        {
            "src": "FIT 401",
            "dst": "FIT 503",
            "relation_type": "physical_flow",
            "description": "Stage-4 outflow feeds stage 5.",
        },
        {
            "src": "FIT 401",
            "dst": "FIT 504",
            "relation_type": "physical_flow",
            "description": "Stage-4 outflow feeds stage 5.",
        },
        {
            "src": "FIT 401",
            "dst": "PIT 501",
            "relation_type": "physical_flow",
            "description": "Flow conditions affect downstream pressure.",
        },
        {
            "src": "FIT 401",
            "dst": "PIT 502",
            "relation_type": "physical_flow",
            "description": "Flow conditions affect downstream pressure.",
        },
        {
            "src": "FIT 401",
            "dst": "PIT 503",
            "relation_type": "physical_flow",
            "description": "Flow conditions affect downstream pressure.",
        },
        {
            "src": "FIT 401",
            "dst": "AIT 501",
            "relation_type": "physical_flow",
            "description": "Stage-5 quality analyzers depend on incoming flow.",
        },
        {
            "src": "FIT 401",
            "dst": "AIT 502",
            "relation_type": "physical_flow",
            "description": "Stage-5 quality analyzers depend on incoming flow.",
        },
        {
            "src": "FIT 401",
            "dst": "AIT 503",
            "relation_type": "physical_flow",
            "description": "Stage-5 quality analyzers depend on incoming flow.",
        },
        {
            "src": "FIT 401",
            "dst": "AIT 504",
            "relation_type": "physical_flow",
            "description": "Stage-5 quality analyzers depend on incoming flow.",
        },
        {
            "src": "FIT 503",
            "dst": "FIT 601",
            "relation_type": "physical_flow",
            "description": "Stage-5 branch flow contributes to stage 6 output.",
        },
        {
            "src": "FIT 504",
            "dst": "FIT 601",
            "relation_type": "physical_flow",
            "description": "Stage-5 branch flow contributes to stage 6 output.",
        },
        {
            "src": "MV 501",
            "dst": "FIT 501",
            "relation_type": "control_logic",
            "description": "RO valve state controls the stage-5 flow path.",
        },
        {
            "src": "MV 501",
            "dst": "FIT 502",
            "relation_type": "control_logic",
            "description": "RO valve state controls the stage-5 branch flow.",
        },
        {
            "src": "P601 Status",
            "dst": "FIT 601",
            "relation_type": "control_logic",
            "description": "Stage-6 pump status controls final outlet flow.",
        },
        {
            "src": "PIT 503",
            "dst": "FIT 601",
            "relation_type": "feedback_signal",
            "description": "Outlet pressure contributes to final flow behavior.",
        },
    ]


def build_explicit_edges(observed_nodes: pd.DataFrame) -> pd.DataFrame:
    name_to_id = {row.display_name: row.node_id for row in observed_nodes.itertuples(index=False)}
    rows: list[dict] = []

    for row in observed_nodes.itertuples(index=False):
        if row.stage_id in STAGE_IDS:
            rows.append(
                {
                    "edge_id": f"edge::{slugify(row.display_name)}::belongs_to::{row.stage_id.lower()}",
                    "src_id": row.node_id,
                    "dst_id": make_stage_node_id(row.stage_id),
                    "relation_type": "belongs_to_stage",
                    "edge_class": "explicit",
                    "lag": 0,
                    "weight": 1.0,
                    "confidence": 1.0,
                    "source": "engineering_prior",
                    "is_static": True,
                    "description": f"{row.display_name} belongs to {row.stage_id}.",
                }
            )

    for idx in range(len(STAGE_IDS) - 1):
        src_stage = STAGE_IDS[idx]
        dst_stage = STAGE_IDS[idx + 1]
        rows.append(
            {
                "edge_id": f"edge::stage::{src_stage.lower()}::{dst_stage.lower()}",
                "src_id": make_stage_node_id(src_stage),
                "dst_id": make_stage_node_id(dst_stage),
                "relation_type": "stage_sequence",
                "edge_class": "explicit",
                "lag": 0,
                "weight": 1.0,
                "confidence": 1.0,
                "source": "engineering_prior",
                "is_static": True,
                "description": f"Nominal process order from {src_stage} to {dst_stage}.",
            }
        )

    for spec in _prior_edge_specs():
        src_id = name_to_id.get(spec["src"])
        dst_id = name_to_id.get(spec["dst"])
        if src_id is None or dst_id is None:
            continue
        rows.append(
            {
                "edge_id": f"edge::{slugify(spec['src'])}::{spec['relation_type']}::{slugify(spec['dst'])}",
                "src_id": src_id,
                "dst_id": dst_id,
                "relation_type": spec["relation_type"],
                "edge_class": "explicit",
                "lag": 0,
                "weight": 1.0,
                "confidence": 0.9,
                "source": "engineering_prior",
                "is_static": True,
                "description": spec["description"],
            }
        )

    return pd.DataFrame(rows, columns=EDGE_COLUMNS)


def empty_edge_frame(edge_class: str, relation_type: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "edge_id": "",
                "src_id": "",
                "dst_id": "",
                "relation_type": relation_type,
                "edge_class": edge_class,
                "lag": 0,
                "weight": 0.0,
                "confidence": 0.0,
                "source": "",
                "is_static": True,
                "description": "",
            }
        ],
        columns=EDGE_COLUMNS,
    ).iloc[0:0]


def validate_edge_frame(frame: pd.DataFrame, edge_class: str, relation_type: str) -> pd.DataFrame:
    if frame.empty:
        return empty_edge_frame(edge_class=edge_class, relation_type=relation_type)

    missing = [col for col in EDGE_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Edge file is missing required columns: {missing}")

    frame = frame.copy()
    frame["edge_class"] = frame["edge_class"].replace("", edge_class).fillna(edge_class)
    frame["relation_type"] = frame["relation_type"].replace("", relation_type).fillna(relation_type)
    frame["lag"] = frame["lag"].fillna(0).astype(int)
    frame["weight"] = frame["weight"].fillna(0.0).astype(float)
    frame["confidence"] = frame["confidence"].fillna(0.0).astype(float)
    frame["is_static"] = frame["is_static"].fillna(True).astype(bool)
    return frame[EDGE_COLUMNS]


def build_schema() -> dict:
    return {
        "graph_name": "SWaT Heterogeneous Knowledge Graph",
        "node_types": [
            {"node_type": "sensor", "description": "Continuous observed sensor signal."},
            {"node_type": "actuator", "description": "Discrete actuator command or valve state."},
            {"node_type": "state", "description": "Controller or pump state variable."},
            {"node_type": "stage", "description": "Process-stage context node."},
        ],
        "edge_classes": [
            {"edge_class": "explicit", "description": "Engineering prior edges from process topology."},
            {"edge_class": "causal", "description": "Lagged causal edges discovered from normal data."},
            {"edge_class": "implicit", "description": "Model-learned latent refinement edges."},
        ],
        "relation_types": [
            {"relation_type": "belongs_to_stage", "edge_class": "explicit"},
            {"relation_type": "stage_sequence", "edge_class": "explicit"},
            {"relation_type": "physical_flow", "edge_class": "explicit"},
            {"relation_type": "control_logic", "edge_class": "explicit"},
            {"relation_type": "feedback_signal", "edge_class": "explicit"},
            {"relation_type": "causal_lag", "edge_class": "causal"},
            {"relation_type": "implicit_learned", "edge_class": "implicit"},
        ],
        "edge_properties": [
            "lag",
            "weight",
            "confidence",
            "source",
            "is_static",
            "description",
        ],
    }


def build_neo4j_node_frame(nodes: pd.DataFrame) -> pd.DataFrame:
    neo = nodes.copy()
    neo = neo.rename(columns={"node_id": ":ID", "node_type": ":LABEL"})
    neo[":LABEL"] = neo[":LABEL"].astype(str)
    return neo[[":ID", "display_name", ":LABEL", "signal_family", "stage_id", "entity_class", "is_observed", "source", "description"]]


def build_neo4j_edge_frame(edges: pd.DataFrame) -> pd.DataFrame:
    neo = edges.copy()
    neo = neo.rename(columns={"src_id": ":START_ID", "dst_id": ":END_ID", "relation_type": ":TYPE"})
    return neo[
        [
            ":START_ID",
            ":END_ID",
            ":TYPE",
            "edge_id",
            "edge_class",
            "lag",
            "weight",
            "confidence",
            "source",
            "is_static",
            "description",
        ]
    ]
