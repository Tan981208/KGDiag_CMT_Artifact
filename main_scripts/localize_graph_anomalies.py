"""Graph-aware anomaly localization for STP result directories.

This post-hoc evaluator turns event-level feature deviations into graph
root-cause rankings by diffusing anomaly evidence over the exported KG.
It is intentionally separate from training so existing runs can be
re-evaluated without retraining the detector.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.swat_kg import make_signal_node_id


RELATION_SCALE = {
    "physical_flow": 1.00,
    "control_logic": 0.95,
    "feedback_signal": 0.90,
    "causal_lag": 0.85,
    "belongs_to_stage": 0.45,
    "stage_sequence": 0.35,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--expected_events", required=True)
    parser.add_argument("--data_file", default="")
    parser.add_argument("--kg_dir", default="")
    parser.add_argument("--out_dir", default="")
    parser.add_argument("--topk", default="1,3,5,10")
    parser.add_argument("--restart", type=float, default=0.35)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--graph_weight", type=float, default=0.65)
    parser.add_argument("--local_weight", type=float, default=0.35)
    parser.add_argument("--relation_boost", type=float, default=1.75)
    parser.add_argument("--secondary_relation_boost", type=float, default=1.25)
    parser.add_argument("--relation_node_prior", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict_relation_prior", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stage_boost", type=float, default=1.10)
    parser.add_argument("--implicit_scale", type=float, default=1.0)
    parser.add_argument("--undirected", action="store_true", default=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")


def compact(text: Any) -> str:
    return re.sub(r"[^A-Z0-9]+", "", str(text).upper())


def parse_topk(text: str) -> list[int]:
    out = [int(item.strip()) for item in str(text).split(",") if item.strip()]
    return sorted(set(k for k in out if k > 0)) or [1, 3, 5]


def split_relations(value: Any) -> set[str]:
    return {item.strip() for item in str(value or "").split(",") if item.strip()}


def load_feature_values(data_file: Path, cfg: dict[str, Any], feature_catalog: pd.DataFrame) -> pd.DataFrame:
    feature_col_start = int(cfg.get("feature_col_start", 1))
    feature_col_end = int(cfg.get("feature_col_end", 77))
    if str(data_file).lower().endswith(".csv"):
        df = pd.read_csv(data_file)
    else:
        df = pd.read_excel(data_file)
    values = df.iloc[:, feature_col_start:feature_col_end].copy()
    values = values.replace({"Inactive": 0, "Active": 1, "Bad Input": 0}).infer_objects(copy=False)
    values = values.apply(pd.to_numeric, errors="coerce")
    if values.isnull().any().any():
        values = values.fillna(values.mean(numeric_only=True)).fillna(0.0)
    names = feature_catalog["signal_name"].astype(str).tolist()
    if len(names) == values.shape[1]:
        values.columns = names
    return values


def target_names_from_attack_point(attack_point: str, feature_names: list[str]) -> list[str]:
    alias_to_name = {compact(name): name for name in feature_names}
    out: list[str] = []
    for token in re.split(r"[,;/]+", str(attack_point)):
        key = compact(token)
        if not key:
            continue
        candidates = [key]
        if re.fullmatch(r"P\d{3}", key):
            candidates.extend([key + "STATUS", key + "STATE"])
        for candidate in candidates:
            name = alias_to_name.get(candidate)
            if name and name not in out:
                out.append(name)
                break
    return out


def event_deviation_scores(
    values: pd.DataFrame,
    train_start: int,
    train_end: int,
    event_start: int,
    event_end: int,
) -> pd.DataFrame:
    train = values.iloc[train_start:train_end].copy()
    event = values.iloc[event_start:event_end].copy()
    train_mean = train.mean(numeric_only=True)
    train_std = train.std(numeric_only=True).replace(0, np.nan)
    global_std = values.std(numeric_only=True).replace(0, np.nan)
    scale = train_std.fillna(global_std).fillna(1.0).replace(0, 1.0)
    z = ((event - train_mean) / scale).abs()
    max_abs_z = z.max(axis=0).fillna(0.0)
    mean_abs_z = z.mean(axis=0).fillna(0.0)
    delta_abs_z = ((event.mean(numeric_only=True) - train_mean) / scale).abs().fillna(0.0)
    table = pd.DataFrame(
        {
            "signal_name": max_abs_z.index.astype(str),
            "local_score": max_abs_z.to_numpy(dtype=float),
            "mean_abs_z": mean_abs_z.to_numpy(dtype=float),
            "delta_abs_z": delta_abs_z.to_numpy(dtype=float),
        }
    )
    return table


def normalized(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.maximum(arr, 0.0)
    max_value = float(arr.max()) if arr.size else 0.0
    if max_value <= 0:
        return np.zeros_like(arr, dtype=np.float64)
    return arr / max_value


def relation_node_prior(node_type: str, signal_family: str, relation: str, strict: bool = False) -> float:
    node_type = str(node_type).lower()
    family = str(signal_family).lower()
    relation = str(relation).lower()
    if strict:
        if relation == "control_logic":
            if node_type == "actuator" or family in {"mv", "uv"}:
                return 2.50
            if family == "status":
                return 1.75
            if family == "state":
                return 0.25
            if node_type == "sensor":
                return 0.25
            return 0.70
        if relation == "feedback_signal":
            if family in {"lit", "ait", "pit", "dpit", "lsh", "lsl", "ls"}:
                return 2.50
            if family == "fit":
                return 0.70
            if node_type in {"actuator", "state"} or family in {"mv", "status", "state", "uv"}:
                return 0.25
            if node_type == "sensor":
                return 1.25
            return 0.80
        if relation == "physical_flow":
            if family in {"fit", "lit", "pit", "dpit"}:
                return 1.60
            if family in {"mv", "status"}:
                return 1.10
            if family == "state":
                return 0.35
            return 0.90
    if relation == "control_logic":
        if node_type == "actuator" or family in {"mv", "status", "uv"}:
            return 1.35
        if family == "state":
            return 0.75
        return 0.60
    if relation == "feedback_signal":
        if node_type == "sensor" or family in {"fit", "lit", "ait", "pit", "dpit", "lsh", "lsl", "ls"}:
            return 1.25
        return 0.75
    if relation == "physical_flow":
        if family in {"fit", "lit", "pit", "dpit", "ait", "mv", "status"}:
            return 1.12
        return 0.85
    if relation == "causal_lag":
        return 1.0
    return 1.0


def build_graph(
    kg_dir: Path,
    expected_relation: str,
    secondary_relations: set[str],
    relation_boost: float,
    secondary_relation_boost: float,
    stage_boost: float,
    implicit_scale: float,
    undirected: bool,
) -> tuple[list[str], dict[str, int], np.ndarray, dict[str, set[str]], dict[str, str]]:
    nodes_path = kg_dir / "nodes.csv"
    observed_path = kg_dir / "nodes_observed.csv"
    edge_path = kg_dir / "edges_all.csv"
    if not nodes_path.exists() or not observed_path.exists() or not edge_path.exists():
        raise FileNotFoundError(f"Missing KG bundle under {kg_dir}")

    nodes = pd.read_csv(nodes_path)
    observed = pd.read_csv(observed_path)
    edges = pd.read_csv(edge_path)
    node_ids = nodes["node_id"].astype(str).tolist()
    node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
    n = len(node_ids)
    adj = np.zeros((n, n), dtype=np.float64)
    signal_stage = {
        str(row.node_id): str(getattr(row, "stage_id", ""))
        for row in observed.itertuples(index=False)
        if str(getattr(row, "node_id", "")).startswith("signal::")
    }
    neighbors: dict[str, set[str]] = {node_id: set() for node_id in node_ids}

    for row in edges.itertuples(index=False):
        src = str(getattr(row, "src_id", ""))
        dst = str(getattr(row, "dst_id", ""))
        if src not in node_to_idx or dst not in node_to_idx:
            continue
        rel = str(getattr(row, "relation_type", ""))
        conf = float(getattr(row, "confidence", 1.0) or 1.0)
        weight = abs(float(getattr(row, "weight", 1.0) or 1.0))
        base = conf * weight * float(RELATION_SCALE.get(rel, 0.50))
        if rel == "implicit_learned":
            base *= max(float(implicit_scale), 0.0)
        if rel == expected_relation:
            base *= float(relation_boost)
        elif rel in secondary_relations:
            base *= float(secondary_relation_boost)
        if rel == "belongs_to_stage":
            base *= float(stage_boost)
        i = node_to_idx[src]
        j = node_to_idx[dst]
        adj[i, j] = max(adj[i, j], base)
        neighbors.setdefault(src, set()).add(dst)
        neighbors.setdefault(dst, set()).add(src)
        if undirected:
            adj[j, i] = max(adj[j, i], base)

    np.fill_diagonal(adj, np.maximum(np.diag(adj), 1.0))
    row_sum = adj.sum(axis=1, keepdims=True)
    row_sum[row_sum <= 0] = 1.0
    adj = adj / row_sum
    return node_ids, node_to_idx, adj, neighbors, signal_stage


def diffuse(seed: np.ndarray, adj: np.ndarray, restart: float, steps: int) -> np.ndarray:
    seed = np.asarray(seed, dtype=np.float64)
    total = float(seed.sum())
    if total <= 0:
        return seed
    seed = seed / total
    score = seed.copy()
    restart = min(max(float(restart), 0.0), 1.0)
    for _ in range(max(int(steps), 1)):
        score = restart * seed + (1.0 - restart) * (adj.T @ score)
    return score


def reciprocal_rank(ranks: pd.Series) -> float:
    positive = pd.to_numeric(ranks, errors="coerce")
    positive = positive[positive > 0]
    if positive.empty:
        return 0.0
    return float(1.0 / positive.min())


def ndcg_at_k(ranked: pd.DataFrame, target_nodes: set[str], neighbor_nodes: set[str], k: int) -> float:
    if not target_nodes:
        return float("nan")
    gains = []
    for node_id in ranked["node_id"].head(k).astype(str):
        if node_id in target_nodes:
            gains.append(1.0)
        elif node_id in neighbor_nodes:
            gains.append(0.5)
        else:
            gains.append(0.0)
    dcg = sum(gain / np.log2(idx + 2.0) for idx, gain in enumerate(gains))
    ideal_gains = sorted(([1.0] * len(target_nodes)) + ([0.5] * max(len(neighbor_nodes - target_nodes), 0)), reverse=True)
    ideal_gains = ideal_gains[:k]
    idcg = sum(gain / np.log2(idx + 2.0) for idx, gain in enumerate(ideal_gains))
    return float(dcg / idcg) if idcg > 0 else float("nan")


def rank_event(
    values: pd.DataFrame,
    feature_catalog: pd.DataFrame,
    kg_dir: Path,
    cfg: dict[str, Any],
    event: Any,
    args: argparse.Namespace,
) -> pd.DataFrame:
    expected_relation = str(getattr(event, "expected_relation", ""))
    secondary_relations = split_relations(getattr(event, "secondary_relation", ""))
    node_ids, node_to_idx, adj, _, _ = build_graph(
        kg_dir=kg_dir,
        expected_relation=expected_relation,
        secondary_relations=secondary_relations,
        relation_boost=args.relation_boost,
        secondary_relation_boost=args.secondary_relation_boost,
        stage_boost=args.stage_boost,
        implicit_scale=args.implicit_scale,
        undirected=bool(args.undirected),
    )
    deviation = event_deviation_scores(
        values=values,
        train_start=int(cfg.get("train_row_start", 0)),
        train_end=int(cfg.get("train_row_end", 0)),
        event_start=int(getattr(event, "start_idx")),
        event_end=int(getattr(event, "end_idx")),
    )
    signal_to_local = dict(zip(deviation["signal_name"].astype(str), deviation["local_score"].astype(float)))
    signal_to_mean = dict(zip(deviation["signal_name"].astype(str), deviation["mean_abs_z"].astype(float)))
    signal_to_delta = dict(zip(deviation["signal_name"].astype(str), deviation["delta_abs_z"].astype(float)))
    signal_to_prior: dict[str, float] = {}
    for row in feature_catalog.itertuples(index=False):
        signal_name = str(getattr(row, "signal_name"))
        signal_to_prior[signal_name] = (
            relation_node_prior(
                node_type=str(getattr(row, "node_type", "")),
                signal_family=str(getattr(row, "signal_family", "")),
                relation=expected_relation,
                strict=bool(args.strict_relation_prior),
            )
            if bool(args.relation_node_prior)
            else 1.0
        )

    seed = np.zeros(len(node_ids), dtype=np.float64)
    for signal_name in feature_catalog["signal_name"].astype(str):
        node_id = make_signal_node_id(signal_name)
        idx = node_to_idx.get(node_id)
        if idx is not None:
            seed[idx] = float(signal_to_local.get(signal_name, 0.0)) * float(signal_to_prior.get(signal_name, 1.0))
    graph = diffuse(seed, adj, restart=args.restart, steps=args.steps)
    local_norm = normalized(seed)
    graph_norm = normalized(graph)
    final = float(args.local_weight) * local_norm + float(args.graph_weight) * graph_norm

    rows = []
    observed = feature_catalog.copy()
    for row in observed.itertuples(index=False):
        signal_name = str(getattr(row, "signal_name"))
        node_id = make_signal_node_id(signal_name)
        idx = node_to_idx.get(node_id)
        if idx is None:
            continue
        rows.append(
            {
                "event_id": int(getattr(event, "event_id")),
                "node_id": node_id,
                "signal_name": signal_name,
                "stage_id": str(getattr(row, "stage_id", "")),
                "signal_family": str(getattr(row, "signal_family", "")),
                "node_type": str(getattr(row, "node_type", "")),
                "local_score": float(signal_to_local.get(signal_name, 0.0)),
                "mean_abs_z": float(signal_to_mean.get(signal_name, 0.0)),
                "delta_abs_z": float(signal_to_delta.get(signal_name, 0.0)),
                "relation_node_prior": float(signal_to_prior.get(signal_name, 1.0)),
                "graph_score": float(graph[idx]),
                "final_score": float(final[idx]) * float(signal_to_prior.get(signal_name, 1.0)),
            }
        )
    ranked = pd.DataFrame(rows).sort_values(
        ["final_score", "graph_score", "local_score"],
        ascending=False,
    )
    ranked["graph_rank"] = np.arange(1, len(ranked) + 1, dtype=int)
    ranked = ranked.sort_values(["local_score", "mean_abs_z"], ascending=False).reset_index(drop=True)
    ranked["local_rank"] = np.arange(1, len(ranked) + 1, dtype=int)
    ranked = ranked.sort_values("graph_rank").reset_index(drop=True)
    return ranked


def main() -> None:
    args = parse_args()
    result_dir = Path(args.result_dir)
    metrics = load_json(result_dir / "metrics.json")
    cfg = metrics.get("config", {})
    kg_dir = Path(args.kg_dir or cfg.get("kg_dir", ""))
    data_file = Path(args.data_file or cfg.get("file_path", ""))
    out_dir = Path(args.out_dir) if args.out_dir else result_dir / "graph_localization"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not kg_dir.exists():
        raise FileNotFoundError(kg_dir)
    if not data_file.exists():
        raise FileNotFoundError(data_file)

    feature_catalog = pd.read_csv(kg_dir / "feature_catalog.csv")
    feature_catalog = feature_catalog[feature_catalog["is_kept"].astype(str).str.lower() == "true"].copy()
    values = load_feature_values(data_file, cfg, feature_catalog)
    feature_names = feature_catalog["signal_name"].astype(str).tolist()
    events = pd.read_csv(args.expected_events)
    topks = parse_topk(args.topk)

    event_rows: list[dict[str, Any]] = []
    rank_rows: list[dict[str, Any]] = []
    for event in events.itertuples(index=False):
        start = int(getattr(event, "start_idx"))
        end = int(getattr(event, "end_idx"))
        if start < 0 or end <= start:
            continue
        ranked = rank_event(values, feature_catalog, kg_dir, cfg, event, args)
        targets = target_names_from_attack_point(str(getattr(event, "attack_point", "")), feature_names)
        target_nodes = {make_signal_node_id(name) for name in targets}
        target_stages = set(
            feature_catalog.loc[feature_catalog["signal_name"].astype(str).isin(targets), "stage_id"].astype(str)
        )
        graph_neighbors = set(target_nodes)
        edges = pd.read_csv(kg_dir / "edges_all.csv")
        for edge in edges.itertuples(index=False):
            src = str(getattr(edge, "src_id", ""))
            dst = str(getattr(edge, "dst_id", ""))
            if src in target_nodes:
                graph_neighbors.add(dst)
            if dst in target_nodes:
                graph_neighbors.add(src)
        graph_neighbors = {node for node in graph_neighbors if node.startswith("signal::")}

        ranked["is_exact_target"] = ranked["node_id"].astype(str).isin(target_nodes)
        ranked["is_target_or_neighbor"] = ranked["node_id"].astype(str).isin(graph_neighbors)
        ranked["is_target_stage"] = ranked["stage_id"].astype(str).isin(target_stages)
        max_k = max(topks)
        rank_rows.extend(ranked.head(max_k).to_dict("records"))

        row: dict[str, Any] = {
            "event_id": int(getattr(event, "event_id")),
            "start_idx": start,
            "end_idx": end,
            "attack_point": str(getattr(event, "attack_point", "")),
            "targets": ",".join(targets),
            "expected_relation": str(getattr(event, "expected_relation", "")),
            "secondary_relation": str(getattr(event, "secondary_relation", "")),
            "top1_signal": str(ranked.iloc[0]["signal_name"]) if len(ranked) else "",
            "top1_stage": str(ranked.iloc[0]["stage_id"]) if len(ranked) else "",
            "top1_score": float(ranked.iloc[0]["final_score"]) if len(ranked) else 0.0,
            "num_targets": int(len(targets)),
        }
        local_sorted = ranked.sort_values(["local_score", "mean_abs_z"], ascending=False).reset_index(drop=True)
        for k in topks:
            top = ranked.head(k)
            local_top = local_sorted.head(k)
            row[f"graph_hit@{k}"] = bool(top["is_exact_target"].any()) if targets else False
            row[f"graph_neighbor_hit@{k}"] = bool(top["is_target_or_neighbor"].any()) if targets else False
            row[f"graph_stage_hit@{k}"] = bool(top["is_target_stage"].any()) if targets else False
            row[f"graph_ndcg@{k}"] = ndcg_at_k(ranked, target_nodes, graph_neighbors, k)
            row[f"local_hit@{k}"] = bool(local_top["is_exact_target"].any()) if targets else False
            row[f"local_neighbor_hit@{k}"] = bool(local_top["is_target_or_neighbor"].any()) if targets else False
        target_ranks = ranked.loc[ranked["is_exact_target"], "graph_rank"]
        neighbor_ranks = ranked.loc[ranked["is_target_or_neighbor"], "graph_rank"]
        local_target_ranks = local_sorted.index[local_sorted["is_exact_target"]] + 1
        row["graph_target_rank"] = int(target_ranks.min()) if len(target_ranks) else 0
        row["graph_target_or_neighbor_rank"] = int(neighbor_ranks.min()) if len(neighbor_ranks) else 0
        row["local_target_rank"] = int(local_target_ranks.min()) if len(local_target_ranks) else 0
        event_rows.append(row)

    event_table = pd.DataFrame(event_rows)
    rank_table = pd.DataFrame(rank_rows)
    event_table.to_csv(out_dir / "graph_localization_events.csv", index=False)
    rank_table.to_csv(out_dir / "graph_localization_topk.csv", index=False)

    valid = event_table[event_table["num_targets"] > 0] if len(event_table) else event_table
    summary: dict[str, Any] = {
        "result_dir": str(result_dir),
        "expected_events": str(args.expected_events),
        "kg_dir": str(kg_dir),
        "data_file": str(data_file),
        "num_events": int(len(event_table)),
        "num_events_with_targets": int(len(valid)),
        "restart": float(args.restart),
        "steps": int(args.steps),
        "graph_weight": float(args.graph_weight),
        "local_weight": float(args.local_weight),
        "relation_boost": float(args.relation_boost),
        "secondary_relation_boost": float(args.secondary_relation_boost),
        "relation_node_prior": bool(args.relation_node_prior),
        "strict_relation_prior": bool(args.strict_relation_prior),
        "implicit_scale": float(args.implicit_scale),
    }
    for k in topks:
        for name in ("graph_hit", "graph_neighbor_hit", "graph_stage_hit", "graph_ndcg", "local_hit", "local_neighbor_hit"):
            col = f"{name}@{k}"
            summary[col] = float(valid[col].mean()) if len(valid) and col in valid else float("nan")
    summary["graph_mrr"] = (
        float(valid.groupby("event_id")["graph_target_rank"].apply(reciprocal_rank).mean()) if len(valid) else float("nan")
    )
    summary["graph_neighbor_mrr"] = (
        float(valid.groupby("event_id")["graph_target_or_neighbor_rank"].apply(reciprocal_rank).mean())
        if len(valid)
        else float("nan")
    )
    summary["local_mrr"] = (
        float(valid.groupby("event_id")["local_target_rank"].apply(reciprocal_rank).mean()) if len(valid) else float("nan")
    )
    if "graph_hit@3" in summary and "local_hit@3" in summary:
        summary["graph_lift_hit@3"] = float(summary["graph_hit@3"] - summary["local_hit@3"])
    write_json(out_dir / "graph_localization_summary.json", summary)

    ablation_rows: list[dict[str, Any]] = []
    for variant, prefix, description in (
        ("local_zscore", "local", "Rank root causes by event-level feature deviation only."),
        (
            "kg_diffusion_relation_prior",
            "graph",
            "Diffuse event evidence over KG and apply relation-aware node priors.",
        ),
    ):
        row: dict[str, Any] = {
            "variant": variant,
            "description": description,
            "mrr": summary.get("local_mrr" if prefix == "local" else "graph_mrr", float("nan")),
            "neighbor_mrr": summary.get("graph_neighbor_mrr", float("nan")) if prefix == "graph" else float("nan"),
        }
        for k in topks:
            row[f"hit@{k}"] = summary.get(f"{prefix}_hit@{k}", float("nan"))
            row[f"neighbor_hit@{k}"] = summary.get(f"{prefix}_neighbor_hit@{k}", float("nan"))
            row[f"stage_hit@{k}"] = summary.get(f"graph_stage_hit@{k}", float("nan")) if prefix == "graph" else float("nan")
            row[f"ndcg@{k}"] = summary.get(f"graph_ndcg@{k}", float("nan")) if prefix == "graph" else float("nan")
        ablation_rows.append(row)
    pd.DataFrame(ablation_rows).to_csv(out_dir / "graph_localization_ablation.csv", index=False)
    print(event_table.to_string(index=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True))
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
