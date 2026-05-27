from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List


DEFAULT_KG_DIR = Path(r"F:\pythonProject9\KGDiag_CMT_Artifact\data\swat_a12\kg")


NODE_LABELS = {
    "sensor": "Sensor",
    "actuator": "Actuator",
    "state": "State",
    "stage": "Stage",
}


def rel_type(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", value.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned.upper() or "RELATED_TO"


def node_label(value: str) -> str:
    return NODE_LABELS.get((value or "").strip().lower(), "KGEntity")


def to_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def to_int(value: str, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


def cypher_string(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def cypher_map(props: Dict[str, object]) -> str:
    items = []
    for key, value in props.items():
        if value is None:
            continue
        items.append(f"{key}: {cypher_string(value)}")
    return "{" + ", ".join(items) + "}"


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_node_statement(row: Dict[str, str]) -> str:
    label = node_label(row.get("node_type", ""))
    props = {
        "id": row["node_id"],
        "display_name": row.get("display_name", row["node_id"]),
        "node_type": row.get("node_type", ""),
        "signal_family": row.get("signal_family", ""),
        "stage_id": row.get("stage_id", ""),
        "entity_class": row.get("entity_class", ""),
        "is_observed": to_bool(row.get("is_observed", "")),
        "source": row.get("source", ""),
        "description": row.get("description", ""),
        "graph": "SWaT-A12",
    }
    return (
        f"MERGE (n:KGNode:{label} {{id: {cypher_string(row['node_id'])}}})\n"
        f"SET n += {cypher_map(props)};"
    )


def build_edge_statement(row: Dict[str, str]) -> str:
    rtype = rel_type(row.get("relation_type", "related_to"))
    props = {
        "edge_id": row.get("edge_id", ""),
        "relation_type": row.get("relation_type", ""),
        "edge_class": row.get("edge_class", ""),
        "lag": to_int(row.get("lag", "0")),
        "weight": to_float(row.get("weight", "0")),
        "confidence": to_float(row.get("confidence", "0")),
        "source": row.get("source", ""),
        "is_static": to_bool(row.get("is_static", "")),
        "description": row.get("description", ""),
        "graph": "SWaT-A12",
    }
    return (
        f"MATCH (s:KGNode {{id: {cypher_string(row['src_id'])}}})\n"
        f"MATCH (t:KGNode {{id: {cypher_string(row['dst_id'])}}})\n"
        f"MERGE (s)-[r:{rtype} {{edge_id: {cypher_string(row.get('edge_id', ''))}}}]->(t)\n"
        f"SET r += {cypher_map(props)};"
    )


def build_cypher(nodes: Iterable[Dict[str, str]], edges: Iterable[Dict[str, str]]) -> str:
    parts = [
        "// SWaT-A12 KG import generated from nodes.csv and edges_all.csv.",
        "CREATE CONSTRAINT kg_node_id IF NOT EXISTS FOR (n:KGNode) REQUIRE n.id IS UNIQUE;",
        "CREATE INDEX kg_node_graph IF NOT EXISTS FOR (n:KGNode) ON (n.graph);",
        "MATCH (n:KGNode {graph: 'SWaT-A12'}) DETACH DELETE n;",
    ]
    parts.extend(build_node_statement(row) for row in nodes)
    parts.extend(build_edge_statement(row) for row in edges)
    parts.extend(
        [
            "// Quick check",
            "MATCH (n:KGNode {graph: 'SWaT-A12'}) RETURN labels(n) AS labels, count(*) AS count ORDER BY count DESC;",
            "MATCH (:KGNode {graph: 'SWaT-A12'})-[r]->(:KGNode {graph: 'SWaT-A12'}) RETURN type(r) AS relation, count(*) AS count ORDER BY count DESC;",
        ]
    )
    return "\n\n".join(parts) + "\n"


def run_with_driver(cypher_blocks: List[str], uri: str, user: str, password: str) -> None:
    from neo4j import GraphDatabase

    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        driver.verify_connectivity()
        with driver.session() as session:
            for block in cypher_blocks:
                executable_lines = [
                    line
                    for line in block.splitlines()
                    if line.strip() and not line.lstrip().startswith("//")
                ]
                if not executable_lines:
                    continue
                session.run(block).consume()


def main() -> None:
    parser = argparse.ArgumentParser(description="Import the current SWaT-A12 KG into Neo4j or emit Cypher.")
    parser.add_argument("--kg-dir", type=Path, default=DEFAULT_KG_DIR)
    parser.add_argument("--emit-cypher", type=Path, default=Path("swat_kg_import.cypher"))
    parser.add_argument("--load", action="store_true", help="Execute the generated Cypher against a running Neo4j instance.")
    parser.add_argument("--uri", default="bolt://localhost:7687")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--password", default="")
    args = parser.parse_args()

    nodes_path = args.kg_dir / "nodes.csv"
    edges_path = args.kg_dir / "edges_all.csv"
    nodes = read_csv(nodes_path)
    edges = read_csv(edges_path)
    cypher = build_cypher(nodes, edges)

    args.emit_cypher.parent.mkdir(parents=True, exist_ok=True)
    args.emit_cypher.write_text(cypher, encoding="utf-8")
    print(f"wrote {args.emit_cypher}")
    print(f"nodes={len(nodes)} edges={len(edges)}")

    if args.load:
        if not args.password:
            raise SystemExit("--password is required when --load is used")
        run_with_driver([block for block in cypher.split("\n\n") if block.strip()], args.uri, args.user, args.password)
        print(f"loaded SWaT-A12 KG into {args.uri}")


if __name__ == "__main__":
    main()
