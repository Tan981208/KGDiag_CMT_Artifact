from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"

TOPK_PATH = Path(
    r"F:\pythonProject9\main_scripts\work_dirs\all_baselines_paper\paper\swat_a12\kgdiag\graph_localization\graph_localization_topk.csv"
)
REL_PATH = Path(
    r"F:\pythonProject9\main_scripts\work_dirs\all_baselines_paper\paper\vldb_diagnosis_tables\relation_diagnosis_event_detail.csv"
)
EDGE_PATH = Path(r"F:\pythonProject9\main_scripts\work_dirs\swat2026_a12\kg\edges_explicit.csv")


EVENT_ID = 6


NODE_LABELS = {
    "signal::mv_101": "MV 101",
    "signal::fit_101": "FIT 101",
    "signal::lit_101": "LIT 101",
    "signal::p1_state": "P1\nSTATE",
    "signal::p101_status": "P101\nStatus",
    "signal::fit_201": "FIT 201",
}

POS = {
    "signal::mv_101": (0.09, 0.58),
    "signal::fit_101": (0.28, 0.58),
    "signal::lit_101": (0.47, 0.58),
    "signal::p1_state": (0.66, 0.58),
    "signal::p101_status": (0.88, 0.58),
    "signal::fit_201": (0.88, 0.30),
}

EDGE_COLORS = {
    "physical_flow": "#2f7d32",
    "feedback_signal": "#d95f02",
    "control_logic": "#6a3d9a",
}

NODE_SIZE = 650


def load_case():
    topk = pd.read_csv(TOPK_PATH)
    topk = topk[topk["event_id"].astype(int) == EVENT_ID].copy()
    topk["graph_rank"] = topk["graph_rank"].astype(int)
    topk["final_score"] = topk["final_score"].astype(float)

    rel = pd.read_csv(REL_PATH)
    rel = rel[rel["event_id"].astype(int) == EVENT_ID].iloc[0].to_dict()

    edges = pd.read_csv(EDGE_PATH)
    edges = edges[
        edges["src_id"].isin(NODE_LABELS.keys()) & edges["dst_id"].isin(NODE_LABELS.keys())
    ].copy()
    edges = edges[edges["relation_type"].isin(EDGE_COLORS.keys())]
    return topk, rel, edges


def draw_arrow(ax, src, dst, relation, highlight=False):
    x1, y1 = POS[src]
    x2, y2 = POS[dst]
    color = EDGE_COLORS.get(relation, "#777777")
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=11 if not highlight else 15,
        linewidth=1.6 if not highlight else 3.0,
        color=color,
        alpha=0.68 if not highlight else 0.98,
        shrinkA=24,
        shrinkB=24,
        connectionstyle="arc3,rad=0.0",
    )
    ax.add_patch(arrow)
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    dy = 0.035 if abs(y1 - y2) < 0.05 else 0.0
    if highlight:
        ax.text(
            mx,
            my + dy + 0.052,
            "feedback_signal",
            ha="center",
            va="center",
            fontsize=7.2,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=color, lw=0.8, alpha=0.94),
        )


def draw_node(ax, node_id, score_by_node, rank_by_node):
    x, y = POS[node_id]
    label = NODE_LABELS[node_id]
    score = score_by_node.get(node_id)
    rank = rank_by_node.get(node_id)

    if node_id == "signal::lit_101":
        face = "#f46d43"
        edge = "#7f0000"
        lw = 2.8
    elif rank == 1:
        face = "#74add1"
        edge = "#08519c"
        lw = 2.8
    elif score is not None:
        face = "#d9f0a3"
        edge = "#4d9221"
        lw = 1.9
    else:
        face = "#f2f2f2"
        edge = "#888888"
        lw = 1.2

    ax.scatter([x], [y], s=NODE_SIZE, c=[face], edgecolors=edge, linewidths=lw, zorder=3)
    if node_id == "signal::lit_101":
        ax.scatter([x], [y], s=NODE_SIZE + 210, facecolors="none", edgecolors="#7f0000", linewidths=1.3, zorder=2)
    if rank == 1:
        ax.scatter([x], [y], s=NODE_SIZE + 210, facecolors="none", edgecolors="#08519c", linewidths=1.3, zorder=2)

    ax.text(x, y + 0.002, label, ha="center", va="center", fontsize=6.7, fontweight="bold", linespacing=0.9)
    if score is not None:
        tag = f"r{rank} | {score:.2f}"
        if node_id == "signal::lit_101":
            tag = f"true r{rank} | {score:.2f}"
        elif rank == 1:
            tag = f"top-1 | {score:.2f}"
        ax.text(
            x,
            y - 0.088,
            tag,
            ha="center",
            va="top",
            fontsize=6.0,
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=edge, lw=0.55, alpha=0.92),
        )
    else:
        ax.text(x, y - 0.078, "KG node", ha="center", va="top", fontsize=5.6, color="#777777")


def main():
    topk, rel, edges = load_case()
    rank_by_node = dict(zip(topk["node_id"], topk["graph_rank"]))
    score_by_node = dict(zip(topk["node_id"], topk["final_score"]))

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.10, 0.88)
    ax.axis("off")

    # Draw base KG edges first, then emphasize the top relation mechanism.
    for row in edges.itertuples(index=False):
        highlight = row.relation_type == "feedback_signal" and row.src_id == "signal::lit_101"
        draw_arrow(ax, row.src_id, row.dst_id, row.relation_type, highlight=highlight)

    for node_id in NODE_LABELS:
        draw_node(ax, node_id, score_by_node, rank_by_node)

    ax.text(
        0.115,
        0.845,
        "SWaT-A12 event 6 graph diagnosis",
        fontsize=8.4,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax.text(
        0.115,
        0.790,
        "True node: LIT 101   Top-1: FIT 101   Dominant relation: feedback_signal",
        fontsize=6.25,
        ha="left",
        va="center",
        color="#333333",
    )
    legend_y = 0.155
    legend_items = [
        ("physical_flow", EDGE_COLORS["physical_flow"]),
        ("feedback_signal", EDGE_COLORS["feedback_signal"]),
        ("control_logic", EDGE_COLORS["control_logic"]),
    ]
    x0 = 0.08
    for idx, (name, color) in enumerate(legend_items):
        lx = x0 + idx * 0.29
        ax.plot([lx, lx + 0.055], [legend_y, legend_y], color=color, lw=2.6, solid_capstyle="round")
        ax.text(lx + 0.065, legend_y, name, ha="left", va="center", fontsize=6.2, color="#333333")

    out = FIG_DIR / "root_cause_graph_case.png"
    fig.savefig(out, dpi=450, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
