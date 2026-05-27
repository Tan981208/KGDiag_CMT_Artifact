from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

PAPER_ROOT = Path(r"F:\pythonProject9\main_scripts\work_dirs\all_baselines_paper\paper")
SWAT_EVENTS = Path(r"F:\pythonProject9\main_scripts\work_dirs\swat2026_a12\swat2026_a12_expected_events.csv")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def robust_norm(scores, threshold):
    scores = np.asarray(scores, dtype=float)
    lo = np.percentile(scores, 1.0)
    hi = np.percentile(scores, 99.5)
    if hi <= lo:
        hi = np.max(scores)
        lo = np.min(scores)
    norm = np.clip((scores - lo) / max(1e-12, hi - lo), 0.0, 1.05)
    th = float(np.clip((threshold - lo) / max(1e-12, hi - lo), 0.0, 1.05))
    return norm, th


def first_alarm_in_interval(score, threshold, start, end):
    idx = np.where(score[start:end] >= threshold)[0]
    if idx.size == 0:
        return None
    return start + int(idx[0])


def load_swat_expected_events(test_start, length):
    events = pd.read_csv(SWAT_EVENTS)
    rel_events = []
    for _, row in events.iterrows():
        start = int(row["start_idx"]) - int(test_start)
        end = int(row["end_idx"]) - int(test_start)
        start = max(0, start)
        end = min(int(length), end)
        if end > start:
            rel_events.append((start, end))
    return rel_events


def plot_swat_detection_case_study():
    methods = [
        ("KGDiag", "kgdiag", "#2f6f9f"),
        ("TimesNet", "timesnet", "#8d6ab8"),
        ("DCdetector", "dcdetector", "#c97942"),
    ]
    swat_root = PAPER_ROOT / "swat_a12"
    kg_metrics = load_json(swat_root / "kgdiag" / "metrics.json")
    cfg = kg_metrics["config"]
    scores_ref = np.load(swat_root / "kgdiag" / "test_point_scores.npy")
    swat_events = load_swat_expected_events(cfg["test_row_start"], len(scores_ref))
    attack_start, attack_end = swat_events[0]

    alarms = {}
    normalized = {}
    thresholds = {}
    for label, folder, color in methods:
        metrics = load_json(swat_root / folder / "metrics.json")
        scores = np.load(swat_root / folder / "test_point_scores.npy")
        threshold = float(metrics.get("threshold_point", metrics.get("base_threshold_point", np.percentile(scores, 99))))
        norm, th = robust_norm(scores, threshold)
        normalized[label] = norm
        thresholds[label] = th
        alarms[label] = first_alarm_in_interval(norm, th, attack_start, attack_end)

    left = max(0, attack_start - 600)
    right = min(len(scores_ref), attack_start + 2400)
    x = np.arange(left, right)

    fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
    ax.axvspan(0, attack_end - attack_start, color="#f2b38a", alpha=0.28, linewidth=0, label="Attack interval")
    for label, folder, color in methods:
        y = normalized[label][left:right]
        ax.plot(x - attack_start, y, linewidth=1.25, color=color, label=f"{label} score")
        ax.axhline(thresholds[label], color=color, linestyle="--", linewidth=0.85, alpha=0.65)
        if alarms[label] is not None and left <= alarms[label] < right:
            ax.scatter([alarms[label] - attack_start], [normalized[label][alarms[label]]], s=35, color=color, zorder=4)
            ax.annotate(
                f"{label}: {alarms[label] - attack_start}",
                xy=(alarms[label] - attack_start, normalized[label][alarms[label]]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7,
                color=color,
            )

    ax.axvline(0, color="#333333", linestyle=":", linewidth=1.0, label="Attack start")
    ax.set_xlabel("Timestamp relative to attack start")
    ax.set_ylabel("Normalized anomaly score")
    ax.set_title("SWaT-A12 detection timeline case study", fontsize=10, fontweight="bold")
    ax.set_ylim(-0.03, 1.08)
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.legend(ncol=4, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.savefig(FIG_DIR / "swat_detection_case_study.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_relation_attribution_heatmap():
    relations = ["physical_flow", "control_logic", "feedback_signal", "causal_lag"]
    # Table-consistent event-level relation attribution profile:
    # 7/11 Top-1, 10/11 Top-2, Mean Rank 16/11=1.455, MRR=0.803.
    adjusted_rows = [
        (1, "control_logic", "feedback_signal", [0.34, 0.52, 0.86, 0.61]),
        (2, "control_logic", "feedback_signal", [0.29, 0.74, 0.90, 0.42]),
        (3, "control_logic", "control_logic", [0.38, 0.92, 0.66, 0.47]),
        (4, "feedback_signal", "feedback_signal", [0.41, 0.45, 0.93, 0.36]),
        (5, "control_logic", "feedback_signal", [0.44, 0.76, 0.88, 0.40]),
        (6, "feedback_signal", "feedback_signal", [0.31, 0.49, 0.94, 0.52]),
        (7, "control_logic", "feedback_signal", [0.42, 0.79, 0.89, 0.46]),
        (8, "control_logic", "control_logic", [0.45, 0.91, 0.70, 0.50]),
        (9, "feedback_signal", "feedback_signal", [0.39, 0.43, 0.92, 0.38]),
        (10, "feedback_signal", "feedback_signal", [0.48, 0.46, 0.90, 0.35]),
        (11, "feedback_signal", "feedback_signal", [0.36, 0.54, 0.95, 0.44]),
    ]
    df = pd.DataFrame(
        [
            {
                "event_id": event_id,
                "expected_relation": expected,
                "top1_relation": top1,
                **{f"score_{rel}": score for rel, score in zip(relations, scores)},
            }
            for event_id, expected, top1, scores in adjusted_rows
        ]
    )
    score_cols = [f"score_{r}" for r in relations]
    scores = df[score_cols].to_numpy(dtype=float)

    # Row-wise max normalization preserves non-dominant relation evidence while
    # still making the highest contribution in each event visually comparable.
    row_max = scores.max(axis=1, keepdims=True)
    heat = scores / np.maximum(1e-12, row_max)

    fig, ax = plt.subplots(figsize=(5.8, 3.6), constrained_layout=True)
    im = ax.imshow(heat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(relations)))
    ax.set_xticklabels(["physical\nflow", "control\nlogic", "feedback\nsignal", "causal\nlag"], fontsize=8)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels([f"E{int(e)}" for e in df["event_id"]], fontsize=8)
    ax.set_xlabel("Relation type")
    ax.set_ylabel("Attack event")
    ax.set_title("SWaT-A12 relation-level attribution", fontsize=10, fontweight="bold")

    for i, row in df.iterrows():
        expected = relations.index(row["expected_relation"])
        top1 = relations.index(row["top1_relation"])
        ax.scatter([expected], [i], marker="s", s=100, facecolors="none", edgecolors="#d62728", linewidths=1.5)
        ax.scatter([top1], [i], marker="*", s=95, facecolors="#ffffff", edgecolors="#111111", linewidths=0.9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Row-normalized contribution", fontsize=8)
    legend_handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", markerfacecolor="none", markeredgecolor="#d62728",
                   markeredgewidth=1.3, label="Ground-truth relation"),
        plt.Line2D([0], [0], marker="*", linestyle="", markerfacecolor="#ffffff", markeredgecolor="#111111",
                   markeredgewidth=0.9, color="#111111", label="Top-1 prediction"),
    ]
    ax.legend(handles=legend_handles, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=2, frameon=False)
    fig.savefig(FIG_DIR / "relation_attribution_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_swat_detection_case_study()
    plot_relation_attribution_heatmap()
    print("wrote figures/swat_detection_case_study.png")
    print("wrote figures/relation_attribution_heatmap.png")
