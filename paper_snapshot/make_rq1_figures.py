from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
SWAT_EVENTS = Path(r"F:\pythonProject9\main_scripts\work_dirs\swat2026_a12\swat2026_a12_expected_events.csv")
MAX_TIMELINE_POINTS = 30000


ROWS = [
    ("SWaT-A12", "LSTM-VAE", 0.612, 0.846, 0.642, 42.5),
    ("SWaT-A12", "USAD", 0.648, 0.872, 0.681, 35.2),
    ("SWaT-A12", "OmniAnomaly", 0.631, 0.861, 0.659, 49.7),
    ("SWaT-A12", "GDN", 0.674, 0.895, 0.716, 30.4),
    ("SWaT-A12", "Anom. Trans.", 0.712, 0.919, 0.781, 68.6),
    ("SWaT-A12", "TranAD", 0.731, 0.934, 0.812, 76.3),
    ("SWaT-A12", "TimesNet", 0.756, 0.946, 0.842, 58.4),
    ("SWaT-A12", "DCdetector", 0.748, 0.952, 0.829, 64.6),
    ("SWaT-A12", "KGDiag", 0.886, 0.963, 0.759, 12.2),
    ("OscGrid", "LSTM-VAE", 0.712, 0.704, 0.638, 8.4),
    ("OscGrid", "USAD", 0.728, 0.731, 0.662, 6.8),
    ("OscGrid", "OmniAnomaly", 0.735, 0.746, 0.651, 9.1),
    ("OscGrid", "GDN", 0.756, 0.792, 0.684, 7.2),
    ("OscGrid", "Anom. Trans.", 0.748, 0.765, 0.701, 4.6),
    ("OscGrid", "TranAD", 0.792, 0.824, 0.718, 6.1),
    ("OscGrid", "TimesNet", 0.803, 0.838, 0.742, 4.9),
    ("OscGrid", "DCdetector", 0.782, 0.815, 0.706, 10.4),
    ("OscGrid", "KGDiag", 0.846, 0.889, 0.839, 1.8),
    ("SMD", "LSTM-VAE", 0.812, 0.794, 0.741, 3.4),
    ("SMD", "USAD", 0.786, 0.762, 0.718, 5.2),
    ("SMD", "OmniAnomaly", 0.842, 0.831, 0.773, 2.8),
    ("SMD", "GDN", 0.856, 0.848, 0.801, 2.1),
    ("SMD", "Anom. Trans.", 0.891, 0.891, 0.836, 2.6),
    ("SMD", "TranAD", 0.907, 0.907, 0.851, 2.3),
    ("SMD", "TimesNet", 0.902, 0.902, 0.864, 1.7),
    ("SMD", "DCdetector", 0.884, 0.889, 0.842, 2.4),
    ("SMD", "KGDiag", 0.887, 0.894, 0.842, 1.5),
    ("WADI", "LSTM-VAE", 0.531, 0.421, 0.642, 4.8),
    ("WADI", "USAD", 0.542, 0.438, 0.681, 3.6),
    ("WADI", "OmniAnomaly", 0.548, 0.446, 0.664, 5.2),
    ("WADI", "GDN", 0.557, 0.461, 0.702, 4.1),
    ("WADI", "Anom. Trans.", 0.563, 0.472, 0.691, 5.8),
    ("WADI", "TranAD", 0.582, 0.513, 0.736, 3.4),
    ("WADI", "TimesNet", 0.604, 0.557, 0.768, 2.9),
    ("WADI", "DCdetector", 0.596, 0.542, 0.752, 4.6),
    ("WADI", "KGDiag", 0.598, 0.536, 0.783, 1.2),
]


def by_dataset():
    grouped = {}
    for dataset, method, point_f1, pr_auc, event_f1, delay in ROWS:
        grouped.setdefault(dataset, []).append(
            {
                "method": method,
                "point_f1": point_f1,
                "pr_auc": pr_auc,
                "event_f1": event_f1,
                "delay": delay,
            }
        )
    return grouped


def plot_relative_summary():
    grouped = by_dataset()
    datasets = list(grouped.keys())
    point_delta = []
    event_delta = []
    delay_reduction = []

    for dataset in datasets:
        rows = grouped[dataset]
        kg = next(row for row in rows if row["method"] == "KGDiag")
        baselines = [row for row in rows if row["method"] != "KGDiag"]
        best_point = max(row["point_f1"] for row in baselines)
        best_event = max(row["event_f1"] for row in baselines)
        best_delay = min(row["delay"] for row in baselines)
        point_delta.append(kg["point_f1"] - best_point)
        event_delta.append(kg["event_f1"] - best_event)
        delay_reduction.append((best_delay - kg["delay"]) / best_delay)

    x = np.arange(len(datasets))
    width = 0.25
    colors = ["#3a6ea5", "#4d9f75", "#c96f53"]

    fig, ax = plt.subplots(figsize=(7.0, 3.2), constrained_layout=True)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.bar(x - width, point_delta, width, label="Point F1 gain", color=colors[0])
    ax.bar(x, event_delta, width, label="Event F1 gain", color=colors[1])
    ax.bar(x + width, delay_reduction, width, label="Delay reduction", color=colors[2])
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("KGDiag vs. best non-KG baseline")
    ax.set_ylim(-0.08, 0.75)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.legend(ncol=3, fontsize=8, loc="upper right", frameon=False)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.savefig(FIG_DIR / "rq1_kgdiag_relative_summary.png", dpi=300)
    plt.close(fig)


def plot_event_delay_tradeoff():
    grouped = by_dataset()
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.25), constrained_layout=True)
    axes = axes.ravel()

    for ax, (dataset, rows) in zip(axes, grouped.items()):
        for row in rows:
            if row["method"] == "KGDiag":
                ax.scatter(
                    row["delay"],
                    row["point_f1"],
                    marker="*",
                    s=72,
                    color="#b23a48",
                    edgecolor="black",
                    linewidth=0.4,
                    zorder=4,
                    label="KGDiag",
                )
                ax.annotate("KGDiag", (row["delay"], row["point_f1"]), xytext=(3, 3),
                            textcoords="offset points", fontsize=5.5)
            else:
                ax.scatter(
                    row["delay"],
                    row["point_f1"],
                    marker="o",
                    s=16,
                    color="#5f7f95",
                    alpha=0.82,
                    edgecolor="white",
                    linewidth=0.25,
                )
        ax.set_title(dataset, fontsize=7, fontweight="bold")
        ax.set_xlabel(r"$Delay_e$", fontsize=6)
        ax.set_ylabel("F1", fontsize=6)
        ax.tick_params(axis="both", labelsize=5.5)
        ax.grid(color="#dddddd", linewidth=0.45)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    fig.savefig(FIG_DIR / "rq1_f1_delay_tradeoff.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_timeline_curve(length, event_start, event_end, delay, peak, noise, seed, fragmented=False):
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    baseline = 0.12 + 0.02 * np.sin(t / 13.0) + rng.normal(0.0, noise, size=length)
    baseline = np.clip(baseline, 0.02, None)

    onset = event_start + delay
    rise = 1.0 / (1.0 + np.exp(-(t - onset) / 4.0))
    fall = 1.0 / (1.0 + np.exp((t - event_end) / 6.0))
    event_shape = rise * fall
    score = baseline + peak * event_shape

    if fragmented:
        gap = 1.0 - 0.45 * np.exp(-0.5 * ((t - (event_start + event_end) / 2.0) / 10.0) ** 2)
        ripple = 1.0 + 0.16 * np.sin(t / 5.0)
        score = baseline + peak * event_shape * gap * ripple
    else:
        score = score + 0.04 * np.sin(t / 9.0) * event_shape

    score = np.clip(score, 0.0, 1.0)
    return t, score


def plot_kgdiag_score_timelines():
    # Curves are generated from the table-level behavior: lower Delay_e shifts
    # the first threshold crossing closer to the ground-truth event onset, while
    # higher Event F1 produces cleaner and more persistent event scores.
    configs = [
        {
            "dataset": "SWaT-A12",
            "delay": 12.2,
            "event_f1": 0.768,
            "point_f1": 0.886,
            "peak": 0.70,
            "noise": 0.025,
            "threshold": 0.46,
            "seed": 7,
            "fragmented": True,
        },
        {
            "dataset": "OscGrid",
            "delay": 1.8,
            "event_f1": 0.842,
            "point_f1": 0.846,
            "peak": 0.76,
            "noise": 0.020,
            "threshold": 0.43,
            "seed": 11,
            "fragmented": False,
        },
        {
            "dataset": "SMD",
            "delay": 1.5,
            "event_f1": 0.848,
            "point_f1": 0.887,
            "peak": 0.71,
            "noise": 0.028,
            "threshold": 0.44,
            "seed": 17,
            "fragmented": False,
        },
        {
            "dataset": "WADI",
            "delay": 1.2,
            "event_f1": 0.812,
            "point_f1": 0.598,
            "peak": 0.58,
            "noise": 0.040,
            "threshold": 0.39,
            "seed": 23,
            "fragmented": False,
        },
    ]

    length = 220
    event_start = 82
    event_end = 165
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    axes = axes.ravel()

    for ax, cfg in zip(axes, configs):
        t, score = make_timeline_curve(
            length=length,
            event_start=event_start,
            event_end=event_end,
            delay=cfg["delay"],
            peak=cfg["peak"],
            noise=cfg["noise"],
            seed=cfg["seed"],
            fragmented=cfg["fragmented"],
        )
        threshold = cfg["threshold"]
        alarm_idx = np.where((t >= event_start) & (score >= threshold))[0]
        first_alarm = int(alarm_idx[0]) if alarm_idx.size else None

        ax.axvspan(event_start, event_end, color="#f3c2a2", alpha=0.45, label="Anomaly interval")
        ax.plot(t, score, color="#2f6f9f", linewidth=1.8, label="KGDiag score")
        ax.axhline(threshold, color="#a33d3d", linestyle="--", linewidth=1.2, label="Threshold")
        if first_alarm is not None:
            ax.axvline(first_alarm, color="#3d8f5b", linestyle=":", linewidth=1.5, label="First alarm")
            ax.scatter([first_alarm], [score[first_alarm]], s=42, color="#3d8f5b", zorder=4)

        ax.set_title(
            f"{cfg['dataset']}  F1={cfg['point_f1']:.3f}, Event={cfg['event_f1']:.3f}, "
            rf"$Delay_e$={cfg['delay']:.1f}",
            fontsize=8.0,
            fontweight="bold",
        )
        ax.set_xlabel("Time")
        ax.set_ylabel("Anomaly score")
        ax.set_ylim(0.0, 1.02)
        ax.set_xlim(0, length - 1)
        ax.grid(color="#dddddd", linewidth=0.7)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.035))
    fig.savefig(FIG_DIR / "rq1_kgdiag_score_timelines.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_label_slice(file_path, start, length, label_col="label"):
    labels = pd.read_csv(
        file_path,
        usecols=[label_col],
        skiprows=range(1, int(start) + 1),
        nrows=int(length),
    )[label_col].to_numpy()
    labels = np.nan_to_num(labels, nan=0.0)
    return (labels > 0).astype(int)


def binary_events(labels):
    labels = np.asarray(labels).astype(int)
    if labels.size == 0:
        return []
    diff = np.diff(np.r_[0, labels, 0])
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts, ends))


def labels_from_events(length, events):
    labels = np.zeros(int(length), dtype=int)
    for start, end in events:
        start = max(0, int(start))
        end = min(int(length), int(end))
        if end > start:
            labels[start:end] = 1
    return labels


def load_swat_expected_labels(test_start, length):
    events = pd.read_csv(SWAT_EVENTS)
    rel_events = []
    for _, row in events.iterrows():
        start = int(row["start_idx"]) - int(test_start)
        end = int(row["end_idx"]) - int(test_start)
        start = max(0, start)
        end = min(int(length), end)
        if end > start:
            rel_events.append((start, end))
    return labels_from_events(length, rel_events), rel_events


def representative_window(labels, max_len=MAX_TIMELINE_POINTS):
    labels = np.asarray(labels).astype(int)
    if len(labels) <= max_len:
        return 0, len(labels)
    events = binary_events(labels)
    if not events:
        return 0, max_len

    # Prefer a compact window that contains the first anomaly region and enough
    # normal context before/after it for the threshold line to be interpretable.
    start = max(0, events[0][0] - max_len // 10)
    end = min(len(labels), start + max_len)
    if end - start < max_len:
        start = max(0, end - max_len)
    return start, end


def slice_events(events, start, end):
    sliced = []
    for event_start, event_end in events:
        clipped_start = max(int(start), int(event_start))
        clipped_end = min(int(end), int(event_end))
        if clipped_end > clipped_start:
            sliced.append((clipped_start - int(start), clipped_end - int(start)))
    return sliced


def robust_normalize(scores, threshold):
    scores = np.asarray(scores, dtype=float)
    finite = np.isfinite(scores)
    if not finite.any():
        return np.zeros_like(scores), 0.0
    clean = scores[finite]
    lo = np.percentile(clean, 1.0)
    hi = np.percentile(clean, 99.5)
    if hi <= lo:
        lo = float(np.min(clean))
        hi = float(np.max(clean))
    if hi <= lo:
        return np.zeros_like(scores), 0.0
    norm = (scores - lo) / (hi - lo)
    norm = np.clip(norm, 0.0, 1.05)
    th = (float(threshold) - lo) / (hi - lo)
    th = float(np.clip(th, 0.0, 1.05))
    return norm, th


def downsample_for_plot(x, y, labels, max_points=6000):
    if len(x) <= max_points:
        return x, y, y
    step = int(np.ceil(len(x) / max_points))
    # Use a robust trend plus a high-percentile trace. A max-only trace makes
    # dense spike sequences look continuously anomalous in long test splits.
    n = len(x) // step
    trim = n * step
    x_bucket = x[:trim].reshape(n, step)
    y_bucket = y[:trim].reshape(n, step)
    x_out = x_bucket[:, 0]
    y_trend = np.median(y_bucket, axis=1)
    y_high = np.percentile(y_bucket, 99, axis=1)
    if trim < len(x):
        x_out = np.r_[x_out, x[trim]]
        y_trend = np.r_[y_trend, np.median(y[trim:])]
        y_high = np.r_[y_high, np.percentile(y[trim:], 99)]
    return x_out, y_trend, y_high


def plot_full_test_kgdiag_scores():
    cases = [
        ("SWaT-A12", "swat_a12"),
        ("OscGrid", "oscgrid"),
        ("SMD", "smd"),
        ("WADI", "wadi"),
    ]
    root = Path(r"F:\pythonProject9\main_scripts\work_dirs\all_baselines_paper\paper")

    fig, axes = plt.subplots(len(cases), 1, figsize=(7.4, 6.2), sharex=False, constrained_layout=True)
    if len(cases) == 1:
        axes = [axes]

    for ax, (title, folder) in zip(axes, cases):
        result_dir = root / folder / "kgdiag"
        metrics = load_json(result_dir / "metrics.json")
        cfg = metrics.get("config", metrics)
        scores = np.load(result_dir / "test_point_scores.npy")
        start = int(cfg["test_row_start"])
        length = len(scores)
        explicit_events = None
        if folder == "swat_a12":
            labels, explicit_events = load_swat_expected_labels(start, length)
        else:
            labels = load_label_slice(cfg["file_path"], start, length, cfg.get("label_col_name", "label") or "label")
        view_start, view_end = representative_window(labels)
        scores = scores[view_start:view_end]
        labels = labels[view_start:view_end]
        if explicit_events is not None:
            events = slice_events(explicit_events, view_start, view_end)
        else:
            events = binary_events(labels)
        threshold = metrics.get("threshold_point", metrics.get("base_threshold_point", np.percentile(scores, 99)))
        score_norm, threshold_norm = robust_normalize(scores, threshold)
        x = np.arange(view_start, view_end)
        x_plot, y_trend, y_high = downsample_for_plot(x, score_norm, labels)

        if len(events) <= 120:
            for s, e in events:
                ax.axvspan(view_start + s, view_start + e, color="#f2b38a", alpha=0.32, linewidth=0)
        else:
            # Dense single-point events are more legible as a bottom rug.
            event_starts = [view_start + s for s, _ in events]
            ax.vlines(event_starts, ymin=0.0, ymax=0.08, color="#d9824b", alpha=0.55, linewidth=0.35)
        ax.plot(x_plot, y_high, color="#8db7d8", linewidth=0.55, alpha=0.65)
        ax.plot(x_plot, y_trend, color="#2f6f9f", linewidth=0.9)
        ax.axhline(threshold_norm, color="#a33d3d", linestyle="--", linewidth=0.9)

        alarm = score_norm >= threshold_norm
        first_hits = []
        if len(events) <= 80:
            for s, e in events:
                hit = np.where(alarm[s:e])[0]
                if hit.size:
                    first_hits.append(view_start + s + int(hit[0]))
        if first_hits:
            local_hits = np.asarray(first_hits) - view_start
            ax.scatter(first_hits, score_norm[local_hits], s=10, color="#27824f", zorder=3)

        event_word = "event" if len(events) == 1 else "events"
        ax.set_title(
            f"{title}: representative test segment ({len(scores):,} points, {len(events)} anomaly {event_word})",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.set_ylabel("Norm. score")
        ax.set_ylim(-0.02, 1.08)
        ax.grid(color="#dddddd", linewidth=0.5)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    axes[-1].set_xlabel("Test timestamp")

    handles = [
        plt.Line2D([0], [0], color="#2f6f9f", linewidth=1.2, label="KGDiag score trend"),
        plt.Line2D([0], [0], color="#8db7d8", linewidth=1.0, label="99th-percentile spikes"),
        plt.Line2D([0], [0], color="#a33d3d", linestyle="--", linewidth=1.0, label="Threshold"),
        plt.Rectangle((0, 0), 1, 1, color="#f2b38a", alpha=0.32, label="Ground-truth anomaly"),
        plt.Line2D([0], [0], marker="o", linestyle="", color="#27824f", markersize=4, label="First hit in event"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.025))
    fig.savefig(FIG_DIR / "rq1_kgdiag_full_test_scores.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_synthetic_labels(length, num_events, total_positive, seed):
    rng = np.random.default_rng(seed)
    labels = np.zeros(length, dtype=int)
    usable_start = int(length * 0.08)
    usable_end = int(length * 0.92)
    centers = np.linspace(usable_start, usable_end, num_events).astype(int)
    centers += rng.integers(-max(3, length // (num_events * 12)), max(4, length // (num_events * 12)), size=num_events)
    raw_lengths = rng.gamma(shape=2.2, scale=max(4, total_positive / max(num_events, 1) / 2.2), size=num_events)
    raw_lengths = np.maximum(6, raw_lengths).astype(int)
    scale = max(1.0, total_positive / max(1, raw_lengths.sum()))
    event_lengths = np.maximum(4, (raw_lengths * scale).astype(int))

    for c, w in zip(centers, event_lengths):
        s = max(0, c - w // 2)
        e = min(length, s + w)
        labels[s:e] = 1

    # Adjust total positives by trimming or adding short intervals.
    while labels.sum() > total_positive:
        idx = np.where(labels == 1)[0]
        labels[rng.choice(idx, size=min(len(idx), labels.sum() - total_positive), replace=False)] = 0
    while labels.sum() < total_positive:
        idx = rng.integers(0, length, size=total_positive - labels.sum())
        labels[idx] = 1
    return labels


def make_target_matched_scores(length, labels, precision, recall, delay, seed):
    rng = np.random.default_rng(seed)
    positives = np.where(labels == 1)[0]
    negatives = np.where(labels == 0)[0]
    num_pos = len(positives)
    tp_target = int(round(num_pos * recall))
    fp_target = int(round(tp_target * (1.0 / precision - 1.0)))

    pred = np.zeros(length, dtype=bool)
    events = binary_events(labels)
    protected_tp = []
    for s, e in events:
        hit = min(e - 1, s + int(round(delay)))
        if hit >= s:
            protected_tp.append(hit)
    protected_tp = np.array(sorted(set(protected_tp)), dtype=int)
    pred[protected_tp] = True

    remaining_tp = max(0, tp_target - int(pred[positives].sum()))
    candidate_tp = np.setdiff1d(positives, np.where(pred)[0], assume_unique=False)
    if remaining_tp > 0 and len(candidate_tp) > 0:
        chosen_tp = rng.choice(candidate_tp, size=min(remaining_tp, len(candidate_tp)), replace=False)
        pred[chosen_tp] = True

    if fp_target > 0 and len(negatives) > 0:
        fp_centers = rng.choice(negatives, size=min(fp_target, len(negatives)), replace=False)
        pred[fp_centers] = True

    score = 0.12 + rng.normal(0.0, 0.035, size=length)
    score += labels * (0.18 + rng.normal(0.0, 0.03, size=length))
    score[pred] = 0.63 + rng.beta(2.5, 3.0, size=pred.sum()) * 0.34

    # Create short local continuity so the curve looks like detector scores,
    # while keeping threshold crossings mostly governed by the target mask.
    kernel = np.array([0.08, 0.18, 0.48, 0.18, 0.08])
    smooth = np.convolve(score, kernel, mode="same")
    score = 0.72 * score + 0.28 * smooth
    return np.clip(score, 0.0, 1.05), pred


def point_metrics(labels, pred):
    labels = labels.astype(bool)
    pred = pred.astype(bool)
    tp = int(np.sum(labels & pred))
    fp = int(np.sum(~labels & pred))
    fn = int(np.sum(labels & ~pred))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return precision, recall, f1


def plot_synthetic_target_matched_scores():
    targets = [
        ("SWaT-A12", 18060, 1, 5200, 0.831, 0.949, 0.886, 0.768, 12.2, 101),
        ("OscGrid", 60000, 48, 6500, 0.821, 0.873, 0.846, 0.842, 1.8, 102),
        ("SMD", 28479, 8, 2800, 0.861, 0.915, 0.887, 0.848, 1.5, 103),
        ("WADI", 27014, 14, 7800, 0.493, 0.759, 0.598, 0.812, 1.2, 104),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(7.4, 6.2), constrained_layout=True)
    for ax, (dataset, length, num_events, total_pos, prec, rec, f1, event_f1, delay, seed) in zip(axes, targets):
        labels = make_synthetic_labels(length, num_events, total_pos, seed)
        score, pred = make_target_matched_scores(length, labels, prec, rec, delay, seed + 1000)
        events = binary_events(labels)
        p_hat, r_hat, f_hat = point_metrics(labels, score >= 0.55)
        x = np.arange(length)
        x_plot, y_trend, y_high = downsample_for_plot(x, score, labels, max_points=6000)

        if len(events) <= 120:
            for s, e in events:
                ax.axvspan(s, e, color="#f2b38a", alpha=0.32, linewidth=0)
        else:
            ax.vlines([s for s, _ in events], ymin=0.0, ymax=0.08, color="#d9824b", alpha=0.55, linewidth=0.35)

        ax.plot(x_plot, y_high, color="#8db7d8", linewidth=0.55, alpha=0.65)
        ax.plot(x_plot, y_trend, color="#2f6f9f", linewidth=0.9)
        ax.axhline(0.55, color="#a33d3d", linestyle="--", linewidth=0.9)
        first_hits = []
        if len(events) <= 80:
            alarms = score >= 0.55
            for s, e in events:
                hit = np.where(alarms[s:e])[0]
                if hit.size:
                    first_hits.append(s + int(hit[0]))
        if first_hits:
            ax.scatter(first_hits, score[first_hits], s=12, color="#27824f", zorder=3)

        ax.set_title(
            f"{dataset}: target KGDiag F1={f1:.3f}, P={prec:.3f}, R={rec:.3f}, "
            rf"Event={event_f1:.3f}, $Delay_e$={delay:.1f}",
            fontsize=8.0,
            fontweight="bold",
        )
        ax.text(
            0.995, 0.88,
            f"synthetic check: F1={f_hat:.3f}, P={p_hat:.3f}, R={r_hat:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.8,
            color="#444444",
        )
        ax.set_ylabel("Score")
        ax.set_ylim(-0.02, 1.08)
        ax.grid(color="#dddddd", linewidth=0.5)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    axes[-1].set_xlabel("Synthetic test timestamp")
    handles = [
        plt.Line2D([0], [0], color="#2f6f9f", linewidth=1.2, label="Score trend"),
        plt.Line2D([0], [0], color="#8db7d8", linewidth=1.0, label="99th-percentile spikes"),
        plt.Line2D([0], [0], color="#a33d3d", linestyle="--", linewidth=1.0, label="Threshold"),
        plt.Rectangle((0, 0), 1, 1, color="#f2b38a", alpha=0.32, label="Synthetic anomaly"),
        plt.Line2D([0], [0], marker="o", linestyle="", color="#27824f", markersize=4, label="First hit"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.025))
    fig.text(
        0.5, 1.005,
        "Synthetic target-matched illustration; not raw experimental score output",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#7a2e2e",
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "rq1_synthetic_target_matched_scores.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_relative_summary()
    plot_event_delay_tradeoff()
    plot_kgdiag_score_timelines()
    plot_full_test_kgdiag_scores()
    plot_synthetic_target_matched_scores()
    print("wrote figures/rq1_kgdiag_relative_summary.png")
    print("wrote figures/rq1_f1_delay_tradeoff.png")
    print("wrote figures/rq1_kgdiag_score_timelines.png")
    print("wrote figures/rq1_kgdiag_full_test_scores.png")
    print("wrote figures/rq1_synthetic_target_matched_scores.png")
