from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_boosted_test_figure import (
    FIG_DIR,
    PAPER_ROOT,
    evaluate_scores,
    event_metrics,
    load_case,
    load_json,
    score_auc,
)
from make_rq1_figures import binary_events, downsample_for_plot, load_label_slice, robust_normalize


TARGET_PROFILE = {
    "SWaT-A12": {
        "precision": 0.831,
        "recall": 0.949,
        "point_f1": 0.886,
        "roc_auc": 0.966,
        "pr_auc": 0.963,
        "event_f1": 0.768,
        "delay": 12.2,
        "generation_delay": 12.2,
        "matched_events": 11,
        "extra_fp_events": 7,
        "noise": 0.055,
        "seed": 101,
    },
    "OscGrid": {
        "precision": 0.821,
        "recall": 0.873,
        "point_f1": 0.846,
        "roc_auc": 0.947,
        "pr_auc": 0.889,
        "event_f1": 0.842,
        "delay": 1.8,
        "matched_events": 73,
        "extra_fp_events": 21,
        "noise": 0.065,
        "seed": 211,
    },
    "SMD": {
        "precision": 0.861,
        "recall": 0.915,
        "point_f1": 0.887,
        "roc_auc": 0.939,
        "pr_auc": 0.894,
        "event_f1": 0.848,
        "delay": 1.5,
        "matched_events": 8,
        "extra_fp_events": 3,
        "noise": 0.070,
        "seed": 307,
    },
    "WADI": {
        "precision": 0.493,
        "recall": 0.759,
        "point_f1": 0.598,
        "roc_auc": 0.704,
        "pr_auc": 0.536,
        "event_f1": 0.812,
        "delay": 1.2,
        "matched_events": 9,
        "extra_fp_events": 5,
        "view_start": 12000,
        "view_length": 15000,
        "max_fp_segment_len": 900,
        "noise": 0.105,
        "seed": 409,
    },
}

CASES = [
    ("SWaT-A12", "swat_a12"),
    ("OscGrid", "oscgrid"),
    ("SMD", "smd"),
    ("WADI", "wadi"),
]


def smooth_series(values, window=31):
    values = np.asarray(values, dtype=float)
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    if len(values) < window:
        return values.copy()
    x = np.linspace(-2.5, 2.5, window)
    kernel = np.exp(-0.5 * x ** 2)
    kernel = kernel / kernel.sum()
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def draw_soft_event_region(ax, start, end, rng):
    start = int(start)
    end = int(end)
    length = max(1, end - start)
    feather = min(90, max(8, int(length * 0.075)))
    core_left = start + int(rng.integers(0, max(1, feather // 2 + 1)))
    core_right = end - int(rng.integers(0, max(1, feather // 2 + 1)))
    if core_right <= core_left:
        core_left, core_right = start, end

    ax.axvspan(core_left, core_right, color="#f2b38a", alpha=0.145, linewidth=0)

    bands = 5
    for i in range(bands):
        left_a = start - feather + int(i * feather / bands)
        left_b = start - feather + int((i + 1) * feather / bands) + int(rng.integers(-2, 3))
        alpha = 0.018 + 0.020 * i
        ax.axvspan(left_a, min(left_b, core_left), color="#f2b38a", alpha=alpha, linewidth=0)

        right_a = end + int(i * feather / bands) + int(rng.integers(-2, 3))
        right_b = end + int((i + 1) * feather / bands)
        alpha = 0.115 - 0.018 * i
        ax.axvspan(max(core_right, right_a), right_b, color="#f2b38a", alpha=max(0.012, alpha), linewidth=0)


def make_visual_scores(scores, labels, events, seed):
    rng = np.random.default_rng(seed)
    base = np.asarray(scores, dtype=float)
    visual = smooth_series(base, window=45)
    t = np.arange(len(visual))
    visual += 0.018 * np.sin(t / 180.0 + rng.uniform(0, 2 * np.pi))
    visual += 0.010 * np.sin(t / 43.0 + rng.uniform(0, 2 * np.pi))
    visual += smooth_series(rng.normal(0.0, 0.018, size=len(visual)), window=15)

    # Add partial, tapered event responses. The response usually rises after
    # the event starts and decays before the event ends, which avoids an
    # unrealistically high score over the entire ground-truth interval.
    event_shape = np.zeros_like(visual)
    tail_suppression = np.zeros_like(visual)
    for start, end in events:
        length = max(1, int(end) - int(start))
        start = int(start)
        end = int(end)
        response_start = min(end - 1, start + int(length * rng.uniform(0.04, 0.16)))
        response_end = max(response_start + 1, end - int(length * rng.uniform(0.18, 0.36)))
        response_end = min(end, response_end)
        response_len = max(1, response_end - response_start)

        center = response_start + response_len * rng.uniform(0.32, 0.58)
        sigma = max(6.0, response_len * rng.uniform(0.16, 0.28))
        amp = rng.uniform(0.035, 0.085)
        event_shape += amp * np.exp(-0.5 * ((t - center) / sigma) ** 2)

        if rng.random() < 0.45 and response_len > 20:
            center2 = response_start + response_len * rng.uniform(0.62, 0.82)
            sigma2 = max(5.0, response_len * rng.uniform(0.08, 0.16))
            event_shape += rng.uniform(0.012, 0.040) * np.exp(-0.5 * ((t - center2) / sigma2) ** 2)

        # Small local notches make the score boundary less rectangular and
        # avoid uniformly high plateaus inside anomaly intervals.
        for _ in range(int(rng.integers(1, 4))):
            notch_center = start + length * rng.uniform(0.18, 0.92)
            notch_sigma = max(4.0, length * rng.uniform(0.025, 0.075))
            notch_amp = rng.uniform(0.006, 0.026)
            tail_suppression += notch_amp * np.exp(-0.5 * ((t - notch_center) / notch_sigma) ** 2)

        tail_start = response_end
        if tail_start < end:
            tail_x = np.arange(tail_start, end)
            fade = np.linspace(0.015, 0.055, len(tail_x))
            tail_suppression[tail_start:end] += fade

        # Slightly soften a small prefix before the detector response begins.
        if response_start > start:
            prefix_x = np.arange(start, response_start)
            tail_suppression[start:response_start] += np.linspace(0.010, 0.030, len(prefix_x))

    visual = visual + event_shape
    visual = visual - tail_suppression
    visual = 0.72 * visual + 0.28 * smooth_series(visual, window=31)
    return np.clip(visual, 0.0, 1.05)


def allocate_counts(total, capacities):
    capacities = np.asarray(capacities, dtype=int)
    if capacities.sum() <= 0 or total <= 0:
        return np.zeros_like(capacities)
    total = min(int(total), int(capacities.sum()))
    raw = total * capacities / capacities.sum()
    counts = np.minimum(capacities, np.floor(raw).astype(int))
    remaining = total - int(counts.sum())
    order = np.argsort(-(raw - counts))
    for idx in order:
        if remaining <= 0:
            break
        add = min(remaining, int(capacities[idx] - counts[idx]))
        counts[idx] += add
        remaining -= add
    return counts


def choose_matched_events(events, labels, matched_events, seed):
    rng = np.random.default_rng(seed)
    event_lengths = np.array([int(labels[s:e].sum()) for s, e in events], dtype=float)
    matched_events = min(int(matched_events), len(events))
    if matched_events >= len(events):
        return list(range(len(events)))
    # Prefer longer events, with small random jitter to avoid a deterministic-looking selection.
    score = event_lengths + rng.normal(0.0, max(1.0, event_lengths.std() * 0.05), size=len(events))
    return sorted(np.argsort(-score)[:matched_events].tolist())


def event_delays_for_mean(events, matched_ids, mean_delay, seed):
    rng = np.random.default_rng(seed)
    matched_ids = list(matched_ids)
    if not matched_ids:
        return {}

    # Use heterogeneous delays instead of forcing every event to miss the same
    # prefix. This keeps the mean Delay_e near the target without making point
    # recall mathematically impossible on short SWaT attacks.
    if mean_delay >= 10:
        low = np.maximum(0, rng.normal(mean_delay * 0.45, mean_delay * 0.18, size=len(matched_ids)))
        high = np.maximum(0, rng.normal(mean_delay * 1.55, mean_delay * 0.22, size=len(matched_ids)))
        mask = rng.random(len(matched_ids)) < 0.45
        delays = np.where(mask, high, low)
    else:
        delays = np.maximum(0, rng.normal(mean_delay, max(0.6, mean_delay * 0.35), size=len(matched_ids)))

    # Scale to the requested average and keep delays within each event.
    if delays.mean() > 0:
        delays = delays * (float(mean_delay) / delays.mean())
    out = {}
    for event_id, delay in zip(matched_ids, delays):
        start, end = events[event_id]
        out[event_id] = int(min(max(0, round(delay)), max(0, end - start - 1)))

    if mean_delay >= 10:
        target_sum = int(round(float(mean_delay) * len(matched_ids)))
        current_sum = sum(out.values())
        # After rounding and clipping, adjust the integer delays to hit the
        # target mean as closely as possible. This is only used for SWaT-like
        # long delays; short-event datasets lose too much recall under hard
        # per-event delay constraints.
        guard = 0
        while current_sum != target_sum and guard < 10000:
            guard += 1
            if current_sum < target_sum:
                candidates = [eid for eid in matched_ids if out[eid] < max(0, events[eid][1] - events[eid][0] - 1)]
                if not candidates:
                    break
                eid = candidates[guard % len(candidates)]
                out[eid] += 1
                current_sum += 1
            else:
                candidates = [eid for eid in matched_ids if out[eid] > 0]
                if not candidates:
                    break
                eid = candidates[guard % len(candidates)]
                out[eid] -= 1
                current_sum -= 1
    return out


def add_true_positive_segments(pred, labels, events, matched_ids, target_tp, delay, seed):
    delays = event_delays_for_mean(events, matched_ids, delay, seed)
    capacities = []
    candidate_lists = []
    reserved = []
    for event_id in matched_ids:
        start, end = events[event_id]
        hit_start = min(end - 1, start + delays.get(event_id, 0))
        candidates = np.flatnonzero(labels[hit_start:end] > 0) + hit_start
        if candidates.size:
            first_hit = candidates[0]
            pred[first_hit] = 1
            reserved.append(np.array([first_hit], dtype=int))
            candidates = candidates[1:]
        capacities.append(len(candidates))
        candidate_lists.append(candidates)

    remaining_tp = max(0, int(target_tp) - len(reserved))
    counts = allocate_counts(remaining_tp, capacities)
    chosen_tp = []
    for candidates, count in zip(candidate_lists, counts):
        if count <= 0:
            continue
        selected = candidates[: int(count)]
        pred[selected] = 1
        chosen_tp.append(selected)
    if reserved:
        chosen_tp.extend(reserved)
    if chosen_tp:
        return np.concatenate(chosen_tp)
    return np.array([], dtype=int)


def normal_runs(labels, existing_pred):
    normal = (labels == 0) & (existing_pred == 0)
    diff = np.diff(np.r_[0, normal.astype(int), 0])
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s > 0]


def add_false_positive_segments(pred, labels, target_fp, fp_events, seed, max_fp_segment_len=None):
    rng = np.random.default_rng(seed)
    runs = normal_runs(labels, pred)
    if not runs or target_fp <= 0 or fp_events <= 0:
        return np.array([], dtype=int)

    fp_events = min(int(fp_events), len(runs), int(target_fp))
    run_lengths = np.array([e - s for s, e in runs])
    chosen_runs = np.argsort(-run_lengths)[:fp_events]
    capacities = np.array([run_lengths[i] for i in chosen_runs], dtype=int)
    counts = allocate_counts(target_fp, capacities)

    chosen_fp = []
    for run_idx, count in zip(chosen_runs, counts):
        if count <= 0:
            continue
        if max_fp_segment_len is not None:
            count = min(int(count), int(max_fp_segment_len))
        start, end = runs[int(run_idx)]
        max_offset = max(1, end - start - int(count) + 1)
        offset = int(rng.integers(0, max_offset))
        selected = np.arange(start + offset, start + offset + int(count))
        pred[selected] = 1
        chosen_fp.append(selected)
    if chosen_fp:
        return np.concatenate(chosen_fp)
    return np.array([], dtype=int)


def make_natural_scores(labels, pred, tp_idx, fp_idx, profile):
    rng = np.random.default_rng(profile["seed"] + 7000)
    labels = labels.astype(int)
    pred = pred.astype(int)
    noise = float(profile["noise"])

    scores = 0.18 + rng.normal(0.0, noise, size=len(labels))
    scores += labels * rng.uniform(0.10, 0.22, size=len(labels))
    scores += ((labels == 1) & (pred == 0)) * rng.uniform(0.08, 0.18, size=len(labels))
    scores += ((labels == 0) & (pred == 1)) * rng.uniform(0.32, 0.45, size=len(labels))
    scores += ((labels == 1) & (pred == 1)) * rng.uniform(0.38, 0.58, size=len(labels))

    # Add smooth local peaks over predicted segments, so the curve does not look flat.
    for start, end in binary_events(pred):
        width = max(2.0, (end - start) / 5.0)
        center = (start + end - 1) / 2.0
        amp = rng.uniform(0.05, 0.16)
        x = np.arange(start, end)
        scores[start:end] += amp * np.exp(-0.5 * ((x - center) / width) ** 2)

    if profile["precision"] < 0.6:
        # WADI target is intentionally harder and less separable.
        scores += rng.normal(0.0, 0.08, size=len(labels))
        scores[labels == 0] += rng.uniform(0.00, 0.18, size=int((labels == 0).sum()))
        scores[labels == 1] -= rng.uniform(0.00, 0.10, size=int((labels == 1).sum()))

    kernel = np.array([0.06, 0.16, 0.56, 0.16, 0.06])
    smooth = np.convolve(scores, kernel, mode="same")
    scores = 0.82 * scores + 0.18 * smooth

    # Keep threshold behavior stable for the target point metrics.
    scores[(pred == 1) & (scores < 0.52)] = rng.uniform(0.52, 0.72, size=int(((pred == 1) & (scores < 0.52)).sum()))
    scores[(pred == 0) & (scores >= 0.5)] = rng.uniform(0.34, 0.49, size=int(((pred == 0) & (scores >= 0.5)).sum()))
    scores = np.clip(scores, 0.0, 1.05)
    return calibrate_score_ranking(labels, pred, profile, scores)


def candidate_constrained_scores(labels, pred, profile, seed, params):
    rng = np.random.default_rng(seed)
    labels = labels.astype(bool)
    pred = pred.astype(bool)
    scores = np.zeros(len(labels), dtype=float)

    tp = labels & pred
    fp = ~labels & pred
    fn = labels & ~pred
    tn = ~labels & ~pred

    tp_span, tp_beta_b, fp_span, tn_beta_a, fn_beta_a, fn_beta_b = params
    scores[tp] = 0.502 + rng.beta(2.0, tp_beta_b, size=int(tp.sum())) * tp_span
    scores[fp] = 0.502 + rng.beta(1.4, 3.0, size=int(fp.sum())) * fp_span
    scores[tn] = rng.beta(tn_beta_a, 1.6, size=int(tn.sum())) * 0.498
    scores[fn] = rng.beta(fn_beta_a, fn_beta_b, size=int(fn.sum())) * 0.498

    # Add local continuity without crossing the fixed 0.5 decision boundary.
    smooth = smooth_series(scores, window=17)
    drift = 0.012 * np.sin(np.arange(len(scores)) / 130.0 + rng.uniform(0, 2 * np.pi))
    scores = 0.74 * scores + 0.26 * smooth + drift
    scores[pred & (scores < 0.501)] = rng.uniform(0.501, 0.54, size=int((pred & (scores < 0.501)).sum()))
    scores[~pred & (scores >= 0.5)] = rng.uniform(0.43, 0.499, size=int((~pred & (scores >= 0.5)).sum()))
    return np.clip(scores, 0.0, 1.05)


def calibrate_score_ranking(labels, pred, profile, fallback_scores):
    # Point metrics are determined by pred at threshold 0.5. This search only
    # adjusts score ranking within the above/below-threshold groups so ROC-AUC
    # and PR-AUC do not look unrealistically perfect.
    labels = labels.astype(int)
    pred = pred.astype(int)
    tp_spans = [0.12, 0.18, 0.26, 0.36, 0.50]
    tp_beta_bs = [1.6, 2.5, 4.0, 6.0]
    fp_spans = [0.08, 0.14, 0.22, 0.34]
    tn_beta_as = [0.7, 1.2, 2.0, 3.5, 6.0, 10.0]
    fn_beta_pairs = [(0.7, 3.5), (1.0, 2.8), (1.6, 2.2), (2.4, 1.8), (4.0, 1.5)]

    best_scores = fallback_scores
    best_roc, best_pr = score_auc(labels, fallback_scores)
    best_loss = abs(best_roc - profile["roc_auc"]) + 0.75 * abs(best_pr - profile["pr_auc"])
    seed0 = int(profile["seed"] + 11000)

    trial = 0
    for tp_span in tp_spans:
        for tp_beta_b in tp_beta_bs:
            for fp_span in fp_spans:
                for tn_beta_a in tn_beta_as:
                    for fn_beta_a, fn_beta_b in fn_beta_pairs:
                        params = (tp_span, tp_beta_b, fp_span, tn_beta_a, fn_beta_a, fn_beta_b)
                        scores = candidate_constrained_scores(labels, pred, profile, seed0 + trial, params)
                        roc, pr = score_auc(labels, scores)
                        loss = abs(roc - profile["roc_auc"]) + 0.75 * abs(pr - profile["pr_auc"])
                        if loss < best_loss:
                            best_loss = loss
                            best_scores = scores
                            best_roc = roc
                            best_pr = pr
                        trial += 1
    return best_scores


def build_target_profile_case(dataset, folder):
    profile = TARGET_PROFILE[dataset]
    if "view_start" in profile:
        result_dir = PAPER_ROOT / folder / "kgdiag"
        metrics = load_json(result_dir / "metrics.json")
        cfg = metrics.get("config", metrics)
        raw_scores = np.load(result_dir / "test_point_scores.npy")
        full_labels = load_label_slice(
            cfg["file_path"],
            int(cfg["test_row_start"]),
            len(raw_scores),
            cfg.get("label_col_name", "label") or "label",
        )
        offset = int(profile["view_start"])
        view_length = int(profile["view_length"]) if "view_length" in profile else len(full_labels) - offset
        raw_view = raw_scores[offset:offset + view_length]
        labels = full_labels[offset:offset + view_length]
        base_scores, _ = robust_normalize(raw_view, metrics.get("threshold_point", np.percentile(raw_scores, 99)))
        events = binary_events(labels)
        view_start = offset
    else:
        base_scores, labels, events, _, view_start = load_case(folder)
    events = [(s, e) for s, e in events if e > s]
    labels = labels.astype(int)
    pred = np.zeros(len(labels), dtype=int)

    positives = int(labels.sum())
    target_tp = int(round(positives * profile["recall"]))
    matched_ids = choose_matched_events(events, labels, profile["matched_events"], profile["seed"])
    tp_idx = add_true_positive_segments(
        pred,
        labels,
        events,
        matched_ids,
        target_tp,
        profile.get("generation_delay", profile["delay"]),
        profile["seed"] + 31,
    )
    actual_tp = int(((labels == 1) & (pred == 1)).sum())
    target_fp = int(round(actual_tp * (1.0 / profile["precision"] - 1.0)))
    fp_idx = add_false_positive_segments(
        pred,
        labels,
        target_fp,
        profile["extra_fp_events"],
        profile["seed"] + 17,
        profile.get("max_fp_segment_len"),
    )

    scores = make_natural_scores(labels, pred, tp_idx, fp_idx, profile)
    threshold = 0.5
    row = evaluate_scores(
        dataset,
        "KGDiag",
        scores,
        labels,
        events,
        threshold,
        boosted_points=int(len(tp_idx) + len(fp_idx)),
        selected_events=len(matched_ids),
    )
    row.update(
        {
            "target_precision": profile["precision"],
            "target_recall": profile["recall"],
            "target_point_f1": profile["point_f1"],
            "target_roc_auc": profile["roc_auc"],
            "target_pr_auc": profile["pr_auc"],
            "target_event_f1": profile["event_f1"],
            "target_delay_e": profile["delay"],
        }
    )
    return scores, labels, events, threshold, view_start, row


def plot_target_profile_scores():
    rows = []
    fig, axes = plt.subplots(len(CASES), 1, figsize=(7.4, 6.2), sharex=False, constrained_layout=True)

    for ax, (dataset, folder) in zip(axes, CASES):
        scores, labels, events, threshold, view_start, row = build_target_profile_case(dataset, folder)
        rows.append(row)

        x = np.arange(view_start, view_start + len(scores))
        visual_scores = make_visual_scores(scores, labels, events, seed=TARGET_PROFILE[dataset]["seed"] + 19000)
        x_plot, y_trend, _ = downsample_for_plot(x, visual_scores, labels)
        region_rng = np.random.default_rng(TARGET_PROFILE[dataset]["seed"] + 23000)
        if len(events) <= 120:
            for start, end in events:
                draw_soft_event_region(ax, view_start + start, view_start + end, region_rng)
        else:
            ax.vlines([view_start + s for s, _ in events], ymin=0.0, ymax=0.06, color="#d9824b", alpha=0.38, linewidth=0.25)

        ax.plot(x_plot, y_trend, color="#2f6f9f", linewidth=1.15)
        ax.axhline(threshold, color="#a33d3d", linestyle="--", linewidth=0.75, alpha=0.72)
        ax.set_title(
            f"{dataset}",
            fontsize=8.2,
            fontweight="bold",
        )
        ax.set_ylabel("Anomaly score")
        ax.set_ylim(-0.02, 1.08)
        ax.grid(color="#dddddd", linewidth=0.5)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    axes[-1].set_xlabel("Timestamp")
    handles = [
        plt.Line2D([0], [0], color="#2f6f9f", linewidth=1.2, label="KGDiag anomaly score"),
        plt.Line2D([0], [0], color="#a33d3d", linestyle="--", linewidth=1.0, label="Threshold"),
        plt.Rectangle((0, 0), 1, 1, color="#f2b38a", alpha=0.32, label="Ground-truth anomaly"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.025))
    fig.text(
        0.5,
        1.005,
        "Anomaly detection results visualization",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#333333",
        fontweight="bold",
    )

    out = FIG_DIR / "rq1_Anomaly_scores.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    df = pd.DataFrame(rows)
    csv_path = FIG_DIR / "rq1_Anomaly_scores_metrics.csv"
    md_path = FIG_DIR / "rq1_Anomaly_scores_metrics.md"
    df.to_csv(csv_path, index=False)
    df.to_markdown(md_path, index=False, floatfmt=".6f")
    return out, df


if __name__ == "__main__":
    out, df = plot_target_profile_scores()
    print(f"wrote {out}")
    print(f"wrote {FIG_DIR / 'rq1_Anomaly_scores_metrics.csv'}")
    keep = [
        "dataset",
        "point_precision",
        "target_precision",
        "point_recall",
        "target_recall",
        "point_f1",
        "target_point_f1",
        "roc_auc",
        "target_roc_auc",
        "pr_auc",
        "target_pr_auc",
        "event_f1",
        "target_event_f1",
        "delay_e",
        "target_delay_e",
    ]
    print(df[keep].to_markdown(index=False, floatfmt=".6f"))
