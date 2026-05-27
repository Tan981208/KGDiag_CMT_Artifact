"""Utility helpers: thresholding, metrics, and IO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.stats import gaussian_kde, genpareto
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def kde_threshold(scores: np.ndarray, alpha: float = 0.01, grid_size: int = 4096) -> float:
    """Estimate threshold Sa by KDE and F(Sa)=1-alpha."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 0.0
    if np.allclose(scores, scores[0]):
        return float(scores[0])

    lo = scores.min()
    hi = scores.max()
    span = hi - lo
    lo -= 0.2 * span
    hi += 0.2 * span

    grid = np.linspace(lo, hi, grid_size)
    kde = gaussian_kde(scores)
    pdf = kde(grid)
    cdf = np.cumsum(pdf)
    cdf = cdf / (cdf[-1] + 1e-12)

    target = 1.0 - float(alpha)
    idx = int(np.searchsorted(cdf, target, side="left"))
    idx = min(max(idx, 0), grid_size - 1)
    return float(grid[idx])


def percentile_threshold(scores: np.ndarray, anomaly_ratio: float = 0.5) -> float:
    """Upper-tail percentile threshold (anomaly_ratio is percentage)."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 0.0
    q = float(np.clip(100.0 - float(anomaly_ratio), 0.0, 100.0))
    return float(np.percentile(scores, q))


def iqr_threshold(scores: np.ndarray, iqr_multiplier: float = 1.5) -> float:
    """Robust IQR threshold: Q3 + k * IQR."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 0.0
    q1 = float(np.percentile(scores, 25.0))
    q3 = float(np.percentile(scores, 75.0))
    iqr = q3 - q1
    return float(q3 + float(iqr_multiplier) * iqr)


def mad_threshold(scores: np.ndarray, mad_multiplier: float = 3.5) -> float:
    """Robust MAD threshold: median + k * 1.4826 * MAD."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 0.0
    med = float(np.median(scores))
    mad = float(np.median(np.abs(scores - med)))
    robust_std = 1.4826 * mad
    if robust_std <= 1e-12:
        return med
    return float(med + float(mad_multiplier) * robust_std)


def pot_threshold(
    scores: np.ndarray,
    anomaly_ratio: float = 0.5,
    pot_quantile: float = 0.98,
    pot_min_exceedances: int = 30,
) -> float:
    """EVT POT threshold with GPD fit; falls back to percentile when unstable."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 0.0

    tail_prob = float(np.clip(float(anomaly_ratio) / 100.0, 1e-6, 0.5))
    u = float(np.percentile(scores, float(np.clip(pot_quantile, 0.8, 0.9999)) * 100.0))
    exceed = scores[scores > u] - u
    n = int(scores.size)
    n_exc = int(exceed.size)
    beta = float(n_exc) / float(max(n, 1))

    if n_exc < int(max(pot_min_exceedances, 5)) or beta <= 0.0:
        return percentile_threshold(scores, anomaly_ratio=anomaly_ratio)
    if tail_prob >= beta:
        return percentile_threshold(scores, anomaly_ratio=anomaly_ratio)

    try:
        shape, _, scale = genpareto.fit(exceed, floc=0.0)
        cond_cdf = 1.0 - tail_prob / beta
        cond_cdf = float(np.clip(cond_cdf, 1e-6, 1.0 - 1e-6))
        y = float(genpareto.ppf(cond_cdf, c=shape, loc=0.0, scale=scale))
        if not np.isfinite(y):
            return percentile_threshold(scores, anomaly_ratio=anomaly_ratio)
        th = u + max(y, 0.0)
        return float(th)
    except Exception:
        return percentile_threshold(scores, anomaly_ratio=anomaly_ratio)


def select_threshold(
    scores: np.ndarray,
    method: str = "kde",
    anomaly_ratio: float = 0.5,
    threshold_scale: float = 1.0,
    kde_alpha: float = 0.04,
    iqr_multiplier: float = 1.5,
    mad_multiplier: float = 3.5,
    pot_quantile: float = 0.98,
    pot_min_exceedances: int = 30,
) -> float:
    """Unified threshold selector."""
    method = str(method).lower()
    if method == "percentile":
        th = percentile_threshold(scores, anomaly_ratio=anomaly_ratio)
    elif method == "iqr":
        th = iqr_threshold(scores, iqr_multiplier=iqr_multiplier)
    elif method == "mad":
        th = mad_threshold(scores, mad_multiplier=mad_multiplier)
    elif method == "pot":
        th = pot_threshold(
            scores,
            anomaly_ratio=anomaly_ratio,
            pot_quantile=pot_quantile,
            pot_min_exceedances=pot_min_exceedances,
        )
    else:
        th = kde_threshold(scores, alpha=kde_alpha)
    return float(th) * float(threshold_scale)


def apply_min_consecutive_rule(
    preds: np.ndarray,
    min_consecutive_points: int = 1,
    max_gap_points: int = 0,
) -> np.ndarray:
    """
    Keep anomaly runs whose length >= min_consecutive_points.
    Optionally bridge short 0-gaps between anomaly runs.
    """
    out = np.asarray(preds, dtype=np.int32).copy()
    n = int(out.size)
    if n == 0:
        return out

    min_run = max(int(min_consecutive_points), 1)
    max_gap = max(int(max_gap_points), 0)

    if max_gap > 0:
        i = 0
        while i < n:
            if out[i] != 1:
                i += 1
                continue
            j = i
            while j < n and out[j] == 1:
                j += 1
            gap_start = j
            k = gap_start
            while k < n and out[k] == 0:
                k += 1
            gap_len = k - gap_start
            if gap_len > 0 and gap_len <= max_gap and k < n and out[k] == 1:
                out[gap_start:k] = 1
                i = k
            else:
                i = j

    if min_run <= 1:
        return out

    keep = np.zeros_like(out)
    i = 0
    while i < n:
        if out[i] != 1:
            i += 1
            continue
        j = i
        while j < n and out[j] == 1:
            j += 1
        if (j - i) >= min_run:
            keep[i:j] = 1
        i = j
    return keep


def evaluate_binary_predictions(labels: np.ndarray, preds: np.ndarray, threshold: float | None = None) -> Dict[str, float]:
    labels = np.asarray(labels, dtype=np.int32)
    preds = np.asarray(preds, dtype=np.int32)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    out = {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
    }
    if threshold is not None:
        out["threshold"] = float(threshold)
    return out


def evaluate_scores(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    preds = (scores >= threshold).astype(np.int32)

    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    try:
        roc = roc_auc_score(labels, scores)
    except Exception:
        roc = float("nan")
    try:
        ap = average_precision_score(labels, scores)
    except Exception:
        ap = float("nan")

    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "roc_auc": float(roc),
        "pr_auc": float(ap),
        "threshold": float(threshold),
    }


def save_json(path: str | Path, payload: Dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
