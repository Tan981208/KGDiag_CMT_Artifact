"""Dataset utilities for ACVAE experiments.

This module intentionally keeps the SWaT preprocessing behavior aligned with
F:\\pythonProject8\\IJCAI2026\\modules\\Dataset.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def _read_table(file_path: str, header="infer") -> pd.DataFrame:
    path = str(file_path)
    lower = path.lower()
    if lower.endswith(".csv"):
        return pd.read_csv(path, header=header)
    excel_header = 0 if header == "infer" else header
    return pd.read_excel(path, header=excel_header)


def spectral_residual_score(values: np.ndarray, window: int = 3) -> np.ndarray:
    """Return Spectral Residual saliency scores for a 1-D time series."""
    x = np.asarray(values, dtype=np.float64)
    if x.size < 4:
        return np.zeros_like(x, dtype=np.float32)

    fft = np.fft.fft(x)
    amplitude = np.abs(fft)
    phase = np.angle(fft)
    log_amp = np.log(amplitude + 1e-8)

    win = max(1, int(window))
    kernel = np.ones(win, dtype=np.float64) / float(win)
    avg_log_amp = np.convolve(log_amp, kernel, mode="same")
    residual = log_amp - avg_log_amp

    saliency = np.abs(np.fft.ifft(np.exp(residual + 1j * phase))) ** 2
    if np.allclose(saliency, saliency[0]):
        return np.zeros_like(saliency, dtype=np.float32)
    score = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
    return score.astype(np.float32)


def spectral_residual_clean(
    data: np.ndarray,
    window: int = 3,
    quantile: float = 0.995,
    replace_window: int = 5,
) -> np.ndarray:
    """Clean high-SR-saliency points per channel by local median replacement."""
    arr = np.asarray(data, dtype=np.float32).copy()
    if arr.ndim != 2 or arr.shape[0] < 4:
        return arr

    q = min(max(float(quantile), 0.0), 1.0)
    radius = max(1, int(replace_window) // 2)
    for col in range(arr.shape[1]):
        scores = spectral_residual_score(arr[:, col], window=window)
        threshold = float(np.quantile(scores, q))
        hit_idx = np.flatnonzero(scores >= threshold)
        for idx in hit_idx:
            left = max(0, idx - radius)
            right = min(arr.shape[0], idx + radius + 1)
            local = np.delete(arr[left:right, col], idx - left)
            if local.size > 0:
                arr[idx, col] = np.median(local)
    return arr


def prepare_data(
    file_path: str,
    train_row_start: int,
    train_row_end: int,
    test_row_start: int,
    test_row_end: int | None = None,
    feature_col_start: int = 1,
    feature_col_end: int = 77,
    augment_anomaly: bool = False,
    augment_value: float = 1.0,
    remove_zero_var: bool = False,
    sr_clean: bool = False,
    sr_window: int = 3,
    sr_quantile: float = 0.995,
    sr_replace_window: int = 5,
    scaler_fit: str = "train",
):
    """Load SWaT-style excel and return scaled train/test arrays."""
    del augment_anomaly, augment_value

    df = _read_table(file_path, header="infer")
    train_df = df.iloc[train_row_start:train_row_end, feature_col_start:feature_col_end].copy()
    test_stop = None if test_row_end is None or int(test_row_end) <= 0 else int(test_row_end)
    test_df = df.iloc[test_row_start:test_stop, feature_col_start:feature_col_end].copy()

    mapping = {"Inactive": 0, "Active": 1}
    train_df = train_df.replace(mapping).infer_objects(copy=False)
    test_df = test_df.replace(mapping).infer_objects(copy=False)

    train_df = train_df.apply(pd.to_numeric, errors="coerce")
    test_df = test_df.apply(pd.to_numeric, errors="coerce")

    if train_df.isnull().any().any():
        train_df = train_df.fillna(train_df.mean(numeric_only=True))
    if test_df.isnull().any().any():
        test_df = test_df.fillna(test_df.mean(numeric_only=True))

    if remove_zero_var:
        nunique = train_df.nunique(dropna=False)
        keep_mask = nunique.values > 1
        if keep_mask.sum() == 0:
            keep_mask[:] = True
        kept_cols = [c for c, k in zip(train_df.columns.tolist(), keep_mask) if k]
        train_df = train_df[kept_cols]
        test_df = test_df[kept_cols]

    train_values = train_df.values.astype(np.float32)
    test_values = test_df.values.astype(np.float32)
    if sr_clean:
        train_values = spectral_residual_clean(
            train_values,
            window=sr_window,
            quantile=sr_quantile,
            replace_window=sr_replace_window,
        )
        test_values = spectral_residual_clean(
            test_values,
            window=sr_window,
            quantile=sr_quantile,
            replace_window=sr_replace_window,
        )

    scaler = MinMaxScaler(feature_range=(0, 1))
    if scaler_fit == "train":
        fit_values = train_values
    elif scaler_fit == "joint":
        fit_values = np.concatenate([train_values, test_values], axis=0)
    else:
        raise ValueError(f"Unsupported scaler_fit={scaler_fit!r}; expected 'train' or 'joint'.")

    scaler.fit(fit_values)
    train_scaled = scaler.transform(train_values)
    test_scaled = scaler.transform(test_values)
    return train_scaled, test_scaled


def load_point_labels(
    file_path: str,
    train_row_start: int,
    train_row_end: int,
    test_row_start: int,
    test_row_end: int | None = None,
):
    """Read the final column as point-level 0/1 labels."""
    df = _read_table(file_path, header="infer")
    try:
        y_all = pd.to_numeric(df.iloc[:, -1], errors="coerce").fillna(0).astype(int).values
    except Exception:
        y_all = np.zeros(len(df), dtype=np.int32)

    y_train = y_all[train_row_start:train_row_end]
    test_stop = None if test_row_end is None or int(test_row_end) <= 0 else int(test_row_end)
    y_test = y_all[test_row_start:test_stop]
    return y_train.astype(np.int32), y_test.astype(np.int32)


class WindowDataset:
    """Sliding window dataset returning [C, L]."""

    def __init__(self, data: np.ndarray, seq_length: int = 100):
        import torch

        if not isinstance(data, np.ndarray):
            data = np.asarray(data)
        if data.dtype != np.float32:
            data = data.astype(np.float32, copy=False)
        if not data.flags["C_CONTIGUOUS"]:
            data = np.ascontiguousarray(data)
        self.data = torch.from_numpy(data)
        self.seq_length = int(seq_length)

    def __len__(self):
        total = self.data.shape[0]
        return max(0, total - self.seq_length + 1)

    def __getitem__(self, idx: int):
        end = idx + self.seq_length
        window = self.data[idx:end]
        return window.transpose(0, 1).contiguous()


def get_window_dataloader(
    data: np.ndarray,
    seq_length: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = False,
):
    from torch.utils.data import DataLoader

    dataset = WindowDataset(data=data, seq_length=seq_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
    )


def make_window_labels(point_labels: np.ndarray, seq_length: int, score_mode: str = "mean_window") -> np.ndarray:
    labels = np.asarray(point_labels, dtype=np.int32)
    n = len(labels)
    w = max(0, n - seq_length + 1)
    if w == 0:
        return np.zeros(0, dtype=np.int32)

    if score_mode == "last":
        return labels[seq_length - 1 : seq_length - 1 + w].astype(np.int32, copy=False)
    if score_mode not in {"mean_window", "any"}:
        raise ValueError(f"Unsupported score_mode={score_mode!r}; expected 'last' or 'mean_window'.")

    y = np.zeros(w, dtype=np.int32)
    for i in range(w):
        y[i] = 1 if np.max(labels[i : i + seq_length]) > 0 else 0
    return y


def scored_point_labels(point_labels: np.ndarray, seq_length: int, score_mode: str = "mean_window") -> np.ndarray:
    labels = np.asarray(point_labels, dtype=np.int32)
    if score_mode == "last":
        start = max(seq_length - 1, 0)
        return labels[start:].astype(np.int32, copy=False)
    if score_mode in {"mean_window", "any"}:
        return labels
    raise ValueError(f"Unsupported score_mode={score_mode!r}; expected 'last' or 'mean_window'.")


def window_to_point_scores(
    window_scores: np.ndarray,
    seq_length: int,
    agg: str = "max",
    score_mode: str = "mean_window",
    output_length: int | None = None,
) -> np.ndarray:
    w = len(window_scores)
    t = int(output_length) if output_length is not None else (w + seq_length - 1)
    if t <= 0:
        return np.zeros(0, dtype=np.float32)

    if score_mode == "last":
        points = np.zeros(t, dtype=np.float32)
        start = max(seq_length - 1, 0)
        end = min(start + w, t)
        if end > start:
            points[start:end] = np.asarray(window_scores[: end - start], dtype=np.float32)
        return points
    if score_mode not in {"mean_window", "any"}:
        raise ValueError(f"Unsupported score_mode={score_mode!r}; expected 'last' or 'mean_window'.")

    if agg == "max":
        points = np.full(t, -np.inf, dtype=np.float32)
        for i, s in enumerate(window_scores):
            points[i : i + seq_length] = np.maximum(points[i : i + seq_length], s)
        points[points == -np.inf] = 0.0
        return points

    sums = np.zeros(t, dtype=np.float64)
    cnts = np.zeros(t, dtype=np.int32)
    for i, s in enumerate(window_scores):
        sums[i : i + seq_length] += s
        cnts[i : i + seq_length] += 1
    return (sums / np.maximum(cnts, 1)).astype(np.float32)


def merge_window_point_scores(
    window_point_scores: np.ndarray,
    seq_length: int,
    agg: str = "mean",
    output_length: int | None = None,
) -> np.ndarray:
    scores = np.asarray(window_point_scores, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError("window_point_scores must be a 2-D array of shape [num_windows, seq_length].")

    num_windows, width = scores.shape
    if width != int(seq_length):
        raise ValueError(
            f"window_point_scores second dimension ({width}) must match seq_length ({int(seq_length)})."
        )

    total_length = int(output_length) if output_length is not None else (num_windows + width - 1)
    if total_length <= 0:
        return np.zeros(0, dtype=np.float32)

    if agg == "max":
        points = np.full(total_length, -np.inf, dtype=np.float32)
        for i in range(num_windows):
            right = min(i + width, total_length)
            points[i:right] = np.maximum(points[i:right], scores[i, : right - i])
        points[points == -np.inf] = 0.0
        return points

    if agg == "mean":
        sums = np.zeros(total_length, dtype=np.float64)
        cnts = np.zeros(total_length, dtype=np.int32)
        for i in range(num_windows):
            right = min(i + width, total_length)
            span = right - i
            sums[i:right] += scores[i, :span]
            cnts[i:right] += 1
        return (sums / np.maximum(cnts, 1)).astype(np.float32)

    raise ValueError(f"Unsupported agg={agg!r}; expected 'mean' or 'max'.")
