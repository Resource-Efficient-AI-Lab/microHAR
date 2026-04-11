from typing import List, Optional, Tuple

import numpy as np

from .base import HARData


def sliding_window(
    segments: List[np.ndarray],
    labels: List[np.ndarray],
    window_size: int = 128,
    stride: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply sliding window to continuous segments.

    Returns
    -------
    windows : (N, W, C)
    win_labels : (N,)  — majority label within each window.
    """
    all_windows: List[np.ndarray] = []
    all_labels: List[int] = []

    for seg, lab in zip(segments, labels):
        T = len(seg)
        for start in range(0, T - window_size + 1, stride):
            end = start + window_size
            all_windows.append(seg[start:end])
            # Majority vote for the window label
            vals, counts = np.unique(lab[start:end], return_counts=True)
            all_labels.append(vals[counts.argmax()])

    if len(all_windows) == 0:
        C = segments[0].shape[1] if len(segments) > 0 else 1
        return np.empty((0, window_size, C)), np.empty((0,), dtype=np.int64)

    return np.stack(all_windows), np.array(all_labels, dtype=np.int64)


def compute_norm_stats(
    windows: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std from training windows.

    Parameters
    ----------
    windows : (N, W, C)

    Returns
    -------
    mean : (C,)
    std  : (C,)
    """
    mean = windows.mean(axis=(0, 1))
    std = windows.std(axis=(0, 1))
    std[std < 1e-8] = 1.0  # avoid division by zero
    return mean, std


def normalize(
    windows: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Per-channel z-score normalization."""
    return (windows - mean) / std


def prepare_fold_data(
    har_data: HARData,
    train_subjects: List[int],
    test_subjects: List[int],
    window_size: int = 128,
    stride: int = 64,
    pre_windowed: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full preprocessing pipeline for one CV fold.

    Returns
    -------
    train_windows, train_labels, test_windows, test_labels
        All z-score normalized using train-fold statistics.
    """
    train_subjects_set = set(train_subjects)
    test_subjects_set = set(test_subjects)

    train_segs, train_labs = [], []
    test_segs, test_labs = [], []

    for seg, lab, subj in zip(har_data.segments, har_data.labels, har_data.subjects):
        if subj in train_subjects_set:
            train_segs.append(seg)
            train_labs.append(lab)
        elif subj in test_subjects_set:
            test_segs.append(seg)
            test_labs.append(lab)

    if pre_windowed:
        # Data is already (N_i, W, C) per segment — just concatenate
        train_windows = np.concatenate(train_segs, axis=0)
        train_labels = np.concatenate(train_labs, axis=0)
        test_windows = np.concatenate(test_segs, axis=0)
        test_labels = np.concatenate(test_labs, axis=0)
    else:
        train_windows, train_labels = sliding_window(
            train_segs, train_labs, window_size, stride
        )
        test_windows, test_labels = sliding_window(
            test_segs, test_labs, window_size, stride
        )

    # Normalize using train statistics
    mean, std = compute_norm_stats(train_windows)
    train_windows = normalize(train_windows, mean, std)
    test_windows = normalize(test_windows, mean, std)

    return train_windows, train_labels, test_windows, test_labels
