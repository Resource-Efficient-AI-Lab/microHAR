"""UCI HAR Dataset loader.

The dataset comes pre-windowed: 128 samples per window at 50 Hz (stride 64).
We load the raw inertial signals (9 channels: body_acc xyz, body_gyro xyz,
total_acc xyz), merge the original train/test splits, and keep subject IDs
so the harness can re-split with subject-grouped CV.

The returned HARData stores each *subject's* windows as a single segment
with shape (N_subj, 128, 9), and labels as (N_subj,).  The pre_windowed
flag in prepare_fold_data must be True for this dataset.
"""

import os
from typing import List

import numpy as np

from .base import HARData

CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

SIGNAL_FILES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]


def _load_split(root: str, split: str):
    """Load one split (train or test) of raw inertial signals."""
    sig_dir = os.path.join(root, split, "Inertial Signals")

    signals = []
    for sig in SIGNAL_FILES:
        fname = f"{sig}_{split}.txt"
        path = os.path.join(sig_dir, fname)
        data = np.loadtxt(path)  # (N, 128)
        signals.append(data)

    # Stack into (N, 128, 9)
    windows = np.stack(signals, axis=-1)

    labels = np.loadtxt(
        os.path.join(root, split, f"y_{split}.txt"), dtype=np.int64
    )
    # Labels are 1-indexed → make 0-indexed
    labels -= 1

    subjects = np.loadtxt(
        os.path.join(root, split, f"subject_{split}.txt"), dtype=np.int64
    )

    return windows, labels, subjects


def load_uci_har(datasets_dir: str) -> HARData:
    root = os.path.join(datasets_dir, "UCI HAR Dataset")

    # Load and merge train + test
    tr_w, tr_l, tr_s = _load_split(root, "train")
    te_w, te_l, te_s = _load_split(root, "test")

    all_windows = np.concatenate([tr_w, te_w], axis=0)
    all_labels = np.concatenate([tr_l, te_l], axis=0)
    all_subjects = np.concatenate([tr_s, te_s], axis=0)

    # Group by subject
    unique_subjects = sorted(set(all_subjects.tolist()))
    segments, labels, subjects = [], [], []

    for subj in unique_subjects:
        mask = all_subjects == subj
        segments.append(all_windows[mask])   # (N_subj, 128, 9)
        labels.append(all_labels[mask])      # (N_subj,)
        subjects.append(subj)

    return HARData(
        segments=segments,
        labels=labels,
        subjects=subjects,
        num_classes=6,
        class_names=CLASS_NAMES,
        sampling_rate=50,
        num_channels=9,
    )
