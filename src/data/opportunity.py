"""Opportunity Activity Recognition Dataset loader.

Each file is a whitespace-delimited .dat with ~242 columns.
Per the protocol:
- Use locomotion label (last label column before the final gesture columns).
  The standard benchmark column is column 244 (1-indexed) = "Locomotion".
- Forward-fill NaN values.
- 4 subjects (S1-S4), ADL1-5 + Drill sessions each.
- 17 activity classes (including Null/0 which we drop).

We use body-worn IMU accelerometer columns (columns for back, RUA, RLA, LUA, LLA)
as the standard sensor subset — 15 acc channels (5 locations * 3 axes).
"""

import os

import numpy as np

from .base import HARData

# Locomotion labels (column index 243, 0-indexed)
LOCOMOTION_COL = 243

# Activity classes for locomotion (drop 0 = Null)
ACTIVITY_MAP = {
    1: "Stand",
    2: "Walk",
    4: "Sit",
    5: "Lie",
}

# Body-worn accelerometer columns (0-indexed)
# Back: 1-3, RUA: 4-6, RLA: 7-9, LUA: 10-12, LLA: 13-15
# But the actual column positions in the .dat file need to match column_names.txt.
# Standard Opportunity benchmark uses these InertialMeasurementUnit columns:
# Columns (0-indexed): 1..113 are sensor channels.
# A common subset: all "Acc" columns from body sensors.
# We'll use columns 1-45 (accel + gyro from 5 body locations) = first 45 sensor cols.
# More precisely, columns 1..6 (back acc+gyro), 7..12 (RUA), etc.
# For simplicity and generality, use columns 1 through 113 (all body IMU data).
# This matches the approach of many papers. We'll use all 113 sensor columns.
SENSOR_COLS = list(range(1, 114))  # 113 channels


def _load_dat_file(path: str) -> np.ndarray:
    """Load a single .dat file, forward-fill NaN."""
    data = np.loadtxt(path)
    # Forward-fill NaN column by column
    for col in range(data.shape[1]):
        mask = np.isnan(data[:, col])
        if mask.any():
            indices = np.where(~mask, np.arange(len(mask)), 0)
            np.maximum.accumulate(indices, out=indices)
            data[:, col] = data[indices, col]
    return data


def load_opportunity(datasets_dir: str) -> HARData:
    root = os.path.join(datasets_dir, "OpportunityUCIDataset", "dataset")

    sorted_acts = sorted(ACTIVITY_MAP.keys())
    act_to_idx = {a: i for i, a in enumerate(sorted_acts)}
    class_names = [ACTIVITY_MAP[a] for a in sorted_acts]
    num_classes = len(class_names)

    segments, labels, subjects = [], [], []

    for subj in range(1, 5):
        sessions = [f"S{subj}-ADL{i}.dat" for i in range(1, 6)]
        sessions.append(f"S{subj}-Drill.dat")

        subj_segs, subj_labs = [], []

        for sess_file in sessions:
            path = os.path.join(root, sess_file)
            if not os.path.isfile(path):
                continue

            data = _load_dat_file(path)
            loco = data[:, LOCOMOTION_COL].astype(int)

            # Keep only valid locomotion labels
            valid_mask = np.isin(loco, sorted_acts)
            sensor = data[valid_mask][:, SENSOR_COLS].astype(np.float32)
            act = loco[valid_mask]

            if len(sensor) == 0:
                continue

            mapped = np.array([act_to_idx[a] for a in act], dtype=np.int64)
            subj_segs.append(sensor)
            subj_labs.append(mapped)

        if subj_segs:
            # Concatenate all sessions for this subject into one segment
            segments.append(np.concatenate(subj_segs, axis=0))
            labels.append(np.concatenate(subj_labs, axis=0))
            subjects.append(subj)

    return HARData(
        segments=segments,
        labels=labels,
        subjects=subjects,
        num_classes=num_classes,
        class_names=class_names,
        sampling_rate=30,
        num_channels=len(SENSOR_COLS),
    )
