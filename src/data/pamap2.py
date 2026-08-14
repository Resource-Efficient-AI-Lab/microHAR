"""PAMAP2 Physical Activity Monitoring Dataset loader.

Each subject file is a continuous stream with columns:
  timestamp, activity_id, heart_rate,
  then 3 IMUs (hand, chest, ankle) each with:
    temperature, acc_16g (x,y,z), acc_6g (x,y,z), gyro (x,y,z), mag (x,y,z)
    = 1 + 3 + 3 + 3 + 3 = 13 columns per IMU
Total columns = 1 (ts) + 1 (act) + 1 (hr) + 3*13 = 42, but some cols may be
orientation quaternion. Standard approach: use acc_16g + gyro + mag per IMU.

Per the protocol:
- Drop rows where any IMU column is NaN.
- Activity 0 = transient/no-activity → drop.
- Use Protocol/ subjects only (not Optional/).
- 9 subjects (101-109), 18 activities after filtering.
"""

import os

import numpy as np

from .base import HARData

# PAMAP2 activity IDs → names (protocol activities only)
ACTIVITY_MAP = {
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    7: "Nordic walking",
    9: "watching TV",
    10: "computer work",
    11: "car driving",
    12: "ascending stairs",
    13: "descending stairs",
    16: "vacuum cleaning",
    17: "ironing",
    18: "folding laundry",
    19: "house cleaning",
    20: "playing soccer",
    24: "rope jumping",
}

# Columns to keep for sensor data (0-indexed after timestamp, activityID, heartrate)
# Each IMU block: temp(1), acc_16g(3), acc_6g(3), gyro(3), mag(3) = 13 cols
# We keep acc_16g + gyro + mag = 9 per IMU = 27 total
# IMU offsets (after col 2 = heart_rate):
#   hand:  cols 3..15   → acc_16g: 4-6,  gyro: 10-12, mag: 13-15 (0-idx in block: 1-3, 7-9, 10-12)
#   chest: cols 16..28  → same offsets
#   ankle: cols 29..41  → same offsets
def _imu_cols(base: int):
    """Return column indices for acc_16g(3) + gyro(3) + mag(3) from one IMU block."""
    return [
        base + 1, base + 2, base + 3,       # acc_16g x,y,z
        base + 7, base + 8, base + 9,        # gyro x,y,z
        base + 10, base + 11, base + 12,     # mag x,y,z
    ]

SENSOR_COLS = _imu_cols(3) + _imu_cols(16) + _imu_cols(29)  # 27 columns


# The six PAMAP2 activities with direct UCI HAR equivalents:
# lying, sitting, standing, walking, ascending stairs, descending stairs
UCI_HAR_EQUIVALENT_IDS = [1, 2, 3, 4, 12, 13]


def load_pamap2(datasets_dir: str, activity_ids=None) -> HARData:
    root = os.path.join(datasets_dir, "PAMAP2_Dataset", "Protocol")

    # Build contiguous label mapping
    sorted_acts = sorted(activity_ids) if activity_ids else sorted(ACTIVITY_MAP.keys())
    act_to_idx = {a: i for i, a in enumerate(sorted_acts)}
    class_names = [ACTIVITY_MAP[a] for a in sorted_acts]
    num_classes = len(class_names)

    segments, labels, subjects = [], [], []

    for subj_id in range(101, 110):
        path = os.path.join(root, f"subject{subj_id}.dat")
        if not os.path.isfile(path):
            continue

        data = np.loadtxt(path)
        act_col = data[:, 1].astype(int)

        # Drop transient (activity 0) and activities not in protocol
        valid_mask = np.isin(act_col, sorted_acts)
        data = data[valid_mask]
        act_col = act_col[valid_mask]

        sensor = data[:, SENSOR_COLS]

        # Drop rows with NaN in sensor columns
        nan_mask = ~np.any(np.isnan(sensor), axis=1)
        sensor = sensor[nan_mask]
        act_col = act_col[nan_mask]

        if len(sensor) == 0:
            continue

        mapped_labels = np.array([act_to_idx[a] for a in act_col], dtype=np.int64)

        segments.append(sensor.astype(np.float32))
        labels.append(mapped_labels)
        subjects.append(subj_id)

    return HARData(
        segments=segments,
        labels=labels,
        subjects=subjects,
        num_classes=num_classes,
        class_names=class_names,
        sampling_rate=100,
        num_channels=len(SENSOR_COLS),
    )


def load_pamap2_6(datasets_dir: str) -> HARData:
    """PAMAP2 restricted to the six UCI HAR-equivalent activities."""
    return load_pamap2(datasets_dir, activity_ids=UCI_HAR_EQUIVALENT_IDS)
