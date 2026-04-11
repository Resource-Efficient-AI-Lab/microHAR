"""WISDM Smartphone and Smartwatch Activity and Biometrics Dataset loader.

Per the protocol: "Phone + watch acc" at 20 Hz, 51 subjects, 18 activities.

File layout:
  raw/phone/accel/data_{id}_accel_phone.txt
  raw/watch/accel/data_{id}_accel_watch.txt

Each file: comma-separated lines with format:
  subject_id, activity_code, timestamp, x, y, z;
(note trailing semicolon on some lines)

We load phone accel (3 ch) + watch accel (3 ch) = 6 channels.
Merge by timestamp (nearest-neighbor) since phone and watch may have
slightly different sample times.  For simplicity we just load both,
sort by timestamp, and align by index (both are ~20 Hz).
"""

import os
from typing import Optional

import numpy as np

from .base import HARData

ACTIVITY_CODES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "O", "P", "Q", "R", "S",
]

ACTIVITY_NAMES = [
    "Walking", "Jogging", "Stairs", "Sitting", "Standing",
    "Typing", "Brushing Teeth", "Eating Soup", "Eating Chips",
    "Eating Pasta", "Drinking", "Eating Sandwich", "Kicking",
    "Playing Catch", "Dribbling", "Writing", "Clapping", "Folding",
]


def _parse_wisdm_file(path: str) -> Optional[np.ndarray]:
    """Parse a WISDM raw data file.

    Returns array of shape (N, 5): [subject, act_idx, timestamp, x, y, z]
    where act_idx is mapped from activity code.
    """
    act_to_idx = {c: i for i, c in enumerate(ACTIVITY_CODES)}
    rows = []

    if not os.path.isfile(path):
        return None

    with open(path, "r") as f:
        for line in f:
            line = line.strip().rstrip(";").strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            try:
                subj = int(parts[0])
                act = parts[1].strip()
                if act not in act_to_idx:
                    continue
                ts = float(parts[2])
                x = float(parts[3])
                y = float(parts[4])
                z = float(parts[5])
                rows.append([subj, act_to_idx[act], ts, x, y, z])
            except (ValueError, IndexError):
                continue

    if not rows:
        return None
    return np.array(rows)


def load_wisdm(datasets_dir: str) -> HARData:
    root = os.path.join(datasets_dir, "wisdm-dataset", "raw")

    phone_dir = os.path.join(root, "phone", "accel")
    watch_dir = os.path.join(root, "watch", "accel")

    # Discover subject IDs from phone accel files
    subject_ids = set()
    if os.path.isdir(phone_dir):
        for fname in os.listdir(phone_dir):
            if fname.startswith("data_") and fname.endswith("_accel_phone.txt"):
                sid = int(fname.split("_")[1])
                subject_ids.add(sid)

    segments, labels, subjects = [], [], []

    for sid in sorted(subject_ids):
        phone_path = os.path.join(phone_dir, f"data_{sid}_accel_phone.txt")
        watch_path = os.path.join(watch_dir, f"data_{sid}_accel_watch.txt")

        phone_data = _parse_wisdm_file(phone_path)
        watch_data = _parse_wisdm_file(watch_path)

        if phone_data is None or watch_data is None:
            continue
        if len(phone_data) == 0 or len(watch_data) == 0:
            continue

        # Align by truncating to the shorter length
        min_len = min(len(phone_data), len(watch_data))
        phone_data = phone_data[:min_len]
        watch_data = watch_data[:min_len]

        # 6 channels: phone_x, phone_y, phone_z, watch_x, watch_y, watch_z
        sensor = np.column_stack([
            phone_data[:, 3:6],  # phone xyz
            watch_data[:, 3:6],  # watch xyz
        ]).astype(np.float32)

        # Use phone activity labels (should match watch)
        act_labels = phone_data[:, 1].astype(np.int64)

        segments.append(sensor)
        labels.append(act_labels)
        subjects.append(sid)

    return HARData(
        segments=segments,
        labels=labels,
        subjects=subjects,
        num_classes=len(ACTIVITY_CODES),
        class_names=ACTIVITY_NAMES,
        sampling_rate=20,
        num_channels=6,
    )
