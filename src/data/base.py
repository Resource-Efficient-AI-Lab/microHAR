from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class HARData:
    """Unified container returned by every dataset loader.

    segments : list of (T_i, C) arrays — one continuous recording each.
    labels   : list of (T_i,) arrays  — per-sample activity label.
    subjects : list of int            — subject id for each segment.
    """
    segments: List[np.ndarray]
    labels: List[np.ndarray]
    subjects: List[int]
    num_classes: int
    class_names: List[str]
    sampling_rate: int
    num_channels: int


class WindowedHARDataset(Dataset):
    """PyTorch Dataset wrapping pre-windowed numpy arrays."""

    def __init__(self, windows: np.ndarray, labels: np.ndarray):
        # windows: (N, W, C),  labels: (N,)
        self.windows = torch.as_tensor(windows, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.windows[idx], self.labels[idx]
