"""Evaluation metrics for HAR benchmarking."""

from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute weighted-F1, accuracy, and macro-F1.

    Parameters
    ----------
    y_true, y_pred : 1-D integer arrays of labels.

    Returns
    -------
    dict with keys: weighted_f1, accuracy, macro_f1
    """
    return {
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
