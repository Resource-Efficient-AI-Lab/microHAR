"""Classical ML pipeline: feature extraction + sklearn/xgboost models."""

from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from ..data.features import extract_features
from .evaluator import compute_metrics


def _make_model(name: str):
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    elif name == "xgboost":
        return XGBClassifier(
            n_estimators=100,
            eval_metric="mlogloss",
            n_jobs=-1,
            random_state=42,
        )
    elif name == "svm":
        return SVC(kernel="rbf", random_state=42)
    else:
        raise ValueError(f"Unknown classical model: {name}")


def train_classical(
    model_name: str,
    train_windows: np.ndarray,
    train_labels: np.ndarray,
    test_windows: np.ndarray,
    test_labels: np.ndarray,
) -> Dict[str, float]:
    """Train a classical ML model and return test metrics.

    Parameters
    ----------
    model_name : one of "random_forest", "xgboost", "svm"
    train_windows, train_labels : (N_train, W, C), (N_train,)
    test_windows, test_labels   : (N_test, W, C), (N_test,)

    Returns
    -------
    metrics dict with weighted_f1, accuracy, macro_f1
    """
    X_train = extract_features(train_windows)
    X_test = extract_features(test_windows)

    clf = _make_model(model_name)
    clf.fit(X_train, train_labels)

    y_pred = clf.predict(X_test)
    return compute_metrics(test_labels, y_pred)
