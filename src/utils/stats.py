"""Statistical comparison utilities."""

from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon


def wilcoxon_test(
    scores_a: List[float],
    scores_b: List[float],
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Wilcoxon signed-rank test (paired) across CV folds.

    Parameters
    ----------
    scores_a, scores_b : per-fold metric values for two models.
    alpha : significance level.

    Returns
    -------
    dict with statistic, p_value, significant (bool).
    """
    a = np.array(scores_a)
    b = np.array(scores_b)

    if np.allclose(a, b):
        return {"statistic": 0.0, "p_value": 1.0, "significant": False}

    stat, p = wilcoxon(a, b)
    return {
        "statistic": float(stat),
        "p_value": float(p),
        "significant": p < alpha,
    }
