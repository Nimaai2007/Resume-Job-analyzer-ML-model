"""Comprehensive evaluation metrics for the compatibility model.

Provides classification metrics, ranking metrics (NDCG@K, Precision@K),
probability calibration (Brier score), and optimal threshold selection.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float | None]:
    """Return a dict of standard classification metrics.

    Returns *None* for metrics that require both classes to be present
    when only one class exists in ``y_true``.
    """
    has_both = len(set(y_true)) > 1
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)) if has_both else None,
        "brier_score": float(brier_score_loss(y_true, y_proba)),
    }


# ---------------------------------------------------------------------------
# Optimal threshold via Youden's J statistic
# ---------------------------------------------------------------------------

def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> float:
    """Find the probability threshold that maximises Youden's J = TPR - FPR.

    Falls back to 0.5 when ROC computation is not possible (single class).
    """
    if len(set(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(thresholds[best_idx])


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------

def _dcg(relevances: np.ndarray, k: int) -> float:
    """Discounted cumulative gain at k."""
    relevances = relevances[:k]
    if len(relevances) == 0:
        return 0.0
    discounts = np.log2(np.arange(1, len(relevances) + 1) + 1)
    return float(np.sum(relevances / discounts))


def ndcg_at_k(y_true: np.ndarray, y_scores: np.ndarray, k: int = 5) -> float:
    """Normalised Discounted Cumulative Gain at *k*.

    ``y_true`` is an array of binary relevance labels (0/1).
    ``y_scores`` are model-predicted scores used for ranking.
    """
    order = np.argsort(-y_scores)
    sorted_true = y_true[order]
    dcg = _dcg(sorted_true.astype(float), k)
    ideal_order = np.argsort(-y_true.astype(float))
    ideal_true = y_true[ideal_order].astype(float)
    idcg = _dcg(ideal_true, k)
    if idcg == 0:
        return 0.0
    return dcg / idcg


def precision_at_k(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    k: int = 5,
) -> float:
    """Precision at *k*: fraction of the top-*k* predictions that are relevant."""
    order = np.argsort(-y_scores)
    top_k_true = y_true[order][:k]
    if len(top_k_true) == 0:
        return 0.0
    return float(np.mean(top_k_true))


def compute_ranking_metrics(
    group_ids: Sequence[str],
    y_true: np.ndarray,
    y_scores: np.ndarray,
    k: int = 5,
) -> dict[str, float]:
    """Compute average NDCG@K and Precision@K across groups.

    ``group_ids`` assigns each sample to a group (e.g. a resume).
    Ranking metrics are computed per group and averaged.
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    groups: dict[str, list[int]] = {}
    for idx, gid in enumerate(group_ids):
        groups.setdefault(gid, []).append(idx)

    ndcg_values, prec_values = [], []
    for indices in groups.values():
        if len(indices) < 2:
            continue
        idx_arr = np.array(indices)
        g_true = y_true[idx_arr]
        g_scores = y_scores[idx_arr]
        # Need at least one positive to compute ranking metrics
        if g_true.sum() == 0:
            continue
        ndcg_values.append(ndcg_at_k(g_true, g_scores, k))
        prec_values.append(precision_at_k(g_true, g_scores, k))

    return {
        f"ndcg@{k}": float(np.mean(ndcg_values)) if ndcg_values else 0.0,
        f"precision@{k}": float(np.mean(prec_values)) if prec_values else 0.0,
    }
