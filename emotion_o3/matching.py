"""Semantic-only partial assignment with one dummy option per prediction.

Unmatched GT has no extra cost. With two-sided unmatched penalties the real-edge
cutoff would instead be 2*lambda; that is a different objective.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_cost(costs, allowed=None, unmatched_cost=0.4, adaptive_multiplier=1.1):
    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim != 2 or not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError("Expected finite nonnegative two-dimensional costs")
    n, m = costs.shape
    allowed = (
        np.ones((n, m), dtype=bool)
        if allowed is None
        else np.asarray(allowed, dtype=bool)
    )
    if allowed.shape != costs.shape:
        raise ValueError("Allowed-edge mask must have the same shape as costs")
    if unmatched_cost is not None and (
        not np.isfinite(unmatched_cost) or unmatched_cost < 0
    ):
        raise ValueError("Fixed unmatched cost must be finite and nonnegative")
    if not np.isfinite(adaptive_multiplier) or adaptive_multiplier <= 0:
        raise ValueError("Adaptive multiplier must be finite and positive")
    if not n or not m or not allowed.any():
        return [], None
    dummy_cost = (
        max(0.4, adaptive_multiplier * float(costs[allowed].min()))
        if unmatched_cost is None
        else float(unmatched_cost)
    )
    augmented = np.concatenate(
        (np.where(allowed, costs, np.inf), np.full((n, n), dummy_cost)), axis=1
    )
    rows, cols = linear_sum_assignment(augmented)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if j < m]
    assert len(rows) == n
    assert len({i for i, _ in pairs}) == len({j for _, j in pairs}) == len(pairs)
    assert all(allowed[i, j] and costs[i, j] <= dummy_cost + 1e-12 for i, j in pairs)
    return pairs, dummy_cost


def match_similarity(
    similarity, allowed=None, unmatched_cost=0.4, adaptive_multiplier=1.1
):
    similarity = np.asarray(similarity, dtype=np.float64)
    if similarity.ndim != 2 or not np.isfinite(similarity).all():
        raise ValueError("Expected a finite two-dimensional similarity matrix")
    costs = 1.0 - np.clip(similarity, -1.0, 1.0)
    pairs, dummy_cost = match_cost(costs, allowed, unmatched_cost, adaptive_multiplier)
    return [(i, j, float(similarity[i, j])) for i, j in pairs], dummy_cost


def semantic_hungarian(
    predictions, targets, matcher, unmatched_cost=0.4, adaptive_multiplier=1.1
):
    def modality(e):
        return getattr(e, "modality", "visual" if e.bbox is not None else "audio")

    sim = matcher.similarity_matrix(
        [e.text for e in predictions], [e.text for e in targets]
    )
    allowed = np.array(
        [[modality(p) == modality(g) for g in targets] for p in predictions], dtype=bool
    ).reshape(len(predictions), len(targets))
    return match_similarity(sim, allowed, unmatched_cost, adaptive_multiplier)
