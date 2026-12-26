"""Prediction for a new block (site, farm, year) from exchangeable blocks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import conformal_quantile, smallest_sample


@dataclass(frozen=True)
class Interval:
    low: float
    high: float
    level: float  # guaranteed coverage

    @property
    def width(self) -> float:
        return self.high - self.low

    def __contains__(self, x: float) -> bool:
        return bool(self.low <= x <= self.high)


def block_contrast(Y, weights) -> np.ndarray:
    """One number per block: the contrast sum(weights * cell values).

    Y has the blocks on its first axis. For a split-plot trial Y[block, A, B], use the
    outer product of a contrast (or an average) of A and one of B.
    """
    Y, w = np.asarray(Y, float), np.asarray(weights, float)
    if Y.shape[1:] != w.shape:
        raise ValueError("weights must have one value for each cell of a block")
    return (Y * w).sum(axis=tuple(range(1, Y.ndim)))


def new_block(D, alpha: float = 0.1) -> Interval:
    """Interval for the value D of one more block.

    Full conformal prediction with the score |D - mean of all n + 1 values|. If the n + 1
    blocks are exchangeable, coverage is at least 1 - alpha for every n and every
    distribution. Plots inside a block may depend on each other in any way.

    The scores of block i and of the new block y are equal only at y = D_i and at
    y = (2 S - (n + 1) D_i) / (n - 1), S = sum of D, so the set is found exactly.
    """
    D = np.asarray(D, float)
    D = D[np.isfinite(D)]
    n = len(D)
    if n < max(2, smallest_sample(alpha)):
        return Interval(-np.inf, np.inf, 1.0)
    total = D.sum()
    cuts = np.sort(np.concatenate([D, (2 * total - (n + 1) * D) / (n - 1)]))
    span = cuts[-1] - cuts[0] + 1.0
    mids = np.concatenate([[cuts[0] - span], (cuts[1:] + cuts[:-1]) / 2, [cuts[-1] + span]])
    probe = np.concatenate([cuts, mids])
    centre = (total + probe) / (n + 1)
    own = np.abs(probe - centre)
    others = np.abs(D[:, None] - centre[None])
    tol = 1e-12 * (1 + np.abs(D).max())
    p = (1 + (others >= own - tol).sum(0)) / (n + 1)
    inside = np.sort(probe[p > alpha + 1e-12])
    if len(inside) == 0:
        return Interval(float(np.mean(D)), float(np.mean(D)), 1 - alpha)
    # an accepted midpoint stands for its whole gap between two cuts
    k = np.searchsorted(cuts, [inside[0], inside[-1]])
    low = inside[0] if inside[0] in cuts else (cuts[k[0] - 1] if k[0] else -np.inf)
    high = inside[-1] if inside[-1] in cuts else (cuts[k[1]] if k[1] < len(cuts) else np.inf)
    return Interval(float(low), float(high), 1 - alpha)


def _measured(groups) -> list[np.ndarray]:
    """The plots that have a value; blocks without any are left out."""
    kept = [g[np.isfinite(g)] for g in (np.ravel(np.asarray(g, float)) for g in groups)]
    kept = [g for g in kept if len(g)]
    if not kept:
        raise ValueError("no block has a measured plot")
    return kept


def new_plot(groups, alpha: float = 0.1) -> Interval:
    """Interval for one plot in a new block, from several plots per block.

    `groups` is a list of arrays, one per block, for the same treatment. Every block gets
    the same total weight 1/(K + 1), shared by its plots (hierarchical conformal
    prediction, Lee, Barber and Willett). Two one-sided bounds at alpha/2 are combined.
    Needs K >= 2/alpha - 1 blocks for a finite interval. Missing plots (NaN) are left out.
    """
    groups = _measured(groups)
    values = np.concatenate(groups)
    weights = np.concatenate([np.full(len(g), 1 / len(g)) for g in groups])
    high = conformal_quantile(values, alpha / 2, weights)
    low = -conformal_quantile(-values, alpha / 2, weights)
    return Interval(low, high, 1 - alpha)


def pooled_plots(groups, alpha: float = 0.1) -> Interval:
    """The tempting mistake: treat all plots of all blocks as exchangeable."""
    values = np.concatenate(_measured(groups))
    return Interval(
        -conformal_quantile(-values, alpha / 2), conformal_quantile(values, alpha / 2), float("nan")
    )
