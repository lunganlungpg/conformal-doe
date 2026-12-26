"""Prediction of single plots in a field whose variability changes from place to place."""

from __future__ import annotations

import numpy as np

from .blocks import Interval
from .core import conformal_quantile


def smooth(xy, y, new_xy, length: float = 2.0, noise: float = 1.0) -> np.ndarray:
    """Gaussian-process mean with an exponential covariance. Any other predictor will do."""
    xy, new_xy = np.asarray(xy, float), np.asarray(new_xy, float)
    y = np.asarray(y, float)

    def k(a, b):
        return np.exp(-np.linalg.norm(a[:, None] - b[None], axis=2) / length)

    m = y.mean()
    return m + k(new_xy, xy) @ np.linalg.solve(k(xy, xy) + noise * np.eye(len(xy)), y - m)


def spatial_interval(
    xy, y, target, alpha: float = 0.1, bandwidth: float | None = None, rng=None, **kw
) -> Interval:
    """Interval for the plot at `target` from the other plots of the field.

    Half of the plots train the predictor, the other half calibrate it. With a bandwidth
    h, calibration plots at distance s get weight exp(-s / h), so nearby plots count
    most. Plots of a field are not exchangeable. The guarantee is therefore weaker:
    coverage >= 1 - alpha - sum_i w_i TV_i, where TV_i measures how much the joint
    distribution changes when plot i and the target trade places (Barber et al. 2023).
    Plots without a yield (NaN) are left out.
    """
    rng = np.random.default_rng() if rng is None else rng
    xy, y, target = np.asarray(xy, float), np.asarray(y, float), np.asarray(target, float)
    xy, y = xy[np.isfinite(y)], y[np.isfinite(y)]
    order = rng.permutation(len(y))
    a, b = order[: len(y) // 2], order[len(y) // 2 :]
    fit = smooth(xy[a], y[a], np.vstack([xy[b], target[None]]), **kw)
    scores = np.abs(y[b] - fit[:-1])
    w = None
    if bandwidth is not None:
        w = np.exp(-np.linalg.norm(xy[b] - target, axis=1) / bandwidth)
    q = conformal_quantile(scores, alpha, w)
    return Interval(float(fit[-1] - q), float(fit[-1] + q), float("nan"))
