"""Least squares fitting of the Fitts line, and its cross-validated error."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from fittsbench.models import fitts_mt


@dataclass(frozen=True)
class LineFit:
    """A fitted line MT = a + b * ID.

    `a` is in milliseconds, `b` in milliseconds per bit, `r` is the Pearson
    correlation of the fit, and `throughput_bps` is 1000 / b, in bits per
    second.
    """

    a: float
    b: float
    r: float
    throughput_bps: float

    def predict(self, ids) -> np.ndarray:
        """Evaluate the fitted line at given indices of difficulty.

        Delegates to `models.fitts_mt` so the law T = a + b * ID exists in
        exactly one place. Takes index of difficulty in bits, returns
        milliseconds.
        """
        return fitts_mt(ids, a=self.a, b=self.b)


def _finite_pairs(x, y) -> tuple[np.ndarray, np.ndarray]:
    """Drop pairs where either value is non-finite.

    Args:
        x: First variable.
        y: Second variable.

    Returns:
        Tuple of (x, y) with non-finite rows removed.

    Raises:
        ValueError: If fewer than 2 finite pairs remain.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        raise ValueError("fit requires at least 2 finite (x, y) pairs")
    return x[mask], y[mask]


def fit_line(ids, values) -> LineFit:
    """Ordinary least squares fit of values on ids. NaN rows are dropped."""
    x, y = _finite_pairs(ids, values)
    res = stats.linregress(x, y)
    slope = float(res.slope)
    throughput = 1000.0 / slope if slope != 0.0 else float("inf")
    return LineFit(
        a=float(res.intercept),
        b=slope,
        r=float(res.rvalue),
        throughput_bps=throughput,
    )


def loo_cv_mae(ids, values) -> float:
    """Leave-one-out cross-validated mean absolute error, in the units of values.

    Refits the line with each point held out and averages the absolute error
    on the held-out point. Reported by PLAN.md M1 for the Shannon fit.
    """
    x, y = _finite_pairs(ids, values)
    if x.size < 3:
        raise ValueError("LOO-CV requires at least 3 finite (x, y) pairs")
    errors = []
    for i in range(x.size):
        keep = np.ones(x.size, dtype=bool)
        keep[i] = False
        f = fit_line(x[keep], y[keep])
        errors.append(abs(y[i] - float(f.predict(x[i]))))
    return float(np.mean(errors))
