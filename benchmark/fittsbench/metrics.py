"""Scoring functions. Arrays in, floats out.

Pure: no file access, no knowledge of runs, no configuration. Every function
drops pairs where either value is missing and raises rather than returning NaN
when nothing finite is left, so a table can never quietly average over a
different n than it claims.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from fittsbench.fit import LineFit, fit_line
from fittsbench.models import id_fitts


def _finite_mask(*arrays) -> np.ndarray:
    """Boolean mask selecting positions finite in every input array.

    Shared by _pairs and n_skipped so the two cannot drift apart in what
    they consider a usable observation.
    """
    arrays = [np.asarray(a, dtype=float) for a in arrays]
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"shape mismatch: {[a.shape for a in arrays]}")
    mask = np.isfinite(arrays[0])
    for a in arrays[1:]:
        mask &= np.isfinite(a)
    return mask


def _pairs(x, y) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    mask = _finite_mask(x, y)
    if not mask.any():
        raise ValueError("no finite pairs to score")
    return x[mask], y[mask]


def n_skipped(x, y) -> int:
    """How many pairs were dropped for missing values. Reported alongside every
    metric so the effective n is always visible."""
    return int((~_finite_mask(x, y)).sum())


def mae(truth, pred) -> float:
    """Mean absolute error, in the units of truth."""
    t, p = _pairs(truth, pred)
    return float(np.mean(np.abs(t - p)))


def rmse(truth, pred) -> float:
    """Root mean squared error, in the units of truth."""
    t, p = _pairs(truth, pred)
    return float(np.sqrt(np.mean((t - p) ** 2)))


def spearman(truth, pred) -> float:
    """Spearman rank correlation, dimensionless.

    Insensitive to scale, so it separates ordering skill from calibration.
    """
    t, p = _pairs(truth, pred)
    return float(stats.spearmanr(t, p).statistic)


def implied_line(ids, pred) -> LineFit:
    """Fit a + b * ID to the predictions themselves.

    Returns a LineFit with intercept and slope in units of truth time, and
    throughput in bits per second. Reports what the model implicitly assumed
    about the performer. RQ1 is answered by comparing these with the fitted
    values from the real data.
    """
    return fit_line(ids, pred)


def recalibrated_mae(truth, pred) -> float:
    """Residual MAE after regressing truth on prediction, in the units of truth.

    Splits total error into a parameter part, removed by the regression, and a
    shape part, which is what remains. A model with the right shape but a
    wrong assumed performer scores a large `mae` and a small
    `recalibrated_mae`; that is the pilot's zero-shot pattern.
    """
    t, p = _pairs(truth, pred)
    if np.allclose(p, p[0]):
        raise ValueError("predictions are constant; recalibration is undefined")
    res = stats.linregress(p, t)
    return float(np.mean(np.abs(t - (res.intercept + res.slope * p))))


# ---------------------------------------------------------------------------
# Benchmark metrics. Plan sections 20 and 21.
# ---------------------------------------------------------------------------

BOOTSTRAP_SEED = 518
BOOTSTRAP_RESAMPLES = 10_000


def condition_errors(truth, preds_by_repeat) -> np.ndarray:
    """Per-condition absolute error, averaged across repeated calls.

        e_i = mean_r |pred_ir - y_i|

    This is deliberately not the error of an averaged prediction. Averaging the
    predictions first would report the accuracy of a three-call ensemble that
    nobody would actually deploy; averaging the errors reports what one typical
    call costs you. In the units of truth.
    """
    t = np.asarray(truth, dtype=float)
    reps = [np.asarray(p, dtype=float) for p in preds_by_repeat]
    if not reps:
        raise ValueError("no repeats supplied")
    for r in reps:
        if r.shape != t.shape:
            raise ValueError(f"repeat shape {r.shape} does not match truth {t.shape}")
    return np.mean([np.abs(r - t) for r in reps], axis=0)


def primary_mae(truth, preds_by_repeat) -> float:
    """The headline error: mean over conditions of the repeat-averaged error."""
    e = condition_errors(truth, preds_by_repeat)
    finite = e[np.isfinite(e)]
    if finite.size == 0:
        raise ValueError("no finite condition errors")
    return float(np.mean(finite))


def repeat_maes(truth, preds_by_repeat) -> list[float]:
    """MAE computed separately for each repeat, in the units of truth."""
    return [mae(truth, p) for p in preds_by_repeat]


def repeat_sd(truth, preds_by_repeat) -> float:
    """Standard deviation across the per-repeat MAEs, in the units of truth.

    Reported because the current frontier models do not accept a sampling
    temperature, so repeated calls are not expected to be identical and the
    spread is part of the result rather than noise to be hidden.
    """
    values = repeat_maes(truth, preds_by_repeat)
    if len(values) < 2:
        return float("nan")
    return float(np.std(values, ddof=1))


def bootstrap_ci(
    errors,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile interval from resampling condition-level errors.

    This resamples CONDITIONS, not participants, so it describes how much the
    reported mean depends on which conditions happened to be in the table. It
    is not a confidence interval for a population of users, and the report must
    call it a condition-resampling interval. With 16 conditions for MacKenzie
    and 8 for the Pointing Dynamics Dataset, it is a descriptive summary of a
    small set rather than an inferential claim.
    """
    e = np.asarray(errors, dtype=float)
    e = e[np.isfinite(e)]
    if e.size == 0:
        raise ValueError("no finite errors to resample")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, e.size, size=(resamples, e.size))
    means = e[draws].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def equal_id_delta(predictions: dict[str, float], pairs) -> pd.DataFrame:
    """Absolute prediction difference within each equal-ID condition pair.

        delta = |T(D1, W1) - T(D2, W2)|

    Two conditions can share a nominal index of difficulty while differing in
    both distance and width. A model applying a difficulty-only rule predicts
    the same time for both.

    This is a diagnostic, not evidence about internal representation. A delta
    of zero shows the predictions are consistent with a difficulty-only rule;
    it does not show that the model used Fitts' law to produce them. Delta is
    in the units of the predictions.
    """
    rows = []
    for a, b in pairs:
        if a not in predictions or b not in predictions:
            continue
        rows.append(
            {
                "cond_a": a,
                "cond_b": b,
                "pred_a": predictions[a],
                "pred_b": predictions[b],
                "abs_delta": abs(predictions[a] - predictions[b]),
            }
        )
    return pd.DataFrame(rows, columns=["cond_a", "cond_b", "pred_a", "pred_b", "abs_delta"])
