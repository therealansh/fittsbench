"""Classical Fitts baselines the LLM is measured against.

Plan section 18. The fair comparison for RQ2 is the same-anchor fit: the
regression sees exactly the anchors the model saw, and both predict the same
held-out conditions. A regression fitted on more data than the model received
would not answer the question being asked.

All fits use the Shannon formulation, which is this project's core.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from fittsbench.fit import LineFit, fit_line
from fittsbench.metrics import mae
from fittsbench.models import id_shannon


def _usable(conditions: pd.DataFrame) -> pd.DataFrame:
    return conditions[conditions["time_ms"].notna()]


def full_fit(conditions: pd.DataFrame) -> LineFit:
    """Reference model: a Shannon fit on every condition with a human mean.

    Not a fair RQ2 baseline, because it has seen every held-out condition. It
    brackets the achievable error from above.
    """
    rows = _usable(conditions)
    if len(rows) < 2:
        raise ValueError("full_fit needs at least 2 conditions with a human mean")
    return fit_line(id_shannon(rows["distance"], rows["width"]), rows["time_ms"])


def same_anchor_fit(conditions: pd.DataFrame, anchor_ids) -> LineFit:
    """The main RQ2 baseline: a Shannon fit on exactly the anchors shown.

    Two anchors are the minimum that identifies a two-parameter line, which is
    why the 1-anchor condition is exploratory only and has no regression
    counterpart.
    """
    anchor_ids = list(anchor_ids)
    rows = _usable(conditions[conditions["cond_id"].isin(anchor_ids)])
    if len(rows) < 2:
        raise ValueError(
            f"same_anchor_fit needs at least 2 usable anchors, got {len(rows)}; "
            "a two-parameter line is not identifiable from fewer"
        )
    return fit_line(id_shannon(rows["distance"], rows["width"]), rows["time_ms"])


def predict(fit: LineFit, conditions: pd.DataFrame) -> np.ndarray:
    """Evaluate a fitted line at each condition, in milliseconds."""
    return fit.predict(id_shannon(conditions["distance"], conditions["width"]))


def interpolate(conditions: pd.DataFrame, anchor_ids, targets: pd.DataFrame) -> np.ndarray:
    """Piecewise linear interpolation in Shannon ID between anchors.

    Returns NaN for any target whose ID lies outside the anchor range, because
    this baseline is only defined for interpolation. Plan section 18.3 requires
    that it be labelled as a simple interpolation baseline wherever reported.
    """
    rows = _usable(conditions[conditions["cond_id"].isin(list(anchor_ids))])
    if len(rows) < 2:
        raise ValueError("interpolation needs at least 2 usable anchors")
    x = np.asarray(id_shannon(rows["distance"], rows["width"]), dtype=float)
    y = np.asarray(rows["time_ms"], dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]

    xt = np.asarray(id_shannon(targets["distance"], targets["width"]), dtype=float)
    out = np.interp(xt, x, y)
    return np.where((xt < x[0]) | (xt > x[-1]), np.nan, out)


def admissible_anchor_sets(conditions: pd.DataFrame, k: int) -> list[tuple[str, ...]]:
    """Every k-subset that spreads across as many difficulty levels as possible.

    A set that puts all its anchors on one difficulty level cannot identify a
    slope, so it is not an admissible comparison for a spread-by-design split.
    """
    level = (
        conditions["nominal_id"]
        if conditions["nominal_id"].notna().all()
        else conditions["id_shannon"].round(6)
    )
    levels = dict(zip(conditions["cond_id"], level))
    n_levels = len(set(levels.values()))
    want = min(k, n_levels)
    ids = sorted(conditions["cond_id"])
    return [
        combo
        for combo in combinations(ids, k)
        if len({levels[c] for c in combo}) >= want
    ]


def split_sensitivity(conditions: pd.DataFrame, k: int, anchor_ids) -> dict:
    """Where the pre-registered split sits among all admissible splits.

    Plan section 17.3. One LLM split cannot show that a result survives a
    different anchor choice, and re-running the models over thousands of splits
    is not affordable. Running the classical baseline over every admissible
    split is affordable, and it says whether the chosen split is unusually kind
    or unusually harsh for a same-anchor regression.
    """
    usable = _usable(conditions)
    scores = []
    for combo in admissible_anchor_sets(usable, k):
        held = usable[~usable["cond_id"].isin(combo)]
        if held.empty:
            continue
        try:
            fit = same_anchor_fit(usable, combo)
        except ValueError:
            continue
        scores.append(mae(held["time_ms"], predict(fit, held)))
    if not scores:
        return {"n_splits": 0}

    scores = np.array(scores, dtype=float)
    chosen_held = usable[~usable["cond_id"].isin(list(anchor_ids))]
    chosen = mae(chosen_held["time_ms"], predict(same_anchor_fit(usable, anchor_ids), chosen_held))
    return {
        "n_splits": int(scores.size),
        "chosen_mae": float(chosen),
        "min_mae": float(scores.min()),
        "median_mae": float(np.median(scores)),
        "max_mae": float(scores.max()),
        "percentile_of_chosen": float((scores < chosen).mean() * 100.0),
    }
