"""Condition-level construction from trial-level records.

Plan section 14. Aggregation is a design choice of this project, not a rule
taken from the source papers, and the choice matters: participants contribute
different numbers of retained trials, so pooling every trial equally would let
a participant with more surviving trajectories pull the condition mean toward
their own speed.

The primary rule is therefore two-stage. Compute each participant's mean within
each condition, then average those participant means with equal weight. The
pooled-trial mean is computed alongside it as a sensitivity analysis, and the
report must state which one is primary.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fittsbench._types import TRIAL_COLS, validate


def participant_means(trials: pd.DataFrame) -> pd.DataFrame:
    """Mean time per participant per condition, in milliseconds."""
    trials = validate(trials, TRIAL_COLS, "trials")
    return (
        trials.groupby(["dataset", "cond_id", "time_var", "participant"], as_index=False)[
            "time_ms"
        ]
        .mean()
        .rename(columns={"time_ms": "participant_mean_ms"})
    )


def condition_means(trials: pd.DataFrame) -> pd.DataFrame:
    """Condition-level means under both aggregation rules.

    Returns one row per (dataset, cond_id, time_var) with:

      time_ms          equal-weight mean of participant means. PRIMARY.
      pooled_time_ms   mean over all retained trials. Sensitivity only.
      n_participants   participants contributing to the primary mean.
      n_trials         retained trials behind the pooled mean.

    Both are in milliseconds. The two differ whenever participants contribute
    unequal numbers of trials, which is exactly the case the primary rule
    exists to guard against.
    """
    trials = validate(trials, TRIAL_COLS, "trials")
    per_participant = participant_means(trials)

    primary = (
        per_participant.groupby(["dataset", "cond_id", "time_var"], as_index=False)
        .agg(time_ms=("participant_mean_ms", "mean"), n_participants=("participant_mean_ms", "size"))
    )
    pooled = (
        trials.groupby(["dataset", "cond_id", "time_var"], as_index=False)
        .agg(pooled_time_ms=("time_ms", "mean"), n_trials=("time_ms", "size"))
    )
    return primary.merge(pooled, on=["dataset", "cond_id", "time_var"], how="left")


def equal_id_pairs(conditions: pd.DataFrame) -> list[tuple[str, str]]:
    """Condition pairs that share a nominal index of difficulty.

    The Pointing Dynamics Dataset contains two physical conditions per nominal
    ID, differing in both distance and width. Those pairs are the input to the
    equal-ID diagnostic in plan section 21.
    """
    pairs: list[tuple[str, str]] = []
    if conditions["nominal_id"].isna().all():
        return pairs
    for _, group in conditions.dropna(subset=["nominal_id"]).groupby("nominal_id"):
        ids = sorted(group["cond_id"])
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pairs.append((ids[i], ids[j]))
    return pairs
