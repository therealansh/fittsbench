"""Pointing Dynamics Dataset.

Müller, J., Oulasvirta, A., Murray-Smith, R. (2017). Control theoretic models
of pointing. ACM TOCHI 24(4), Article 27.

Reciprocal one-dimensional mouse pointing, 12 participants, 8 conditions at
nominal Shannon IDs 2, 4, 6 and 8, 7,732 trajectories in total.

Two distinctions in this module are fixed by the plan and must not drift.

Sampling rate. The mouse hardware was sampled at 1,000 Hz, but the paper's
preprocessing downsamples to 500 Hz before releasing the Processed Data. The
Processed Data is what the OFC4HCI code consumes and what this project uses, so
one index is 2 ms, not 1 ms. Treating hardware rate as processed rate would
halve every reported time.

Timing variable. `N1 - N0` spans one click to the next. It contains a
pre-movement interval, the pointer motion, any corrections, settling and the
click itself. It is a click-to-click interval, not pure movement time, and the
project never calls it that. `ndelta` is an algorithmic velocity/acceleration
onset estimate, so `N1 - ndelta` is a threshold-onset-to-click interval and not
a physiological reaction-time subtraction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fittsbench._types import CONDITION_COLS, TRIAL_COLS, DatasetUnavailable, validate
from fittsbench.models import id_fitts, id_shannon

CSV = Path(__file__).resolve().parents[2] / "data" / "pdd_conditions.csv"
DIR = Path(__file__).resolve().parents[2] / "data" / "pdd"
PICKLE = DIR / "PD-Dataset.pickle"
SOURCE = "pdd_mueller2017"

PRIMARY_TIME_VAR = "pdd_click_to_click"
SECONDARY_TIME_VAR = "pdd_threshold_onset_to_click"

# Processed Data sampling rate from Müller et al. (2017): 1,000 Hz acquisition
# downsampled to 500 Hz during preprocessing.
PROCESSED_HZ = 500.0
MS_PER_INDEX = 1000.0 / PROCESSED_HZ  # 2.0 ms
DT_SECONDS = 1.0 / PROCESSED_HZ       # 0.002 s

# Engineering tolerance chosen by this project, not stated in the paper: 1% of
# the nominal sample interval.
DT_TOLERANCE_SECONDS = 0.00002

EXPECTED_PARTICIPANTS = 12
EXPECTED_TRAJECTORIES = 7732
EXPECTED_CONDITIONS = 8
EXPECTED_NOMINAL_IDS = (2.0, 4.0, 6.0, 8.0)

# The Processed Data link named in the OFC4HCI README was checked on 2026-09-06
# and is dead: http://joergmueller.info/controlpointing/ returns HTTP 301 to a
# University of Bayreuth URL returning HTTP 404. The OFC4HCI repository itself
# ships PD-Dataset.pickle, which is the fallback this loader uses.
DOWNLOAD_NOTE = (
    "pdd: PD-Dataset.pickle not found under data/pdd/. The Processed Data link "
    "in the OFC4HCI README (http://joergmueller.info/controlpointing/) was dead "
    "when checked on 2026-09-06 (301 to a 404), but the OFC4HCI repository "
    "itself ships PD-Dataset.pickle. Copy it to data/pdd/PD-Dataset.pickle. "
    "Condition metadata is committed and usable without it; only the human "
    "condition means require the trial indices."
)

# Plan section 12.2. The pickle carries processed-data indices and no
# timestamps, so the sample interval cannot be re-measured from it. Every run
# built on this loader records that its time base was inherited from the
# published 500 Hz preprocessing rather than verified locally.
TIME_BASE_PROVENANCE = (
    "inherited: PD-Dataset.pickle carries processed-data indices with no "
    "timestamp column, so 2 ms per index comes from Mueller et al. (2017), "
    "where 1,000 Hz acquisition is downsampled to 500 Hz. Not re-measured."
)


def load_conditions() -> pd.DataFrame:
    """Condition metadata only, with no human times.

    Always available: the geometry is published in the paper and in the OFC4HCI
    condition table, so it is committed to the repository. `time_ms` is missing
    until the trajectories are obtained and aggregated.
    """
    raw = pd.read_csv(CSV)
    D = raw["distance_mm"].astype(float)
    W = raw["width_mm"].astype(float)
    conds = pd.DataFrame(
        {
            "dataset": "pdd",
            "cond_id": [
                f"ID{n:g}_D{d:g}" for n, d in zip(raw["nominal_id"], raw["distance_mm"])
            ],
            "distance": D,
            "width": W,
            "geom_units": "mm",
            "distance_px": raw["distance_px"].astype(float),
            "width_px": raw["width_px"].astype(float),
            "id_fitts": id_fitts(D, W),
            "id_shannon": id_shannon(D, W),
            "nominal_id": raw["nominal_id"].astype(float),
            "time_ms": np.nan,
            "time_var": PRIMARY_TIME_VAR,
            "err_rate": np.nan,
            "n": pd.NA,
            "source": SOURCE,
        }
    )
    return validate(conds, CONDITION_COLS, "pdd conditions")


def indices_to_ms(start_index, end_index) -> np.ndarray:
    """Convert a processed-data index span to milliseconds.

    One processed index is 2 ms because the Processed Data is 500 Hz. Any
    caller that has real timestamps should verify them with `check_time_base`
    first; a caller working from indices alone must record that its time base
    was inherited from the paper rather than measured.
    """
    start = np.asarray(start_index, dtype=float)
    end = np.asarray(end_index, dtype=float)
    if np.any(end < start):
        raise ValueError("end index precedes start index; trial ordering is invalid")
    return (end - start) * MS_PER_INDEX


def check_time_base(timestamps_seconds) -> float:
    """Gate C. Verify the processed sample interval against the 500 Hz claim.

    Returns the measured mean dt in seconds. Raises GateFailure if it falls
    outside the project's 1% tolerance around 0.002 s, because a different
    sample interval would silently rescale every reported time.
    """
    from fittsbench._types import GateFailure

    t = np.asarray(timestamps_seconds, dtype=float)
    if t.size < 2:
        raise GateFailure("time base check needs at least 2 timestamps")
    dt = float(np.mean(np.diff(t)))
    if abs(dt - DT_SECONDS) > DT_TOLERANCE_SECONDS:
        raise GateFailure(
            f"processed sample interval is {dt:.6f} s, expected "
            f"{DT_SECONDS:.6f} s within {DT_TOLERANCE_SECONDS:.5f} s. The "
            "Processed Data should be 500 Hz; 1,000 Hz is the mouse hardware "
            "rate, not the processed rate."
        )
    return dt


def trials_from_indices(frame: pd.DataFrame, time_var: str = PRIMARY_TIME_VAR) -> pd.DataFrame:
    """Build trial rows from an OFC4HCI-style index frame.

    Expects columns `participant`, `cond_id`, `N0`, `ndelta`, `N1`. The primary
    variable spans N0 to N1; the secondary spans ndelta to N1.
    """
    if time_var == PRIMARY_TIME_VAR:
        start = frame["N0"]
    elif time_var == SECONDARY_TIME_VAR:
        start = frame["ndelta"]
    else:
        raise ValueError(
            f"unknown PDD time_var {time_var!r}; expected {PRIMARY_TIME_VAR!r} "
            f"or {SECONDARY_TIME_VAR!r}"
        )
    trials = pd.DataFrame(
        {
            "dataset": "pdd",
            "participant": frame["participant"].astype(str),
            "cond_id": frame["cond_id"].astype(str),
            "time_ms": indices_to_ms(start, frame["N1"]),
            "time_var": time_var,
        }
    )
    return validate(trials, TRIAL_COLS, f"pdd trials [{time_var}]")


def load_index_frame(path: Path | None = None) -> pd.DataFrame:
    """Read the OFC4HCI index pickle.

    One row per (participant, condition, direction), each holding parallel
    arrays of trial indices. It contains no timestamps, only processed-data
    indices, which is why the time base is inherited rather than measured.
    """
    path = Path(path) if path is not None else PICKLE
    if not path.exists():
        raise DatasetUnavailable(DOWNLOAD_NOTE)
    frame = pd.read_pickle(path)
    missing = {"User", "Direction", "Distance", "Width", "N0", "ndelta", "N1"} - set(frame.columns)
    if missing:
        raise DatasetUnavailable(
            f"{path} is not the expected OFC4HCI index frame: missing {sorted(missing)}"
        )
    return frame


def _condition_key() -> dict[tuple[int, int], str]:
    """Map (distance_px, width_px) to the committed condition id.

    The pickle identifies conditions by pixel geometry only. Joining through
    the committed table is what attaches the physical millimetres that the
    prompts need, and an unrecognised pair is an error rather than a silently
    dropped condition.
    """
    raw = pd.read_csv(CSV)
    return {
        (int(r.distance_px), int(r.width_px)): f"ID{r.nominal_id:g}_D{r.distance_mm:g}"
        for r in raw.itertuples()
    }


def explode_index_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten the per-row arrays into one row per trial.

    Produces the scalar `participant`/`cond_id`/`N0`/`ndelta`/`N1` frame that
    `trials_from_indices` consumes, so the index-to-time semantics stay in one
    tested place.
    """
    key = _condition_key()
    parts = []
    for row in frame.itertuples():
        pair = (int(row.Distance), int(row.Width))
        if pair not in key:
            raise DatasetUnavailable(
                f"pdd: condition {pair} (distance_px, width_px) is not in "
                f"{CSV.name}; the pickle and the committed condition table disagree"
            )
        n = len(row.N0)
        parts.append(
            pd.DataFrame(
                {
                    "participant": str(row.User),
                    "direction": row.Direction,
                    "cond_id": key[pair],
                    "N0": np.asarray(row.N0, dtype=float),
                    "ndelta": np.asarray(row.ndelta, dtype=float),
                    "N1": np.asarray(row.N1, dtype=float),
                }
            )
        )
        if n == 0:
            parts.pop()
    return pd.concat(parts, ignore_index=True)


def load(time_var: str = PRIMARY_TIME_VAR, path: Path | None = None):
    """Load (trials, conditions) with human condition means.

    Directions are pooled within a participant and condition, per the plan's
    aggregation rule. The condition mean is the equal-weight mean of the
    participant means; the pooled-trial mean is carried alongside as a
    sensitivity check.
    """
    from fittsbench.conditions import condition_means

    exploded = explode_index_frame(load_index_frame(path))
    trials = trials_from_indices(exploded, time_var)

    means = condition_means(trials).set_index("cond_id")
    conds = load_conditions()
    conds["time_var"] = time_var
    conds["time_ms"] = conds["cond_id"].map(means["time_ms"])
    conds["n"] = conds["cond_id"].map(means["n_participants"]).astype("Int64")
    conds["source"] = f"{SOURCE}:{time_var}"
    return trials, validate(conds, CONDITION_COLS, "pdd conditions")
