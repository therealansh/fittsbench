"""Record types and DataFrame schemas shared by every layer.

This module imports nothing from the rest of the package, so any layer can
import it without creating a cycle.

Two conventions that the plan makes load bearing:

Terminology. There is no single "movement time" column. Datasets measure
different intervals with different event boundaries, so every condition row
names its dependent variable in `time_var` and every table must carry that
name through. See plan section 5.

Units. `err_rate` is a proportion in [0, 1] internally and is converted to a
percentage only in prompt text and printed tables. Geometry is carried in the
units the source used, named in `geom_units`, with pixel geometry kept
alongside it for provenance where the source provides both.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import pandas as pd

# Dependent variables. Never use one label for all datasets: MacKenzie's
# movement time and the Pointing Dynamics Dataset's click-to-click interval do
# not have the same event boundaries (plan section 5).
TIME_VARS = (
    "mackenzie_mt",                   # MacKenzie 1992 Table 1 movement time
    "pdd_click_to_click",             # PDD primary: 2 * (N1 - N0) ms at 500 Hz
    "pdd_threshold_onset_to_click",   # PDD secondary: 2 * (N1 - ndelta) ms
    "heldout_selection_time",         # personal-device pointer-up to pointer-up time
)

CONDITION_COLS: dict[str, object] = {
    "dataset": str,           # "mackenzie" | "pdd"
    "cond_id": str,           # stable, unique within dataset
    "distance": float,        # amplitude A or target-centre distance D, in geom_units
    "width": float,           # target width W, in geom_units
    "geom_units": str,        # "experimental_units" | "mm"
    "distance_px": float,     # pixel geometry for provenance; NaN when unknown
    "width_px": float,        # pixel geometry for provenance; NaN when unknown
    "id_fitts": float,        # log2(2 * distance / width)
    "id_shannon": float,      # log2(distance / width + 1)
    "nominal_id": float,      # ID the source declares for the condition; NaN if none
    "time_ms": float,         # human condition mean of time_var; NaN if none
    "time_var": str,          # one of TIME_VARS, or "" when no timing is present
    "err_rate": float,        # proportion in [0, 1]; NaN when unknown
    "n": "Int64",             # units behind the mean (trials or participants)
    "source": str,            # provenance tag
}

TRIAL_COLS: dict[str, object] = {
    "dataset": str,
    "participant": str,
    "cond_id": str,
    "time_ms": float,
    "time_var": str,
}


def validate(df: pd.DataFrame, cols: dict[str, object], name: str) -> pd.DataFrame:
    """Check that `df` carries every column in `cols`, then coerce and reorder.

    Returns a new frame with exactly the schema columns in schema order. Raises
    ValueError naming every missing column at once, so a broken loader reports
    all of its problems in one run rather than one per attempt.
    """
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    out = df.loc[:, list(cols)].copy()
    for col, dtype in cols.items():
        out[col] = out[col].astype(dtype)
    return out.reset_index(drop=True)


class DatasetUnavailable(Exception):
    """Raised by a loader for a dataset that is known but not present.

    Carries a human readable reason that `make data` prints and that analysis
    provenance records, so an absent dataset is reported rather than silently
    missing.
    """


class GateFailure(Exception):
    """Raised when a mandatory validation gate fails.

    The plan's gates are stop conditions, not warnings: a failed gate means a
    downstream number would be untrustworthy, so the pipeline halts.
    """


@dataclass(frozen=True)
class Usage:
    """Token counts and wall clock latency for one provider call."""

    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


@dataclass(frozen=True)
class Prediction:
    """One parsed prediction for one condition.

    `value` is in milliseconds for the time task and a proportion in [0, 1] for
    the error-rate task.
    """

    cond_id: str
    value: float


@dataclass(frozen=True)
class RunSpec:
    """One fully resolved cell of the experiment matrix.

    `run_id` hashes every field, including the rendered prompt and the repeat
    index. Including the repeat index keeps repeated calls distinct; including
    the prompt means editing a template produces new ids rather than colliding
    with runs already recorded.
    """

    dataset: str
    task: str                  # "time" | "error"
    time_var: str
    model: str
    n_anchors: int
    anchor_cond_ids: tuple[str, ...]
    scored_cond_ids: tuple[str, ...]
    split_seed: int
    prompt_version: str
    prompt: str
    repeat: int
    protocol_version: int
    representation: str = "text"
    image_paths: tuple[str, ...] = ()
    image_hashes: tuple[str, ...] = ()
    attempt: int = 1

    @property
    def cell_id(self) -> str:
        """Stable experiment-cell id, excluding only the retry attempt."""
        payload = asdict(self)
        payload.pop("attempt")
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]

    @property
    def run_id(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class RunRecord:
    """Everything written to one file in runs/. Self contained by design.

    Plan section 19.4 requires that a run be interpretable without any other
    file, so the geometry the model was shown and the provenance of the time
    base travel with the record rather than being re-derived later.
    """

    spec: RunSpec
    raw_text: str
    predictions: tuple[Prediction, ...]
    parse_status: str          # "ok" | "failed" | "error"
    provider: str
    model_id: str
    model_params: dict
    usage: Usage
    timestamp_utc: str
    geometry: tuple[dict, ...] = ()
    time_base_provenance: str = ""
    note: str = ""
