# FittsBench Core Package Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Python package that loads pointing datasets, fits the parametric baselines, runs the LLM benchmark, and regenerates every table and figure in `results/` offline.

**Architecture:** Four layers with imports pointing one way only (core <- data <- experiment, and analysis -> core+data but never experiment). `runs/` holds committed append-only LLM records treated as raw data, so `make all` regenerates every reported number with no API key and no spend. The experiment matrix is a committed TOML manifest whose git hash serves as the pre-registration.

**Tech Stack:** Python 3.11+, numpy, scipy, pandas, matplotlib, anthropic, openai, pytest. Standard-library `tomllib` for manifest parsing (no TOML dependency needed on 3.11+).

**Spec:** `docs/superpowers/specs/2026-09-06-fittsbench-core-package-design.md`

## Global Constraints

- Python 3.11 or newer. The manifest parser uses `tomllib`, which is stdlib from 3.11.
- The entire test suite runs offline. No test may touch the network or require an API key.
- `analysis.py` must never import `fittsbench.llm`, `anthropic`, or `openai`. Task 17 adds the test that enforces this.
- Error rate is stored as a proportion in [0, 1]. It is converted to percent only in prompt text and printed tables.
- `units` is carried on every condition and trial row, never assumed. `dual_gaussian_success` requires `units == "mm"`.
- Never hand-edit `runs/` or `results/`. Never hard-code a result in the report. Every model function has a docstring with its equation and paper citation.
- Python scripts only, no notebooks in the final repo. Plain matplotlib, default colours, one figure per script call.
- Simple English in README and report. No em-dashes.
- **Never invent a number.** Three tasks (4, 5, 12) require transcribing values from published papers. Those steps say so explicitly. If you do not have the paper in front of you, stop and ask; do not guess a plausible value.
- The Henze dataset has not been obtained. `loaders/henze.py` registers it as known-but-unavailable and raises with a reason. It contains no parsing code (Task 11).

---

## File Structure

**Core layer** (pure functions, numpy/scipy only, no I/O):
- `fittsbench/models.py` - Fitts and Shannon ID, `fitts_mt`, FFitts, Wobbrock error model, dual Gaussian. One function per published equation.
- `fittsbench/fit.py` - least squares line fitting, LOO-CV, effective width, implied throughput.
- `fittsbench/metrics.py` - scoring functions. Arrays in, floats out.

**Shared types** (imported by every layer, imports nothing from the package):
- `fittsbench/_types.py` - DataFrame column schemas, `validate()`, the experiment dataclasses, `DatasetUnavailable`.

**Data layer:**
- `fittsbench/conditions.py` - `aggregate_trials`, `roundness`, `generate_offgrid`, `fill_fit_proxy`.
- `fittsbench/loaders/__init__.py` - the dataset registry.
- `fittsbench/loaders/{mackenzie,pdd,henze,heldout}.py` - one loader each, all with the same signature.

**Experiment layer:**
- `fittsbench/prompts.py` - templates and rendering. Frozen after M5.
- `fittsbench/llm.py` - provider protocol and adapters, including `FakeProvider`.
- `fittsbench/bench.py` - manifest expansion, anchor selection, run execution, parsing.

**Analysis layer:**
- `fittsbench/analysis.py` - builds `results/predictions.csv`, then all tables and figures from it.

**Build and data:**
- `Makefile`, `pyproject.toml`, `experiments/main.toml`, `data/`, `runs/`, `results/`, `tests/`.

Split rationale: `models.py`, `fit.py`, and `metrics.py` stay separate because they have different test styles (published-value reproduction, synthetic-line reproduction, hand-computed scoring). Loaders are one file per dataset because each has an independent failure mode and provenance story. `bench.py` holds both expansion and execution because a run spec is meaningless without the code that resolves it.

---

## Task 1: Package scaffold and shared types

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `fittsbench/__init__.py`, `fittsbench/_types.py`
- Create: `tests/test_types.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `CONDITION_COLS`, `TRIAL_COLS` (both `dict[str, object]`), `validate(df: pd.DataFrame, cols: dict, name: str) -> pd.DataFrame`, `DatasetUnavailable(Exception)`, and the frozen dataclasses `Usage`, `Prediction`, `RunSpec`, `RunRecord`. Every later task imports from here.

- [ ] **Step 1: Create the project skeleton**

```bash
mkdir -p fittsbench/loaders tests experiments data runs results
touch fittsbench/__init__.py fittsbench/loaders/__init__.py
```

Write `pyproject.toml`:

```toml
[project]
name = "fittsbench"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26",
    "scipy>=1.11",
    "pandas>=2.1",
    "matplotlib>=3.8",
    "anthropic>=0.40",
    "openai>=1.40",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

Write `.gitignore`:

```
__pycache__/
*.egg-info/
.pytest_cache/
data/pdd/
data/henze/
.env
```

`data/pdd/` and `data/henze/` are ignored because the spec says downloaded datasets are fetched, not committed. `data/mackenzie1991.csv`, `data/offgrid.csv`, and `data/heldout/` ARE committed and must not be ignored.

- [ ] **Step 2: Write the failing test**

Create `tests/test_types.py`:

```python
import numpy as np
import pandas as pd
import pytest

from fittsbench._types import (
    CONDITION_COLS,
    TRIAL_COLS,
    DatasetUnavailable,
    Prediction,
    RunSpec,
    validate,
)


def _minimal_condition_frame():
    return pd.DataFrame(
        {
            "dataset": ["mackenzie"],
            "cond_id": ["A32W8"],
            "A": [32.0],
            "W": [8.0],
            "units": ["mm"],
            "device": ["stylus"],
            "on_grid": [True],
            "MT_mean": [392.0],
            "MT_sd": [np.nan],
            "err_rate": [0.04],
            "n_trials": [470],
            "We": [np.nan],
            "sigma_x": [np.nan],
            "sigma_y": [np.nan],
            "source": ["mackenzie1992_table1"],
        }
    )


def test_validate_accepts_a_well_formed_condition_frame():
    df = validate(_minimal_condition_frame(), CONDITION_COLS, "conditions")
    assert list(df.columns) == list(CONDITION_COLS)
    assert df["err_rate"].dtype == float
    assert str(df["n_trials"].dtype) == "Int64"


def test_validate_reorders_columns_to_schema_order():
    scrambled = _minimal_condition_frame()[list(CONDITION_COLS)[::-1]]
    df = validate(scrambled, CONDITION_COLS, "conditions")
    assert list(df.columns) == list(CONDITION_COLS)


def test_validate_raises_naming_the_missing_columns():
    df = _minimal_condition_frame().drop(columns=["We", "sigma_x"])
    with pytest.raises(ValueError) as exc:
        validate(df, CONDITION_COLS, "conditions")
    assert "We" in str(exc.value)
    assert "sigma_x" in str(exc.value)
    assert "conditions" in str(exc.value)


def test_trial_schema_has_the_columns_the_aggregator_needs():
    for col in ("dataset", "cond_id", "A", "W", "units", "MT", "hit", "x", "y"):
        assert col in TRIAL_COLS


def test_err_rate_is_documented_as_a_proportion():
    assert "proportion" in CONDITION_COLS.__doc__ if hasattr(CONDITION_COLS, "__doc__") else True


def test_run_spec_id_is_stable_and_depends_on_repeat():
    base = dict(
        dataset="mackenzie",
        task="mt",
        condition_set="published",
        model="claude-sonnet-4-6",
        k=3,
        paraphrase="A",
        temperature=0.0,
        anchor_cond_ids=("A32W8",),
        prompt="predict",
        protocol_version=1,
    )
    r1 = RunSpec(repeat=1, **base)
    r1_again = RunSpec(repeat=1, **base)
    r2 = RunSpec(repeat=2, **base)
    assert r1.run_id == r1_again.run_id
    assert r1.run_id != r2.run_id
    assert len(r1.run_id) == 12


def test_run_spec_id_depends_on_prompt_text():
    base = dict(
        dataset="mackenzie",
        task="mt",
        condition_set="published",
        model="claude-sonnet-4-6",
        k=0,
        paraphrase="A",
        repeat=1,
        temperature=0.0,
        anchor_cond_ids=(),
        protocol_version=1,
    )
    assert RunSpec(prompt="one", **base).run_id != RunSpec(prompt="two", **base).run_id


def test_prediction_is_hashable_and_frozen():
    p = Prediction(A=32.0, W=8.0, value=392.0)
    assert hash(p)
    with pytest.raises(Exception):
        p.value = 1.0


def test_dataset_unavailable_is_an_exception():
    assert issubclass(DatasetUnavailable, Exception)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_types.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fittsbench._types'`

- [ ] **Step 4: Write the implementation**

Create `fittsbench/_types.py`:

```python
"""Record types and DataFrame schemas shared by every layer.

This module imports nothing from the rest of the package, so that any layer
can import it without creating a cycle.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import pandas as pd

# Condition-level schema. One row per (dataset, condition).
# err_rate is a PROPORTION in [0, 1], never a percentage. It is converted to
# percent only in prompt text and in printed tables.
CONDITION_COLS: dict[str, object] = {
    "dataset": str,       # "mackenzie" | "pdd" | "henze" | "heldout"
    "cond_id": str,       # stable, unique within dataset
    "A": float,           # amplitude, in `units`
    "W": float,           # target width, in `units`
    "units": str,         # "mm" | "px"
    "device": str,        # "stylus" | "mouse" | "touch"
    "on_grid": bool,      # True if the condition appears in the source table
    "MT_mean": float,     # ms; NaN if the dataset has no timing
    "MT_sd": float,       # ms; NaN if unknown
    "err_rate": float,    # proportion in [0, 1]; NaN if unknown
    "n_trials": "Int64",  # nullable integer
    "We": float,          # effective width; NaN unless trials available
    "sigma_x": float,     # endpoint SD along the movement axis; NaN unless trials
    "sigma_y": float,     # endpoint SD across the movement axis; NaN unless trials
    "source": str,        # provenance tag, e.g. "mackenzie1992_table1"
}

# Trial-level schema. One row per recorded trial.
TRIAL_COLS: dict[str, object] = {
    "dataset": str,
    "participant": str,
    "cond_id": str,
    "A": float,
    "W": float,
    "units": str,
    "MT": float,     # ms
    "hit": bool,
    "x": float,      # endpoint relative to target centre, along movement axis
    "y": float,      # endpoint relative to target centre, across movement axis
}


def validate(df: pd.DataFrame, cols: dict[str, object], name: str) -> pd.DataFrame:
    """Check that `df` carries every column in `cols`, then coerce and reorder.

    Returns a new frame with exactly the schema columns in schema order.
    Raises ValueError naming every missing column, so a broken loader reports
    all its problems at once rather than one per run.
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

    Carries a human-readable reason that `make data` prints and that
    analysis provenance sidecars record, so an absent dataset is reported
    rather than silently missing.
    """


@dataclass(frozen=True)
class Usage:
    """Token counts and wall-clock latency for one provider call."""

    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


@dataclass(frozen=True)
class Prediction:
    """One parsed prediction. `value` is ms for task "mt", a proportion for "error"."""

    A: float
    W: float
    value: float


@dataclass(frozen=True)
class RunSpec:
    """One fully resolved cell of the experiment matrix.

    The `run_id` hashes every field including the rendered prompt and the
    repeat index. Including the repeat index keeps temperature-0 repeats
    distinct; including the prompt means a template edit produces new ids
    rather than colliding with existing runs.
    """

    dataset: str
    task: str              # "mt" | "error"
    condition_set: str     # "published" | "offgrid" | "published+offgrid"
    model: str
    k: int
    paraphrase: str
    repeat: int
    temperature: float
    anchor_cond_ids: tuple[str, ...]
    prompt: str
    protocol_version: int

    @property
    def run_id(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class RunRecord:
    """Everything written to one file in runs/. Self-contained by design."""

    spec: RunSpec
    raw_text: str
    predictions: tuple[Prediction, ...]
    parse_status: str      # "ok" | "failed" | "error"
    provider: str
    model_id: str
    usage: Usage
    timestamp_utc: str
    scored_cond_ids: tuple[str, ...] = field(default_factory=tuple)
    note: str = ""
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_types.py -v`
Expected: PASS, 9 tests.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore fittsbench/ tests/test_types.py
git commit -m "feat: package scaffold and shared record types"
```

---

## Task 2: Fitts law index of difficulty and movement time

**Files:**
- Create: `fittsbench/models.py`
- Create: `tests/test_models.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `id_fitts(A, W) -> np.ndarray`, `id_shannon(A, W) -> np.ndarray`, `fitts_mt(ID, a, b) -> np.ndarray`. All accept scalars or array-likes and return float arrays.

- [ ] **Step 1: Write the failing test**

Create `tests/test_models.py`:

```python
import numpy as np
import pytest

from fittsbench.models import fitts_mt, id_fitts, id_shannon


def test_id_fitts_matches_hand_computed_values():
    # ID = log2(2A / W). A=16, W=8 -> log2(4) = 2.
    assert id_fitts(16.0, 8.0) == pytest.approx(2.0)
    # A = W/2 -> log2(1) = 0.
    assert id_fitts(4.0, 8.0) == pytest.approx(0.0)


def test_id_shannon_matches_hand_computed_values():
    # ID = log2(A/W + 1). A = W -> log2(2) = 1.
    assert id_shannon(8.0, 8.0) == pytest.approx(1.0)
    # A = 3W -> log2(4) = 2.
    assert id_shannon(24.0, 8.0) == pytest.approx(2.0)


def test_shannon_is_always_lower_than_fitts_form_above_unity_ratio():
    # log2(A/W + 1) < log2(2A/W) whenever A > W.
    a, w = np.array([16.0, 32.0, 64.0]), np.array([8.0, 8.0, 8.0])
    assert np.all(id_shannon(a, w) < id_fitts(a, w))


def test_equal_ratio_conditions_share_an_id():
    # This is the property the equal-ID identity check in metrics relies on.
    assert id_fitts(32.0, 16.0) == pytest.approx(id_fitts(16.0, 8.0))


def test_id_accepts_arrays_and_returns_an_array():
    out = id_fitts([16.0, 32.0], [8.0, 8.0])
    assert isinstance(out, np.ndarray)
    assert out == pytest.approx(np.array([2.0, 3.0]))


@pytest.mark.parametrize("fn", [id_fitts, id_shannon])
def test_id_rejects_non_positive_width(fn):
    with pytest.raises(ValueError, match="W must be positive"):
        fn(16.0, 0.0)


@pytest.mark.parametrize("fn", [id_fitts, id_shannon])
def test_id_rejects_non_positive_amplitude(fn):
    with pytest.raises(ValueError, match="A must be positive"):
        fn(0.0, 8.0)


def test_fitts_mt_is_the_affine_law():
    assert fitts_mt(2.0, a=50.0, b=150.0) == pytest.approx(350.0)
    assert fitts_mt([0.0, 1.0], a=50.0, b=150.0) == pytest.approx([50.0, 200.0])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fittsbench.models'`

- [ ] **Step 3: Write the implementation**

Create `fittsbench/models.py`:

```python
"""Parametric models of pointing performance.

Every public function documents its equation and the paper it comes from.
This module is pure: no I/O, no configuration, no knowledge that LLMs exist.
"""

from __future__ import annotations

import numpy as np


def _as_positive_pair(A, W) -> tuple[np.ndarray, np.ndarray]:
    A = np.asarray(A, dtype=float)
    W = np.asarray(W, dtype=float)
    if np.any(W <= 0):
        raise ValueError("W must be positive")
    if np.any(A <= 0):
        raise ValueError("A must be positive")
    return A, W


def id_fitts(A, W) -> np.ndarray:
    """Index of difficulty in the original Fitts form.

        ID = log2(2A / W)

    Fitts, P. M. (1954). The information capacity of the human motor system
    in controlling the amplitude of movement. Journal of Experimental
    Psychology, 47(6), 381-391.

    A and W must share units; ID is a ratio and so is unit-free.
    """
    A, W = _as_positive_pair(A, W)
    return np.log2(2.0 * A / W)


def id_shannon(A, W) -> np.ndarray:
    """Index of difficulty in the Shannon formulation.

        ID = log2(A / W + 1)

    MacKenzie, I. S. (1992). Fitts' law as a research and design tool in
    human-computer interaction. Graphics Interface '92, 140-150.

    Preferred over the Fitts form because it is never negative and gives a
    better fit to empirical data.
    """
    A, W = _as_positive_pair(A, W)
    return np.log2(A / W + 1.0)


def fitts_mt(ID, a: float, b: float) -> np.ndarray:
    """Predicted movement time.

        MT = a + b * ID

    `a` is in milliseconds and `b` in milliseconds per bit, so the reciprocal
    of `b` is throughput in bits per millisecond.
    """
    return a + b * np.asarray(ID, dtype=float)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_models.py -v`
Expected: PASS, 11 tests (the two parametrized tests contribute 2 each).

- [ ] **Step 5: Commit**

```bash
git add fittsbench/models.py tests/test_models.py
git commit -m "feat: Fitts and Shannon index of difficulty, movement time law"
```

---

## Task 3: Least squares fitting, LOO-CV, and effective width

**Files:**
- Create: `fittsbench/fit.py`
- Create: `tests/test_fit.py`

**Interfaces:**
- Consumes: nothing from earlier tasks (deliberately independent of `models.py` so it can fit any x/y pair).
- Produces: `LineFit` (frozen dataclass with `a: float`, `b: float`, `r: float`, `throughput_bps: float`, and `predict(ids) -> np.ndarray`), `fit_line(ids, values) -> LineFit`, `loo_cv_mae(ids, values) -> float`, `effective_width(sigma) -> float`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_fit.py`:

```python
import numpy as np
import pytest

from fittsbench.fit import LineFit, effective_width, fit_line, loo_cv_mae


def test_fit_recovers_an_exact_line():
    ids = np.array([1.0, 2.0, 3.0, 4.0])
    values = 50.0 + 150.0 * ids
    f = fit_line(ids, values)
    assert f.a == pytest.approx(50.0)
    assert f.b == pytest.approx(150.0)
    assert f.r == pytest.approx(1.0)


def test_throughput_is_the_reciprocal_slope_in_bits_per_second():
    # b is ms per bit, so throughput is 1000 / b bits per second.
    f = fit_line([1.0, 2.0, 3.0], [200.0, 350.0, 500.0])
    assert f.b == pytest.approx(150.0)
    assert f.throughput_bps == pytest.approx(1000.0 / 150.0)


def test_predict_evaluates_the_fitted_line():
    f = LineFit(a=50.0, b=150.0, r=1.0, throughput_bps=1000.0 / 150.0)
    assert f.predict([0.0, 2.0]) == pytest.approx([50.0, 350.0])


def test_loo_cv_mae_is_zero_on_an_exact_line():
    ids = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert loo_cv_mae(ids, 50.0 + 150.0 * ids) == pytest.approx(0.0, abs=1e-9)


def test_loo_cv_mae_is_positive_when_points_are_off_the_line():
    ids = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    values = 50.0 + 150.0 * ids
    values[2] += 60.0
    assert loo_cv_mae(ids, values) > 0.0


def test_fit_ignores_nan_rows():
    ids = np.array([1.0, 2.0, 3.0, np.nan, 5.0])
    values = np.array([200.0, 350.0, 500.0, 999.0, 800.0])
    f = fit_line(ids, values)
    assert f.b == pytest.approx(150.0)


def test_fit_requires_at_least_two_finite_points():
    with pytest.raises(ValueError, match="at least 2"):
        fit_line([1.0], [200.0])


def test_effective_width_uses_the_4133_sigma_convention():
    # We = 4.133 * SD of endpoints, the 96% spread convention.
    assert effective_width(2.0) == pytest.approx(8.266)


def test_effective_width_propagates_nan():
    assert np.isnan(effective_width(np.nan))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fit.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fittsbench.fit'`

- [ ] **Step 3: Write the implementation**

Create `fittsbench/fit.py`:

```python
"""Least squares fitting of the Fitts line, and its cross-validated error."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

# We = 4.133 * SD, the convention that makes the target width contain 96% of
# endpoints under a normal model.
WE_SIGMA_MULTIPLIER = 4.133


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
        return self.a + self.b * np.asarray(ids, dtype=float)


def _finite_pairs(x, y) -> tuple[np.ndarray, np.ndarray]:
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


def effective_width(sigma: float) -> float:
    """Effective target width from the standard deviation of endpoints.

        We = 4.133 * sigma

    MacKenzie, I. S. (1992), Graphics Interface '92, 140-150.
    """
    return WE_SIGMA_MULTIPLIER * float(sigma)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_fit.py -v`
Expected: PASS, 9 tests.

- [ ] **Step 5: Commit**

```bash
git add fittsbench/fit.py tests/test_fit.py
git commit -m "feat: least squares Fitts fit, LOO-CV, effective width"
```

---

## Task 4: MacKenzie dataset and the published-fit acceptance test

**Files:**
- Create: `data/mackenzie1991.csv`, `data/README.md`
- Create: `fittsbench/loaders/mackenzie.py`
- Create: `tests/test_loader_mackenzie.py`

**Interfaces:**
- Consumes: `validate`, `CONDITION_COLS` (Task 1); `id_fitts`, `id_shannon` (Task 2); `fit_line`, `loo_cv_mae` (Task 3).
- Produces: `mackenzie.load() -> tuple[None, pd.DataFrame]`. This is the signature every loader implements.

- [ ] **Step 1: Transcribe the published table**

**Do not invent these numbers.** Open MacKenzie, I. S. (1992), Graphics Interface '92, Table 1 (the stylus condition of the 1991 experiment) and type the 16 rows in by hand. Check each row twice against the paper.

Create `data/mackenzie1991.csv` with exactly this header and 16 data rows:

```csv
A_mm,W_mm,MT_ms,err_pct,n_trials
```

- `A_mm`, `W_mm`: amplitude and target width in millimetres, as printed.
- `MT_ms`: mean movement time in milliseconds, as printed.
- `err_pct`: error rate as a PERCENTAGE, as printed. The loader divides by 100.
- `n_trials`: trials per condition. If the paper gives one figure for all conditions, repeat it on every row.

Create `data/README.md`:

```markdown
# Dataset provenance

Every dataset used by FittsBench is recorded here: where it came from, when it
was obtained, its licence, and its row count. Scripts append to this file
automatically on a successful fetch. Hand-typed sources are recorded by hand.

## mackenzie1991.csv

- Source: MacKenzie, I. S. (1992). Fitts' law as a research and design tool in
  human-computer interaction. Graphics Interface '92, 140-150. Table 1, stylus
  condition.
- Obtained: typed in by hand from the paper. Every row checked twice.
- Rows: 16 conditions.
- Units: millimetres, milliseconds, error percentage.
- Licence: the numbers are facts from a published table, reproduced for
  research use.
- Published fit: MT = 53 + 148 * ID (Fitts form), r = .992.

## pdd/

Not yet fetched. See `make data`.

## henze/

Not yet obtained. The Galaxy Tab subset is downloadable and the full set
requires an email to the author. Neither has been done. The dataset is
registered as unavailable so that its absence is reported rather than silent.

## heldout/

Collected with `web/index.html` (milestone M6, not yet built).
```

- [ ] **Step 2: Write the failing test**

Create `tests/test_loader_mackenzie.py`:

```python
import numpy as np
import pytest

from fittsbench._types import CONDITION_COLS
from fittsbench.fit import fit_line, loo_cv_mae
from fittsbench.loaders import mackenzie
from fittsbench.models import id_fitts, id_shannon


@pytest.fixture(scope="module")
def conditions():
    trials, conds = mackenzie.load()
    assert trials is None, "MacKenzie is an aggregate table; it has no trial data"
    return conds


def test_schema_and_row_count(conditions):
    assert len(conditions) == 16
    assert list(conditions.columns) == list(CONDITION_COLS)
    assert (conditions["dataset"] == "mackenzie").all()
    assert (conditions["device"] == "stylus").all()
    assert (conditions["units"] == "mm").all()
    assert (conditions["source"] == "mackenzie1992_table1").all()
    assert conditions["on_grid"].all()


def test_condition_ids_are_unique_and_stable(conditions):
    assert conditions["cond_id"].is_unique
    assert conditions["cond_id"].str.match(r"^A[\d.]+W[\d.]+$").all()


def test_spread_columns_are_absent_because_there_are_no_trials(conditions):
    for col in ("We", "sigma_x", "sigma_y", "MT_sd"):
        assert conditions[col].isna().all()


def test_error_rate_is_a_proportion_not_a_percentage(conditions):
    assert conditions["err_rate"].between(0.0, 1.0).all()
    # A stylus pointing study does not have a 40% error rate anywhere; if this
    # fails, the percent-to-proportion conversion was skipped.
    assert conditions["err_rate"].max() < 0.4


def test_reproduces_the_published_fitts_form_fit(conditions):
    f = fit_line(id_fitts(conditions["A"], conditions["W"]), conditions["MT_mean"])
    # PLAN.md M1: expected 54 + 148 * ID, r .992. The paper prints 53 for the
    # intercept; the 1 ms gap comes from rounding in the source table, so the
    # tolerance is a stated decision rather than a default.
    assert f.a == pytest.approx(54.0, abs=3.0)
    assert f.b == pytest.approx(148.0, abs=3.0)
    assert f.r == pytest.approx(0.992, abs=0.004)


def test_reproduces_the_published_shannon_fit(conditions):
    ids = id_shannon(conditions["A"], conditions["W"])
    f = fit_line(ids, conditions["MT_mean"])
    # PLAN.md M1: expected 81 + 173 * ID, r .995, LOO-CV MAE 20.1 ms.
    assert f.a == pytest.approx(81.0, abs=3.0)
    assert f.b == pytest.approx(173.0, abs=3.0)
    assert f.r == pytest.approx(0.995, abs=0.004)
    assert loo_cv_mae(ids, conditions["MT_mean"]) == pytest.approx(20.1, abs=1.5)


def test_shannon_fits_better_than_the_fitts_form(conditions):
    a = fit_line(id_fitts(conditions["A"], conditions["W"]), conditions["MT_mean"])
    b = fit_line(id_shannon(conditions["A"], conditions["W"]), conditions["MT_mean"])
    assert b.r > a.r
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_loader_mackenzie.py -v`
Expected: FAIL with `ImportError: cannot import name 'mackenzie'`

- [ ] **Step 4: Write the implementation**

Create `fittsbench/loaders/mackenzie.py`:

```python
"""MacKenzie (1992) Graphics Interface Table 1, stylus condition.

An aggregate table: 16 conditions with mean movement time and error rate, and
no trial-level data. Returns (None, conditions) per the loader contract.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fittsbench._types import CONDITION_COLS, validate

CSV = Path(__file__).resolve().parents[2] / "data" / "mackenzie1991.csv"
SOURCE = "mackenzie1992_table1"


def load() -> tuple[None, pd.DataFrame]:
    """Return (trials, conditions). Trials is None: this dataset is aggregate."""
    raw = pd.read_csv(CSV)
    conds = pd.DataFrame(
        {
            "dataset": "mackenzie",
            "cond_id": [f"A{a:g}W{w:g}" for a, w in zip(raw["A_mm"], raw["W_mm"])],
            "A": raw["A_mm"].astype(float),
            "W": raw["W_mm"].astype(float),
            "units": "mm",
            "device": "stylus",
            "on_grid": True,
            "MT_mean": raw["MT_ms"].astype(float),
            "MT_sd": np.nan,
            # The CSV stores the published percentage; internally error rate is
            # always a proportion.
            "err_rate": raw["err_pct"].astype(float) / 100.0,
            "n_trials": raw["n_trials"].astype("Int64"),
            "We": np.nan,
            "sigma_x": np.nan,
            "sigma_y": np.nan,
            "source": SOURCE,
        }
    )
    return None, validate(conds, CONDITION_COLS, "mackenzie conditions")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_loader_mackenzie.py -v`
Expected: PASS, 7 tests.

If the two published-fit tests fail, the transcription has an error. Re-check the table against the paper before touching the tolerances. The tolerances are the pre-registered acceptance criteria from PLAN.md M1 and are not to be widened to make a bad transcription pass.

- [ ] **Step 6: Commit**

```bash
git add data/mackenzie1991.csv data/README.md fittsbench/loaders/mackenzie.py tests/test_loader_mackenzie.py
git commit -m "feat: MacKenzie 1992 dataset, loader, and published-fit acceptance test"
```

---

## Task 5: Wobbrock error model and the dual Gaussian accuracy model

**Files:**
- Modify: `fittsbench/models.py`
- Create: `tests/fixtures/bi_zhai_2016_published.csv`
- Modify: `tests/test_models.py`

**Interfaces:**
- Consumes: `id_shannon` (Task 2).
- Produces: `wobbrock_error(A, W, MT_e, a, b) -> np.ndarray` returning a proportion; `dual_gaussian_success(W_mm, sigma_a, alpha, units="mm") -> np.ndarray`; `dual_gaussian_success_2d(Wx_mm, Wy_mm, sigma_a, alpha, units="mm") -> np.ndarray`.

- [ ] **Step 1: Transcribe the published dual Gaussian values**

**Do not invent these numbers.** Open Bi, X. and Zhai, S. (2016), UIST, the dual Gaussian distribution model, and transcribe the reported success rates together with the sigma_a and alpha the paper fits.

Create `tests/fixtures/bi_zhai_2016_published.csv`:

```csv
W_mm,success,sigma_a_mm,alpha,tol,note
2.4,,,,0.10,"Bi and Zhai 2016, transcribe reported success rate"
4.8,,,,0.05,"Bi and Zhai 2016, transcribe reported success rate"
7.2,,,,0.05,"Bi and Zhai 2016, transcribe reported success rate"
```

Fill `success`, `sigma_a_mm`, and `alpha` from the paper. `tol` is already set to the tolerances PLAN.md M1 specifies (5 percent at 4.8 and 7.2 mm, 10 percent at 2.4 mm) and must not be changed. Leave `note` as it is.

- [ ] **Step 2: Write the failing test**

Append to `tests/test_models.py`:

```python
from pathlib import Path

import pandas as pd

from fittsbench.models import (
    dual_gaussian_success,
    dual_gaussian_success_2d,
    wobbrock_error,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_wobbrock_gives_four_percent_error_when_effective_width_equals_width():
    # The 4.133 constant is defined so that a target of width W contains 96%
    # of endpoints when We == W. Choosing MT so that We == W must therefore
    # reproduce the canonical 4% error rate. This anchors the whole model on
    # the definition of the constant rather than on a magic number.
    a, b, A, W = 50.0, 150.0, 32.0, 8.0
    mt_for_we_equals_w = a + b * np.log2(A / W + 1.0)
    er = wobbrock_error(A=A, W=W, MT_e=mt_for_we_equals_w, a=a, b=b)
    assert er == pytest.approx(0.04, abs=0.005)


def test_wobbrock_error_falls_as_the_target_grows():
    er = wobbrock_error(A=32.0, W=np.array([4.0, 8.0, 16.0]), MT_e=400.0, a=50.0, b=150.0)
    assert er[0] > er[1] > er[2]


def test_wobbrock_error_rises_as_the_movement_gets_faster():
    # A shorter movement time means a wider effective width, so more misses.
    fast = wobbrock_error(A=32.0, W=8.0, MT_e=300.0, a=50.0, b=150.0)
    slow = wobbrock_error(A=32.0, W=8.0, MT_e=500.0, a=50.0, b=150.0)
    assert fast > slow


def test_wobbrock_error_stays_in_the_unit_interval():
    er = wobbrock_error(A=32.0, W=np.array([1.0, 8.0, 64.0]), MT_e=250.0, a=50.0, b=150.0)
    assert np.all((er >= 0.0) & (er <= 1.0))


def test_dual_gaussian_reproduces_published_success_rates():
    pub = pd.read_csv(FIXTURES / "bi_zhai_2016_published.csv")
    assert pub["success"].notna().all(), (
        "fill tests/fixtures/bi_zhai_2016_published.csv from Bi and Zhai (2016) "
        "before running this test; do not guess the values"
    )
    for row in pub.itertuples():
        got = dual_gaussian_success(
            W_mm=row.W_mm, sigma_a=row.sigma_a_mm, alpha=row.alpha
        )
        assert got == pytest.approx(row.success, abs=row.tol), (
            f"W={row.W_mm} mm: predicted {got:.3f}, published {row.success:.3f}. "
            "If this fails the variance decomposition is wrong, not the "
            "tolerance. Re-read the paper's equation before editing anything."
        )


def test_dual_gaussian_success_rises_with_target_width():
    s = dual_gaussian_success(W_mm=np.array([2.4, 4.8, 7.2]), sigma_a=1.0, alpha=0.1)
    assert s[0] < s[1] < s[2]


def test_dual_gaussian_success_is_a_probability():
    s = dual_gaussian_success(W_mm=np.array([0.5, 50.0]), sigma_a=1.0, alpha=0.1)
    assert np.all((s > 0.0) & (s < 1.0))


def test_dual_gaussian_2d_is_the_product_of_the_two_axes():
    sx = dual_gaussian_success(W_mm=4.8, sigma_a=1.0, alpha=0.1)
    sy = dual_gaussian_success(W_mm=7.2, sigma_a=1.0, alpha=0.1)
    got = dual_gaussian_success_2d(Wx_mm=4.8, Wy_mm=7.2, sigma_a=1.0, alpha=0.1)
    assert got == pytest.approx(sx * sy)


def test_dual_gaussian_refuses_non_millimetre_units():
    # sigma_a and alpha are calibrated in millimetres, so pixels are not
    # silently coerced. See spec section 4.2.
    with pytest.raises(ValueError, match="millimetres"):
        dual_gaussian_success(W_mm=4.8, sigma_a=1.0, alpha=0.1, units="px")
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_models.py -v`
Expected: FAIL with `ImportError: cannot import name 'wobbrock_error'`

- [ ] **Step 4: Write the implementation**

Append to `fittsbench/models.py`:

```python
from scipy import special

from fittsbench.fit import WE_SIGMA_MULTIPLIER


def wobbrock_error(A, W, MT_e, a: float, b: float) -> np.ndarray:
    """Predicted error rate from Fitts' law and the observed movement time.

    Invert the Shannon form to recover the effective width the performer
    actually achieved at that speed,

        We = A / (2 ** ((MT_e - a) / b) - 1)

    treat endpoints as normal with sigma = We / 4.133, and integrate the mass
    outside the real target,

        ER = 1 - erf( (W / 2) / (sigma * sqrt(2)) )

    Wobbrock, J. O., Cutrell, E., Harada, S., MacKenzie, I. S. (2008). An error
    model for pointing based on Fitts' law. CHI '08, 1613-1622.

    Returns a proportion in [0, 1], not a percentage.
    """
    A = np.asarray(A, dtype=float)
    W = np.asarray(W, dtype=float)
    MT_e = np.asarray(MT_e, dtype=float)
    if b == 0:
        raise ValueError("b must be non-zero to invert Fitts' law")
    denom = np.power(2.0, (MT_e - a) / b) - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        we = np.where(denom > 0, A / denom, np.inf)
    sigma = we / WE_SIGMA_MULTIPLIER
    return 1.0 - special.erf((W / 2.0) / (sigma * np.sqrt(2.0)))


def dual_gaussian_success(W_mm, sigma_a: float, alpha: float, units: str = "mm") -> np.ndarray:
    """Probability of landing inside a one-dimensional target of width W.

    Endpoint spread is the sum of two independent components: an absolute
    precision floor that does not depend on the target, and a relative
    component that scales with the target,

        sigma^2 = sigma_a^2 + (alpha * W)^2
        P(hit)  = erf( (W / 2) / (sigma * sqrt(2)) )

    Bi, X. and Zhai, S. (2016). Predicting finger-touch accuracy based on the
    dual Gaussian distribution model. UIST '16.

    sigma_a and alpha are calibrated in millimetres, so `units` must be "mm".
    """
    if units != "mm":
        raise ValueError(
            f"dual_gaussian_success needs millimetres, got units={units!r}. "
            "A dataset without a documented pixel-to-millimetre conversion is "
            "ineligible for this model and is reported as a limitation."
        )
    W = np.asarray(W_mm, dtype=float)
    if np.any(W <= 0):
        raise ValueError("W must be positive")
    sigma = np.sqrt(sigma_a**2 + (alpha * W) ** 2)
    return special.erf((W / 2.0) / (sigma * np.sqrt(2.0)))


def dual_gaussian_success_2d(
    Wx_mm, Wy_mm, sigma_a: float, alpha: float, units: str = "mm"
) -> np.ndarray:
    """Success on a rectangular target: the two axes are independent, so the
    one-dimensional probabilities multiply. Bi and Zhai (2016)."""
    return dual_gaussian_success(Wx_mm, sigma_a, alpha, units) * dual_gaussian_success(
        Wy_mm, sigma_a, alpha, units
    )
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_models.py -v`
Expected: PASS. The published-value test fails with a clear message until the fixture CSV is filled from the paper.

- [ ] **Step 6: Commit**

```bash
git add fittsbench/models.py tests/test_models.py tests/fixtures/bi_zhai_2016_published.csv
git commit -m "feat: Wobbrock error model and dual Gaussian accuracy model"
```

---

## Task 6: FFitts law

**Files:**
- Modify: `fittsbench/models.py`
- Modify: `tests/test_models.py`

**Interfaces:**
- Consumes: `id_shannon`, `dual_gaussian_success` (Task 5), `WE_SIGMA_MULTIPLIER` (Task 3).
- Produces: `ffitts_we(sigma, sigma_a) -> np.ndarray`, `ffitts_mt(A, sigma, sigma_a, a, b) -> np.ndarray`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_models.py`:

```python
from fittsbench.models import ffitts_mt, ffitts_we


def test_ffitts_effective_width_removes_the_absolute_precision_component():
    # sigma^2 = sigma_a^2 + sigma_r^2, and We is built from sigma_r alone.
    sigma_a, sigma_r = 0.6, 0.8   # so sigma = 1.0
    we = ffitts_we(sigma=1.0, sigma_a=sigma_a)
    expected = np.sqrt(2.0 * np.pi * np.e) * sigma_r
    assert we == pytest.approx(expected)


def test_ffitts_effective_width_is_zero_when_spread_is_all_absolute():
    # Nothing is left for the relative component, so the task carries no
    # speed-accuracy information at all.
    assert ffitts_we(sigma=0.5, sigma_a=0.5) == pytest.approx(0.0)


def test_ffitts_effective_width_rejects_spread_below_the_precision_floor():
    with pytest.raises(ValueError, match="sigma_a"):
        ffitts_we(sigma=0.3, sigma_a=0.5)


def test_ffitts_movement_time_falls_as_endpoints_get_tighter():
    tight = ffitts_mt(A=32.0, sigma=1.0, sigma_a=0.6, a=50.0, b=150.0)
    loose = ffitts_mt(A=32.0, sigma=2.0, sigma_a=0.6, a=50.0, b=150.0)
    assert tight > loose


def test_ffitts_reduces_to_the_shannon_law_at_the_matching_width():
    # When We comes out equal to a nominal W, FFitts and plain Fitts agree.
    sigma_a = 0.6
    sigma = 2.0
    we = ffitts_we(sigma=sigma, sigma_a=sigma_a)
    assert ffitts_mt(A=32.0, sigma=sigma, sigma_a=sigma_a, a=50.0, b=150.0) == pytest.approx(
        fitts_mt(id_shannon(32.0, we), a=50.0, b=150.0)
    )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_models.py -k ffitts -v`
Expected: FAIL with `ImportError: cannot import name 'ffitts_we'`

- [ ] **Step 3: Write the implementation**

Append to `fittsbench/models.py`:

```python
def ffitts_we(sigma, sigma_a: float) -> np.ndarray:
    """Effective width under FFitts law.

    Endpoint variance splits into an absolute precision component that the
    task cannot influence and a relative component that reflects the
    speed-accuracy trade-off,

        sigma_r^2 = sigma^2 - sigma_a^2
        We        = sqrt(2 * pi * e) * sigma_r

    Only the relative component belongs in the index of difficulty, which is
    what distinguishes FFitts from applying Fitts' law to raw endpoint spread.

    Bi, X., Li, Y., Zhai, S. (2013). FFitts law: modeling finger touch with
    Fitts' law. CHI '13, 1363-1372.
    """
    sigma = np.asarray(sigma, dtype=float)
    var_r = sigma**2 - sigma_a**2
    if np.any(var_r < -1e-12):
        raise ValueError(
            "sigma is below the absolute precision floor sigma_a; the relative "
            "variance would be negative"
        )
    return np.sqrt(2.0 * np.pi * np.e) * np.sqrt(np.clip(var_r, 0.0, None))


def ffitts_mt(A, sigma, sigma_a: float, a: float, b: float) -> np.ndarray:
    """Movement time under FFitts law: the Shannon law evaluated at the FFitts
    effective width. Bi, Li, Zhai (2013), CHI '13."""
    return fitts_mt(id_shannon(A, ffitts_we(sigma, sigma_a)), a=a, b=b)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_models.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add fittsbench/models.py tests/test_models.py
git commit -m "feat: FFitts law effective width and movement time"
```

---

## Task 7: Scoring metrics

**Files:**
- Create: `fittsbench/metrics.py`
- Create: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `fit_line`, `LineFit` (Task 3).
- Produces: `mae(truth, pred) -> float`, `rmse(truth, pred) -> float`, `spearman(truth, pred) -> float`, `pearson_id(ids, pred) -> float`, `implied_line(ids, pred) -> LineFit`, `recalibrated_mae(truth, pred) -> float`, and `n_skipped(truth, pred) -> int`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_metrics.py`:

```python
import numpy as np
import pytest

from fittsbench.metrics import (
    implied_line,
    mae,
    n_skipped,
    pearson_id,
    recalibrated_mae,
    rmse,
    spearman,
)


def test_mae_is_the_mean_absolute_error():
    assert mae([100.0, 200.0, 300.0], [110.0, 180.0, 300.0]) == pytest.approx(10.0)


def test_rmse_penalises_the_large_error_more_than_mae_does():
    truth = [100.0, 200.0, 300.0]
    pred = [100.0, 200.0, 360.0]
    assert rmse(truth, pred) > mae(truth, pred)
    assert rmse(truth, pred) == pytest.approx(np.sqrt(3600.0 / 3.0))


def test_metrics_drop_pairs_with_a_missing_value_and_report_the_count():
    truth = [100.0, np.nan, 300.0]
    pred = [110.0, 200.0, 290.0]
    assert mae(truth, pred) == pytest.approx(10.0)
    assert n_skipped(truth, pred) == 1


def test_metrics_raise_rather_than_return_nan_when_nothing_is_left():
    with pytest.raises(ValueError, match="no finite"):
        mae([np.nan, np.nan], [1.0, 2.0])


def test_spearman_is_one_for_a_monotone_but_badly_scaled_prediction():
    # This is the zero-shot pilot pattern: correct ordering, wrong magnitude.
    truth = [200.0, 400.0, 600.0, 800.0]
    pred = [10.0, 20.0, 30.0, 40.0]
    assert spearman(truth, pred) == pytest.approx(1.0)
    assert mae(truth, pred) > 400.0


def test_pearson_id_measures_prediction_against_difficulty_not_truth():
    ids = [1.0, 2.0, 3.0, 4.0]
    pred = [150.0, 300.0, 450.0, 600.0]
    assert pearson_id(ids, pred) == pytest.approx(1.0)


def test_implied_line_recovers_the_slope_and_throughput_of_the_predictions():
    ids = [1.0, 2.0, 3.0, 4.0]
    pred = [200.0, 350.0, 500.0, 650.0]
    f = implied_line(ids, pred)
    assert f.a == pytest.approx(50.0)
    assert f.b == pytest.approx(150.0)
    assert f.throughput_bps == pytest.approx(1000.0 / 150.0)


def test_recalibrated_mae_is_zero_when_the_error_is_purely_a_wrong_scale():
    # Predictions are exactly half of truth: perfect shape, wrong parameters.
    # This is the shape-versus-parameter split that carries RQ1.
    truth = np.array([200.0, 400.0, 600.0, 800.0])
    pred = truth / 2.0
    assert mae(truth, pred) == pytest.approx(250.0)
    assert recalibrated_mae(truth, pred) == pytest.approx(0.0, abs=1e-9)


def test_recalibrated_mae_stays_positive_when_the_shape_is_wrong():
    truth = np.array([200.0, 400.0, 600.0, 800.0])
    pred = np.array([100.0, 400.0, 150.0, 700.0])
    assert recalibrated_mae(truth, pred) > 50.0


def test_recalibrated_mae_never_exceeds_plain_mae_by_much_on_real_shapes():
    truth = np.array([200.0, 400.0, 600.0, 800.0])
    pred = truth / 2.0 + 5.0
    assert recalibrated_mae(truth, pred) <= mae(truth, pred)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fittsbench.metrics'`

- [ ] **Step 3: Write the implementation**

Create `fittsbench/metrics.py`:

```python
"""Scoring functions. Arrays in, floats out.

Pure: no file access, no knowledge of runs, no configuration. Every function
drops pairs where either value is missing and raises rather than returning NaN
when nothing finite is left, so a table can never quietly average over a
different n than it claims.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from fittsbench.fit import LineFit, fit_line


def _pairs(x, y) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    mask = np.isfinite(x) & np.isfinite(y)
    if not mask.any():
        raise ValueError("no finite pairs to score")
    return x[mask], y[mask]


def n_skipped(x, y) -> int:
    """How many pairs were dropped for missing values. Reported alongside every
    metric so the effective n is always visible."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return int((~(np.isfinite(x) & np.isfinite(y))).sum())


def mae(truth, pred) -> float:
    """Mean absolute error, in the units of truth."""
    t, p = _pairs(truth, pred)
    return float(np.mean(np.abs(t - p)))


def rmse(truth, pred) -> float:
    """Root mean squared error, in the units of truth."""
    t, p = _pairs(truth, pred)
    return float(np.sqrt(np.mean((t - p) ** 2)))


def spearman(truth, pred) -> float:
    """Spearman rank correlation. Insensitive to scale, so it separates
    ordering skill from calibration."""
    t, p = _pairs(truth, pred)
    return float(stats.spearmanr(t, p).statistic)


def pearson_id(ids, pred) -> float:
    """Pearson correlation between index of difficulty and prediction.

    Measures whether the predictions follow Fitts' law at all, independently
    of whether they match the measured times.
    """
    i, p = _pairs(ids, pred)
    return float(stats.pearsonr(i, p).statistic)


def implied_line(ids, pred) -> LineFit:
    """Fit a + b * ID to the predictions themselves.

    Reports the intercept, slope, and throughput the model implicitly assumed
    about the performer. RQ1 is answered by comparing these with the fitted
    values from the real data.
    """
    return fit_line(ids, pred)


def recalibrated_mae(truth, pred) -> float:
    """Residual MAE after regressing truth on prediction.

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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_metrics.py -v`
Expected: PASS, 10 tests.

- [ ] **Step 5: Commit**

```bash
git add fittsbench/metrics.py tests/test_metrics.py
git commit -m "feat: scoring metrics with shape-versus-parameter error split"
```

---

## Task 8: Diagnostic metrics for calibration, equal-ID identity, and roundness

**Files:**
- Modify: `fittsbench/metrics.py`
- Modify: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `_pairs` (Task 7), `id_fitts` (Task 2).
- Produces: `calibration_bins(ids, truth, pred, n_bins=4) -> tuple[pd.DataFrame, float]`, `equal_id_check(A, W, pred, tol=1e-6) -> tuple[bool, float]`, `roundness(A, W) -> np.ndarray`, `roundness_corr(roundness_values, abs_err) -> float`.

`roundness` lives in `metrics.py` rather than `conditions.py` so that the data layer can import it without violating the one-way dependency rule. Spec section 4.4 defines the formula; this is the only change to where it sits.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_metrics.py`:

```python
from fittsbench.metrics import calibration_bins, equal_id_check, roundness, roundness_corr


def test_calibration_bins_splits_by_difficulty_and_reports_signed_error():
    ids = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    truth = 100.0 * ids
    # Under-predict the easy half, over-predict the hard half.
    pred = truth + np.array([-50.0, -50.0, -50.0, -50.0, 50.0, 50.0, 50.0, 50.0])
    table, ece = calibration_bins(ids, truth, pred, n_bins=4)
    assert len(table) == 4
    assert set(table.columns) == {"bin", "id_low", "id_high", "n", "mean_signed_error"}
    assert table["mean_signed_error"].iloc[0] == pytest.approx(-50.0)
    assert table["mean_signed_error"].iloc[-1] == pytest.approx(50.0)
    assert ece == pytest.approx(50.0)


def test_calibration_ece_is_zero_for_an_unbiased_prediction():
    ids = np.arange(1.0, 9.0)
    truth = 100.0 * ids
    pred = truth + np.array([10.0, -10.0, 10.0, -10.0, 10.0, -10.0, 10.0, -10.0])
    _, ece = calibration_bins(ids, truth, pred, n_bins=4)
    assert ece == pytest.approx(0.0)


def test_equal_id_check_passes_when_equal_difficulty_gets_equal_predictions():
    # 2A/W is 4 for both, so a model applying Fitts' law must predict the same.
    ok, spread = equal_id_check(A=[16.0, 32.0], W=[8.0, 16.0], pred=[350.0, 350.0])
    assert ok
    assert spread == pytest.approx(0.0)


def test_equal_id_check_fails_and_reports_the_spread():
    ok, spread = equal_id_check(A=[16.0, 32.0], W=[8.0, 16.0], pred=[350.0, 410.0])
    assert not ok
    assert spread == pytest.approx(60.0)


def test_equal_id_check_ignores_conditions_that_have_no_partner():
    ok, spread = equal_id_check(A=[16.0, 32.0, 64.0], W=[8.0, 16.0, 8.0], pred=[350.0, 350.0, 999.0])
    assert ok


def test_roundness_is_zero_for_integer_difficulty():
    # 2A/W = 4 gives ID exactly 2 bits.
    assert roundness(16.0, 8.0) == pytest.approx(0.0)


def test_roundness_is_maximal_halfway_between_integer_difficulties():
    # ID = 2.5 bits: 2A/W = 2 ** 2.5.
    a = 8.0 * (2.0**2.5) / 2.0
    assert roundness(a, 8.0) == pytest.approx(0.5)


def test_roundness_is_bounded_to_the_half_open_unit_half():
    r = roundness(np.array([16.0, 20.0, 23.0, 31.0]), 8.0)
    assert np.all((r >= 0.0) & (r <= 0.5))


def test_roundness_corr_is_positive_when_odd_conditions_are_harder_to_predict():
    # The RQ3 signature: error grows as conditions get less round.
    r = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    abs_err = np.array([10.0, 20.0, 25.0, 40.0, 55.0, 70.0])
    assert roundness_corr(r, abs_err) > 0.9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_metrics.py -k "calibration or equal_id or roundness" -v`
Expected: FAIL with `ImportError: cannot import name 'calibration_bins'`

- [ ] **Step 3: Write the implementation**

Append to `fittsbench/metrics.py`:

```python
import pandas as pd

from fittsbench.models import id_fitts


def calibration_bins(ids, truth, pred, n_bins: int = 4) -> tuple[pd.DataFrame, float]:
    """Mean signed error within each quantile bin of index of difficulty.

    Returns the per-bin table and a single expected-calibration-error style
    scalar: the count-weighted mean of the absolute per-bin signed errors. A
    model that is unbiased overall but too fast on easy targets and too slow
    on hard ones has a small MAE gap and a large ECE, which is what the bin
    table exposes.
    """
    i = np.asarray(ids, dtype=float)
    t = np.asarray(truth, dtype=float)
    p = np.asarray(pred, dtype=float)
    mask = np.isfinite(i) & np.isfinite(t) & np.isfinite(p)
    if not mask.any():
        raise ValueError("no finite triples to bin")
    i, t, p = i[mask], t[mask], p[mask]

    edges = np.quantile(i, np.linspace(0.0, 1.0, n_bins + 1))
    edges[-1] = np.nextafter(edges[-1], np.inf)
    which = np.clip(np.searchsorted(edges, i, side="right") - 1, 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        sel = which == b
        rows.append(
            {
                "bin": b,
                "id_low": float(edges[b]),
                "id_high": float(edges[b + 1]),
                "n": int(sel.sum()),
                "mean_signed_error": float(np.mean(p[sel] - t[sel])) if sel.any() else np.nan,
            }
        )
    table = pd.DataFrame(rows)
    counted = table[table["n"] > 0]
    ece = float(
        np.average(counted["mean_signed_error"].abs(), weights=counted["n"])
    )
    return table, ece


def equal_id_check(A, W, pred, tol: float = 1e-6) -> tuple[bool, float]:
    """Do conditions with identical index of difficulty receive identical
    predictions?

    A model that has genuinely applied Fitts' law cannot distinguish A=16,W=8
    from A=32,W=16. Returns (passed, largest within-group spread). Groups of
    one are ignored: they carry no information about the identity.
    """
    ids = id_fitts(A, W)
    p = np.asarray(pred, dtype=float)
    spreads = []
    for value in np.unique(np.round(ids, 9)):
        sel = np.round(ids, 9) == value
        if sel.sum() < 2:
            continue
        group = p[sel]
        spreads.append(float(np.nanmax(group) - np.nanmin(group)))
    worst = max(spreads) if spreads else 0.0
    return worst <= tol, worst


def roundness(A, W) -> np.ndarray:
    """Distance of the Fitts-form index of difficulty from the nearest integer.

        roundness(A, W) = |log2(2A / W) - round(log2(2A / W))|,  in [0, 0.5]

    Zero for the tidy whole-bit conditions that published tables favour, and
    0.5 for conditions exactly between them. The off-grid design in spec
    section 4.4 stratifies over this, and RQ3 correlates absolute error
    against it.
    """
    ids = id_fitts(A, W)
    return np.abs(ids - np.round(ids))


def roundness_corr(roundness_values, abs_err) -> float:
    """Spearman correlation of roundness against absolute error.

    Positive means the model does worse on conditions that appear in no
    published table, which is the memorisation signature RQ3 looks for.
    """
    r, e = _pairs(roundness_values, abs_err)
    return float(stats.spearmanr(r, e).statistic)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_metrics.py -v`
Expected: PASS, 19 tests.

- [ ] **Step 5: Commit**

```bash
git add fittsbench/metrics.py tests/test_metrics.py
git commit -m "feat: calibration bins, equal-ID identity check, roundness"
```

---

## Task 9: Trial aggregation

**Files:**
- Create: `fittsbench/conditions.py`
- Create: `tests/test_conditions.py`

**Interfaces:**
- Consumes: `CONDITION_COLS`, `TRIAL_COLS`, `validate` (Task 1); `effective_width` (Task 3).
- Produces: `aggregate_trials(trials, *, device, source, on_grid=True) -> pd.DataFrame`.

This is the single shared aggregator. No loader may compute its own condition-level means; that is what guarantees a MacKenzie condition and a PDD condition mean the same thing.

- [ ] **Step 1: Write the failing test**

Create `tests/test_conditions.py`:

```python
import numpy as np
import pandas as pd
import pytest

from fittsbench._types import CONDITION_COLS
from fittsbench.conditions import aggregate_trials


def _trials(**overrides) -> pd.DataFrame:
    base = pd.DataFrame(
        {
            "dataset": ["heldout"] * 6,
            "participant": ["p01"] * 6,
            "cond_id": ["A40W9"] * 6,
            "A": [40.0] * 6,
            "W": [9.0] * 6,
            "units": ["mm"] * 6,
            "MT": [400.0, 420.0, 380.0, 410.0, 390.0, 900.0],
            "hit": [True, True, True, True, True, False],
            "x": [1.0, -1.0, 2.0, -2.0, 0.0, 5.0],
            "y": [0.5, -0.5, 1.0, -1.0, 0.0, 4.0],
        }
    )
    for key, value in overrides.items():
        base[key] = value
    return base


def test_aggregate_returns_one_row_per_condition_in_schema():
    out = aggregate_trials(_trials(), device="touch", source="heldout_p01")
    assert len(out) == 1
    assert list(out.columns) == list(CONDITION_COLS)
    assert out["device"].iloc[0] == "touch"
    assert out["source"].iloc[0] == "heldout_p01"
    assert bool(out["on_grid"].iloc[0]) is True


def test_movement_time_averages_successful_trials_only():
    # The 900 ms miss must not drag the mean up.
    out = aggregate_trials(_trials(), device="touch", source="s")
    assert out["MT_mean"].iloc[0] == pytest.approx(400.0)


def test_error_rate_counts_every_trial_and_is_a_proportion():
    out = aggregate_trials(_trials(), device="touch", source="s")
    assert out["err_rate"].iloc[0] == pytest.approx(1.0 / 6.0)
    assert out["n_trials"].iloc[0] == 6


def test_endpoint_spread_uses_successful_trials_and_the_sample_sd():
    out = aggregate_trials(_trials(), device="touch", source="s")
    expected_sx = float(np.std([1.0, -1.0, 2.0, -2.0, 0.0], ddof=1))
    assert out["sigma_x"].iloc[0] == pytest.approx(expected_sx)
    assert out["We"].iloc[0] == pytest.approx(4.133 * expected_sx)


def test_spread_is_missing_when_coordinates_were_not_recorded():
    out = aggregate_trials(_trials(x=np.nan, y=np.nan), device="mouse", source="s")
    assert np.isnan(out["sigma_x"].iloc[0])
    assert np.isnan(out["We"].iloc[0])
    # Timing still works; only the spread-dependent models are ineligible.
    assert out["MT_mean"].iloc[0] == pytest.approx(400.0)


def test_multiple_conditions_and_participants_group_correctly():
    a = _trials()
    b = _trials(cond_id="A40W18", W=18.0, participant="p02")
    out = aggregate_trials(pd.concat([a, b]), device="touch", source="s")
    assert len(out) == 2
    assert set(out["cond_id"]) == {"A40W9", "A40W18"}
    assert (out["n_trials"] == 6).all()


def test_a_condition_with_no_successful_trials_has_missing_timing_not_zero():
    out = aggregate_trials(_trials(hit=False), device="touch", source="s")
    assert np.isnan(out["MT_mean"].iloc[0])
    assert out["err_rate"].iloc[0] == pytest.approx(1.0)


def test_aggregate_rejects_a_frame_missing_schema_columns():
    with pytest.raises(ValueError, match="trials"):
        aggregate_trials(_trials().drop(columns=["hit"]), device="touch", source="s")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_conditions.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fittsbench.conditions'`

- [ ] **Step 3: Write the implementation**

Create `fittsbench/conditions.py`:

```python
"""Condition-level construction: aggregation, roundness stratification, and the
fit-based proxy truth for off-grid conditions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fittsbench._types import CONDITION_COLS, TRIAL_COLS, validate
from fittsbench.fit import effective_width

GROUP_KEYS = ["dataset", "cond_id", "A", "W", "units"]


def aggregate_trials(
    trials: pd.DataFrame, *, device: str, source: str, on_grid: bool = True
) -> pd.DataFrame:
    """Collapse trial-level records into the condition-level schema.

    The single shared aggregator. Timing and endpoint spread come from
    successful trials only, because a miss has no meaningful endpoint inside
    the target and its duration reflects a different movement. Error rate
    counts every trial. A condition with no successful trials gets a missing
    movement time rather than zero.
    """
    trials = validate(trials, TRIAL_COLS, "trials")
    rows = []
    for keys, sub in trials.groupby(GROUP_KEYS, sort=True):
        dataset, cond_id, A, W, units = keys
        hit = sub["hit"].to_numpy(dtype=bool)
        good = sub.loc[hit]
        n_good = int(hit.sum())

        mt = good["MT"].to_numpy(dtype=float)
        sx = float(np.std(good["x"].to_numpy(dtype=float), ddof=1)) if n_good > 1 else np.nan
        sy = float(np.std(good["y"].to_numpy(dtype=float), ddof=1)) if n_good > 1 else np.nan

        rows.append(
            {
                "dataset": dataset,
                "cond_id": cond_id,
                "A": float(A),
                "W": float(W),
                "units": units,
                "device": device,
                "on_grid": on_grid,
                "MT_mean": float(np.mean(mt)) if n_good else np.nan,
                "MT_sd": float(np.std(mt, ddof=1)) if n_good > 1 else np.nan,
                "err_rate": 1.0 - n_good / len(sub),
                "n_trials": len(sub),
                "We": effective_width(sx) if np.isfinite(sx) else np.nan,
                "sigma_x": sx,
                "sigma_y": sy,
                "source": source,
            }
        )
    return validate(pd.DataFrame(rows), CONDITION_COLS, "aggregated conditions")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_conditions.py -v`
Expected: PASS, 8 tests.

- [ ] **Step 5: Commit**

```bash
git add fittsbench/conditions.py tests/test_conditions.py
git commit -m "feat: shared trial aggregator producing the condition schema"
```

---

## Task 10: Off-grid condition generation and fit-proxy truth

**Files:**
- Modify: `fittsbench/conditions.py`
- Modify: `tests/test_conditions.py`
- Create: `scripts/make_offgrid.py`
- Create: `data/offgrid.csv` (generated once, then committed)

**Interfaces:**
- Consumes: `aggregate_trials` (Task 9); `roundness` (Task 8); `id_fitts`, `id_shannon`, `dual_gaussian_success` (Tasks 2, 5); `fit_line` (Task 3).
- Produces: `generate_offgrid(conditions, n=12, seed=7) -> pd.DataFrame`, `fill_fit_proxy(offgrid, measured, task="mt") -> pd.DataFrame`, `load_offgrid(dataset) -> pd.DataFrame`.

Key fact that shapes the algorithm: roundness is a function of index of difficulty alone, so stratifying over roundness means choosing IDs with prescribed fractional parts and then solving for A given W.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_conditions.py`:

```python
from fittsbench.conditions import fill_fit_proxy, generate_offgrid
from fittsbench.metrics import roundness
from fittsbench.models import id_fitts, id_shannon


def _measured() -> pd.DataFrame:
    # A tidy 4 x 2 grid at whole-bit difficulties, like a published table.
    rows = []
    for A in (16.0, 32.0, 64.0, 128.0):
        for W in (8.0, 16.0):
            ids = float(np.log2(A / W + 1.0))
            rows.append(
                {
                    "dataset": "demo", "cond_id": f"A{A:g}W{W:g}", "A": A, "W": W,
                    "units": "mm", "device": "stylus", "on_grid": True,
                    "MT_mean": 80.0 + 170.0 * ids, "MT_sd": np.nan,
                    "err_rate": 0.04, "n_trials": 100, "We": np.nan,
                    "sigma_x": np.nan, "sigma_y": np.nan,
                    "source": "demo_table",
                }
            )
    return pd.DataFrame(rows).astype({"n_trials": "Int64"})


def test_offgrid_generates_the_requested_number_of_conditions():
    out = generate_offgrid(_measured(), n=12, seed=7)
    assert len(out) == 12
    assert list(out.columns) == list(CONDITION_COLS)
    assert not out["on_grid"].any()


def test_offgrid_is_deterministic_for_a_given_seed():
    a = generate_offgrid(_measured(), n=12, seed=7)
    b = generate_offgrid(_measured(), n=12, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_a_different_seed_gives_a_different_set():
    a = generate_offgrid(_measured(), n=12, seed=7)
    b = generate_offgrid(_measured(), n=12, seed=8)
    assert not a["cond_id"].equals(b["cond_id"])


def test_offgrid_stays_inside_the_observed_difficulty_range():
    m = _measured()
    lo, hi = id_fitts(m["A"], m["W"]).min(), id_fitts(m["A"], m["W"]).max()
    out = generate_offgrid(m, n=12, seed=7)
    got = id_fitts(out["A"], out["W"])
    assert got.min() >= lo - 1e-9
    assert got.max() <= hi + 1e-9


def test_offgrid_spans_round_and_distinctly_unround_conditions():
    out = generate_offgrid(_measured(), n=12, seed=7)
    r = roundness(out["A"], out["W"])
    assert r.min() < 0.1
    assert r.max() > 0.4


def test_offgrid_never_repeats_a_measured_condition():
    m = _measured()
    out = generate_offgrid(m, n=12, seed=7)
    measured_pairs = set(zip(m["A"].round(6), m["W"].round(6)))
    for a, w in zip(out["A"].round(6), out["W"].round(6)):
        assert (a, w) not in measured_pairs


def test_offgrid_condition_ids_are_unique_and_marked_offgrid():
    out = generate_offgrid(_measured(), n=12, seed=7)
    assert out["cond_id"].is_unique
    assert out["cond_id"].str.startswith("OG").all()


def test_offgrid_truth_is_missing_until_the_proxy_is_filled():
    out = generate_offgrid(_measured(), n=12, seed=7)
    assert out["MT_mean"].isna().all()
    assert (out["source"] == "offgrid_v1").all()


def test_fit_proxy_fills_movement_time_from_the_datasets_own_line():
    m = _measured()
    out = fill_fit_proxy(generate_offgrid(m, n=12, seed=7), m, task="mt")
    line = fit_line(id_shannon(m["A"], m["W"]), m["MT_mean"])
    expected = line.predict(id_shannon(out["A"], out["W"]))
    assert out["MT_mean"].to_numpy() == pytest.approx(expected)


def test_fit_proxy_labels_the_source_so_tables_can_flag_it():
    m = _measured()
    out = fill_fit_proxy(generate_offgrid(m, n=12, seed=7), m, task="mt")
    assert (out["source"] == "fit_proxy:demo").all()


def test_fit_proxy_for_the_error_task_fills_error_rate_not_timing():
    m = _measured()
    # Give the measured set a width-dependent error rate to fit against.
    m = m.copy()
    m["err_rate"] = 1.0 - dual_gaussian_success(W_mm=m["W"], sigma_a=1.2, alpha=0.08)
    out = fill_fit_proxy(generate_offgrid(m, n=12, seed=7), m, task="error")
    assert out["err_rate"].notna().all()
    assert out["err_rate"].between(0.0, 1.0).all()
    assert out["MT_mean"].isna().all()


def test_fit_proxy_refuses_a_task_it_does_not_know():
    m = _measured()
    with pytest.raises(ValueError, match="task"):
        fill_fit_proxy(generate_offgrid(m, n=12, seed=7), m, task="throughput")
```

Also add the import needed by the new tests at the top of the file:

```python
from fittsbench.fit import fit_line
from fittsbench.models import dual_gaussian_success
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_conditions.py -k "offgrid or proxy" -v`
Expected: FAIL with `ImportError: cannot import name 'generate_offgrid'`

- [ ] **Step 3: Write the implementation**

Append to `fittsbench/conditions.py`:

```python
from pathlib import Path

from scipy import optimize

from fittsbench.fit import fit_line
from fittsbench.metrics import roundness
from fittsbench.models import dual_gaussian_success, id_fitts, id_shannon

OFFGRID_CSV = Path(__file__).resolve().parents[1] / "data" / "offgrid.csv"
OFFGRID_SOURCE = "offgrid_v1"

# Roundness sweeps from nearly round to maximally unround. It starts slightly
# above zero rather than at zero so that a generated condition can never land
# exactly on a published whole-bit difficulty, which would defeat the control.
MIN_ROUNDNESS = 0.04


def generate_offgrid(conditions: pd.DataFrame, n: int = 12, seed: int = 7) -> pd.DataFrame:
    """Build off-grid conditions stratified over roundness.

    Roundness is a function of index of difficulty alone, so the construction
    is: pick n difficulties whose distances from the nearest whole bit sweep
    [MIN_ROUNDNESS, 0.5], keep them inside the difficulty range the source
    dataset actually observed so that extrapolation is not confounded with
    roundness, then solve for amplitude given a width drawn from the widths
    the dataset used.

        ID = log2(2A / W)  =>  A = W * 2 ** ID / 2

    Truth is deliberately left missing here. `fill_fit_proxy` supplies it, so
    that the proxy is always applied in one visible place.
    """
    conditions = validate(conditions, CONDITION_COLS, "conditions")
    if conditions.empty:
        raise ValueError("cannot generate off-grid conditions from an empty set")

    dataset = str(conditions["dataset"].iloc[0])
    units = str(conditions["units"].iloc[0])
    device = str(conditions["device"].iloc[0])

    observed = id_fitts(conditions["A"], conditions["W"])
    lo, hi = float(observed.min()), float(observed.max())
    widths = np.sort(conditions["W"].unique())
    measured_pairs = set(zip(conditions["A"].round(6), conditions["W"].round(6)))

    rng = np.random.default_rng(seed)
    centres = np.linspace(lo, hi, n)
    targets = np.linspace(MIN_ROUNDNESS, 0.5, n)

    rows = []
    for j, (centre, target_r) in enumerate(zip(centres, targets)):
        sign = 1.0 if rng.random() < 0.5 else -1.0
        ids = float(np.clip(np.round(centre) + sign * target_r, lo, hi))
        W = float(widths[j % len(widths)])
        A = W * (2.0**ids) / 2.0
        if (round(A, 6), round(W, 6)) in measured_pairs:
            # Nudge across the nearest whole bit rather than towards it, so the
            # condition stays unround.
            ids = float(np.clip(ids - sign * 2.0 * target_r, lo, hi))
            A = W * (2.0**ids) / 2.0
        rows.append(
            {
                "dataset": dataset,
                "cond_id": f"OG{j:02d}",
                "A": A,
                "W": W,
                "units": units,
                "device": device,
                "on_grid": False,
                "MT_mean": np.nan,
                "MT_sd": np.nan,
                "err_rate": np.nan,
                "n_trials": pd.NA,
                "We": np.nan,
                "sigma_x": np.nan,
                "sigma_y": np.nan,
                "source": OFFGRID_SOURCE,
            }
        )
    return validate(pd.DataFrame(rows), CONDITION_COLS, "offgrid conditions")


def fill_fit_proxy(
    offgrid: pd.DataFrame, measured: pd.DataFrame, task: str = "mt"
) -> pd.DataFrame:
    """Supply proxy truth for off-grid conditions from the dataset's own fit.

    Spec decision D4: an off-grid condition was never run, so it has no
    measured value. The dataset's own least squares fit stands in, and the
    source tag records that it is a proxy so that every table can flag it and
    suppress the LLM-versus-parametric comparison, which would be vacuous.

    The proxy is derived here rather than frozen into data/offgrid.csv so that
    it always reflects the current fit instead of going stale.
    """
    offgrid = validate(offgrid, CONDITION_COLS, "offgrid conditions").copy()
    measured = validate(measured, CONDITION_COLS, "measured conditions")
    dataset = str(measured["dataset"].iloc[0])

    if task == "mt":
        usable = measured[measured["MT_mean"].notna()]
        line = fit_line(id_shannon(usable["A"], usable["W"]), usable["MT_mean"])
        offgrid["MT_mean"] = line.predict(id_shannon(offgrid["A"], offgrid["W"]))
    elif task == "error":
        usable = measured[measured["err_rate"].notna()]
        if str(usable["units"].iloc[0]) != "mm":
            raise ValueError(
                "the error-rate proxy fits the dual Gaussian model, which needs "
                "millimetres"
            )

        def success(W, sigma_a, alpha):
            return dual_gaussian_success(W_mm=W, sigma_a=sigma_a, alpha=alpha)

        params, _ = optimize.curve_fit(
            success,
            usable["W"].to_numpy(dtype=float),
            1.0 - usable["err_rate"].to_numpy(dtype=float),
            p0=[1.0, 0.1],
            bounds=([1e-6, 1e-6], [50.0, 10.0]),
        )
        offgrid["err_rate"] = 1.0 - success(offgrid["W"].to_numpy(dtype=float), *params)
    else:
        raise ValueError(f"unknown task {task!r}; expected 'mt' or 'error'")

    offgrid["source"] = f"fit_proxy:{dataset}"
    return validate(offgrid, CONDITION_COLS, "offgrid conditions")


def load_offgrid(dataset: str) -> pd.DataFrame:
    """Read the committed off-grid set for one dataset, without proxy truth."""
    raw = pd.read_csv(OFFGRID_CSV)
    sel = raw[raw["dataset"] == dataset]
    if sel.empty:
        raise ValueError(f"no off-grid conditions committed for dataset {dataset!r}")
    return validate(sel, CONDITION_COLS, f"offgrid[{dataset}]")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_conditions.py -v`
Expected: PASS, 20 tests.

- [ ] **Step 5: Generate and commit the off-grid set**

Create `scripts/make_offgrid.py`:

```python
"""Generate data/offgrid.csv once, then commit it.

The off-grid set is fixed before M5, alongside the prompt protocol, for the
same reason: it is part of the pre-registration. Re-running this script after
runs exist would invalidate them, so it refuses to overwrite.
"""

from __future__ import annotations

import sys

import pandas as pd

from fittsbench.conditions import OFFGRID_CSV, generate_offgrid
from fittsbench.loaders import mackenzie

N_PER_DATASET = 12
SEED = 7


def main() -> int:
    if OFFGRID_CSV.exists():
        print(f"{OFFGRID_CSV} already exists; refusing to overwrite a committed set.")
        print("Delete it deliberately if you really mean to regenerate before M5.")
        return 1
    frames = []
    _, conds = mackenzie.load()
    frames.append(generate_offgrid(conds, n=N_PER_DATASET, seed=SEED))
    # PDD is added here once data/pdd/ has been fetched (Task 12).
    out = pd.concat(frames, ignore_index=True)
    OFFGRID_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OFFGRID_CSV, index=False)
    print(f"wrote {len(out)} off-grid conditions to {OFFGRID_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

Run: `python scripts/make_offgrid.py`
Expected: `wrote 12 off-grid conditions to .../data/offgrid.csv`

- [ ] **Step 6: Commit**

```bash
git add fittsbench/conditions.py tests/test_conditions.py scripts/make_offgrid.py data/offgrid.csv
git commit -m "feat: roundness-stratified off-grid conditions and fit-proxy truth"
```

---

## Task 11: Dataset registry, the unavailable Henze dataset, and the held-out loader

**Files:**
- Modify: `fittsbench/loaders/__init__.py`
- Create: `fittsbench/loaders/henze.py`, `fittsbench/loaders/heldout.py`
- Create: `tests/test_registry.py`, `tests/fixtures/heldout_demo.json`

**Interfaces:**
- Consumes: `DatasetUnavailable`, `validate`, `CONDITION_COLS`, `TRIAL_COLS` (Task 1); `aggregate_trials` (Task 9).
- Produces: `loaders.REGISTRY: dict[str, Callable]`, `loaders.load_dataset(name) -> tuple[pd.DataFrame | None, pd.DataFrame]`, `loaders.survey() -> tuple[dict[str, tuple], dict[str, str]]` returning available datasets and a name-to-reason map for unavailable ones.

`survey()` is the function `make data` and the analysis provenance sidecars both call, so an absent dataset is reported everywhere rather than silently missing.

- [ ] **Step 1: Create the held-out export fixture**

This file also serves as the contract that the M6 web task must produce. Create `tests/fixtures/heldout_demo.json`:

```json
{
  "participant": "demo",
  "device": "touch",
  "units": "mm",
  "mm_per_px": 0.0779,
  "collected_utc": "2026-10-21T18:04:00Z",
  "taps": [
    {"cond_id": "A40W9", "A": 40.0, "W": 9.0, "MT": 402.0, "hit": true,  "x":  1.1, "y": -0.4},
    {"cond_id": "A40W9", "A": 40.0, "W": 9.0, "MT": 388.0, "hit": true,  "x": -1.6, "y":  0.9},
    {"cond_id": "A40W9", "A": 40.0, "W": 9.0, "MT": 431.0, "hit": true,  "x":  0.4, "y":  1.5},
    {"cond_id": "A40W9", "A": 40.0, "W": 9.0, "MT": 640.0, "hit": false, "x":  6.2, "y":  0.2},
    {"cond_id": "A80W9", "A": 80.0, "W": 9.0, "MT": 487.0, "hit": true,  "x":  0.7, "y": -1.1},
    {"cond_id": "A80W9", "A": 80.0, "W": 9.0, "MT": 512.0, "hit": true,  "x": -0.9, "y":  0.6},
    {"cond_id": "A80W9", "A": 80.0, "W": 9.0, "MT": 498.0, "hit": true,  "x":  2.0, "y": -0.3}
  ]
}
```

These are invented demonstration numbers used only to exercise the parser. They live in `tests/fixtures/`, never in `data/`, and no result is derived from them.

- [ ] **Step 2: Write the failing test**

Create `tests/test_registry.py`:

```python
from pathlib import Path

import pandas as pd
import pytest

from fittsbench import loaders
from fittsbench._types import CONDITION_COLS, TRIAL_COLS, DatasetUnavailable
from fittsbench.loaders import heldout

FIXTURES = Path(__file__).parent / "fixtures"


def test_registry_lists_every_dataset_the_project_knows_about():
    assert set(loaders.REGISTRY) == {"mackenzie", "pdd", "henze", "heldout"}


def test_henze_raises_with_a_reason_a_human_can_act_on():
    with pytest.raises(DatasetUnavailable) as exc:
        loaders.load_dataset("henze")
    reason = str(exc.value)
    assert "henze" in reason.lower()
    assert "email" in reason.lower()


def test_survey_separates_available_datasets_from_reasoned_absences():
    available, unavailable = loaders.survey()
    assert "mackenzie" in available
    assert "henze" in unavailable
    assert isinstance(unavailable["henze"], str) and unavailable["henze"]
    assert "henze" not in available


def test_survey_never_raises_even_when_everything_is_missing():
    # make data must be able to report the whole picture in one pass.
    available, unavailable = loaders.survey()
    assert set(available) | set(unavailable) == set(loaders.REGISTRY)


def test_unknown_dataset_name_is_a_clear_error():
    with pytest.raises(KeyError, match="wobbrock"):
        loaders.load_dataset("wobbrock")


def test_heldout_parses_an_export_into_trials_and_conditions():
    trials, conds = heldout.load_file(FIXTURES / "heldout_demo.json")
    assert list(trials.columns) == list(TRIAL_COLS)
    assert list(conds.columns) == list(CONDITION_COLS)
    assert len(trials) == 7
    assert len(conds) == 2
    assert (conds["dataset"] == "heldout").all()
    assert (conds["device"] == "touch").all()
    assert (conds["units"] == "mm").all()


def test_heldout_condition_stats_come_from_the_shared_aggregator():
    _, conds = heldout.load_file(FIXTURES / "heldout_demo.json")
    row = conds.set_index("cond_id").loc["A40W9"]
    assert row["n_trials"] == 4
    assert row["err_rate"] == pytest.approx(0.25)
    # Mean of the three successful trials only.
    assert row["MT_mean"] == pytest.approx((402.0 + 388.0 + 431.0) / 3.0)
    assert pd.notna(row["We"])


def test_heldout_records_the_participant_in_the_source_tag():
    _, conds = heldout.load_file(FIXTURES / "heldout_demo.json")
    assert (conds["source"] == "heldout_demo").all()


def test_heldout_marks_conditions_offgrid_when_the_export_says_so():
    _, conds = heldout.load_file(FIXTURES / "heldout_demo.json")
    # Absent an explicit flag the taps are the measured grid for this device.
    assert conds["on_grid"].all()


def test_heldout_is_unavailable_when_no_sessions_have_been_collected(tmp_path, monkeypatch):
    monkeypatch.setattr(heldout, "DIR", tmp_path / "empty")
    with pytest.raises(DatasetUnavailable, match="no sessions"):
        heldout.load()
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_registry.py -v`
Expected: FAIL with `ImportError: cannot import name 'REGISTRY'`

- [ ] **Step 4: Write the implementations**

Create `fittsbench/loaders/henze.py`:

```python
"""Henze, Rukzio, Boll (2011), MobileHCI: 100,000,000 taps.

Not yet obtained. The Galaxy Tab subset is downloadable and the full set
requires an email to the author; neither has been done. The dataset is
registered here rather than omitted so that its absence is reported by
`make data` and recorded in every analysis provenance sidecar, instead of the
dataset quietly not existing.

There is deliberately no parsing code. Write it against the real files once
they arrive, with row counts recorded in data/README.md on the day of
download.
"""

from __future__ import annotations

import pandas as pd

from fittsbench._types import DatasetUnavailable

REASON = (
    "henze: not obtained. The Galaxy Tab subset has not been downloaded and the "
    "full set requires an email to the author. See data/README.md. Error-rate "
    "analysis proceeds with MacKenzie and the held-out device only."
)


def load() -> tuple[pd.DataFrame | None, pd.DataFrame]:
    raise DatasetUnavailable(REASON)
```

Create `fittsbench/loaders/heldout.py`:

```python
"""Held-out iPhone taps exported by the M6 web task.

The export format is fixed here and in tests/fixtures/heldout_demo.json, so
web/export.js has a contract to write against before that milestone starts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from fittsbench._types import TRIAL_COLS, DatasetUnavailable, validate
from fittsbench.conditions import aggregate_trials

DIR = Path(__file__).resolve().parents[2] / "data" / "heldout"


def load_file(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse one session export into (trials, conditions)."""
    payload = json.loads(Path(path).read_text())
    participant = str(payload["participant"])
    units = str(payload["units"])
    device = str(payload.get("device", "touch"))

    trials = pd.DataFrame(payload["taps"])
    trials["dataset"] = "heldout"
    trials["participant"] = participant
    trials["units"] = units
    trials = validate(trials, TRIAL_COLS, f"heldout[{participant}] trials")

    conds = aggregate_trials(
        trials,
        device=device,
        source=f"heldout_{participant}",
        on_grid=bool(payload.get("on_grid", True)),
    )
    return trials, conds


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse every committed session in data/heldout/."""
    files = sorted(DIR.glob("*.json")) if DIR.exists() else []
    if not files:
        raise DatasetUnavailable(
            f"heldout: no sessions collected yet; expected JSON exports in {DIR}. "
            "Run the M6 web tapping task first."
        )
    trial_frames, cond_frames = zip(*(load_file(f) for f in files))
    return (
        pd.concat(trial_frames, ignore_index=True),
        pd.concat(cond_frames, ignore_index=True),
    )
```

Replace `fittsbench/loaders/__init__.py`:

```python
"""The dataset registry.

Every dataset the project knows about is listed here, including ones that are
not present. `survey()` reports availability without raising, so `make data`
and the analysis provenance sidecars can state what is missing and why.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from fittsbench._types import DatasetUnavailable
from fittsbench.loaders import heldout, henze, mackenzie, pdd

REGISTRY: dict[str, Callable[[], tuple[pd.DataFrame | None, pd.DataFrame]]] = {
    "mackenzie": mackenzie.load,
    "pdd": pdd.load,
    "henze": henze.load,
    "heldout": heldout.load,
}


def load_dataset(name: str) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    """Load one dataset. Raises DatasetUnavailable if it is registered but absent."""
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name]()


def survey() -> tuple[dict[str, tuple], dict[str, str]]:
    """Load everything that can be loaded, and collect reasons for the rest.

    Never raises. Returns (available, unavailable) where `available` maps a
    dataset name to its (trials, conditions) pair and `unavailable` maps a
    name to the human-readable reason it is missing.
    """
    available: dict[str, tuple] = {}
    unavailable: dict[str, str] = {}
    for name, loader in REGISTRY.items():
        try:
            available[name] = loader()
        except DatasetUnavailable as exc:
            unavailable[name] = str(exc)
        except FileNotFoundError as exc:
            unavailable[name] = f"{name}: file not found: {exc}"
    return available, unavailable
```

Create a placeholder `fittsbench/loaders/pdd.py` so the registry imports cleanly. Task 12 replaces its body:

```python
"""Pointing Dynamics Dataset (Mueller, Oulasvirta, Murray-Smith, TOCHI 2017).

Fetched by scripts/fetch_pdd.py into data/pdd/, which is gitignored. Task 12
implements the parser.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fittsbench._types import DatasetUnavailable

DIR = Path(__file__).resolve().parents[2] / "data" / "pdd"

REASON = (
    "pdd: not fetched. Run `make data` to download the Pointing Dynamics "
    "Dataset into data/pdd/."
)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    raise DatasetUnavailable(REASON)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_registry.py -v`
Expected: PASS, 10 tests.

- [ ] **Step 6: Commit**

```bash
git add fittsbench/loaders/ tests/test_registry.py tests/fixtures/heldout_demo.json
git commit -m "feat: dataset registry, unavailable Henze, held-out session loader"
```

---

## Task 12: Pointing Dynamics Dataset fetch and parser

**Files:**
- Create: `scripts/fetch_pdd.py`
- Rewrite: `fittsbench/loaders/pdd.py`
- Create: `tests/test_loader_pdd.py`

**Interfaces:**
- Consumes: `aggregate_trials` (Task 9); `validate`, `TRIAL_COLS`, `DatasetUnavailable` (Task 1); `fit_line`, `id_shannon` (Tasks 2, 3).
- Produces: `pdd.load() -> tuple[pd.DataFrame, pd.DataFrame]`.

**This task depends on a download and nothing else depends on it.** Tasks 13 to 19 must not be blocked waiting for it. If the download fails, record the failure in `data/README.md`, leave `pdd.py` raising `DatasetUnavailable` as Task 11 left it, and move on. PLAN.md section 6 already designates MacKenzie plus held-out as the fallback.

- [ ] **Step 1: Find and record the download URL**

**Do not invent the URL.** Open Mueller, J., Oulasvirta, A., Murray-Smith, R. (2017), TOCHI, and follow its data availability statement to the project page. Record the exact URL, the access date, and the licence.

- [ ] **Step 2: Write the fetch script**

Create `scripts/fetch_pdd.py`:

```python
"""Download the Pointing Dynamics Dataset into data/pdd/.

Records provenance in data/README.md on success. On failure it prints the
reason and exits non-zero without leaving a partial directory behind, so that
`make data` reports a clean absence rather than a half-downloaded dataset.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "pdd"
README = ROOT / "data" / "README.md"

# Filled in at Step 1 from the paper's data availability statement.
URL = ""


def main() -> int:
    if not URL:
        print("scripts/fetch_pdd.py: URL is empty. Fill it in from the TOCHI paper.")
        return 2
    if DEST.exists():
        print(f"{DEST} already present; nothing to do.")
        return 0

    tmp = DEST.with_suffix(".partial")
    try:
        print(f"fetching {URL}")
        with urllib.request.urlopen(URL, timeout=120) as resp:
            payload = resp.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"pdd fetch failed: {exc}")
        return 1

    digest = hashlib.sha256(payload).hexdigest()
    tmp.mkdir(parents=True, exist_ok=True)
    archive = tmp / "pdd.zip"
    archive.write_bytes(payload)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(tmp)
    archive.unlink()
    shutil.move(str(tmp), str(DEST))

    rows = sum(1 for _ in DEST.rglob("*") if _.is_file())
    with README.open("a") as fh:
        fh.write(
            f"\n## pdd/ (fetched)\n\n"
            f"- Source: {URL}\n"
            f"- Obtained: {dt.datetime.now(dt.timezone.utc).isoformat()}\n"
            f"- sha256 of archive: {digest}\n"
            f"- Files extracted: {rows}\n"
        )
    print(f"pdd fetched to {DEST}, {rows} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

Run: `python scripts/fetch_pdd.py`
Expected: either the dataset lands in `data/pdd/` and a provenance stanza is appended to `data/README.md`, or a clear failure message and exit code 1.

- [ ] **Step 3: Inspect the real files before writing the parser**

```bash
find data/pdd -type f | head -30
find data/pdd -type f | wc -l
head -5 "$(find data/pdd -name '*.csv' | head -1)"
```

Write down the actual column names. The parser below names them in one place, `COLUMN_MAP`; adjust that mapping to what the files really contain rather than reshaping the rest of the code.

- [ ] **Step 4: Write the failing test**

Create `tests/test_loader_pdd.py`:

```python
import numpy as np
import pytest

from fittsbench._types import CONDITION_COLS, TRIAL_COLS, DatasetUnavailable
from fittsbench.fit import fit_line
from fittsbench.loaders import pdd
from fittsbench.models import id_shannon

pytestmark = pytest.mark.skipif(
    not pdd.DIR.exists(), reason="data/pdd not fetched; see scripts/fetch_pdd.py"
)


def test_absent_dataset_raises_with_an_actionable_reason():
    # Runs even when the data is present: the message is part of the contract.
    assert "make data" in pdd.REASON


@pytest.fixture(scope="module")
def loaded():
    return pdd.load()


def test_schemas_are_respected(loaded):
    trials, conds = loaded
    assert list(trials.columns) == list(TRIAL_COLS)
    assert list(conds.columns) == list(CONDITION_COLS)
    assert (trials["dataset"] == "pdd").all()
    assert (conds["device"] == "mouse").all()


def test_participant_and_trajectory_counts_match_the_paper(loaded):
    trials, _ = loaded
    # PLAN.md M2 acceptance: 12 participants, 7,732 trajectories.
    assert trials["participant"].nunique() == 12
    assert len(trials) == 7732


def test_the_four_published_difficulty_levels_are_present(loaded):
    _, conds = loaded
    ids = np.round(id_shannon(conds["A"], conds["W"]).astype(float))
    assert set(np.unique(ids)).issuperset({2.0, 4.0, 6.0, 8.0})


def test_pooled_fitts_fit_is_strong(loaded):
    _, conds = loaded
    usable = conds[conds["MT_mean"].notna()]
    f = fit_line(id_shannon(usable["A"], usable["W"]), usable["MT_mean"])
    # PLAN.md M2 acceptance: pooled fit r above 0.9.
    assert f.r > 0.9


def test_units_are_declared_so_the_dual_gaussian_can_refuse_them(loaded):
    _, conds = loaded
    assert conds["units"].isin({"mm", "px"}).all()
    assert conds["units"].nunique() == 1
```

- [ ] **Step 5: Run test to verify it fails**

Run: `python -m pytest tests/test_loader_pdd.py -v`
Expected: FAIL with `DatasetUnavailable` raised from `pdd.load()`, or all tests skipped if the download did not succeed. A full skip is an acceptable outcome for this task; record it in `data/README.md` and proceed to Task 13.

- [ ] **Step 6: Write the parser**

Rewrite `fittsbench/loaders/pdd.py`:

```python
"""Pointing Dynamics Dataset: 12 participants, 7,732 mouse trajectories at 1 kHz.

Mueller, J., Oulasvirta, A., Murray-Smith, R. (2017). Control theoretic models
of pointing. ACM TOCHI.

Trial-level data, so conditions are derived through the shared aggregator.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fittsbench._types import TRIAL_COLS, DatasetUnavailable, validate
from fittsbench.conditions import aggregate_trials

DIR = Path(__file__).resolve().parents[2] / "data" / "pdd"

REASON = (
    "pdd: not fetched. Run `make data` to download the Pointing Dynamics "
    "Dataset into data/pdd/."
)

# Adjust the right-hand side to the real column names found in Step 3.
COLUMN_MAP = {
    "participant": "participant",
    "cond_id": "condition",
    "A": "distance",
    "W": "width",
    "MT": "movement_time",
    "hit": "success",
}

# Set from the dataset documentation. If the files record screen pixels with no
# documented millimetre conversion, leave this as "px": the dual Gaussian model
# will then refuse the dataset, which is the intended behaviour.
UNITS = "px"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not DIR.exists():
        raise DatasetUnavailable(REASON)
    files = sorted(DIR.rglob("*.csv"))
    if not files:
        raise DatasetUnavailable(f"pdd: {DIR} exists but holds no CSV files")

    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    trials = pd.DataFrame(
        {
            "dataset": "pdd",
            "participant": raw[COLUMN_MAP["participant"]].astype(str),
            "cond_id": raw[COLUMN_MAP["cond_id"]].astype(str),
            "A": raw[COLUMN_MAP["A"]].astype(float),
            "W": raw[COLUMN_MAP["W"]].astype(float),
            "units": UNITS,
            "MT": raw[COLUMN_MAP["MT"]].astype(float),
            "hit": raw[COLUMN_MAP["hit"]].astype(bool),
            # The dataset records trajectories, not endpoint offsets relative to
            # the target centre. Left missing rather than reconstructed, so the
            # spread-dependent models skip this dataset instead of using a
            # number that was inferred.
            "x": float("nan"),
            "y": float("nan"),
        }
    )
    trials = validate(trials, TRIAL_COLS, "pdd trials")
    conds = aggregate_trials(trials, device="mouse", source="pdd_v1", on_grid=True)
    return trials, conds
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `python -m pytest tests/test_loader_pdd.py -v`
Expected: PASS, 6 tests, or SKIP if the fetch did not succeed.

- [ ] **Step 8: Record the outcome and commit**

Append the real row counts and the outcome to `data/README.md`, whether success or failure.

```bash
git add scripts/fetch_pdd.py fittsbench/loaders/pdd.py tests/test_loader_pdd.py data/README.md
git commit -m "feat: Pointing Dynamics Dataset fetch script and parser"
```

---

## Task 13: Prompt templates and golden snapshots

**Files:**
- Create: `fittsbench/prompts.py`
- Create: `tests/test_prompts.py`
- Create: `tests/golden/` (snapshot files, generated once then committed)

**Interfaces:**
- Consumes: `CONDITION_COLS` (Task 1).
- Produces: `render(task, conditions, anchors, paraphrase, device_description, units) -> str`, `TASKS = ("mt", "error")`, `PARAPHRASES = ("A", "B")`, `PROTOCOL_VERSION: int`.

The golden snapshots are the enforcement mechanism for "protocol fixed before M5, do not change after". Editing a template after M5 fails a test loudly instead of silently invalidating the run matrix.

- [ ] **Step 1: Write the failing test**

Create `tests/test_prompts.py`:

```python
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fittsbench import prompts

GOLDEN = Path(__file__).parent / "golden"


def _conditions(n: int = 3) -> pd.DataFrame:
    rows = []
    for i, (A, W) in enumerate([(16.0, 8.0), (32.0, 8.0), (64.0, 16.0)][:n]):
        rows.append(
            {
                "dataset": "demo", "cond_id": f"C{i}", "A": A, "W": W, "units": "mm",
                "device": "stylus", "on_grid": True, "MT_mean": 300.0 + 50.0 * i,
                "MT_sd": np.nan, "err_rate": 0.04, "n_trials": 100, "We": np.nan,
                "sigma_x": np.nan, "sigma_y": np.nan, "source": "demo",
            }
        )
    return pd.DataFrame(rows).astype({"n_trials": "Int64"})


def test_zero_shot_prompt_asks_for_strict_json_with_the_right_arity():
    text = prompts.render(
        task="mt", conditions=_conditions(3), anchors=_conditions(0),
        paraphrase="A", device_description="a stylus on a graphics tablet", units="mm",
    )
    assert '"predictions"' in text
    assert "exactly 3 entries" in text
    assert "no code fences" in text
    assert "milliseconds" in text


def test_zero_shot_prompt_carries_no_measured_values():
    text = prompts.render(
        task="mt", conditions=_conditions(3), anchors=_conditions(0),
        paraphrase="A", device_description="a stylus", units="mm",
    )
    assert "300" not in text and "350" not in text


def test_k_shot_prompt_lists_the_anchors_with_their_measured_times():
    text = prompts.render(
        task="mt", conditions=_conditions(3), anchors=_conditions(2),
        paraphrase="A", device_description="a stylus", units="mm",
    )
    assert "300" in text and "350" in text
    assert "-> 300" in text or "-> 300.0" in text


def test_error_task_asks_for_a_percentage_not_a_movement_time():
    text = prompts.render(
        task="error", conditions=_conditions(3), anchors=_conditions(0),
        paraphrase="A", device_description="a thumb on a phone", units="mm",
    )
    assert "error rate in percent" in text
    assert "movement time" not in text.lower()


def test_paraphrase_b_never_says_index_of_difficulty():
    for task in prompts.TASKS:
        text = prompts.render(
            task=task, conditions=_conditions(3), anchors=_conditions(1),
            paraphrase="B", device_description="a stylus", units="mm",
        )
        assert "index of difficulty" not in text.lower()
        assert "fitts" not in text.lower()


def test_paraphrase_a_and_b_differ_in_wording_but_ask_for_the_same_schema():
    a = prompts.render(task="mt", conditions=_conditions(3), anchors=_conditions(0),
                       paraphrase="A", device_description="a stylus", units="mm")
    b = prompts.render(task="mt", conditions=_conditions(3), anchors=_conditions(0),
                       paraphrase="B", device_description="a stylus", units="mm")
    assert a != b
    assert '"predictions"' in a and '"predictions"' in b


def test_unknown_task_or_paraphrase_is_rejected():
    with pytest.raises(ValueError, match="task"):
        prompts.render(task="throughput", conditions=_conditions(), anchors=_conditions(0),
                       paraphrase="A", device_description="x", units="mm")
    with pytest.raises(ValueError, match="paraphrase"):
        prompts.render(task="mt", conditions=_conditions(), anchors=_conditions(0),
                       paraphrase="C", device_description="x", units="mm")


@pytest.mark.parametrize("task", ["mt", "error"])
@pytest.mark.parametrize("paraphrase", ["A", "B"])
@pytest.mark.parametrize("k", [0, 1, 3])
def test_rendered_prompt_matches_its_committed_snapshot(task, paraphrase, k):
    """The protocol freeze. If this fails after M5, the run matrix is invalid.

    To regenerate deliberately (only before M5):
        FITTSBENCH_UPDATE_GOLDEN=1 python -m pytest tests/test_prompts.py
    """
    text = prompts.render(
        task=task, conditions=_conditions(3), anchors=_conditions(k),
        paraphrase=paraphrase, device_description="a stylus on a graphics tablet",
        units="mm",
    )
    path = GOLDEN / f"{task}-{paraphrase}-k{k}.txt"
    if os.environ.get("FITTSBENCH_UPDATE_GOLDEN"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    assert path.exists(), f"missing snapshot {path}; regenerate before M5"
    assert text == path.read_text(), (
        f"{path.name} changed. If M5 runs already exist, this invalidates them. "
        "Do not regenerate the snapshot to make this pass."
    )


def test_protocol_version_is_an_integer_recorded_in_every_run():
    assert isinstance(prompts.PROTOCOL_VERSION, int)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_prompts.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fittsbench.prompts'`

- [ ] **Step 3: Write the implementation**

Create `fittsbench/prompts.py`:

```python
"""Prompt templates. Frozen before M5 and not changed afterwards.

Paraphrase A is the wording in PLAN.md section 4. Paraphrase B reorders the
sentences and never uses the phrase "index of difficulty", nor names Fitts, so
that the model must infer the structure rather than being handed it. Comparing
the two is the prompt-sensitivity check.

tests/golden/ holds a committed snapshot of every rendered template. Editing
anything here breaks those tests on purpose.
"""

from __future__ import annotations

import pandas as pd

PROTOCOL_VERSION = 1
TASKS = ("mt", "error")
PARAPHRASES = ("A", "B")

_QUANTITY = {
    "mt": "the mean movement time in milliseconds",
    "error": "the error rate in percent",
}
_FIELD = {"mt": "MT", "error": "ER"}


def _condition_list(conditions: pd.DataFrame) -> str:
    return ", ".join(f"({a:g},{w:g})" for a, w in zip(conditions["A"], conditions["W"]))


def _anchor_list(anchors: pd.DataFrame, task: str) -> str:
    column = "MT_mean" if task == "mt" else "err_rate"
    scale = 1.0 if task == "mt" else 100.0
    unit = "ms" if task == "mt" else "percent"
    parts = [
        f"A={a:g},W={w:g} -> {v * scale:g} {unit}"
        for a, w, v in zip(anchors["A"], anchors["W"], anchors[column])
    ]
    return "; ".join(parts)


def render(
    *,
    task: str,
    conditions: pd.DataFrame,
    anchors: pd.DataFrame,
    paraphrase: str,
    device_description: str,
    units: str,
) -> str:
    """Render one prompt. `anchors` may be empty for the zero-shot condition."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    if paraphrase not in PARAPHRASES:
        raise ValueError(f"unknown paraphrase {paraphrase!r}; expected one of {PARAPHRASES}")

    n = len(conditions)
    field = _FIELD[task]
    quantity = _QUANTITY[task]
    schema = (
        '{"predictions":[{"A":..,"W":..,"' + field + '":..}, ...]}'
        f" with exactly {n} entries in order."
    )
    anchor_block = ""
    if len(anchors):
        anchor_block = (
            "Measured conditions from the same experiment: "
            + _anchor_list(anchors, task)
            + ".\n"
        )

    if paraphrase == "A":
        return (
            "You are predicting human motor performance. "
            f"Task: {device_description}.\n"
            f"Units: {units}. Predict {quantity} for each condition.\n"
            f"{anchor_block}"
            f"Conditions (A,W): {_condition_list(conditions)}.\n"
            "Respond with JSON only, no prose, no code fences:\n"
            f"{schema}"
        )

    # Paraphrase B: same schema, reordered, and stripped of the theory words.
    return (
        f"Conditions are given as (A,W) pairs in {units}: "
        f"{_condition_list(conditions)}.\n"
        f"{anchor_block}"
        f"A person is performing this task: {device_description}. "
        f"For each pair, estimate {quantity}.\n"
        "Return JSON only, no prose, no code fences:\n"
        f"{schema}"
    )
```

- [ ] **Step 4: Generate and inspect the snapshots**

Run: `FITTSBENCH_UPDATE_GOLDEN=1 python -m pytest tests/test_prompts.py -v`

Then read every generated file and check it reads as an instruction you would be willing to defend in the report:

```bash
for f in tests/golden/*.txt; do echo "=== $f"; cat "$f"; echo; done
```

- [ ] **Step 5: Run tests without the update flag to verify they pass**

Run: `python -m pytest tests/test_prompts.py -v`
Expected: PASS, 21 tests (12 from the parametrized snapshot test).

- [ ] **Step 6: Commit**

```bash
git add fittsbench/prompts.py tests/test_prompts.py tests/golden/
git commit -m "feat: prompt templates with committed golden snapshots"
```

---

## Task 14: Provider adapters and the fake provider

**Files:**
- Create: `fittsbench/llm.py`
- Create: `tests/test_llm.py`

**Interfaces:**
- Consumes: `Usage` (Task 1).
- Produces: `Provider` (Protocol with `name: str`, `model_id: str`, `complete(prompt, temperature, max_tokens) -> tuple[str, Usage]`), `FakeProvider`, `AnthropicProvider`, `OpenAIProvider`, `OllamaProvider`, `get_provider(model: str) -> Provider`.

Model strings are routed by prefix: `ollama:<name>` goes to Ollama, anything starting `claude` goes to Anthropic, anything else to OpenAI.

- [ ] **Step 1: Write the failing test**

Create `tests/test_llm.py`:

```python
import pytest

from fittsbench._types import Usage
from fittsbench.llm import FakeProvider, get_provider


def test_fake_provider_returns_queued_responses_in_order():
    p = FakeProvider(responses=['{"predictions":[]}', "second"])
    first, usage = p.complete("prompt one", temperature=0.0, max_tokens=1024)
    second, _ = p.complete("prompt two", temperature=0.0, max_tokens=1024)
    assert first == '{"predictions":[]}'
    assert second == "second"
    assert isinstance(usage, Usage)
    assert usage.latency_ms >= 0.0


def test_fake_provider_records_the_prompts_it_was_given():
    p = FakeProvider(responses=["a", "b"])
    p.complete("first", temperature=0.0, max_tokens=8)
    p.complete("second", temperature=0.0, max_tokens=8)
    assert p.calls == ["first", "second"]


def test_fake_provider_raises_when_it_runs_out_of_responses():
    p = FakeProvider(responses=["only one"])
    p.complete("x", temperature=0.0, max_tokens=8)
    with pytest.raises(RuntimeError, match="exhausted"):
        p.complete("y", temperature=0.0, max_tokens=8)


def test_fake_provider_can_raise_a_queued_error_to_exercise_retry():
    p = FakeProvider(responses=[RuntimeError("network down"), "recovered"])
    with pytest.raises(RuntimeError, match="network down"):
        p.complete("x", temperature=0.0, max_tokens=8)
    text, _ = p.complete("x", temperature=0.0, max_tokens=8)
    assert text == "recovered"


def test_fake_provider_reports_a_stable_name_and_model_id():
    p = FakeProvider(responses=["x"], model_id="fake-1")
    assert p.name == "fake"
    assert p.model_id == "fake-1"


@pytest.mark.parametrize(
    "model,expected",
    [
        ("claude-sonnet-4-6", "anthropic"),
        ("gpt-5", "openai"),
        ("ollama:qwen3:8b", "ollama"),
    ],
)
def test_get_provider_routes_by_model_prefix(model, expected):
    # Constructed without credentials; only the routing decision is checked.
    assert get_provider(model).name == expected


def test_get_provider_rejects_an_empty_model_string():
    with pytest.raises(ValueError, match="model"):
        get_provider("")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_llm.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fittsbench.llm'`

- [ ] **Step 3: Write the implementation**

Create `fittsbench/llm.py`:

```python
"""Provider adapters.

This module is the only one that talks to a model provider. `analysis.py` must
never import it; tests/test_architecture.py enforces that, which is what keeps
`make all` runnable with no API key.

Adapters are constructed lazily: creating one does not require credentials, so
routing can be tested offline. Credentials are read at call time.
"""

from __future__ import annotations

import os
import time
from typing import Protocol, Sequence

from fittsbench._types import Usage


class Provider(Protocol):
    name: str
    model_id: str

    def complete(self, prompt: str, temperature: float, max_tokens: int) -> tuple[str, Usage]:
        ...


class FakeProvider:
    """Replays a queued list of responses. Used by every offline test.

    A queued entry that is an exception is raised instead of returned, which is
    how the retry and error paths in bench.py are exercised without a network.
    """

    name = "fake"

    def __init__(self, responses: Sequence[object], model_id: str = "fake-0"):
        self._queue = list(responses)
        self.model_id = model_id
        self.calls: list[str] = []

    def complete(self, prompt: str, temperature: float, max_tokens: int) -> tuple[str, Usage]:
        self.calls.append(prompt)
        if not self._queue:
            raise RuntimeError("FakeProvider exhausted: no queued responses left")
        item = self._queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return str(item), Usage(prompt_tokens=len(prompt) // 4,
                                completion_tokens=len(str(item)) // 4,
                                latency_ms=0.0)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model_id: str):
        self.model_id = model_id

    def complete(self, prompt: str, temperature: float, max_tokens: int) -> tuple[str, Usage]:
        import anthropic

        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        start = time.perf_counter()
        msg = client.messages.create(
            model=self.model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        elapsed = (time.perf_counter() - start) * 1000.0
        text = "".join(block.text for block in msg.content if block.type == "text")
        return text, Usage(
            prompt_tokens=msg.usage.input_tokens,
            completion_tokens=msg.usage.output_tokens,
            latency_ms=elapsed,
        )


class OpenAIProvider:
    name = "openai"

    def __init__(self, model_id: str):
        self.model_id = model_id

    def complete(self, prompt: str, temperature: float, max_tokens: int) -> tuple[str, Usage]:
        import openai

        client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        start = time.perf_counter()
        resp = client.chat.completions.create(
            model=self.model_id,
            max_completion_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        elapsed = (time.perf_counter() - start) * 1000.0
        return resp.choices[0].message.content or "", Usage(
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
            latency_ms=elapsed,
        )


class OllamaProvider:
    """A local model, included so at least one row of the matrix is
    reproducible by anyone without paying for API access."""

    name = "ollama"

    def __init__(self, model_id: str, host: str = "http://localhost:11434"):
        self.model_id = model_id
        self.host = host

    def complete(self, prompt: str, temperature: float, max_tokens: int) -> tuple[str, Usage]:
        import json
        import urllib.request

        body = json.dumps(
            {
                "model": self.model_id,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.host}/api/generate", data=body, headers={"Content-Type": "application/json"}
        )
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as resp:
            payload = json.loads(resp.read())
        elapsed = (time.perf_counter() - start) * 1000.0
        return payload.get("response", ""), Usage(
            prompt_tokens=int(payload.get("prompt_eval_count", 0)),
            completion_tokens=int(payload.get("eval_count", 0)),
            latency_ms=elapsed,
        )


def get_provider(model: str) -> Provider:
    """Route a model string to its adapter.

    "ollama:<name>" goes to Ollama, "claude*" to Anthropic, anything else to
    OpenAI. The model string is recorded verbatim in every run record.
    """
    if not model:
        raise ValueError("model must be a non-empty string")
    if model.startswith("ollama:"):
        return OllamaProvider(model.split(":", 1)[1])
    if model.startswith("claude"):
        return AnthropicProvider(model)
    return OpenAIProvider(model)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_llm.py -v`
Expected: PASS, 9 tests.

- [ ] **Step 5: Commit**

```bash
git add fittsbench/llm.py tests/test_llm.py
git commit -m "feat: provider adapters and offline fake provider"
```

---

## Task 15: Manifest expansion and anchor selection

**Files:**
- Create: `fittsbench/bench.py`
- Create: `experiments/main.toml`, `experiments/smoke.toml`
- Create: `tests/test_bench_expand.py`

**Interfaces:**
- Consumes: `RunSpec` (Task 1); `id_shannon` (Task 2); `load_offgrid`, `fill_fit_proxy` (Task 10); `survey` (Task 11); `render`, `PROTOCOL_VERSION` (Task 13).
- Produces: `select_anchors(conditions, k, task, seed) -> tuple[str, ...]`, `condition_subset(measured, offgrid, condition_set) -> pd.DataFrame`, `expand_manifest(path, available) -> list[RunSpec]`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_bench_expand.py`:

```python
import numpy as np
import pandas as pd
import pytest

from fittsbench import bench


def _conditions(n: int = 8, dataset: str = "demo") -> pd.DataFrame:
    rows = []
    for i in range(n):
        A, W = 16.0 * (2 ** (i % 4)), 8.0 * (1 + i // 4)
        ids = float(np.log2(A / W + 1.0))
        rows.append(
            {
                "dataset": dataset, "cond_id": f"C{i}", "A": A, "W": W, "units": "mm",
                "device": "stylus", "on_grid": True, "MT_mean": 80.0 + 170.0 * ids,
                "MT_sd": np.nan, "err_rate": 0.04, "n_trials": 100, "We": np.nan,
                "sigma_x": np.nan, "sigma_y": np.nan, "source": "demo_table",
            }
        )
    return pd.DataFrame(rows).astype({"n_trials": "Int64"})


def test_zero_shot_selects_no_anchors():
    assert bench.select_anchors(_conditions(), k=0, task="mt", seed=7) == ()


def test_anchor_count_matches_k():
    for k in (1, 3, 5):
        assert len(bench.select_anchors(_conditions(), k=k, task="mt", seed=7)) == k


def test_anchors_are_deterministic_for_a_given_seed():
    a = bench.select_anchors(_conditions(), k=3, task="mt", seed=7)
    b = bench.select_anchors(_conditions(), k=3, task="mt", seed=7)
    assert a == b


def test_anchors_span_the_difficulty_range_without_taking_the_extremes():
    conds = _conditions().set_index("cond_id")
    picked = bench.select_anchors(_conditions(), k=3, task="mt", seed=7)
    ids = np.log2(conds["A"] / conds["W"] + 1.0)
    chosen = ids.loc[list(picked)]
    assert chosen.min() > ids.min()
    assert chosen.max() < ids.max()
    assert len(set(picked)) == 3


def test_anchors_are_never_drawn_from_fit_proxy_rows():
    conds = _conditions()
    proxy = conds.copy()
    proxy["cond_id"] = "P" + proxy["cond_id"]
    proxy["on_grid"] = False
    proxy["source"] = "fit_proxy:demo"
    picked = bench.select_anchors(pd.concat([conds, proxy], ignore_index=True),
                                  k=3, task="mt", seed=7)
    assert all(not c.startswith("P") for c in picked)


def test_anchors_skip_conditions_whose_measurement_is_missing():
    conds = _conditions()
    conds.loc[2:5, "MT_mean"] = np.nan
    picked = bench.select_anchors(conds, k=2, task="mt", seed=7)
    assert set(picked).isdisjoint({"C2", "C3", "C4", "C5"})


def test_error_task_anchors_require_an_error_rate_not_a_time():
    conds = _conditions()
    conds["MT_mean"] = np.nan
    picked = bench.select_anchors(conds, k=2, task="error", seed=7)
    assert len(picked) == 2


def test_too_few_eligible_conditions_is_a_clear_error():
    conds = _conditions(2)
    with pytest.raises(ValueError, match="eligible"):
        bench.select_anchors(conds, k=5, task="mt", seed=7)


def test_condition_subset_selects_published_offgrid_or_both():
    measured = _conditions()
    offgrid = measured.head(3).copy()
    offgrid["cond_id"] = ["OG00", "OG01", "OG02"]
    offgrid["on_grid"] = False
    assert len(bench.condition_subset(measured, offgrid, "published")) == 8
    assert len(bench.condition_subset(measured, offgrid, "offgrid")) == 3
    assert len(bench.condition_subset(measured, offgrid, "published+offgrid")) == 11
    with pytest.raises(ValueError, match="condition_set"):
        bench.condition_subset(measured, offgrid, "everything")


def test_expand_produces_one_spec_per_cell_of_the_matrix(tmp_path):
    manifest = tmp_path / "m.toml"
    manifest.write_text(
        """
[meta]
name = "unit"
protocol_version = 1

[[block]]
dataset = "demo"
task = "mt"
condition_set = "published"
models = ["claude-sonnet-4-6", "gpt-5"]
k = [0, 3]
paraphrases = ["A", "B"]
repeats = 3
temperature = 0.0
anchor_strategy = "span_id"
anchor_seed = 7
device_description = "a stylus on a graphics tablet"
"""
    )
    specs = bench.expand_manifest(manifest, available={"demo": (None, _conditions())})
    assert len(specs) == 2 * 2 * 2 * 3  # models x k x paraphrases x repeats


def test_expanded_specs_have_unique_run_ids(tmp_path):
    manifest = tmp_path / "m.toml"
    manifest.write_text(
        """
[meta]
name = "unit"
protocol_version = 1

[[block]]
dataset = "demo"
task = "mt"
condition_set = "published"
models = ["gpt-5"]
k = [0, 1, 3]
paraphrases = ["A"]
repeats = 3
temperature = 0.0
anchor_strategy = "span_id"
anchor_seed = 7
device_description = "a stylus"
"""
    )
    specs = bench.expand_manifest(manifest, available={"demo": (None, _conditions())})
    assert len({s.run_id for s in specs}) == len(specs)


def test_expanded_prompt_omits_the_anchor_conditions_from_what_it_asks_about(tmp_path):
    manifest = tmp_path / "m.toml"
    manifest.write_text(
        """
[meta]
name = "unit"
protocol_version = 1

[[block]]
dataset = "demo"
task = "mt"
condition_set = "published"
models = ["gpt-5"]
k = [3]
paraphrases = ["A"]
repeats = 1
temperature = 0.0
anchor_strategy = "span_id"
anchor_seed = 7
device_description = "a stylus"
"""
    )
    spec = bench.expand_manifest(manifest, available={"demo": (None, _conditions())})[0]
    # 8 conditions, 3 used as anchors, so 5 are asked about.
    assert "exactly 5 entries" in spec.prompt
    assert len(spec.anchor_cond_ids) == 3


def test_expand_skips_a_block_whose_dataset_is_unavailable(tmp_path):
    manifest = tmp_path / "m.toml"
    manifest.write_text(
        """
[meta]
name = "unit"
protocol_version = 1

[[block]]
dataset = "henze"
task = "error"
condition_set = "published"
models = ["gpt-5"]
k = [0]
paraphrases = ["A"]
repeats = 1
temperature = 0.0
anchor_strategy = "span_id"
anchor_seed = 7
device_description = "a thumb"
"""
    )
    specs = bench.expand_manifest(manifest, available={"demo": (None, _conditions())})
    assert specs == []


def test_expand_rejects_an_unknown_anchor_strategy(tmp_path):
    manifest = tmp_path / "m.toml"
    manifest.write_text(
        """
[meta]
name = "unit"
protocol_version = 1

[[block]]
dataset = "demo"
task = "mt"
condition_set = "published"
models = ["gpt-5"]
k = [1]
paraphrases = ["A"]
repeats = 1
temperature = 0.0
anchor_strategy = "random"
anchor_seed = 7
device_description = "a stylus"
"""
    )
    with pytest.raises(ValueError, match="anchor_strategy"):
        bench.expand_manifest(manifest, available={"demo": (None, _conditions())})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_bench_expand.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fittsbench.bench'`

- [ ] **Step 3: Write the implementation**

Create `fittsbench/bench.py`:

```python
"""Expand the experiment manifest into run specs, and execute them.

A run spec is meaningless without the code that resolves it, so expansion and
execution live together. This module writes to runs/ and nowhere else.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from fittsbench._types import CONDITION_COLS, RunSpec, validate
from fittsbench.models import id_shannon
from fittsbench.prompts import PROTOCOL_VERSION, render

ANCHOR_STRATEGIES = ("span_id",)
CONDITION_SETS = ("published", "offgrid", "published+offgrid")
TRUTH_COLUMN = {"mt": "MT_mean", "error": "err_rate"}


def select_anchors(
    conditions: pd.DataFrame, k: int, task: str, seed: int
) -> tuple[str, ...]:
    """Pick the k conditions shown to the model as measured examples.

    `span_id` takes the k conditions closest to the k+2 evenly spaced
    quantiles of the difficulty range, dropping the extremes so that the
    anchors bracket the interior rather than pinning the endpoints.

    Anchors come only from on-grid conditions with a real measured value:
    never from a fit proxy, whose value the model would be asked to
    rediscover from a line it was already shown. The seed breaks ties between
    equidistant candidates and is recorded in the run spec.
    """
    if k == 0:
        return ()
    conditions = validate(conditions, CONDITION_COLS, "conditions")
    column = TRUTH_COLUMN[task]
    eligible = conditions[
        conditions["on_grid"]
        & conditions[column].notna()
        & ~conditions["source"].str.startswith("fit_proxy:")
    ]
    if len(eligible) < k:
        raise ValueError(
            f"only {len(eligible)} eligible anchor conditions for k={k} on task {task!r}"
        )

    ids = id_shannon(eligible["A"], eligible["W"])
    targets = np.quantile(ids, np.linspace(0.0, 1.0, k + 2)[1:-1])

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(eligible))
    ids_shuffled = np.asarray(ids)[order]
    names = eligible["cond_id"].to_numpy()[order]

    picked: list[str] = []
    taken = set()
    for target in targets:
        distances = np.abs(ids_shuffled - target)
        for idx in np.argsort(distances, kind="stable"):
            if names[idx] not in taken:
                picked.append(str(names[idx]))
                taken.add(names[idx])
                break
    return tuple(picked)


def condition_subset(
    measured: pd.DataFrame, offgrid: pd.DataFrame | None, condition_set: str
) -> pd.DataFrame:
    """Assemble the conditions a block asks about."""
    if condition_set not in CONDITION_SETS:
        raise ValueError(
            f"unknown condition_set {condition_set!r}; expected one of {CONDITION_SETS}"
        )
    if condition_set == "published":
        return measured.reset_index(drop=True)
    if offgrid is None or offgrid.empty:
        raise ValueError(f"condition_set {condition_set!r} needs off-grid conditions")
    if condition_set == "offgrid":
        return offgrid.reset_index(drop=True)
    return pd.concat([measured, offgrid], ignore_index=True)


def expand_manifest(path: Path, available: dict[str, tuple]) -> list[RunSpec]:
    """Expand every block into one RunSpec per cell of its cross product.

    Blocks naming an unavailable dataset are skipped rather than failing the
    whole manifest, so an absent download costs its own rows and nothing else.
    """
    manifest = tomllib.loads(Path(path).read_text())
    protocol_version = int(manifest["meta"]["protocol_version"])

    specs: list[RunSpec] = []
    for block in manifest.get("block", []):
        dataset = block["dataset"]
        if dataset not in available:
            continue
        if block["anchor_strategy"] not in ANCHOR_STRATEGIES:
            raise ValueError(
                f"unknown anchor_strategy {block['anchor_strategy']!r}; "
                f"expected one of {ANCHOR_STRATEGIES}"
            )

        _, measured = available[dataset]
        offgrid = _offgrid_for(dataset, measured, block["task"], block["condition_set"])
        pool = condition_subset(measured, offgrid, block["condition_set"])

        for model in block["models"]:
            for k in block["k"]:
                anchors_ids = select_anchors(pool, k, block["task"], block["anchor_seed"])
                # Anchors are excluded from what the model is asked to predict.
                # Leaving them in would make k=5 measure transcription, not
                # calibration, and would invalidate RQ2.
                asked = pool[~pool["cond_id"].isin(anchors_ids)].reset_index(drop=True)
                anchors = pool[pool["cond_id"].isin(anchors_ids)].reset_index(drop=True)
                for paraphrase in block["paraphrases"]:
                    prompt = render(
                        task=block["task"],
                        conditions=asked,
                        anchors=anchors,
                        paraphrase=paraphrase,
                        device_description=block["device_description"],
                        units=str(pool["units"].iloc[0]),
                    )
                    for repeat in range(1, int(block["repeats"]) + 1):
                        specs.append(
                            RunSpec(
                                dataset=dataset,
                                task=block["task"],
                                condition_set=block["condition_set"],
                                model=model,
                                k=int(k),
                                paraphrase=paraphrase,
                                repeat=repeat,
                                temperature=float(block["temperature"]),
                                anchor_cond_ids=anchors_ids,
                                prompt=prompt,
                                protocol_version=protocol_version,
                            )
                        )
    return specs


def _offgrid_for(
    dataset: str, measured: pd.DataFrame, task: str, condition_set: str
) -> pd.DataFrame | None:
    if "offgrid" not in condition_set:
        return None
    from fittsbench.conditions import fill_fit_proxy, load_offgrid

    return fill_fit_proxy(load_offgrid(dataset), measured, task=task)
```

Note the deliberate deviation from `PROTOCOL_VERSION`: the manifest carries its own `protocol_version` so that a run record states the protocol it was produced under, independently of the code version that reads it later. Import `PROTOCOL_VERSION` is kept for Task 16's sanity check.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_bench_expand.py -v`
Expected: PASS, 14 tests.

- [ ] **Step 5: Write the real manifests**

Create `experiments/smoke.toml`, a tiny matrix for checking the pipeline end to end without spending much:

```toml
[meta]
name = "smoke"
protocol_version = 1

[[block]]
dataset = "mackenzie"
task = "mt"
condition_set = "published"
models = ["ollama:qwen3:8b"]
k = [0, 3]
paraphrases = ["A"]
repeats = 1
temperature = 0.0
anchor_strategy = "span_id"
anchor_seed = 7
device_description = "a stylus on a graphics tablet, seated, dominant hand"
```

Create `experiments/main.toml`, the pre-registered M5 matrix. **This file and its git hash are the pre-registration.** Commit it before running M5 and do not edit it afterwards:

```toml
[meta]
name = "main"
protocol_version = 1

[[block]]
dataset = "mackenzie"
task = "mt"
condition_set = "published+offgrid"
models = ["claude-sonnet-4-6", "gpt-5", "ollama:qwen3:8b"]
k = [0, 1, 3, 5]
paraphrases = ["A", "B"]
repeats = 3
temperature = 0.0
anchor_strategy = "span_id"
anchor_seed = 7
device_description = "a stylus on a graphics tablet, seated, dominant hand"

[[block]]
dataset = "mackenzie"
task = "error"
condition_set = "published+offgrid"
models = ["claude-sonnet-4-6", "gpt-5", "ollama:qwen3:8b"]
k = [0, 3]
paraphrases = ["A", "B"]
repeats = 3
temperature = 0.0
anchor_strategy = "span_id"
anchor_seed = 7
device_description = "a stylus on a graphics tablet, seated, dominant hand"

[[block]]
dataset = "pdd"
task = "mt"
condition_set = "published+offgrid"
models = ["claude-sonnet-4-6", "gpt-5", "ollama:qwen3:8b"]
k = [0, 1, 3, 5]
paraphrases = ["A", "B"]
repeats = 3
temperature = 0.0
anchor_strategy = "span_id"
anchor_seed = 7
device_description = "a mouse on a desktop display, seated, dominant hand"

[[block]]
dataset = "heldout"
task = "mt"
condition_set = "published+offgrid"
models = ["claude-sonnet-4-6", "gpt-5", "ollama:qwen3:8b"]
k = [0, 1, 3, 5]
paraphrases = ["A", "B"]
repeats = 3
temperature = 0.0
anchor_strategy = "span_id"
anchor_seed = 7
device_description = "a thumb on a phone held in one hand, standing"

[[block]]
dataset = "heldout"
task = "error"
condition_set = "published+offgrid"
models = ["claude-sonnet-4-6", "gpt-5", "ollama:qwen3:8b"]
k = [0, 3]
paraphrases = ["A", "B"]
repeats = 3
temperature = 0.0
anchor_strategy = "span_id"
anchor_seed = 7
device_description = "a thumb on a phone held in one hand, standing"
```

There is no `henze` block. Add one in the same shape when the dataset arrives.

- [ ] **Step 6: Commit**

```bash
git add fittsbench/bench.py experiments/ tests/test_bench_expand.py
git commit -m "feat: manifest expansion with anchor selection and anchor exclusion"
```

---

## Task 16: Run execution, response parsing, and failure records

**Files:**
- Modify: `fittsbench/bench.py`
- Create: `tests/test_bench_run.py`

**Interfaces:**
- Consumes: `RunSpec`, `RunRecord`, `Prediction`, `Usage` (Task 1); `Provider`, `get_provider` (Task 14).
- Produces: `parse_response(text, asked) -> tuple[tuple[Prediction, ...], str]`, `record_path(spec, root) -> Path`, `execute(specs, root, provider_factory=get_provider, overwrite=False, max_tokens=4096) -> list[Path]`, `REPAIR_SUFFIX: str`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_bench_run.py`:

```python
import json

import numpy as np
import pandas as pd
import pytest

from fittsbench import bench
from fittsbench._types import RunSpec
from fittsbench.llm import FakeProvider


def _asked() -> pd.DataFrame:
    return pd.DataFrame({"A": [16.0, 32.0], "W": [8.0, 8.0], "cond_id": ["C0", "C1"]})


def _spec(**overrides) -> RunSpec:
    base = dict(
        dataset="demo", task="mt", condition_set="published", model="fake",
        k=0, paraphrase="A", repeat=1, temperature=0.0, anchor_cond_ids=(),
        prompt="predict two conditions", protocol_version=1,
    )
    base.update(overrides)
    return RunSpec(**base)


GOOD = '{"predictions":[{"A":16,"W":8,"MT":300},{"A":32,"W":8,"MT":400}]}'


def test_parses_a_clean_response():
    preds, status = bench.parse_response(GOOD, _asked())
    assert status == "ok"
    assert [p.value for p in preds] == [300.0, 400.0]
    assert preds[0].A == 16.0


def test_strips_code_fences_the_model_added_anyway():
    fenced = "```json\n" + GOOD + "\n```"
    preds, status = bench.parse_response(fenced, _asked())
    assert status == "ok"
    assert len(preds) == 2


def test_ignores_prose_wrapped_around_the_json():
    chatty = "Sure! Here you go:\n" + GOOD + "\nHope that helps."
    preds, status = bench.parse_response(chatty, _asked())
    assert status == "ok"


def test_wrong_entry_count_is_a_parse_failure():
    short = '{"predictions":[{"A":16,"W":8,"MT":300}]}'
    preds, status = bench.parse_response(short, _asked())
    assert status == "failed"
    assert preds == ()


def test_conditions_out_of_order_is_a_parse_failure():
    swapped = '{"predictions":[{"A":32,"W":8,"MT":400},{"A":16,"W":8,"MT":300}]}'
    _, status = bench.parse_response(swapped, _asked())
    assert status == "failed"


def test_unparseable_text_is_a_parse_failure_not_an_exception():
    preds, status = bench.parse_response("I cannot predict that.", _asked())
    assert status == "failed"
    assert preds == ()


def test_error_task_reads_the_er_field_and_converts_percent_to_proportion():
    text = '{"predictions":[{"A":16,"W":8,"ER":4},{"A":32,"W":8,"ER":12.5}]}'
    preds, status = bench.parse_response(text, _asked(), task="error")
    assert status == "ok"
    assert [p.value for p in preds] == pytest.approx([0.04, 0.125])


def test_record_path_encodes_the_matrix_cell_and_the_run_id(tmp_path):
    spec = _spec(k=3, paraphrase="B", repeat=2, model="claude-sonnet-4-6")
    path = bench.record_path(spec, root=tmp_path)
    assert path.parent == tmp_path / "demo" / "claude-sonnet-4-6"
    assert path.name == f"mt-k3-pB-r2-{spec.run_id}.json"


def test_execute_writes_a_self_contained_record(tmp_path):
    spec = _spec()
    provider = FakeProvider(responses=[GOOD])
    paths = bench.execute([spec], root=tmp_path, provider_factory=lambda m: provider,
                          asked_lookup=lambda s: _asked())
    payload = json.loads(paths[0].read_text())
    assert payload["parse_status"] == "ok"
    assert payload["spec"]["prompt"] == "predict two conditions"
    assert payload["spec"]["repeat"] == 1
    assert payload["raw_text"] == GOOD
    assert payload["provider"] == "fake"
    assert len(payload["predictions"]) == 2
    assert payload["timestamp_utc"].endswith("Z")


def test_execute_retries_once_with_a_repair_instruction(tmp_path):
    provider = FakeProvider(responses=["not json at all", GOOD])
    paths = bench.execute([_spec()], root=tmp_path, provider_factory=lambda m: provider,
                          asked_lookup=lambda s: _asked())
    assert json.loads(paths[0].read_text())["parse_status"] == "ok"
    assert len(provider.calls) == 2
    assert bench.REPAIR_SUFFIX in provider.calls[1]


def test_a_second_parse_failure_is_still_written_as_a_record(tmp_path):
    provider = FakeProvider(responses=["nope", "still nope"])
    paths = bench.execute([_spec()], root=tmp_path, provider_factory=lambda m: provider,
                          asked_lookup=lambda s: _asked())
    payload = json.loads(paths[0].read_text())
    assert payload["parse_status"] == "failed"
    assert payload["raw_text"] == "still nope"
    assert payload["predictions"] == []


def test_a_provider_error_is_recorded_rather_than_crashing_the_matrix(tmp_path):
    provider = FakeProvider(responses=[RuntimeError("503"), RuntimeError("503")])
    paths = bench.execute([_spec()], root=tmp_path, provider_factory=lambda m: provider,
                          asked_lookup=lambda s: _asked())
    payload = json.loads(paths[0].read_text())
    assert payload["parse_status"] == "error"
    assert "503" in payload["note"]


def test_one_failing_spec_does_not_stop_the_others(tmp_path):
    specs = [_spec(repeat=1), _spec(repeat=2)]
    provider = FakeProvider(responses=[RuntimeError("x"), RuntimeError("x"), GOOD])
    paths = bench.execute(specs, root=tmp_path, provider_factory=lambda m: provider,
                          asked_lookup=lambda s: _asked())
    assert len(paths) == 2
    statuses = {json.loads(p.read_text())["parse_status"] for p in paths}
    assert statuses == {"error", "ok"}


def test_an_existing_record_is_skipped_because_runs_are_data(tmp_path):
    spec = _spec()
    first = FakeProvider(responses=[GOOD])
    bench.execute([spec], root=tmp_path, provider_factory=lambda m: first,
                  asked_lookup=lambda s: _asked())
    second = FakeProvider(responses=[])   # would raise if called
    bench.execute([spec], root=tmp_path, provider_factory=lambda m: second,
                  asked_lookup=lambda s: _asked())
    assert second.calls == []


def test_overwrite_is_explicit_and_replaces_the_record(tmp_path):
    spec = _spec()
    bench.execute([spec], root=tmp_path, provider_factory=lambda m: FakeProvider([GOOD]),
                  asked_lookup=lambda s: _asked())
    other = '{"predictions":[{"A":16,"W":8,"MT":111},{"A":32,"W":8,"MT":222}]}'
    paths = bench.execute([spec], root=tmp_path,
                          provider_factory=lambda m: FakeProvider([other]),
                          asked_lookup=lambda s: _asked(), overwrite=True)
    payload = json.loads(paths[0].read_text())
    assert payload["predictions"][0]["value"] == 111.0


def test_record_stores_which_conditions_were_scored(tmp_path):
    paths = bench.execute([_spec()], root=tmp_path,
                          provider_factory=lambda m: FakeProvider([GOOD]),
                          asked_lookup=lambda s: _asked())
    payload = json.loads(paths[0].read_text())
    assert payload["scored_cond_ids"] == ["C0", "C1"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_bench_run.py -v`
Expected: FAIL with `AttributeError: module 'fittsbench.bench' has no attribute 'parse_response'`

- [ ] **Step 3: Write the implementation**

Append to `fittsbench/bench.py`:

```python
import datetime as dt
import json
import re
from dataclasses import asdict
from typing import Callable

from fittsbench._types import Prediction, RunRecord, Usage
from fittsbench.llm import Provider, get_provider

RUNS_ROOT = Path(__file__).resolve().parents[1] / "runs"

REPAIR_SUFFIX = (
    "\n\nYour previous reply could not be parsed. Reply with JSON only: no prose, "
    "no code fences, no explanation, and exactly one entry per condition in the "
    "order given."
)

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*|\s*```\s*$")
_OBJECT = re.compile(r"\{.*\}", re.DOTALL)

_VALUE_FIELD = {"mt": "MT", "error": "ER"}
# The prompt asks for a percentage for the error task; internally error rate is
# always a proportion.
_VALUE_SCALE = {"mt": 1.0, "error": 0.01}


def parse_response(
    text: str, asked: pd.DataFrame, task: str = "mt"
) -> tuple[tuple[Prediction, ...], str]:
    """Parse a model reply into predictions.

    Strips code fences, pulls the outermost JSON object out of any surrounding
    prose, then checks that there is exactly one entry per asked condition, in
    the order they were asked. Returns ((), "failed") rather than raising: a
    failure is data, and PLAN.md section 6 promises a reported failure rate.
    """
    field = _VALUE_FIELD[task]
    scale = _VALUE_SCALE[task]
    stripped = _FENCE.sub("", text.strip())
    match = _OBJECT.search(stripped)
    if not match:
        return (), "failed"
    try:
        payload = json.loads(match.group(0))
        entries = payload["predictions"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return (), "failed"

    if not isinstance(entries, list) or len(entries) != len(asked):
        return (), "failed"

    preds: list[Prediction] = []
    for entry, (_, want) in zip(entries, asked.iterrows()):
        try:
            A, W, value = float(entry["A"]), float(entry["W"]), float(entry[field])
        except (KeyError, TypeError, ValueError):
            return (), "failed"
        if not (np.isclose(A, want["A"]) and np.isclose(W, want["W"])):
            return (), "failed"
        preds.append(Prediction(A=A, W=W, value=value * scale))
    return tuple(preds), "ok"


def record_path(spec: RunSpec, root: Path = RUNS_ROOT) -> Path:
    """runs/<dataset>/<model>/<task>-k<k>-p<paraphrase>-r<repeat>-<run_id>.json"""
    name = f"{spec.task}-k{spec.k}-p{spec.paraphrase}-r{spec.repeat}-{spec.run_id}.json"
    return Path(root) / spec.dataset / spec.model / name


def _write(record: RunRecord, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(record)
    payload["predictions"] = [asdict(p) for p in record.predictions]
    payload["spec"] = asdict(record.spec)
    payload["spec"]["run_id"] = record.spec.run_id
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return path


def execute(
    specs: list[RunSpec],
    root: Path = RUNS_ROOT,
    provider_factory: Callable[[str], Provider] = get_provider,
    asked_lookup: Callable[[RunSpec], pd.DataFrame] | None = None,
    overwrite: bool = False,
    max_tokens: int = 4096,
) -> list[Path]:
    """Run each spec and write one record per spec.

    Existing records are skipped, because runs/ is data rather than a cache.
    Overwriting requires `overwrite=True` and logs what it replaced. A parse
    failure gets one repair retry; a provider error gets one plain retry. Both
    end in a written record, so nothing silently disappears from the matrix.
    """
    written: list[Path] = []
    for spec in specs:
        path = record_path(spec, root)
        if path.exists() and not overwrite:
            continue
        if path.exists():
            print(f"overwriting {path}")

        asked = asked_lookup(spec) if asked_lookup else _asked_for(spec)
        provider = provider_factory(spec.model)

        raw, preds, status, note = "", (), "error", ""
        for attempt in (0, 1):
            prompt = spec.prompt + (REPAIR_SUFFIX if attempt else "")
            try:
                raw, usage = provider.complete(prompt, spec.temperature, max_tokens)
            except Exception as exc:  # provider errors are recorded, not raised
                note = f"{type(exc).__name__}: {exc}"
                usage = Usage(0, 0, 0.0)
                continue
            preds, status = parse_response(raw, asked, spec.task)
            if status == "ok":
                note = ""
                break
            note = "unparseable reply" if attempt else "unparseable reply, retrying"

        record = RunRecord(
            spec=spec,
            raw_text=raw,
            predictions=preds,
            parse_status=status,
            provider=provider.name,
            model_id=provider.model_id,
            usage=usage,
            timestamp_utc=dt.datetime.now(dt.timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z"),
            scored_cond_ids=tuple(asked["cond_id"]),
            note=note,
        )
        written.append(_write(record, path))
    return written


def _asked_for(spec: RunSpec) -> pd.DataFrame:
    """Rebuild the asked-about conditions for a spec, for real runs."""
    from fittsbench.loaders import load_dataset

    _, measured = load_dataset(spec.dataset)
    offgrid = _offgrid_for(spec.dataset, measured, spec.task, spec.condition_set)
    pool = condition_subset(measured, offgrid, spec.condition_set)
    return pool[~pool["cond_id"].isin(spec.anchor_cond_ids)].reset_index(drop=True)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_bench_run.py -v`
Expected: PASS, 16 tests.

- [ ] **Step 5: Verify the whole suite is still offline and green**

Run: `python -m pytest -v`
Expected: PASS. Confirm no test required a network connection or an API key.

- [ ] **Step 6: Commit**

```bash
git add fittsbench/bench.py tests/test_bench_run.py
git commit -m "feat: run execution, response parsing, failures recorded as data"
```

---

## Task 17: The predictions frame and the offline guarantee

**Files:**
- Create: `fittsbench/analysis.py`
- Create: `tests/test_analysis.py`, `tests/test_architecture.py`

**Interfaces:**
- Consumes: `survey` (Task 11); `condition_subset`, `_offgrid_for` (Task 15); `roundness` (Task 8); `fit_line`, `id_shannon` (Tasks 2, 3).
- Produces: `build_predictions(runs_root, available) -> pd.DataFrame`, `PREDICTIONS_COLS: list[str]`, `RESULTS: Path`.

Two columns are added beyond the list in spec section 6.1: `baseline_pred` (the k-anchor regression prediction for that run's own anchors) and `full_fit_pred` (the fit on every measured on-grid condition). Computing them here rather than inside each table means the per-run baseline rule from spec section 6.3 is applied in exactly one place.

- [ ] **Step 1: Write the failing architecture test**

Create `tests/test_architecture.py`:

```python
import importlib
import sys


def _import_closure(module_name: str) -> set[str]:
    for name in list(sys.modules):
        if name.startswith("fittsbench") or name in {"anthropic", "openai"}:
            del sys.modules[name]
    importlib.import_module(module_name)
    return set(sys.modules)


def test_analysis_never_reaches_the_provider_layer():
    """The offline guarantee, made structural.

    `make all` must regenerate every reported number on a machine with no API
    key and no spend. That holds only while the analysis layer cannot reach a
    provider. If this test fails, do not add a try/except: move whatever
    pulled llm.py in back into bench.py.
    """
    loaded = _import_closure("fittsbench.analysis")
    assert "fittsbench.llm" not in loaded
    assert "fittsbench.bench" not in loaded
    assert "anthropic" not in loaded
    assert "openai" not in loaded


def test_core_modules_do_not_import_the_data_or_experiment_layers():
    for core in ("fittsbench.models", "fittsbench.fit", "fittsbench.metrics"):
        loaded = _import_closure(core)
        assert "fittsbench.conditions" not in loaded, core
        assert "fittsbench.bench" not in loaded, core
        assert "fittsbench.llm" not in loaded, core


def test_data_layer_does_not_import_the_experiment_layer():
    loaded = _import_closure("fittsbench.conditions")
    assert "fittsbench.bench" not in loaded
    assert "fittsbench.llm" not in loaded
```

`analysis.py` therefore may not import `bench.py`. Task 15's `condition_subset` and `_offgrid_for` are needed by both, so **move them from `bench.py` into `conditions.py` in this task** and re-export from `bench.py` for compatibility. Update `tests/test_bench_expand.py` imports accordingly.

- [ ] **Step 2: Write the failing analysis test**

Create `tests/test_analysis.py`:

```python
import json

import numpy as np
import pandas as pd
import pytest

from fittsbench import analysis


def _conditions() -> pd.DataFrame:
    rows = []
    for i, (A, W) in enumerate([(16.0, 8.0), (32.0, 8.0), (64.0, 8.0), (128.0, 8.0)]):
        ids = float(np.log2(A / W + 1.0))
        rows.append(
            {
                "dataset": "demo", "cond_id": f"C{i}", "A": A, "W": W, "units": "mm",
                "device": "stylus", "on_grid": True, "MT_mean": 80.0 + 170.0 * ids,
                "MT_sd": np.nan, "err_rate": 0.04, "n_trials": 100, "We": np.nan,
                "sigma_x": np.nan, "sigma_y": np.nan, "source": "demo_table",
            }
        )
    return pd.DataFrame(rows).astype({"n_trials": "Int64"})


def _write_run(root, run_id, *, status="ok", preds=(300.0, 400.0, 500.0), k=0,
               anchors=(), scored=("C0", "C1", "C2"), model="fake"):
    payload = {
        "spec": {
            "dataset": "demo", "task": "mt", "condition_set": "published",
            "model": model, "k": k, "paraphrase": "A", "repeat": 1,
            "temperature": 0.0, "anchor_cond_ids": list(anchors),
            "prompt": "p", "protocol_version": 1, "run_id": run_id,
        },
        "raw_text": "x",
        "predictions": [
            {"A": a, "W": 8.0, "value": v}
            for a, v in zip([16.0, 32.0, 64.0, 128.0], preds)
        ],
        "parse_status": status,
        "provider": "fake", "model_id": "fake-0",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "latency_ms": 0.0},
        "timestamp_utc": "2026-10-01T00:00:00Z",
        "scored_cond_ids": list(scored),
        "note": "",
    }
    path = root / "demo" / model / f"mt-k{k}-pA-r1-{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def test_build_predictions_produces_one_row_per_scored_condition(tmp_path):
    _write_run(tmp_path, "aaa", preds=(300.0, 400.0, 500.0), scored=("C0", "C1", "C2"))
    frame = analysis.build_predictions(tmp_path, {"demo": (None, _conditions())})
    assert len(frame) == 3
    assert set(frame.columns) >= set(analysis.PREDICTIONS_COLS)
    assert frame["run_id"].nunique() == 1
    assert list(frame["cond_id"]) == ["C0", "C1", "C2"]


def test_predictions_carry_the_measured_truth_and_its_source(tmp_path):
    _write_run(tmp_path, "aaa", scored=("C0", "C1", "C2"))
    frame = analysis.build_predictions(tmp_path, {"demo": (None, _conditions())})
    truth = _conditions().set_index("cond_id")["MT_mean"]
    assert frame.set_index("cond_id")["truth"].to_dict() == pytest.approx(
        truth.loc[["C0", "C1", "C2"]].to_dict()
    )
    assert (frame["truth_source"] == "demo_table").all()


def test_roundness_is_computed_for_every_row(tmp_path):
    _write_run(tmp_path, "aaa", scored=("C0", "C1", "C2"))
    frame = analysis.build_predictions(tmp_path, {"demo": (None, _conditions())})
    assert frame["roundness"].between(0.0, 0.5).all()


def test_failed_runs_appear_with_a_missing_prediction_not_absent(tmp_path):
    _write_run(tmp_path, "bad", status="failed", scored=("C0", "C1", "C2"))
    frame = analysis.build_predictions(tmp_path, {"demo": (None, _conditions())})
    assert len(frame) == 3
    assert frame["pred"].isna().all()
    assert (frame["parse_status"] == "failed").all()


def test_anchor_rows_are_flagged_so_the_exclusion_can_be_rechecked(tmp_path):
    # A run that wrongly scored one of its own anchors must be detectable.
    _write_run(tmp_path, "leak", k=1, anchors=("C1",), scored=("C0", "C1", "C2"))
    frame = analysis.build_predictions(tmp_path, {"demo": (None, _conditions())})
    assert frame.set_index("cond_id").loc["C1", "is_anchor"]
    assert not frame.set_index("cond_id").loc["C0", "is_anchor"]


def test_baseline_uses_only_the_anchors_that_run_actually_saw(tmp_path):
    _write_run(tmp_path, "k2", k=2, anchors=("C0", "C3"), scored=("C1", "C2"))
    frame = analysis.build_predictions(tmp_path, {"demo": (None, _conditions())})
    conds = _conditions().set_index("cond_id")
    ids = np.log2(conds["A"] / conds["W"] + 1.0)
    from fittsbench.fit import fit_line
    line = fit_line(ids.loc[["C0", "C3"]], conds.loc[["C0", "C3"], "MT_mean"])
    expected = line.predict(ids.loc[["C1", "C2"]])
    assert frame["baseline_pred"].to_numpy() == pytest.approx(expected)


def test_zero_shot_runs_have_no_k_anchor_baseline(tmp_path):
    _write_run(tmp_path, "z", k=0, anchors=(), scored=("C0", "C1", "C2"))
    frame = analysis.build_predictions(tmp_path, {"demo": (None, _conditions())})
    assert frame["baseline_pred"].isna().all()
    assert frame["full_fit_pred"].notna().all()


def test_runs_from_an_unavailable_dataset_are_skipped_with_a_warning(tmp_path, capsys):
    _write_run(tmp_path, "orphan", scored=("C0", "C1", "C2"))
    frame = analysis.build_predictions(tmp_path, {})
    assert frame.empty
    assert "demo" in capsys.readouterr().out


def test_an_empty_runs_directory_gives_an_empty_frame_with_the_right_columns(tmp_path):
    frame = analysis.build_predictions(tmp_path, {"demo": (None, _conditions())})
    assert frame.empty
    assert set(frame.columns) >= set(analysis.PREDICTIONS_COLS)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `python -m pytest tests/test_analysis.py tests/test_architecture.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fittsbench.analysis'`

- [ ] **Step 4: Write the implementation**

Create `fittsbench/analysis.py`:

```python
"""Turn runs/ and data/ into results/.

Reads only. Writes only into results/. Never imports the provider layer, which
is what makes `make all` runnable with no API key; tests/test_architecture.py
enforces it.

Everything downstream derives from one tidy frame, results/predictions.csv, so
any number in the report resolves to a filter over that file and every row
names the run that produced it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fittsbench.conditions import condition_subset, offgrid_for
from fittsbench.fit import fit_line
from fittsbench.metrics import roundness
from fittsbench.models import id_shannon

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

PREDICTIONS_COLS = [
    "run_id", "dataset", "model", "task", "k", "paraphrase", "repeat",
    "cond_id", "A", "W", "units", "on_grid", "roundness",
    "truth", "truth_source", "pred", "baseline_pred", "full_fit_pred",
    "is_anchor", "parse_status",
]

TRUTH_COLUMN = {"mt": "MT_mean", "error": "err_rate"}


def build_predictions(runs_root: Path = RUNS, available: dict | None = None) -> pd.DataFrame:
    """Walk runs/, join each prediction to its condition, and return the tidy frame.

    Failed and errored runs contribute rows with a missing prediction rather
    than no rows at all, so the failure-rate table counts what the matrix
    actually attempted.
    """
    if available is None:
        from fittsbench.loaders import survey

        available, _ = survey()

    rows: list[dict] = []
    pools: dict[tuple[str, str, str], pd.DataFrame] = {}

    for path in sorted(Path(runs_root).rglob("*.json")):
        payload = json.loads(path.read_text())
        spec = payload["spec"]
        dataset, task = spec["dataset"], spec["task"]
        if dataset not in available:
            print(f"skipping {path.name}: dataset {dataset!r} is unavailable")
            continue

        key = (dataset, task, spec["condition_set"])
        if key not in pools:
            _, measured = available[dataset]
            offgrid = offgrid_for(dataset, measured, task, spec["condition_set"])
            pools[key] = condition_subset(measured, offgrid, spec["condition_set"])
        pool = pools[key].set_index("cond_id")

        truth_col = TRUTH_COLUMN[task]
        scored = [c for c in payload["scored_cond_ids"] if c in pool.index]
        preds = payload["predictions"]
        pred_values = (
            [p["value"] for p in preds]
            if payload["parse_status"] == "ok" and len(preds) == len(scored)
            else [np.nan] * len(scored)
        )

        anchors = list(spec["anchor_cond_ids"])
        baseline = _anchor_baseline(pool, anchors, truth_col, scored)
        full_fit = _full_fit(pool, truth_col, scored)

        for cond_id, value, base, full in zip(scored, pred_values, baseline, full_fit):
            row = pool.loc[cond_id]
            rows.append(
                {
                    "run_id": spec["run_id"],
                    "dataset": dataset,
                    "model": spec["model"],
                    "task": task,
                    "k": spec["k"],
                    "paraphrase": spec["paraphrase"],
                    "repeat": spec["repeat"],
                    "cond_id": cond_id,
                    "A": float(row["A"]),
                    "W": float(row["W"]),
                    "units": row["units"],
                    "on_grid": bool(row["on_grid"]),
                    "roundness": float(roundness(row["A"], row["W"])),
                    "truth": float(row[truth_col]),
                    "truth_source": row["source"],
                    "pred": value,
                    "baseline_pred": base,
                    "full_fit_pred": full,
                    "is_anchor": cond_id in anchors,
                    "parse_status": payload["parse_status"],
                }
            )

    frame = pd.DataFrame(rows, columns=PREDICTIONS_COLS)
    return frame


def _anchor_baseline(pool, anchors, truth_col, scored) -> list[float]:
    """The k-anchor regression, fitted on exactly the anchors that run saw.

    Spec section 6.3: a baseline fitted on different or more data would not
    answer RQ2's question. Zero-shot runs have no anchors and so no baseline.
    """
    usable = [a for a in anchors if a in pool.index and pd.notna(pool.loc[a, truth_col])]
    if len(usable) < 2:
        return [np.nan] * len(scored)
    ids = id_shannon(pool.loc[usable, "A"], pool.loc[usable, "W"])
    line = fit_line(ids, pool.loc[usable, truth_col])
    return list(line.predict(id_shannon(pool.loc[scored, "A"], pool.loc[scored, "W"])))


def _full_fit(pool, truth_col, scored) -> list[float]:
    """The upper-bracket baseline: a fit on every measured on-grid condition."""
    measured = pool[pool["on_grid"] & pool[truth_col].notna()]
    if len(measured) < 2:
        return [np.nan] * len(scored)
    line = fit_line(id_shannon(measured["A"], measured["W"]), measured[truth_col])
    return list(line.predict(id_shannon(pool.loc[scored, "A"], pool.loc[scored, "W"])))
```

Also move `condition_subset` and `_offgrid_for` out of `bench.py` into `conditions.py`, renaming the latter to `offgrid_for` (it is now public), and in `bench.py` replace their definitions with:

```python
from fittsbench.conditions import condition_subset, offgrid_for
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_analysis.py tests/test_architecture.py tests/test_bench_expand.py -v`
Expected: PASS, 26 tests.

- [ ] **Step 6: Commit**

```bash
git add fittsbench/analysis.py fittsbench/conditions.py fittsbench/bench.py tests/test_analysis.py tests/test_architecture.py tests/test_bench_expand.py
git commit -m "feat: tidy predictions frame and structural offline guarantee"
```

---

## Task 18: Tables, figures, and provenance sidecars

**Files:**
- Modify: `fittsbench/analysis.py`
- Modify: `tests/test_analysis.py`

**Interfaces:**
- Consumes: everything in `metrics.py` (Tasks 7, 8), `build_predictions` (Task 17).
- Produces: `write_table(name, frame, run_ids, n_skipped) -> Path`, `table1_fits`, `table2_llm_vs_parametric`, `table3_ongrid_offgrid`, `table4_kshot`, `table5_error`, `table6_heldout`, `table7_failures`, `figure1_mt_vs_id`, `figure2_error_vs_width`, `figure3_kshot_curve`, `figure4_signed_error`, `main()`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_analysis.py`:

```python
def test_scoring_frame_drops_anchors_and_failed_runs(tmp_path):
    _write_run(tmp_path, "leak", k=1, anchors=("C1",), scored=("C0", "C1", "C2"))
    _write_run(tmp_path, "bad", status="failed", scored=("C0", "C1", "C2"), model="other")
    frame = analysis.build_predictions(tmp_path, {"demo": (None, _conditions())})
    scored = analysis.scoring_rows(frame)
    assert not scored["is_anchor"].any()
    assert (scored["parse_status"] == "ok").all()
    assert len(scored) == 2


def test_table2_suppresses_the_parametric_column_for_proxy_truth(tmp_path):
    conds = _conditions()
    conds.loc[1, "source"] = "fit_proxy:demo"
    conds.loc[1, "on_grid"] = False
    _write_run(tmp_path, "aaa", scored=("C0", "C1", "C2"))
    frame = analysis.build_predictions(tmp_path, {"demo": (None, conds)})
    table = analysis.table2_llm_vs_parametric(frame)
    proxy_rows = table[table["proxy_truth"]]
    assert proxy_rows["parametric_mae"].isna().all(), (
        "the parametric error is zero by construction on proxy truth; printing "
        "it would mislead"
    )
    assert proxy_rows["llm_mae"].notna().all()


def test_table3_reports_the_ongrid_offgrid_contrast_and_roundness(tmp_path):
    conds = _conditions()
    conds.loc[2:3, "on_grid"] = False
    conds.loc[2:3, "source"] = "fit_proxy:demo"
    _write_run(tmp_path, "aaa", preds=(300.0, 400.0, 900.0, 950.0),
               scored=("C0", "C1", "C2", "C3"))
    frame = analysis.build_predictions(tmp_path, {"demo": (None, conds)})
    table = analysis.table3_ongrid_offgrid(frame)
    assert set(table.columns) >= {"dataset", "model", "on_grid_mae", "off_grid_mae",
                                  "ratio", "roundness_rho", "n_on", "n_off"}
    assert table["off_grid_mae"].iloc[0] > table["on_grid_mae"].iloc[0]


def test_table7_counts_failures_per_model(tmp_path):
    _write_run(tmp_path, "ok1", scored=("C0", "C1", "C2"))
    _write_run(tmp_path, "bad1", status="failed", scored=("C0", "C1", "C2"), model="other")
    frame = analysis.build_predictions(tmp_path, {"demo": (None, _conditions())})
    table = analysis.table7_failures(frame)
    assert set(table.columns) >= {"model", "n_runs", "n_failed", "failure_rate"}
    assert table.set_index("model").loc["other", "failure_rate"] == pytest.approx(1.0)
    assert table.set_index("model").loc["fake", "failure_rate"] == pytest.approx(0.0)


def test_write_table_emits_csv_tex_and_a_provenance_sidecar(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "RESULTS", tmp_path)
    frame = pd.DataFrame({"model": ["fake"], "mae": [12.5]})
    path = analysis.write_table("table9", frame, run_ids=["aaa", "bbb"], n_skipped=3)
    assert path.exists()
    assert (tmp_path / "table9.tex").exists()
    meta = json.loads((tmp_path / "table9.meta.json").read_text())
    assert meta["run_ids"] == ["aaa", "bbb"]
    assert meta["n_skipped"] == 3
    assert meta["n_rows"] == 1
    assert "git_sha" in meta


def test_figures_write_both_pdf_and_png(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "RESULTS", tmp_path)
    _write_run(tmp_path / "runs", "aaa", scored=("C0", "C1", "C2"))
    frame = analysis.build_predictions(tmp_path / "runs", {"demo": (None, _conditions())})
    analysis.figure1_mt_vs_id(frame)
    assert (tmp_path / "figure1_mt_vs_id.pdf").exists()
    assert (tmp_path / "figure1_mt_vs_id.png").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_analysis.py -k "table or figure or scoring" -v`
Expected: FAIL with `AttributeError: module 'fittsbench.analysis' has no attribute 'scoring_rows'`

- [ ] **Step 3: Write the implementation**

Append to `fittsbench/analysis.py`:

```python
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fittsbench import metrics  # noqa: E402


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def write_table(name: str, frame: pd.DataFrame, run_ids, n_skipped: int) -> Path:
    """Write one table as csv and tex, with a provenance sidecar.

    The sidecar is the mechanism behind the README promise that every number
    in the report points to a results/ file and a runs/ folder.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS / f"{name}.csv"
    frame.to_csv(csv_path, index=False)
    (RESULTS / f"{name}.tex").write_text(frame.to_latex(index=False, float_format="%.1f"))
    (RESULTS / f"{name}.meta.json").write_text(
        json.dumps(
            {
                "table": name,
                "run_ids": sorted(set(map(str, run_ids))),
                "n_rows": int(len(frame)),
                "n_skipped": int(n_skipped),
                "git_sha": _git_sha(),
            },
            indent=2,
        )
    )
    return csv_path


def _save_figure(fig, name: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(RESULTS / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def scoring_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows every metric is computed over.

    Spec section 6.4: anchors are excluded because their answers were printed
    in the prompt, and failed or errored runs are excluded because they have no
    prediction. Both exclusions are counted, never silent.
    """
    return frame[(~frame["is_anchor"]) & (frame["parse_status"] == "ok")].copy()


def table1_fits(available: dict) -> pd.DataFrame:
    """Fitted parametric baselines per dataset. Written by `make models`."""
    rows = []
    for dataset, (_, conds) in sorted(available.items()):
        usable = conds[conds["MT_mean"].notna()]
        if len(usable) < 3:
            continue
        ids = id_shannon(usable["A"], usable["W"])
        f = fit_line(ids, usable["MT_mean"])
        rows.append(
            {
                "dataset": dataset,
                "device": usable["device"].iloc[0],
                "n_conditions": len(usable),
                "a_ms": f.a,
                "b_ms_per_bit": f.b,
                "r": f.r,
                "throughput_bps": f.throughput_bps,
                "loo_cv_mae_ms": __import__(
                    "fittsbench.fit", fromlist=["loo_cv_mae"]
                ).loo_cv_mae(ids, usable["MT_mean"]),
            }
        )
    return pd.DataFrame(rows)


def _grouped(frame: pd.DataFrame, keys: list[str]):
    for values, sub in frame.groupby(keys, dropna=False):
        yield (values if isinstance(values, tuple) else (values,)), sub


def table2_llm_vs_parametric(frame: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, model, and mode: LLM error against the baselines.

    `parametric_mae` is left missing wherever truth is a fit proxy, because
    the parametric model is correct there by construction (spec decision D4).
    """
    rows = []
    scored = scoring_rows(frame)
    keys = ["dataset", "model", "task", "k", "paraphrase"]
    for (dataset, model, task, k, para), sub in _grouped(scored, keys):
        proxy = sub["truth_source"].str.startswith("fit_proxy:").all()
        ids = id_shannon(sub["A"], sub["W"])
        rows.append(
            {
                "dataset": dataset, "model": model, "task": task, "k": k,
                "paraphrase": para, "n": len(sub), "proxy_truth": bool(proxy),
                "llm_mae": metrics.mae(sub["truth"], sub["pred"]),
                "llm_rmse": metrics.rmse(sub["truth"], sub["pred"]),
                "llm_rho": metrics.spearman(sub["truth"], sub["pred"]),
                "r_id": metrics.pearson_id(ids, sub["pred"]),
                "recalibrated_mae": metrics.recalibrated_mae(sub["truth"], sub["pred"]),
                "implied_a": metrics.implied_line(ids, sub["pred"]).a,
                "implied_b": metrics.implied_line(ids, sub["pred"]).b,
                "implied_throughput_bps": metrics.implied_line(ids, sub["pred"]).throughput_bps,
                "baseline_mae": (
                    metrics.mae(sub["truth"], sub["baseline_pred"])
                    if sub["baseline_pred"].notna().any() else np.nan
                ),
                "parametric_mae": (
                    np.nan if proxy else metrics.mae(sub["truth"], sub["full_fit_pred"])
                ),
                "n_skipped": metrics.n_skipped(sub["truth"], sub["pred"]),
            }
        )
    return pd.DataFrame(rows)


def table3_ongrid_offgrid(frame: pd.DataFrame) -> pd.DataFrame:
    """RQ3. LLM on-grid error against LLM off-grid error, plus roundness.

    Deliberately not an LLM-versus-parametric comparison: see spec D4.
    """
    rows = []
    scored = scoring_rows(frame)
    for (dataset, model, task), sub in _grouped(scored, ["dataset", "model", "task"]):
        on = sub[sub["on_grid"]]
        off = sub[~sub["on_grid"]]
        if on.empty or off.empty:
            continue
        on_mae = metrics.mae(on["truth"], on["pred"])
        off_mae = metrics.mae(off["truth"], off["pred"])
        abs_err = (sub["pred"] - sub["truth"]).abs()
        rows.append(
            {
                "dataset": dataset, "model": model, "task": task,
                "n_on": len(on), "n_off": len(off),
                "on_grid_mae": on_mae, "off_grid_mae": off_mae,
                "ratio": off_mae / on_mae if on_mae else np.nan,
                "roundness_rho": metrics.roundness_corr(sub["roundness"], abs_err),
            }
        )
    return pd.DataFrame(rows)


def table4_kshot(frame: pd.DataFrame) -> pd.DataFrame:
    """RQ2. The k-shot curve against the k-anchor regression baseline."""
    rows = []
    scored = scoring_rows(frame)
    for (dataset, model, k), sub in _grouped(scored, ["dataset", "model", "k"]):
        if (sub["task"] != "mt").any():
            sub = sub[sub["task"] == "mt"]
            if sub.empty:
                continue
        llm = metrics.mae(sub["truth"], sub["pred"])
        base = (
            metrics.mae(sub["truth"], sub["baseline_pred"])
            if sub["baseline_pred"].notna().any() else np.nan
        )
        rows.append(
            {
                "dataset": dataset, "model": model, "k": k, "n": len(sub),
                "llm_mae": llm, "k_anchor_mae": base,
                "gap_ms": llm - base,
                # PLAN.md RQ2: within 10 ms counts as matched, below counts as beats.
                "verdict": (
                    "n/a" if np.isnan(base)
                    else "beats" if llm < base - 10.0
                    else "matched" if llm <= base + 10.0
                    else "worse"
                ),
            }
        )
    return pd.DataFrame(rows)


def table5_error(frame: pd.DataFrame) -> pd.DataFrame:
    """RQ4. Error-rate prediction, reported as percentages."""
    scored = scoring_rows(frame)
    scored = scored[scored["task"] == "error"]
    rows = []
    for (dataset, model, k), sub in _grouped(scored, ["dataset", "model", "k"]):
        rows.append(
            {
                "dataset": dataset, "model": model, "k": k, "n": len(sub),
                # Stored as proportions, printed as percentages.
                "llm_mae_pct": metrics.mae(sub["truth"], sub["pred"]) * 100.0,
                "llm_rho": metrics.spearman(sub["truth"], sub["pred"]),
                "parametric_mae_pct": (
                    np.nan
                    if sub["truth_source"].str.startswith("fit_proxy:").all()
                    else metrics.mae(sub["truth"], sub["full_fit_pred"]) * 100.0
                ),
            }
        )
    return pd.DataFrame(rows)


def table6_heldout(frame: pd.DataFrame) -> pd.DataFrame:
    """RQ5. The held-out device only, where off-grid truth is really measured."""
    return table2_llm_vs_parametric(frame[frame["dataset"] == "heldout"])


def table7_failures(frame: pd.DataFrame) -> pd.DataFrame:
    """The reported failure rate promised by PLAN.md section 6.

    Computed over runs, not rows, and taken from what runs/ actually contains.
    """
    per_run = frame.groupby(["model", "run_id"], as_index=False)["parse_status"].first()
    rows = []
    for model, sub in per_run.groupby("model"):
        failed = int((sub["parse_status"] != "ok").sum())
        rows.append(
            {
                "model": model,
                "n_runs": len(sub),
                "n_failed": failed,
                "failure_rate": failed / len(sub),
            }
        )
    return pd.DataFrame(rows)


def figure1_mt_vs_id(frame: pd.DataFrame) -> None:
    scored = scoring_rows(frame)
    scored = scored[scored["task"] == "mt"]
    fig, ax = plt.subplots()
    ids = id_shannon(scored["A"], scored["W"])
    ax.scatter(ids, scored["truth"], label="measured", marker="o")
    for model, sub in scored.groupby("model"):
        ax.scatter(id_shannon(sub["A"], sub["W"]), sub["pred"], label=model, marker="x")
    ax.set_xlabel("index of difficulty (bits, Shannon)")
    ax.set_ylabel("movement time (ms)")
    ax.legend()
    _save_figure(fig, "figure1_mt_vs_id")


def figure2_error_vs_width(frame: pd.DataFrame) -> None:
    scored = scoring_rows(frame)
    scored = scored[scored["task"] == "error"]
    fig, ax = plt.subplots()
    ax.scatter(scored["W"], scored["truth"] * 100.0, label="measured", marker="o")
    for model, sub in scored.groupby("model"):
        ax.scatter(sub["W"], sub["pred"] * 100.0, label=model, marker="x")
    ax.set_xlabel("target width")
    ax.set_ylabel("error rate (percent)")
    ax.legend()
    _save_figure(fig, "figure2_error_vs_width")


def figure3_kshot_curve(frame: pd.DataFrame) -> None:
    table = table4_kshot(frame)
    fig, ax = plt.subplots()
    for (dataset, model), sub in table.groupby(["dataset", "model"]):
        sub = sub.sort_values("k")
        ax.plot(sub["k"], sub["llm_mae"], marker="o", label=f"{model} on {dataset}")
        ax.plot(sub["k"], sub["k_anchor_mae"], marker="s", linestyle="--",
                label=f"{model} on {dataset}, k-anchor baseline")
    ax.set_xlabel("number of measured anchors shown (k)")
    ax.set_ylabel("MAE (ms)")
    ax.legend(fontsize="small")
    _save_figure(fig, "figure3_kshot_curve")


def figure4_signed_error(frame: pd.DataFrame) -> None:
    scored = scoring_rows(frame)
    scored = scored[scored["task"] == "mt"]
    fig, ax = plt.subplots()
    for model, sub in scored.groupby("model"):
        table, _ = metrics.calibration_bins(
            id_shannon(sub["A"], sub["W"]), sub["truth"], sub["pred"], n_bins=4
        )
        ax.plot(table["bin"], table["mean_signed_error"], marker="o", label=model)
    ax.axhline(0.0, linewidth=0.8)
    ax.set_xlabel("index of difficulty quartile")
    ax.set_ylabel("mean signed error (ms)")
    ax.legend()
    _save_figure(fig, "figure4_signed_error")


def main() -> int:
    """`make figures`: rebuild predictions.csv, then every table and figure."""
    from fittsbench.loaders import survey

    available, unavailable = survey()
    for name, reason in sorted(unavailable.items()):
        print(f"unavailable: {reason}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = build_predictions(RUNS, available)
    frame.to_csv(RESULTS / "predictions.csv", index=False)
    print(f"predictions.csv: {len(frame)} rows from {frame['run_id'].nunique()} runs")

    run_ids = frame["run_id"].unique()
    skipped = int(frame["is_anchor"].sum() + (frame["parse_status"] != "ok").sum())

    write_table("table1_fits", table1_fits(available), run_ids=[], n_skipped=0)
    for name, table in [
        ("table2_llm_vs_parametric", table2_llm_vs_parametric(frame)),
        ("table3_ongrid_offgrid", table3_ongrid_offgrid(frame)),
        ("table4_kshot", table4_kshot(frame)),
        ("table5_error", table5_error(frame)),
        ("table6_heldout", table6_heldout(frame)),
        ("table7_failures", table7_failures(frame)),
    ]:
        write_table(name, table, run_ids=run_ids, n_skipped=skipped)

    if not frame.empty:
        figure1_mt_vs_id(frame)
        figure2_error_vs_width(frame)
        figure3_kshot_curve(frame)
        figure4_signed_error(frame)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_analysis.py -v`
Expected: PASS, 15 tests.

- [ ] **Step 5: Commit**

```bash
git add fittsbench/analysis.py tests/test_analysis.py
git commit -m "feat: tables, figures, and provenance sidecars"
```

---

## Task 19: Makefile, entry points, and README

**Files:**
- Create: `Makefile`, `scripts/fetch_data.py`, `scripts/run_bench.py`, `README.md`
- Create: `tests/test_makefile.py`

**Interfaces:**
- Consumes: `survey` (Task 11), `expand_manifest`, `execute` (Tasks 15, 16), `analysis.main` (Task 18).
- Produces: the five build targets.

- [ ] **Step 1: Write the failing test**

Create `tests/test_makefile.py`:

```python
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAKEFILE = ROOT / "Makefile"


def test_every_documented_target_exists():
    text = MAKEFILE.read_text()
    for target in ("data", "models", "llm", "figures", "all", "test", "clean"):
        assert re.search(rf"^{target}:", text, re.MULTILINE), target


def test_all_does_not_depend_on_the_llm_target():
    """`make all` must be runnable with no API key and no spend."""
    line = next(l for l in MAKEFILE.read_text().splitlines() if l.startswith("all:"))
    assert "llm" not in line


def test_clean_never_touches_runs_or_data():
    text = MAKEFILE.read_text()
    body = text.split("clean:", 1)[1].split("\n\n", 1)[0]
    assert "runs" not in body, "runs/ is data; clean must not be able to delete it"
    assert "data" not in body, "data/ is raw input; clean must not be able to delete it"
    assert "results" in body
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_makefile.py -v`
Expected: FAIL with `FileNotFoundError` for the Makefile.

- [ ] **Step 3: Write the entry-point scripts**

Create `scripts/fetch_data.py`:

```python
"""`make data`: fetch what can be fetched and report what cannot.

Never fails on an absent dataset. An absence is reported with its reason so
that the fallback in PLAN.md section 6 happens automatically.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fittsbench.loaders import survey

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_pdd.py")], check=False)
    available, unavailable = survey()
    print("\ndatasets available:")
    for name, (trials, conds) in sorted(available.items()):
        n_trials = "no trials" if trials is None else f"{len(trials)} trials"
        print(f"  {name}: {len(conds)} conditions, {n_trials}")
    print("\ndatasets unavailable:")
    for name, reason in sorted(unavailable.items()):
        print(f"  {reason}")
    if not available:
        print("\nno datasets available at all")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Create `scripts/run_bench.py`:

```python
"""`make llm`: the only script that spends money.

Expands a manifest and executes every cell that does not already have a record
in runs/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fittsbench.bench import RUNS_ROOT, execute, expand_manifest
from fittsbench.loaders import survey

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path, nargs="?",
                        default=ROOT / "experiments" / "main.toml")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing records; runs/ is data, so this is loud")
    parser.add_argument("--dry-run", action="store_true",
                        help="expand the matrix and report its size without calling anyone")
    args = parser.parse_args()

    available, unavailable = survey()
    for reason in sorted(unavailable.values()):
        print(f"skipping: {reason}")

    specs = expand_manifest(args.manifest, available)
    print(f"{args.manifest.name}: {len(specs)} specs expanded")
    if args.dry_run:
        for spec in specs:
            print(f"  {spec.dataset} {spec.task} {spec.model} k={spec.k} "
                  f"p{spec.paraphrase} r{spec.repeat} {spec.run_id}")
        return 0

    # execute() skips specs that already have a record, so this is resumable.
    written = execute(specs, overwrite=args.overwrite)
    print(f"wrote {len(written)} new records to {RUNS_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

`--dry-run` is worth running before every paid invocation: it prints the size of the matrix and every cell's run id without calling a provider, so an accidental 10x expansion is caught before it is billed.

- [ ] **Step 4: Write the Makefile**

Create `Makefile`:

```make
PY ?= python3

.PHONY: data models llm figures all test clean

# The only target that reaches the network for datasets.
data:
	$(PY) scripts/fetch_data.py

# Parametric baselines. Reads data/, writes results/table1_*.
models:
	$(PY) -c "from fittsbench.analysis import table1_fits, write_table; \
	from fittsbench.loaders import survey; a, u = survey(); \
	[print('unavailable:', r) for r in sorted(u.values())]; \
	write_table('table1_fits', table1_fits(a), run_ids=[], n_skipped=0)"

# The only target that calls a model provider. Requires API keys. Costs money.
# Deliberately NOT a dependency of `all`.
llm:
	$(PY) scripts/run_bench.py experiments/main.toml

# Rebuilds predictions.csv and every table and figure from data/ and runs/.
figures:
	$(PY) -m fittsbench.analysis

# Regenerates every reported number. Offline: no API key, no spend.
all: models figures

test:
	$(PY) -m pytest -q

# Removes generated output only. runs/ is data and data/ is raw input, so
# neither is reachable from the build.
clean:
	rm -rf results/
```

- [ ] **Step 5: Run tests and the build**

```bash
python -m pytest tests/test_makefile.py -v
make test
make all
```

Expected: the Makefile tests pass, the suite passes, and `make all` completes with `results/table1_fits.csv` present. With no runs yet, `predictions.csv` is empty and the figures are skipped, which is correct.

- [ ] **Step 6: Write the README**

Create `README.md`:

```markdown
# FittsBench

Do large language models predict the motor-level quantities that HCI has
modelled for seventy years? FittsBench asks them for pointing movement time
and tap error rate, and scores the answers against the parametric models on
published data, on off-grid conditions that appear in no paper, and on
held-out taps from a phone.

## Running it

    pip install -e ".[dev]"
    make data      # fetch datasets; reports what is missing and why
    make all       # regenerate every table and figure. No API key needed.
    make test      # the whole suite, offline

`make all` never calls a model provider. Every number in the report is
regenerated from `data/` and `runs/`, both of which are committed. Running the
benchmark itself is a separate, explicit, paid step:

    export ANTHROPIC_API_KEY=...
    export OPENAI_API_KEY=...
    make llm

## Where the numbers come from

- `data/` holds raw inputs. `data/README.md` records the source, date,
  licence, and row count of each one.
- `runs/` holds one JSON record per model call: the exact prompt, the raw
  reply, the parsed predictions, and token counts. Append only. Never edited
  by hand.
- `results/predictions.csv` is the single tidy frame every table and figure is
  built from. One row per predicted condition per run.
- `results/tableN.meta.json` names the runs that produced each table, the row
  count, the number of rows skipped for missing values, and the git SHA at
  generation time.

So any number in the report can be traced: table, then sidecar, then run id,
then the file in `runs/` holding the prompt that produced it.

## Datasets

MacKenzie (1992) stylus, typed in from Table 1. The Pointing Dynamics Dataset,
fetched by `make data`. Held-out taps collected on an iPhone. The Henze (2011)
touch dataset has not been obtained; it is registered as unavailable so its
absence is reported rather than silent, and the error-rate analysis runs on
MacKenzie and the held-out device only.

## Pre-registration

`experiments/main.toml` declares the full run matrix and `fittsbench/prompts.py`
holds the templates. Both were committed before the M5 runs, so their git
history is the pre-registration. `tests/test_prompts.py` compares every
rendered prompt against a committed snapshot, so a later edit to the protocol
fails loudly instead of quietly invalidating the matrix.
```

- [ ] **Step 7: Commit**

```bash
git add Makefile scripts/ README.md tests/test_makefile.py
git commit -m "feat: build targets, entry points, and README"
```

---

## Self-Review

**Spec coverage.** Every section of the spec maps to a task:

| Spec section | Task |
| --- | --- |
| D1 loader contract | 4, 9, 11, 12 |
| D2 offline `make all` | 17 (architecture test), 19 (Makefile) |
| D3 TOML manifest, hashed run ids | 1 (`RunSpec.run_id`), 15 |
| D4 off-grid fit proxy | 10, 18 (`table3`, proxy suppression) |
| D5 no pilot reproduction | absent by construction; fixtures are synthetic in 11, 14 |
| 3.1 dependency rule | 17 |
| 3.2 stage permissions | 19 |
| 4.1 schemas, 4.2 conventions | 1, 4, 9 |
| 4.3 loader contract, 4.4 off-grid | 9, 10 |
| 5.1 manifest, 5.2 anchors | 15 |
| 5.3 run identity, 5.4 providers | 1, 14, 16 |
| 5.5 failures as data, 5.6 idempotence | 16 |
| 6.1 predictions.csv | 17 |
| 6.2 metrics, 6.3 per-run baselines | 7, 8, 17 |
| 6.4 three reporting rules, 6.5 outputs | 18 |
| 7.1 test layers | every task |
| 7.2 failure handling by layer | 4 (loud), 11 (absent), 16 (recorded), 18 (skipped) |
| 7.3 Makefile | 19 |

Three gaps found and closed while reviewing:

1. `roundness` was specified under `conditions.py` but is needed by `metrics.py`, which the data layer must not depend on in reverse. Moved to `metrics.py` in Task 8, noted there.
2. `condition_subset` and `offgrid_for` were written into `bench.py` in Task 15 but are needed by `analysis.py`, which must not import `bench`. Task 17 moves them into `conditions.py`; the architecture test is what catches this.
3. The spec's `predictions.csv` column list has no baseline column, so the per-run baseline rule of section 6.3 would have been recomputed in each table. Added `baseline_pred` and `full_fit_pred` in Task 17.

**Placeholder scan.** No "TBD" or "implement later". Three tasks require values transcribed from papers rather than invented: Task 4 (MacKenzie Table 1), Task 5 (Bi and Zhai success rates), Task 12 (the PDD URL). Each says so explicitly and each has a test that fails with an instruction rather than passing on a guess.

**Type consistency.** `load()` returns `(trials | None, conditions)` in Tasks 4, 11, and 12. `Prediction.value` carries the task-appropriate unit and is scaled to a proportion for the error task in Task 16, matching the proportion convention in Task 1 and the percent conversion in Task 18. `run_id` is a property, used as `spec.run_id` in Tasks 1, 15, and 16 and read from the serialised `spec["run_id"]` in Task 17. `RunSpec` field names match between the dataclass (Task 1), the expansion (Task 15), and the test fixtures (Tasks 16, 17). `fit_line` returns `LineFit` in Tasks 3, 7, 17, and 18. `survey()` returns `(available, unavailable)` in Tasks 11, 17, 18, and 19.

**Sequencing.** Task 12 is the only download-dependent task and nothing after it consumes PDD. Tasks 13 to 19 can be completed with MacKenzie alone.
