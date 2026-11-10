"""Deterministic synthetic geometry for the optional parametric stress test.

These conditions have no human measurements. Their ``time_ms`` values are the
source dataset's Shannon Fitts fit evaluated at the synthetic geometry and are
therefore labelled as fit proxies everywhere they appear.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import replace

import numpy as np
import pandas as pd

from fittsbench._types import CONDITION_COLS, validate
from fittsbench.fit import fit_line
from fittsbench.models import id_fitts, id_shannon

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "offgrid.csv"
SEED = 518
N_PER_DATASET = 12


def roundness(ids) -> np.ndarray:
    """Distance in bits from the nearest integer Shannon difficulty."""
    values = np.asarray(ids, dtype=float)
    return np.abs(values - np.round(values))


def generate(conditions: pd.DataFrame, n: int = N_PER_DATASET, seed: int = SEED):
    """Create deterministic, non-measured geometries inside the observed ID range."""
    conditions = validate(conditions, CONDITION_COLS, "off-grid source conditions")
    measured = conditions[conditions["time_ms"].notna()].copy()
    if len(measured) < 2:
        raise ValueError("off-grid generation needs at least two measured conditions")

    dataset = str(measured["dataset"].iloc[0])
    ids = measured["id_shannon"].to_numpy(float)
    lo, hi = float(ids.min()), float(ids.max())
    observed_ids = measured["id_shannon"].to_numpy(float)
    observed_pairs = {
        (round(float(r.distance), 6), round(float(r.width), 6))
        for r in measured.itertuples()
    }

    # Pick from a dense deterministic grid. Each requested row has both a
    # target position in the observed ID range and a target fractional part,
    # which spreads the set over difficulty and integer-roundness together.
    candidates = np.linspace(lo + 1e-4, hi - 1e-4, 20_000)
    candidates = candidates[
        np.min(np.abs(candidates[:, None] - observed_ids[None, :]), axis=1) > 0.01
    ]
    rng = np.random.default_rng(seed)
    target_ids = np.linspace(lo, hi, n + 2)[1:-1]
    target_roundness = np.linspace(0.04, 0.49, n)
    target_roundness = target_roundness[rng.permutation(n)]
    widths = measured["width"].drop_duplicates().to_numpy(float)
    widths = widths[rng.permutation(len(widths))]

    fit = fit_line(measured["id_shannon"], measured["time_ms"])
    mm_per_px = np.nan
    if measured["geom_units"].iloc[0] == "mm":
        ratios = measured["distance"] / measured["distance_px"]
        mm_per_px = float(ratios.replace([np.inf, -np.inf], np.nan).dropna().mean())

    rows = []
    used_ids: list[float] = []
    for i, (target_id, target_r) in enumerate(zip(target_ids, target_roundness)):
        score = np.abs(candidates - target_id) / (hi - lo) + 2 * np.abs(
            roundness(candidates) - target_r
        )
        if used_ids:
            score[np.min(np.abs(candidates[:, None] - np.asarray(used_ids)), axis=1) < 0.01] = np.inf
        chosen = float(candidates[int(np.argmin(score))])
        used_ids.append(chosen)
        width = float(widths[i % len(widths)])
        distance = width * (2.0**chosen - 1.0)
        if (round(distance, 6), round(width, 6)) in observed_pairs:
            raise RuntimeError("off-grid generator reproduced a measured condition")

        if np.isfinite(mm_per_px):
            distance_px, width_px = distance / mm_per_px, width / mm_per_px
        else:
            distance_px, width_px = distance * 8.0, width * 8.0
        rows.append(
            {
                "dataset": dataset,
                "cond_id": f"OG-{dataset}-{i + 1:02d}",
                "distance": distance,
                "width": width,
                "geom_units": str(measured["geom_units"].iloc[0]),
                "distance_px": distance_px,
                "width_px": width_px,
                "id_fitts": float(id_fitts(distance, width)),
                "id_shannon": chosen,
                "nominal_id": np.nan,
                "time_ms": float(fit.predict(chosen)),
                "time_var": str(measured["time_var"].iloc[0]),
                "err_rate": np.nan,
                "n": pd.NA,
                "source": f"fit_proxy:{dataset}",
                "roundness": float(roundness(chosen)),
                "human_ground_truth": False,
            }
        )
    return pd.DataFrame(rows).astype({"n": "Int64"})


def load(dataset: str | None = None, path: Path = CSV) -> pd.DataFrame:
    """Load the committed stress-test geometry and verify its proxy labels."""
    frame = pd.read_csv(path).astype({"n": "Int64", "human_ground_truth": bool})
    if dataset is not None:
        frame = frame[frame["dataset"] == dataset].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"no off-grid conditions for {dataset!r}")
    validate(frame, CONDITION_COLS, "off-grid conditions")
    if frame["human_ground_truth"].any() or not frame["source"].str.startswith("fit_proxy:").all():
        raise ValueError("off-grid rows must be labelled as non-human fit proxies")
    return frame


def all_conditions(path: Path = CSV) -> dict[str, pd.DataFrame]:
    frame = load(path=path)
    return {name: rows.reset_index(drop=True) for name, rows in frame.groupby("dataset")}


def expand_specs(models: list[str], repeats: int = 3):
    """Build optional stress-test run specs without executing them."""
    from fittsbench.bench import expand

    specs = []
    for dataset, conditions in all_conditions().items():
        base = expand(
            dataset=dataset,
            conditions=conditions,
            anchors_by_k={0: []},
            split_seed=SEED,
            models=models,
            versions=("v1",),
            repeats=repeats,
        )
        specs.extend(
            replace(spec, prompt_version="offgrid-v1", representation="offgrid")
            for spec in base
        )
    return specs
