"""The dataset registry.

Every dataset the project knows about is listed here, including ones whose
trial data is not present. `survey` reports availability without raising, so
`make data` and the analysis provenance can state what is missing and why
instead of a dataset silently not existing.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from fittsbench._types import DatasetUnavailable
from fittsbench.loaders import mackenzie, pdd

# Condition metadata is available for every dataset, because geometry comes
# from published tables. Human times are a separate question, handled by
# `survey`.
CONDITION_LOADERS: dict[str, Callable[[], pd.DataFrame]] = {
    "mackenzie": mackenzie.load_conditions,
    "pdd": pdd.load_conditions,
}

REGISTRY: dict[str, Callable[[], tuple[pd.DataFrame | None, pd.DataFrame]]] = {
    "mackenzie": mackenzie.load,
    "pdd": pdd.load,
}


def load_dataset(name: str) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name]()


def load_conditions(name: str) -> pd.DataFrame:
    if name not in CONDITION_LOADERS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(CONDITION_LOADERS)}")
    return CONDITION_LOADERS[name]()


def survey() -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Which datasets have human times, and why the others do not.

    Never raises. Returns (with_times, reasons) where `with_times` maps a
    dataset name to its condition frame including `time_ms`, and `reasons` maps
    a name to the human readable reason its times are absent.
    """
    with_times: dict[str, pd.DataFrame] = {}
    reasons: dict[str, str] = {}
    for name in sorted(REGISTRY):
        try:
            _, conds = load_dataset(name)
        except (DatasetUnavailable, FileNotFoundError) as exc:
            reasons[name] = str(exc)
            continue
        if conds["time_ms"].notna().any():
            with_times[name] = conds
        else:
            reasons[name] = f"{name}: conditions loaded but carry no human times"
    return with_times, reasons


def all_conditions() -> dict[str, pd.DataFrame]:
    """Conditions for every dataset, carrying human times wherever they exist.

    Prefers the full loader so that a dataset whose trial data has arrived
    contributes its condition means, and falls back to metadata only when the
    trial data is absent. Splits and prompts need only geometry, so they work
    either way; tables need the times, which is why this cannot be
    metadata-only.
    """
    out: dict[str, pd.DataFrame] = {}
    for name in sorted(CONDITION_LOADERS):
        try:
            _, conds = load_dataset(name)
        except (DatasetUnavailable, FileNotFoundError):
            conds = CONDITION_LOADERS[name]()
        out[name] = conds
    return out


def main() -> int:
    """`make data`: report what is available and why anything is not."""
    with_times, reasons = survey()
    print("datasets with human times:")
    for name, conds in sorted(with_times.items()):
        n = int(conds["time_ms"].notna().sum())
        print(f"  {name}: {n} conditions, dependent variable {conds['time_var'].iloc[0]}")
    print("\ndatasets without human times:")
    for reason in sorted(reasons.values()):
        print(f"  {reason}")
    print("\ncondition metadata is available for every dataset; see data/README.md")
    return 0 if with_times else 1


if __name__ == "__main__":
    raise SystemExit(main())
