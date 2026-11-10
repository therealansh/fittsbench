"""Pre-registered anchor splits.

Plan section 17. The anchor sets are frozen to a file before any model call and
never changed afterwards, because choosing anchors after seeing results would
turn a benchmark into a search over splits.

Two properties are load bearing and both are enforced by construction rather
than by convention:

Nesting. The 1-anchor set is contained in the 3-anchor set, which is contained
in the 5-anchor set. Without nesting, the calibration curve in RQ2 would
confound "more anchors" with "different anchors".

Spread. Anchors are chosen level by level using a farthest-point ordering over
the distinct index-of-difficulty levels, so each successive anchor is placed as
far as possible from the ones already chosen. That gives a spread across the
difficulty range at every k, and it produces nesting for free because the
ordering is a single fixed sequence that each k truncates.

The seed is used only for deterministic tie-breaking. It does not randomise
which conditions are eligible.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 518
ANCHOR_COUNTS = (1, 3, 5)
SPLIT_PATH = Path(__file__).resolve().parents[1] / "data" / "splits" / "anchors_seed518.json"


def _level_order(levels: np.ndarray, rng: np.random.Generator) -> list[float]:
    """Farthest-point ordering of difficulty levels.

    Starts at the level nearest the median, then repeatedly appends the level
    whose distance to the nearest already-chosen level is largest. Ties are
    broken by a seeded permutation so the result is deterministic.
    """
    levels = np.asarray(sorted(levels), dtype=float)
    shuffled = list(rng.permutation(len(levels)))

    def pick(candidates: list[int], key) -> int:
        scores = [key(i) for i in candidates]
        best = max(scores)
        tied = [c for c, s in zip(candidates, scores) if np.isclose(s, best)]
        # Deterministic tie-break: earliest in the seeded permutation.
        return min(tied, key=shuffled.index)

    median = float(np.median(levels))
    remaining = list(range(len(levels)))
    first = pick(remaining, lambda i: -abs(levels[i] - median))
    order = [first]
    remaining.remove(first)

    while remaining:
        nxt = pick(remaining, lambda i: min(abs(levels[i] - levels[j]) for j in order))
        order.append(nxt)
        remaining.remove(nxt)
    return [float(levels[i]) for i in order]


def _level_column(conditions: pd.DataFrame) -> pd.Series:
    """The difficulty level each condition belongs to.

    Uses the source-declared nominal ID when the dataset provides one, since
    that is the grouping the experiment was designed around, and falls back to
    the rounded Shannon ID otherwise.
    """
    nominal = conditions["nominal_id"]
    if nominal.notna().all():
        return nominal.astype(float)
    return conditions["id_shannon"].round(6)


def select_anchors(conditions: pd.DataFrame, k: int, seed: int = SEED) -> list[str]:
    """Choose k anchor conditions for one dataset.

    One condition per difficulty level in farthest-point order. When k exceeds
    the number of levels, as it does for the Pointing Dynamics Dataset at k=5
    with only four nominal IDs, the remaining anchors are the unused paired
    conditions of the earliest levels in the same order. That satisfies the
    plan's rule that the 5-anchor set covers all four IDs and adds one paired
    condition.
    """
    if k <= 0:
        return []
    rng = np.random.default_rng(seed)
    level = _level_column(conditions)
    levels = sorted(level.unique())
    order = _level_order(np.array(levels), rng)

    # Within a level, order candidates deterministically by cond_id so the
    # representative choice does not depend on row order in the source file.
    by_level = {
        lv: sorted(conditions.loc[level == lv, "cond_id"].tolist()) for lv in levels
    }

    picked: list[str] = []
    round_index = 0
    while len(picked) < k:
        progressed = False
        for lv in order:
            members = by_level[lv]
            if round_index < len(members):
                picked.append(members[round_index])
                progressed = True
                if len(picked) == k:
                    return picked
        if not progressed:
            raise ValueError(
                f"cannot select {k} anchors: only {len(picked)} conditions available"
            )
        round_index += 1
    return picked


def build_splits(datasets: dict[str, pd.DataFrame], seed: int = SEED) -> dict:
    """Build the full nested split structure for every dataset."""
    out: dict = {"seed": seed, "anchor_counts": list(ANCHOR_COUNTS), "datasets": {}}
    for name, conditions in sorted(datasets.items()):
        anchors = {str(k): select_anchors(conditions, k, seed) for k in ANCHOR_COUNTS}
        level = _level_column(conditions)
        out["datasets"][name] = {
            "anchors": anchors,
            "n_conditions": int(len(conditions)),
            "levels": sorted(float(v) for v in level.unique()),
            "all_cond_ids": sorted(conditions["cond_id"].tolist()),
        }
    return out


def verify_splits(splits: dict) -> None:
    """Gate D. Raise unless every pre-registered property holds.

    Checked here rather than trusted, because a split that silently lost its
    nesting would make the RQ2 calibration curve meaningless while every table
    still rendered.
    """
    from fittsbench._types import GateFailure

    for name, entry in splits["datasets"].items():
        anchors = entry["anchors"]
        sets = {int(k): v for k, v in anchors.items()}
        for k, ids in sets.items():
            if len(ids) != k:
                raise GateFailure(f"{name}: {k}-anchor set has {len(ids)} entries")
            if len(set(ids)) != k:
                raise GateFailure(f"{name}: {k}-anchor set contains duplicates")
            unknown = set(ids) - set(entry["all_cond_ids"])
            if unknown:
                raise GateFailure(f"{name}: anchors not in dataset: {sorted(unknown)}")
        ordered = sorted(sets)
        for smaller, larger in zip(ordered, ordered[1:]):
            if not set(sets[smaller]).issubset(sets[larger]):
                raise GateFailure(
                    f"{name}: {smaller}-anchor set is not nested inside the "
                    f"{larger}-anchor set"
                )


def write_splits(splits: dict, path: Path = SPLIT_PATH) -> Path:
    verify_splits(splits)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != splits:
            from fittsbench._types import GateFailure

            raise GateFailure(
                f"refusing to rewrite frozen anchor split {path}; inspect the diff explicitly"
            )
        return path
    path.write_text(json.dumps(splits, indent=2, sort_keys=True) + "\n")
    return path


def load_splits(path: Path = SPLIT_PATH) -> dict:
    from fittsbench._types import GateFailure

    if not Path(path).exists():
        raise GateFailure(
            f"anchor split file missing: {path}. Run `make splits` before any "
            "model call; the plan requires anchors to be frozen first."
        )
    return json.loads(Path(path).read_text())


def main() -> int:
    """`make splits`: freeze the anchor sets before any model call."""
    from fittsbench.loaders import all_conditions

    payload = build_splits(all_conditions())
    path = write_splits(payload)
    for name, entry in payload["datasets"].items():
        for k in sorted(entry["anchors"], key=int):
            print(f"{name} k={k}: {entry['anchors'][k]}")
    print(f"written and verified: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
