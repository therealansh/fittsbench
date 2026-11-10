"""Create the optional off-grid stress set once, without any model call."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from fittsbench.loaders import survey
from fittsbench.offgrid import CSV, N_PER_DATASET, SEED, generate

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / "offgrid_v1.json"


def main() -> int:
    if CSV.exists():
        print(f"{CSV} already exists; refusing to change the frozen stress set")
        return 1
    available, _ = survey()
    frames = [generate(conditions, N_PER_DATASET, SEED) for conditions in available.values()]
    out = pd.concat(frames, ignore_index=True)
    CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(CSV, index=False)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(
            {
                "name": "off-grid parametric stress test",
                "version": 1,
                "seed": SEED,
                "n_per_dataset": N_PER_DATASET,
                "datasets": sorted(out["dataset"].unique()),
                "truth": "dataset-specific Shannon Fitts fit proxy; not human ground truth",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {len(out)} conditions to {CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
