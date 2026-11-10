"""MacKenzie 1992, Graphics Interface, Table 1.

MacKenzie, I. S. (1992). Movement time prediction in human-computer
interfaces. Graphics Interface '92, 140-150. Table 1, p. 142,
"Data From an Experiment Using a Stylus in a Point-Select Task".

An aggregate table of 16 conditions. There are no trial-level records, so this
loader returns conditions only.

Two facts from the table's own footnote and caption that the schema carries:
geometry is in experimental units where one unit is 8 pixels, and each row is
the mean of about 470 trials. The word "about" is why `n` is left missing
rather than recorded as an exact count.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fittsbench._types import CONDITION_COLS, validate
from fittsbench.models import id_fitts, id_shannon

CSV = Path(__file__).resolve().parents[2] / "data" / "mackenzie1992_table1.csv"
SOURCE = "mackenzie1992_gi_table1"
TIME_VAR = "mackenzie_mt"
PIXELS_PER_UNIT = 8  # table footnote: "experimental units; 1 unit = 8 pixels"


def load_conditions() -> pd.DataFrame:
    raw = pd.read_csv(CSV)
    A = raw["A_units"].astype(float)
    W = raw["W_units"].astype(float)
    conds = pd.DataFrame(
        {
            "dataset": "mackenzie",
            "cond_id": [f"A{a:g}W{w:g}" for a, w in zip(A, W)],
            "distance": A,
            "width": W,
            "geom_units": "experimental_units",
            "distance_px": A * PIXELS_PER_UNIT,
            "width_px": W * PIXELS_PER_UNIT,
            "id_fitts": id_fitts(A, W),
            "id_shannon": id_shannon(A, W),
            # The table prints an ID column computed with the original Fitts
            # form. Kept as the source-declared nominal ID for grouping.
            "nominal_id": raw["ID_bits_printed"].astype(float),
            "time_ms": raw["MT_ms"].astype(float),
            "time_var": TIME_VAR,
            # The CSV stores the published percentage; internally error rate is
            # always a proportion.
            "err_rate": raw["errors_pct"].astype(float) / 100.0,
            "n": pd.NA,
            "source": SOURCE,
        }
    )
    return validate(conds, CONDITION_COLS, "mackenzie conditions")


def load() -> tuple[None, pd.DataFrame]:
    """Return (trials, conditions). Trials is None: this dataset is aggregate."""
    return None, load_conditions()
