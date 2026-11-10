"""Optional, local-only audit of the official TouchML SQLite database.

TouchML models spatial touch offsets, not pointing-task time. It is deliberately
kept outside the core loader registry so its absence cannot block the benchmark.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from fittsbench._types import DatasetUnavailable, GateFailure

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "touchml" / "touchesDB.sqlite"
ARCHIVE_SHA256 = "42ef8ba4dd575d026f49433324a777f16d3c54dcbfaadc2b2efe2dd93edc668f"
EXPECTED_TAPS = 153_600
EXPECTED_TRIALS = 384
EXPECTED_PARTICIPANTS = 24

TRIAL_COLUMNS = {
    "id", "trialMode", "sessionIndex", "inputStyle", "surfaceX", "surfaceY",
    "surfaceW", "surfaceH", "screenW", "screenH", "subjectID",
}
TAP_COLUMNS = {
    "id", "targetX", "targetY", "targetW", "targetH", "touchDownX",
    "touchDownY", "touchUpX", "touchUpY", "hit", "timeDown", "timeUp", "trialID",
}

TARGET_TYPE = {1: "crosshair", 2: "crosshair", 3: "key", 4: "key",
               5: "app", 6: "app", 7: "full_width", 8: "full_width"}
POSTURE = {0: "thumb", 1: "index_finger"}


def inspect_database(path: Path = DB) -> dict:
    """Validate the documented tables and return observed dataset dimensions."""
    path = Path(path)
    if not path.exists():
        raise DatasetUnavailable(
            f"TouchML database not found at {path}. Run scripts/fetch_touchml.py explicitly; "
            "the offline build never downloads data."
        )
    with sqlite3.connect(path) as con:
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
        if not {"trials", "taps"}.issubset(tables):
            raise GateFailure(f"TouchML tables are {sorted(tables)}, expected trials and taps")
        trial_columns = {r[1] for r in con.execute("pragma table_info(trials)")}
        tap_columns = {r[1] for r in con.execute("pragma table_info(taps)")}
        missing = (TRIAL_COLUMNS - trial_columns) | (TAP_COLUMNS - tap_columns)
        if missing:
            raise GateFailure(f"TouchML schema is missing {sorted(missing)}")
        scalar = lambda sql: con.execute(sql).fetchone()[0]
        return {
            "available": True,
            "n_taps": int(scalar("select count(*) from taps")),
            "n_trials": int(scalar("select count(*) from trials")),
            "n_participants": int(scalar("select count(distinct subjectID) from trials")),
            "trial_modes": [r[0] for r in con.execute("select distinct trialMode from trials order by 1")],
            "sessions": [r[0] for r in con.execute("select distinct sessionIndex from trials order by 1")],
            "postures": [r[0] for r in con.execute("select distinct inputStyle from trials order by 1")],
            "target_sizes_px": [list(r) for r in con.execute(
                "select distinct targetW,targetH from taps order by targetW,targetH"
            )],
            "schema_has_target_size": {"targetW", "targetH"}.issubset(tap_columns),
            "schema_has_posture": "inputStyle" in trial_columns,
            "schema_has_touch_and_target_locations": {
                "targetX", "targetY", "touchUpX", "touchUpY"
            }.issubset(tap_columns),
            "movement_time_dataset": False,
            "licence": "No explicit licence file is present in the downloaded archive; raw data stays local.",
        }


def audit(path: Path = DB) -> dict:
    """Apply the official 24 × 2 × 8 × 400 dataset gate."""
    out = inspect_database(path)
    expected = {
        "n_taps": EXPECTED_TAPS,
        "n_trials": EXPECTED_TRIALS,
        "n_participants": EXPECTED_PARTICIPANTS,
        "trial_modes": list(range(1, 9)),
        "sessions": [0, 1],
        "postures": [0, 1],
    }
    wrong = {key: (out[key], value) for key, value in expected.items() if out[key] != value}
    if wrong:
        raise GateFailure(f"TouchML dataset dimensions disagree with the official package: {wrong}")
    return out


def summary(path: Path = DB) -> pd.DataFrame:
    """Observed spatial accuracy by target type and posture, in source pixels."""
    inspect_database(path)
    with sqlite3.connect(path) as con:
        frame = pd.read_sql_query(
            """
            select r.inputStyle, r.trialMode, t.targetW, t.targetH, t.hit,
                   t.touchUpX - t.targetX as offsetX,
                   t.touchUpY - t.targetY as offsetY
            from taps t join trials r on r.id = t.trialID
            """,
            con,
        )
    frame["target_type"] = frame["trialMode"].map(TARGET_TYPE)
    frame["posture"] = frame["inputStyle"].map(POSTURE)
    out = (
        frame.groupby(["posture", "target_type", "targetW", "targetH"], as_index=False)
        .agg(
            n_taps=("hit", "size"),
            observed_hit_rate=("hit", "mean"),
            mean_x_offset_px=("offsetX", "mean"),
            mean_y_offset_px=("offsetY", "mean"),
            sd_x_offset_px=("offsetX", "std"),
            sd_y_offset_px=("offsetY", "std"),
        )
    )
    # The archive documentation explicitly says the hit flag is not defined
    # for zero-size crosshair targets.
    out.loc[out["target_type"] == "crosshair", "observed_hit_rate"] = np.nan
    return out
