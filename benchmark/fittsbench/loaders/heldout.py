"""Personal phone or trackpad sessions exported by web/tapping.html."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fittsbench._types import CONDITION_COLS, TRIAL_COLS, DatasetUnavailable, validate
from fittsbench.conditions import condition_means
from fittsbench.models import id_fitts, id_shannon

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "heldout"
TIME_VAR = "heldout_selection_time"
SOURCE = "heldout_personal_v1"
AMPLITUDES_MM = (32.0, 48.0)
WIDTHS_MM = (4.0, 8.0, 12.0)


def _cond_id(amplitude: float, width: float) -> str:
    return f"A{amplitude:g}W{width:g}"


def load_conditions() -> pd.DataFrame:
    """The six fixed physical conditions, available before data collection."""
    rows = []
    for amplitude in AMPLITUDES_MM:
        for width in WIDTHS_MM:
            rows.append(
                {
                    "dataset": "heldout",
                    "cond_id": _cond_id(amplitude, width),
                    "distance": amplitude,
                    "width": width,
                    "geom_units": "mm",
                    "distance_px": np.nan,
                    "width_px": np.nan,
                    "id_fitts": float(id_fitts(amplitude, width)),
                    "id_shannon": float(id_shannon(amplitude, width)),
                    "nominal_id": np.nan,
                    "time_ms": np.nan,
                    "time_var": TIME_VAR,
                    "err_rate": np.nan,
                    "n": pd.NA,
                    "source": SOURCE,
                }
            )
    return validate(pd.DataFrame(rows), CONDITION_COLS, "held-out conditions")


def files(data_dir: Path = DATA_DIR) -> list[Path]:
    return sorted(Path(data_dir).glob("*.json"))


def load_detail(paths: list[Path] | None = None) -> pd.DataFrame:
    """Read exported JSON into one row per measured selection."""
    paths = files() if paths is None else [Path(path) for path in paths]
    if not paths:
        raise DatasetUnavailable(
            f"heldout: no sessions under {DATA_DIR}. Open web/tapping.html, "
            "complete a phone or trackpad session, and save its JSON there."
        )
    rows = []
    for path in paths:
        payload = json.loads(path.read_text())
        if payload.get("schema_version") != 1:
            raise ValueError(
                f"{path.name}: this legacy core importer accepts schema 1 only. "
                "Analyze collector v2 exports with the root hci-proj collected-session pipeline; "
                "do not relabel schema 2 files as schema 1."
            )
        participant = str(payload.get("participant_id", "")).strip()
        session = str(payload.get("session_id", "")).strip()
        if not participant or not session:
            raise ValueError(f"{path.name}: participant_id and session_id are required")
        calibration = payload.get("calibration", {})
        px_per_mm = float(calibration.get("px_per_mm", 0))
        if not np.isfinite(px_per_mm) or px_per_mm <= 0:
            raise ValueError(f"{path.name}: px_per_mm must be positive")
        for trial in payload.get("trials", []):
            amplitude = float(trial["amplitude_mm"])
            width = float(trial["width_mm"])
            time_ms = float(trial["time_ms"])
            if amplitude not in AMPLITUDES_MM or width not in WIDTHS_MM:
                raise ValueError(f"{path.name}: unknown condition A={amplitude}, W={width}")
            if not np.isfinite(time_ms) or time_ms <= 0:
                raise ValueError(f"{path.name}: time_ms must be positive")
            rows.append(
                {
                    "dataset": "heldout",
                    "participant": f"{participant}:{session}",
                    "participant_id": participant,
                    "session_id": session,
                    "device": str(payload.get("device", "unknown")),
                    "posture": str(payload.get("posture", "unknown")),
                    "cond_id": _cond_id(amplitude, width),
                    "amplitude_mm": amplitude,
                    "width_mm": width,
                    "trial_index": int(trial["trial_index"]),
                    "time_ms": time_ms,
                    "time_var": TIME_VAR,
                    "hit": bool(trial["hit"]),
                    "offset_x_mm": float(trial["offset_x_px"]) / px_per_mm,
                    "offset_y_mm": float(trial["offset_y_px"]) / px_per_mm,
                    "pointer_type": str(trial.get("pointer_type", "unknown")),
                    "source_file": path.name,
                }
            )
    if not rows:
        raise ValueError("held-out exports contain no measured trials")
    return pd.DataFrame(rows)


def load(paths: list[Path] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return aggregation-compatible trials and six physical conditions."""
    detail = load_detail(paths)
    trials = validate(detail, TRIAL_COLS, "held-out trials")
    means = condition_means(trials).set_index("cond_id")
    error = detail.groupby("cond_id")["hit"].agg(lambda values: 1.0 - values.mean())
    conds = load_conditions()
    conds["time_ms"] = conds["cond_id"].map(means["time_ms"])
    conds["err_rate"] = conds["cond_id"].map(error)
    conds["n"] = conds["cond_id"].map(means["n_participants"]).astype("Int64")
    return trials, validate(conds, CONDITION_COLS, "held-out conditions")


def summary(paths: list[Path] | None = None) -> pd.DataFrame:
    """One row per participant, device and condition for the optional table."""
    detail = load_detail(paths)
    return (
        detail.groupby(
            ["participant_id", "device", "posture", "cond_id", "amplitude_mm", "width_mm"],
            as_index=False,
        )
        .agg(
            n_trials=("time_ms", "size"),
            mean_time_ms=("time_ms", "mean"),
            error_rate=("hit", lambda values: 1.0 - values.mean()),
            mean_abs_x_offset_mm=("offset_x_mm", lambda values: np.mean(np.abs(values))),
            mean_abs_y_offset_mm=("offset_y_mm", lambda values: np.mean(np.abs(values))),
        )
    )
