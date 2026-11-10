import json

import pytest

from fittsbench.loaders import heldout


def _export(path):
    payload = {
        "schema_version": 1,
        "participant_id": "p01",
        "session_id": "2026-09-06T12:00:00Z",
        "device": "trackpad",
        "posture": "seated",
        "calibration": {"px_per_mm": 5.0, "reference_mm": 53.98},
        "trials": [
            {
                "trial_index": i + 1,
                "amplitude_mm": 32,
                "width_mm": 4,
                "time_ms": 300 + i * 10,
                "hit": i != 1,
                "offset_x_px": 5,
                "offset_y_px": -10,
                "pointer_type": "mouse",
            }
            for i in range(3)
        ],
    }
    path.write_text(json.dumps(payload))


def test_metadata_is_available_before_collection():
    conditions = heldout.load_conditions()
    assert len(conditions) == 6
    assert set(conditions["distance"]) == {32.0, 48.0}
    assert set(conditions["width"]) == {4.0, 8.0, 12.0}
    assert conditions["time_ms"].isna().all()


def test_export_loads_times_errors_and_offsets(tmp_path):
    path = tmp_path / "p01.json"
    _export(path)
    trials, conditions = heldout.load([path])
    row = conditions[conditions["cond_id"] == "A32W4"].iloc[0]
    assert len(trials) == 3
    assert row["time_ms"] == pytest.approx(310.0)
    assert row["err_rate"] == pytest.approx(1 / 3)
    summary = heldout.summary([path]).iloc[0]
    assert summary["mean_abs_x_offset_mm"] == pytest.approx(1.0)
    assert summary["mean_abs_y_offset_mm"] == pytest.approx(2.0)


def test_export_rejects_non_positive_calibration(tmp_path):
    path = tmp_path / "bad.json"
    _export(path)
    payload = json.loads(path.read_text())
    payload["calibration"]["px_per_mm"] = 0
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="px_per_mm"):
        heldout.load([path])
