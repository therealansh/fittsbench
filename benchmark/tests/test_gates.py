"""The gates are the project's stop conditions, so they get tested like code.

Each test here asks the same question: would this gate actually FAIL if the
thing it guards were broken? A gate that cannot fail is decoration.
"""

import numpy as np
import pandas as pd
import pytest

from fittsbench import gates
from fittsbench._types import GateFailure
from fittsbench.loaders import mackenzie, pdd


# --- Gate A -----------------------------------------------------------------

def test_gate_a_reproduces_both_published_mackenzie_fits():
    out = gates.gate_a_mackenzie()
    assert out["n_conditions"] == 16
    assert out["fitts_a"] == pytest.approx(53.725, abs=0.01)
    assert out["fitts_b"] == pytest.approx(147.850, abs=0.01)
    assert out["fitts_r"] == pytest.approx(0.992111, abs=1e-5)
    assert out["shannon_a"] == pytest.approx(81.365, abs=0.01)
    assert out["shannon_b"] == pytest.approx(172.836, abs=0.01)
    assert out["shannon_r"] == pytest.approx(0.995051, abs=1e-5)


def test_transcription_matches_the_summary_statistics_the_paper_prints():
    # An independent check on the 16 typed rows: the paper prints these grand
    # means itself, so a mistyped cell would move one of them.
    out = gates.gate_a_mackenzie()
    assert out["mean_mt_ms"] == pytest.approx(645.0, abs=0.5)
    assert out["mean_err_pct"] == pytest.approx(3.6, abs=0.05)


def test_gate_a_fails_if_a_single_movement_time_is_altered(monkeypatch):
    real = mackenzie.load_conditions()

    def corrupted():
        c = real.copy()
        c.loc[0, "time_ms"] = c.loc[0, "time_ms"] + 40.0
        return c

    monkeypatch.setattr(mackenzie, "load_conditions", corrupted)
    with pytest.raises(GateFailure, match="Gate A"):
        gates.gate_a_mackenzie()


def test_gate_a_fails_if_the_id_column_stops_matching_the_fitts_form(monkeypatch):
    real = mackenzie.load_conditions()

    def corrupted():
        c = real.copy()
        c.loc[0, "nominal_id"] = 99.0
        return c

    monkeypatch.setattr(mackenzie, "load_conditions", corrupted)
    with pytest.raises(GateFailure, match="log2"):
        gates.gate_a_mackenzie()


# --- Gate B -----------------------------------------------------------------

def test_gate_b_accepts_the_committed_pdd_geometry():
    out = gates.gate_b_pdd_conditions()
    assert out["n_conditions"] == 8
    assert out["nominal_ids"] == [2.0, 4.0, 6.0, 8.0]
    assert out["max_id_residual_bits"] < 0.05


def test_pdd_pixel_and_millimetre_geometry_agree_with_the_real_display():
    # Independent physical check: the implied pixel pitch must match a 24-inch
    # 1920x1080 panel, whose pitch follows from geometry alone.
    out = gates.gate_b_pdd_conditions()
    assert out["pitch_agreement"] < 0.01
    assert out["mm_per_px"] == pytest.approx(gates.DISPLAY_PITCH_MM, rel=0.01)


def test_gate_b_fails_when_the_two_geometries_disagree(monkeypatch):
    real = pdd.load_conditions()

    def corrupted():
        c = real.copy()
        c.loc[0, "distance_px"] = c.loc[0, "distance_px"] * 2  # wrong scale
        return c

    monkeypatch.setattr(pdd, "load_conditions", corrupted)
    with pytest.raises(GateFailure):
        gates.gate_b_pdd_conditions()


# --- Gate C -----------------------------------------------------------------

def test_gate_c_records_inherited_provenance_when_no_timestamps_exist():
    out = gates.gate_c_pdd_time_base(None)
    assert out["measured"] is False
    assert out["dt_seconds"] == pytest.approx(0.002)
    assert "500 Hz" in out["provenance"]


def test_gate_c_accepts_a_genuine_500hz_series():
    out = gates.gate_c_pdd_time_base(np.arange(0, 1.0, 0.002))
    assert out["measured"] is True
    assert out["dt_seconds"] == pytest.approx(0.002, abs=1e-9)


def test_gate_c_rejects_the_1000hz_hardware_rate():
    # This is the specific error the plan exists to prevent: using the mouse
    # acquisition rate as the processed rate would halve every reported time.
    with pytest.raises(GateFailure, match="hardware rate"):
        gates.gate_c_pdd_time_base(np.arange(0, 1.0, 0.001))


def test_indices_convert_at_two_milliseconds_each():
    assert pdd.indices_to_ms(0, 500) == pytest.approx(1000.0)
    assert pdd.MS_PER_INDEX == pytest.approx(2.0)


def test_index_conversion_rejects_reversed_trials():
    with pytest.raises(ValueError, match="ordering"):
        pdd.indices_to_ms(500, 0)


# --- Wobbrock identity ------------------------------------------------------

def test_wobbrock_identity_holds_across_geometries():
    out = gates.gate_wobbrock_identity()
    assert len(out["checks"]) >= 4
    for check in out["checks"]:
        assert check["predicted_error"] == pytest.approx(0.0388, abs=0.0002)


def test_wobbrock_identity_is_independent_of_the_fitted_coefficients():
    # Eq. 13 must collapse to 1 - erf(2.066/sqrt(2)) whatever a and b are. An
    # implementation that mishandled a or b could still pass one geometry.
    from fittsbench.models import id_shannon, wobbrock_error

    for a, b in ((0.0, 100.0), (250.0, 90.0), (53.7, 147.9)):
        mt = a + b * float(id_shannon(64.0, 2.0))
        got = float(wobbrock_error(A=64.0, W=2.0, MT_e=mt, a=a, b=b))
        assert got == pytest.approx(0.0388, abs=0.0002)


# --- Gate E -----------------------------------------------------------------

def test_gate_e_rejects_a_record_that_scored_its_own_anchor(tmp_path):
    import json

    payload = {
        "spec": {"prompt": "p", "model": "m", "repeat": 1, "split_seed": 518,
                 "prompt_version": "v1", "run_id": "abc",
                 "anchor_cond_ids": ["A8W8"], "scored_cond_ids": ["A8W8", "A16W2"]},
        "raw_text": "", "predictions": [], "parse_status": "ok", "provider": "fake",
        "model_id": "fake-0", "model_params": {}, "usage": {}, "timestamp_utc": "now",
        "geometry": [],
    }
    (tmp_path / "r.json").write_text(json.dumps(payload))
    with pytest.raises(GateFailure, match="both anchors and scored"):
        gates.gate_e_runs(tmp_path)


def test_gate_e_rejects_a_record_missing_its_prompt(tmp_path):
    import json

    payload = {
        "spec": {"model": "m", "repeat": 1, "split_seed": 518, "prompt_version": "v1",
                 "run_id": "abc", "anchor_cond_ids": [], "scored_cond_ids": ["A8W8"]},
        "raw_text": "", "predictions": [], "parse_status": "ok", "provider": "fake",
        "model_id": "fake-0", "model_params": {}, "usage": {}, "timestamp_utc": "now",
        "geometry": [],
    }
    (tmp_path / "r.json").write_text(json.dumps(payload))
    with pytest.raises(GateFailure, match="prompt"):
        gates.gate_e_runs(tmp_path)


def test_gate_e_counts_only_the_current_protocol(tmp_path):
    import json
    from fittsbench.prompts import PROTOCOL_VERSION

    for protocol in (PROTOCOL_VERSION - 1, PROTOCOL_VERSION):
        for repeat in (1, 2, 3):
            payload = {
                "spec": {
                    "prompt": "p", "model": "m", "repeat": repeat, "split_seed": 518,
                    "prompt_version": "v1", "run_id": f"r-{protocol}-{repeat}",
                    "cell_id": f"c-{protocol}-{repeat}", "attempt": 1,
                    "protocol_version": protocol, "dataset": "mackenzie", "task": "time",
                    "n_anchors": 0, "representation": "text", "image_paths": [],
                    "image_hashes": [], "anchor_cond_ids": [], "scored_cond_ids": ["A8W8"],
                },
                "raw_text": "{}", "predictions": [], "parse_status": "ok",
                "provider": "fake", "model_id": "m", "model_params": {}, "usage": {},
                "timestamp_utc": "now", "geometry": [{"cond_id": "A8W8"}],
            }
            (tmp_path / f"{protocol}-{repeat}.json").write_text(json.dumps(payload))

    out = gates.gate_e_runs(tmp_path)
    assert out["n_records"] == 6
    assert out["n_current_protocol_records"] == 3
    assert out["n_complete_configurations"] == 1
    assert out["n_incomplete_configurations"] == 0
