"""The Pointing Dynamics Dataset trial indices.

Skipped when the pickle is absent, because it is a downloaded artifact and is
gitignored. When it is present these are the checks that decide whether the
condition means are trustworthy.
"""

import numpy as np
import pandas as pd
import pytest

from fittsbench import gates
from fittsbench._types import CONDITION_COLS, TRIAL_COLS, DatasetUnavailable, GateFailure
from fittsbench.loaders import pdd
from fittsbench.models import id_shannon

pytestmark = pytest.mark.skipif(
    not pdd.PICKLE.exists(),
    reason=f"{pdd.PICKLE.name} not present; see data/README.md",
)


@pytest.fixture(scope="module")
def loaded():
    return pdd.load()


# --- shape against the published counts -------------------------------------

def test_index_frame_is_participants_by_conditions_by_directions():
    frame = pdd.load_index_frame()
    assert len(frame) == 12 * 8 * 2
    assert frame["User"].nunique() == 12
    assert frame["Direction"].nunique() == 2


def test_trajectory_count_matches_the_published_figure(loaded):
    trials, _ = loaded
    assert len(trials) == pdd.EXPECTED_TRAJECTORIES == 7732


def test_every_condition_receives_a_human_mean(loaded):
    _, conds = loaded
    assert len(conds) == 8
    assert conds["time_ms"].notna().all()
    assert (conds["n"] == 12).all()


def test_all_twelve_participants_contribute_to_every_condition(loaded):
    trials, _ = loaded
    per_cond = trials.groupby("cond_id")["participant"].nunique()
    assert (per_cond == 12).all()


# --- timing semantics -------------------------------------------------------

def test_times_are_positive_and_rise_with_difficulty(loaded):
    _, conds = loaded
    assert (conds["time_ms"] > 0).all()
    ordered = conds.sort_values("id_shannon")
    by_level = ordered.groupby("nominal_id")["time_ms"].mean()
    assert by_level.is_monotonic_increasing


def test_the_secondary_variable_is_shorter_than_the_primary(loaded):
    """`ndelta` is an onset estimate after the click, so the onset-to-click
    span must sit inside the click-to-click span for every condition."""
    _, primary = loaded
    _, secondary = pdd.load(pdd.SECONDARY_TIME_VAR)
    a = primary.set_index("cond_id")["time_ms"]
    b = secondary.set_index("cond_id")["time_ms"]
    assert (b < a).all()
    # The offset is an algorithmic detection lag, not a physiological reaction
    # time, and should be small relative to the interval.
    assert ((a - b) / a).max() < 0.2


def test_the_time_variable_is_recorded_on_every_row(loaded):
    trials, conds = loaded
    assert (trials["time_var"] == pdd.PRIMARY_TIME_VAR).all()
    assert (conds["time_var"] == pdd.PRIMARY_TIME_VAR).all()
    assert "movement_time" not in pdd.PRIMARY_TIME_VAR


def test_a_two_millisecond_index_is_load_bearing(loaded):
    """At 1 ms per index every condition mean would halve.

    The easiest condition is a 212 mm reciprocal mouse movement to a 70.6 mm
    target. A click-to-click span for that, including the pre-movement interval
    and the click, does not plausibly come in under a third of a second. So the
    correct 2 ms reading lands in range and the 1 ms reading does not, which is
    what makes this test able to catch the hardware-rate mistake.
    """
    _, conds = loaded
    easiest = float(conds.sort_values("id_shannon")["time_ms"].iloc[0])
    assert 350.0 < easiest < 700.0, "2 ms per index should give a plausible span"
    assert not (350.0 < easiest / 2 < 700.0), (
        "the 1 ms reading must fall outside the plausible range, otherwise this "
        "test cannot distinguish the two"
    )


def test_schemas_hold(loaded):
    trials, conds = loaded
    assert list(trials.columns) == list(TRIAL_COLS)
    assert list(conds.columns) == list(CONDITION_COLS)


def test_provenance_records_that_the_time_base_was_inherited():
    assert "inherited" in pdd.TIME_BASE_PROVENANCE
    assert "500 Hz" in pdd.TIME_BASE_PROVENANCE
    assert "Not re-measured" in pdd.TIME_BASE_PROVENANCE


# --- aggregation ------------------------------------------------------------

def test_primary_and_pooled_means_are_both_available(loaded):
    from fittsbench.conditions import condition_means

    trials, _ = loaded
    out = condition_means(trials)
    assert {"time_ms", "pooled_time_ms", "n_participants", "n_trials"} <= set(out.columns)
    assert (out["n_participants"] == 12).all()
    assert out["n_trials"].sum() == pdd.EXPECTED_TRAJECTORIES


def test_the_reported_mean_is_the_participant_weighted_one(loaded):
    """Trial counts here are nearly balanced so the two rules almost coincide.
    The test checks the loader reports the participant-weighted one regardless."""
    from fittsbench.conditions import condition_means

    trials, conds = loaded
    out = condition_means(trials).set_index("cond_id")
    reported = conds.set_index("cond_id")["time_ms"]
    assert reported.round(6).equals(out["time_ms"].reindex(reported.index).round(6))


def test_sensitivity_table_keeps_both_outcomes_and_aggregation_rules():
    from fittsbench.analysis import table_pdd_sensitivity

    table = table_pdd_sensitivity()
    assert len(table) == 16
    assert set(table["time_var"]) == {pdd.PRIMARY_TIME_VAR, pdd.SECONDARY_TIME_VAR}
    assert {"participant_weighted_ms", "pooled_trial_ms", "pooled_minus_primary_ms"} <= set(table)


# --- condition mapping ------------------------------------------------------

def test_pixel_geometry_maps_onto_the_committed_condition_table(loaded):
    _, conds = loaded
    frame = pdd.load_index_frame()
    pairs = set(zip(frame["Distance"].astype(int), frame["Width"].astype(int)))
    committed = set(zip(conds["distance_px"].astype(int), conds["width_px"].astype(int)))
    assert pairs == committed


def test_an_unrecognised_condition_pair_is_rejected():
    bogus = pd.DataFrame(
        {"User": [1], "Direction": ["right"], "Distance": [999], "Width": [7],
         "N0": [np.array([0])], "ndelta": [np.array([1])], "N1": [np.array([10])]}
    )
    with pytest.raises(DatasetUnavailable, match="condition"):
        pdd.explode_index_frame(bogus)


def test_a_missing_pickle_reports_where_to_put_it(tmp_path):
    with pytest.raises(DatasetUnavailable, match="PD-Dataset.pickle"):
        pdd.load_index_frame(tmp_path / "absent.pickle")


def test_a_wrong_shaped_pickle_is_rejected(tmp_path):
    path = tmp_path / "wrong.pickle"
    pd.DataFrame({"nope": [1]}).to_pickle(path)
    with pytest.raises(DatasetUnavailable, match="missing"):
        pdd.load_index_frame(path)


# --- gate -------------------------------------------------------------------

def test_gate_b_trials_passes_and_reports_the_generated_fit():
    out = gates.gate_b_pdd_trials()
    assert out["available"] is True
    assert out["n_participants"] == 12
    assert out["n_trajectories"] == 7732
    assert out["n_conditions"] == 8
    assert out["shannon_r"] > 0.99
    assert "inherited" in out["time_base_provenance"]


def test_gate_b_trials_fails_if_participants_go_missing(monkeypatch):
    real = pdd.load

    def short(*a, **k):
        trials, conds = real(*a, **k)
        return trials[trials["participant"] != "1"], conds

    monkeypatch.setattr(pdd, "load", short)
    with pytest.raises(GateFailure, match="participants"):
        gates.gate_b_pdd_trials()


def test_the_generated_fit_is_not_hard_coded_anywhere():
    """Plan section 15 forbids carrying a PDD regression as a constant. The
    value must come from the audited loader every time."""
    import pathlib

    for path in pathlib.Path("fittsbench").rglob("*.py"):
        text = path.read_text()
        for forbidden in ("41 + 98", "82 + 196", "44 + 194", "5.10 bits"):
            assert forbidden not in text, f"{path} hard-codes {forbidden!r}"
