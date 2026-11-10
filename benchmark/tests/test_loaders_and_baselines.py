import numpy as np
import pandas as pd
import pytest

from fittsbench import baselines
from fittsbench._types import CONDITION_COLS, DatasetUnavailable
from fittsbench.loaders import all_conditions, load_dataset, mackenzie, pdd, survey
from fittsbench.metrics import mae


# --- loaders ----------------------------------------------------------------

def test_mackenzie_loads_sixteen_conditions_in_schema():
    conds = mackenzie.load_conditions()
    assert len(conds) == 16
    assert list(conds.columns) == list(CONDITION_COLS)
    assert (conds["time_var"] == "mackenzie_mt").all()
    assert (conds["geom_units"] == "experimental_units").all()


def test_mackenzie_error_rate_is_a_proportion():
    conds = mackenzie.load_conditions()
    assert conds["err_rate"].between(0.0, 1.0).all()
    assert conds["err_rate"].max() == pytest.approx(0.099)   # 9.9% printed


def test_mackenzie_pixel_geometry_uses_the_published_footnote():
    # "experimental units; 1 unit = 8 pixels"
    conds = mackenzie.load_conditions()
    assert (conds["distance_px"] == conds["distance"] * 8).all()


def test_pdd_conditions_load_without_the_trajectories():
    conds = pdd.load_conditions()
    assert len(conds) == 8
    assert conds["time_ms"].isna().all()          # no human times yet
    assert conds["distance"].notna().all()        # but geometry is present


def test_pdd_trials_load_or_explain_themselves():
    """The pickle is a downloaded artifact and is gitignored, so both states
    are legitimate. What must never happen is an obscure failure."""
    try:
        trials, conds = pdd.load()
    except DatasetUnavailable as exc:
        reason = str(exc)
        assert "data/pdd" in reason
        assert "PD-Dataset.pickle" in reason
    else:
        assert len(trials) > 0
        assert conds["time_ms"].notna().all()


def test_survey_separates_datasets_with_times_from_reasoned_absences():
    with_times, reasons = survey()
    assert "mackenzie" in with_times
    # PDD sits in exactly one bucket, and if it is absent the reason is usable.
    assert ("pdd" in with_times) != ("pdd" in reasons)
    if "pdd" in reasons:
        assert "PD-Dataset.pickle" in reasons["pdd"]
    assert set(with_times) | set(reasons) == {"mackenzie", "pdd"}


def test_survey_never_raises():
    survey()  # must not raise even though pdd is unavailable


def test_all_conditions_returns_metadata_for_every_dataset():
    conds = all_conditions()
    assert set(conds) == {"mackenzie", "pdd"}


def test_unknown_dataset_is_a_clear_error():
    with pytest.raises(KeyError, match="henze"):
        load_dataset("henze")


def test_pdd_time_variables_are_named_not_called_movement_time():
    assert pdd.PRIMARY_TIME_VAR == "pdd_click_to_click"
    assert pdd.SECONDARY_TIME_VAR == "pdd_threshold_onset_to_click"


def test_pdd_trials_from_indices_uses_the_right_span():
    frame = pd.DataFrame(
        {"participant": ["p1"], "cond_id": ["ID4_D212"], "N0": [0], "ndelta": [50], "N1": [250]}
    )
    primary = pdd.trials_from_indices(frame, pdd.PRIMARY_TIME_VAR)
    secondary = pdd.trials_from_indices(frame, pdd.SECONDARY_TIME_VAR)
    assert primary["time_ms"].iloc[0] == pytest.approx(500.0)      # (250-0)*2
    assert secondary["time_ms"].iloc[0] == pytest.approx(400.0)    # (250-50)*2
    assert secondary["time_ms"].iloc[0] < primary["time_ms"].iloc[0]


def test_pdd_rejects_an_unknown_time_variable():
    frame = pd.DataFrame({"participant": ["p"], "cond_id": ["c"], "N0": [0],
                          "ndelta": [1], "N1": [2]})
    with pytest.raises(ValueError, match="time_var"):
        pdd.trials_from_indices(frame, "pure_movement_time")


# --- baselines --------------------------------------------------------------

@pytest.fixture(scope="module")
def mack():
    return mackenzie.load_conditions()


def test_full_fit_reproduces_the_shannon_gate_values(mack):
    f = baselines.full_fit(mack)
    assert f.a == pytest.approx(81.365, abs=0.01)
    assert f.b == pytest.approx(172.836, abs=0.01)


def test_same_anchor_fit_uses_only_the_anchors_it_was_given(mack):
    anchors = ["A8W8", "A64W1"]
    fit = baselines.same_anchor_fit(mack, anchors)
    rows = mack[mack["cond_id"].isin(anchors)]
    # Two points determine a line exactly, so it must pass through both.
    assert baselines.predict(fit, rows) == pytest.approx(rows["time_ms"].to_numpy(), abs=1e-6)


def test_same_anchor_fit_differs_from_the_full_fit(mack):
    # If these coincided, the "same-anchor" baseline would not be measuring
    # what RQ2 asks about.
    assert baselines.same_anchor_fit(mack, ["A8W4", "A32W2"]).b != pytest.approx(
        baselines.full_fit(mack).b
    )


def test_one_anchor_cannot_identify_a_line(mack):
    with pytest.raises(ValueError, match="at least 2"):
        baselines.same_anchor_fit(mack, ["A8W8"])


def test_interpolation_returns_nan_outside_the_anchor_range(mack):
    anchors = ["A8W4", "A32W2"]          # Shannon IDs ~1.58 and ~4.09
    out = baselines.interpolate(mack, anchors, mack)
    ids = mack["id_shannon"].to_numpy(float)
    lo, hi = mack[mack["cond_id"].isin(anchors)]["id_shannon"].agg(["min", "max"])
    assert np.isnan(out[ids < lo]).all()
    assert np.isnan(out[ids > hi]).all()
    assert np.isfinite(out[(ids >= lo) & (ids <= hi)]).all()


def test_admissible_sets_spread_across_difficulty_levels(mack):
    sets = baselines.admissible_anchor_sets(mack, 3)
    level = mack.set_index("cond_id")["nominal_id"]
    assert sets
    for combo in sets:
        assert len({level[c] for c in combo}) == 3


def test_split_sensitivity_places_the_chosen_split_in_the_distribution(mack):
    from fittsbench.splits import load_splits

    anchors = load_splits()["datasets"]["mackenzie"]["anchors"]["3"]
    out = baselines.split_sensitivity(mack, 3, anchors)
    assert out["n_splits"] > 1
    assert out["min_mae"] <= out["chosen_mae"] <= out["max_mae"]
    assert 0.0 <= out["percentile_of_chosen"] <= 100.0


def test_split_sensitivity_chosen_score_matches_a_direct_computation(mack):
    from fittsbench.splits import load_splits

    anchors = load_splits()["datasets"]["mackenzie"]["anchors"]["3"]
    held = mack[~mack["cond_id"].isin(anchors)]
    direct = mae(held["time_ms"], baselines.predict(baselines.same_anchor_fit(mack, anchors), held))
    assert baselines.split_sensitivity(mack, 3, anchors)["chosen_mae"] == pytest.approx(direct)
