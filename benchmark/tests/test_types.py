import numpy as np
import pandas as pd
import pytest

from fittsbench._types import (
    CONDITION_COLS,
    TIME_VARS,
    TRIAL_COLS,
    DatasetUnavailable,
    GateFailure,
    Prediction,
    RunSpec,
    validate,
)


def _condition_frame():
    return pd.DataFrame(
        {
            "dataset": ["mackenzie"], "cond_id": ["A32W8"], "distance": [32.0],
            "width": [8.0], "geom_units": ["experimental_units"], "distance_px": [256.0],
            "width_px": [64.0], "id_fitts": [3.0], "id_shannon": [2.321928],
            "nominal_id": [3.0], "time_ms": [501.0], "time_var": ["mackenzie_mt"],
            "err_rate": [0.006], "n": [pd.NA], "source": ["mackenzie1992_gi_table1"],
        }
    )


def test_validate_accepts_and_orders_a_condition_frame():
    df = validate(_condition_frame(), CONDITION_COLS, "conditions")
    assert list(df.columns) == list(CONDITION_COLS)
    assert str(df["n"].dtype) == "Int64"


def test_validate_reorders_scrambled_columns():
    scrambled = _condition_frame()[list(CONDITION_COLS)[::-1]]
    assert list(validate(scrambled, CONDITION_COLS, "c").columns) == list(CONDITION_COLS)


def test_validate_names_every_missing_column_at_once():
    df = _condition_frame().drop(columns=["id_fitts", "distance_px"])
    with pytest.raises(ValueError) as exc:
        validate(df, CONDITION_COLS, "conditions")
    assert "id_fitts" in str(exc.value) and "distance_px" in str(exc.value)


def test_schema_keeps_both_id_formulations_separately():
    # The plan forbids a table that does not name its formulation, which is
    # only possible if both are carried.
    assert "id_fitts" in CONDITION_COLS and "id_shannon" in CONDITION_COLS


def test_schema_carries_units_and_pixel_geometry():
    for col in ("geom_units", "distance_px", "width_px"):
        assert col in CONDITION_COLS


def test_every_condition_names_its_dependent_variable():
    assert "time_var" in CONDITION_COLS
    assert "pdd_click_to_click" in TIME_VARS
    # The plan forbids calling the PDD interval "movement time".
    assert not any("movement_time" in v for v in TIME_VARS)


def test_trial_schema_supports_participant_level_aggregation():
    for col in ("participant", "cond_id", "time_ms", "time_var"):
        assert col in TRIAL_COLS


def _spec(**over):
    base = dict(
        dataset="mackenzie", task="time", time_var="mackenzie_mt",
        model="claude-opus-5", n_anchors=3,
        anchor_cond_ids=("A8W8",), scored_cond_ids=("A16W2", "A32W4"),
        split_seed=518, prompt_version="v1", prompt="predict", repeat=1,
        protocol_version=1,
    )
    base.update(over)
    return RunSpec(**base)


def test_run_id_is_stable_and_depends_on_repeat():
    assert _spec().run_id == _spec().run_id
    assert _spec(repeat=1).run_id != _spec(repeat=2).run_id
    assert len(_spec().run_id) == 12


def test_run_id_depends_on_prompt_and_on_anchors():
    assert _spec(prompt="one").run_id != _spec(prompt="two").run_id
    assert _spec(anchor_cond_ids=("A8W8",)).run_id != _spec(anchor_cond_ids=("A8W4",)).run_id


def test_run_id_depends_on_the_split_seed():
    # A different pre-registered split is a different experiment.
    assert _spec(split_seed=518).run_id != _spec(split_seed=519).run_id


def test_prediction_is_keyed_by_condition_id_and_frozen():
    p = Prediction(cond_id="A8W8", value=254.0)
    assert hash(p)
    with pytest.raises(Exception):
        p.value = 1.0


def test_exceptions_are_distinct_and_catchable():
    assert issubclass(DatasetUnavailable, Exception)
    assert issubclass(GateFailure, Exception)
    assert not issubclass(GateFailure, DatasetUnavailable)
