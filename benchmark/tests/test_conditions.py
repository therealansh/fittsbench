import numpy as np
import pandas as pd
import pytest

from fittsbench.conditions import condition_means, equal_id_pairs, participant_means
from fittsbench.loaders import pdd


def _trials():
    """Two participants, unequal trial counts, on one condition.

    p01 contributes 4 fast trials, p02 contributes 1 slow trial. The two
    aggregation rules therefore disagree, which is the whole reason the plan
    specifies which one is primary.
    """
    rows = [("p01", 400.0), ("p01", 410.0), ("p01", 390.0), ("p01", 400.0), ("p02", 800.0)]
    return pd.DataFrame(
        {
            "dataset": ["pdd"] * 5,
            "participant": [r[0] for r in rows],
            "cond_id": ["ID4_D212"] * 5,
            "time_ms": [r[1] for r in rows],
            "time_var": ["pdd_click_to_click"] * 5,
        }
    )


def test_participant_means_collapse_each_participant_first():
    pm = participant_means(_trials()).set_index("participant")["participant_mean_ms"]
    assert pm["p01"] == pytest.approx(400.0)
    assert pm["p02"] == pytest.approx(800.0)


def test_primary_mean_weights_participants_equally():
    # Equal weighting gives (400 + 800) / 2 = 600.
    out = condition_means(_trials())
    assert out["time_ms"].iloc[0] == pytest.approx(600.0)


def test_pooled_mean_differs_and_is_reported_separately():
    # Pooling every trial gives (400+410+390+400+800)/5 = 480, which is pulled
    # toward the participant who contributed more trials. If these two were
    # ever equal on this fixture the test would not be testing anything.
    out = condition_means(_trials())
    assert out["pooled_time_ms"].iloc[0] == pytest.approx(480.0)
    assert out["time_ms"].iloc[0] != pytest.approx(out["pooled_time_ms"].iloc[0])


def test_counts_distinguish_participants_from_trials():
    out = condition_means(_trials())
    assert out["n_participants"].iloc[0] == 2
    assert out["n_trials"].iloc[0] == 5


def test_the_two_rules_agree_when_trial_counts_are_balanced():
    balanced = _trials()[_trials()["participant"] == "p01"].copy()
    balanced.loc[balanced.index[:2], "participant"] = "p02"
    out = condition_means(balanced)
    assert out["time_ms"].iloc[0] == pytest.approx(out["pooled_time_ms"].iloc[0])


def test_conditions_and_time_vars_do_not_get_mixed():
    a = _trials()
    b = _trials().assign(time_var="pdd_threshold_onset_to_click", time_ms=lambda d: d["time_ms"] - 150)
    out = condition_means(pd.concat([a, b]))
    assert len(out) == 2
    assert set(out["time_var"]) == {"pdd_click_to_click", "pdd_threshold_onset_to_click"}


def test_equal_id_pairs_finds_the_pdd_pairs():
    pairs = equal_id_pairs(pdd.load_conditions())
    # Four nominal IDs, two conditions each, so exactly one pair per ID.
    assert len(pairs) == 4
    for a, b in pairs:
        assert a != b


def test_equal_id_pairs_is_empty_without_nominal_ids():
    conds = pdd.load_conditions().copy()
    conds["nominal_id"] = np.nan
    assert equal_id_pairs(conds) == []
