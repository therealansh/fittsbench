import json

import pytest

from fittsbench._types import GateFailure
from fittsbench.loaders import all_conditions
from fittsbench.splits import (
    ANCHOR_COUNTS,
    SEED,
    build_splits,
    select_anchors,
    verify_splits,
    write_splits,
)


@pytest.fixture(scope="module")
def conds():
    return all_conditions()


@pytest.fixture(scope="module")
def splits(conds):
    return build_splits(conds)


def test_anchor_counts_match_the_pre_registered_ks(splits):
    for name, entry in splits["datasets"].items():
        assert sorted(int(k) for k in entry["anchors"]) == sorted(ANCHOR_COUNTS)
        for k, ids in entry["anchors"].items():
            assert len(ids) == int(k), name


def test_sets_are_nested_so_the_calibration_curve_is_interpretable(splits):
    # Without nesting, "more anchors" would be confounded with "different
    # anchors" and RQ2 would not be answerable.
    for name, entry in splits["datasets"].items():
        a1, a3, a5 = (set(entry["anchors"][k]) for k in ("1", "3", "5"))
        assert a1 <= a3 <= a5, name


def test_pdd_three_anchor_set_spans_three_distinct_difficulty_levels(conds, splits):
    level = conds["pdd"].set_index("cond_id")["nominal_id"]
    chosen = splits["datasets"]["pdd"]["anchors"]["3"]
    assert len({level[c] for c in chosen}) == 3


def test_pdd_five_anchor_set_covers_all_four_nominal_ids(conds, splits):
    level = conds["pdd"].set_index("cond_id")["nominal_id"]
    chosen = splits["datasets"]["pdd"]["anchors"]["5"]
    assert {level[c] for c in chosen} == {2.0, 4.0, 6.0, 8.0}


def test_mackenzie_anchors_span_the_difficulty_range(conds, splits):
    ids = conds["mackenzie"].set_index("cond_id")["id_shannon"]
    chosen = splits["datasets"]["mackenzie"]["anchors"]["3"]
    picked = sorted(ids[c] for c in chosen)
    # The chosen anchors must reach both ends of the observed range, otherwise
    # a same-anchor regression is extrapolating over most of the table.
    assert picked[0] == pytest.approx(ids.min())
    assert picked[-1] == pytest.approx(ids.max())


def test_selection_is_deterministic_for_a_given_seed(conds):
    for name, frame in conds.items():
        assert select_anchors(frame, 3, SEED) == select_anchors(frame, 3, SEED)


def test_a_different_seed_can_change_the_tie_breaks(conds):
    # The seed only breaks ties, so it need not change every dataset; it must
    # at least be wired through rather than ignored.
    changed = any(
        select_anchors(frame, 5, SEED) != select_anchors(frame, 5, SEED + 1)
        for frame in conds.values()
    )
    assert changed


def test_zero_anchors_is_the_empty_set(conds):
    assert select_anchors(conds["mackenzie"], 0) == []


def test_asking_for_more_anchors_than_conditions_is_an_error(conds):
    with pytest.raises(ValueError, match="anchors"):
        select_anchors(conds["pdd"], 99)


def test_verify_rejects_a_broken_nesting():
    bad = {
        "seed": 518,
        "datasets": {
            "x": {
                "anchors": {"1": ["a"], "3": ["b", "c", "d"], "5": ["b", "c", "d", "e", "f"]},
                "all_cond_ids": list("abcdef"),
            }
        },
    }
    with pytest.raises(GateFailure, match="not nested"):
        verify_splits(bad)


def test_verify_rejects_an_anchor_that_is_not_in_the_dataset():
    bad = {
        "seed": 518,
        "datasets": {"x": {"anchors": {"1": ["zzz"]}, "all_cond_ids": ["a"]}},
    }
    with pytest.raises(GateFailure, match="not in dataset"):
        verify_splits(bad)


def test_verify_rejects_duplicate_anchors():
    bad = {
        "seed": 518,
        "datasets": {"x": {"anchors": {"3": ["a", "a", "b"]}, "all_cond_ids": list("ab")}},
    }
    with pytest.raises(GateFailure, match="duplicates"):
        verify_splits(bad)


def test_written_file_round_trips_and_records_the_seed(tmp_path, splits):
    path = write_splits(splits, tmp_path / "anchors.json")
    payload = json.loads(path.read_text())
    assert payload["seed"] == SEED
    verify_splits(payload)


def test_frozen_split_refuses_a_changed_payload(tmp_path, splits):
    path = write_splits(splits, tmp_path / "anchors.json")
    changed = json.loads(json.dumps(splits))
    changed["seed"] = 999
    with pytest.raises(GateFailure, match="refusing to rewrite"):
        write_splits(changed, path)


def test_the_committed_split_file_is_valid():
    # The frozen file in data/splits is what every run cites, so it is checked
    # here rather than only when a run happens to read it.
    from fittsbench.splits import load_splits

    verify_splits(load_splits())
