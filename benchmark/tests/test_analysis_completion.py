import json

from fittsbench import bench
from fittsbench.analysis import build_predictions, table2_rq1
from fittsbench._types import RunSpec
from fittsbench.llm import FakeProvider
from fittsbench.loaders import mackenzie
from fittsbench.prompts import PROTOCOL_VERSION


def _spec(repeat):
    return RunSpec(
        dataset="mackenzie", task="time", time_var="mackenzie_mt", model="fake-v2",
        n_anchors=0, anchor_cond_ids=(), scored_cond_ids=("A8W8", "A16W2"),
        split_seed=518, prompt_version="v1", prompt="predict", repeat=repeat,
        protocol_version=PROTOCOL_VERSION,
    )


def test_tables_exclude_a_configuration_until_all_three_calls_succeed(tmp_path):
    conditions = {"mackenzie": mackenzie.load_conditions()}
    good = '{"predictions":[{"cond_id":"A8W8","time_ms":254},' \
           '{"cond_id":"A16W2","time_ms":603}]}'
    bench.execute([_spec(1), _spec(2)], conditions, root=tmp_path,
                  provider_factory=lambda m: FakeProvider([good]))
    pred = build_predictions(tmp_path, conditions)
    assert table2_rq1(pred, conditions).empty

    bench.execute([_spec(3)], conditions, root=tmp_path,
                  provider_factory=lambda m: FakeProvider([good]))
    pred = build_predictions(tmp_path, conditions)
    row = table2_rq1(pred, conditions).iloc[0]
    assert row["n_repeats"] == 3


def test_latest_append_only_attempt_is_used(tmp_path):
    conditions = {"mackenzie": mackenzie.load_conditions()}
    bad = FakeProvider([RuntimeError("503"), RuntimeError("503")])
    bench.execute([_spec(1)], conditions, root=tmp_path, provider_factory=lambda m: bad)
    [retry] = bench.retry_failed([_spec(1)], tmp_path)
    good = '{"predictions":[{"cond_id":"A8W8","time_ms":300},' \
           '{"cond_id":"A16W2","time_ms":600}]}'
    bench.execute([retry], conditions, root=tmp_path,
                  provider_factory=lambda m: FakeProvider([good]))
    pred = build_predictions(tmp_path, conditions)
    assert pred["attempt"].unique().tolist() == [2]
    assert set(pred["parse_status"]) == {"ok"}

