import json

import pandas as pd
import pytest

from fittsbench import bench
from fittsbench._types import RunSpec
from fittsbench.llm import FakeProvider
from fittsbench.loaders import mackenzie

SCORED = ("A8W8", "A16W2")
GOOD = '{"predictions":[{"cond_id":"A8W8","time_ms":254},{"cond_id":"A16W2","time_ms":603}]}'


def _spec(**over):
    base = dict(
        dataset="mackenzie", task="time", time_var="mackenzie_mt",
        model="fake", n_anchors=0, anchor_cond_ids=(),
        scored_cond_ids=SCORED, split_seed=518, prompt_version="v1",
        prompt="predict two", repeat=1, protocol_version=1,
    )
    base.update(over)
    return RunSpec(**base)


@pytest.fixture(scope="module")
def conds():
    return {"mackenzie": mackenzie.load_conditions()}


# --- parsing ---------------------------------------------------------------

def test_parses_a_clean_reply():
    preds, status = bench.parse_response(GOOD, SCORED)
    assert status == "ok"
    assert {p.cond_id: p.value for p in preds} == {"A8W8": 254.0, "A16W2": 603.0}


def test_strips_code_fences_and_surrounding_prose():
    for text in (f"```json\n{GOOD}\n```", f"Sure!\n{GOOD}\nHope that helps."):
        assert bench.parse_response(text, SCORED)[1] == "ok"


def test_reordered_reply_is_accepted_because_ids_are_matched_not_positions():
    swapped = '{"predictions":[{"cond_id":"A16W2","time_ms":603},{"cond_id":"A8W8","time_ms":254}]}'
    preds, status = bench.parse_response(swapped, SCORED)
    assert status == "ok"
    # Order follows the requested order, not the reply order.
    assert [p.cond_id for p in preds] == list(SCORED)


def test_missing_condition_is_a_failure():
    short = '{"predictions":[{"cond_id":"A8W8","time_ms":254}]}'
    assert bench.parse_response(short, SCORED) == ((), "failed")


def test_invented_condition_id_is_a_failure():
    bogus = '{"predictions":[{"cond_id":"A8W8","time_ms":254},{"cond_id":"NOPE","time_ms":1}]}'
    assert bench.parse_response(bogus, SCORED) == ((), "failed")


def test_unparseable_text_is_a_failure_not_an_exception():
    assert bench.parse_response("I cannot predict that.", SCORED) == ((), "failed")


def test_error_task_converts_percent_to_proportion():
    text = '{"predictions":[{"cond_id":"A8W8","error_pct":4},{"cond_id":"A16W2","error_pct":12.5}]}'
    preds, status = bench.parse_response(text, SCORED, task="error")
    assert status == "ok"
    assert [p.value for p in preds] == pytest.approx([0.04, 0.125])


# --- execution -------------------------------------------------------------

def test_execute_writes_a_self_contained_record(tmp_path, conds):
    paths = bench.execute([_spec()], conds, root=tmp_path,
                          provider_factory=lambda m: FakeProvider([GOOD]))
    payload = json.loads(paths[0].read_text())
    assert payload["parse_status"] == "ok"
    assert payload["spec"]["prompt"] == "predict two"
    assert payload["spec"]["split_seed"] == 518
    assert payload["raw_text"] == GOOD
    assert len(payload["predictions"]) == 2
    # The geometry the model was shown travels with the record.
    assert {g["cond_id"] for g in payload["geometry"]} == set(SCORED)
    assert payload["timestamp_utc"].endswith("Z")


def test_execute_retries_once_with_a_repair_instruction(tmp_path, conds):
    provider = FakeProvider(["not json", GOOD])
    paths = bench.execute([_spec()], conds, root=tmp_path, provider_factory=lambda m: provider)
    assert json.loads(paths[0].read_text())["parse_status"] == "ok"
    assert len(provider.calls) == 2
    assert bench.REPAIR_SUFFIX in provider.calls[1]


def test_a_second_failure_is_still_recorded(tmp_path, conds):
    paths = bench.execute([_spec()], conds, root=tmp_path,
                          provider_factory=lambda m: FakeProvider(["nope", "still nope"]))
    payload = json.loads(paths[0].read_text())
    assert payload["parse_status"] == "failed"
    assert payload["raw_text"] == "still nope"


def test_provider_error_is_recorded_rather_than_crashing_the_matrix(tmp_path, conds):
    paths = bench.execute([_spec()], conds, root=tmp_path,
                          provider_factory=lambda m: FakeProvider([RuntimeError("503"),
                                                                   RuntimeError("503")]))
    payload = json.loads(paths[0].read_text())
    assert payload["parse_status"] == "error"
    assert "503" in payload["note"]


def test_one_failing_spec_does_not_stop_the_others(tmp_path, conds):
    provider = FakeProvider([RuntimeError("x"), RuntimeError("x"), GOOD])
    paths = bench.execute([_spec(repeat=1), _spec(repeat=2)], conds, root=tmp_path,
                          provider_factory=lambda m: provider)
    statuses = {json.loads(p.read_text())["parse_status"] for p in paths}
    assert len(paths) == 2 and statuses == {"error", "ok"}


def test_existing_record_is_skipped_because_runs_are_data(tmp_path, conds):
    spec = _spec()
    bench.execute([spec], conds, root=tmp_path, provider_factory=lambda m: FakeProvider([GOOD]))
    second = FakeProvider([])  # would raise if called
    bench.execute([spec], conds, root=tmp_path, provider_factory=lambda m: second)
    assert second.calls == []


def test_run_records_cannot_be_overwritten(tmp_path, conds):
    spec = _spec()
    path = bench.record_path(spec, tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("original")
    bench.execute([spec], conds, root=tmp_path, provider_factory=lambda m: FakeProvider([GOOD]))
    assert path.read_text() == "original"


def test_retry_failed_appends_a_new_attempt(tmp_path, conds):
    spec = _spec(protocol_version=2)
    bench.execute([spec], conds, root=tmp_path,
                  provider_factory=lambda m: FakeProvider([RuntimeError("503"), RuntimeError("503")]))
    retry = bench.retry_failed([spec], tmp_path)
    assert len(retry) == 1 and retry[0].attempt == 2
    bench.execute(retry, conds, root=tmp_path, provider_factory=lambda m: FakeProvider([GOOD]))
    assert len(list(tmp_path.rglob("*.json"))) == 2
    assert bench.retry_failed([spec], tmp_path) == []


# --- expansion -------------------------------------------------------------

def test_expand_excludes_anchors_from_the_scored_set(conds):
    anchors = {0: [], 3: ["A8W8", "A16W2", "A32W4"]}
    specs = bench.expand(dataset="mackenzie", conditions=conds["mackenzie"],
                         anchors_by_k=anchors, split_seed=518, models=["fake"],
                         versions=("v1",), repeats=1)
    by_k = {s.n_anchors: s for s in specs}
    assert set(by_k[3].anchor_cond_ids).isdisjoint(by_k[3].scored_cond_ids)
    assert len(by_k[3].scored_cond_ids) == 16 - 3
    assert len(by_k[0].scored_cond_ids) == 16


def test_expand_produces_one_spec_per_matrix_cell(conds):
    specs = bench.expand(dataset="mackenzie", conditions=conds["mackenzie"],
                         anchors_by_k={0: [], 3: ["A8W8", "A16W2", "A32W4"]},
                         split_seed=518, models=["m1", "m2"], versions=("v1", "v2"),
                         repeats=3)
    assert len(specs) == 2 * 2 * 2 * 3  # k x version x model x repeat
    assert len({s.run_id for s in specs}) == len(specs)


def test_record_path_encodes_the_matrix_cell(tmp_path):
    spec = _spec(n_anchors=3, prompt_version="v2", repeat=2, model="claude-opus-5")
    path = bench.record_path(spec, root=tmp_path)
    assert path.parent.name == "claude-opus-5"
    assert path.name == f"time-k3-v2-r2-a1-{spec.run_id}.json"


def test_pdd_run_records_inherited_500hz_provenance(tmp_path):
    from fittsbench.loaders import pdd

    conds = {"pdd": pdd.load_conditions()}
    scored = tuple(conds["pdd"]["cond_id"].iloc[:2])
    good = '{"predictions":[' + ",".join(
        f'{{"cond_id":"{c}","time_ms":500}}' for c in scored
    ) + "]}"
    spec = _spec(dataset="pdd", time_var=pdd.PRIMARY_TIME_VAR,
                 scored_cond_ids=scored, protocol_version=2)
    [path] = bench.execute([spec], conds, root=tmp_path,
                           provider_factory=lambda m: FakeProvider([good]))
    payload = json.loads(path.read_text())
    assert "500 Hz" in payload["time_base_provenance"]
    assert payload["spec"]["cell_id"] == spec.cell_id


def test_model_names_with_separators_do_not_create_nested_directories(tmp_path):
    path = bench.record_path(_spec(model="vendor:model/v2"), root=tmp_path)
    rel = str(path.relative_to(tmp_path))
    assert ":" not in rel and "model/v2" not in rel
