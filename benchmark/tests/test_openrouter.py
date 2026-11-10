"""Routing, response capture and parallel execution. All offline."""

import json
import threading

import pandas as pd
import pytest

from fittsbench import bench, llm
from fittsbench._types import RunSpec
from fittsbench.llm import (
    AnthropicProvider,
    OpenAIProvider,
    OpenRouterProvider,
    _openai_content,
    _reasoning_config,
    credential_var,
    extract_provider,
    get_provider,
    response_envelope,
)
from fittsbench.loaders import mackenzie

SCORED = ("A8W8", "A16W2")
GOOD = '{"predictions":[{"cond_id":"A8W8","time_ms":254},{"cond_id":"A16W2","time_ms":603}]}'


def _spec(**over):
    base = dict(
        dataset="mackenzie", task="time", time_var="mackenzie_mt", model="fake",
        n_anchors=0, anchor_cond_ids=(), scored_cond_ids=SCORED, split_seed=518,
        prompt_version="v1", prompt="predict two", repeat=1, protocol_version=1,
    )
    base.update(over)
    return RunSpec(**base)


@pytest.fixture(scope="module")
def conds():
    return {"mackenzie": mackenzie.load_conditions()}


# --- routing ----------------------------------------------------------------

@pytest.mark.parametrize(
    "model,cls",
    [
        ("anthropic/claude-sonnet-4.5", OpenRouterProvider),
        ("openai/gpt-5", OpenRouterProvider),
        ("google/gemini-2.5-pro", OpenRouterProvider),
        ("meta-llama/llama-3.3-70b-instruct", OpenRouterProvider),
        ("claude-opus-5", AnthropicProvider),
        ("gpt-5", OpenAIProvider),
    ],
)
def test_a_slash_means_openrouter(model, cls):
    """OpenRouter namespaces every slug with a '/', and neither first-party API
    does, so the shape of the string is enough to route it."""
    assert isinstance(get_provider(model), cls)


def test_the_openrouter_slug_is_kept_verbatim():
    p = get_provider("anthropic/claude-sonnet-4.5")
    assert p.model_id == "anthropic/claude-sonnet-4.5"
    assert p.name == "openrouter"


def test_credential_var_follows_the_same_routing():
    assert credential_var("anthropic/claude-sonnet-4.5") == "OPENROUTER_API_KEY"
    assert credential_var("claude-opus-5") == "ANTHROPIC_API_KEY"
    assert credential_var("gpt-5") == "OPENAI_API_KEY"


def test_missing_credentials_names_the_openrouter_variable(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert llm.missing_credentials("anthropic/claude-sonnet-4.5") == "OPENROUTER_API_KEY"
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    assert llm.missing_credentials("anthropic/claude-sonnet-4.5") is None


def test_pinning_a_non_openrouter_model_is_rejected():
    """Provider pinning is an OpenRouter routing feature. Silently ignoring it
    would let a run believe it was pinned when it was not."""
    with pytest.raises(ValueError, match="OpenRouter"):
        get_provider("claude-opus-5", pin={"only": ["anthropic"]})


def test_pin_is_carried_onto_the_provider():
    pin = {"only": ["anthropic"], "allow_fallbacks": False}
    assert get_provider("anthropic/claude-sonnet-4.5", pin=pin).pin == pin


def test_openrouter_models_use_a_bounded_reasoning_effort():
    assert _reasoning_config("qwen/qwen3.8-max-0902") == {
        "effort": "low", "exclude": True,
    }
    assert _reasoning_config("openai/gpt-5.6-sol") == {
        "effort": "low", "exclude": True,
    }
    assert _reasoning_config("gpt-5.6-sol") is None


def test_empty_model_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        get_provider("")


# --- response capture -------------------------------------------------------

class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def model_dump(self, exclude_none=True):
        return dict(self._payload)


def test_envelope_keeps_everything_except_the_generated_text():
    resp = _Resp({
        "id": "gen-1", "model": "anthropic/claude-sonnet-4.5", "object": "chat.completion",
        "choices": [{"message": {"content": "secret"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "cost": 0.0012},
        "system_fingerprint": "fp_1",
    })
    env = response_envelope(resp)
    assert "choices" not in env                    # the text lives in raw_text
    assert env["usage"]["cost"] == 0.0012          # cost metadata is retained
    assert env["system_fingerprint"] == "fp_1"


def test_the_served_model_is_named_so_it_cannot_shadow_the_request():
    """Merged into the request params, a bare "model" key would overwrite the
    requested slug and lose the distinction the protocol depends on."""
    env = response_envelope(_Resp({"model": "anthropic/claude-opus-5-20260101"}))
    assert env["served_model"] == "anthropic/claude-opus-5-20260101"
    assert "model" not in env


def test_envelope_survives_an_object_without_model_dump():
    assert response_envelope(object()) == {}


def test_vision_content_embeds_the_frozen_local_image(tmp_path):
    path = tmp_path / "condition.png"
    path.write_bytes(b"png bytes")
    content = _openai_content("predict", [str(path)])
    assert content[0] == {"type": "text", "text": "predict"}
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_provider_is_extracted_from_a_top_level_field():
    assert extract_provider({"provider": "Anthropic"}) == "Anthropic"


def test_provider_is_extracted_from_openrouter_metadata():
    assert extract_provider({"openrouter_metadata": {"provider": "Fireworks"}}) == "Fireworks"


def test_provider_is_extracted_from_a_single_available_endpoint():
    payload = {"openrouter_metadata": {"endpoints": {"available": [{"provider": "Together"}]}}}
    assert extract_provider(payload) == "Together"


def test_provider_extraction_declines_to_guess_between_several_endpoints():
    """With more than one candidate there is no basis for choosing, so the
    field is left empty rather than filled with a plausible wrong answer."""
    payload = {"openrouter_metadata": {"endpoints": {"available": [
        {"provider": "A"}, {"provider": "B"}]}}}
    assert extract_provider(payload) == ""


def test_provider_extraction_returns_empty_when_absent():
    assert extract_provider({}) == ""
    assert extract_provider({"openrouter_metadata": {}}) == ""


# --- parallel execution -----------------------------------------------------

class _ThreadSafeProvider:
    """Records which thread served each call, so concurrency is observable."""

    name = "fake"
    model_id = "fake-0"

    def __init__(self):
        self.threads = set()
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, prompt, max_tokens=4096):
        from fittsbench._types import Usage

        with self._lock:
            self.calls += 1
            self.threads.add(threading.get_ident())
        return GOOD, Usage(1, 1, 0.0), {"model": "fake-0"}


def test_parallel_and_sequential_produce_the_same_records(tmp_path, conds):
    specs = [_spec(repeat=i) for i in range(1, 7)]
    seq = tmp_path / "seq"
    par = tmp_path / "par"
    for root, workers in ((seq, 1), (par, 4)):
        bench.execute(specs, conds, root=root, workers=workers,
                      provider_factory=lambda m: _ThreadSafeProvider())
    names = lambda d: sorted(p.name for p in d.rglob("*.json"))
    assert names(seq) == names(par)
    assert len(names(par)) == 6


def test_returned_paths_follow_spec_order_not_completion_order(tmp_path, conds):
    specs = [_spec(repeat=i) for i in range(1, 6)]
    paths = bench.execute(specs, conds, root=tmp_path, workers=4,
                          provider_factory=lambda m: _ThreadSafeProvider())
    assert [p.name for p in paths] == [
        bench.record_path(s, tmp_path).name for s in specs
    ]


def test_more_than_one_thread_is_actually_used(tmp_path, conds):
    shared = _ThreadSafeProvider()
    bench.execute([_spec(repeat=i) for i in range(1, 9)], conds, root=tmp_path,
                  workers=4, provider_factory=lambda m: shared)
    assert shared.calls == 8
    assert len(shared.threads) > 1, "workers>1 should not run everything on one thread"


def test_parallel_runs_still_skip_existing_records(tmp_path, conds):
    specs = [_spec(repeat=i) for i in range(1, 5)]
    bench.execute(specs, conds, root=tmp_path, workers=4,
                  provider_factory=lambda m: _ThreadSafeProvider())
    second = _ThreadSafeProvider()
    bench.execute(specs, conds, root=tmp_path, workers=4,
                  provider_factory=lambda m: second)
    assert second.calls == 0


def test_one_failing_cell_does_not_stop_a_parallel_run(tmp_path, conds):
    class Flaky:
        name, model_id = "fake", "fake-0"

        def __init__(self, fail):
            self.fail = fail

        def complete(self, prompt, max_tokens=4096):
            from fittsbench._types import Usage

            if self.fail:
                raise RuntimeError("503")
            return GOOD, Usage(1, 1, 0.0), {}

    specs = [_spec(repeat=i) for i in range(1, 5)]
    paths = bench.execute(
        specs, conds, root=tmp_path, workers=4,
        provider_factory=lambda m: Flaky(fail=False),
    )
    assert len(paths) == 4
    statuses = {json.loads(p.read_text())["parse_status"] for p in paths}
    assert statuses == {"ok"}


def test_served_model_reaches_the_run_record(tmp_path, conds):
    class Substituting:
        name, model_id = "openrouter", "anthropic/claude-sonnet-4.5"

        def complete(self, prompt, max_tokens=4096):
            from fittsbench._types import Usage

            # The router answered with a different model than the slug asked for.
            return GOOD, Usage(1, 1, 0.0), {
                "model": "anthropic/claude-sonnet-4.5",
                "served_model": "anthropic/claude-sonnet-4.5-20250101",
                "served_provider": "Anthropic",
            }

    paths = bench.execute([_spec(model="anthropic/claude-sonnet-4.5")], conds,
                          root=tmp_path, provider_factory=lambda m: Substituting())
    payload = json.loads(paths[0].read_text())
    assert payload["provider"] == "openrouter"
    assert payload["model_params"]["served_model"].endswith("20250101")
    assert payload["model_params"]["served_provider"] == "Anthropic"


def test_records_are_written_as_cells_complete_not_at_the_end(tmp_path, conds):
    """A long paid run that dies near the end must keep what it already bought.

    The provider asserts that earlier cells are already on disk by the time a
    later one runs, which only holds if writing happens per cell.
    """
    root = tmp_path / "runs"
    seen_on_disk = []

    class Watcher:
        name, model_id = "fake", "fake-0"

        def complete(self, prompt, max_tokens=4096):
            from fittsbench._types import Usage

            seen_on_disk.append(len(list(root.rglob("*.json"))))
            return GOOD, Usage(1, 1, 0.0), {}

    specs = [_spec(repeat=i) for i in range(1, 6)]
    bench.execute(specs, conds, root=root, workers=1,
                  provider_factory=lambda m: Watcher())
    # The first call sees nothing; by the last, earlier records exist.
    assert seen_on_disk[0] == 0
    assert seen_on_disk[-1] >= 3, f"expected earlier records on disk, saw {seen_on_disk}"
