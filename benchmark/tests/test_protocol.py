import json

import pytest

from fittsbench._types import GateFailure
from fittsbench.protocol import build_manifest, load_manifest, write_manifest
from fittsbench.prompts import PROTOCOL_VERSION


def test_protocol_freezes_models_and_every_prompt(tmp_path):
    models = ["alpha/a", "beta/b", "gamma/c", "delta/d"]
    payload = build_manifest(models, "alpha/a", "beta/b")
    assert payload["protocol_version"] == PROTOCOL_VERSION
    assert payload["core_models"] == models
    assert len(payload["prompt_sha256"]) == 21
    path = write_manifest(payload, tmp_path / "protocol.json")
    assert load_manifest(path) == payload


def test_protocol_manifest_is_immutable(tmp_path):
    payload = build_manifest(["alpha/a", "beta/b"], "alpha/a", "beta/b")
    path = write_manifest(payload, tmp_path / "protocol.json")
    changed = json.loads(json.dumps(payload))
    changed["core_models"].reverse()
    with pytest.raises(GateFailure, match="refusing to rewrite"):
        write_manifest(changed, path)


def test_protocol_rejects_models_outside_the_core_pair():
    with pytest.raises(ValueError, match="selected from"):
        build_manifest(["alpha/a", "beta/b"], "vendor/c", "alpha/a")


def test_protocol_requires_different_model_providers():
    with pytest.raises(ValueError, match="at least two providers"):
        build_manifest(["vendor/a", "vendor/b"], "vendor/a", "vendor/a")
