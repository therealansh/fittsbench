"""Freeze the paid protocol and model identities before any current-protocol call."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from fittsbench._types import GateFailure
from fittsbench.loaders import all_conditions
from fittsbench.prompts import PROTOCOL_VERSION, PROMPT_VERSIONS, RQ3_REPRESENTATIONS, render, render_rq3
from fittsbench.splits import load_splits

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / f"protocol_v{PROTOCOL_VERSION}.json"


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_hashes() -> dict[str, str]:
    conditions = all_conditions()
    splits = load_splits()
    hashes = {}
    for dataset in ("mackenzie", "pdd"):
        frame = conditions[dataset]
        for k in (0, 1, 3, 5):
            anchor_ids = splits["datasets"][dataset]["anchors"].get(str(k), [])
            anchors = frame[frame["cond_id"].isin(anchor_ids)]
            scored = frame[~frame["cond_id"].isin(anchor_ids)]
            for version in PROMPT_VERSIONS:
                hashes[f"time:{dataset}:k{k}:{version}"] = _hash(
                    render(dataset=dataset, task="time", conditions=scored,
                           anchors=anchors, version=version)
                )
    mackenzie = conditions["mackenzie"]
    for version in PROMPT_VERSIONS:
        hashes[f"error:mackenzie:k0:{version}"] = _hash(
            render(dataset="mackenzie", task="error", conditions=mackenzie,
                   anchors=mackenzie.iloc[0:0], version=version)
        )
    for representation in RQ3_REPRESENTATIONS:
        hashes[f"rq3:pdd:{representation}"] = _hash(
            render_rq3(conditions["pdd"].sort_values("cond_id"), representation)
        )
    return hashes


def build_manifest(core_models: list[str], vision_model: str, error_model: str) -> dict:
    if len(core_models) < 2 or len(set(core_models)) != len(core_models):
        raise ValueError("the core protocol requires at least two distinct models")
    if vision_model not in core_models or error_model not in core_models:
        raise ValueError("vision and error models must be selected from the core models")
    families = [m.split("/", 1)[0] if "/" in m else
                ("anthropic" if m.startswith("claude") else "openai") for m in core_models]
    if len(set(families)) < 2:
        raise ValueError("the core models must represent at least two providers")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "core_models": core_models,
        "vision_model": vision_model,
        "error_model": error_model,
        "datasets": ["mackenzie", "pdd"],
        "anchor_counts": [0, 1, 3, 5],
        "prompt_versions": list(PROMPT_VERSIONS),
        "repeats": 3,
        "reasoning": {"effort": "low", "exclude": True},
        "prompt_sha256": prompt_hashes(),
    }


def write_manifest(payload: dict, path: Path = MANIFEST) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text()) != payload:
        raise GateFailure(f"refusing to rewrite frozen protocol manifest {path}")
    if not path.exists():
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def load_manifest(path: Path = MANIFEST, required: bool = True) -> dict | None:
    if not path.exists():
        if required:
            raise GateFailure(
                f"protocol manifest missing: {path}. Freeze model IDs before paid calls."
            )
        return None
    payload = json.loads(path.read_text())
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise GateFailure("protocol manifest version does not match the implementation")
    if payload.get("prompt_sha256") != prompt_hashes():
        raise GateFailure("prompt text changed after the protocol was frozen")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-models", nargs="+", required=True)
    parser.add_argument("--vision-model", required=True)
    parser.add_argument("--error-model", required=True)
    args = parser.parse_args()
    path = write_manifest(build_manifest(args.core_models, args.vision_model, args.error_model))
    print(f"frozen: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
