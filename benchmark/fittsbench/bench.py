"""Expand the run matrix and execute it.

This module writes to runs/ and nowhere else. Records are append-only data, not
a cache: an existing record is skipped rather than regenerated, and overwriting
requires an explicit flag.

Parse failures are recorded rather than dropped. The protocol promises a
reported failure rate, and a rate computed from files on disk is checkable in a
way that a remembered one is not.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable

import pandas as pd

from fittsbench._types import Prediction, RunRecord, RunSpec, Usage
from fittsbench.llm import DEFAULT_MAX_TOKENS, Provider, get_provider, missing_credentials
from fittsbench.prompts import PROTOCOL_VERSION, RQ3_REPRESENTATIONS, render, render_rq3

RUNS_ROOT = Path(__file__).resolve().parents[1] / "runs"
REPEATS = 3

REPAIR_SUFFIX = (
    "\n\nYour previous reply could not be parsed. Reply with JSON only: no prose, "
    "no code fences, no explanation, and exactly one entry per condition id, "
    "using the ids given."
)

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*|\s*```\s*$")
_OBJECT = re.compile(r"\{.*\}", re.DOTALL)

_FIELD = {"time": "time_ms", "error": "error_pct"}
# The prompt asks for a percentage on the error task; internally error rate is
# always a proportion.
_SCALE = {"time": 1.0, "error": 0.01}


def expand(
    *,
    dataset: str,
    conditions: pd.DataFrame,
    anchors_by_k: dict[int, list[str]],
    split_seed: int,
    models: list[str],
    tasks: tuple[str, ...] = ("time",),
    versions: tuple[str, ...] = ("v1", "v2"),
    repeats: int = REPEATS,
) -> list[RunSpec]:
    """One RunSpec per cell of dataset x task x model x k x version x repeat.

    Anchors are excluded from the scored set. Asking a model to predict a
    condition whose measured value is printed in its own prompt would make the
    5-anchor case measure transcription rather than calibration.
    """
    specs: list[RunSpec] = []
    for task in tasks:
        for k in sorted(anchors_by_k):
            anchor_ids = list(anchors_by_k[k])
            anchors = conditions[conditions["cond_id"].isin(anchor_ids)]
            scored = conditions[~conditions["cond_id"].isin(anchor_ids)].reset_index(drop=True)
            for version in versions:
                prompt = render(
                    dataset=dataset,
                    task=task,
                    conditions=scored,
                    anchors=anchors,
                    version=version,
                )
                for model in models:
                    for repeat in range(1, repeats + 1):
                        specs.append(
                            RunSpec(
                                dataset=dataset,
                                task=task,
                                time_var=str(conditions["time_var"].iloc[0]),
                                model=model,
                                n_anchors=k,
                                anchor_cond_ids=tuple(anchor_ids),
                                scored_cond_ids=tuple(scored["cond_id"]),
                                split_seed=split_seed,
                                prompt_version=version,
                                prompt=prompt,
                                repeat=repeat,
                                protocol_version=PROTOCOL_VERSION,
                            )
                        )
    return specs


def expand_rq3(
    *,
    conditions: pd.DataFrame,
    model: str,
    image_paths: dict[str, Path],
    repeats: int = REPEATS,
) -> list[RunSpec]:
    """Three PDD representations, one vision model, three calls each."""
    from fittsbench.rendering import ROOT, sha256

    conditions = conditions.sort_values("cond_id").reset_index(drop=True)
    ids = tuple(conditions["cond_id"])
    def portable(path: Path) -> str:
        resolved = Path(path).resolve()
        try:
            return str(resolved.relative_to(ROOT))
        except ValueError:
            return str(resolved)

    images = tuple(portable(image_paths[c]) for c in ids)
    hashes = tuple(sha256(image_paths[c]) for c in ids)
    specs = []
    for representation in RQ3_REPRESENTATIONS:
        attached = images if representation == "rendered_interface" else ()
        attached_hashes = hashes if attached else ()
        for repeat in range(1, repeats + 1):
            specs.append(
                RunSpec(
                    dataset="pdd", task="time", time_var="pdd_click_to_click",
                    model=model, n_anchors=0, anchor_cond_ids=(), scored_cond_ids=ids,
                    split_seed=518, prompt_version="rq3-v1",
                    prompt=render_rq3(conditions, representation), repeat=repeat,
                    protocol_version=PROTOCOL_VERSION, representation=representation,
                    image_paths=attached, image_hashes=attached_hashes,
                )
            )
    return specs


def parse_response(text: str, scored_cond_ids, task: str = "time"):
    """Parse a model reply into predictions keyed by condition id.

    Matching on condition id rather than position means a reordered reply is
    still usable, while a reply that invents or omits an id is a failure.
    Returns ((), "failed") rather than raising: a failure is data.
    """
    field = _FIELD[task]
    scale = _SCALE[task]
    wanted = list(scored_cond_ids)

    stripped = _FENCE.sub("", text.strip())
    match = _OBJECT.search(stripped)
    if not match:
        return (), "failed"
    try:
        entries = json.loads(match.group(0))["predictions"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return (), "failed"
    if not isinstance(entries, list):
        return (), "failed"

    seen: dict[str, float] = {}
    for entry in entries:
        try:
            cond_id = str(entry["cond_id"])
            value = float(entry[field])
        except (KeyError, TypeError, ValueError):
            return (), "failed"
        seen[cond_id] = value * scale

    if set(seen) != set(wanted):
        return (), "failed"
    return tuple(Prediction(cond_id=c, value=seen[c]) for c in wanted), "ok"


def record_path(spec: RunSpec, root: Path = RUNS_ROOT) -> Path:
    """runs/<dataset>/<model>/<task>-k<n>-<version>-r<repeat>-<run_id>.json"""
    safe_model = spec.model.replace(":", "_").replace("/", "_")
    name = (
        f"{spec.task}-k{spec.n_anchors}-{spec.prompt_version}"
        f"-r{spec.repeat}-a{spec.attempt}-{spec.run_id}.json"
    )
    return Path(root) / spec.dataset / safe_model / name


def _geometry(conditions: pd.DataFrame, cond_ids) -> tuple[dict, ...]:
    """Snapshot of the geometry the model was shown, stored with the record."""
    keep = ["cond_id", "distance", "width", "geom_units", "distance_px", "width_px",
            "id_shannon", "nominal_id"]
    rows = conditions[conditions["cond_id"].isin(list(cond_ids))][keep]
    return tuple(rows.to_dict(orient="records"))


def _write(record: RunRecord, path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"run records are immutable: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(record)
    payload["spec"]["run_id"] = record.spec.run_id
    payload["spec"]["cell_id"] = record.spec.cell_id
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return path


def _time_base_provenance(dataset: str) -> str:
    if dataset != "pdd":
        return ""
    from fittsbench.loaders.pdd import TIME_BASE_PROVENANCE

    return TIME_BASE_PROVENANCE


def _run_one(
    spec: RunSpec,
    conditions: pd.DataFrame,
    provider: Provider,
    max_tokens: int,
) -> RunRecord:
    """One matrix cell. Never raises: a failure becomes a recorded status."""
    raw, preds, status, note = "", (), "error", ""
    usage = Usage(0, 0, 0.0)
    params: dict = {}
    for attempt in (0, 1):
        prompt = spec.prompt + (REPAIR_SUFFIX if attempt else "")
        try:
            if spec.image_paths:
                raw, usage, params = provider.complete(prompt, max_tokens, spec.image_paths)
            else:
                raw, usage, params = provider.complete(prompt, max_tokens)
        except Exception as exc:  # provider errors are recorded, not raised
            note = f"{type(exc).__name__}: {exc}"
            continue
        preds, status = parse_response(raw, spec.scored_cond_ids, spec.task)
        if status == "ok":
            note = ""
            break
        note = "unparseable reply" if attempt else "unparseable reply, retrying"

    return RunRecord(
        spec=spec,
        raw_text=raw,
        predictions=preds,
        parse_status=status,
        provider=provider.name,
        model_id=provider.model_id,
        model_params=params,
        usage=usage,
        timestamp_utc=dt.datetime.now(dt.timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        geometry=_geometry(conditions, spec.anchor_cond_ids + spec.scored_cond_ids),
        time_base_provenance=_time_base_provenance(spec.dataset),
        note=note,
    )


def execute(
    specs: list[RunSpec],
    conditions_by_dataset: dict[str, pd.DataFrame],
    root: Path = RUNS_ROOT,
    provider_factory: Callable[[str], Provider] = get_provider,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    workers: int = 1,
) -> list[Path]:
    """Run each spec and write one record per spec.

    A parse failure gets one repair retry; a provider error gets one plain
    retry. Both end in a written record, so nothing silently disappears from
    the matrix.

    `workers` runs cells concurrently. The calls are network-bound, the cells
    are independent, and each writes its own file, so there is no shared state
    to guard. The default is 1 so that library behaviour stays sequential and
    reproducible unless concurrency is asked for explicitly. Ordering of the
    returned paths follows `specs`, not completion, so a parallel run and a
    sequential one produce the same set of records.
    """
    paths = [(spec, record_path(spec, root)) for spec in specs]
    pending = [(spec, path) for spec, path in paths if not path.exists()]

    def work(item: tuple[RunSpec, Path]) -> Path:
        spec, path = item
        record = _run_one(
            spec, conditions_by_dataset[spec.dataset], provider_factory(spec.model),
            max_tokens,
        )
        # Written as soon as this cell finishes, not after the whole matrix.
        # A long paid run that died near the end would otherwise lose every
        # result it had already bought, and there would be nothing on disk for
        # the skip-existing logic to resume from. Each cell owns its own file,
        # so writing from a worker thread is safe.
        return _write(record, path)

    if workers <= 1:
        return [work(item) for item in pending]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # map preserves input order in its results, so the returned paths still
        # follow spec order even though completion order does not.
        return list(pool.map(work, pending))


def retry_failed(specs: list[RunSpec], root: Path = RUNS_ROOT) -> list[RunSpec]:
    """Return only unfinished cells, using a fresh append-only attempt id."""
    latest: dict[str, tuple[int, str]] = {}
    for path in Path(root).rglob("*.json"):
        payload = json.loads(path.read_text())
        spec = payload.get("spec", {})
        cell_id = spec.get("cell_id")
        if not cell_id:
            continue
        attempt = int(spec.get("attempt", 1))
        if attempt >= latest.get(cell_id, (0, ""))[0]:
            latest[cell_id] = (attempt, payload.get("parse_status", "error"))

    out = []
    for spec in specs:
        attempt, status = latest.get(spec.cell_id, (0, ""))
        if status == "ok":
            continue
        out.append(replace(spec, attempt=attempt + 1))
    return out


def check_credentials(models: list[str]) -> list[str]:
    """Environment variables the requested models need but do not have."""
    missing = {missing_credentials(m) for m in models}
    return sorted(v for v in missing if v)
