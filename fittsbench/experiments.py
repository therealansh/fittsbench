"""Offline prompt planning and immutable imported model records. No network I/O."""

import json
import math
from datetime import datetime, timezone
from pathlib import Path

from .core import canonical, digest
from .heldout import PROTOCOL_FIELDS, require


def make_plan(summaries, config, models):
    requests, evaluations = {}, []
    order = config["analysis"]["anchor_order"]
    for summary in summaries:
        rows = summary["conditions"]
        lookup = {r["cond_id"]: r for r in rows}
        require(set(order) <= lookup.keys(), "Session does not contain the fixed anchor conditions")
        for k in config["analysis"]["anchor_counts"]:
            require(k < len(rows), "At least one evaluation condition must remain")
            anchor_ids = order[:k]
            targets = [r for r in rows if r["cond_id"] not in anchor_ids]
            geometry = [{key: r[key] for key in ("cond_id", "amplitude_mm", "width_mm", "target_height_mm")}
                        for r in targets]
            anchors = [{key: lookup[cid][key] for key in
                        ("cond_id", "amplitude_mm", "width_mm", "target_height_mm", "mean_time_ms")}
                       for cid in anchor_ids]
            metadata = {k: rows[0][k] for k in PROTOCOL_FIELDS}
            timing = ("A successful starting press arms each block. Six practice attempts precede recording. "
                      "Targets switch after every recorded attempt, including a miss. "
                      "Intervals are elapsed milliseconds between successive pointerdown handler timestamps; "
                      "the starting press and practice are excluded, and interruptions remain in the mean."
                      if metadata["protocol_version"] == "alternating-attempts-v2" else
                      "The historical collector version and timing boundaries are unverified.")
            context = (f"Browser reciprocal horizontal pointing. Device: {rows[0]['device']}. "
                       f"Posture: {rows[0]['posture']}. Dimensions are in millimetres. "
                       "Predict the mean recorded pointing-task interval in milliseconds over all attempts, "
                       f"including hits and misses. Protocol metadata: {canonical(metadata)}. {timing}")
            output = ('Return only JSON: {"predictions":[{"cond_id":"...","time_ms":123.4}]}. '
                      "Include each requested condition exactly once; give finite positive times.")
            for version in config["llm"]["prompt_versions"]:
                if version == "a":
                    prompt = f"{context}\nMeasured examples: {canonical(anchors)}\nPredict these conditions: {canonical(geometry)}\n{output}"
                else:
                    prompt = (f"Estimate average human pointing-task intervals for: {canonical(geometry)}\n"
                              f"{context}\nAvailable measured calibration conditions: {canonical(anchors)}\n{output}")
                for model in models:
                    for repeat in range(1, config["llm"]["repeats"] + 1):
                        spec = {"schema_version": 1, "dataset": "heldout", **metadata, "model": model,
                                "parameters": config["llm"]["parameters"], "prompt_version": version,
                                "prompt": prompt, "repeat": repeat,
                                "target_ids": [r["cond_id"] for r in targets], "anchor_ids": anchor_ids}
                        request_id = digest(spec)
                        requests[request_id] = spec
                        evaluations.append({"request_id": request_id, "participant_id": rows[0]["participant_id"],
                                            "session_id": rows[0]["session_id"], **metadata, "device": rows[0]["device"],
                                            "posture": rows[0]["posture"], "k": k, "model": model,
                                            "prompt_version": version, "repeat": repeat,
                                            "truth": {r["cond_id"]: r["mean_time_ms"] for r in targets}})
    return {"requests": requests, "evaluations": evaluations}


def parse_response(raw, spec):
    data = json.loads(raw)
    require(isinstance(data, dict) and isinstance(data.get("predictions"), list), "Missing predictions array")
    predictions = {}
    for row in data["predictions"]:
        require(isinstance(row, dict), "Invalid prediction row")
        cid = row.get("cond_id")
        require(isinstance(cid, str) and cid in spec["target_ids"] and cid not in predictions,
                "Unknown or duplicate prediction condition")
        value = row.get("time_ms")
        require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                "Predicted time must be finite and positive")
        predictions[cid] = value
    require(set(predictions) == set(spec["target_ids"]), "Missing prediction conditions")
    return predictions


def read_record(path, spec):
    record = json.loads(path.read_text())
    require(record.get("spec") == spec and record.get("request_id") == digest(spec), "Run spec mismatch")
    require(record.get("response_sha256") == digest(record.get("raw_response")), "Raw response checksum mismatch")
    require(path.stem == record["response_sha256"], "Run filename checksum mismatch")
    if record.get("status") == "valid":
        predictions = parse_response(record["raw_response"], spec)
        require(predictions == record.get("predictions"), "Stored predictions differ from raw response")
    else:
        require(record.get("status") == "invalid", "Unknown run status")
        try:
            parse_response(record["raw_response"], spec)
        except ValueError:
            pass
        else:
            raise ValueError("A valid response was stored as invalid")
    return record


def cached_record(root, request_id, spec):
    valid = []
    paths = sorted((root / "runs" / "heldout" / request_id).glob("*.json"))
    for path in paths:
        record = read_record(path, spec)
        if record["status"] == "valid":
            valid.append(record)
    require(len(valid) <= 1, f"Multiple successful responses for request {request_id}; repeats must have separate IDs")
    return (valid[0] if valid else None), paths


def record_response(root, bundle_path, request_id, response_path):
    bundle = json.loads(Path(bundle_path).read_text())
    spec = bundle["requests"][request_id]
    require(digest(spec) == request_id, "Request bundle checksum mismatch")
    raw = Path(response_path).read_text()
    previous, _ = cached_record(root, request_id, spec)
    response_hash = digest(raw)
    if previous:
        require(previous["response_sha256"] == response_hash, "A successful response already exists; refusing replacement")
        return previous
    record = {"schema_version": 1, "request_id": request_id, "spec": spec,
              "raw_response": raw, "response_sha256": response_hash,
              "timestamp_utc": datetime.now(timezone.utc).isoformat(), "source": "offline_import"}
    try:
        record.update(status="valid", predictions=parse_response(raw, spec))
    except ValueError as error:
        record.update(status="invalid", error=str(error))
    destination = root / "runs" / "heldout" / request_id / f"{response_hash}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation preserves raw experimental records, including parse failures.
    try:
        with destination.open("x") as handle:
            handle.write(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    except FileExistsError:
        return read_record(destination, spec)
    return record
