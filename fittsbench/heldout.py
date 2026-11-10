"""Read-only validation of browser exports and protocol-separated aggregation."""

import json
import math
import statistics
from collections import defaultdict

from .core import digest, file_hash, id_shannon

PROTOCOL_FIELDS = ("collector_version", "protocol_version", "timing_definition", "collection_purpose")
GROUP_FIELDS = (*PROTOCOL_FIELDS, "device", "posture")
TIMING_V2 = "pointerdown_handler_to_pointerdown_handler_ms"


def protocol(payload):
    if payload["schema_version"] == 1:
        return dict(zip(PROTOCOL_FIELDS, ("legacy-unversioned", "legacy-unversioned", "unverified", "legacy")))
    return {key: payload[key] for key in PROTOCOL_FIELDS}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate(payload):
    require(isinstance(payload, dict), "Export must be an object")
    require(type(payload.get("schema_version")) is int and payload["schema_version"] in (1, 2),
            "Unsupported schema_version; expected 1 or 2")
    if payload["schema_version"] == 1:
        require(not any(key in payload for key in PROTOCOL_FIELDS), "Versioned exports must use schema 2")
    else:
        require(payload.get("collector_version") == "2.0.0" and
                payload.get("protocol_version") == "alternating-attempts-v2", "Unsupported collector/protocol version")
        require(payload.get("timing_definition") == TIMING_V2, "Unknown timing definition")
        require(payload.get("collection_purpose") in ("pilot", "study"), "Missing pilot/study purpose")
    for field in ("participant_id", "session_id", "posture"):
        require(isinstance(payload.get(field), str) and payload[field].strip(), f"Missing {field}")
    require(payload.get("device") in ("phone", "trackpad"), "Unknown device")
    require(payload.get("complete") is True, "Session is incomplete")
    require(isinstance(payload.get("consent"), dict) and payload["consent"].get("confirmed") is True,
            "Session lacks confirmed consent")
    calibration = payload.get("calibration", {})
    require(isinstance(calibration, dict), "Invalid calibration")
    for field in ("reference_mm", "reference_px", "px_per_mm"):
        require(positive(calibration.get(field)), f"Invalid calibration {field}")
    require(math.isclose(calibration["reference_px"] / calibration["reference_mm"],
                         calibration["px_per_mm"], rel_tol=1e-6), "Inconsistent calibration")
    n = payload.get("trials_per_condition")
    require(type(n) is int and n > 0, "Invalid trials_per_condition")
    order = payload.get("condition_order")
    require(isinstance(order, list) and len(order) > 1, "Missing condition_order")
    conditions = {}
    for condition in order:
        require(isinstance(condition, dict), "Invalid condition")
        cid = condition.get("cond_id")
        require(isinstance(cid, str) and cid and cid not in conditions, "Duplicate or invalid condition ID")
        for field in ("amplitude_mm", "width_mm"):
            require(positive(condition.get(field)), f"Invalid {cid} {field}")
        conditions[cid] = condition
    trials = payload.get("trials")
    require(isinstance(trials, list) and len(trials) == n * len(conditions), "Unexpected trial count")
    indices = defaultdict(set)
    heights = defaultdict(set)
    for row in trials:
        require(isinstance(row, dict), "Invalid trial")
        cid = row.get("cond_id")
        require(isinstance(cid, str) and cid in conditions, "Unknown trial condition")
        index = row.get("trial_index")
        require(type(index) is int and 1 <= index <= n and index not in indices[cid],
                f"Invalid or duplicate trial index in {cid}")
        indices[cid].add(index)
        for field in ("amplitude_mm", "width_mm"):
            require(positive(row.get(field)) and row[field] == conditions[cid][field],
                    f"Trial geometry differs from condition {cid}")
        require(positive(row.get("target_height_mm")), "Invalid target height")
        heights[cid].add(row["target_height_mm"])
        require(positive(row.get("time_ms")), "Invalid time_ms")
        require(type(row.get("hit")) is bool, "hit must be a boolean")
        require(row.get("pointer_type") in ("touch", "mouse", "pen"), "Invalid pointer_type")
    for cid in conditions:
        require(len(indices[cid]) == n, f"Incomplete condition {cid}")
        require(len(heights[cid]) == 1, f"Inconsistent target height in {cid}")
    if payload["schema_version"] == 2:
        validate_v2(payload, conditions)
    return payload


def validate_v2(payload, conditions):
    expected = {f"A{a}W{w}": (a, w) for a in (32, 48) for w in (4, 8, 12)}
    require({cid: (c["amplitude_mm"], c["width_mm"]) for cid, c in conditions.items()} == expected and
            payload["trials_per_condition"] == 15, "Protocol v2 requires six fixed conditions and 15 attempts")
    require(list(conditions) == ["A48W8", "A32W4", "A48W12", "A32W12", "A48W4", "A32W8"],
            "Protocol v2 condition order changed")
    for field in ("block_starts", "practice_trials", "interruptions"):
        require(isinstance(payload.get(field), list), f"Missing {field}")
    starts = {}
    for row in payload["block_starts"]:
        require(isinstance(row, dict) and row.get("phase") in ("practice", "recorded"), "Invalid block start")
        if row["phase"] != "recorded":
            continue
        cid = row.get("cond_id")
        require(cid in conditions and cid not in starts and row.get("hit") is True and
                row.get("target_side") == "left" and positive(row.get("event_time_ms")), "Invalid recorded block start")
        geometry = row.get("geometry", {})
        require(isinstance(geometry, dict) and positive(geometry.get("board_width_px")) and
                positive(geometry.get("board_height_px")), "Missing rendered geometry")
        targets = geometry.get("targets", {})
        require(isinstance(targets, dict) and set(targets) == {"left", "right"}, "Missing target bounds")
        scale = payload["calibration"]["px_per_mm"]
        for rect in targets.values():
            require(isinstance(rect, dict) and all(type(rect.get(k)) in (int, float) and
                    math.isfinite(rect[k]) for k in ("x", "y", "width", "height")), "Invalid target bounds")
            require(rect["x"] >= 0 and rect["y"] >= 0 and
                    rect["x"] + rect["width"] <= geometry["board_width_px"] + 1 and
                    rect["y"] + rect["height"] <= geometry["board_height_px"] + 1,
                    "Clipped target geometry")
            require(math.isclose(rect["width"], conditions[cid]["width_mm"] * scale, abs_tol=0.1) and
                    math.isclose(rect["height"], 24 * scale, abs_tol=0.1), "Rendered target size differs from calibration")
        left, right = targets["left"], targets["right"]
        require(math.isclose(right["x"] + right["width"]/2 - left["x"] - left["width"]/2,
                             conditions[cid]["amplitude_mm"] * scale, abs_tol=0.1), "Rendered target distance changed")
        starts[cid] = row
    require(set(starts) == set(conditions), "Missing recorded block starts")
    events = payload["interruptions"]
    for index, event in enumerate(events):
        require(isinstance(event, dict) and event.get("id") == index and
                event.get("kind") in ("window_blur", "page_hidden", "viewport_change", "pointer_cancel") and
                event.get("phase") in ("practice", "recorded", "ready") and positive(event.get("time_ms")),
                "Invalid interruption record")
    previous = {cid: row["event_time_ms"] for cid, row in starts.items()}
    previous_index = {cid: 0 for cid in starts}
    for row in payload["trials"]:
        cid = row["cond_id"]
        require(row["target_height_mm"] == 24 and row["trial_index"] == previous_index[cid] + 1,
                "Protocol v2 trial order/height changed")
        require(row.get("target_side") == ("right" if row["trial_index"] % 2 else "left"), "Target alternation changed")
        require(positive(row.get("event_time_ms")) and
                math.isclose(row["event_time_ms"] - previous[cid], row["time_ms"], abs_tol=0.001),
                "Inconsistent pointerdown interval")
        for key in ("tap_x_px", "tap_y_px", "target_center_x_px", "target_center_y_px", "offset_x_px", "offset_y_px"):
            require(type(row.get(key)) in (int, float) and math.isfinite(row[key]), f"Invalid {key}")
        require(row["pointer_type"] == ("touch" if payload["device"] == "phone" else "mouse"), "Unexpected pointer type")
        ids = row.get("interruption_ids")
        require(isinstance(ids, list) and all(type(i) is int and 0 <= i < len(events) for i in ids) and
                len(set(ids)) == len(ids), "Invalid interruption references")
        require(all(events[i]["phase"] == "recorded" and events[i].get("cond_id") == cid and
                    previous[cid] <= events[i]["time_ms"] <= row["event_time_ms"] for i in ids),
                "Interruption does not belong to this interval")
        previous[cid] = row["event_time_ms"]
        previous_index[cid] = row["trial_index"]


def load_sessions(root, patterns):
    paths = sorted({p for pattern in patterns for p in root.glob(pattern) if p.is_file()})
    require(bool(paths), "No held-out JSON sessions found")
    sessions, sources, seen, geometry = [], [], {}, {}
    for path in paths:
        try:
            payload = validate(json.loads(path.read_text()))
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"{path.name}: {error}") from error
        key = (payload["participant_id"], payload["session_id"])
        content_hash = digest(payload)
        duplicate = key in seen
        require(not duplicate or seen[key] == content_hash,
                f"Conflicting copies of session {key}: {path}")
        sources.append({"path": str(path.relative_to(root)), "sha256": file_hash(path),
                        "content_hash": content_hash, "duplicate": duplicate})
        if duplicate:
            continue
        seen[key] = content_hash
        for row in payload["trials"]:
            cid = row["cond_id"]
            dims = (row["amplitude_mm"], row["width_mm"], row["target_height_mm"])
            require(cid not in geometry or geometry[cid] == dims,
                    f"Geometry changed for {cid}; use a separate protocol/dataset")
            geometry[cid] = dims
        sessions.append({"payload": payload, "content_hash": content_hash})
    return sessions, sources


def summarize(payload, settings):
    rows = []
    for condition in sorted(payload["condition_order"], key=lambda c: c["cond_id"]):
        trials = [t for t in payload["trials"] if t["cond_id"] == condition["cond_id"]]
        times = [t["time_ms"] for t in trials]
        successful = [t["time_ms"] for t in trials if t["hit"]]
        after_first = [t["time_ms"] for t in trials if t["trial_index"] > 1]
        rows.append({**protocol(payload), **{k: payload[k] for k in ("participant_id", "session_id", "device", "posture")},
                     **condition, "target_height_mm": trials[0]["target_height_mm"],
                     "id_shannon": id_shannon(condition["amplitude_mm"], condition["width_mm"]),
                     "n_trials": len(times), "n_hits": len(successful),
                     "mean_time_ms": statistics.mean(times), "median_time_ms": statistics.median(times),
                     "successful_mean_ms": statistics.mean(successful) if successful else None,
                     "excluding_first_mean_ms": statistics.mean(after_first) if after_first else None,
                     "error_rate": 1 - len(successful) / len(times),
                     "max_time_ms": max(times),
                     "long_intervals": sum(t > settings["long_interval_ms"] for t in times),
                     "interrupted_intervals": sum(bool(t.get("interruption_ids")) for t in trials)})
    misses = sum(r["n_trials"] - r["n_hits"] for r in rows)
    total = sum(r["n_trials"] for r in rows)
    flags = ["historical_collector_version_unverified"] if payload["schema_version"] == 1 else []
    if payload.get("interruptions"):
        flags.append("interruptions_recorded")
    if payload.get("collection_purpose") == "pilot":
        flags.append("pilot_session")
    if misses / total > settings["high_miss_fraction"]:
        flags.append("high_miss_rate")
    if any(r["long_intervals"] for r in rows):
        flags.append("long_intervals")
    expected = "touch" if payload["device"] == "phone" else "mouse"
    if any(t["pointer_type"] != expected for t in payload["trials"]):
        flags.append("unexpected_pointer_type")
    return {"conditions": rows,
            "audit": {**protocol(payload), **{k: payload[k] for k in ("participant_id", "session_id", "device", "posture")},
                      "n_trials": total, "n_conditions": len(rows), "n_hits": total - misses,
                      "error_rate": misses / total, "n_interruptions": len(payload.get("interruptions", [])),
                      "interrupted_intervals": sum(r["interrupted_intervals"] for r in rows), "flags": ";".join(flags)},
            "collector_audit": {k: payload.get(k) for k in
                                ("initial_viewport", "block_starts", "practice_trials", "interruptions", "end_reason")}}


def aggregate(condition_rows):
    """Equal participants within device/posture; equal sessions within participant."""
    groups = defaultdict(list)
    for row in condition_rows:
        groups[tuple(row[k] for k in (*GROUP_FIELDS, "cond_id"))].append(row)
    result = []
    for key, rows in sorted(groups.items()):
        participants = defaultdict(list)
        for row in rows:
            participants[row["participant_id"]].append(row)
        means = [statistics.mean(r["mean_time_ms"] for r in sessions) for sessions in participants.values()]
        error_rates = [statistics.mean(r["error_rate"] for r in sessions) for sessions in participants.values()]
        result.append({**dict(zip((*GROUP_FIELDS, "cond_id"), key)),
                       **{k: rows[0][k] for k in ("amplitude_mm", "width_mm", "target_height_mm", "id_shannon")},
                       "n_participants": len(participants), "n_sessions": len(rows),
                       "n_trials": sum(r["n_trials"] for r in rows),
                       "mean_time_ms": statistics.mean(means), "error_rate": statistics.mean(error_rates),
                       "pooled_trial_mean_ms": sum(r["mean_time_ms"] * r["n_trials"] for r in rows) / sum(r["n_trials"] for r in rows)})
    return result
