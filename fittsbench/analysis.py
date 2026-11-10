"""Offline collected-data pipeline; snapshots and caches contain derived data only."""

import json
import statistics
import tomllib
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from .core import digest, file_hash, fit_line, metrics, predict, write_csv, write_json
from .experiments import cached_record, make_plan
from .heldout import GROUP_FIELDS, aggregate, load_sessions, protocol, require, summarize


def load_config(path):
    config = tomllib.loads(path.read_text())
    require(isinstance(config.get("input_globs"), list) and config["input_globs"], "Missing input_globs")
    for pattern in config["input_globs"]:
        require(isinstance(pattern, str) and not Path(pattern).is_absolute() and ".." not in Path(pattern).parts,
                "Input globs must stay within the project")
    settings, llm = config["analysis"], config["llm"]
    require(settings["timing"] == "all_recorded_attempts", "Unsupported timing rule")
    require(settings["long_interval_ms"] > 0 and 0 <= settings["high_miss_fraction"] <= 1, "Invalid audit thresholds")
    order = settings["anchor_order"]
    require(isinstance(order, list) and all(isinstance(c, str) for c in order) and len(set(order)) == len(order),
            "Anchor order must contain distinct condition IDs")
    counts = settings["anchor_counts"]
    require(isinstance(counts, list) and counts and len(set(counts)) == len(counts) and
            all(type(k) is int and 0 <= k <= len(order) for k in counts), "Invalid anchor counts")
    require(type(llm["repeats"]) is int and llm["repeats"] >= 1, "Invalid repeat count")
    versions = llm["prompt_versions"]
    require(isinstance(versions, list) and versions and len(set(versions)) == len(versions) and
            set(versions) <= {"a", "b"}, "Invalid prompt versions")
    require(isinstance(llm["parameters"], dict), "Invalid model parameters")
    require(isinstance(llm["models"], list), "Models must be a list")
    return config


def baseline_tables(summaries, grouped, settings):
    fits, scores, predictions = [], [], []
    reference_sets = [("session", s["conditions"]) for s in summaries]
    device_groups = defaultdict(list)
    for row in grouped:
        device_groups[tuple(row[k] for k in GROUP_FIELDS)].append(row)
    reference_sets += [("device_posture", rows) for rows in device_groups.values()]
    for scope, rows in reference_sets:
        fit = fit_line([r["id_shannon"] for r in rows], [r["mean_time_ms"] for r in rows])
        require(fit is not None, "Reference fit requires at least two distinct Shannon IDs")
        info = {k: rows[0].get(k, "") for k in ("participant_id", "session_id", *GROUP_FIELDS)}
        fitted = [predict(fit, r["id_shannon"]) for r in rows]
        fits.append({**info, "scope": scope, "id_formulation": "Shannon", "n_conditions": len(rows),
                     **fit, **metrics([r["mean_time_ms"] for r in rows], fitted),
                     "evaluation": "in_sample_reference"})
    for summary in summaries:
        rows = summary["conditions"]
        info = {k: rows[0][k] for k in ("participant_id", "session_id", *GROUP_FIELDS)}
        lookup = {r["cond_id"]: r for r in rows}
        require(set(settings["anchor_order"]) <= lookup.keys(), "Missing frozen anchor condition")
        for k in settings["anchor_counts"]:
            if k < 2:
                continue  # One anchor cannot identify a two-parameter Fitts regression.
            anchor_ids = settings["anchor_order"][:k]
            anchors = [lookup[cid] for cid in anchor_ids]
            targets = [r for r in rows if r["cond_id"] not in anchor_ids]
            require(bool(targets), "No held-out conditions remain")
            fit = fit_line([r["id_shannon"] for r in anchors], [r["mean_time_ms"] for r in anchors])
            require(fit is not None, "Anchor fit has no distinct Shannon IDs")
            values = [predict(fit, r["id_shannon"]) for r in targets]
            scores.append({**info, "k": k, "n_targets": len(targets), "anchor_ids": ";".join(anchor_ids),
                           **metrics([r["mean_time_ms"] for r in targets], values), **fit})
            for row, value in zip(targets, values):
                predictions.append({**info, "k": k, "cond_id": row["cond_id"],
                                    "human_time_ms": row["mean_time_ms"], "predicted_time_ms": value,
                                    "absolute_error_ms": abs(value - row["mean_time_ms"])})
    return fits, scores, predictions


def score_llm(plan, records, repeats):
    by_configuration = defaultdict(list)
    repeat_rows = []
    for evaluation in plan["evaluations"]:
        record = records[evaluation["request_id"]]
        info = {k: v for k, v in evaluation.items() if k != "truth"}
        info["status"] = "complete" if record else "missing"
        if record:
            truth = evaluation["truth"]
            info.update(metrics(list(truth.values()), [record["predictions"][cid] for cid in truth]))
        repeat_rows.append(info)
        key = tuple(evaluation[k] for k in ("participant_id", "session_id", *GROUP_FIELDS, "k", "model", "prompt_version"))
        by_configuration[key].append(info)
    scores = []
    for key, rows in sorted(by_configuration.items()):
        if len(rows) != repeats or any(r["status"] != "complete" for r in rows):
            continue
        fields = ("participant_id", "session_id", *GROUP_FIELDS, "k", "model", "prompt_version")
        scores.append({**dict(zip(fields, key)), "n_repeats": repeats,
                       "mae_ms": statistics.mean(r["mae_ms"] for r in rows),
                       "rmse_ms": statistics.mean(r["rmse_ms"] for r in rows),
                       "repeat_mae_sd_ms": statistics.stdev(r["mae_ms"] for r in rows) if repeats > 1 else None})
    return repeat_rows, scores


def build(root, config_path, models=None, figures=False):
    root = Path(root).resolve()
    config = load_config(Path(config_path))
    models = config["llm"]["models"] if models is None else models
    require(all(isinstance(m, str) and m.strip() for m in models) and len(set(models)) == len(models), "Invalid model IDs")
    source_code = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    code_hash = digest(source_code)
    sessions, sources = load_sessions(root, config["input_globs"])
    summaries, reused = [], 0
    for session in sessions:
        key = digest({"source": session["content_hash"], "settings": config["analysis"], "code": code_hash})
        cache_path = root / "results" / ".cache" / "heldout" / f"{key}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text())
            require(cached["sha256"] == digest(cached["summary"]), f"Corrupted derived cache: {cache_path}")
            summary = cached["summary"]
            reused += 1
        else:
            summary = summarize(session["payload"], config["analysis"])
            write_json(cache_path, {"summary": summary, "sha256": digest(summary)})
        summaries.append(summary)
    condition_rows = [r for summary in summaries for r in summary["conditions"]]
    grouped = aggregate(condition_rows)
    fits, baseline_scores, baseline_predictions = baseline_tables(summaries, grouped, config["analysis"])
    plan = make_plan(summaries, config, models)
    records, run_sources = {}, {}
    for request_id, spec in plan["requests"].items():
        records[request_id], paths = cached_record(root, request_id, spec)
        run_sources.update({str(p.relative_to(root)): file_hash(p) for p in paths})
    inputs = {"sources": sources, "config": config, "models": models, "source_code": source_code,
              "runs": run_sources, "figures": figures}
    if figures:
        inputs["matplotlib_version"] = version("matplotlib")
    snapshot_id = digest(inputs)
    destination = root / "results" / "heldout" / snapshot_id
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        require(manifest.get("inputs") == inputs, "Snapshot manifest differs from inputs")
        for name, expected in manifest["outputs"].items():
            require((destination / name).is_file() and file_hash(destination / name) == expected,
                    f"Generated artifact changed: {destination / name}")
    else:
        destination.mkdir(parents=True, exist_ok=True)
        repeat_rows, llm_scores = score_llm(plan, records, config["llm"]["repeats"])
        trials = []
        for session in sessions:
            payload = session["payload"]
            metadata = {**protocol(payload), **{key: payload[key] for key in
                        ("participant_id", "session_id", "device", "posture", "schema_version")},
                        "session_content_hash": session["content_hash"]}
            for row in payload["trials"]:
                trials.append({**row, **metadata,
                               "interruption_ids": json.dumps(row.get("interruption_ids", []))})
        tables = {"trials": trials, "sessions": [s["audit"] for s in summaries], "conditions": condition_rows,
                  "device_conditions": grouped, "reference_fits": fits, "baseline_scores": baseline_scores,
                  "baseline_predictions": baseline_predictions, "llm_repeats": repeat_rows, "llm_scores": llm_scores}
        empty_headers = {"llm_repeats": ["request_id", "participant_id", "session_id", "device", "posture", "k", "model", "prompt_version", "repeat", "status", "mae_ms", "rmse_ms"],
                         "llm_scores": ["participant_id", "session_id", "device", "posture", "k", "model", "prompt_version", "n_repeats", "mae_ms", "rmse_ms", "repeat_mae_sd_ms"],
                         "baseline_scores": ["participant_id", "session_id", "k", "mae_ms", "rmse_ms"],
                         "baseline_predictions": ["participant_id", "session_id", "k", "cond_id", "human_time_ms", "predicted_time_ms", "absolute_error_ms"]}
        for name, rows in tables.items():
            fields = list(dict.fromkeys(k for row in rows for k in row)) if rows else empty_headers[name]
            write_csv(destination / f"{name}.csv", rows, fields)
        write_json(destination / "requests.json", {**plan, "dataset_snapshot": snapshot_id,
                   "pending_request_ids": [rid for rid, record in records.items() if not record]})
        write_json(destination / "collector_audit.json", [dict(session=s["audit"], **s["collector_audit"]) for s in summaries])
        write_json(destination / "combined_sessions.json", {"sessions": [s["payload"] for s in sessions],
                   "n_sessions": len(sessions), "n_recorded_attempts": len(trials),
                   "note": "Archive of distinct sessions, not a pooled experimental condition. Practice remains separate."})
        write_json(destination / "anchors.json", {"order": config["analysis"]["anchor_order"],
                   "sets": {str(k): config["analysis"]["anchor_order"][:k] for k in config["analysis"]["anchor_counts"]}})
        report = report_text(summaries, grouped, fits, models, records, snapshot_id)
        (destination / "report.md").write_text(report)
        if figures:
            from .figures import plot_conditions
            plot_conditions(grouped, destination)
        manifest = {"snapshot_id": snapshot_id, "inputs": inputs,
                    "outputs": {p.name: file_hash(p) for p in sorted(destination.iterdir()) if p.is_file()}}
        write_json(manifest_path, manifest)
    write_json(root / "results" / "heldout" / "latest.json", {"snapshot_id": snapshot_id, "path": str(destination)})
    return {"path": str(destination), "sessions": len(sessions), "trials": sum(s["audit"]["n_trials"] for s in summaries),
            "reused_session_summaries": reused, "new_session_summaries": len(sessions) - reused,
            "cached_predictions": sum(r is not None for r in records.values()),
            "pending_predictions": sum(r is None for r in records.values()), "models": models}


def report_text(summaries, grouped, fits, models, records, snapshot_id):
    audit = [s["audit"] for s in summaries]
    lines = ["# FittsBench collected-session audit", "", "Exploratory offline analysis; no model API calls.", "",
             f"Snapshot: `{snapshot_id}`", "",
             f"{len(audit)} sessions; {sum(s['n_trials'] for s in audit)} recorded attempts.", "",
             "## Session quality", "", "| Participant | Device | Protocol / purpose | Attempts | Miss rate | Flags |",
             "|---|---|---|---:|---:|---|"]
    for row in audit:
        label = row['participant_id'].replace('|', '\\|').replace('\n', ' ')
        lines.append(f"| {label} | {row['device']} | {row['protocol_version']} / {row['collection_purpose']} | {row['n_trials']} | {row['error_rate']:.1%} | {row['flags']} |")
    lines += ["", "## Interpretation", "",
              "The primary timing summary includes every recorded attempt, including misses and first attempts. "
              "Successful-attempt means, medians, and means excluding each condition's first attempt are provided "
              "as descriptive sensitivity summaries in conditions.csv. No timing outliers were removed.", "",
              "Collector 2.0.0 records elapsed time between successive pointerdown handler timestamps, including misses. "
              "Legacy exports lack a collector version, so their historical implementation remains unverified. "
              "Do not label these intervals pure movement time or use them as final confirmatory results yet. "
              "Audit thresholds flag sessions; they never exclude data.", "",
              "Collector versions, protocols, pilot/study purpose, devices and postures are analyzed separately. "
              "Practice and starting presses are not part of the 90 recorded attempts. "
              "Interruption flags preserve affected intervals in the primary summary; no pause is silently trimmed. "
              "Full collector metadata is retained in collector_audit.json. Device summaries give each "
              "participant equal weight after averaging their sessions. The pooled-trial mean is also exported.", "",
              "Full-data fits are in-sample descriptive references. Same-anchor fits use only the frozen 3 or 5 "
              "anchor conditions and are scored only on remaining conditions. One anchor cannot identify a "
              "two-parameter Fitts baseline. With six conditions, the 5-anchor score has only one test condition.", "",
              "## Device/posture reference fits", "",
              "| Device | Posture | Collector / protocol / purpose | Intercept (ms) | Slope (ms/bit) | Pearson r |",
              "|---|---|---|---:|---:|---:|"]
    for fit in fits:
        if fit["scope"] == "device_posture":
            r = f"{fit['pearson_r']:.3f}" if fit['pearson_r'] is not None else "undefined"
            lines.append(f"| {fit['device']} | {fit['posture']} | {fit['collector_version']} / {fit['protocol_version']} / {fit['collection_purpose']} | {fit['intercept_ms']:.2f} | {fit['slope_ms_per_bit']:.2f} | {r} |")
    lines += ["", "## Model records", "",
              f"Configured models: {', '.join(models) if models else 'none; live experiments deferred'}.",
              f"Valid cached requests: {sum(r is not None for r in records.values())}. "
              f"Missing requests: {sum(r is None for r in records.values())}.", "",
              "Only configurations with every repeat present enter llm_scores.csv. MAE is the mean of "
              "per-repeat MAEs, not the error of averaged predictions. Missing predictions are never fabricated.", "",
              "The MacKenzie/PDD core benchmark is outside this collected-session pipeline.", ""]
    return "\n".join(lines)
