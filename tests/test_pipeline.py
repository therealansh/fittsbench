import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fittsbench.analysis import build, load_config, score_llm
from fittsbench.core import digest, file_hash, fit_line, id_fitts, id_shannon, predict
from fittsbench.experiments import cached_record, make_plan, parse_response, record_response
from fittsbench.heldout import aggregate, load_sessions, summarize, validate


REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "experiments" / "heldout.toml"


def session(participant="p1", offset=0):
    conditions = [{"cond_id": f"A{a}W{w}", "amplitude_mm": a, "width_mm": w}
                  for a in (32, 48) for w in (4, 8, 12)]
    trials = [{**condition, "trial_index": i, "target_height_mm": 24,
               "time_ms": 100 + 200 * id_shannon(condition["amplitude_mm"], condition["width_mm"]) + offset,
               "hit": True, "pointer_type": "touch"}
              for condition in conditions for i in range(1, 4)]
    return {"schema_version": 1, "participant_id": participant, "session_id": "session-1",
            "device": "phone", "posture": "one_hand_thumb", "complete": True,
            "consent": {"confirmed": True},
            "calibration": {"reference_mm": 50, "reference_px": 250, "px_per_mm": 5},
            "condition_order": conditions, "trials_per_condition": 3, "trials": trials}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = load_config(CONFIG)
        self.path = self.root / "heldout-p1.json"
        self.save(self.path, session())

    def save(self, path, value):
        path.write_text(json.dumps(value))

    def run_build(self, models=None, figures=False):
        # Offline is enforced even when real keys happen to exist in the environment.
        with patch("socket.socket", side_effect=AssertionError("Unexpected network access")):
            return build(self.root, CONFIG, models=models, figures=figures)

    def plan(self, *payloads):
        return make_plan([summarize(p, self.config["analysis"]) for p in payloads], self.config, ["test-model"])

    def test_formula_and_fit_known_line(self):
        self.assertEqual(id_fitts(32, 8), 3)
        self.assertAlmostEqual(id_shannon(32, 8), math.log2(5))
        fit = fit_line([1, 2, 4], [300, 500, 900])
        self.assertAlmostEqual(fit["intercept_ms"], 100)
        self.assertAlmostEqual(fit["slope_ms_per_bit"], 200)
        self.assertAlmostEqual(predict(fit, 3), 700)
        self.assertIsNone(fit_line([2], [300]))
        self.assertIsNone(fit_line([2, 2], [300, 400]))

    def test_rejects_invalid_input(self):
        for field, value in [("schema_version", True), ("complete", False), ("device", "unknown")]:
            with self.subTest(field=field):
                payload = session()
                payload[field] = value
                with self.assertRaises(ValueError):
                    validate(payload)
        for field, value in [("time_ms", float("nan")), ("time_ms", -1), ("time_ms", True),
                             ("hit", 1), ("width_mm", 999), ("trial_index", 2)]:
            with self.subTest(field=field, value=value):
                payload = session()
                payload["trials"][0][field] = value
                with self.assertRaises(ValueError):
                    validate(payload)

    def test_incomplete_and_bad_calibration_fail(self):
        payload = session()
        payload["trials"].pop()
        with self.assertRaises(ValueError):
            validate(payload)
        payload = session()
        payload["calibration"]["px_per_mm"] = 1
        with self.assertRaises(ValueError):
            validate(payload)

    def test_duplicates_not_counted_and_conflicts_rejected(self):
        duplicate = self.root / "heldout-copy.json"
        shutil.copyfile(self.path, duplicate)
        sessions, sources = load_sessions(self.root, ["heldout-*.json"])
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sum(s["duplicate"] for s in sources), 1)
        self.save(duplicate, session(offset=10))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            load_sessions(self.root, ["heldout-*.json"])

    def test_new_geometry_not_silently_pooled(self):
        other = session("p2")
        other["condition_order"][0]["width_mm"] = 5
        for row in other["trials"]:
            if row["cond_id"] == "A32W4":
                row["width_mm"] = 5
        self.save(self.root / "heldout-p2.json", other)
        with self.assertRaisesRegex(ValueError, "Geometry changed"):
            self.run_build()

    def test_all_trials_retained_and_flags_are_not_filters(self):
        payload = session()
        payload["trials"][0]["time_ms"] = 20000
        for row in payload["trials"]:
            row["hit"] = False
        summary = summarize(payload, self.config["analysis"])
        self.assertEqual(summary["audit"]["n_trials"], 18)
        self.assertIn("high_miss_rate", summary["audit"]["flags"])
        self.assertIn("long_intervals", summary["audit"]["flags"])
        self.assertTrue(all(r["successful_mean_ms"] is None for r in summary["conditions"]))

    def test_repeat_sessions_do_not_overweight_participant(self):
        rows = []
        for participant, offset in [("p1", 0), ("p1", 0), ("p2", 300)]:
            rows.extend(summarize(session(participant, offset), self.config["analysis"])["conditions"])
        grouped = aggregate(rows)
        base = summarize(session(), self.config["analysis"])["conditions"][0]["mean_time_ms"]
        self.assertAlmostEqual(grouped[0]["mean_time_ms"], base + 150)
        self.assertAlmostEqual(grouped[0]["pooled_trial_mean_ms"], base + 100)
        self.assertEqual(grouped[0]["n_participants"], 2)

    def test_phone_and_trackpad_are_separate(self):
        other = session("p2")
        other["device"], other["posture"] = "trackpad", "seated"
        for row in other["trials"]:
            row["pointer_type"] = "mouse"
        self.save(self.root / "heldout-p2.json", other)
        result = self.run_build()
        import csv
        with (Path(result["path"]) / "device_conditions.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 12)
        self.assertEqual({r["device"] for r in rows}, {"phone", "trackpad"})

    def test_repeat_build_reuses_files_and_does_not_touch_raw_data(self):
        original = file_hash(self.path)
        first = self.run_build()
        manifest = Path(first["path"]) / "manifest.json"
        before = manifest.stat().st_mtime_ns
        second = self.run_build()
        self.assertEqual(first["path"], second["path"])
        self.assertEqual(second["reused_session_summaries"], 1)
        self.assertEqual(manifest.stat().st_mtime_ns, before)
        self.assertEqual(file_hash(self.path), original)

    def test_baselines_fit_only_anchors(self):
        import csv
        payload = session()
        for row in payload["trials"]:
            if row["cond_id"] == "A32W8":
                row["time_ms"] += 120
        self.save(self.path, payload)
        result = self.run_build()
        with (Path(result["path"]) / "baseline_scores.csv").open() as handle:
            scores = list(csv.DictReader(handle))
        self.assertEqual({int(r["k"]) for r in scores}, {3, 5})
        for row in scores:
            self.assertAlmostEqual(float(row["slope_ms_per_bit"]), 200)
            self.assertAlmostEqual(float(row["intercept_ms"]), 100)
            self.assertAlmostEqual(float(row["mae_ms"]), 120 / int(row["n_targets"]))

    def test_changed_session_invalidates_only_its_summary(self):
        self.save(self.root / "heldout-p2.json", session("p2", 10))
        first = self.run_build()
        self.save(self.path, session(offset=20))
        second = self.run_build()
        self.assertEqual(second["reused_session_summaries"], 1)
        self.assertEqual(second["new_session_summaries"], 1)
        self.assertNotEqual(first["path"], second["path"])

    def test_new_session_only_adds_one_summary_and_retains_old_snapshot(self):
        first = self.run_build()
        self.save(self.root / "heldout-p2.json", session("p2", 10))
        second = self.run_build()
        self.assertEqual(second["reused_session_summaries"], 1)
        self.assertEqual(second["new_session_summaries"], 1)
        self.assertNotEqual(first["path"], second["path"])
        self.assertTrue((Path(first["path"]) / "manifest.json").exists())

    def test_frozen_anchors_and_no_target_leakage(self):
        plan = self.plan(session())
        self.assertEqual(len(plan["requests"]), 24)
        for spec in plan["requests"].values():
            self.assertFalse(set(spec["anchor_ids"]) & set(spec["target_ids"]))
            self.assertEqual(len(spec["anchor_ids"]) + len(spec["target_ids"]), 6)
        # A32W8 is never an anchor: its hidden answer must not affect any request ID.
        changed = session()
        for row in changed["trials"]:
            if row["cond_id"] == "A32W8":
                row["time_ms"] += 12345
        self.assertEqual(plan["requests"], self.plan(changed)["requests"])
        self.assertNotEqual(plan["evaluations"], self.plan(changed)["evaluations"])

    def test_incremental_prompt_reuse_and_anchor_invalidation(self):
        old = self.plan(session())
        new = self.plan(session(), session("p2", 15))
        self.assertEqual(len(new["requests"]), 42)  # 6 zero-shot reused; 18 new calibrated requests.
        self.assertTrue(old["requests"].keys() <= new["requests"].keys())
        changed = session()
        for row in changed["trials"]:
            if row["cond_id"] == "A48W8":
                row["time_ms"] += 50
        updated = self.plan(changed)
        common = old["requests"].keys() & updated["requests"].keys()
        self.assertEqual(len(common), 6)
        self.assertTrue(all(not old["requests"][rid]["anchor_ids"] for rid in common))

    def test_model_parameters_and_repeats_are_in_cache_key(self):
        plan = self.plan(session())
        self.assertEqual(len({digest(s) for s in plan["requests"].values()}), 24)
        spec = next(iter(plan["requests"].values()))
        for field, value in [("model", "different-model"), ("parameters", {"temperature": 0.1}),
                             ("repeat", 100), ("prompt_version", "new")]:
            self.assertNotEqual(digest(spec), digest({**spec, field: value}))

    def test_parser_requires_complete_positive_predictions(self):
        spec = {"target_ids": ["c1", "c2"]}
        good = {"predictions": [{"cond_id": "c1", "time_ms": 100}, {"cond_id": "c2", "time_ms": 200}]}
        self.assertEqual(parse_response(json.dumps(good), spec), {"c1": 100, "c2": 200})
        for values in [good["predictions"][:1], good["predictions"] * 2,
                       [{"cond_id": "c1", "time_ms": float("inf")}, good["predictions"][1]],
                       [{"cond_id": "c1", "time_ms": True}, good["predictions"][1]]]:
            with self.assertRaises(ValueError):
                parse_response(json.dumps({"predictions": values}), spec)

    def test_invalid_import_does_not_become_cache_hit_and_success_is_immutable(self):
        result = self.run_build(["test-model"])
        bundle_path = Path(result["path"]) / "requests.json"
        bundle = json.loads(bundle_path.read_text())
        rid, spec = next(iter(bundle["requests"].items()))
        response_path = self.root / "response.json"
        response_path.write_text("not json")
        invalid = record_response(self.root, bundle_path, rid, response_path)
        self.assertEqual(invalid["status"], "invalid")
        self.assertIsNone(cached_record(self.root, rid, spec)[0])
        self.save(response_path, {"predictions": [{"cond_id": cid, "time_ms": 400} for cid in spec["target_ids"]]})
        valid = record_response(self.root, bundle_path, rid, response_path)
        self.assertEqual(valid["status"], "valid")
        self.assertEqual(record_response(self.root, bundle_path, rid, response_path), valid)
        replay = self.run_build(["test-model"])
        self.assertEqual(replay["cached_predictions"], 1)
        self.assertEqual(replay["pending_predictions"], 23)
        self.save(response_path, {"predictions": [{"cond_id": cid, "time_ms": 500} for cid in spec["target_ids"]]})
        with self.assertRaisesRegex(ValueError, "refusing replacement"):
            record_response(self.root, bundle_path, rid, response_path)

    def test_partial_repeats_not_reported_and_mae_not_ensemble_error(self):
        plan = self.plan(session())
        records = {rid: None for rid in plan["requests"]}
        first = plan["evaluations"][0]
        evaluations = [e for e in plan["evaluations"] if e["k"] == first["k"] and e["prompt_version"] == first["prompt_version"]]
        for index, e in enumerate(evaluations):
            records[e["request_id"]] = {"predictions": {cid: value + (-30 if index == 0 else 15) for cid, value in e["truth"].items()}}
        _, scores = score_llm(plan, records, 3)
        self.assertEqual(len(scores), 1)
        self.assertAlmostEqual(scores[0]["mae_ms"], 20)
        records[evaluations[0]["request_id"]] = None
        self.assertEqual(score_llm(plan, records, 3)[1], [])

    def test_corrupted_artifact_is_detected(self):
        result = self.run_build()
        (Path(result["path"]) / "conditions.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            self.run_build()

    def test_figures_render_offline(self):
        result = self.run_build(figures=True)
        self.assertGreater((Path(result["path"]) / "pointing_time.png").stat().st_size, 1000)
        self.assertGreater((Path(result["path"]) / "pointing_time.pdf").stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
