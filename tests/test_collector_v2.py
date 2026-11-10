"""Exercise real collector exports through validation, grouping, prompts and plotting."""
import copy
import csv
import json
import subprocess
import unittest
import test_pipeline
from pathlib import Path

from test_pipeline import REPO
from fittsbench.heldout import validate, summarize
from fittsbench.experiments import make_plan


class CollectorV2Tests(unittest.TestCase):
    setUp = test_pipeline.PipelineTests.setUp
    save = test_pipeline.PipelineTests.save
    run_build = test_pipeline.PipelineTests.run_build

    @classmethod
    def setUpClass(cls):
        cls.export = json.loads(subprocess.check_output(
            ["node", str(REPO / "web/tests/collector.test.cjs"), "--fixture"], text=True))

    def test_real_collector_export_validates_without_practice_in_summary(self):
        payload = copy.deepcopy(self.export)
        validate(payload)
        summary = summarize(payload, self.config["analysis"])
        self.assertEqual(summary["audit"]["n_trials"], 90)
        self.assertEqual(summary["audit"]["protocol_version"], "alternating-attempts-v2")
        self.assertEqual(len(summary["collector_audit"]["practice_trials"]), 6)
        self.assertTrue(all(row["mean_time_ms"] == 250 for row in summary["conditions"]))

    def test_v2_rejects_missing_or_inconsistent_audit_metadata(self):
        changes = [lambda d: d.pop("protocol_version"),
                   lambda d: d.update(schema_version=1),
                   lambda d: d.update(complete=False),
                   lambda d: d["block_starts"].pop(),
                   lambda d: d["trials"][0].update(event_time_ms=1),
                   lambda d: d["trials"][0].update(interruption_ids=[99]),
                   lambda d: d["trials"][0].update(target_side="left"),
                   lambda d: d["block_starts"][-1]["geometry"]["targets"]["left"].update(width=999)]
        for change in changes:
            payload = copy.deepcopy(self.export)
            change(payload)
            with self.assertRaises(ValueError):
                validate(payload)

    def test_legacy_pilot_and_study_never_pool_or_share_model_requests(self):
        pilot = copy.deepcopy(self.export)
        study = copy.deepcopy(pilot)
        study.update(session_id="study-session", collection_purpose="study")
        self.save(self.root / "heldout-pilot.json", pilot)
        self.save(self.root / "heldout-study.json", study)
        result = self.run_build(["test-model"], figures=True)
        output = Path(result["path"])
        for name, expected in [("device_conditions", 18), ("reference_fits", 6), ("baseline_scores", 6)]:
            with (output / f"{name}.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), expected)
            self.assertEqual({r["collection_purpose"] for r in rows}, {"legacy", "pilot", "study"})
        plan = json.loads((output / "requests.json").read_text())
        request_groups = [{rid for rid, spec in plan["requests"].items() if spec["collection_purpose"] == purpose}
                          for purpose in ("legacy", "pilot", "study")]
        self.assertTrue(all(len(group) == 24 for group in request_groups))
        self.assertFalse(request_groups[0] & request_groups[1] | request_groups[1] & request_groups[2])
        audit = json.loads((output / "collector_audit.json").read_text())
        self.assertEqual(len(audit), 3)
        self.assertEqual(sum(bool(row["block_starts"]) for row in audit), 2)
        report = (output / "report.md").read_text()
        self.assertIn("alternating-attempts-v2 / pilot", report)
        self.assertIn("alternating-attempts-v2 / study", report)
        self.assertNotIn("collector source is not present", report)
        merged = json.loads((output / "combined_sessions.json").read_text())
        self.assertEqual(merged["n_sessions"], 3)
        self.assertEqual(merged["n_recorded_attempts"], 198)
        self.assertIn(pilot, merged["sessions"])
        self.assertIn(study, merged["sessions"])
        with (output / "trials.csv").open() as handle:
            trials = list(csv.DictReader(handle))
        self.assertEqual(len(trials), 198)  # 18 synthetic legacy attempts + 90 pilot + 90 study.
        self.assertEqual({r["collection_purpose"] for r in trials}, {"legacy", "pilot", "study"})
        self.assertEqual(len({(r["participant_id"], r["session_id"], r["cond_id"], r["trial_index"])
                              for r in trials}), len(trials))
        self.assertTrue(all(json.loads(r["interruption_ids"]) == [] for r in trials))

    def test_interruption_remains_in_mean_and_audit(self):
        payload = copy.deepcopy(self.export)
        first = payload["trials"][0]
        payload["interruptions"] = [{"id":0, "kind":"page_hidden", "phase":"recorded",
                                     "cond_id":first["cond_id"], "time_ms":first["event_time_ms"] - 100}]
        first["interruption_ids"] = [0]
        validate(payload)
        summary = summarize(payload, self.config["analysis"])
        self.assertEqual(summary["audit"]["interrupted_intervals"], 1)
        self.assertEqual(summary["audit"]["n_interruptions"], 1)
        self.assertIn("interruptions_recorded", summary["audit"]["flags"])
        self.assertTrue(all(row["mean_time_ms"] == 250 for row in summary["conditions"]))
        plan = make_plan([summary], self.config, ["test-model"])
        self.assertTrue(all("pointerdown" in spec["prompt"] and "including a miss" in spec["prompt"]
                            for spec in plan["requests"].values()))
