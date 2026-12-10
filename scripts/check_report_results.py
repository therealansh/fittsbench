"""Recompute the extra comparisons in Section 5 using the offline rebuild."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/glm-recheck-2026-11-07/results"
PHONE = "collected_phone_including"
FIXED_MAE = {
    "mackenzie": [117.3, 72.2, 66.8],
    "pdd": [237.8, 113.7, 73.4],
    PHONE: [77.9, 131.3, 60.6],
    "collected_trackpad_including": [151.6, 115.7, 68.1],
}


def check_phone_refit(rows):
    # Remove the longest attempt only for this sensitivity check. Preserve
    # equal weights per code and compare with the original, unchanged LLM runs.
    sessions = json.loads((ROOT / "data/comparisons/including-P-1GJN7I.json").read_text())
    taps = pd.DataFrame(
        (s["participant_id"], t["time_ms"])
        for s in sessions["sessions"] if s["device"] == "phone"
        for t in s["trials"] if t["cond_id"] == "A48W8"
    )
    assert round(taps[1].max() / 1000, 2) == 12.57
    cleaned = taps.drop(taps[1].idxmax()).groupby(0)[1].mean().mean()
    assert round(cleaned, 1) == 570.2
    targets = rows.drop_duplicates("cond_id").set_index("cond_id")[["truth", "id_shannon"]].copy()
    targets.loc["A48W8", "truth"] = cleaned
    test = rows[rows.n_anchors == 3]
    train = targets.drop(test.cond_id.unique())
    held = targets.loc[test.cond_id.unique()]
    fit = np.polyfit(train.id_shannon, train.truth, 1)
    mae = np.abs(np.polyval(fit, held.id_shannon) - held.truth).mean()
    assert round(mae, 1) == 41.5
    assert mae < test.groupby(["model", "prompt_version"]).error.mean().min()
    one = rows[rows.n_anchors == 1]
    assert (len(one), (one.pred > one.truth).sum()) == (180, 175)
    print(f"Phone refit MAE: {mae:.1f} ms")


def main():
    pred = pd.read_csv(RESULTS / "predictions.csv")
    pred = pred[(pred.task == "time") & (pred.representation == "text")].copy()
    pred["error"] = (pred.pred - pred.truth).abs()
    counts = {"published": Counter(), "collected": Counter()}
    intervals = []
    for device, expected in FIXED_MAE.items():
        rows = pred[pred.dataset == device]
        fixed = rows.loc[rows.n_anchors == 3, "cond_id"].unique()
        subset = rows[rows.cond_id.isin(fixed) & rows.n_anchors.isin([0, 1, 3])]
        assert subset.groupby("n_anchors").size().tolist() == [len(fixed) * 36] * 3
        means = subset.groupby("n_anchors").error.mean().round(1).tolist()
        assert means == expected, (device, means)
        print(f"Table 5 {device}: {means}")
        if device == PHONE:
            check_phone_refit(rows)

        targets = rows.drop_duplicates("cond_id").set_index("cond_id")
        group = "collected" if device.startswith("collected") else "published"
        for k in ([3] if group == "collected" else [3, 5]):
            test = rows[rows.n_anchors == k]
            train = targets.drop(test.cond_id.unique())
            assert len(train) == k
            fit = np.polyfit(train.id_shannon, train.truth, 1)
            baseline = (np.polyval(fit, targets.id_shannon) - targets.truth).abs()
            for (model, prompt), calls in test.groupby(["model", "prompt_version"]):
                # Average calls within condition before paired resampling.
                errors = calls.groupby("cond_id").error.mean()
                diff = (errors - baseline.loc[errors.index]).to_numpy()
                rng = np.random.default_rng(518)
                draws = rng.choice(diff, (10000, len(diff))).mean(axis=1)
                lo, hi = np.percentile(draws, [2.5, 97.5])
                winner = "Fitts" if lo > 0 else "LLM" if hi < 0 else "includes zero"
                counts[group][winner] += 1
                if winner == "LLM":
                    assert (device, model, prompt, round(diff.mean(), 3)) == (PHONE, "z-ai/glm-5.3-flash", "v1", -0.012)
                intervals.append([device, k, model, prompt, diff.mean(), lo, hi, winner])
    assert counts["published"] == {"Fitts": 19, "includes zero": 29}
    assert counts["collected"] == {"Fitts": 5, "includes zero": 18, "LLM": 1}
    columns = ["dataset", "anchors", "model", "prompt", "llm_minus_fitts_ms", "lower", "upper", "interval"]
    pd.DataFrame(intervals, columns=columns).to_csv(ROOT / "deliverables/latex-report/tables/paired_intervals.csv", index=False)
    print("Paired intervals:", counts)


if __name__ == "__main__":
    main()
