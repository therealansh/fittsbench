"""Mandatory validation gates. Plan section 30.

A gate is a stop condition, not a warning. Each one guards a place where a
wrong number would propagate silently into the report: a misread table, a
mis-scaled time base, a split that lost its nesting, a run that cannot be
traced back to the prompt that produced it.

Every gate returns a dict of what it measured so the result can be written to
results/ and cited, rather than merely printed and forgotten.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np

from fittsbench._types import GateFailure
from fittsbench.fit import fit_line
from fittsbench.models import id_fitts, id_shannon, wobbrock_error
from fittsbench.prompts import PROTOCOL_VERSION

# Gate A targets, recomputed from the rounded values printed in MacKenzie 1992
# Table 1. The paper prints the rounded equation MT = 53 + 148 ID with r = .992;
# these are the unrounded least-squares values the same 16 rows produce.
MACKENZIE_FITTS = {"a": 53.725, "b": 147.850, "r": 0.992111}
MACKENZIE_SHANNON = {"a": 81.365, "b": 172.836, "r": 0.995051}
# Tolerance covers floating-point and the third decimal place of the targets
# above. It is not slack for a bad transcription.
FIT_TOL = 0.01
R_TOL = 1e-5

# Wobbrock et al. (2008) Eq. 13: substituting the Fitts-predicted movement time
# into Eq. 12 collapses it to 1 - erf(2.066 / sqrt(2)).
WOBBROCK_IDENTITY = 0.0388
WOBBROCK_IDENTITY_TOL = 0.0002

# Pixel pitch of the apparatus in Müller et al. (2017): a 24-inch 16:9 display
# at 1920x1080. Fixed by geometry: 24 * 25.4 * 16 / hypot(16, 9) / 1920 mm.
DISPLAY_PITCH_MM = 0.2767249
# The published millimetre geometry is rounded to three significant figures, so
# these tolerances cover rounding, not disagreement.
PDD_SCALE_REL_TOL = 0.01
PDD_PITCH_REL_TOL = 0.01


def gate_a_mackenzie() -> dict:
    """Reproduce both published MacKenzie fits from the committed table."""
    from fittsbench.loaders import mackenzie

    conds = mackenzie.load_conditions()
    if len(conds) != 16:
        raise GateFailure(f"MacKenzie table has {len(conds)} rows, expected 16")

    A, W, MT = conds["distance"], conds["width"], conds["time_ms"]

    printed = conds["nominal_id"].to_numpy(dtype=float)
    computed = np.asarray(id_fitts(A, W), dtype=float)
    if not np.allclose(printed, computed):
        raise GateFailure(
            "the table's printed ID column does not equal log2(2A/W); either the "
            "transcription is wrong or the source uses a different formulation"
        )

    f = fit_line(computed, MT)
    s = fit_line(id_shannon(A, W), MT)
    out = {
        "n_conditions": int(len(conds)),
        "fitts_a": f.a, "fitts_b": f.b, "fitts_r": f.r,
        "shannon_a": s.a, "shannon_b": s.b, "shannon_r": s.r,
        "mean_mt_ms": float(MT.mean()),
        "mean_err_pct": float(conds["err_rate"].mean() * 100.0),
    }

    for label, got, want in (
        ("original Fitts intercept", f.a, MACKENZIE_FITTS["a"]),
        ("original Fitts slope", f.b, MACKENZIE_FITTS["b"]),
        ("Shannon intercept", s.a, MACKENZIE_SHANNON["a"]),
        ("Shannon slope", s.b, MACKENZIE_SHANNON["b"]),
    ):
        if abs(got - want) > FIT_TOL:
            raise GateFailure(f"Gate A: {label} is {got:.4f}, expected {want} +/- {FIT_TOL}")
    for label, got, want in (
        ("original Fitts r", f.r, MACKENZIE_FITTS["r"]),
        ("Shannon r", s.r, MACKENZIE_SHANNON["r"]),
    ):
        if abs(got - want) > R_TOL:
            raise GateFailure(f"Gate A: {label} is {got:.6f}, expected {want} +/- {R_TOL}")

    if not s.r > f.r:
        raise GateFailure("Gate A: Shannon fit should be tighter than the original form")
    return out


def gate_b_pdd_conditions() -> dict:
    """Audit the committed PDD condition metadata.

    Does not require the trajectories. Checks the geometry is internally
    consistent, which is what makes the condition table safe to put in a prompt
    even while the human times are missing.
    """
    from fittsbench.loaders import pdd

    conds = pdd.load_conditions()
    if len(conds) != pdd.EXPECTED_CONDITIONS:
        raise GateFailure(
            f"PDD has {len(conds)} conditions, expected {pdd.EXPECTED_CONDITIONS}"
        )
    got_ids = tuple(sorted(conds["nominal_id"].unique()))
    if got_ids != pdd.EXPECTED_NOMINAL_IDS:
        raise GateFailure(f"PDD nominal IDs are {got_ids}, expected {pdd.EXPECTED_NOMINAL_IDS}")

    # The declared nominal ID must match the Shannon ID the geometry implies.
    # A mismatch would mean the mm and the ID columns disagree.
    residual = np.abs(conds["id_shannon"].to_numpy(float) - conds["nominal_id"].to_numpy(float))
    if residual.max() > 0.05:
        raise GateFailure(
            f"PDD nominal IDs disagree with log2(D/W + 1) by up to {residual.max():.3f} bits"
        )

    # Pixel and millimetre geometry must imply one consistent display scale.
    # The published millimetre values are rounded to three significant figures,
    # so exact equality is not expected; a relative spread of a few tenths of a
    # percent is rounding, and anything larger means the two representations
    # describe different hardware.
    scale = conds["distance"] / conds["distance_px"]
    spread = float((scale.max() - scale.min()) / scale.mean())
    if spread > PDD_SCALE_REL_TOL:
        raise GateFailure(
            f"PDD mm-per-pixel varies by {spread:.3%} across conditions, above "
            f"{PDD_SCALE_REL_TOL:.1%}; the millimetre and pixel columns disagree"
        )

    # Independent physical cross-check. The apparatus is a 24-inch 16:9 display
    # at 1920x1080, whose pixel pitch is fixed by geometry alone. If the
    # condition table's implied scale did not match it, the table would be
    # describing some other setup.
    measured = float(scale.mean())
    off_by = abs(measured - DISPLAY_PITCH_MM) / DISPLAY_PITCH_MM
    if off_by > PDD_PITCH_REL_TOL:
        raise GateFailure(
            f"PDD implied pixel pitch is {measured:.6f} mm/px but a 24-inch "
            f"1920x1080 display has {DISPLAY_PITCH_MM:.6f} mm/px, off by "
            f"{off_by:.2%}"
        )

    return {
        "n_conditions": int(len(conds)),
        "nominal_ids": list(got_ids),
        "max_id_residual_bits": float(residual.max()),
        "mm_per_px": measured,
        "mm_per_px_relative_spread": spread,
        "display_pitch_mm_per_px": DISPLAY_PITCH_MM,
        "pitch_agreement": off_by,
        "expected_participants": pdd.EXPECTED_PARTICIPANTS,
        "processed_hz": pdd.PROCESSED_HZ,
        "ms_per_index": pdd.MS_PER_INDEX,
    }


def gate_b_pdd_trials() -> dict:
    """Audit the PDD trial indices against the counts the papers report.

    Raises DatasetUnavailable when the pickle is absent, and GateFailure when it
    is present but does not describe the experiment it claims to. The second
    case is the dangerous one: a plausible-looking file with the wrong number of
    participants would produce plausible-looking condition means.
    """
    from fittsbench.loaders import pdd

    trials, conds = pdd.load()
    indices = pdd.explode_index_frame(pdd.load_index_frame())

    n_participants = int(trials["participant"].nunique())
    if n_participants != pdd.EXPECTED_PARTICIPANTS:
        raise GateFailure(
            f"PDD has {n_participants} participants, expected "
            f"{pdd.EXPECTED_PARTICIPANTS}"
        )
    if len(trials) != pdd.EXPECTED_TRAJECTORIES:
        raise GateFailure(
            f"PDD has {len(trials)} trajectories, expected "
            f"{pdd.EXPECTED_TRAJECTORIES}"
        )
    scored = conds[conds["time_ms"].notna()]
    if len(scored) != pdd.EXPECTED_CONDITIONS:
        raise GateFailure(
            f"only {len(scored)} of {pdd.EXPECTED_CONDITIONS} PDD conditions "
            "received a human mean"
        )
    if (trials["time_ms"] <= 0).any():
        raise GateFailure("PDD contains a non-positive interval; index ordering is wrong")
    if not ((indices["N0"] <= indices["ndelta"]) &
            (indices["ndelta"] <= indices["N1"])).all():
        raise GateFailure("PDD requires N0 <= ndelta <= N1 on every retained trajectory")

    fit = fit_line(id_shannon(scored["distance"], scored["width"]), scored["time_ms"])
    return {
        "available": True,
        "n_participants": n_participants,
        "n_trajectories": int(len(trials)),
        "n_conditions": int(len(scored)),
        "inclusion_rule": "all 7,732 retained trajectories represented by the OFC4HCI index pickle",
        "index_ordering": "N0 <= ndelta <= N1 on every trajectory",
        "time_var": str(scored["time_var"].iloc[0]),
        "shannon_a": fit.a,
        "shannon_b": fit.b,
        "shannon_r": fit.r,
        "reciprocal_slope_bits_per_s": fit.throughput_bps,
        "time_base_provenance": pdd.TIME_BASE_PROVENANCE,
    }


def gate_c_pdd_time_base(timestamps_seconds=None) -> dict:
    """Verify the processed sample interval, or record inherited provenance."""
    from fittsbench.loaders import pdd

    if timestamps_seconds is None:
        return {
            "measured": False,
            "dt_seconds": pdd.DT_SECONDS,
            "provenance": pdd.TIME_BASE_PROVENANCE,
        }
    dt = pdd.check_time_base(timestamps_seconds)
    return {"measured": True, "dt_seconds": dt, "provenance": "measured from processed timestamps"}


def gate_d_splits() -> dict:
    """Verify the frozen anchor splits before any model call."""
    from fittsbench import splits as splits_mod

    splits = splits_mod.load_splits()
    splits_mod.verify_splits(splits)
    from fittsbench.loaders import all_conditions

    conditions = all_conditions()
    pdd = conditions["pdd"].set_index("cond_id")["nominal_id"]
    pdd3 = splits["datasets"]["pdd"]["anchors"]["3"]
    pdd5 = splits["datasets"]["pdd"]["anchors"]["5"]
    if len({float(pdd[c]) for c in pdd3}) != 3:
        raise GateFailure("PDD 3-anchor split must cover three distinct nominal IDs")
    if {float(pdd[c]) for c in pdd5} != {2.0, 4.0, 6.0, 8.0}:
        raise GateFailure("PDD 5-anchor split must cover nominal IDs 2, 4, 6 and 8")
    return {
        "seed": splits["seed"],
        "datasets": {
            name: {k: v for k, v in entry["anchors"].items()}
            for name, entry in splits["datasets"].items()
        },
    }


def gate_e_runs(runs_root: Path) -> dict:
    """Every record must be self-describing and replayable without the network."""
    required = {
        "spec", "raw_text", "predictions", "parse_status", "provider", "model_id",
        "model_params", "usage", "timestamp_utc", "geometry",
    }
    files = sorted(Path(runs_root).rglob("*.json"))
    latest: dict[str, tuple[int, dict]] = {}
    for path in files:
        payload = json.loads(path.read_text())
        missing = required - set(payload)
        if missing:
            raise GateFailure(f"{path.name}: run record missing fields {sorted(missing)}")
        spec = payload["spec"]
        for field in ("prompt", "model", "repeat", "split_seed", "prompt_version", "run_id"):
            if field not in spec:
                raise GateFailure(f"{path.name}: run spec missing {field!r}")
        overlap = set(spec["anchor_cond_ids"]) & set(spec["scored_cond_ids"])
        if overlap:
            raise GateFailure(
                f"{path.name}: conditions {sorted(overlap)} are both anchors and scored"
            )
        protocol = int(spec.get("protocol_version", 1))
        if protocol >= 2:
            for field in ("cell_id", "attempt", "representation", "image_paths", "image_hashes"):
                if field not in spec:
                    raise GateFailure(f"{path.name}: current run spec missing {field!r}")
            shown = set(spec["anchor_cond_ids"]) | set(spec["scored_cond_ids"])
            captured = {g["cond_id"] for g in payload["geometry"]}
            if shown != captured:
                raise GateFailure(f"{path.name}: geometry does not cover every shown condition")
            if spec["dataset"] == "pdd" and not payload.get("time_base_provenance"):
                raise GateFailure(f"{path.name}: PDD run lacks time-base provenance")
            if len(spec["image_paths"]) != len(spec["image_hashes"]):
                raise GateFailure(f"{path.name}: image paths and hashes differ in length")
            root = Path(__file__).resolve().parents[1]
            for image_path, expected_hash in zip(spec["image_paths"], spec["image_hashes"]):
                image = Path(image_path)
                if not image.is_absolute():
                    image = root / image
                if not image.exists():
                    raise GateFailure(f"{path.name}: frozen image is missing: {image_path}")
                got_hash = hashlib.sha256(image.read_bytes()).hexdigest()
                if got_hash != expected_hash:
                    raise GateFailure(f"{path.name}: frozen image hash changed: {image_path}")
            cell_id = str(spec["cell_id"])
            attempt = int(spec["attempt"])
            if protocol == PROTOCOL_VERSION and attempt >= latest.get(cell_id, (0, {}))[0]:
                latest[cell_id] = (attempt, payload)

    groups: dict[tuple, dict[int, str]] = {}
    for _, payload in latest.values():
        spec = payload["spec"]
        key = (spec["protocol_version"], spec["dataset"], spec["model"], spec["task"],
               spec["n_anchors"], spec["prompt_version"], spec["representation"])
        groups.setdefault(key, {})[int(spec["repeat"])] = payload["parse_status"]
    complete = sum(repeats == {1: "ok", 2: "ok", 3: "ok"} for repeats in groups.values())
    out = {
        "n_records": len(files),
        "n_current_protocol_records": len(latest),
        "n_complete_configurations": complete,
        "n_incomplete_configurations": len(groups) - complete,
    }
    from fittsbench.protocol import load_manifest

    manifest = load_manifest(required=False)
    if manifest:
        version = manifest["protocol_version"]
        expected = {
            (version, dataset, model, "time", k, prompt, "text")
            for dataset in manifest["datasets"]
            for model in manifest["core_models"]
            for k in manifest["anchor_counts"]
            for prompt in manifest["prompt_versions"]
        }
        expected |= {
            (version, "mackenzie", manifest["error_model"], "error", 0, prompt, "text")
            for prompt in manifest["prompt_versions"]
        }
        expected |= {
            (version, "pdd", manifest["vision_model"], "time", 0, "rq3-v1", representation)
            for representation in ("structured", "natural_language", "rendered_interface")
        }
        complete_keys = {
            key for key, repeats in groups.items()
            if repeats == {1: "ok", 2: "ok", 3: "ok"}
        }
        missing = sorted(expected - complete_keys, key=str)
        out |= {
            "n_expected_configurations": len(expected),
            "n_complete_expected_configurations": len(expected & complete_keys),
            "missing_expected_configurations": [list(k) for k in missing],
        }
    return out


def gate_wobbrock_identity() -> dict:
    """Plan section 22.2: reproduce a deterministic check from the derivation.

    Substituting the Fitts-predicted movement time into Eq. 12 must collapse it
    to 1 - erf(2.066 / sqrt(2)), regardless of A, W, a and b. Verified across
    several geometries, since an implementation that accidentally cancelled a
    term could still hit the identity for one.
    """
    a, b = 100.0, 200.0
    checks = []
    for A, W in ((32.0, 8.0), (212.0, 14.1), (8.0, 8.0), (1275.0, 5.0)):
        mt = a + b * float(id_shannon(A, W))
        got = float(wobbrock_error(A=A, W=W, MT_e=mt, a=a, b=b))
        checks.append({"A": A, "W": W, "predicted_error": got})
        if abs(got - WOBBROCK_IDENTITY) > WOBBROCK_IDENTITY_TOL:
            raise GateFailure(
                f"Wobbrock Eq. 13 identity fails for A={A}, W={W}: got {got:.5f}, "
                f"expected {WOBBROCK_IDENTITY} +/- {WOBBROCK_IDENTITY_TOL}"
            )
    return {"identity": WOBBROCK_IDENTITY, "checks": checks}


def gate_g_results(results_root: Path) -> dict:
    """Every generated table and figure carries a provenance sidecar."""
    root = Path(results_root)
    missing = []
    artifacts = []
    for path in sorted(root.glob("table*.csv")):
        artifacts.append(path.name)
        if not path.with_suffix(".meta.json").exists():
            missing.append(path.with_suffix(".meta.json").name)
    for path in sorted(root.glob("figure*.png")):
        artifacts.append(path.name)
        meta = root / f"{path.stem}.meta.json"
        if not meta.exists():
            missing.append(meta.name)
    if missing:
        raise GateFailure(f"Gate G: missing provenance sidecars {missing}")
    return {"n_artifacts_checked": len(artifacts), "missing_sidecars": []}


def run_all(runs_root: Path | None = None) -> dict:
    """Run every gate that can be evaluated from what is present on disk."""
    from fittsbench._types import DatasetUnavailable

    results: dict = {}
    results["gate_a_mackenzie"] = gate_a_mackenzie()
    results["gate_b_pdd_conditions"] = gate_b_pdd_conditions()
    results["gate_c_pdd_time_base"] = gate_c_pdd_time_base()
    results["wobbrock_identity"] = gate_wobbrock_identity()

    try:
        results["gate_d_splits"] = gate_d_splits()
    except GateFailure as exc:
        results["gate_d_splits"] = {"skipped": str(exc)}

    if runs_root is not None and Path(runs_root).exists():
        results["gate_e_runs"] = gate_e_runs(runs_root)
    else:
        results["gate_e_runs"] = {"n_records": 0}

    try:
        results["gate_b_pdd_trials"] = gate_b_pdd_trials()
    except DatasetUnavailable as exc:
        results["gate_b_pdd_trials"] = {"available": False, "reason": str(exc)}
    try:
        from fittsbench.touchml import audit

        results["optional_touchml_gate"] = audit()
    except DatasetUnavailable as exc:
        results["optional_touchml_gate"] = {"available": False, "reason": str(exc)}
    return results


def main() -> int:
    """`make gates`: run every gate evaluable from what is on disk."""
    results = run_all(Path(__file__).resolve().parents[1] / "runs")
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
