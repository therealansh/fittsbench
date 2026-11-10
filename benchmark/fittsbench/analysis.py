"""Turn data/ and runs/ into results/.

Reads only; writes only into results/. Never imports the provider layer, which
is what makes `make all` runnable with no API key and no spend. The
architecture test enforces that.

Everything downstream derives from one tidy frame, results/predictions.csv, so
any number in the report resolves to a filter over that file and every row
names the run that produced it.
"""

from __future__ import annotations

import json
import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fittsbench import baselines, metrics  # noqa: E402
from fittsbench._types import DatasetUnavailable  # noqa: E402
from fittsbench.conditions import equal_id_pairs  # noqa: E402
from fittsbench.fit import fit_line, loo_cv_mae  # noqa: E402
from fittsbench.models import id_fitts, id_shannon, wobbrock_error  # noqa: E402
from fittsbench.prompts import PROTOCOL_VERSION  # noqa: E402

RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

PREDICTIONS_COLS = [
    "run_id", "cell_id", "protocol_version", "attempt", "dataset", "model", "task",
    "time_var", "n_anchors", "prompt_version", "representation", "anchor_cond_ids",
    "repeat", "cond_id", "distance", "width", "geom_units", "id_shannon", "nominal_id",
    "truth", "pred", "parse_status", "served_model", "served_provider",
]

GROUP = [
    "protocol_version", "dataset", "model", "task", "n_anchors", "prompt_version",
    "representation",
]


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


_LATEX_ESCAPES = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                  "_": r"\_", "{": r"\{", "}": r"\}"}


def _latex_cell(value) -> str:
    if isinstance(value, float):
        return "" if not np.isfinite(value) else f"{value:.3f}"
    text = str(value)
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)


def to_latex(frame: pd.DataFrame) -> str:
    """Minimal LaTeX tabular.

    Written by hand rather than via pandas, whose `to_latex` routes through
    Styler and would pull in jinja2 as a dependency for what is a dozen lines
    of string joining.
    """
    if frame.empty:
        return "% empty table\n"
    cols = list(frame.columns)
    header = " & ".join(_latex_cell(c) for c in cols) + r" \\"
    body = [
        " & ".join(_latex_cell(v) for v in row) + r" \\"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join(
        [r"\begin{tabular}{" + "l" * len(cols) + "}", r"\hline", header, r"\hline",
         *body, r"\hline", r"\end{tabular}", ""]
    )


def write_table(name: str, frame: pd.DataFrame, provenance: dict) -> Path:
    """Write one table as csv and tex, with a provenance sidecar.

    The sidecar is the mechanism behind Gate G: every number in the report must
    trace from source data through loader output and a run file to the table
    that prints it.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS / f"{name}.csv"
    frame.to_csv(csv_path, index=False)
    (RESULTS / f"{name}.tex").write_text(to_latex(frame))
    (RESULTS / f"{name}.meta.json").write_text(
        json.dumps({"table": name, "n_rows": int(len(frame)), "git_sha": _git_sha(),
                    **provenance}, indent=2, default=str)
    )
    return csv_path


def _save_figure(fig, name: str, run_ids=()) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(RESULTS / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    (RESULTS / f"{name}.meta.json").write_text(
        json.dumps({"figure": name, "git_sha": _git_sha(), "runs": sorted(set(run_ids)),
                    "sources": "data/README.md"}, indent=2)
    )


# ---------------------------------------------------------------------------
# Predictions frame
# ---------------------------------------------------------------------------

def _cell_id(spec: dict) -> str:
    if spec.get("cell_id"):
        return str(spec["cell_id"])
    payload = {k: v for k, v in spec.items() if k not in {"attempt", "cell_id", "run_id"}}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def build_predictions(
    runs_root: Path = RUNS,
    conditions_by_dataset: dict | None = None,
    protocol_version: int | None = PROTOCOL_VERSION,
):
    """Walk runs/, join each prediction to its condition, return the tidy frame.

    Failed and errored runs contribute rows with a missing prediction rather
    than no rows, so the failure rate is computed from what the matrix actually
    attempted.
    """
    if conditions_by_dataset is None:
        from fittsbench.loaders import all_conditions

        conditions_by_dataset = all_conditions()

    latest: dict[str, tuple[int, dict]] = {}
    for path in sorted(Path(runs_root).rglob("*.json")):
        payload = json.loads(path.read_text())
        spec = payload["spec"]
        if protocol_version is not None and int(spec.get("protocol_version", 1)) != protocol_version:
            continue
        cell_id = _cell_id(spec)
        attempt = int(spec.get("attempt", 1))
        if attempt >= latest.get(cell_id, (0, {}))[0]:
            latest[cell_id] = (attempt, payload)

    rows: list[dict] = []
    for cell_id, (attempt, payload) in sorted(latest.items()):
        spec = payload["spec"]
        dataset = spec["dataset"]
        representation = spec.get("representation", "text")
        if representation == "offgrid":
            from fittsbench.offgrid import load as load_offgrid

            conds = load_offgrid(dataset).set_index("cond_id")
        elif dataset not in conditions_by_dataset:
            print(f"skipping run {spec.get('run_id', cell_id)}: unknown dataset {dataset!r}")
            continue
        else:
            conds = conditions_by_dataset[dataset].set_index("cond_id")

        params = payload.get("model_params") or {}
        served_model = str(params.get("served_model") or params.get("model") or "")
        served_provider = str(params.get("served_provider") or "")

        by_id = {p["cond_id"]: p["value"] for p in payload["predictions"]}
        for cond_id in spec["scored_cond_ids"]:
            if cond_id not in conds.index:
                continue
            row = conds.loc[cond_id]
            truth = row["time_ms"] if spec["task"] == "time" else row["err_rate"]
            rows.append(
                {
                    "run_id": spec["run_id"],
                    "cell_id": cell_id,
                    "protocol_version": int(spec.get("protocol_version", 1)),
                    "attempt": attempt,
                    "dataset": dataset,
                    "model": spec["model"],
                    "task": spec["task"],
                    "time_var": spec["time_var"],
                    "n_anchors": spec["n_anchors"],
                    "prompt_version": spec["prompt_version"],
                    "representation": representation,
                    "anchor_cond_ids": ";".join(spec.get("anchor_cond_ids", [])),
                    "repeat": spec["repeat"],
                    "cond_id": cond_id,
                    "distance": float(row["distance"]),
                    "width": float(row["width"]),
                    "geom_units": row["geom_units"],
                    "id_shannon": float(row["id_shannon"]),
                    "nominal_id": float(row["nominal_id"]),
                    "truth": float(truth) if pd.notna(truth) else np.nan,
                    "pred": by_id.get(cond_id, np.nan),
                    "parse_status": payload["parse_status"],
                    "served_model": served_model,
                    "served_provider": served_provider,
                }
            )
    return pd.DataFrame(rows, columns=PREDICTIONS_COLS)


def _repeat_matrix(sub: pd.DataFrame):
    """(truth, [preds per repeat]) for one configuration, aligned by condition."""
    wide = sub.pivot_table(index="cond_id", columns="repeat", values="pred", dropna=False)
    truth = sub.groupby("cond_id")["truth"].first().reindex(wide.index)
    return truth.to_numpy(float), [wide[c].to_numpy(float) for c in wide.columns], wide.index


def _complete_groups(pred: pd.DataFrame):
    """Yield only configurations with three successful, aligned repeats."""
    for keys, sub in pred.groupby(GROUP):
        by_repeat = sub.groupby("repeat")
        if set(by_repeat.groups) != {1, 2, 3}:
            continue
        if any((g["parse_status"] != "ok").any() for _, g in by_repeat):
            continue
        condition_sets = [set(g["cond_id"]) for _, g in by_repeat]
        if not condition_sets or any(s != condition_sets[0] for s in condition_sets[1:]):
            continue
        yield keys, sub


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def table1_dataset_validation(conditions_by_dataset: dict) -> pd.DataFrame:
    """Fitted baselines per dataset, with the ID formulation named explicitly.

    A row is emitted per formulation, never one row with an unnamed slope: the
    original Fitts and Shannon forms produce different coefficients from the
    same data, so a table that does not say which one it used is unusable.
    """
    rows = []
    for name, conds in sorted(conditions_by_dataset.items()):
        usable = conds[conds["time_ms"].notna()]
        if len(usable) < 3:
            rows.append(
                {
                    "dataset": name, "dependent_variable": conds["time_var"].iloc[0],
                    "id_formulation": "n/a", "n_conditions": int(len(conds)),
                    "aggregation": "n/a", "a": np.nan, "b": np.nan, "r": np.nan,
                    "loo_cv_mae_ms": np.nan, "reciprocal_slope_bits_per_s": np.nan,
                    "provenance": "no human times available; see data/README.md",
                }
            )
            continue
        for label, ids in (
            ("original Fitts log2(2A/W)", id_fitts(usable["distance"], usable["width"])),
            ("Shannon log2(A/W+1)", id_shannon(usable["distance"], usable["width"])),
        ):
            f = fit_line(ids, usable["time_ms"])
            rows.append(
                {
                    "dataset": name,
                    "dependent_variable": usable["time_var"].iloc[0],
                    "id_formulation": label,
                    "n_conditions": int(len(usable)),
                    "aggregation": (
                        "equal-weight participant means" if name == "pdd"
                        else "published condition means"
                    ),
                    "a": f.a, "b": f.b, "r": f.r,
                    "loo_cv_mae_ms": loo_cv_mae(ids, usable["time_ms"]),
                    "reciprocal_slope_bits_per_s": f.throughput_bps,
                    "provenance": usable["source"].iloc[0],
                }
            )
    return pd.DataFrame(rows)


def _score_block(sub: pd.DataFrame, conds: pd.DataFrame) -> dict:
    truth, reps, index = _repeat_matrix(sub)
    errors = metrics.condition_errors(truth, reps)
    lo, hi = metrics.bootstrap_ci(errors) if len(index) > 1 else (np.nan, np.nan)
    mean_pred = np.nanmean(np.vstack(reps), axis=0)
    ids = np.asarray(id_shannon(
        conds.set_index("cond_id").loc[index, "distance"],
        conds.set_index("cond_id").loc[index, "width"],
    ), dtype=float)
    # Five anchors in a six-condition study leave no identifiable diagnostic line.
    implied = metrics.implied_line(ids, mean_pred) if len(np.unique(ids)) > 1 else None
    recalibrated = (metrics.recalibrated_mae(truth, mean_pred)
                   if len(index) > 1 and not np.allclose(mean_pred, mean_pred[0]) else np.nan)
    return {
        "n_conditions": int(len(index)),
        "n_repeats": len(reps),
        "primary_mae": metrics.primary_mae(truth, reps),
        "ci_lo": lo,
        "ci_hi": hi,
        "rmse_mean_over_repeats": float(np.mean([metrics.rmse(truth, p) for p in reps])),
        "spearman": metrics.spearman(truth, mean_pred) if len(index) > 1 else np.nan,
        "repeat_maes": ";".join(f"{v:.2f}" for v in metrics.repeat_maes(truth, reps)),
        "repeat_sd": metrics.repeat_sd(truth, reps),
        "implied_a": implied.a if implied else np.nan,
        "implied_b": implied.b if implied else np.nan,
        "recalibrated_mae": recalibrated,
        "run_ids": ";".join(sorted(sub["run_id"].unique())),
    }


def table2_rq1(pred: pd.DataFrame, conditions_by_dataset: dict) -> pd.DataFrame:
    """RQ1: zero-shot prediction, one row per dataset x model x prompt version."""
    rows = []
    candidates = pred[(pred["task"] == "time") & (pred["n_anchors"] == 0)
                      & (pred["representation"] == "text")]
    for keys, sub in _complete_groups(candidates):
        dataset = keys[1]
        rows.append(dict(zip(GROUP, keys)) | _score_block(sub, conditions_by_dataset[dataset]))
    return pd.DataFrame(rows)


def table3_rq2(pred: pd.DataFrame, conditions_by_dataset: dict, splits: dict) -> pd.DataFrame:
    """RQ2: calibration, with the same-anchor regression on identical anchors."""
    rows = []
    candidates = pred[(pred["task"] == "time") & (pred["representation"] == "text")]
    for keys, sub in _complete_groups(candidates):
        _, dataset, model, task, k, version, representation = keys
        conds = conditions_by_dataset[dataset]
        block = dict(zip(GROUP, keys)) | _score_block(sub, conds)

        anchors = [c for c in str(sub["anchor_cond_ids"].iloc[0]).split(";") if c]
        held = conds[conds["cond_id"].isin(sub["cond_id"].unique())]
        block["method"] = "llm"
        if k >= 2 and held["time_ms"].notna().any():
            fit = baselines.same_anchor_fit(conds, anchors)
            block["same_anchor_fitts_a"] = fit.a
            block["same_anchor_fitts_b"] = fit.b
            block["same_anchor_fits_mae"] = metrics.mae(
                held["time_ms"], baselines.predict(fit, held)
            )
            # Simple interpolation baseline, defined only between the anchors.
            # Scored on the interpolable subset alone, with its size reported,
            # because averaging over a different set of conditions than the
            # other columns would not be a like-for-like comparison.
            interp = baselines.interpolate(conds, anchors, held)
            inside = np.isfinite(interp)
            block["interpolation_n"] = int(inside.sum())
            block["interpolation_mae"] = (
                metrics.mae(held["time_ms"].to_numpy()[inside], interp[inside])
                if inside.any() else np.nan
            )
        else:
            # A two-parameter line is not identifiable from one anchor, so the
            # 1-anchor row is exploratory and has no regression counterpart.
            block["same_anchor_fits_mae"] = np.nan
            block["same_anchor_fitts_a"] = np.nan
            block["same_anchor_fitts_b"] = np.nan
            block["interpolation_mae"] = np.nan
            block["interpolation_n"] = 0
        rows.append(block)
    return pd.DataFrame(rows)


def table4_equal_id(pred: pd.DataFrame, conditions_by_dataset: dict) -> pd.DataFrame:
    """The equal-ID diagnostic. Diagnostic only; see metrics.equal_id_delta."""
    rows = []
    candidates = pred[(pred["task"] == "time") & (pred["dataset"] == "pdd")
                      & (pred["representation"] == "text")]
    for keys, sub in _complete_groups(candidates):
        dataset = keys[1]
        pairs = equal_id_pairs(conditions_by_dataset[dataset])
        if not pairs:
            continue
        mean_pred = sub.groupby("cond_id")["pred"].mean().to_dict()
        delta = metrics.equal_id_delta(mean_pred, pairs)
        for _, r in delta.iterrows():
            meta = conditions_by_dataset[dataset].set_index("cond_id")
            a, b = meta.loc[r["cond_a"]], meta.loc[r["cond_b"]]
            rows.append(
                dict(zip(GROUP, keys))
                | r.to_dict()
                | {
                    "run_ids": ";".join(sorted(sub["run_id"].unique())),
                    "nominal_id": float(a["nominal_id"]),
                    "distance_a_mm": float(a["distance"]), "width_a_mm": float(a["width"]),
                    "distance_b_mm": float(b["distance"]), "width_b_mm": float(b["width"]),
                }
            )
    return pd.DataFrame(rows)


def table5_rq3(pred: pd.DataFrame) -> pd.DataFrame:
    """RQ3: one row per PDD condition with all three representations."""
    wanted = {"structured", "natural_language", "rendered_interface"}
    candidates = pred[(pred["dataset"] == "pdd") & (pred["task"] == "time")
                      & (pred["n_anchors"] == 0) & pred["representation"].isin(wanted)]
    long = []
    for keys, sub in _complete_groups(candidates):
        info = dict(zip(GROUP, keys)) | {"run_ids": ";".join(sorted(sub["run_id"].unique()))}
        for cond_id, rows in sub.groupby("cond_id"):
            values = rows.sort_values("repeat")["pred"].to_numpy(float)
            truth = float(rows["truth"].iloc[0])
            long.append(
                info | {"cond_id": cond_id, "truth_ms": truth,
                        "prediction_ms": float(values.mean()),
                        "abs_error_ms": float(np.mean(np.abs(values - truth))),
                        "ensemble_abs_error_ms": float(abs(values.mean() - truth)),
                        "repeat_sd_ms": float(np.std(values, ddof=1))}
            )
    if not long:
        return pd.DataFrame()

    frame = pd.DataFrame(long)
    rows = []
    for keys, group in frame.groupby(["protocol_version", "dataset", "model", "cond_id", "truth_ms"]):
        if set(group["representation"]) != wanted:
            continue
        row = dict(zip(["protocol_version", "dataset", "model", "cond_id", "truth_ms"], keys))
        row["run_ids"] = ";".join(sorted({rid for text in group["run_ids"]
                                          for rid in text.split(";") if rid}))
        for item in group.itertuples():
            prefix = item.representation
            row[f"{prefix}_prediction_ms"] = item.prediction_ms
            row[f"{prefix}_abs_error_ms"] = item.abs_error_ms
            row[f"{prefix}_ensemble_abs_error_ms"] = item.ensemble_abs_error_ms
            row[f"{prefix}_repeat_sd_ms"] = item.repeat_sd_ms
        rows.append(row)
    return pd.DataFrame(rows)


def table6_error_rate(conditions_by_dataset: dict, pred: pd.DataFrame | None = None):
    """Secondary transfer analysis: Wobbrock error model vs observed error.

    Human ground truth is MacKenzie's observed error column. The Wobbrock
    prediction is a model output being compared against it, never a stand-in
    for it.

    Read this table with its structural limitation in view. Wobbrock's Eq. 12
    predicts error from how far the actual movement time departs from what a
    reference Fitts law predicts. Here the reference law is fitted to the very
    movement times that are then fed back in as MT_e, so the residuals are
    mean-zero by construction and the predictions are pinned near the canonical
    4%. The `mt_residual_ms` column is included precisely so this is visible:
    the prediction is very nearly a monotone function of it.

    Wobbrock et al. obtained R-squared = .959 because their experiment
    manipulated movement time independently of the reference law. MacKenzie's
    table has one aggregate time per condition, recorded at whatever
    speed-accuracy operating point the participants chose, so it contains no
    such independent variation. A weak fit here is therefore expected and is a
    statement about the transfer, not evidence against the published model.
    """
    conds = conditions_by_dataset.get("mackenzie")
    if conds is None or conds["err_rate"].isna().all():
        return pd.DataFrame()

    usable = conds[conds["time_ms"].notna() & conds["err_rate"].notna()]
    ids = id_shannon(usable["distance"], usable["width"])
    fit = fit_line(ids, usable["time_ms"])

    predicted = wobbrock_error(
        A=usable["distance"], W=usable["width"], MT_e=usable["time_ms"], a=fit.a, b=fit.b
    )
    residual = usable["time_ms"].to_numpy(float) - np.asarray(
        fit.predict(ids), dtype=float
    )
    out = pd.DataFrame(
        {
            "cond_id": usable["cond_id"].to_numpy(),
            "distance": usable["distance"].to_numpy(),
            "width": usable["width"].to_numpy(),
            "id_shannon": np.asarray(ids, dtype=float),
            "mt_residual_ms": residual,
            "observed_error_pct": usable["err_rate"].to_numpy() * 100.0,
            "wobbrock_error_pct": np.asarray(predicted, dtype=float) * 100.0,
        }
    )
    out["wobbrock_abs_error_pct"] = (
        out["wobbrock_error_pct"] - out["observed_error_pct"]
    ).abs()

    if pred is None or pred.empty:
        return out

    candidates = pred[(pred["task"] == "error") & (pred["dataset"] == "mackenzie")
                      & (pred["representation"] == "text")]
    blocks = []
    for keys, sub in _complete_groups(candidates):
        one = out.copy()
        mean_pred = sub.groupby("cond_id")["pred"].mean() * 100.0
        one["llm_error_pct"] = one["cond_id"].map(mean_pred)
        one["llm_ensemble_abs_error_pct"] = (one["llm_error_pct"] - one["observed_error_pct"]).abs()
        repeat_errors = sub.assign(error=(sub['pred'] - sub['truth']).abs() * 100).groupby('cond_id').error.mean()
        one["llm_abs_error_pct"] = one['cond_id'].map(repeat_errors)
        one["run_ids"] = ";".join(sorted(sub["run_id"].unique()))
        for key, value in zip(GROUP, keys):
            one[key] = value
        blocks.append(one)
    return pd.concat(blocks, ignore_index=True) if blocks else out


def table_pdd_sensitivity() -> pd.DataFrame:
    """Primary/secondary PDD outcomes under both aggregation rules."""
    from fittsbench.conditions import condition_means
    from fittsbench.loaders import pdd

    rows = []
    for time_var in (pdd.PRIMARY_TIME_VAR, pdd.SECONDARY_TIME_VAR):
        trials, conds = pdd.load(time_var)
        means = condition_means(trials).set_index("cond_id")
        for condition in conds.itertuples():
            mean = means.loc[condition.cond_id]
            rows.append(
                {"cond_id": condition.cond_id, "nominal_id": condition.nominal_id,
                 "distance_mm": condition.distance, "width_mm": condition.width,
                 "time_var": time_var, "participant_weighted_ms": mean.time_ms,
                 "pooled_trial_ms": mean.pooled_time_ms,
                 "pooled_minus_primary_ms": mean.pooled_time_ms - mean.time_ms,
                 "n_participants": int(mean.n_participants), "n_trials": int(mean.n_trials)}
            )
    return pd.DataFrame(rows)


def table8_routing(pred: pd.DataFrame) -> pd.DataFrame:
    """Whether the repeats of one configuration were served consistently.

    A router can send the same model slug to different upstream providers, or
    substitute a different model, between calls. If that happens across the
    three repeats of one configuration, the repeat SD the protocol reports
    stops being a measure of model stochasticity and becomes a mixture of that
    and routing. This table makes the condition visible instead of letting it
    average into a headline number.

    `consistent` False is not automatically an error. It means the spread for
    that row must be described as including routing variation, or the run
    repeated with the provider pinned.
    """
    if pred.empty:
        return pd.DataFrame(
            columns=GROUP + ["n_runs", "served_models", "served_providers", "consistent"]
        )
    pred = pred.copy()
    for column, default in (("protocol_version", 1), ("representation", "text")):
        if column not in pred:
            pred[column] = default
    rows = []
    per_run = pred.groupby(GROUP + ["run_id"], as_index=False)[
        ["served_model", "served_provider"]
    ].first()
    # OpenRouter used both labels for the same first-party Gemini endpoint
    # during this collection. Keep Vertex distinct; only collapse the alias.
    per_run["served_provider"] = per_run["served_provider"].replace(
        {"Google": "Google AI Studio"}
    )
    for keys, sub in per_run.groupby(GROUP):
        models = sorted({m for m in sub["served_model"] if m})
        providers = sorted({p for p in sub["served_provider"] if p})
        rows.append(
            dict(zip(GROUP, keys))
            | {
                "n_runs": int(len(sub)),
                "served_models": ";".join(models),
                "served_providers": ";".join(providers),
                "consistent": len(models) <= 1 and len(providers) <= 1,
            }
        )
    return pd.DataFrame(rows)


def table7_failures(pred: pd.DataFrame) -> pd.DataFrame:
    """Parse failure rate per model, computed from what runs/ contains."""
    if pred.empty:
        return pd.DataFrame(columns=["model", "n_runs", "n_failed", "failure_rate"])
    per_run = pred.groupby(["model", "run_id"], as_index=False)["parse_status"].first()
    rows = []
    for model, sub in per_run.groupby("model"):
        failed = int((sub["parse_status"] != "ok").sum())
        rows.append({"model": model, "n_runs": len(sub), "n_failed": failed,
                     "failure_rate": failed / len(sub)})
    return pd.DataFrame(rows)


def table_split_sensitivity(conditions_by_dataset: dict, splits: dict) -> pd.DataFrame:
    """Where the pre-registered split sits among all admissible splits.

    Classical baseline only. Plan section 17.3: this is what makes a statement
    about split sensitivity affordable without re-running the models.
    """
    rows = []
    for name, conds in sorted(conditions_by_dataset.items()):
        if conds["time_ms"].isna().all() or name not in splits["datasets"]:
            continue
        for k_str, anchors in sorted(splits["datasets"][name]["anchors"].items()):
            k = int(k_str)
            if k < 2:
                continue
            rows.append({"dataset": name, "n_anchors": k}
                        | baselines.split_sensitivity(conds, k, anchors))
    return pd.DataFrame(rows)


def table_offgrid_reference() -> pd.DataFrame:
    """Frozen optional geometry and its explicitly non-human fit proxy."""
    from fittsbench.offgrid import load

    frame = load().copy()
    return frame[
        [
            "dataset", "cond_id", "distance", "width", "geom_units",
            "id_shannon", "roundness", "time_ms", "time_var", "source",
            "human_ground_truth",
        ]
    ].rename(columns={"time_ms": "fit_proxy_ms"})


def table_offgrid_scores(pred: pd.DataFrame) -> pd.DataFrame:
    """LLM error against the fit proxy; never human MAE or a memorisation test."""
    from fittsbench.offgrid import all_conditions as offgrid_conditions

    rows = []
    candidates = pred[(pred["task"] == "time") & (pred["representation"] == "offgrid")]
    conditions = offgrid_conditions()
    for keys, sub in _complete_groups(candidates):
        dataset = keys[1]
        rows.append(
            dict(zip(GROUP, keys))
            | _score_block(sub, conditions[dataset])
            | {
                "truth_source": f"fit_proxy:{dataset}",
                "human_ground_truth": False,
                "interpretation": "parametric stress test only",
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def figure1_time_vs_id(conditions_by_dataset: dict, pred: pd.DataFrame, dataset: str, name: str):
    conds = conditions_by_dataset[dataset]
    usable = conds[conds["time_ms"].notna()]
    if usable.empty:
        return
    fig, ax = plt.subplots()
    ids = np.asarray(id_shannon(usable["distance"], usable["width"]), dtype=float)
    ax.scatter(ids, usable["time_ms"], marker="o", label="human condition mean")

    fit = fit_line(ids, usable["time_ms"])
    grid = np.linspace(ids.min(), ids.max(), 50)
    ax.plot(grid, fit.predict(grid),
            label=f"Shannon Fitts fit: {fit.a:.0f} + {fit.b:.0f} ID (r={fit.r:.3f})")

    run_ids = []
    if not pred.empty:
        candidates = pred[(pred["dataset"] == dataset) & (pred["task"] == "time")
                          & (pred["n_anchors"] == 0) & (pred["representation"] == "text")]
        for keys, g in _complete_groups(candidates):
            run_ids.extend(g["run_id"].unique())
            model, version = keys[2], keys[5]
            m = g.groupby("cond_id").agg({"id_shannon": "first", "pred": "mean"})
            ax.scatter(m["id_shannon"], m["pred"], marker="x", label=f"{model} {version}")

    ax.set_xlabel("index of difficulty (bits, Shannon)")
    ax.set_ylabel(f"{usable['time_var'].iloc[0]} (ms)")
    ax.legend(fontsize="small")
    _save_figure(fig, name, run_ids)


def figure3_calibration_curve(table3: pd.DataFrame):
    name = "figure3_calibration"
    if table3.empty:
        return
    fig, ax = plt.subplots()
    for (dataset, model, version), g in table3.groupby(["dataset", "model", "prompt_version"]):
        g = g.sort_values("n_anchors")
        ax.plot(g["n_anchors"], g["primary_mae"], marker="o",
                label=f"{model} {version} on {dataset}")
    for dataset, g in table3.groupby("dataset"):
        baseline = g.groupby("n_anchors", as_index=False)["same_anchor_fits_mae"].first()
        baseline = baseline[baseline["same_anchor_fits_mae"].notna()]
        if not baseline.empty:
            ax.plot(baseline["n_anchors"], baseline["same_anchor_fits_mae"], marker="s",
                    linestyle="--", label=f"same-anchor Fitts on {dataset}")
    ax.set_xlabel("number of measured anchors shown")
    ax.set_ylabel("primary MAE (ms)")
    ax.legend(fontsize="small")
    run_ids = [rid for text in table3.get("run_ids", []) for rid in str(text).split(";") if rid]
    _save_figure(fig, name, run_ids)


def figure4_equal_id(table4: pd.DataFrame):
    if table4.empty:
        return
    summary = table4.groupby(["model", "nominal_id"], as_index=False)["abs_delta"].mean()
    fig, ax = plt.subplots()
    for model, group in summary.groupby("model"):
        ax.plot(group["nominal_id"], group["abs_delta"], marker="o", label=model)
    ax.set_xlabel("nominal Shannon ID (bits)")
    ax.set_ylabel("equal-ID absolute prediction difference (ms)")
    ax.legend(fontsize="small")
    run_ids = [rid for text in table4.get("run_ids", []) for rid in str(text).split(";") if rid]
    _save_figure(fig, "figure4_equal_id", run_ids)


def figure5_representation(table5: pd.DataFrame):
    if table5.empty:
        return
    columns = [f"{r}_abs_error_ms" for r in
               ("structured", "natural_language", "rendered_interface")]
    summary = table5.groupby("model")[columns].mean()
    fig, ax = plt.subplots()
    summary.plot.bar(ax=ax)
    ax.set_ylabel("mean absolute error (ms)")
    ax.set_xlabel("vision-capable model")
    ax.legend(["structured", "natural language", "rendered interface"], fontsize="small")
    run_ids = [rid for text in table5.get("run_ids", []) for rid in str(text).split(";") if rid]
    _save_figure(fig, "figure5_representation", run_ids)


def figure6_error_rate(table6: pd.DataFrame):
    name = "figure6_error_rate"
    if table6.empty:
        return
    fig, ax = plt.subplots()
    base = table6.drop_duplicates("cond_id")
    ax.scatter(base["width"], base["observed_error_pct"], marker="o", label="observed (human)")
    ax.scatter(base["width"], base["wobbrock_error_pct"], marker="x", label="Wobbrock model")
    if "llm_error_pct" in table6 and table6["llm_error_pct"].notna().any():
        for (model, version), group in table6.groupby(["model", "prompt_version"]):
            ax.scatter(group["width"], group["llm_error_pct"], marker="+",
                       label=f"{model} {version}")
    ax.set_xlabel("target width (experimental units)")
    ax.set_ylabel("error rate (percent)")
    ax.legend(fontsize="small")
    run_ids = [rid for text in table6.get("run_ids", []) for rid in str(text).split(";") if rid]
    _save_figure(fig, name, run_ids)


def figure_offgrid_reference(table: pd.DataFrame):
    """Show the frozen synthetic geometry and fit-proxy line without LLM data."""
    if table.empty:
        return
    fig, ax = plt.subplots()
    for dataset, group in table.groupby("dataset"):
        ax.scatter(
            group["id_shannon"], group["fit_proxy_ms"],
            c=group["roundness"], cmap="viridis", label=dataset,
        )
    ax.set_xlabel("index of difficulty (bits, Shannon)")
    ax.set_ylabel("fit-proxy time (ms; not human ground truth)")
    ax.legend(fontsize="small")
    _save_figure(fig, "figure_optional_offgrid_reference")


def figure_personal_device(summary: pd.DataFrame):
    """Optional measured phone/trackpad timing, kept separate from core RQs."""
    if summary.empty:
        return
    fig, ax = plt.subplots()
    for (participant, device), group in summary.groupby(["participant_id", "device"]):
        ids = id_shannon(group["amplitude_mm"], group["width_mm"])
        ax.scatter(ids, group["mean_time_ms"], label=f"{participant} ({device})")
    ax.set_xlabel("index of difficulty (bits, Shannon)")
    ax.set_ylabel("personal-device selection time (ms)")
    ax.legend(fontsize="small")
    _save_figure(fig, "figure_optional_personal_device")


def figure_touchml_accuracy(summary: pd.DataFrame):
    """Optional TouchML hit rates; crosshairs have no defined hit flag."""
    usable = summary[summary["observed_hit_rate"].notna()]
    if usable.empty:
        return
    pivot = usable.pivot(index="target_type", columns="posture", values="observed_hit_rate")
    order = [name for name in ("key", "app", "full_width") if name in pivot.index]
    fig, ax = plt.subplots()
    (pivot.loc[order] * 100.0).plot.bar(ax=ax)
    ax.set_xlabel("TouchML target type")
    ax.set_ylabel("observed hit rate (percent)")
    ax.legend(title="posture", fontsize="small")
    _save_figure(fig, "figure_optional_touchml_accuracy")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    """`make figures`: rebuild predictions.csv, then every table and figure."""
    from fittsbench import gates, splits as splits_mod
    from fittsbench.loaders import all_conditions, survey

    RESULTS.mkdir(parents=True, exist_ok=True)
    conds = all_conditions()
    personal_summary = None
    try:
        from fittsbench.loaders import heldout

        _, personal_conditions = heldout.load()
        personal_summary = heldout.summary()
        conds["heldout"] = personal_conditions
    except (DatasetUnavailable, FileNotFoundError) as exc:
        print(f"optional personal-device data unavailable: {exc}")
    _, reasons = survey()
    for reason in sorted(reasons.values()):
        print(f"unavailable: {reason}")

    gate_results = gates.run_all(RUNS)
    (RESULTS / "gates.json").write_text(json.dumps(gate_results, indent=2, default=str))
    print("gates: A, B, C and the Wobbrock identity passed")

    pred = build_predictions(RUNS, conds)
    from fittsbench.protocol import load_manifest

    manifest = load_manifest(required=False)
    if manifest:
        pred = pred[pred["model"].isin(manifest["core_models"])].reset_index(drop=True)
    pred.to_csv(RESULTS / "predictions.csv", index=False)
    print(f"predictions.csv: {len(pred)} rows from {pred['run_id'].nunique()} runs")

    prov = {"runs": sorted(pred["run_id"].unique().tolist()), "sources": "data/README.md"}
    # One flat condition table across datasets. The explorer needs geometry and
    # human means before any model run exists, so this cannot come from
    # predictions.csv.
    pd.concat(conds.values(), ignore_index=True).to_csv(RESULTS / "conditions.csv", index=False)

    errors = table6_error_rate(conds, pred)
    offgrid_reference = table_offgrid_reference()
    write_table("table1_dataset_validation", table1_dataset_validation(conds), prov)
    write_table("table_pdd_sensitivity", table_pdd_sensitivity(), prov)
    write_table("table6_error_rate", errors, prov)
    write_table("table7_failures", table7_failures(pred), prov)
    write_table("table_optional_offgrid_reference", offgrid_reference, prov)
    figure_offgrid_reference(offgrid_reference)
    offgrid_scores = table_offgrid_scores(pred)
    if not offgrid_scores.empty:
        write_table("table_optional_offgrid_scores", offgrid_scores, prov)
    if personal_summary is not None:
        write_table("table_optional_personal_device", personal_summary, prov)
        figure_personal_device(personal_summary)
    try:
        from fittsbench.touchml import summary as touchml_summary

        touch = touchml_summary()
        write_table("table_optional_touchml_accuracy", touch, prov)
        figure_touchml_accuracy(touch)
    except DatasetUnavailable as exc:
        print(f"optional TouchML data unavailable: {exc}")

    routing = table8_routing(pred)
    write_table("table8_routing", routing, prov)
    if not routing.empty and not routing["consistent"].all():
        mixed = routing[~routing["consistent"]]
        print(
            f"WARNING: {len(mixed)} configuration(s) had their repeats served by "
            "more than one model or upstream provider. Their repeat SD mixes "
            "model stochasticity with routing. See results/table8_routing.csv; "
            "re-run those with --pin-provider to separate the two."
        )

    try:
        splits = splits_mod.load_splits()
        write_table("table_split_sensitivity", table_split_sensitivity(conds, splits), prov)
    except Exception as exc:  # split file absent is not fatal for the rest
        print(f"split sensitivity skipped: {exc}")
        splits = None

    if not pred.empty:
        write_table("table2_rq1_zero_shot", table2_rq1(pred, conds), prov)
        if splits:
            t3 = table3_rq2(pred, conds, splits)
            write_table("table3_rq2_calibration", t3, prov)
            figure3_calibration_curve(t3)
        t4 = table4_equal_id(pred, conds)
        write_table("table4_equal_id", t4, prov)
        figure4_equal_id(t4)
        t5 = table5_rq3(pred)
        if not t5.empty:
            write_table("table5_rq3_representation", t5, prov)
            figure5_representation(t5)
    else:
        print("no runs yet: RQ1/RQ2/equal-ID tables need `make llm` first")

    for dataset in sorted(conds):
        figure1_time_vs_id(conds, pred, dataset, f"figure1_{dataset}_time_vs_id")
    figure6_error_rate(errors)

    gate_results["gate_g_results"] = gates.gate_g_results(RESULTS)
    (RESULTS / "gates.json").write_text(json.dumps(gate_results, indent=2, default=str))

    print(f"results written to {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
