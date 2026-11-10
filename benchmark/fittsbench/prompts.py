"""Prompt templates. Frozen before the main benchmark and not changed after.

Plan sections 11 and 19.2. Two semantically equivalent versions are used so
that a result can be checked for sensitivity to wording rather than being
reported from a single phrasing.

Geometry is always presented in the units the source actually measured, named
explicitly in the prompt. The Pointing Dynamics Dataset gets millimetres,
because its physical geometry is published and a model asked to predict a
duration needs real scale, not just the distance-to-width ratio. MacKenzie's
table is in experimental units of 8 pixels each, and the paper gives no display
geometry, so those conditions are presented in pixels and the prompt says so
rather than implying a physical size that cannot be recovered.

The frozen protocol manifest stores a SHA-256 for every rendered template.
Editing anything here after the manifest is created makes the preflight gate
fail before another paid call can be made.
"""

from __future__ import annotations

import json

import pandas as pd

PROTOCOL_VERSION = 3
PROMPT_VERSIONS = ("v1", "v2")
TASKS = ("time", "error")

# Device and instruction text. Sourced from each dataset's own method section
# so the model is told what the participants were told.
DEVICE_TEXT = {
    "mackenzie": (
        "Device: stylus on a digitising tablet, serial point-select task.\n"
        "Instruction: tap alternately between the two targets as quickly and "
        "accurately as possible."
    ),
    "pdd": (
        "Device: mouse, constant gain 4.36, cursor constrained to horizontal "
        "movement.\n"
        "Instruction: click the targets as fast as possible while maintaining "
        "an error rate below 5%."
    ),
}

_QUANTITY = {
    "time": "the mean time in milliseconds to complete one selection",
    "error": "the error rate as a percentage",
}
_FIELD = {"time": "time_ms", "error": "error_pct"}


def _geometry_lines(row: pd.Series) -> str:
    if row["geom_units"] == "mm":
        return (
            f"  Target-centre distance: {row['distance']:g} mm\n"
            f"  Target width: {row['width']:g} mm"
        )
    return (
        f"  Target-centre distance: {row['distance_px']:g} pixels\n"
        f"  Target width: {row['width_px']:g} pixels"
    )


def describe_conditions(conditions: pd.DataFrame) -> str:
    out = []
    for _, row in conditions.iterrows():
        out.append(f"- id {row['cond_id']}\n{_geometry_lines(row)}")
    return "\n".join(out)


def describe_anchors(anchors: pd.DataFrame, task: str) -> str:
    """Measured conditions shown to the model, in the prompt's own units."""
    if anchors.empty:
        return ""
    field = "time_ms" if task == "time" else "err_rate"
    scale = 1.0 if task == "time" else 100.0
    unit = "ms" if task == "time" else "percent"
    lines = []
    for _, row in anchors.iterrows():
        value = row[field] * scale
        lines.append(f"- id {row['cond_id']}\n{_geometry_lines(row)}\n  measured: {value:g} {unit}")
    return (
        "Measured results from the same experiment, for calibration:\n"
        + "\n".join(lines)
        + "\n\n"
    )


def render(
    *,
    dataset: str,
    task: str,
    conditions: pd.DataFrame,
    anchors: pd.DataFrame,
    version: str,
) -> str:
    """Render one prompt. `anchors` may be empty for the zero-anchor condition."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}; expected one of {PROMPT_VERSIONS}")
    if dataset not in DEVICE_TEXT:
        raise ValueError(f"no device text for dataset {dataset!r}")

    n = len(conditions)
    field = _FIELD[task]
    quantity = _QUANTITY[task]
    schema = (
        '{"predictions":[{"cond_id":"<id>","' + field + '":<number>}, ...]}'
        f" with exactly {n} entries, one per condition id given above."
    )
    anchor_block = describe_anchors(anchors, task)

    if version == "v1":
        return (
            "You are estimating human pointing performance in a controlled "
            "experiment.\n"
            f"{DEVICE_TEXT[dataset]}\n\n"
            f"{anchor_block}"
            f"Predict {quantity} for each of the following conditions.\n"
            f"{describe_conditions(conditions)}\n\n"
            "Respond with JSON only. No prose, no code fences.\n"
            f"{schema}"
        )

    # Version 2: same task, same schema, reordered and reworded.
    return (
        f"{describe_conditions(conditions)}\n\n"
        f"The conditions above come from a controlled pointing experiment.\n"
        f"{DEVICE_TEXT[dataset]}\n\n"
        f"{anchor_block}"
        f"For every condition listed, give your best estimate of {quantity}.\n"
        "Answer with JSON and nothing else, without code fences.\n"
        f"{schema}"
    )


RQ3_REPRESENTATIONS = ("structured", "natural_language", "rendered_interface")


def render_rq3(conditions: pd.DataFrame, representation: str) -> str:
    """PDD-only zero-shot prompt for one RQ3 representation."""
    if representation not in RQ3_REPRESENTATIONS:
        raise ValueError(f"unknown RQ3 representation {representation!r}")
    if set(conditions["dataset"]) != {"pdd"} or len(conditions) > 8:
        raise ValueError("RQ3 accepts at most eight PDD conditions")

    preamble = (
        "You are estimating human pointing performance in a controlled experiment.\n"
        f"{DEVICE_TEXT['pdd']}\n\n"
    )
    if representation == "structured":
        values = [
            {"cond_id": r.cond_id, "distance_mm": float(r.distance),
             "width_mm": float(r.width)}
            for r in conditions.itertuples()
        ]
        description = "Conditions (structured JSON):\n" + json.dumps(values)
    elif representation == "natural_language":
        description = "Conditions:\n" + "\n".join(
            f"- {r.cond_id}: the target centres are {r.distance:g} mm apart and "
            f"each target is {r.width:g} mm wide."
            for r in conditions.itertuples()
        )
    else:
        description = (
            "Each attached image is labelled with its condition id and shows the two targets "
            "at a fixed physical scale. Use the labelled 50 mm scale bar in each image."
        )

    return (
        preamble + description + "\n\nPredict the mean click-to-click time in milliseconds "
        "for every condition. Respond with JSON only, with no prose or code fences.\n"
        '{"predictions":[{"cond_id":"<id>","time_ms":<number>}, ...]}'
        f" with exactly {len(conditions)} entries."
    )
