"""Routing consistency across the repeats of one configuration.

This is what protects the repeat SD the protocol reports. A router can serve
the same slug from different upstreams, or substitute a different model,
between calls; if that happens across repeats, the spread stops being a
measure of model stochasticity.
"""

import pandas as pd

from fittsbench.analysis import table8_routing

SCORED = ("A8W8", "A16W2")


def _pred_rows(served_models, served_providers):
    """One configuration with three repeats, varying what served them."""
    rows = []
    for repeat, (m, p) in enumerate(zip(served_models, served_providers), start=1):
        for cond in SCORED:
            rows.append(
                {
                    "run_id": f"r{repeat}", "dataset": "mackenzie",
                    "model": "anthropic/claude-sonnet-4.5", "task": "time",
                    "time_var": "mackenzie_mt", "n_anchors": 0, "prompt_version": "v1",
                    "repeat": repeat, "cond_id": cond, "distance": 8.0, "width": 8.0,
                    "geom_units": "experimental_units", "id_shannon": 1.0,
                    "nominal_id": 1.0, "truth": 254.0, "pred": 300.0,
                    "parse_status": "ok", "served_model": m, "served_provider": p,
                }
            )
    return pd.DataFrame(rows)


def test_marks_a_consistent_configuration():
    out = table8_routing(_pred_rows(["m"] * 3, ["Anthropic"] * 3))
    assert len(out) == 1
    assert bool(out["consistent"].iloc[0]) is True
    assert out["n_runs"].iloc[0] == 3


def test_flags_repeats_served_by_different_upstreams():
    out = table8_routing(_pred_rows(["m"] * 3, ["Anthropic", "Bedrock", "Anthropic"]))
    assert bool(out["consistent"].iloc[0]) is False
    assert out["served_providers"].iloc[0] == "Anthropic;Bedrock"


def test_google_and_google_ai_studio_are_the_same_endpoint_label():
    out = table8_routing(_pred_rows(["m"] * 3, ["Google", "Google AI Studio", "Google"]))
    assert bool(out["consistent"].iloc[0]) is True
    assert out["served_providers"].iloc[0] == "Google AI Studio"


def test_flags_a_silent_model_substitution():
    out = table8_routing(_pred_rows(["m-a", "m-b", "m-a"], ["Anthropic"] * 3))
    assert bool(out["consistent"].iloc[0]) is False
    assert out["served_models"].iloc[0] == "m-a;m-b"


def test_tolerates_missing_metadata():
    """Direct API runs carry no upstream provider. Absence is not inconsistency."""
    out = table8_routing(_pred_rows(["m"] * 3, ["", "", ""]))
    assert bool(out["consistent"].iloc[0]) is True
    assert out["served_providers"].iloc[0] == ""


def test_is_empty_without_runs():
    assert table8_routing(pd.DataFrame()).empty
