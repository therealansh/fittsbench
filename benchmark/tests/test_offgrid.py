import numpy as np
import pandas as pd
import pytest

from fittsbench.fit import fit_line
from fittsbench.loaders import mackenzie
from fittsbench.offgrid import expand_specs, generate, load, roundness


def test_generate_is_deterministic_and_stays_inside_observed_range():
    measured = mackenzie.load_conditions()
    first = generate(measured, n=12, seed=518)
    second = generate(measured, n=12, seed=518)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 12
    assert first["cond_id"].is_unique
    assert first["id_shannon"].between(
        measured["id_shannon"].min(), measured["id_shannon"].max()
    ).all()


def test_generate_spans_roundness_and_never_reuses_measured_geometry():
    measured = mackenzie.load_conditions()
    out = generate(measured)
    assert out["roundness"].min() < 0.1
    assert out["roundness"].max() > 0.4
    assert np.allclose(out["roundness"], roundness(out["id_shannon"]))
    measured_pairs = set(zip(measured["distance"].round(6), measured["width"].round(6)))
    assert not any(
        pair in measured_pairs for pair in zip(out["distance"].round(6), out["width"].round(6))
    )


def test_proxy_is_the_source_datasets_own_shannon_fit():
    measured = mackenzie.load_conditions()
    out = generate(measured)
    fit = fit_line(measured["id_shannon"], measured["time_ms"])
    assert out["time_ms"].to_numpy() == pytest.approx(fit.predict(out["id_shannon"]))
    assert not out["human_ground_truth"].any()
    assert (out["source"] == "fit_proxy:mackenzie").all()


def test_load_rejects_a_proxy_mislabelled_as_human(tmp_path):
    out = generate(mackenzie.load_conditions(), n=2)
    out.loc[0, "human_ground_truth"] = True
    path = tmp_path / "offgrid.csv"
    out.to_csv(path, index=False)
    with pytest.raises(ValueError, match="non-human"):
        load(path=path)


def test_optional_specs_are_separate_from_the_frozen_core_groups():
    specs = expand_specs(["fake"], repeats=3)
    assert len(specs) == 6
    assert {s.representation for s in specs} == {"offgrid"}
    assert {s.prompt_version for s in specs} == {"offgrid-v1"}
    assert all(s.n_anchors == 0 for s in specs)
