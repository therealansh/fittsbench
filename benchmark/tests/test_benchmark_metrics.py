"""Metrics introduced by the benchmark protocol (plan sections 20 and 21)."""

import numpy as np
import pytest

from fittsbench.metrics import (
    BOOTSTRAP_SEED,
    bootstrap_ci,
    condition_errors,
    equal_id_delta,
    primary_mae,
    repeat_maes,
    repeat_sd,
)


def test_primary_mae_averages_errors_not_predictions():
    """The distinction is the point. Averaging predictions first would report
    the accuracy of a three-call ensemble nobody would deploy; averaging the
    errors reports what one typical call costs."""
    truth = np.array([100.0, 100.0])
    reps = [np.array([0.0, 0.0]), np.array([200.0, 200.0])]
    # The mean prediction is exactly right, so an ensemble MAE would be zero.
    assert np.mean(np.vstack(reps), axis=0) == pytest.approx(truth)
    assert primary_mae(truth, reps) == pytest.approx(100.0)


def test_condition_errors_are_reported_per_condition():
    truth = np.array([100.0, 200.0])
    reps = [np.array([110.0, 200.0]), np.array([90.0, 260.0])]
    assert condition_errors(truth, reps) == pytest.approx([10.0, 30.0])


def test_repeat_maes_and_sd_expose_call_to_call_spread():
    truth = np.array([100.0, 200.0])
    reps = [truth.copy(), truth + 30.0, truth - 30.0]
    assert repeat_maes(truth, reps) == pytest.approx([0.0, 30.0, 30.0])
    assert repeat_sd(truth, reps) > 0.0


def test_repeat_sd_is_zero_for_identical_repeats():
    truth = np.array([100.0, 200.0])
    reps = [np.array([110.0, 210.0])] * 3
    assert repeat_sd(truth, reps) == pytest.approx(0.0)


def test_condition_errors_reject_a_mismatched_repeat():
    with pytest.raises(ValueError, match="does not match"):
        condition_errors(np.array([1.0, 2.0]), [np.array([1.0])])


def test_bootstrap_interval_brackets_the_mean_and_is_deterministic():
    errors = np.array([10.0, 12.0, 30.0, 8.0, 25.0, 15.0, 40.0, 5.0])
    lo, hi = bootstrap_ci(errors, resamples=2000, seed=BOOTSTRAP_SEED)
    assert lo < errors.mean() < hi
    assert (lo, hi) == bootstrap_ci(errors, resamples=2000, seed=BOOTSTRAP_SEED)


def test_bootstrap_interval_is_degenerate_when_every_error_is_equal():
    lo, hi = bootstrap_ci(np.full(8, 7.0), resamples=500)
    assert lo == pytest.approx(7.0)
    assert hi == pytest.approx(7.0)


def test_bootstrap_narrows_as_conditions_are_added():
    rng = np.random.default_rng(0)
    wide = bootstrap_ci(rng.normal(20.0, 5.0, 8), resamples=2000)
    narrow = bootstrap_ci(rng.normal(20.0, 5.0, 200), resamples=2000)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_bootstrap_rejects_an_all_missing_input():
    with pytest.raises(ValueError, match="no finite"):
        bootstrap_ci(np.array([np.nan, np.nan]))


def test_equal_id_delta_reports_zero_for_a_difficulty_only_rule():
    preds = {"a": 500.0, "b": 500.0, "c": 700.0, "d": 640.0}
    out = equal_id_delta(preds, [("a", "b"), ("c", "d")]).set_index("cond_a")
    assert out.loc["a", "abs_delta"] == pytest.approx(0.0)
    assert out.loc["c", "abs_delta"] == pytest.approx(60.0)


def test_equal_id_delta_skips_pairs_it_has_no_prediction_for():
    assert equal_id_delta({"a": 1.0}, [("a", "b")]).empty
