import numpy as np
import pytest
from scipy import stats

from fittsbench.metrics import (
    implied_line,
    mae,
    n_skipped,
    recalibrated_mae,
    rmse,
    spearman,
)


def test_mae_is_the_mean_absolute_error():
    assert mae([100.0, 200.0, 300.0], [110.0, 180.0, 300.0]) == pytest.approx(10.0)


def test_rmse_penalises_the_large_error_more_than_mae_does():
    truth = [100.0, 200.0, 300.0]
    pred = [100.0, 200.0, 360.0]
    assert rmse(truth, pred) > mae(truth, pred)
    assert rmse(truth, pred) == pytest.approx(np.sqrt(3600.0 / 3.0))


def test_metrics_drop_pairs_with_a_missing_value_and_report_the_count():
    truth = [100.0, np.nan, 300.0]
    pred = [110.0, 200.0, 290.0]
    assert mae(truth, pred) == pytest.approx(10.0)
    assert n_skipped(truth, pred) == 1


def test_metrics_raise_rather_than_return_nan_when_nothing_is_left():
    with pytest.raises(ValueError, match="no finite"):
        mae([np.nan, np.nan], [1.0, 2.0])


def test_spearman_is_one_for_a_monotone_but_badly_scaled_prediction():
    # This is the zero-shot pilot pattern: correct ordering, wrong magnitude.
    truth = [200.0, 400.0, 600.0, 800.0]
    pred = [10.0, 20.0, 30.0, 40.0]
    assert spearman(truth, pred) == pytest.approx(1.0)
    assert mae(truth, pred) > 400.0


def test_implied_line_recovers_the_slope_and_throughput_of_the_predictions():
    ids = [1.0, 2.0, 3.0, 4.0]
    pred = [200.0, 350.0, 500.0, 650.0]
    f = implied_line(ids, pred)
    assert f.a == pytest.approx(50.0)
    assert f.b == pytest.approx(150.0)
    assert f.throughput_bps == pytest.approx(1000.0 / 150.0)


def test_recalibrated_mae_is_zero_when_the_error_is_purely_a_wrong_scale():
    # Predictions are exactly half of truth: perfect shape, wrong parameters.
    # This is the shape-versus-parameter split that carries RQ1.
    truth = np.array([200.0, 400.0, 600.0, 800.0])
    pred = truth / 2.0
    assert mae(truth, pred) == pytest.approx(250.0)
    assert recalibrated_mae(truth, pred) == pytest.approx(0.0, abs=1e-9)


def test_recalibrated_mae_stays_positive_when_the_shape_is_wrong():
    truth = np.array([200.0, 400.0, 600.0, 800.0])
    pred = np.array([100.0, 400.0, 150.0, 700.0])
    assert recalibrated_mae(truth, pred) > 50.0


def test_recalibrated_mae_never_exceeds_plain_mae_by_much_on_real_shapes():
    truth = np.array([200.0, 400.0, 600.0, 800.0])
    pred = truth / 2.0 + 5.0
    assert recalibrated_mae(truth, pred) <= mae(truth, pred)


def test_spearman_ignores_nonlinear_scaling_where_pearson_does_not():
    """Guards against computing Pearson on raw values instead of ranks.

    The prediction is a strictly increasing but sharply convex function
    of truth, so the ranks agree perfectly while the raw values do not.
    """
    truth = np.array([200.0, 400.0, 600.0, 800.0])
    pred = np.array([1.0, 2.0, 4.0, 1000.0])

    assert spearman(truth, pred) == pytest.approx(1.0)
    # A Pearson correlation on the same arrays is well below 1.0, which is
    # what makes this test able to fail against the wrong implementation.
    assert stats.pearsonr(truth, pred).statistic < 0.95


def test_recalibrated_mae_is_invariant_to_affine_rescaling_of_predictions():
    """Only the correct regression direction has this property.

    recalibrated_mae regresses truth on prediction, so any affine
    transform of the predictions is absorbed by the fit and the residual
    error is unchanged. An implementation that regressed prediction on
    truth would take residuals against the predictions themselves, and
    rescaling them by 3 would scale its answer by 3 too.
    """
    rng = np.random.default_rng(0)
    truth = np.array([200.0, 400.0, 600.0, 800.0, 1000.0, 1200.0])
    pred = truth / 2.0 + rng.normal(0.0, 25.0, size=truth.size)

    base = recalibrated_mae(truth, pred)
    rescaled = recalibrated_mae(truth, 3.0 * pred + 100.0)
    assert rescaled == pytest.approx(base)


