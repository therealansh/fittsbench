import numpy as np
import pytest

from fittsbench.fit import LineFit, fit_line, loo_cv_mae


def test_fit_recovers_an_exact_line():
    ids = np.array([1.0, 2.0, 3.0, 4.0])
    values = 50.0 + 150.0 * ids
    f = fit_line(ids, values)
    assert f.a == pytest.approx(50.0)
    assert f.b == pytest.approx(150.0)
    assert f.r == pytest.approx(1.0)


def test_throughput_is_the_reciprocal_slope_in_bits_per_second():
    # b is ms per bit, so throughput is 1000 / b bits per second.
    f = fit_line([1.0, 2.0, 3.0], [200.0, 350.0, 500.0])
    assert f.b == pytest.approx(150.0)
    assert f.throughput_bps == pytest.approx(1000.0 / 150.0)


def test_predict_evaluates_the_fitted_line():
    f = LineFit(a=50.0, b=150.0, r=1.0, throughput_bps=1000.0 / 150.0)
    assert f.predict([0.0, 2.0]) == pytest.approx([50.0, 350.0])


def test_loo_cv_mae_is_zero_on_an_exact_line():
    ids = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert loo_cv_mae(ids, 50.0 + 150.0 * ids) == pytest.approx(0.0, abs=1e-9)


def test_loo_cv_mae_is_positive_when_points_are_off_the_line():
    ids = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    values = 50.0 + 150.0 * ids
    values[2] += 60.0
    assert loo_cv_mae(ids, values) > 0.0


def test_loo_cv_mae_exceeds_in_sample_error_so_it_cannot_be_fit_once_and_averaged():
    """Guards against refitting once and averaging residuals.

    Leave-one-out never lets a point influence the line it is scored
    against, so on data that is not perfectly linear its error must be
    strictly larger than the in-sample residual error. A fit-once
    implementation would produce the smaller in-sample number and pass
    the other LOO tests unnoticed.
    """
    ids = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    values = 50.0 + 150.0 * ids
    values[2] += 60.0

    in_sample = float(np.mean(np.abs(values - fit_line(ids, values).predict(ids))))
    assert loo_cv_mae(ids, values) > in_sample


def test_fit_ignores_nan_rows():
    ids = np.array([1.0, 2.0, 3.0, np.nan, 5.0])
    values = np.array([200.0, 350.0, 500.0, 999.0, 800.0])
    f = fit_line(ids, values)
    assert f.b == pytest.approx(150.0)


def test_fit_requires_at_least_two_finite_points():
    with pytest.raises(ValueError, match="at least 2"):
        fit_line([1.0], [200.0])


