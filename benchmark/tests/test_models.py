import numpy as np
import pytest

from fittsbench.models import (
    dual_gaussian_success,
    dual_gaussian_success_2d,
    ffitts_mt,
    ffitts_we,
    fitts_mt,
    id_fitts,
    id_shannon,
)


def test_id_fitts_matches_hand_computed_values():
    # ID = log2(2A / W). A=16, W=8 -> log2(4) = 2.
    assert id_fitts(16.0, 8.0) == pytest.approx(2.0)
    # A = W/2 -> log2(1) = 0.
    assert id_fitts(4.0, 8.0) == pytest.approx(0.0)


def test_id_shannon_matches_hand_computed_values():
    # ID = log2(A/W + 1). A = W -> log2(2) = 1.
    assert id_shannon(8.0, 8.0) == pytest.approx(1.0)
    # A = 3W -> log2(4) = 2.
    assert id_shannon(24.0, 8.0) == pytest.approx(2.0)


def test_shannon_is_always_lower_than_fitts_form_above_unity_ratio():
    # log2(A/W + 1) < log2(2A/W) whenever A > W.
    a, w = np.array([16.0, 32.0, 64.0]), np.array([8.0, 8.0, 8.0])
    assert np.all(id_shannon(a, w) < id_fitts(a, w))


def test_equal_ratio_conditions_share_an_id():
    # This is the property the equal-ID identity check in metrics relies on.
    assert id_fitts(32.0, 16.0) == pytest.approx(id_fitts(16.0, 8.0))


def test_id_accepts_arrays_and_returns_an_array():
    out = id_fitts([16.0, 32.0], [8.0, 8.0])
    assert isinstance(out, np.ndarray)
    assert out == pytest.approx(np.array([2.0, 3.0]))


@pytest.mark.parametrize("fn", [id_fitts, id_shannon])
def test_id_rejects_non_positive_width(fn):
    with pytest.raises(ValueError, match="W must be positive"):
        fn(16.0, 0.0)


@pytest.mark.parametrize("fn", [id_fitts, id_shannon])
def test_id_rejects_non_positive_amplitude(fn):
    with pytest.raises(ValueError, match="A must be positive"):
        fn(0.0, 8.0)


def test_fitts_mt_is_the_affine_law():
    assert fitts_mt(2.0, a=50.0, b=150.0) == pytest.approx(350.0)
    assert fitts_mt([0.0, 1.0], a=50.0, b=150.0) == pytest.approx([50.0, 200.0])


# --- Optional finger-touch models -----------------------------------------


def test_dual_gaussian_success_increases_with_target_width():
    got = dual_gaussian_success([2.4, 4.8, 7.2], sigma_a_mm=1.0, alpha=0.1)
    assert got[0] < got[1] < got[2]
    assert np.all((got > 0.0) & (got < 1.0))


def test_dual_gaussian_rectangular_success_multiplies_independent_axes():
    x = dual_gaussian_success(4.8, sigma_a_mm=1.0, alpha=0.1)
    y = dual_gaussian_success(7.2, sigma_a_mm=1.2, alpha=0.08)
    got = dual_gaussian_success_2d(
        4.8, 7.2, sigma_a_x_mm=1.0, alpha_x=0.1,
        sigma_a_y_mm=1.2, alpha_y=0.08,
    )
    assert got == pytest.approx(x * y)


def test_dual_gaussian_refuses_pixels_and_invalid_parameters():
    with pytest.raises(ValueError, match="millimetres"):
        dual_gaussian_success(4.8, sigma_a_mm=1.0, alpha=0.1, units="px")
    with pytest.raises(ValueError, match="non-negative"):
        dual_gaussian_success(4.8, sigma_a_mm=-1.0, alpha=0.1)


def test_ffitts_removes_the_absolute_precision_component():
    # sigma_a=0.6 and sigma_r=0.8 give total sigma=1.0.
    assert ffitts_we(1.0, sigma_a=0.6) == pytest.approx(
        np.sqrt(2.0 * np.pi * np.e) * 0.8
    )


def test_ffitts_rejects_spread_below_the_absolute_floor():
    with pytest.raises(ValueError, match="sigma_a"):
        ffitts_we(0.3, sigma_a=0.5)


def test_ffitts_time_uses_its_effective_width():
    sigma, sigma_a = 2.0, 0.6
    width = ffitts_we(sigma, sigma_a)
    got = ffitts_mt(A=32.0, sigma=sigma, sigma_a=sigma_a, a=50.0, b=150.0)
    assert got == pytest.approx(fitts_mt(id_shannon(32.0, width), 50.0, 150.0))


# --- Wobbrock error model ---------------------------------------------------

from fittsbench.models import WOBBROCK_Z, wobbrock_error  # noqa: E402


def _shannon_mt(A, W, a, b):
    return a + b * float(id_shannon(A, W))


def test_wobbrock_reduces_to_the_published_identity():
    """Eq. 13: substituting the Fitts-predicted time collapses Eq. 12 to
    1 - erf(2.066 / sqrt(2)) which is about 0.0388, independent of A, W, a, b."""
    for A, W in ((32.0, 8.0), (8.0, 1.0), (212.0, 14.1)):
        for a, b in ((0.0, 100.0), (81.4, 172.8)):
            got = float(wobbrock_error(A=A, W=W, MT_e=_shannon_mt(A, W, a, b), a=a, b=b))
            assert got == pytest.approx(0.0388, abs=0.0002)


def test_wobbrock_constant_is_the_published_value():
    assert WOBBROCK_Z == 2.066


def test_error_rises_when_the_movement_is_faster_than_fitts_predicts():
    a, b, A, W = 81.4, 172.8, 32.0, 4.0
    predicted = _shannon_mt(A, W, a, b)
    fast = float(wobbrock_error(A=A, W=W, MT_e=predicted * 0.8, a=a, b=b))
    at = float(wobbrock_error(A=A, W=W, MT_e=predicted, a=a, b=b))
    slow = float(wobbrock_error(A=A, W=W, MT_e=predicted * 1.2, a=a, b=b))
    assert fast > at > slow


def test_error_falls_as_the_target_grows_at_fixed_time():
    er = wobbrock_error(A=32.0, W=np.array([2.0, 4.0, 8.0]), MT_e=600.0, a=81.4, b=172.8)
    assert er[0] > er[1] > er[2]


def test_error_stays_in_the_unit_interval():
    er = wobbrock_error(A=32.0, W=np.array([0.5, 8.0, 64.0]), MT_e=250.0, a=81.4, b=172.8)
    assert np.all((er >= 0.0) & (er <= 1.0))


def test_wobbrock_rejects_a_zero_slope():
    with pytest.raises(ValueError, match="non-zero"):
        wobbrock_error(A=32.0, W=8.0, MT_e=600.0, a=81.4, b=0.0)
