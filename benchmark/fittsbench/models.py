"""Parametric models of pointing performance.

Every public function documents its equation and the paper it comes from.
This module is pure: no I/O, no configuration, no knowledge that LLMs exist.

Both index-of-difficulty formulations live here under separate names and no
code path substitutes one for the other. That separation is mandatory: the
original Fitts form and the Shannon form produce different slopes and
intercepts from the same data, so a table that does not name its formulation
is not interpretable (plan sections 6 and 29).
"""

from __future__ import annotations

import numpy as np
from scipy import special

# Wobbrock et al. (2008) Eq. 6. The z-score of the target edge when the
# effective width equals the nominal width. The paper prints 2.066, and notes
# that this value yields the canonical 4% error rate.
WOBBROCK_Z = 2.066


def _as_positive_pair(A, W) -> tuple[np.ndarray, np.ndarray]:
    A = np.asarray(A, dtype=float)
    W = np.asarray(W, dtype=float)
    if np.any(W <= 0):
        raise ValueError("W must be positive")
    if np.any(A <= 0):
        raise ValueError("A must be positive")
    return A, W


def id_fitts(A, W) -> np.ndarray:
    """Index of difficulty in the original Fitts form.

        ID = log2(2A / W)

    Fitts, P. M. (1954). The information capacity of the human motor system
    in controlling the amplitude of movement. Journal of Experimental
    Psychology, 47(6), 381-391.

    Used in this project only to reproduce MacKenzie's published 53 + 148 ID
    result. The Shannon form is the core formulation everywhere else.

    A and W must share units; ID is a ratio and so is dimensionless, in bits.
    """
    A, W = _as_positive_pair(A, W)
    return np.log2(2.0 * A / W)


def id_shannon(A, W) -> np.ndarray:
    """Index of difficulty in the Shannon formulation.

        ID = log2(A / W + 1)

    MacKenzie, I. S. (1992). Movement time prediction in human-computer
    interfaces. Graphics Interface '92, 140-150.

    The core formulation for this project. Never negative, and it gives a
    better fit to the MacKenzie table than the original form.

    A and W must share units; the result is dimensionless, in bits.
    """
    A, W = _as_positive_pair(A, W)
    return np.log2(A / W + 1.0)


def fitts_mt(ID, a: float, b: float) -> np.ndarray:
    """Predicted time.

        T = a + b * ID

    Fitts, P. M. (1954). The information capacity of the human motor system
    in controlling the amplitude of movement. Journal of Experimental
    Psychology, 47(6), 381-391.

    `a` is in milliseconds and `b` in milliseconds per bit, so the result is
    in milliseconds. The reciprocal-slope rate 1000/b is in bits per second.
    """
    return a + b * np.asarray(ID, dtype=float)


def wobbrock_error(A, W, MT_e, a: float, b: float) -> np.ndarray:
    """Predicted error rate from Fitts-law parameters and an observed time.

    Wobbrock, J. O., Cutrell, E., Harada, S., MacKenzie, I. S. (2008). An
    error model for pointing based on Fitts' law. CHI '08, 1613-1622.

    The derivation, using the Shannon formulation throughout:

        Eq. 5   We = A / (2 ** ((MT_e - a) / b) - 1)
        Eq. 6   z  = 2.066 * W / We
        Eq. 11  P(E) = 1 - erf(z / sqrt(2))
        Eq. 12  P(E) = 1 - erf( 2.066 * (W / A) * (2 ** ((MT_e - a) / b) - 1) / sqrt(2) )

    `MT_e` is the effective movement time, meaning the time the performer
    actually took, not the time Fitts' law predicts. `a` and `b` must come
    from a Shannon-form fit, because Eq. 2 of the paper is the Shannon law.

    Returns a proportion in [0, 1], never a percentage.

    The paper's own check is Eq. 13: substituting MT_e = a + b*log2(A/W + 1)
    collapses the expression to 1 - erf(2.066 / sqrt(2)), about 0.0388. That
    identity is the deterministic acceptance test for this implementation.
    """
    A, W = _as_positive_pair(A, W)
    MT_e = np.asarray(MT_e, dtype=float)
    if b == 0:
        raise ValueError("b must be non-zero to invert Fitts' law")
    z = WOBBROCK_Z * (W / A) * (np.power(2.0, (MT_e - a) / b) - 1.0)
    return 1.0 - special.erf(z / np.sqrt(2.0))


def dual_gaussian_success(
    W_mm, sigma_a_mm: float, alpha: float, units: str = "mm"
) -> np.ndarray:
    """Finger-touch success probability for a one-dimensional target.

    The Dual Gaussian model decomposes endpoint variance into an absolute
    finger-precision floor and a target-relative component:

        sigma^2 = sigma_a^2 + (alpha * W)^2
        P(hit)  = erf((W / 2) / (sigma * sqrt(2)))

    Bi, X. and Zhai, S. (2016). Predicting finger-touch accuracy based on the
    Dual Gaussian Distribution Model. UIST '16, 313-319.

    Width and ``sigma_a_mm`` are in millimetres. The returned value is a
    proportion in [0, 1], not a percentage.
    """
    if units != "mm":
        raise ValueError(f"Dual Gaussian needs millimetres, got {units!r}")
    W = np.asarray(W_mm, dtype=float)
    if np.any(W <= 0):
        raise ValueError("W must be positive")
    if sigma_a_mm < 0 or alpha < 0:
        raise ValueError("sigma_a_mm and alpha must be non-negative")
    sigma = np.sqrt(sigma_a_mm**2 + (alpha * W) ** 2)
    if np.any(sigma == 0):
        raise ValueError("endpoint spread must be positive")
    return special.erf((W / 2.0) / (sigma * np.sqrt(2.0)))


def dual_gaussian_success_2d(
    width_mm,
    height_mm,
    sigma_a_x_mm: float,
    alpha_x: float,
    sigma_a_y_mm: float | None = None,
    alpha_y: float | None = None,
    units: str = "mm",
) -> np.ndarray:
    """Finger-touch success probability for an axis-aligned rectangle.

    Bi and Zhai's original model treats the horizontal and vertical Gaussian
    components as independent, so rectangular success is the product of the
    two one-dimensional probabilities. If the y parameters are omitted, the
    x parameters are reused.
    """
    sigma_a_y_mm = sigma_a_x_mm if sigma_a_y_mm is None else sigma_a_y_mm
    alpha_y = alpha_x if alpha_y is None else alpha_y
    return dual_gaussian_success(width_mm, sigma_a_x_mm, alpha_x, units) * (
        dual_gaussian_success(height_mm, sigma_a_y_mm, alpha_y, units)
    )


def ffitts_we(sigma, sigma_a: float) -> np.ndarray:
    """Effective width under FFitts law, in the input spread's units.

    Endpoint variance is split into an absolute finger-precision component
    and the relative component governed by the speed-accuracy trade-off:

        sigma_r^2 = sigma^2 - sigma_a^2
        We = sqrt(2 * pi * e) * sigma_r

    Bi, X., Li, Y. and Zhai, S. (2013). FFitts Law: Modeling Finger Touch
    with Fitts' Law. CHI '13, 1363-1372, Eqs. 8-10.
    """
    sigma = np.asarray(sigma, dtype=float)
    if sigma_a < 0 or np.any(sigma < 0):
        raise ValueError("sigma and sigma_a must be non-negative")
    relative_variance = sigma**2 - sigma_a**2
    if np.any(relative_variance < -1e-12):
        raise ValueError("sigma is below the absolute precision floor sigma_a")
    return np.sqrt(2.0 * np.pi * np.e) * np.sqrt(
        np.clip(relative_variance, 0.0, None)
    )


def ffitts_mt(A, sigma, sigma_a: float, a: float, b: float) -> np.ndarray:
    """Finger-touch time from FFitts law, in milliseconds.

    This is the Shannon Fitts law evaluated with ``ffitts_we``. ``A``,
    ``sigma`` and ``sigma_a`` must share units; ``a`` is milliseconds and
    ``b`` is milliseconds per bit. Bi, Li and Zhai (2013), Eq. 9.
    """
    return fitts_mt(id_shannon(A, ffitts_we(sigma, sigma_a)), a=a, b=b)

