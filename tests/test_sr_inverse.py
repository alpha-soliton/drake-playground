"""Unit tests for the SR-inverse module against Nakamura & Hanafusa 1986.

We check:
  * pseudoinverse matches numpy's pinv,
  * SR-inverse with k=0 equals the pseudoinverse when J has full row rank,
  * manipulability equals |det(J)| for square J,
  * auto_scale_factor matches Eq. 74 piecewise,
  * SR-inverse is bounded where the pseudoinverse blows up,
  * redundancy projector: J (I - J_inv J) = 0.
"""

import numpy as np

from drake_playground.sr_inverse import (
    auto_scale_factor,
    manipulability,
    null_space_projector,
    pseudoinverse,
    sr_inverse,
    sr_inverse_auto,
)


def test_pseudoinverse_matches_numpy():
    rng = np.random.default_rng(0)
    J = rng.normal(size=(6, 7))
    assert np.allclose(pseudoinverse(J), np.linalg.pinv(J), atol=1e-10)


def test_sr_equals_pinv_at_k_zero():
    rng = np.random.default_rng(1)
    J = rng.normal(size=(6, 7))
    assert np.allclose(sr_inverse(J, 0.0), pseudoinverse(J), atol=1e-9)


def test_manipulability_square_equals_abs_det():
    rng = np.random.default_rng(2)
    J = rng.normal(size=(6, 6))
    assert np.isclose(manipulability(J), abs(np.linalg.det(J)))


def test_auto_scale_factor_piecewise():
    # Build a Jacobian with controllable manipulability.
    # For a square diagonal J with entries s, w = prod(s).
    s = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.5])  # w = 0.5
    J = np.diag(s)
    k0, w0 = 0.01, 1.0
    k = auto_scale_factor(J, k0=k0, w0=w0)
    expected = k0 * (1 - 0.5 / w0) ** 2
    assert np.isclose(k, expected)

    # Above threshold -> zero.
    s2 = np.ones(6) * 1.5
    J2 = np.diag(s2)  # w = 1.5^6 > 1
    assert auto_scale_factor(J2, k0=k0, w0=w0) == 0.0


def test_sr_bounded_at_singularity_while_pinv_explodes():
    # Construct a Jacobian that is almost rank-deficient.
    U = np.eye(6)
    V = np.eye(7)
    singular = np.zeros((6, 7))
    np.fill_diagonal(singular, [1.0, 1.0, 1.0, 1.0, 1.0, 1e-8])
    J = U @ singular @ V.T

    pinv = pseudoinverse(J)
    sr, k, w = sr_inverse_auto(J, k0=1e-3, w0=1e-2)
    assert np.linalg.norm(sr) < 0.1 * np.linalg.norm(pinv)
    assert k > 0.0
    assert w < 1e-2


def test_null_space_projector_is_in_null_space():
    rng = np.random.default_rng(3)
    J = rng.normal(size=(6, 7))
    J_pinv = pseudoinverse(J)
    N = null_space_projector(J, J_pinv)
    # J * N must be zero for any redundancy vector.
    y = rng.normal(size=(7,))
    assert np.allclose(J @ (N @ y), 0.0, atol=1e-9)
