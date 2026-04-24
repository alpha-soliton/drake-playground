"""Singularity-Robust (SR) Inverse of a Jacobian.

Reference
---------
Yoshihiko Nakamura and Hideo Hanafusa,
"Inverse Kinematic Solutions With Singularity Robustness for Robot
Manipulator Control," ASME Journal of Dynamic Systems, Measurement,
and Control, Vol. 108, pp. 163-171, September 1986.

Key equations implemented here (with unit weighting N_r = I, N_theta = I):

    J*(theta) = J^T (J J^T + k I)^{-1}                 (Eq. 22)

    w(theta)  = sqrt( det( J J^T ) )                    (Eq. 73, manipulability)

    k(theta)  = k0 * (1 - w/w0)^2    for w < w0         (Eq. 74)
                0                     otherwise

and the redundancy-exploiting general solution (Eq. 52):

    dtheta = J*(theta) dr + (I - J*(theta) J(theta)) y.
"""

from __future__ import annotations

import numpy as np


def manipulability(J: np.ndarray) -> float:
    """Yoshikawa manipulability measure  w = sqrt(det(J J^T))  (Eq. 73).

    For a non-redundant square J this is |det(J)|.
    Becomes zero exactly at singular configurations.
    """
    m = J.shape[0]
    JJt = J @ J.T
    det = np.linalg.det(JJt)
    # det(J J^T) is >= 0 in exact arithmetic; clamp numerical noise.
    return float(np.sqrt(max(det, 0.0)))


def pseudoinverse(J: np.ndarray) -> np.ndarray:
    """Moore-Penrose pseudoinverse J^# (Eq. 25).

    Equivalent to np.linalg.pinv but uses the right-inverse form
    J^T (J J^T)^{-1} when J is wide (m < n) which is the redundant-manipulator
    case discussed in the paper.
    """
    m, n = J.shape
    if m <= n:
        JJt = J @ J.T
        return J.T @ np.linalg.inv(JJt)
    JtJ = J.T @ J
    return np.linalg.inv(JtJ) @ J.T


def sr_inverse(J: np.ndarray, k: float) -> np.ndarray:
    """SR-inverse  J*(theta) = J^T (J J^T + k I)^{-1}  (Eq. 22).

    Parameters
    ----------
    J : (m, n) Jacobian.
    k : non-negative scalar damping factor. k = 0 reproduces the pseudoinverse
        whenever J has full row rank.
    """
    m = J.shape[0]
    A = J @ J.T + k * np.eye(m)
    return J.T @ np.linalg.inv(A)


def auto_scale_factor(J: np.ndarray, k0: float, w0: float) -> float:
    """Automatic scale factor based on manipulability (Eq. 74).

        k = k0 (1 - w/w0)^2   for w < w0
            0                  otherwise

    w0 defines the "neighborhood of singular points" and k0 the damping
    strength at w = 0 (the singularity itself).
    """
    w = manipulability(J)
    if w >= w0:
        return 0.0
    return float(k0 * (1.0 - w / w0) ** 2)


def sr_inverse_auto(
    J: np.ndarray, k0: float, w0: float
) -> tuple[np.ndarray, float, float]:
    """Compute SR-inverse with the automatically adjusted k.

    Returns (J_star, k, w).
    """
    w = manipulability(J)
    k = 0.0 if w >= w0 else float(k0 * (1.0 - w / w0) ** 2)
    return sr_inverse(J, k), k, w


def null_space_projector(J: np.ndarray, J_inv: np.ndarray) -> np.ndarray:
    """Projector onto the null space of J,  N = I - J_inv J  (see Eqs. 51-52).

    Works with either the pseudoinverse or SR-inverse passed as J_inv.
    Use as: dtheta_null = N @ y  to exploit redundancy without disturbing dr.
    """
    n = J.shape[1]
    return np.eye(n) - J_inv @ J
