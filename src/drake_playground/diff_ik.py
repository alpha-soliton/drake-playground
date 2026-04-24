"""Differential inverse kinematics loops using the pseudoinverse and the
Nakamura-Hanafusa SR-inverse.

Task space is 6-DOF: the spatial velocity V = [omega; v] of the end-effector
expressed in the world frame. For the iiwa (7 DOF) this gives 1-dimensional
redundancy, matching the redundant-manipulator regime discussed in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np
from pydrake.math import RotationMatrix

from drake_playground.iiwa_kinematics import IiwaKinematics
from drake_playground.sr_inverse import (
    manipulability,
    pseudoinverse,
    sr_inverse_auto,
)

Method = Literal["pinv", "sr"]


def pose_error_spatial(
    p_current: np.ndarray,
    R_current: np.ndarray,
    p_desired: np.ndarray,
    R_desired: np.ndarray,
) -> np.ndarray:
    """Return a 6-vector [omega_err; v_err] that drives current->desired.

    Orientation part uses the axis-angle of R_desired R_current^T, expressed
    in the world frame (so it is consistent with Drake's spatial Jacobian
    whose angular rows are also world-frame).
    """
    R_err = RotationMatrix(R_desired @ R_current.T)
    # AngleAxis gives (angle, axis); axis-angle vector = angle * axis.
    aa = R_err.ToAngleAxis()
    omega_err = aa.angle() * aa.axis()
    v_err = p_desired - p_current
    return np.concatenate([omega_err, v_err])


@dataclass
class TrajectoryLog:
    t: list[float] = field(default_factory=list)
    q: list[np.ndarray] = field(default_factory=list)
    qdot: list[np.ndarray] = field(default_factory=list)
    p: list[np.ndarray] = field(default_factory=list)
    p_des: list[np.ndarray] = field(default_factory=list)
    w: list[float] = field(default_factory=list)
    k: list[float] = field(default_factory=list)
    err_norm: list[float] = field(default_factory=list)

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {
            "t": np.asarray(self.t),
            "q": np.asarray(self.q),
            "qdot": np.asarray(self.qdot),
            "p": np.asarray(self.p),
            "p_des": np.asarray(self.p_des),
            "w": np.asarray(self.w),
            "k": np.asarray(self.k),
            "err_norm": np.asarray(self.err_norm),
        }


def run_diff_ik(
    kin: IiwaKinematics,
    q0: np.ndarray,
    pose_desired: Callable[[float], tuple[np.ndarray, np.ndarray]],
    *,
    method: Method,
    duration: float,
    dt: float,
    gain: float = 1.0,
    k0: float = 1e-2,
    w0: float = 1e-2,
    qdot_limit: float | None = None,
) -> TrajectoryLog:
    """Simulate a differential-IK loop.

    At each step:  qdot = J_inv @ (gain * pose_error).
    J_inv is either the pseudoinverse or the SR-inverse with automatic k.
    """
    kin.set_q(q0.copy())
    log = TrajectoryLog()
    t = 0.0
    q = q0.copy()
    n_steps = int(np.round(duration / dt))

    for step in range(n_steps + 1):
        kin.set_q(q)
        p, R = kin.ee_pose()
        J = kin.spatial_jacobian()
        p_des, R_des = pose_desired(t)
        err = gain * pose_error_spatial(p, R, p_des, R_des)

        if method == "pinv":
            J_inv = pseudoinverse(J)
            k_used = 0.0
        elif method == "sr":
            J_inv, k_used, _ = sr_inverse_auto(J, k0=k0, w0=w0)
        else:
            raise ValueError(f"Unknown method: {method}")

        qdot = J_inv @ err
        if qdot_limit is not None:
            n = np.linalg.norm(qdot)
            if n > qdot_limit:
                qdot = qdot * (qdot_limit / n)

        w = manipulability(J)
        log.t.append(t)
        log.q.append(q.copy())
        log.qdot.append(qdot.copy())
        log.p.append(p.copy())
        log.p_des.append(p_des.copy())
        log.w.append(w)
        log.k.append(k_used)
        log.err_norm.append(float(np.linalg.norm(err)))

        q = q + dt * qdot
        t += dt

    return log
