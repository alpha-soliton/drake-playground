"""Compare pseudoinverse differential IK vs Nakamura & Hanafusa SR-inverse on a
KUKA iiwa14 trajectory that crosses the elbow-singular manifold (joint 4 ~ 0,
i.e. the arm is fully stretched).

This reproduces the spirit of Figs. 11-12 of the 1986 paper for a redundant
(m=6, n=7) manipulator instead of the 3-link planar example used there.

Usage
-----
    uv run sr-compare                  # saves plot to ./sr_compare.png
    uv run sr-compare --no-plot        # just print numbers
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from drake_playground.diff_ik import run_diff_ik
from drake_playground.iiwa_kinematics import IiwaKinematics


def build_singularity_crossing_trajectory(
    p_start: np.ndarray,
    R_desired: np.ndarray,
    velocity: np.ndarray,
):
    """Straight-line cartesian reference that marches past the reachable set.

    pose_desired(t) = (p_start + velocity*t, R_desired)
    """

    def pose_desired(t: float):
        return p_start + velocity * t, R_desired

    return pose_desired


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--gain", type=float, default=5.0)
    parser.add_argument("--k0", type=float, default=1e-3)
    parser.add_argument("--w0", type=float, default=3e-2)
    parser.add_argument(
        "--qdot-limit",
        type=float,
        default=None,
        help="Saturate ||qdot|| each step to mimic paper's power-amplifier limit.",
    )
    parser.add_argument("--out", type=Path, default=Path("sr_compare.png"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    kin = IiwaKinematics.build()

    # Initial pose: bent elbow, well inside workspace.
    q0 = np.array([0.0, 0.6, 0.0, -1.2, 0.0, 1.0, 0.0])
    kin.set_q(q0)
    p0, R0 = kin.ee_pose()
    print(f"Start EE position: {p0}")
    print(f"Initial manipulability w = {np.linalg.det(kin.spatial_jacobian() @ kin.spatial_jacobian().T)**0.5:.4g}")

    # Drive EE outward in +x. iiwa14 reach is ~0.82 m, so the ref soon
    # demands points we cannot reach, forcing joint 4 -> 0 (elbow singular).
    velocity = np.array([0.20, 0.0, 0.0])
    pose_desired = build_singularity_crossing_trajectory(p0, R0, velocity)

    print("\n--- Pseudoinverse (Solution 2 in paper) ---")
    log_pinv = run_diff_ik(
        kin,
        q0,
        pose_desired,
        method="pinv",
        duration=args.duration,
        dt=args.dt,
        gain=args.gain,
        qdot_limit=args.qdot_limit,
    )
    arr_pinv = log_pinv.to_arrays()
    print(f"  min w = {arr_pinv['w'].min():.4g}")
    print(f"  max ||qdot|| = {np.linalg.norm(arr_pinv['qdot'], axis=1).max():.4g}")
    print(f"  final err = {arr_pinv['err_norm'][-1]:.4g}")

    print("\n--- SR-inverse with auto k (Solution 5, Eq. 22 + Eq. 74) ---")
    log_sr = run_diff_ik(
        kin,
        q0,
        pose_desired,
        method="sr",
        duration=args.duration,
        dt=args.dt,
        gain=args.gain,
        k0=args.k0,
        w0=args.w0,
        qdot_limit=args.qdot_limit,
    )
    arr_sr = log_sr.to_arrays()
    print(f"  min w = {arr_sr['w'].min():.4g}")
    print(f"  max k used = {arr_sr['k'].max():.4g}")
    print(f"  max ||qdot|| = {np.linalg.norm(arr_sr['qdot'], axis=1).max():.4g}")
    print(f"  final err = {arr_sr['err_norm'][-1]:.4g}")

    if args.no_plot:
        return 0

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)

    qdot_pinv = np.linalg.norm(arr_pinv["qdot"], axis=1)
    qdot_sr = np.linalg.norm(arr_sr["qdot"], axis=1)

    ax = axes[0, 0]
    ax.plot(arr_pinv["t"], qdot_pinv, label="pseudoinverse $J^{\\#}$")
    ax.plot(arr_sr["t"], qdot_sr, label="SR-inverse $J^{*}$")
    ax.set_ylabel(r"$\|\dot q\|$  [rad/s]")
    ax.set_yscale("log")
    ax.legend()
    ax.set_title("Joint-velocity norm (diverges at singularity for $J^{\\#}$)")
    ax.grid(True, which="both", ls=":", alpha=0.5)

    ax = axes[0, 1]
    ax.plot(arr_pinv["t"], arr_pinv["w"], label="pinv run")
    ax.plot(arr_sr["t"], arr_sr["w"], label="SR run")
    ax.axhline(args.w0, ls="--", color="k", alpha=0.4, label=r"threshold $w_0$")
    ax.set_ylabel(r"manipulability  $w=\sqrt{\det(JJ^T)}$")
    ax.set_title("Eq. 73 — distance from singularity")
    ax.legend()
    ax.grid(True, ls=":", alpha=0.5)

    ax = axes[1, 0]
    ax.plot(arr_pinv["t"], arr_pinv["err_norm"], label="pinv")
    ax.plot(arr_sr["t"], arr_sr["err_norm"], label="SR")
    ax.set_xlabel("t [s]")
    ax.set_ylabel(r"$\|\delta r\|$  task error")
    ax.set_title("Task-space error driving the IK")
    ax.legend()
    ax.grid(True, ls=":", alpha=0.5)

    ax = axes[1, 1]
    ax.plot(arr_sr["t"], arr_sr["k"], color="C1")
    ax.set_xlabel("t [s]")
    ax.set_ylabel(r"damping $k$")
    ax.set_title(r"SR auto-scale $k=k_0(1-w/w_0)^2$  (Eq. 74)")
    ax.grid(True, ls=":", alpha=0.5)

    fig.suptitle(
        "Nakamura & Hanafusa 1986 — pseudoinverse vs SR-inverse on 7-DOF iiwa14",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    print(f"\nSaved plot: {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
