"""Side-by-side comparison of pseudoinverse vs SR-inverse differential IK on
the KUKA iiwa14, visualized simultaneously in Meshcat.

Two iiwas are rendered under two different Meshcat prefixes and driven
through the *same* square Cartesian trajectory in the y=0 (x-z) plane. The
square's "far" corner is placed ~1.0 m from the robot base, i.e. past the
reachable workspace, so the reference *must* pass through the elbow-singular
manifold.

The SR-inverse arm is rendered opaquely; the pseudoinverse arm is rendered
translucently. When the trajectory reaches the singularity the translucent
(pinv) arm visibly thrashes while the opaque (SR) arm slows down smoothly.

Usage
-----
    uv run sr-sidebyside
    # open http://localhost:7000, expand "Animations" to scrub.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
from pydrake.geometry import (
    Meshcat,
    MeshcatVisualizer,
    MeshcatVisualizerParams,
    StartMeshcat,
)
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, MultibodyPlant
from pydrake.multibody.tree import JacobianWrtVariable
from pydrake.systems.framework import DiagramBuilder

from drake_playground.diff_ik import pose_error_spatial
from drake_playground.iiwa_kinematics import BASE_BODY, END_EFFECTOR_BODY, IIWA_SDF_URL
from drake_playground.sr_inverse import manipulability, pseudoinverse, sr_inverse_auto


@dataclass
class Arm:
    """Bundles together everything we need to drive one visualized iiwa."""

    diagram: object
    plant: MultibodyPlant
    diagram_ctx: object
    plant_ctx: object
    ee_frame: object
    world_frame: object
    visualizer: MeshcatVisualizer
    prefix: str

    def set_q(self, q: np.ndarray) -> None:
        self.plant.SetPositions(self.plant_ctx, q)

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        X = self.plant.CalcRelativeTransform(
            self.plant_ctx, self.world_frame, self.ee_frame
        )
        return X.translation().copy(), X.rotation().matrix().copy()

    def jacobian(self) -> np.ndarray:
        return self.plant.CalcJacobianSpatialVelocity(
            self.plant_ctx,
            JacobianWrtVariable.kQDot,
            self.ee_frame,
            np.zeros(3),
            self.world_frame,
            self.world_frame,
        )

    def publish(self, t: float) -> None:
        self.diagram_ctx.SetTime(t)
        self.diagram.ForcedPublish(self.diagram_ctx)


def apply_opacity_to_arm(meshcat: Meshcat, arm: "Arm", opacity: float) -> None:
    """Apply modulated_opacity to every mesh under a prefixed iiwa.

    The scene tree laid down by Drake's MeshcatVisualizer is
        /drake/<prefix>/<model_name>/<body_name>
    so we sweep every body of the plant and set the property on both the
    body path and the model subtree root.
    """
    from pydrake.multibody.tree import BodyIndex

    model_names = {
        arm.plant.GetModelInstanceName(arm.plant.get_body(BodyIndex(i)).model_instance())
        for i in range(arm.plant.num_bodies())
    } - {"WorldModelInstance"}
    for model_name in model_names:
        meshcat.SetProperty(
            f"/drake/{arm.prefix}/{model_name}", "modulated_opacity", opacity
        )
    for i in range(arm.plant.num_bodies()):
        body = arm.plant.get_body(BodyIndex(i))
        model_name = arm.plant.GetModelInstanceName(body.model_instance())
        if model_name == "WorldModelInstance":
            continue
        path = f"/drake/{arm.prefix}/{model_name}/{body.name()}"
        meshcat.SetProperty(path, "modulated_opacity", opacity)


def build_arm(meshcat: Meshcat, prefix: str) -> Arm:
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
    Parser(plant).AddModelsFromUrl(IIWA_SDF_URL)
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName(BASE_BODY))
    plant.Finalize()
    params = MeshcatVisualizerParams()
    params.prefix = prefix
    visualizer = MeshcatVisualizer.AddToBuilder(
        builder, scene_graph, meshcat, params
    )
    diagram = builder.Build()
    diagram_ctx = diagram.CreateDefaultContext()
    plant_ctx = plant.GetMyContextFromRoot(diagram_ctx)
    return Arm(
        diagram=diagram,
        plant=plant,
        diagram_ctx=diagram_ctx,
        plant_ctx=plant_ctx,
        ee_frame=plant.GetFrameByName(END_EFFECTOR_BODY),
        world_frame=plant.world_frame(),
        visualizer=visualizer,
        prefix=prefix,
    )


# --- Square trajectory in y=0 plane (x-z) ------------------------------------
#
# Vertices (m) chosen so that two adjacent corners are well outside the
# iiwa14's ~0.82 m reach. The arm is then forced to *dwell* near the reach
# boundary while the reference traces segments B->C (fully outside) and C->D
# (top edge crossing back), giving the SR-inverse plenty of singular time
# during which it can diverge from the pseudoinverse solution.
#
#    D (0.4, 0.8) ----------- C (0.8, 0.8)  <-- UNREACHABLE, d=1.13
#         |                        |
#         |                        |
#    A (0.4, 0.2) ----------- B (0.8, 0.2)  <-- edge reachable, d=0.82
#
SQUARE_VERTICES = np.array(
    [
        [0.4, 0.0, 0.2],  # A  d=0.45
        [0.8, 0.0, 0.2],  # B  d=0.82  (at reach boundary)
        [0.8, 0.0, 0.8],  # C  d=1.13  (far outside reach)
        [0.4, 0.0, 0.8],  # D  d=0.89  (just outside reach)
    ]
)


def square_reference(t: float, period: float) -> np.ndarray:
    """Linearly interpolate along the 4-edge loop A->B->C->D->A."""
    u = (t % period) / period
    seg = int(u * 4.0)  # 0..3
    local = u * 4.0 - seg
    p0 = SQUARE_VERTICES[seg]
    p1 = SQUARE_VERTICES[(seg + 1) % 4]
    return (1 - local) * p0 + local * p1


def draw_square_in_meshcat(meshcat: Meshcat, path: str) -> None:
    """Mark the four corners with colored spheres + draw edges as line segments."""
    from pydrake.geometry import Rgba, Sphere
    from pydrake.math import RigidTransform

    # Corner colors: green = reachable, red = outside the iiwa14's ~0.82 m reach.
    is_unreachable = [False, False, True, True]  # A, B are in reach; C, D are not
    for i, v in enumerate(SQUARE_VERTICES):
        color = Rgba(0.9, 0.2, 0.2, 1.0) if is_unreachable[i] else Rgba(0.2, 0.8, 0.2, 1.0)
        meshcat.SetObject(f"{path}/vertex_{i}", Sphere(0.025), color)
        meshcat.SetTransform(f"{path}/vertex_{i}", RigidTransform(v))

    # Edges drawn as line segments. SetLineSegments needs Fortran-ordered arrays.
    starts = np.asfortranarray(SQUARE_VERTICES.T)              # (3, 4)
    ends = np.asfortranarray(np.roll(SQUARE_VERTICES, -1, axis=0).T)
    meshcat.SetLineSegments(
        f"{path}/edges", starts, ends,
        line_width=3.0, rgba=Rgba(0.3, 0.7, 0.3, 1.0),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", type=float, default=12.0,
                        help="seconds per full loop A->B->C->D->A. Longer "
                             "dwells the arm against the reach boundary, "
                             "which is exactly where the two methods diverge.")
    parser.add_argument("--duration", type=float, default=24.0,
                        help="total simulation time (2 loops by default)")
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--gain", type=float, default=3.0)
    parser.add_argument("--k0", type=float, default=1e-2,
                        help="SR damping at the singularity (Eq. 74)")
    parser.add_argument("--w0", type=float, default=8e-2,
                        help="manipulability threshold below which SR damping "
                             "starts engaging (Eq. 74). Raise this if the two "
                             "arms still behave identically.")
    parser.add_argument("--qdot-limit", type=float, default=30.0,
                        help="saturate ||qdot|| (mimics the power-amplifier block in the paper). "
                             "Set to 0 to disable and let the pseudoinverse blow up fully.")
    parser.add_argument("--opacity", type=float, default=0.3,
                        help="opacity of the pseudoinverse arm [0..1]")
    parser.add_argument("--live", action="store_true",
                        help="stream frames in real time instead of fast-record-then-publish")
    parser.add_argument("--realtime", type=float, default=1.0)
    args = parser.parse_args()

    meshcat = StartMeshcat()
    arm_sr = build_arm(meshcat, prefix="sr_iiwa")
    arm_pinv = build_arm(meshcat, prefix="pinv_iiwa")

    # Initial joint configuration used by BOTH arms.
    q0 = np.array([0.0, 0.6, 0.0, -1.2, 0.0, 1.0, 0.0])
    arm_sr.set_q(q0.copy())
    arm_pinv.set_q(q0.copy())

    # Fixed orientation reference (same as initial orientation).
    _, R_ref = arm_sr.ee_pose()

    # Visualize the nominal square.
    draw_square_in_meshcat(meshcat, "target_square")

    # Force an initial publish so the browser shows the scene even before
    # recording starts.
    arm_sr.publish(0.0)
    arm_pinv.publish(0.0)

    # Make the pseudoinverse arm translucent. "modulated_opacity" multiplies
    # the base material opacity. Drake's MeshcatVisualizer lays out the
    # scene tree as /drake/<prefix>/<model_name>/<body_name>/..., so apply
    # the property at the model subtree root (iiwa14) and also individually
    # at each link — this guarantees every mesh under it becomes translucent
    # regardless of whether Meshcat's property inheritance reaches them.
    apply_opacity_to_arm(meshcat, arm_pinv, args.opacity)

    # Single shared recording. ForcedPublish from either visualizer will add
    # a keyframe under its own prefix.
    meshcat.DeleteRecording()
    meshcat.StartRecording(
        frames_per_second=float(round(1.0 / args.dt)),
        set_visualizations_while_recording=True,
    )

    q_sr = q0.copy()
    q_pinv = q0.copy()
    n_steps = int(np.round(args.duration / args.dt))
    start_wall = time.time()
    log = {
        "t": [], "w_sr": [], "w_pinv": [],
        "qdot_sr": [], "qdot_pinv": [],
        "err_sr": [], "err_pinv": [], "k": [],
    }

    try:
        for step in range(n_steps + 1):
            t = step * args.dt
            p_des = square_reference(t, args.period)

            # SR arm
            arm_sr.set_q(q_sr)
            p_s, R_s = arm_sr.ee_pose()
            J_s = arm_sr.jacobian()
            err_s = args.gain * pose_error_spatial(p_s, R_s, p_des, R_ref)
            J_inv_s, k_used, w_s = sr_inverse_auto(J_s, k0=args.k0, w0=args.w0)
            qdot_s = J_inv_s @ err_s
            n = np.linalg.norm(qdot_s)
            if args.qdot_limit > 0 and n > args.qdot_limit:
                qdot_s *= args.qdot_limit / n

            # pinv arm
            arm_pinv.set_q(q_pinv)
            p_p, R_p = arm_pinv.ee_pose()
            J_p = arm_pinv.jacobian()
            err_p = args.gain * pose_error_spatial(p_p, R_p, p_des, R_ref)
            J_inv_p = pseudoinverse(J_p)
            qdot_p = J_inv_p @ err_p
            w_p = manipulability(J_p)
            n = np.linalg.norm(qdot_p)
            if args.qdot_limit > 0 and n > args.qdot_limit:
                qdot_p *= args.qdot_limit / n

            log["t"].append(t)
            log["w_sr"].append(w_s); log["w_pinv"].append(w_p)
            log["qdot_sr"].append(np.linalg.norm(qdot_s))
            log["qdot_pinv"].append(np.linalg.norm(qdot_p))
            log["err_sr"].append(np.linalg.norm(err_s))
            log["err_pinv"].append(np.linalg.norm(err_p))
            log["k"].append(k_used)

            if step % 25 == 0:
                print(
                    f"t={t:5.2f}s  p_des=({p_des[0]:.2f},{p_des[2]:.2f})  "
                    f"w_sr={w_s:.3g}  w_pinv={w_p:.3g}  "
                    f"||qd_sr||={np.linalg.norm(qdot_s):5.2f}  "
                    f"||qd_pinv||={np.linalg.norm(qdot_p):7.2f}"
                )

            arm_sr.publish(t)
            arm_pinv.publish(t)

            if args.live and args.realtime > 0:
                target = start_wall + (t + args.dt) / args.realtime
                wait = target - time.time()
                if wait > 0:
                    time.sleep(wait)

            q_sr = q_sr + args.dt * qdot_s
            q_pinv = q_pinv + args.dt * qdot_p
    except KeyboardInterrupt:
        print("\nInterrupted.")

    meshcat.StopRecording()
    meshcat.PublishRecording()

    print("\n--- summary ---")
    qdot_sr = np.asarray(log["qdot_sr"])
    qdot_pinv = np.asarray(log["qdot_pinv"])
    w_sr = np.asarray(log["w_sr"])
    w_pinv = np.asarray(log["w_pinv"])
    print(f"min w (SR)      = {w_sr.min():.4g}")
    print(f"min w (pinv)    = {w_pinv.min():.4g}")
    print(f"max ||qd|| SR   = {qdot_sr.max():.4g}")
    print(f"max ||qd|| pinv = {qdot_pinv.max():.4g}")
    print(
        "\nRecording published. In Meshcat: Controls panel -> Animations "
        "to scrub / loop. The translucent arm is the pseudoinverse; watch "
        "it thrash at the unreachable corner while the opaque SR arm "
        "slows down smoothly."
    )
    print("Leaving the server alive; press Ctrl-C to exit.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
