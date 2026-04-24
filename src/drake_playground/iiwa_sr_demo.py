"""Meshcat visualization of the iiwa14 SR-inverse differential IK loop.

Runs the same trajectory as `compare_pinv_sr`, records it as a Meshcat
animation, and publishes the recording so you can scrub through it in the
browser.

Run:
    uv run sr-iiwa
    # open the printed URL (http://localhost:7000) in a browser,
    # then click the "Open Controls" panel -> Animations to scrub.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from pydrake.geometry import Meshcat, MeshcatVisualizer, StartMeshcat
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import AddMultibodyPlantSceneGraph
from pydrake.multibody.tree import JacobianWrtVariable
from pydrake.systems.framework import DiagramBuilder

from drake_playground.diff_ik import pose_error_spatial
from drake_playground.iiwa_kinematics import BASE_BODY, END_EFFECTOR_BODY, IIWA_SDF_URL
from drake_playground.sr_inverse import manipulability, sr_inverse_auto, pseudoinverse


def build_iiwa_diagram(meshcat: Meshcat):
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
    parser = Parser(plant)
    parser.AddModelsFromUrl(IIWA_SDF_URL)
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName(BASE_BODY))
    plant.Finalize()
    visualizer = MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat)
    diagram = builder.Build()
    return diagram, plant, visualizer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["sr", "pinv"], default="sr")
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--gain", type=float, default=3.0)
    parser.add_argument("--k0", type=float, default=1e-3)
    parser.add_argument("--w0", type=float, default=3e-2)
    parser.add_argument("--qdot-limit", type=float, default=20.0)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also stream frames in real time while recording.",
    )
    parser.add_argument(
        "--realtime",
        type=float,
        default=1.0,
        help="Realtime factor used with --live.",
    )
    args = parser.parse_args()

    meshcat = StartMeshcat()
    diagram, plant, visualizer = build_iiwa_diagram(meshcat)
    diagram_ctx = diagram.CreateDefaultContext()
    plant_ctx = plant.GetMyContextFromRoot(diagram_ctx)
    vis_ctx = visualizer.GetMyContextFromRoot(diagram_ctx)

    ee_frame = plant.GetFrameByName(END_EFFECTOR_BODY)
    world_frame = plant.world_frame()

    q0 = np.array([0.0, 0.6, 0.0, -1.2, 0.0, 1.0, 0.0])
    plant.SetPositions(plant_ctx, q0)
    X0 = plant.CalcRelativeTransform(plant_ctx, world_frame, ee_frame)
    p0 = X0.translation().copy()
    R0 = X0.rotation().matrix().copy()
    print(f"Initial EE position: {p0}")

    velocity = np.array([0.20, 0.0, 0.0])
    print(f"Commanding +x velocity {velocity[0]} m/s for {args.duration} s")
    print(f"Method: {args.method}")

    # Start recording. set_transforms_while_recording=True means every
    # ForcedPublish both sends the live transform AND appends a keyframe to
    # the animation, so the recording and the live view stay in sync.
    visualizer.DeleteRecording()
    visualizer.StartRecording(set_transforms_while_recording=True)

    t = 0.0
    q = q0.copy()
    n_steps = int(np.round(args.duration / args.dt))
    start_wall = time.time()

    try:
        for step in range(n_steps + 1):
            plant.SetPositions(plant_ctx, q)
            X = plant.CalcRelativeTransform(plant_ctx, world_frame, ee_frame)
            p = X.translation()
            R = X.rotation().matrix()
            J = plant.CalcJacobianSpatialVelocity(
                plant_ctx,
                JacobianWrtVariable.kQDot,
                ee_frame,
                np.zeros(3),
                world_frame,
                world_frame,
            )
            p_des = p0 + velocity * t
            err = args.gain * pose_error_spatial(p, R, p_des, R0)

            if args.method == "sr":
                J_inv, k_used, w = sr_inverse_auto(J, k0=args.k0, w0=args.w0)
            else:
                J_inv = pseudoinverse(J)
                w = manipulability(J)
                k_used = 0.0

            qdot = J_inv @ err
            n = np.linalg.norm(qdot)
            if n > args.qdot_limit:
                qdot = qdot * (args.qdot_limit / n)

            if step % 10 == 0:
                print(
                    f"t={t:5.2f}s  w={w:.4g}  k={k_used:.2e}  "
                    f"||qdot||={np.linalg.norm(qdot):6.3f}"
                )

            # The visualizer keys frames on the context time, so advance it
            # explicitly before publishing.
            diagram_ctx.SetTime(t)
            diagram.ForcedPublish(diagram_ctx)

            if args.live and args.realtime > 0:
                target = start_wall + (t + args.dt) / args.realtime
                wait = target - time.time()
                if wait > 0:
                    time.sleep(wait)

            q = q + args.dt * qdot
            t += args.dt
    except KeyboardInterrupt:
        print("\nInterrupted during simulation.")

    visualizer.StopRecording()
    visualizer.PublishRecording()
    print(
        "\nRecording published. In the Meshcat browser, open the controls "
        "panel and expand 'Animations' to scrub / loop the trajectory."
    )
    print("Leaving the Meshcat server alive; press Ctrl-C to exit.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
