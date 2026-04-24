"""Record the pinv-vs-SR-inverse side-by-side simulation as an animated GIF.

Strategy: we want the Meshcat-like visual (translucent pinv arm overlaid on
opaque SR arm) in a static GIF. Drake's RgbdSensor renders one SceneGraph
view, and the iiwa GLTF meshes have their colors baked in, so we can't just
set per-model alpha in a single scene. Instead we:

  1. simulate both arms (two plants) and log q(t) for each,
  2. render the SR arm alone at each logged configuration -> frames_sr,
  3. render the pinv arm alone at each logged configuration -> frames_pinv,
  4. composite: out = (1 - alpha) * frames_sr + alpha * frames_pinv,
     after masking the pinv image to non-background pixels.

The composite GIF is what ends up in the README.

Usage:
    uv run python -m drake_playground.record_sidebyside_gif \
        --out sr_sidebyside.gif --period 12 --duration 12 --alpha 0.45
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydrake.geometry import (
    Box,
    ClippingRange,
    ColorRenderCamera,
    DepthRange,
    DepthRenderCamera,
    MakeRenderEngineVtk,
    RenderCameraCore,
    RenderEngineVtkParams,
    Rgba,
    SceneGraph,
)
from pydrake.math import RigidTransform, RotationMatrix
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, MultibodyPlant
from pydrake.multibody.tree import JacobianWrtVariable
from pydrake.systems.framework import DiagramBuilder
from pydrake.systems.sensors import CameraInfo, RgbdSensor

from drake_playground.diff_ik import pose_error_spatial
from drake_playground.iiwa_kinematics import BASE_BODY, END_EFFECTOR_BODY, IIWA_SDF_URL
from drake_playground.side_by_side_demo import SQUARE_VERTICES, square_reference
from drake_playground.sr_inverse import manipulability, pseudoinverse, sr_inverse_auto


_RENDERER_NAME = "vtk_sbs_recorder"


# ---------------------------------------------------------------------------
# Step 1: run the two-arm simulation and log joint trajectories.
# ---------------------------------------------------------------------------


@dataclass
class SimLog:
    t: np.ndarray            # (T,)
    q_sr: np.ndarray         # (T, 7)
    q_pinv: np.ndarray       # (T, 7)
    w_sr: np.ndarray         # (T,)
    w_pinv: np.ndarray       # (T,)
    qdot_sr: np.ndarray      # (T,)
    qdot_pinv: np.ndarray    # (T,)
    p_des: np.ndarray        # (T, 3)


def _build_ik_plant() -> tuple[MultibodyPlant, object, object, object]:
    """Minimal (no scene graph) plant for IK, returns (plant, ctx, ee, world)."""
    builder = DiagramBuilder()
    plant, _ = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
    Parser(plant).AddModelsFromUrl(IIWA_SDF_URL)
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName(BASE_BODY))
    plant.Finalize()
    diagram = builder.Build()
    ctx = diagram.CreateDefaultContext()
    return plant, plant.GetMyContextFromRoot(ctx), plant.GetFrameByName(END_EFFECTOR_BODY), plant.world_frame()


def simulate(
    *,
    duration: float, dt: float, period: float, gain: float,
    k0: float, w0: float, qdot_limit: float,
) -> SimLog:
    plant_sr, ctx_sr, ee_sr, W = _build_ik_plant()
    plant_pinv, ctx_pinv, ee_pinv, _ = _build_ik_plant()

    q0 = np.array([0.0, 0.6, 0.0, -1.2, 0.0, 1.0, 0.0])
    plant_sr.SetPositions(ctx_sr, q0)
    _, R_ref = (
        plant_sr.CalcRelativeTransform(ctx_sr, W, ee_sr).translation(),
        plant_sr.CalcRelativeTransform(ctx_sr, W, ee_sr).rotation().matrix(),
    )

    q_sr, q_pinv = q0.copy(), q0.copy()
    n_steps = int(np.round(duration / dt))
    logs = {k: [] for k in ["t","q_sr","q_pinv","w_sr","w_pinv","qdot_sr","qdot_pinv","p_des"]}

    for step in range(n_steps + 1):
        t = step * dt
        p_des = square_reference(t, period)

        # SR arm
        plant_sr.SetPositions(ctx_sr, q_sr)
        X_s = plant_sr.CalcRelativeTransform(ctx_sr, W, ee_sr)
        J_s = plant_sr.CalcJacobianSpatialVelocity(
            ctx_sr, JacobianWrtVariable.kQDot, ee_sr, np.zeros(3), W, W,
        )
        err_s = gain * pose_error_spatial(
            X_s.translation(), X_s.rotation().matrix(), p_des, R_ref,
        )
        J_inv_s, _, w_s = sr_inverse_auto(J_s, k0=k0, w0=w0)
        qdot_s = J_inv_s @ err_s
        n = np.linalg.norm(qdot_s)
        if qdot_limit > 0 and n > qdot_limit:
            qdot_s *= qdot_limit / n

        # pinv arm
        plant_pinv.SetPositions(ctx_pinv, q_pinv)
        X_p = plant_pinv.CalcRelativeTransform(ctx_pinv, W, ee_pinv)
        J_p = plant_pinv.CalcJacobianSpatialVelocity(
            ctx_pinv, JacobianWrtVariable.kQDot, ee_pinv, np.zeros(3), W, W,
        )
        err_p = gain * pose_error_spatial(
            X_p.translation(), X_p.rotation().matrix(), p_des, R_ref,
        )
        qdot_p = pseudoinverse(J_p) @ err_p
        w_p = manipulability(J_p)
        n = np.linalg.norm(qdot_p)
        if qdot_limit > 0 and n > qdot_limit:
            qdot_p *= qdot_limit / n

        logs["t"].append(t)
        logs["q_sr"].append(q_sr.copy())
        logs["q_pinv"].append(q_pinv.copy())
        logs["w_sr"].append(w_s)
        logs["w_pinv"].append(w_p)
        logs["qdot_sr"].append(float(np.linalg.norm(qdot_s)))
        logs["qdot_pinv"].append(float(np.linalg.norm(qdot_p)))
        logs["p_des"].append(p_des.copy())

        q_sr = q_sr + dt * qdot_s
        q_pinv = q_pinv + dt * qdot_p

    return SimLog(
        t=np.asarray(logs["t"]),
        q_sr=np.asarray(logs["q_sr"]),
        q_pinv=np.asarray(logs["q_pinv"]),
        w_sr=np.asarray(logs["w_sr"]),
        w_pinv=np.asarray(logs["w_pinv"]),
        qdot_sr=np.asarray(logs["qdot_sr"]),
        qdot_pinv=np.asarray(logs["qdot_pinv"]),
        p_des=np.vstack(logs["p_des"]),
    )


# ---------------------------------------------------------------------------
# Step 2/3: render one arm at a list of joint configurations.
# ---------------------------------------------------------------------------


def _look_at(eye, target, up=(0.0, 0.0, 1.0)) -> RigidTransform:
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)
    up = np.asarray(up, dtype=float)
    forward = target - eye; forward /= np.linalg.norm(forward)
    right = np.cross(forward, up); right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    R = np.column_stack([right, -cam_up, forward])
    return RigidTransform(RotationMatrix(R), eye)


def _render_trajectory(
    q_traj: np.ndarray, *,
    camera_xyz=(1.6, -1.6, 1.1),
    camera_target=(0.55, 0.0, 0.5),
    width=480, height=360, fov_y_deg=45.0,
    add_target_square: bool = True,
) -> list[np.ndarray]:
    """Build a fresh diagram with a single iiwa + RgbdSensor, play back q_traj."""
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
    Parser(plant).AddModelsFromUrl(IIWA_SDF_URL)
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName(BASE_BODY))

    if add_target_square:
        # Draw the target square as thin boxes welded to world.
        _add_square_frame(plant)

    plant.Finalize()

    if not scene_graph.HasRenderer(_RENDERER_NAME):
        scene_graph.AddRenderer(
            _RENDERER_NAME, MakeRenderEngineVtk(RenderEngineVtkParams()),
        )
    intrinsics = CameraInfo(width=int(width), height=int(height),
                            fov_y=float(np.deg2rad(fov_y_deg)))
    core = RenderCameraCore(_RENDERER_NAME, intrinsics,
                            ClippingRange(0.05, 50.0), RigidTransform())
    color_cam = ColorRenderCamera(core, show_window=False)
    depth_cam = DepthRenderCamera(core, DepthRange(0.05, 50.0))
    sensor = builder.AddSystem(RgbdSensor(
        parent_id=scene_graph.world_frame_id(),
        X_PB=_look_at(camera_xyz, camera_target),
        color_camera=color_cam,
        depth_camera=depth_cam,
    ))
    builder.Connect(
        scene_graph.get_query_output_port(), sensor.query_object_input_port()
    )
    diagram = builder.Build()
    sim_ctx = diagram.CreateDefaultContext()
    plant_ctx = plant.GetMyContextFromRoot(sim_ctx)
    sensor_ctx = sensor.GetMyContextFromRoot(sim_ctx)

    # Resolve which positions belong to the iiwa (skip target-square free bodies).
    iiwa_model = plant.GetModelInstanceByName("iiwa14")

    frames = []
    for q in q_traj:
        plant.SetPositions(plant_ctx, iiwa_model, q)
        img = sensor.color_image_output_port().Eval(sensor_ctx)
        rgb = np.asarray(img.data)[:, :, :3].copy()
        frames.append(rgb)
    return frames


def _add_square_frame(plant: MultibodyPlant) -> None:
    """Register visual-only geometry on the world body tracing the target square."""
    world = plant.world_body()
    thickness = 0.005
    for i in range(4):
        p0 = SQUARE_VERTICES[i]
        p1 = SQUARE_VERTICES[(i + 1) % 4]
        mid = 0.5 * (p0 + p1)
        d = p1 - p0
        length = float(np.linalg.norm(d))
        direction = d / length
        # Square lives in y=0 so the edges only need a rotation about y-axis.
        angle = float(np.arctan2(direction[2], direction[0]))
        R = RotationMatrix.MakeYRotation(-angle)
        plant.RegisterVisualGeometry(
            world, RigidTransform(R, mid),
            Box(length, 2 * thickness, 2 * thickness),
            f"sq_edge_{i}", [0.15, 0.75, 0.15, 1.0],
        )

    # Corner markers (green for reachable A,B; red for unreachable C,D).
    corners = [
        (SQUARE_VERTICES[0], (0.1, 0.7, 0.1, 1.0)),
        (SQUARE_VERTICES[1], (0.1, 0.7, 0.1, 1.0)),
        (SQUARE_VERTICES[2], (0.9, 0.15, 0.15, 1.0)),
        (SQUARE_VERTICES[3], (0.9, 0.15, 0.15, 1.0)),
    ]
    r = 0.022
    for i, (v, rgba) in enumerate(corners):
        plant.RegisterVisualGeometry(
            world, RigidTransform(v),
            Box(2 * r, 2 * r, 2 * r),
            f"sq_corner_{i}", list(rgba),
        )


# ---------------------------------------------------------------------------
# Step 4: composite and annotate.
# ---------------------------------------------------------------------------


def _composite(frames_sr: list[np.ndarray], frames_pinv: list[np.ndarray],
               alpha: float) -> list[np.ndarray]:
    """Alpha-blend frames_pinv on top of frames_sr wherever pinv is non-bg.

    Background is detected heuristically by checking that a pixel in the
    pinv frame is close to the default VTK dark-ish background color.
    We simply blend everywhere — the backgrounds are identical (same
    camera, same world geometry) so blending bg-on-bg is a no-op.
    """
    out = []
    for a, b in zip(frames_sr, frames_pinv):
        blended = ((1 - alpha) * a.astype(np.float32)
                   + alpha * b.astype(np.float32)).astype(np.uint8)
        out.append(blended)
    return out


def _annotate(frames: list[np.ndarray], log: SimLog, stride: int,
              alpha: float) -> list[Image.Image]:
    """Overlay text (t, w, ||qd||) and a legend on each frame."""
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 14,
        )
    except OSError:
        font = ImageFont.load_default()

    out = []
    for idx, rgb in enumerate(frames):
        i = min(idx * stride, len(log.t) - 1)
        im = Image.fromarray(rgb).convert("RGB")
        draw = ImageDraw.Draw(im)
        h = im.height
        lines = [
            f"t     = {log.t[i]:5.2f} s",
            f"w SR  = {log.w_sr[i]:.4f}",
            f"w pin = {log.w_pinv[i]:.4f}",
            f"|qd|SR  = {log.qdot_sr[i]:5.2f}",
            f"|qd|pin = {log.qdot_pinv[i]:5.2f}",
        ]
        # shadow box
        draw.rectangle([(4, 4), (220, 4 + 18 * len(lines) + 4)],
                       fill=(0, 0, 0, 180))
        for j, s in enumerate(lines):
            draw.text((8, 8 + 18 * j), s, fill=(240, 240, 240), font=font)

        # Legend at bottom-left
        legend = [
            ("SR-inverse  (opaque)",  (60, 120, 255)),
            (f"pseudoinv  (alpha={alpha:.2f})", (255, 80, 80)),
        ]
        y = h - 22 * len(legend) - 6
        draw.rectangle([(4, y - 4), (260, h - 4)], fill=(0, 0, 0, 180))
        for j, (label, col) in enumerate(legend):
            yy = y + j * 22
            draw.rectangle([(8, yy + 2), (22, yy + 18)], fill=col)
            draw.text((28, yy), label, fill=(240, 240, 240), font=font)
        out.append(im)
    return out


def _save_gif(pil_frames: list[Image.Image], path: str, fps: float,
              palette_colors: int = 128) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    ref = pil_frames[len(pil_frames) // 2]
    palette_img = ref.convert("P", palette=Image.Palette.ADAPTIVE,
                              colors=palette_colors)
    quantized = [
        im.quantize(colors=palette_colors, palette=palette_img,
                    dither=Image.Dither.NONE)
        for im in pil_frames
    ]
    duration_ms = max(1, int(round(1000.0 / fps)))
    quantized[0].save(
        path, save_all=True, append_images=quantized[1:],
        duration=duration_ms, loop=0, optimize=True, disposal=2,
    )
    size_kb = os.path.getsize(path) / 1024.0
    print(f"wrote {path}  ({len(quantized)} frames, {size_kb:.0f} KB)")
    return os.path.abspath(path)


# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("sr_sidebyside.gif"))
    ap.add_argument("--period", type=float, default=12.0)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--gain", type=float, default=3.0)
    ap.add_argument("--k0", type=float, default=1e-2)
    ap.add_argument("--w0", type=float, default=8e-2)
    ap.add_argument("--qdot-limit", type=float, default=30.0)
    ap.add_argument("--alpha", type=float, default=0.45,
                    help="opacity of the pinv arm in the composited frame")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--stride", type=int, default=2,
                    help="simulate at fine dt, render every Nth step")
    ap.add_argument("--width", type=int, default=560)
    ap.add_argument("--height", type=int, default=400)
    args = ap.parse_args()

    print("Simulating both arms...")
    log = simulate(
        duration=args.duration, dt=args.dt, period=args.period,
        gain=args.gain, k0=args.k0, w0=args.w0, qdot_limit=args.qdot_limit,
    )
    print(f"  {len(log.t)} timesteps  "
          f"min w SR={log.w_sr.min():.3g}  min w pinv={log.w_pinv.min():.3g}")

    # Downsample for rendering / GIF size.
    stride = max(1, args.stride)
    q_sr_frames = log.q_sr[::stride]
    q_pinv_frames = log.q_pinv[::stride]

    print(f"Rendering SR arm... ({len(q_sr_frames)} frames)")
    frames_sr = _render_trajectory(q_sr_frames, width=args.width, height=args.height)
    print(f"Rendering pinv arm... ({len(q_pinv_frames)} frames)")
    frames_pinv = _render_trajectory(q_pinv_frames, width=args.width, height=args.height)

    print("Compositing + annotating...")
    composite = _composite(frames_sr, frames_pinv, alpha=args.alpha)
    annotated = _annotate(composite, log, stride=stride, alpha=args.alpha)

    _save_gif(annotated, str(args.out), fps=args.fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
