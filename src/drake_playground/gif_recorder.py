"""Offscreen GIF recorder for Drake/MeshCat-style examples.

Adapted from optloco/examples/gif_recorder.py.

The recorder adds a Drake ``RgbdSensor`` (VTK render engine, off-screen)
to a diagram and captures frames during simulation. Frames are encoded
into an animated GIF via Pillow with palette quantization.

Why off-screen rendering instead of a screen-grab of the MeshCat browser?
MeshCat's HTML viewer is interactive and lives in a browser; capturing
that reliably requires Selenium/Playwright and a working display. Drake's
``RgbdSensor`` renders the same scene_graph headlessly, so it works on a
plain Linux box and produces deterministic frames.

Usage::

    from gif_recorder import GifRecorder

    rec = GifRecorder(
        builder, scene_graph,
        camera_xyz=(2.5, -2.5, 1.4),
        camera_target=(0.5, 0.0, 0.7),
        width=480, height=270,
    )
    diagram = builder.Build()
    sim = Simulator(diagram)
    # ... set initial state ...
    rec.bind(diagram, sim.get_mutable_context())

    while t < t_end:
        sim.AdvanceTo(t)
        rec.maybe_capture(t)

    rec.save("out.gif", fps=15)
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image
from pydrake.geometry import (
    ClippingRange,
    ColorRenderCamera,
    DepthRange,
    DepthRenderCamera,
    MakeRenderEngineVtk,
    RenderCameraCore,
    RenderEngineVtkParams,
)
from pydrake.math import RigidTransform, RotationMatrix
from pydrake.systems.sensors import CameraInfo, RgbdSensor


_RENDERER_NAME = "vtk_gif_recorder"


def _look_at(eye: Sequence[float], target: Sequence[float],
             up: Sequence[float] = (0.0, 0.0, 1.0)) -> RigidTransform:
    """Build a Drake RigidTransform whose -Z axis points from ``eye`` to ``target``.

    Drake's camera convention: +X right, +Y down, +Z forward (into scene).
    """
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)
    up = np.asarray(up, dtype=float)

    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)

    # Camera frame: x = right, y = -cam_up (image y points down), z = forward
    R = np.column_stack([right, -cam_up, forward])
    return RigidTransform(RotationMatrix(R), eye)


@dataclass
class _Frame:
    rgb: np.ndarray  # uint8, HxWx3


class GifRecorder:
    """Adds an RgbdSensor to a Drake DiagramBuilder and records frames."""

    def __init__(
        self,
        builder,
        scene_graph,
        camera_xyz: Sequence[float] = (3.0, -3.0, 1.6),
        camera_target: Sequence[float] = (0.5, 0.0, 0.8),
        width: int = 480,
        height: int = 270,
        fov_y_deg: float = 45.0,
        capture_fps: float = 30.0,
        t_max: float | None = None,
    ) -> None:
        self.capture_dt = 1.0 / float(capture_fps)
        self.t_max = t_max
        self._frames: list[_Frame] = []
        self._next_capture = 0.0
        self._sensor = None
        self._diagram = None
        self._sim_context = None

        if not scene_graph.HasRenderer(_RENDERER_NAME):
            scene_graph.AddRenderer(
                _RENDERER_NAME, MakeRenderEngineVtk(RenderEngineVtkParams()),
            )

        intrinsics = CameraInfo(
            width=int(width), height=int(height),
            fov_y=float(np.deg2rad(fov_y_deg)),
        )
        core = RenderCameraCore(
            _RENDERER_NAME, intrinsics, ClippingRange(0.05, 50.0),
            RigidTransform(),
        )
        color_cam = ColorRenderCamera(core, show_window=False)
        depth_cam = DepthRenderCamera(core, DepthRange(0.05, 50.0))

        X_WC = _look_at(camera_xyz, camera_target)
        sensor = builder.AddSystem(RgbdSensor(
            parent_id=scene_graph.world_frame_id(),
            X_PB=X_WC,
            color_camera=color_cam,
            depth_camera=depth_cam,
        ))
        builder.Connect(
            scene_graph.get_query_output_port(),
            sensor.query_object_input_port(),
        )
        self._sensor = sensor

    def bind(self, diagram, sim_context) -> None:
        """Bind to the built diagram and root simulator context."""
        self._diagram = diagram
        self._sim_context = sim_context

    def maybe_capture(self, sim_time: float) -> None:
        """Capture a frame if at least ``capture_dt`` seconds have elapsed."""
        if self._diagram is None:
            raise RuntimeError("GifRecorder.bind() must be called after Build().")
        if self.t_max is not None and sim_time > self.t_max + 1e-9:
            return
        if sim_time + 1e-9 < self._next_capture:
            return
        sensor_ctx = self._sensor.GetMyContextFromRoot(self._sim_context)
        img = self._sensor.color_image_output_port().Eval(sensor_ctx)
        rgb = np.asarray(img.data)[:, :, :3].copy()
        self._frames.append(_Frame(rgb=rgb))
        # Step the next-capture marker forward, allowing for any drift.
        self._next_capture = max(
            self._next_capture + self.capture_dt, sim_time + self.capture_dt,
        )

    def num_frames(self) -> int:
        return len(self._frames)

    def save(self, path: str, fps: float = 20.0,
             palette_colors: int = 128) -> str:
        """Write captured frames to an animated GIF.

        Returns the absolute output path.
        """
        if not self._frames:
            raise RuntimeError("No frames captured — nothing to save.")

        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

        # Build a single global palette from a representative frame so the
        # resulting GIF is small but visually stable across frames.
        ref = Image.fromarray(self._frames[len(self._frames) // 2].rgb)
        palette_img = ref.convert(
            "P", palette=Image.Palette.ADAPTIVE, colors=palette_colors,
        )

        pil_frames = []
        for f in self._frames:
            im = Image.fromarray(f.rgb).quantize(
                colors=palette_colors, palette=palette_img, dither=Image.Dither.NONE,
            )
            pil_frames.append(im)

        duration_ms = max(1, int(round(1000.0 / float(fps))))
        pil_frames[0].save(
            path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
            disposal=2,
        )
        size_kb = os.path.getsize(path) / 1024.0
        print(f"  Wrote {path} ({len(pil_frames)} frames, {size_kb:.0f} KB)")
        return os.path.abspath(path)
