# drake-playground

Drake-based experiments. The first experiment is a pydrake implementation of

> Yoshihiko Nakamura and Hideo Hanafusa,
> **"Inverse Kinematic Solutions With Singularity Robustness for Robot
> Manipulator Control,"**
> *ASME Journal of Dynamic Systems, Measurement, and Control*, Vol. 108,
> pp. 163-171, September 1986.

applied to the 7-DOF KUKA LBR iiwa14.

![side-by-side comparison](docs/sr_sidebyside.gif)

*Opaque: SR-inverse (`J*`). Translucent ghost: pseudoinverse (`J⁺`). Both
arms share the same square reference trajectory. The two red corners are
just outside the reach, so the reference forces the arm through the
elbow-singular manifold.*

The paper introduces the **Singularity-Robust (SR) inverse** of the Jacobian,

```
J*(θ) = Jᵀ (J Jᵀ + k I)⁻¹        (Eq. 22)
```

as a drop-in replacement for the Moore-Penrose pseudoinverse `J⁺` that no
longer blows up in the neighborhood of singular configurations. The damping
factor `k` is chosen automatically from the Yoshikawa manipulability measure

```
w(θ) = √ det(J Jᵀ)                (Eq. 73)

k = k₀ (1 − w/w₀)²   for w < w₀    (Eq. 74)
    0                otherwise
```

so that `J*` smoothly interpolates between the exact pseudoinverse far from
singularities (`k → 0`) and a damped approximation near them.

## Setup

```bash
uv sync
```

## Run the comparison

Reproduces the qualitative result of the paper's Figs. 11-12 on the iiwa:
command the end-effector to move past the arm's reachable workspace and
watch `J⁺` diverge while `J*` stays bounded.

```bash
uv run sr-compare                   # saves sr_compare.png
uv run sr-compare --no-plot         # just print numbers
```

Typical output:

```
--- Pseudoinverse ---
  min w = 6.7e-06
  max ||q̇|| = 1802           ← exploding joint velocities
--- SR-inverse with auto k ---
  min w = 3.3e-06
  max k used = 1.0e-03
  max ||q̇|| = 8.1            ← bounded
```

![comparison](sr_compare.png)

## Run the Meshcat visualization

### Single-arm demo

```bash
uv run sr-iiwa                      # SR-inverse (default)
uv run sr-iiwa --method pinv        # pseudoinverse — watch the arm thrash
uv run sr-iiwa --live               # also stream frames in real time
```

### Side-by-side comparison (recommended)

```bash
uv run sr-sidebyside                # both arms in the same scene
```

Two iiwas are rendered simultaneously under different Meshcat prefixes:

- the **opaque** arm runs the **SR-inverse** (`J*`),
- the **translucent** arm runs the **pseudoinverse** (`J⁺`).

They share the same square Cartesian reference (green wireframe) in the y=0
plane. Two vertices are placed past the iiwa14's ~0.82 m reach (red spheres),
so the arm is forced to dwell against the reach boundary for almost half of
the loop — this is where the two methods visibly diverge.

```
D (0.4, 0.8) ------------ C (0.8, 0.8)  <- UNREACHABLE, d=1.13
     |                         |         (reachability: no)
     |                         |
A (0.4, 0.2) ------------ B (0.8, 0.2)  <- edge reachable, d=0.82
```

Near corners C and D the pseudoinverse arm (translucent) thrashes while the
SR arm (opaque) slows down and slides along the reach boundary. Typical
numbers with the defaults:

| metric            | pseudoinverse   | SR-inverse |
| ----------------- | --------------- | ---------- |
| min w             | 3e-5 (at sing.) | 4e-4       |
| max ‖q̇‖          | 30 (saturated)  | ~6         |
| peak ‖q̇‖ ratio   | 50× vs SR at the corner-C transit      ||

If the two arms still look identical in your run, it means the trajectory
never drops the manipulability `w` below the threshold `w0`. Then either
**lower the reference velocity** (longer `--period`, so the arm lingers at
the boundary), raise `--w0` (so SR damping engages earlier), or push the
corners further from the base by editing `SQUARE_VERTICES`. Making the
reference move *faster* has the opposite effect — the arm passes through the
singular neighborhood too quickly to diverge.

Flags worth knowing:

```
--period 12.0       # seconds per full A->B->C->D->A lap (longer = more divergence)
--duration 24.0     # total sim time
--opacity 0.3       # translucency of the pinv arm
--w0 0.08           # manipulability threshold (Eq. 74) — raise to engage damping earlier
--k0 0.01           # damping at singularity (Eq. 74)
--qdot-limit 30     # cap ||q̇||; set 0 to let pinv blow up without a governor
--live              # stream in real time instead of fast-record
```

All demos record the trajectory with `meshcat.StartRecording(...)` and
publish with `PublishRecording()`, so after the simulation finishes you can
open the Meshcat controls panel and expand **"Animations"** to scrub / loop /
change playback speed. The server stays alive until you Ctrl-C the script.

### Regenerate the README GIF

The GIF at the top of this file is produced by `sr-record-gif`, which
simulates both arms, renders each one off-screen with a Drake `RgbdSensor`,
then alpha-blends the two frame stacks so the pseudoinverse arm appears as a
translucent "ghost" on top of the SR arm.

```bash
uv run sr-record-gif                        # writes docs/sr_sidebyside.gif
uv run sr-record-gif --alpha 0.6 --duration 14 --fps 18
```

## Layout

```
src/drake_playground/
├── sr_inverse.py              # Core math: J*, w, auto-k (Eqs. 22, 73, 74)
├── iiwa_kinematics.py         # MultibodyPlant wrapper (FK + spatial Jacobian)
├── diff_ik.py                 # Differential-IK loop with either J⁺ or J*
├── compare_pinv_sr.py         # Numerical comparison + plot (CLI: sr-compare)
├── iiwa_sr_demo.py            # Single-arm Meshcat demo (CLI: sr-iiwa)
├── side_by_side_demo.py       # Two-arm comparison in Meshcat (CLI: sr-sidebyside)
├── gif_recorder.py            # Off-screen RgbdSensor frame capture (from optloco)
└── record_sidebyside_gif.py   # Writes docs/sr_sidebyside.gif (CLI: sr-record-gif)

tests/
└── test_sr_inverse.py   # Unit tests against Eqs. 22, 25, 73, 74
```

## Notes on the implementation

- Task space is 6-DOF: angular + translational velocity of `iiwa_link_7` in
  the world frame. With `n = 7` joints this puts us in the redundant-manipulator
  regime (`m < n`) where the paper's machinery is most relevant.
- The SR-inverse is evaluated in its `m × m` form `Jᵀ (JJᵀ + kI)⁻¹` (Eq. 22)
  rather than `(JᵀJ + kI)⁻¹ Jᵀ` (Eq. 21), since `m=6 < n=7` and the smaller
  matrix inversion is cheaper — the paper makes the same recommendation.
- Orientation error uses the axis-angle of `R_des R_currentᵀ`, matching
  Drake's convention where the top three Jacobian rows are world-frame
  angular velocity.
- The weighting matrices `W₁, W₂` (Eqs. 15-16) are set to identity; extending
  the code to per-axis weights is a straightforward `sqrt(W)` sandwich around
  `J` and `δr`.
