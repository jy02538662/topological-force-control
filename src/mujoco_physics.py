"""Real-collision MuJoCo scene: physical key + walled hole + mocap weld.

Unlike the kinematic scene, the key is a physical body with a freejoint and
real contact geoms. The lock is built from four walls that form a real hole.
A mocap body is welded (soft) to the key so a controller can drag the end
effector toward a target, but the walls physically block misaligned insertion.
"""

from __future__ import annotations

from .domain_randomization import DomainParams

# ── geometry (meters) ────────────────────────────────────────────
KEY_LEN = 0.11
KEY_START_X = 0.30
WALL_FACE_X = 0.60
WALL_THICK = 0.030
TOOL_Z = 0.30
GRIP_LEN = 0.16


def key_radius(domain: DomainParams) -> float:
    # tight-fit key: vision can reach the mouth, but contact topology must finish insertion
    return max(0.005, domain.clearance * 0.505)


def build_mjcf(domain: DomainParams) -> str:
    r, g, b = domain.lock_color
    gap = domain.clearance
    kr = key_radius(domain)
    hy = domain.hole_y
    wall_far = 0.26
    return f"""
<mujoco model="key_insert_physical">
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
  <default>
    <geom condim="3" friction="0.65 0.025 0.0025" solref="0.0045 1" solimp="0.97 0.992 0.0008"/>
  </default>
  <worldbody>
    <light pos="0.45 -1.0 1.6" dir="0 0.5 -1" diffuse="0.95 0.95 0.95"/>
    <camera name="demo_cam" pos="0.47 -0.72 0.55" xyaxes="1 0 0 0 0.55 0.83"/>
    <geom name="bench" type="box" pos="0.42 0 0.02" size="0.42 0.30 0.02" rgba="0.82 0.84 0.83 1" contype="0" conaffinity="0"/>

    <!-- lock walls forming a real hole around (WALL_FACE_X, hy, TOOL_Z) -->
    <geom name="wall_top" type="box" pos="{WALL_FACE_X:.3f} {hy:.4f} {TOOL_Z + gap + 0.06:.4f}" size="{WALL_THICK:.3f} {wall_far:.3f} 0.060" rgba="{r:.2f} {g:.2f} {b:.2f} 0.35" contype="1" conaffinity="1"/>
    <geom name="wall_bot" type="box" pos="{WALL_FACE_X:.3f} {hy:.4f} {TOOL_Z - gap - 0.06:.4f}" size="{WALL_THICK:.3f} {wall_far:.3f} 0.060" rgba="{r:.2f} {g:.2f} {b:.2f} 0.35" contype="1" conaffinity="1"/>
    <geom name="wall_left" type="box" pos="{WALL_FACE_X:.3f} {hy + gap + 0.10:.4f} {TOOL_Z:.3f}" size="{WALL_THICK:.3f} 0.10 0.060" rgba="{r:.2f} {g:.2f} {b:.2f} 0.35" contype="1" conaffinity="1"/>
    <geom name="wall_right" type="box" pos="{WALL_FACE_X:.3f} {hy - gap - 0.10:.4f} {TOOL_Z:.3f}" size="{WALL_THICK:.3f} 0.10 0.060" rgba="{r:.2f} {g:.2f} {b:.2f} 0.35" contype="1" conaffinity="1"/>

    <!-- green true hole markers (non-colliding) -->
    <geom name="hole_dot" type="sphere" pos="{WALL_FACE_X - 0.033:.3f} {hy:.4f} {TOOL_Z:.3f}" size="0.010" rgba="0 1 0.1 0.95" contype="0" conaffinity="0"/>
    <geom name="hole_y" type="box" pos="{WALL_FACE_X - 0.034:.3f} {hy:.4f} {TOOL_Z:.3f}" size="0.003 {gap:.4f} 0.003" rgba="0 1 0.1 0.7" contype="0" conaffinity="0"/>
    <geom name="hole_z" type="box" pos="{WALL_FACE_X - 0.035:.3f} {hy:.4f} {TOOL_Z:.3f}" size="0.003 0.003 {gap:.4f}" rgba="0 1 0.1 0.7" contype="0" conaffinity="0"/>

    <!-- mocap target the controller writes to -->
    <body name="target" mocap="true" pos="{KEY_START_X:.3f} {domain.initial_y:.4f} {TOOL_Z:.3f}">
      <geom type="sphere" size="0.006" rgba="0.1 0.45 1 0.5" contype="0" conaffinity="0"/>
    </body>

    <!-- physical key + decorative gripper -->
    <body name="key" pos="{KEY_START_X:.3f} {domain.initial_y:.4f} {TOOL_Z:.3f}">
      <freejoint name="key_free"/>
      <inertial pos="0 0 0" mass="0.25" diaginertia="0.001 0.001 0.001"/>
      <geom name="grip_base" type="box" pos="{-GRIP_LEN - 0.02:.3f} 0 0" size="0.05 0.05 0.03" rgba="0.14 0.16 0.19 1" contype="0" conaffinity="0"/>
      <geom name="grip_l" type="box" pos="{-0.02:.3f} 0.03 0" size="0.05 0.008 0.014" rgba="0.10 0.11 0.13 1" contype="0" conaffinity="0"/>
      <geom name="grip_r" type="box" pos="{-0.02:.3f} -0.03 0" size="0.05 0.008 0.014" rgba="0.10 0.11 0.13 1" contype="0" conaffinity="0"/>
      <geom name="key_shaft" type="cylinder" fromto="{-0.02:.3f} 0 0 {KEY_LEN:.3f} 0 0" size="{kr:.4f}" rgba="0.95 0.78 0.25 1" contype="1" conaffinity="1"/>
    </body>
  </worldbody>

  <equality>
    <weld body1="target" body2="key" solref="0.02 1" solimp="0.9 0.95 0.001"/>
  </equality>
</mujoco>
"""
