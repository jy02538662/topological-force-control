"""Real MuJoCo physics versions of the generic contact tasks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .topology_core import DualTopologyState3D, SixAxisObservation, clip


@dataclass(frozen=True)
class PhysicalTaskSpec:
    name: str
    kind: str
    entry_x: float
    success_x: float
    center_y: float
    start_y: float
    clearance: float
    visual_bias: float
    tool_len: float
    tool_radius: float
    start_x: float = 0.30
    z: float = 0.30


@dataclass
class PhysicalTaskRecord:
    scenario: str
    phase: str
    x: float
    y: float
    center_y: float
    fz: float
    contact_lock: float
    path_open: bool
    success: bool
    failed: bool
    contact_type: str


def default_physical_specs() -> list[PhysicalTaskSpec]:
    return [
        PhysicalTaskSpec("Rag placement", "rag", 0.52, 0.635, -0.006, -0.085, 0.036, 0.044, 0.105, 0.010),
        PhysicalTaskSpec("Drawer-slide", "drawer", 0.54, 0.665, 0.012, -0.070, 0.024, 0.038, 0.120, 0.010),
    ]


def _build_xml(spec: PhysicalTaskSpec) -> str:
    r, g, b = (0.70, 0.58, 0.48) if spec.kind == "peg" else (0.45, 0.50, 0.55)
    if spec.kind == "peg":
        wall = f"""
    <geom name="wall_top" type="box" pos="{spec.entry_x:.3f} {spec.center_y:.4f} {spec.z + spec.clearance + 0.055:.4f}" size="0.030 0.24 0.055" rgba="{r:.2f} {g:.2f} {b:.2f} 0.45"/>
    <geom name="wall_bot" type="box" pos="{spec.entry_x:.3f} {spec.center_y:.4f} {spec.z - spec.clearance - 0.055:.4f}" size="0.030 0.24 0.055" rgba="{r:.2f} {g:.2f} {b:.2f} 0.45"/>
    <geom name="wall_left" type="box" pos="{spec.entry_x:.3f} {spec.center_y + spec.clearance + 0.095:.4f} {spec.z:.3f}" size="0.030 0.095 0.055" rgba="{r:.2f} {g:.2f} {b:.2f} 0.45"/>
    <geom name="wall_right" type="box" pos="{spec.entry_x:.3f} {spec.center_y - spec.clearance - 0.095:.4f} {spec.z:.3f}" size="0.030 0.095 0.055" rgba="{r:.2f} {g:.2f} {b:.2f} 0.45"/>"""
        tool_geom = f'<geom name="tool_geom" type="cylinder" fromto="{-spec.tool_len/2:.4f} 0 0 {spec.tool_len/2:.4f} 0 0" size="{spec.tool_radius:.4f}" rgba="0.94 0.76 0.23 1"/>'
        decor = '<geom type="box" pos="-0.080 0 0" size="0.025 0.035 0.025" rgba="0.13 0.15 0.18 1" contype="0" conaffinity="0"/>'
    elif spec.kind == "rag":
        tray_mid = 0.5 * (spec.entry_x + spec.success_x)
        tray_len = 0.5 * (spec.success_x - spec.entry_x) + 0.065
        side_y = spec.clearance + 0.045
        wall = f"""
    <geom name="tray_top" type="box" pos="{tray_mid:.3f} {spec.center_y + side_y:.4f} {spec.z:.3f}" size="{tray_len:.3f} 0.026 0.030" rgba="{r:.2f} {g:.2f} {b:.2f} 0.65"/>
    <geom name="tray_bot" type="box" pos="{tray_mid:.3f} {spec.center_y - side_y:.4f} {spec.z:.3f}" size="{tray_len:.3f} 0.026 0.030" rgba="{r:.2f} {g:.2f} {b:.2f} 0.65"/>
    <geom name="tray_back" type="box" pos="{spec.success_x + 0.045:.3f} {spec.center_y:.4f} {spec.z:.3f}" size="0.018 0.115 0.030" rgba="{r:.2f} {g:.2f} {b:.2f} 0.45"/>
    <geom name="fold_target" type="box" pos="{spec.success_x - 0.020:.3f} {spec.center_y:.4f} {spec.z - 0.024:.3f}" size="0.060 0.040 0.003" rgba="0.0 0.9 0.25 0.45" contype="0" conaffinity="0"/>"""
        tool_geom = f'<geom name="tool_geom" type="box" pos="0 0 0" size="{spec.tool_len/2:.4f} 0.030 0.007" rgba="0.82 0.86 0.92 1"/>'
        decor = '<geom type="box" pos="-0.080 0 0" size="0.022 0.026 0.012" rgba="0.13 0.15 0.18 1" contype="0" conaffinity="0"/>'
    else:
        rail_mid = 0.5 * (spec.entry_x + spec.success_x)
        rail_len = 0.5 * (spec.success_x - spec.entry_x) + 0.06
        rail_y = spec.clearance + 0.035
        wall = f"""
    <geom name="rail_top" type="box" pos="{rail_mid:.3f} {spec.center_y + rail_y:.4f} {spec.z:.3f}" size="{rail_len:.3f} 0.030 0.045" rgba="{r:.2f} {g:.2f} {b:.2f} 0.65"/>
    <geom name="rail_bot" type="box" pos="{rail_mid:.3f} {spec.center_y - rail_y:.4f} {spec.z:.3f}" size="{rail_len:.3f} 0.030 0.045" rgba="{r:.2f} {g:.2f} {b:.2f} 0.65"/>
    <geom name="rail_end" type="box" pos="{spec.entry_x - 0.050:.3f} {spec.center_y:.4f} {spec.z:.3f}" size="0.010 0.120 0.045" rgba="{r:.2f} {g:.2f} {b:.2f} 0.25" contype="0" conaffinity="0"/>"""
        tool_geom = f'<geom name="tool_geom" type="box" pos="0 0 0" size="{spec.tool_len/2:.4f} 0.014 0.018" rgba="0.94 0.76 0.23 1"/>'
        decor = '<geom type="box" pos="-0.085 0 0" size="0.030 0.045 0.020" rgba="0.13 0.15 0.18 1" contype="0" conaffinity="0"/>'

    return f"""
<mujoco model="generic_physical_task">
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
  <default>
    <geom condim="3" friction="0.55 0.02 0.002" solref="0.007 1" solimp="0.92 0.98 0.001" contype="1" conaffinity="1"/>
  </default>
  <worldbody>
    <light pos="0.45 -1.0 1.4" dir="0 0.45 -1" diffuse="0.95 0.95 0.95"/>
    <camera name="demo_cam" pos="0.47 -0.70 0.55" xyaxes="1 0 0 0 0.55 0.83"/>
    <geom name="bench" type="box" pos="0.46 0 0.02" size="0.44 0.30 0.02" rgba="0.82 0.84 0.83 1" contype="0" conaffinity="0"/>
{wall}
    <geom name="path_marker" type="sphere" pos="{spec.entry_x - 0.034:.3f} {spec.center_y:.4f} {spec.z:.3f}" size="0.010" rgba="0 1 0.1 0.95" contype="0" conaffinity="0"/>
    <geom name="path_axis" type="box" pos="{(spec.entry_x + spec.success_x) * 0.5:.3f} {spec.center_y:.4f} {spec.z:.3f}" size="{max(0.020, (spec.success_x - spec.entry_x) * 0.5):.3f} 0.003 0.003" rgba="0 1 0.1 0.60" contype="0" conaffinity="0"/>
    <body name="target" mocap="true" pos="{spec.start_x:.3f} {spec.start_y:.4f} {spec.z:.3f}">
      <geom type="sphere" size="0.006" rgba="0.1 0.45 1 0.50" contype="0" conaffinity="0"/>
    </body>
    <body name="tool" pos="{spec.start_x:.3f} {spec.start_y:.4f} {spec.z:.3f}">
      <freejoint name="tool_free"/>
      <inertial pos="0 0 0" mass="0.22" diaginertia="0.001 0.001 0.001"/>
      {decor}
      {tool_geom}
    </body>
  </worldbody>
  <equality>
    <weld body1="target" body2="tool" solref="0.025 1" solimp="0.85 0.95 0.001"/>
  </equality>
</mujoco>
"""


class PhysicalGenericTask:
    def __init__(self, spec: PhysicalTaskSpec, strategy: str) -> None:
        self.spec = spec
        self.strategy = strategy
        self.model = mujoco.MjModel.from_xml_string(_build_xml(spec))
        self.data = mujoco.MjData(self.model)
        self.topology = DualTopologyState3D(winding_threshold=0.12)
        self.target = np.array([spec.start_x, spec.start_y, spec.z], dtype=float)
        self.yaw = 0.0
        self.phase = "visual approach"
        self.success = False
        self.failed = False
        self.path_open = False
        self.contact_type = "free"
        self.max_force = 0.0
        self.release_v = 0.0
        self.probe_phase = 0.0
        self.winding_seen = False
        self.tool_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tool")
        self.tool_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "tool_geom")
        mujoco.mj_forward(self.model, self.data)

    def _axis(self) -> np.ndarray:
        mat = self.data.xmat[self.tool_bid].reshape(3, 3)
        axis = mat[:, 0].copy()
        norm = np.linalg.norm(axis)
        return axis / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])

    def _tip(self) -> np.ndarray:
        return self.data.xpos[self.tool_bid].copy() + self._axis() * (self.spec.tool_len * 0.5)

    @staticmethod
    def _quat_yaw(yaw: float) -> np.ndarray:
        return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=float)

    def _wrench(self) -> SixAxisObservation:
        force = np.zeros(3)
        torque = np.zeros(3)
        body_pos = self.data.xpos[self.tool_bid].copy()
        tmp = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == self.tool_gid or c.geom2 == self.tool_gid:
                mujoco.mj_contactForce(self.model, self.data, i, tmp)
                world_force = np.array(c.frame).reshape(3, 3).T @ tmp[:3]
                if c.geom2 == self.tool_gid:
                    world_force *= -1.0
                force += world_force
                torque += np.cross(np.array(c.pos) - body_pos, world_force)
        tip = self._tip()
        total = float(np.linalg.norm(force))
        return SixAxisObservation(
            err_x=float(self.spec.success_x - tip[0]),
            err_y=float(tip[1] - self.spec.center_y),
            fx=float(force[0]),
            fy=float(force[1]),
            fz=total,
            tx=float(torque[0]),
            ty=float(torque[1]),
            tz=float(torque[2]),
            progress=float(clip((tip[0] - self.spec.start_x) / max(1e-6, self.spec.success_x - self.spec.start_x), 0.0, 1.0)),
        )

    def _classify(self, obs: SixAxisObservation) -> tuple[str, bool]:
        tip = self._tip()
        near_axis = abs(tip[1] - self.spec.center_y) < self.spec.clearance * 0.88
        progressing = tip[0] > self.spec.entry_x - 0.025
        path_open = near_axis and progressing and obs.fz < 220.0
        if obs.fz <= 18.0:
            return "free", False
        if path_open:
            return "path", True
        if abs(obs.fx) > 20.0 and not near_axis:
            return "front", False
        if abs(obs.fy) > abs(obs.fx) * 0.40:
            return "side", False
        return "contact", False

    def _apply_target(self) -> None:
        self.data.mocap_pos[0] = self.target
        self.data.mocap_quat[0] = self._quat_yaw(self.yaw)
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

    def step(self) -> PhysicalTaskRecord:
        if self.success or self.failed:
            return self.record(0.0)
        obs = self._wrench()
        in_contact = obs.fz > 18.0
        self.contact_type, self.path_open = self._classify(obs)
        visual_center = self.spec.center_y + self.spec.visual_bias
        y_cmd = -0.006 * (self.target[1] - visual_center)
        x_cmd = 0.00125
        contact_lock = 0.0
        if self.strategy == "hard_push":
            if in_contact:
                self.phase = "hard push contact"
                y_cmd = 0.0
                x_cmd = 0.0010
        elif in_contact:
            hint = self.topology.update(obs)
            contact_lock = hint.contact_lock
            self.winding_seen = self.winding_seen or hint.winding_triggered
            self.probe_phase += 0.36
            yaw_target = clip(-0.24 * obs.err_y + 0.025 * math.sin(self.probe_phase), -0.08, 0.08)
            if self.path_open:
                yaw_target = 0.0
            self.yaw += 0.14 * (yaw_target - self.yaw)
            probe = 0.00045 if not hint.winding_triggered else 0.00018
            desired_y = -0.024 * obs.err_y + probe * math.cos(self.probe_phase)
            if hint.winding_triggered:
                desired_y += hint.release_bias_y * 0.00075
                desired_y = clip(desired_y, -0.0020, 0.0020)
                self.phase = "topology recovery"
            else:
                desired_y = clip(desired_y, -0.0012, 0.0012)
                self.phase = "contact phase search"
            self.release_v += 0.20 * (desired_y - self.release_v)
            y_cmd = self.release_v
            axis_align = float(np.dot(self._axis(), np.array([1.0, 0.0, 0.0])))
            near_axis = abs(obs.err_y) < self.spec.clearance * 0.90
            if near_axis and axis_align < 0.985:
                x_cmd = -0.00055
                self.phase = "attitude settle"
            elif self.path_open and (hint.winding_triggered or near_axis):
                x_cmd = 0.00095
                self.phase = "path insertion"
            elif self.contact_type == "front" and obs.fz > 55.0:
                x_cmd = -0.00055
            else:
                x_cmd = 0.00035
        else:
            self.topology.update(obs)
            self.yaw *= 0.88

        self.target[0] += x_cmd
        self.target[1] += y_cmd
        if self.strategy == "topology" and self.path_open:
            self.target[0] = max(self.target[0], self.spec.entry_x - self.spec.tool_len * 0.70)
        self._apply_target()
        obs = self._wrench()
        self.contact_type, self.path_open = self._classify(obs)
        self.max_force = max(self.max_force, obs.fz)
        tip = self._tip()
        axis_align = float(np.dot(self._axis(), np.array([1.0, 0.0, 0.0])))
        if self.strategy == "hard_push" and self.spec.kind == "peg" and self.max_force > 18.0:
            self.failed = True
            self.phase = "failed (unsafe force)"
        elif self.strategy == "hard_push" and self.spec.kind == "rag" and obs.fz > 85.0:
            self.failed = True
            self.phase = "failed (tray edge jam)"
        elif self.strategy == "hard_push" and obs.fz > 260.0 and self.target[0] > self.spec.entry_x - 0.02:
            self.failed = True
            self.phase = "failed (jammed)"
        elif self.strategy == "topology" and obs.fz > 520.0:
            self.failed = True
            self.phase = "failed (overload)"
        elif tip[0] > self.spec.success_x and abs(tip[1] - self.spec.center_y) < self.spec.clearance and axis_align > 0.995:
            self.success = True
            if self.spec.kind == "peg":
                self.phase = "inserted"
            elif self.spec.kind == "rag":
                self.phase = "folded into tray"
            else:
                self.phase = "slid into rail"
        return self.record(contact_lock)

    def record(self, contact_lock: float = 0.0) -> PhysicalTaskRecord:
        obs = self._wrench()
        tip = self._tip()
        return PhysicalTaskRecord(
            scenario=self.spec.name,
            phase=self.phase,
            x=float(tip[0]),
            y=float(tip[1]),
            center_y=self.spec.center_y,
            fz=obs.fz,
            contact_lock=contact_lock,
            path_open=self.path_open,
            success=self.success,
            failed=self.failed,
            contact_type=self.contact_type,
        )

    def render(self, renderer: mujoco.Renderer) -> np.ndarray:
        renderer.update_scene(self.data, camera="demo_cam")
        return renderer.render()
