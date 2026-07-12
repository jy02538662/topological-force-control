"""Physics-based key insertion with real MuJoCo contacts.

The controller only writes a mocap target. The key is welded softly to that
target, so the walls physically block misaligned insertion. Contact forces are
read back with ``mj_contactForce`` and converted to a compact six-axis wrench
for the generic topology reflex.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

from .domain_randomization import DomainParams
from .mujoco_physics import KEY_LEN, KEY_START_X, TOOL_Z, WALL_FACE_X, build_mjcf
from .phase_topology_controller import SpiralPhaseController
from .task_adapter import KeyInsertAdapter
from .topology_core import DualTopologyState3D, SixAxisObservation, clip
from .visual_topology import VisualTopologyEstimator

AXIAL_SPEED = 0.00125
K_VIS = 0.55
RELEASE_V_MAX = 0.0022
RELEASE_ACCEL_LIMIT = 0.00028
RELEASE_FILTER = 0.18
PUSH_FILTER = 0.12


@dataclass
class PhysRecord:
    phase: str
    fz: float
    contact_lock: float
    tip_x: float
    tip_y: float
    est_y: float
    success: bool
    failed: bool
    contact_type: str = "free"
    channel_open: bool = False


@dataclass
class TopologyMemory:
    bias_y: float = 0.0
    bias_z: float = 0.0
    confidence: float = 0.0
    stuck_frames: int = 0

    def guide(self) -> tuple[float, float]:
        return self.bias_y * self.confidence, self.bias_z * self.confidence

    def update(self, progress_gain: float, force_gain: float, y_cmd: float, z_cmd: float, channel_open: bool) -> None:
        command_norm = math.hypot(y_cmd, z_cmd)
        useful = channel_open or (progress_gain > 0.00022 and force_gain > -45.0)
        harmful = progress_gain < 0.00005 and force_gain < -25.0
        if useful and command_norm > 1e-7:
            self.bias_y = 0.82 * self.bias_y + 0.18 * y_cmd
            self.bias_z = 0.82 * self.bias_z + 0.18 * z_cmd
            self.confidence = clip(self.confidence + 0.07, 0.0, 1.0)
            self.stuck_frames = max(0, self.stuck_frames - 3)
        elif harmful:
            self.stuck_frames += 1
            self.confidence = clip(self.confidence - 0.04, 0.0, 1.0)
            if self.stuck_frames > 12:
                self.bias_y *= -0.35
                self.bias_z *= -0.35
                self.stuck_frames = 0
        else:
            self.confidence = clip(self.confidence * 0.995, 0.0, 1.0)


class PhysicsKeyInsert:
    def __init__(self, domain: DomainParams, strategy: str) -> None:
        self.domain = domain
        self.strategy = strategy
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(domain))
        self.data = mujoco.MjData(self.model)
        self.visual = VisualTopologyEstimator(domain, strategy)
        self.adapter = KeyInsertAdapter(domain)
        self.topology = DualTopologyState3D(winding_threshold=0.12)
        self.spiral = SpiralPhaseController() if strategy == "spiral_topo" else None
        self.target = np.array([KEY_START_X, domain.initial_y, TOOL_Z], dtype=float)
        self.key_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "key")
        self.shaft_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "key_shaft")
        self.success = False
        self.failed = False
        self.push_state = 1.0
        self.release_v_y = 0.0
        self.release_v_z = 0.0
        self.probe_phase = 0.0
        self.prev_force = 0.0
        self.winding_seen = False
        self.yaw = 0.0
        self.pitch = 0.0
        self.contact_type = "free"
        self.channel_open = False
        self.channel_stable_frames = 0
        self.rescue_frames = 0
        self.secondary_phase = 0.0
        self.memory = TopologyMemory()
        self.prev_tip_x = KEY_START_X
        self.prev_obs_force = 0.0
        self.channel_window: deque[tuple[float, float, float, bool]] = deque(maxlen=10)
        self.final_insert_frames = 0
        mujoco.mj_forward(self.model, self.data)

    def _contact_wrench(self) -> SixAxisObservation:
        force = np.zeros(3)
        torque = np.zeros(3)
        key_pos = self.data.xpos[self.key_bid].copy()
        tmp = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == self.shaft_gid or c.geom2 == self.shaft_gid:
                mujoco.mj_contactForce(self.model, self.data, i, tmp)
                world_force = np.array(c.frame).reshape(3, 3).T @ tmp[:3]
                if c.geom2 == self.shaft_gid:
                    world_force *= -1.0
                arm = np.array(c.pos) - key_pos
                force += world_force
                torque += np.cross(arm, world_force)
        total = float(np.linalg.norm(force))
        tip = self._tip()
        return SixAxisObservation(
            err_x=float(WALL_FACE_X - tip[0]),
            err_y=float(tip[1] - self.domain.hole_y),
            fx=float(force[0]),
            fy=float(force[1]),
            fz=total,
            tx=float(torque[0]),
            ty=float(torque[1]),
            tz=float(torque[2]),
            progress=float(clip((tip[0] - (WALL_FACE_X - 0.08)) / 0.10, 0.0, 1.0)),
        )

    def _axis(self) -> np.ndarray:
        mat = self.data.xmat[self.key_bid].reshape(3, 3)
        axis = mat[:, 0].copy()
        norm = np.linalg.norm(axis)
        return axis / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])

    def _tip(self) -> np.ndarray:
        key_pos = self.data.xpos[self.key_bid].copy()
        return key_pos + self._axis() * KEY_LEN

    @staticmethod
    def _quat_yz(yaw: float, pitch: float) -> np.ndarray:
        cy = math.cos(0.5 * yaw)
        sy = math.sin(0.5 * yaw)
        cp = math.cos(0.5 * pitch)
        sp = math.sin(0.5 * pitch)
        return np.array([cy * cp, -sy * sp, cy * sp, sy * cp], dtype=float)

    def _classify_contact(self, obs: SixAxisObservation, tip: np.ndarray) -> tuple[str, bool]:
        return self.adapter.classify(obs, tip, self._axis())

    def _update_channel_window(self, obs: SixAxisObservation, tip: np.ndarray, raw_open: bool) -> bool:
        lateral_error = math.hypot(tip[1] - self.domain.hole_y, tip[2] - TOOL_Z)
        self.channel_window.append((lateral_error, obs.fz, float(tip[0]), raw_open))
        if len(self.channel_window) < 5:
            return raw_open
        errors = np.array([item[0] for item in self.channel_window], dtype=float)
        forces = np.array([item[1] for item in self.channel_window], dtype=float)
        xs = np.array([item[2] for item in self.channel_window], dtype=float)
        raw_votes = sum(1 for item in self.channel_window if item[3])
        mean_error = float(np.mean(errors))
        std_error = float(np.std(errors))
        mean_force = float(np.mean(forces))
        progress_span = float(xs[-1] - xs[0])
        statistical_open = (
            mean_error < self.domain.clearance * 0.78
            and std_error < self.domain.clearance * 0.18
            and mean_force < 230.0
            and raw_votes >= 5
            and progress_span > 0.0025
            and tip[0] > WALL_FACE_X - 0.020
        )
        return raw_open

    def _refine_contact_type(self, obs: SixAxisObservation, tip: np.ndarray, raw_type: str) -> str:
        if obs.fz <= 18.0:
            return "free"
        return raw_type

    def _apply_target(self) -> None:
        self.data.mocap_pos[0] = self.target
        self.data.mocap_quat[0] = self._quat_yz(self.yaw, self.pitch)
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

    def step(self) -> PhysRecord:
        if self.success or self.failed:
            return self._record("done", 0.0, 0.0)

        tip = self._tip()
        visual = self.visual.update(self.target[0], self.target[1])
        obs = self._contact_wrench()
        in_contact = obs.fz > 18.0
        raw_contact_type, raw_channel_open = self._classify_contact(obs, tip)
        self.channel_open = self._update_channel_window(obs, tip, raw_channel_open)
        self.contact_type = self._refine_contact_type(obs, tip, raw_contact_type)
        if self.contact_type in {"edge_touch", "wedging"}:
            self.channel_open = False
        phase = visual.phase
        contact_lock = 0.0

        axis = self._axis()
        axis_align = float(np.dot(axis, np.array([1.0, 0.0, 0.0])))
        near_axis_now = abs(tip[1] - self.domain.hole_y) < self.domain.clearance * 0.90 and abs(tip[2] - TOOL_Z) < self.domain.clearance * 0.90
        visual_y_err = self.target[1] - visual.estimated_hole_y
        y_cmd = -K_VIS * visual_y_err * visual.visual_confidence * 0.006
        z_cmd = -0.018 * (self.target[2] - TOOL_Z)
        axial_target = AXIAL_SPEED

        if self.strategy == "hard_push":
            if in_contact:
                phase = "hard push contact"
                axial_target = AXIAL_SPEED * 0.75
                y_cmd = 0.0
                z_cmd = 0.0
        elif self.strategy == "spiral_topo":
            lateral_error = math.hypot(tip[1] - self.domain.hole_y, tip[2] - TOOL_Z)
            est_hole_y = visual.estimated_hole_y
            tip_err_y = tip[1] - est_hole_y
            tip_err_z = tip[2] - TOOL_Z
            out = self.spiral.update(
                fz=obs.fz, fx=obs.fx, fy=obs.fy, tx=obs.tx, ty=obs.ty,
                err_y=tip_err_y,
                err_z=tip_err_z,
                progress=obs.progress,
                lateral_error=lateral_error,
                clearance=self.domain.clearance,
            )
            axial_target = out.axial_speed
            y_cmd = out.vy
            z_cmd = out.vz
            self.yaw += 0.14 * (out.yaw - self.yaw)
            self.pitch += 0.14 * (out.pitch - self.pitch)
            contact_lock = out.coupling
            phase = out.mode
            if out.forward_winding > 0.2 or out.coupling > 0.1:
                self.winding_seen = True
        elif in_contact:
            hint = self.topology.update(obs)
            self.winding_seen = self.winding_seen or hint.winding_triggered
            contact_lock = hint.contact_lock
            self.probe_phase += 0.35
            if self.contact_type in {"front", "side", "edge_jam", "contact", "edge_touch", "wedging"} and obs.fz > 45.0:
                self.rescue_frames += 1
            elif self.channel_open:
                self.rescue_frames = max(0, self.rescue_frames - 3)
            elif self.contact_type == "partial_insert":
                self.rescue_frames = max(0, self.rescue_frames - 2)
            else:
                self.rescue_frames = max(0, self.rescue_frames - 1)
            self.secondary_phase += 0.22 + 0.012 * min(self.rescue_frames, 40)
            probe = 0.00045 if not hint.winding_triggered else 0.00018
            y_goal = visual.estimated_hole_y
            z_goal = TOOL_Z
            yaw_target = clip(-0.28 * obs.err_y + 0.030 * math.sin(self.probe_phase), -0.09, 0.09)
            pitch_target = clip(-0.25 * (self.target[2] - TOOL_Z) + 0.020 * math.cos(self.probe_phase), -0.07, 0.07)
            if self.channel_open:
                yaw_target = 0.0
                pitch_target = 0.0
            self.yaw += 0.14 * (yaw_target - self.yaw)
            self.pitch += 0.14 * (pitch_target - self.pitch)
            # Before winding triggers, trace a small local contact orbit so real
            # wall forces generate a real six-axis phase. After triggering, the
            # same velocity state becomes a damped admittance release.
            desired_y = -0.010 * (self.target[1] - y_goal) - 0.0250 * obs.err_y + probe * math.cos(self.probe_phase)
            desired_z = -0.018 * (self.target[2] - z_goal) + 0.35 * probe * math.sin(self.probe_phase)
            memory_y, memory_z = self.memory.guide()
            desired_y += 0.45 * memory_y
            desired_z += 0.45 * memory_z
            if self.rescue_frames > 10 and not self.channel_open:
                spiral = min(0.0015, 0.00030 + 0.000030 * self.rescue_frames)
                if self.contact_type == "wedging":
                    spiral *= 0.65
                desired_y += spiral * math.cos(self.secondary_phase)
                desired_z += 0.70 * spiral * math.sin(self.secondary_phase)
            if self.channel_open or self.contact_type == "partial_insert":
                desired_y += -0.024 * obs.err_y
                desired_z += -0.034 * (self.target[2] - TOOL_Z)
                if self.contact_type == "partial_insert":
                    desired_y += 0.00018 * math.sin(self.secondary_phase)
                    desired_z += 0.00012 * math.cos(self.secondary_phase)
            elif self.contact_type == "wedging":
                desired_y += -0.020 * obs.err_y + 0.00028 * math.sin(self.secondary_phase)
                desired_z += -0.026 * (self.target[2] - TOOL_Z) + 0.00018 * math.cos(self.secondary_phase)
            if hint.winding_triggered:
                speed_limit = RELEASE_V_MAX * (0.45 + 0.75 * hint.severity)
                desired_y += hint.release_bias_y * 0.00055
                # Geometry safety: release must reduce the visible lateral error.
                desired_y += -0.0120 * obs.err_y
                if desired_y * obs.err_y > 0.0:
                    desired_y = -math.copysign(min(abs(desired_y), 0.0012), obs.err_y)
                desired_y = clip(desired_y, -speed_limit, speed_limit)
                desired_z = clip(desired_z, -speed_limit, speed_limit)
                if obs.fz < self.prev_force:
                    desired_y *= 0.72
                    desired_z *= 0.72
                target_push = hint.push_scale
                phase = "force/topology recovery"
            else:
                speed_limit = RELEASE_V_MAX * (0.45 if self.rescue_frames < 18 else 0.75)
                desired_y = clip(desired_y, -speed_limit, speed_limit)
                desired_z = clip(desired_z, -speed_limit, speed_limit)
                target_push = 0.55
                phase = "contact phase search"
            filtered_y = self.release_v_y + RELEASE_FILTER * (desired_y - self.release_v_y)
            filtered_z = self.release_v_z + RELEASE_FILTER * (desired_z - self.release_v_z)
            self.release_v_y += clip(filtered_y - self.release_v_y, -RELEASE_ACCEL_LIMIT, RELEASE_ACCEL_LIMIT)
            self.release_v_z += clip(filtered_z - self.release_v_z, -RELEASE_ACCEL_LIMIT, RELEASE_ACCEL_LIMIT)
            self.release_v_y = clip(self.release_v_y, -speed_limit, speed_limit)
            self.release_v_z = clip(self.release_v_z, -speed_limit, speed_limit)
            self.push_state += PUSH_FILTER * (target_push - self.push_state)
            aligned = abs(obs.err_y) < self.domain.clearance * 0.90 and abs(self.target[2] - TOOL_Z) < self.domain.clearance * 0.75
            near_final_insert = False
            if near_final_insert:
                self.final_insert_frames += 1
            else:
                self.final_insert_frames = max(0, self.final_insert_frames - 1)
            if self.final_insert_frames >= 4:
                axial_target = AXIAL_SPEED * 0.45
                phase = "final guided insertion"
            elif self.contact_type == "wedging":
                axial_target = -0.00075
                phase = "micro backoff search"
            elif self.contact_type == "edge_touch" and self.rescue_frames > 8:
                axial_target = -0.00035
                phase = "edge-touch micro search"
            elif near_axis_now and axis_align < 0.985 and self.rescue_frames < 70:
                axial_target = -0.00055
                phase = "adaptive attitude settle"
            elif self.channel_open and (self.winding_seen or self.rescue_frames > 35):
                axial_target = AXIAL_SPEED * 0.48
                phase = "channel insertion"
            elif self.contact_type == "pre_channel" and abs(obs.err_y) < self.domain.clearance * 1.25 and obs.fz < 260.0:
                axial_target = AXIAL_SPEED * 0.38
                phase = "pre-channel insertion"
            elif hint.winding_triggered and aligned and obs.fz < 280.0:
                axial_target = AXIAL_SPEED * max(0.62, self.push_state)
            elif self.rescue_frames > 70 and obs.fz < 260.0:
                axial_target = AXIAL_SPEED * 0.30
                phase = "secondary spiral search"
            elif self.contact_type == "front" and obs.fz > 70.0:
                axial_target = -0.00055
            else:
                axial_target = -0.00035 if obs.fz > 140.0 else AXIAL_SPEED * 0.22 * self.push_state
            y_cmd = self.release_v_y
            z_cmd = self.release_v_z
        else:
            self.release_v_y *= 0.80
            self.release_v_z *= 0.80
            self.push_state += PUSH_FILTER * (1.0 - self.push_state)
            self.yaw *= 0.86
            self.pitch *= 0.86
            if self.strategy == "topology" and tip[0] > WALL_FACE_X + 0.020:
                phase = "post-insertion settle"
                axial_target = AXIAL_SPEED * 0.55
                y_cmd = -0.045 * (tip[1] - self.domain.hole_y)
                z_cmd = -0.040 * (tip[2] - TOOL_Z)

        self.target[0] += axial_target
        if self.strategy == "topology" and self.channel_open:
            self.target[0] = max(self.target[0], WALL_FACE_X - 0.110)
        self.target[1] += y_cmd
        self.target[2] = clip(self.target[2] + z_cmd, TOOL_Z - 0.045, TOOL_Z + 0.045)
        self._apply_target()

        tip = self._tip()
        obs = self._contact_wrench()
        raw_contact_type, raw_channel_open = self._classify_contact(obs, tip)
        self.channel_open = self._update_channel_window(obs, tip, raw_channel_open)
        self.contact_type = self._refine_contact_type(obs, tip, raw_contact_type)
        attitude_settled = abs(self.yaw) < 0.018 and abs(self.pitch) < 0.018
        frame = self.adapter.frame(obs, tip, self._axis(), attitude_settled, self.channel_stable_frames)
        self.contact_type = self._refine_contact_type(obs, tip, frame.contact_type)
        self.channel_open = self.channel_open or frame.path_open
        if self.contact_type in {"edge_touch", "wedging"}:
            self.channel_open = False
        if (self.channel_open or frame.path_open) and frame.near_axis and frame.settled and obs.fz < 260.0:
            self.channel_stable_frames += 1
        else:
            self.channel_stable_frames = max(0, self.channel_stable_frames - 1)
        if self.strategy == "topology":
            self.memory.update(tip[0] - self.prev_tip_x, self.prev_obs_force - obs.fz, y_cmd, z_cmd, self.channel_open)
        self.prev_tip_x = float(tip[0])
        self.prev_obs_force = float(obs.fz)
        self.prev_force = obs.fz if in_contact else self.prev_force * 0.8
        frame = self.adapter.frame(obs, tip, self._axis(), attitude_settled, self.channel_stable_frames)
        if frame.success and (self.strategy != "topology" or self.winding_seen):
            self.success = True
            phase = "inserted"
        if self.strategy == "hard_push" and obs.fz > 260.0 and self.target[0] > WALL_FACE_X - 0.005:
            self.failed = True
            phase = "failed (jammed)"
        if self.strategy == "topology" and obs.fz > 520.0:
            self.failed = True
            phase = "failed (overload)"
        return self._record(phase, obs.fz, contact_lock)

    def _record(self, phase: str, fz: float, lock: float) -> PhysRecord:
        tip = self._tip()
        return PhysRecord(
            phase=phase, fz=fz, contact_lock=lock,
            tip_x=float(tip[0]), tip_y=float(tip[1]),
            est_y=float(self.visual.belief_y),
            success=self.success, failed=self.failed,
            contact_type=self.contact_type, channel_open=self.channel_open,
        )

    def render(self, renderer: mujoco.Renderer) -> np.ndarray:
        renderer.update_scene(self.data, camera="demo_cam")
        return renderer.render()
