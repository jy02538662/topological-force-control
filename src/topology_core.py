"""Generic dual-topology contact reflex.

Task-agnostic core for many manipulation scenes:
forward topology tracks task opening, reverse topology tracks contact winding,
and numeric improvement decides whether to keep or rotate the release action.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TAU = 2.0 * math.pi


def clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class SixAxisObservation:
    err_x: float
    err_y: float
    fx: float
    fy: float
    fz: float
    tx: float
    ty: float
    tz: float
    progress: float


@dataclass(frozen=True)
class TopologyHint:
    contact_lock: float
    push_scale: float
    release_bias_x: float
    release_bias_y: float
    turns_x: float
    turns_y: float
    phase_x: float = 0.0
    phase_y: float = 0.0
    winding_x: int = 0
    winding_y: int = 0
    severity: float = 0.0
    winding_triggered: bool = False
    forward_score: float = 0.0
    reverse_lock: float = 0.0
    improvement_score: float = 0.0
    release_speed_limit: float = 0.0
    keep_release_direction: bool = False
    mode: str = "free"


class DualTopologyState3D:
    """Reusable reflex: forward path opening + reverse contact winding."""

    def __init__(self, winding_threshold: float = 0.25, contact_threshold: float = 18.0) -> None:
        self.winding_threshold = winding_threshold
        self.contact_threshold = contact_threshold
        self.contact_turns_x = 0.0
        self.contact_turns_y = 0.0
        self.prev_phase_x = 0.0
        self.prev_phase_y = 0.0
        self.phase_initialized = False
        self.prev_progress = 0.0
        self.prev_error = 0.0
        self.prev_force = 0.0
        self.metric_initialized = False
        self.forward_score = 0.0
        self.improvement_score = 0.5
        self.severity = 0.0
        self.lock_dwell = 0.0
        self.release_speed_limit = 0.0

    @staticmethod
    def _wrap_delta(delta: float) -> float:
        while delta > math.pi:
            delta -= TAU
        while delta < -math.pi:
            delta += TAU
        return delta

    @staticmethod
    def _hard_winding(turns: float, threshold: float) -> int:
        if turns >= threshold:
            return 1
        if turns <= -threshold:
            return -1
        return 0

    @staticmethod
    def _unit_release(phase: float, winding: int) -> float:
        release = -math.sin(phase)
        if abs(release) < 0.15 and winding != 0:
            release = -float(winding)
        return clip(release, -1.0, 1.0)

    def _metric_deltas(self, obs: SixAxisObservation) -> tuple[float, float, float]:
        error = math.hypot(obs.err_x, obs.err_y)
        force = abs(obs.fz)
        if not self.metric_initialized:
            self.prev_progress = obs.progress
            self.prev_error = error
            self.prev_force = force
            self.metric_initialized = True
            return 0.0, 0.0, 0.0
        d_progress = obs.progress - self.prev_progress
        d_error = self.prev_error - error
        d_force = self.prev_force - force
        self.prev_progress = obs.progress
        self.prev_error = error
        self.prev_force = force
        return d_progress, d_error, d_force

    def _free_hint(self) -> TopologyHint:
        self.phase_initialized = False
        self.contact_turns_x = 0.0
        self.contact_turns_y = 0.0
        self.lock_dwell = clip(self.lock_dwell - 0.08, 0.0, 1.0)
        self.severity = clip(0.82 * self.severity, 0.0, 1.0)
        self.release_speed_limit = clip(0.75 * self.release_speed_limit, 0.0, 1.0)
        return TopologyHint(
            contact_lock=0.0,
            push_scale=clip(0.78 + 0.22 * self.forward_score, 0.35, 1.0),
            release_bias_x=0.0,
            release_bias_y=0.0,
            turns_x=0.0,
            turns_y=0.0,
            phase_x=self.prev_phase_x,
            phase_y=self.prev_phase_y,
            severity=self.severity,
            forward_score=self.forward_score,
            reverse_lock=0.0,
            improvement_score=self.improvement_score,
            release_speed_limit=self.release_speed_limit,
            keep_release_direction=True,
            mode="free",
        )

    def update(self, obs: SixAxisObservation) -> TopologyHint:
        d_progress, d_error, d_force = self._metric_deltas(obs)
        progress_gain = clip(d_progress * 18.0, -1.0, 1.0)
        error_gain = clip(d_error * 22.0, -1.0, 1.0)
        force_gain = clip(d_force / max(40.0, self.contact_threshold), -1.0, 1.0)
        raw_improve = clip(0.45 * progress_gain + 0.35 * error_gain + 0.20 * force_gain, -1.0, 1.0)
        self.improvement_score = clip(0.78 * self.improvement_score + 0.22 * (0.5 + 0.5 * raw_improve), 0.0, 1.0)
        forward_target = clip(0.55 * max(progress_gain, 0.0) + 0.30 * max(error_gain, 0.0) + 0.15 * max(force_gain, 0.0), 0.0, 1.0)
        self.forward_score = clip(0.82 * self.forward_score + 0.18 * forward_target, 0.0, 1.0)

        plane_x = math.hypot(obs.fx, obs.ty)
        plane_y = math.hypot(obs.fy, obs.tx)
        torque = math.sqrt(obs.tx * obs.tx + obs.ty * obs.ty + obs.tz * obs.tz)
        in_contact = max(plane_x, plane_y, abs(obs.fz), torque) > self.contact_threshold
        if not in_contact:
            return self._free_hint()

        phase_x = self.prev_phase_x if plane_x < 1e-6 else math.atan2(-obs.ty, obs.fx)
        phase_y = self.prev_phase_y if plane_y < 1e-6 else math.atan2(obs.tx, obs.fy)
        if not self.phase_initialized:
            delta_x = 0.0
            delta_y = 0.0
            self.phase_initialized = True
        else:
            delta_x = self._wrap_delta(phase_x - self.prev_phase_x)
            delta_y = self._wrap_delta(phase_y - self.prev_phase_y)
        self.contact_turns_x += delta_x / TAU
        self.contact_turns_y += delta_y / TAU
        self.prev_phase_x = phase_x
        self.prev_phase_y = phase_y

        winding_x = self._hard_winding(self.contact_turns_x, self.winding_threshold)
        winding_y = self._hard_winding(self.contact_turns_y, self.winding_threshold)
        winding_triggered = winding_x != 0 or winding_y != 0
        if winding_triggered:
            self.lock_dwell = clip(self.lock_dwell + 0.055, 0.0, 1.0)
        else:
            self.lock_dwell = clip(self.lock_dwell - 0.025, 0.0, 1.0)

        phase_speed = math.hypot(delta_x, delta_y) / math.pi
        stalled = 1.0 - self.forward_score
        not_improving = 1.0 - self.improvement_score
        target_severity = clip(0.48 * clip(phase_speed * 1.35, 0.0, 1.0) + 0.27 * self.lock_dwell + 0.25 * stalled * not_improving, 0.0, 1.0)
        if winding_triggered or target_severity > 0.35:
            self.severity = clip(0.76 * self.severity + 0.24 * target_severity, 0.0, 1.0)
        else:
            self.severity = clip(0.88 * self.severity, 0.0, 1.0)

        reverse_lock = clip(self.severity * (0.55 + 0.45 * float(winding_triggered)) * (0.65 + 0.35 * stalled), 0.0, 1.0)
        self.release_speed_limit = clip(0.72 * self.release_speed_limit + 0.28 * (0.18 + 0.82 * reverse_lock), 0.0, 1.0)
        keep_release = self.improvement_score >= 0.48 or d_force > 0.0 or d_error > 0.0
        push_scale = clip(1.0 + 0.18 * self.forward_score - 0.72 * reverse_lock - (0.18 if self.improvement_score < 0.42 else 0.0), 0.25, 1.0)

        return TopologyHint(
            contact_lock=reverse_lock,
            push_scale=push_scale,
            release_bias_x=self._unit_release(phase_x, winding_x),
            release_bias_y=self._unit_release(phase_y, winding_y),
            turns_x=self.contact_turns_x,
            turns_y=self.contact_turns_y,
            phase_x=phase_x,
            phase_y=phase_y,
            winding_x=winding_x,
            winding_y=winding_y,
            severity=self.severity,
            winding_triggered=winding_triggered,
            forward_score=self.forward_score,
            reverse_lock=reverse_lock,
            improvement_score=self.improvement_score,
            release_speed_limit=self.release_speed_limit,
            keep_release_direction=keep_release,
            mode="reverse_reflex" if reverse_lock > 0.20 else "forward_probe",
        )
