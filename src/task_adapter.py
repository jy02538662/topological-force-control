"""Task adapters that translate a scene into generic topology signals."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .domain_randomization import DomainParams
from .mujoco_physics import TOOL_Z, WALL_FACE_X, WALL_THICK
from .topology_core import SixAxisObservation


@dataclass(frozen=True)
class TaskFrame:
    task_axis: np.ndarray
    axis_alignment: float
    lateral_error: float
    near_axis: bool
    path_open: bool
    contact_type: str
    settled: bool
    success: bool


class KeyInsertAdapter:
    """Key-in-hole adapter for the generic topology reflex interface."""

    def __init__(self, domain: DomainParams) -> None:
        self.domain = domain

    def classify(self, obs: SixAxisObservation, tip: np.ndarray, axis: np.ndarray) -> tuple[str, bool]:
        frame = self.frame(obs, tip, axis, attitude_settled=True, stable_frames=0)
        return frame.contact_type, frame.path_open

    def frame(
        self,
        obs: SixAxisObservation,
        tip: np.ndarray,
        axis: np.ndarray,
        attitude_settled: bool,
        stable_frames: int,
    ) -> TaskFrame:
        task_axis = np.array([1.0, 0.0, 0.0], dtype=float)
        axis_alignment = float(np.dot(axis, task_axis))
        err_y = tip[1] - self.domain.hole_y
        err_z = tip[2] - TOOL_Z
        lateral_error = math.hypot(err_y, err_z)
        near_axis = lateral_error < self.domain.clearance * 1.05
        stable_near_axis = lateral_error < self.domain.clearance * 0.78
        pre_channel = lateral_error < self.domain.clearance * 1.45 and tip[0] > WALL_FACE_X - WALL_THICK * 2.2
        progressing = tip[0] > WALL_FACE_X - WALL_THICK * 1.25
        path_open = obs.fz > 12.0 and near_axis and progressing and obs.fz < 360.0
        front_blocked = abs(obs.fx) > 18.0 and tip[0] < WALL_FACE_X - WALL_THICK * 0.65

        if obs.fz <= 18.0:
            contact_type = "free"
        elif path_open:
            contact_type = "channel"
        elif pre_channel:
            contact_type = "pre_channel"
        elif front_blocked and not near_axis:
            contact_type = "front"
        elif abs(obs.fy) > max(8.0, abs(obs.fx) * 0.35):
            contact_type = "side"
        elif obs.fz > 110.0 and abs(obs.tx) + abs(obs.ty) > 4.0:
            contact_type = "edge_jam"
        else:
            contact_type = "contact"

        success = (
            tip[0] > WALL_FACE_X + 0.045
            and stable_near_axis
            and attitude_settled
            and axis_alignment > 0.995
            and (stable_frames >= 6 or tip[0] > WALL_FACE_X + 0.100)
        )
        return TaskFrame(
            task_axis=task_axis,
            axis_alignment=axis_alignment,
            lateral_error=lateral_error,
            near_axis=near_axis,
            path_open=path_open,
            contact_type=contact_type,
            settled=attitude_settled and axis_alignment > 0.995,
            success=success,
        )
