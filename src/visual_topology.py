"""Visual topology estimator with belief/confidence temporal filtering."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .domain_randomization import DomainParams
from .topology_core import clip


@dataclass(frozen=True)
class VisualTopoHint:
    estimated_hole_y: float
    optical_lock: float
    visual_confidence: float
    observed_side: float
    phase: str


class VisualTopologyEstimator:
    def __init__(self, domain: DomainParams, strategy: str) -> None:
        self.domain = domain
        self.strategy = strategy
        self.rng = random.Random(domain.seed + 101)
        self.belief_y = domain.hole_y + self.rng.uniform(-0.065, 0.065)
        self.initial_bias = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.018, 0.028)
        self.residual_bias = self.initial_bias
        self.confidence = 0.20
        self.frames_seen = 0

    def update(self, tool_x: float, tool_y: float) -> VisualTopoHint:
        self.frames_seen += 1
        visibility = clip((tool_x - 0.03) / 0.22, 0.0, 1.0)
        close_view = clip((tool_x - 0.30) / 0.20, 0.0, 1.0)
        self.confidence = clip(
            self.confidence + 0.018 + 0.030 * visibility + 0.018 * close_view, 0.0, 0.94,
        )
        correction_rate = 0.08 + 0.24 * self.confidence + 0.10 * close_view
        noise = self.rng.uniform(-0.010, 0.010) * (1.0 - self.confidence)

        refinement = clip(0.72 * self.confidence + 0.55 * close_view, 0.0, 1.0)
        residual_scale = 0.35 + 0.65 * (1.0 - refinement) ** 2
        self.residual_bias = self.initial_bias * residual_scale
        target_y = self.domain.hole_y + self.residual_bias
        self.belief_y += correction_rate * (target_y - self.belief_y) + noise
        if self.confidence < 0.35:
            phase = "visual search"
        elif self.confidence < 0.70:
            phase = "visual acquire"
        elif tool_x < 0.545 - 0.16:
            phase = "visual approach"
        else:
            phase = "force handoff"
        err = tool_y - self.belief_y
        optical_lock = clip(1.0 - abs(err) / 0.14, 0.0, 1.0) * self.confidence
        return VisualTopoHint(
            estimated_hole_y=self.belief_y,
            optical_lock=optical_lock,
            visual_confidence=self.confidence,
            observed_side=-1.0 if err > 0.0 else 1.0,
            phase=phase,
        )
