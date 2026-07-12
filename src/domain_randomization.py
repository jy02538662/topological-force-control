"""Domain randomization parameters for the key-insertion episodes."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class DomainParams:
    seed: int
    initial_y: float
    hole_y: float
    clearance: float
    risk_start: float
    risk_end: float
    contact_gain: float
    lateral_slip: float
    release_gain: float
    sensor_noise: float
    key_half_width: float
    lock_color: tuple[float, float, float]


def sample_domain(seed: int) -> DomainParams:
    """Sample one reproducible insertion scene from bounded physical variation."""
    rng = random.Random(seed)
    return DomainParams(
        seed=seed,
        initial_y=rng.uniform(-0.120, -0.075),
        hole_y=rng.uniform(-0.012, 0.012),
        clearance=rng.uniform(0.020, 0.025),
        risk_start=rng.uniform(0.30, 0.37),
        risk_end=rng.uniform(0.66, 0.74),
        contact_gain=rng.uniform(175.0, 230.0),
        lateral_slip=rng.uniform(0.004, 0.006),
        release_gain=rng.uniform(0.018, 0.026),
        sensor_noise=rng.uniform(0.15, 0.55),
        key_half_width=rng.uniform(0.016, 0.023),
        lock_color=(rng.uniform(0.55, 0.80), rng.uniform(0.55, 0.68), rng.uniform(0.48, 0.58)),
    )


def sample_industrial_domain(seed: int) -> DomainParams:
    """Harder industrial stress-test distribution.

    This keeps high-quality visual localization but makes the physical fit
    less forgiving: tighter clearance, higher contact gain, more slip/noise,
    and broader hole variation. It is meant for credibility/stress testing,
    not for the polished demo video.
    """
    rng = random.Random(seed + 10_000)
    return DomainParams(
        seed=seed,
        initial_y=rng.uniform(-0.125, -0.070),
        hole_y=rng.uniform(-0.016, 0.016),
        clearance=rng.uniform(0.0195, 0.0245),
        risk_start=rng.uniform(0.28, 0.36),
        risk_end=rng.uniform(0.64, 0.75),
        contact_gain=rng.uniform(195.0, 260.0),
        lateral_slip=rng.uniform(0.0035, 0.0070),
        release_gain=rng.uniform(0.015, 0.029),
        sensor_noise=rng.uniform(0.25, 0.70),
        key_half_width=rng.uniform(0.018, 0.025),
        lock_color=(rng.uniform(0.50, 0.75), rng.uniform(0.50, 0.65), rng.uniform(0.45, 0.56)),
    )
