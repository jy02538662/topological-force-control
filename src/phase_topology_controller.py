"""Shared-topology controller.

Vision topology and mechanical topology share one topology state.
They do not produce two competing vector fields.

Pipeline:
1. Vision writes global homotopy/funnel data into SharedTopologyState.
2. Force/contact writes local energy, gradient, barrier data into the same state.
3. A single TopologyFlow reads the shared state and outputs one motion flow.

Flow structure:
    g = visual global direction
    l = local contact correction direction
    l_perp = l - (l·g)g
    v = w_g g + w_l l_perp + probe

Thus local mechanics can bend the route but cannot overturn the global topology.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TAU = 2.0 * math.pi


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _unit(y: float, z: float) -> tuple[float, float, float]:
    n = math.hypot(y, z)
    if n < 1e-9:
        return 0.0, 0.0, 0.0
    return y / n, z / n, n


def _phase_gap(ay: float, az: float, by: float, bz: float) -> float:
    au_y, au_z, an = _unit(ay, az)
    bu_y, bu_z, bn = _unit(by, bz)
    if an < 1e-9 or bn < 1e-9:
        return 0.0
    dot = _clip(au_y * bu_y + au_z * bu_z, -1.0, 1.0)
    return math.acos(dot) / math.pi


@dataclass
class SharedTopologyState:
    global_y: float = 0.0
    global_z: float = 0.0
    global_confidence: float = 0.0
    local_grad_y: float = 0.0
    local_grad_z: float = 0.0
    local_grad_yaw: float = 0.0
    local_grad_pitch: float = 0.0
    local_energy: float = 0.0
    local_confidence: float = 0.0
    barrier_score: float = 0.0
    path_open_score: float = 0.0
    channel_likelihood: float = 0.0
    wedge_score: float = 0.0
    edge_score: float = 0.0
    memory_y: float = 0.0
    memory_z: float = 0.0
    memory_yaw: float = 0.0
    memory_pitch: float = 0.0
    memory_confidence: float = 0.0
    mechanical_route_y: float = 0.0
    mechanical_route_z: float = 0.0
    global_yaw: float = 0.0
    global_pitch: float = 0.0
    local_yaw: float = 0.0
    local_pitch: float = 0.0
    attitude_confidence: float = 0.0
    axial_permission: float = 1.0
    chart_scale: float = 1.0
    chart_validity: float = 1.0
    alignment_stall: float = 0.0
    insertion_stall: float = 0.0
    attitude_stall: float = 0.0
    homotopy_conflict: float = 0.0
    pde_unstable: float = 0.0
    mechanical_route_conflict: float = 0.0
    contact_pose_conflict: float = 0.0
    visual_conflict: float = 0.0
    pde_trust: float = 1.0
    mechanical_route_trust: float = 1.0
    attitude_trust: float = 1.0
    pde_cooldown: float = 0.0
    mechanical_cooldown: float = 0.0
    attitude_cooldown: float = 0.0
    terminal_centering: float = 0.0
    attitude_spiral_strength: float = 0.0
    attitude_spiral_phase: float = 0.0
    visual_alignment_phase: float = 0.0
    contact_edge_phase: float = 0.0
    attitude_alignment_phase: float = 0.0
    shared_alignment_phase: float = 0.0
    shared_release_phase: float = 0.0
    shared_insertion_phase: float = 0.0
    mechanical_recenter: float = 0.0
    pde_false_confidence: float = 0.0
    contact_pause: float = 0.0
    contact_tightness: float = 0.0
    hole_tightness: float = 0.0
    dual_tightness: float = 0.0
    release_gate: float = 0.0
    recapture_gate: float = 0.0
    phase_diff: float = 0.0
    pde_phase_diff: float = 0.0
    phase_diff_velocity: float = 0.0
    phase_diff_accel: float = 0.0
    phase_convergence: float = 0.0
    phase_divergence: float = 0.0
    conflict_momentum: float = 0.0
    phase_conflict_trend: float = 0.0
    phase_conflict_energy: float = 0.0
    release_recapture: float = 0.0
    micro_retreat: float = 0.0
    recapture_settle: float = 0.0
    slow_reentry: float = 0.0
    local_phase_gate: float = 1.0
    phase_lock_confidence: float = 0.0
    homotopy_class_sign: float = 1.0
    spatial_coherence: float = 1.0
    path_integral_phase: float = 0.0
    temporal_coherence: float = 1.0
    phase_coherence: float = 1.0
    active_strategy: int = 0
    strategy_frames: int = 0
    pde_override: float = 0.0
    visual_boost: float = 0.0
    reentry_angle: float = 0.0
    topo_tightness: float = 0.0
    topo_rotation_y: float = 0.0
    topo_rotation_z: float = 0.0
    collision_force: float = 0.0
    collision_dir_y: float = 0.0
    collision_dir_z: float = 0.0
    friction_amplitude: float = 0.0
    axial_impulse: float = 0.0
    supervisor_alert: float = 0.0
    phase: float = 0.0


@dataclass
class PhaseOutput:
    axial_speed: float
    vy: float
    vz: float
    yaw: float
    pitch: float
    forward_winding: float
    reverse_winding: float
    tightness: float
    action_phase: float
    contact_phase: float
    coupling: float
    mode: str


class TopologySupervisor:
    """Discrete consistency manager for the continuous topology manifold."""

    def __init__(self) -> None:
        self.stall_frames = 0
        self.prev_progress = 0.0
        self.prev_energy = 0.0
        self.prev_phase_diff = 0.0
        self.prev_phase_error = 0.0
        self.prev_phase_velocity = 0.0
        self.prev_alignment = 0.0
        self.conflict_momentum = 0.0
        self.unlock_stuck_frames = 0
        self.phase_converge_frames = 0
        self.phase_diverge_frames = 0
        self.retreat_frames = 0
        self.retreat_cooldown = 0
        self.prev_micro_retreat = 0.0
        self.path_integral_accum = 0.0
        self.prev_vy_dir = 0.0
        self.prev_vz_dir = 0.0
        self.spatial_coherence_ema = 1.0
        self.release_phase_conflict_threshold = 0.46
        self.release_energy_threshold = 620.0
        self.release_pause_threshold = 0.38
        self.release_pause_energy_threshold = 560.0
        self.release_homotopy_threshold = 0.48
        self.micro_retreat_frames = 3
        self.micro_retreat_cooldown = 48
        self.local_phase_release_gain = 0.60
        self.local_phase_gate_min = 0.40

    def update(self, state: SharedTopologyState, progress: float, energy: float, lateral_error: float, in_contact: bool) -> None:
        high_energy = energy > 220.0
        path_not_open = progress < 0.82
        energy_not_relaxing = energy > self.prev_energy - 20.0

        if in_contact and high_energy and path_not_open and energy_not_relaxing:
            self.stall_frames += 1
        elif progress > 0.88 or energy < self.prev_energy - 55.0:
            self.stall_frames = max(0, self.stall_frames - 4)
        else:
            self.stall_frames = max(0, self.stall_frames - 1)

        stall = _clip((self.stall_frames - 8) / 28.0, 0.0, 1.0)
        visual_need = _clip(math.hypot(state.global_y, state.global_z), 0.0, 1.0)
        route_norm = math.hypot(state.mechanical_route_y, state.mechanical_route_z)
        if route_norm > 1e-6:
            gy, gz, _ = _unit(state.global_y, state.global_z)
            my, mz, _ = _unit(state.mechanical_route_y, state.mechanical_route_z)
            conflict = _clip(-(gy * my + gz * mz), 0.0, 1.0) * state.barrier_score
        else:
            conflict = 0.0

        phase_diff = _phase_gap(state.global_y, state.global_z, state.mechanical_route_y, state.mechanical_route_z)
        pde_phase_diff = _phase_gap(state.global_y, state.global_z, -state.local_grad_y, -state.local_grad_z)
        phase_error = max(phase_diff * _clip(route_norm, 0.0, 1.0), pde_phase_diff * state.local_confidence)
        state.phase_diff = 0.80 * state.phase_diff + 0.20 * phase_diff
        state.pde_phase_diff = 0.80 * state.pde_phase_diff + 0.20 * pde_phase_diff

        phase_velocity = phase_error - self.prev_phase_error
        phase_accel = phase_velocity - self.prev_phase_velocity
        state.phase_diff_velocity = 0.82 * state.phase_diff_velocity + 0.18 * phase_velocity
        state.phase_diff_accel = 0.82 * state.phase_diff_accel + 0.18 * phase_accel
        state.phase_conflict_trend = 0.82 * state.phase_conflict_trend + 0.18 * phase_velocity
        self.prev_phase_error = phase_error
        self.prev_phase_velocity = phase_velocity
        self.prev_phase_diff = phase_error

        state.alignment_stall = stall * visual_need
        state.insertion_stall = stall * (1.0 - 0.65 * visual_need)
        state.attitude_stall = stall * state.attitude_confidence * state.barrier_score
        state.mechanical_route_conflict = conflict
        edge_evidence = _clip(0.50 * state.barrier_score + 0.35 * state.local_confidence + 0.35 * conflict, 0.0, 1.0) * stall
        visual_phase = _clip(1.0 - 0.78 * visual_need, 0.0, 1.0)
        attitude_phase = _clip(1.0 - state.attitude_confidence * state.barrier_score, 0.0, 1.0)
        state.visual_alignment_phase = 0.82 * state.visual_alignment_phase + 0.18 * visual_phase
        state.contact_edge_phase = 0.82 * state.contact_edge_phase + 0.18 * edge_evidence
        state.attitude_alignment_phase = 0.82 * state.attitude_alignment_phase + 0.18 * attitude_phase
        shared_align = state.visual_alignment_phase * state.attitude_alignment_phase * (1.0 - 0.75 * state.contact_edge_phase)
        release_phase = _clip(
            state.contact_edge_phase * (1.0 - state.attitude_alignment_phase + 0.35 * state.mechanical_route_conflict) * max(stall, 0.25),
            0.0,
            1.0,
        )
        insertion_phase = _clip(progress * shared_align * (1.0 - 0.45 * release_phase), 0.0, 1.0)
        state.shared_alignment_phase = 0.85 * state.shared_alignment_phase + 0.15 * shared_align
        state.shared_release_phase = 0.84 * state.shared_release_phase + 0.16 * release_phase
        state.shared_insertion_phase = 0.88 * state.shared_insertion_phase + 0.12 * insertion_phase
        progress_gain = progress - self.prev_progress
        recovering = progress_gain > 0.0012 or energy < self.prev_energy - 60.0 or progress > 0.82

        phase_diverging = (
            phase_error > 0.42
            and state.phase_diff_velocity > 0.003
            and state.phase_diff_accel > -0.002
        )
        phase_converging = (
            phase_error < 0.58
            and state.phase_diff_velocity < -0.002
            and state.phase_diff_accel < 0.004
        )
        if in_contact and phase_diverging and not recovering:
            self.phase_diverge_frames += 1
        else:
            self.phase_diverge_frames = max(0, self.phase_diverge_frames - 1)
        if in_contact and phase_converging:
            self.phase_converge_frames += 1
        else:
            self.phase_converge_frames = max(0, self.phase_converge_frames - 1)
        state.phase_divergence = _clip(self.phase_diverge_frames / 12.0, 0.0, 1.0)
        state.phase_convergence = _clip(self.phase_converge_frames / 10.0, 0.0, 1.0)

        # === Two-level phase coherence criterion ===
        # Level 1: Symbolic homotopy class (spatial coherence)
        # Are visual, PDE, and mechanical directions in the same homotopy class?
        gy2, gz2, gn2 = _unit(state.global_y, state.global_z)
        py2, pz2, pn2 = _unit(-state.local_grad_y, -state.local_grad_z)
        ry2, rz2, rn2 = _unit(state.mechanical_route_y, state.mechanical_route_z)
        dot_vp = gy2 * py2 + gz2 * pz2 if (gn2 > 1e-9 and pn2 > 1e-9) else 1.0
        dot_vr = gy2 * ry2 + gz2 * rz2 if (gn2 > 1e-9 and rn2 > 1e-9) else 1.0
        dot_pr = py2 * ry2 + pz2 * rz2 if (pn2 > 1e-9 and rn2 > 1e-9) else 1.0
        sign_vp = 1.0 if dot_vp >= 0.0 else -1.0
        sign_vr = 1.0 if dot_vr >= 0.0 else -1.0
        sign_pr = 1.0 if dot_pr >= 0.0 else -1.0
        homotopy_sign = sign_vp * sign_vr * sign_pr
        state.homotopy_class_sign = 0.85 * state.homotopy_class_sign + 0.15 * homotopy_sign
        min_dot = min(dot_vp, dot_vr, dot_pr) if in_contact else 1.0
        spatial_raw = _clip(0.5 * (1.0 + min_dot), 0.0, 1.0)
        conf_weight = _clip(
            0.35 * state.local_confidence + 0.35 * state.barrier_score + 0.30 * _clip(route_norm, 0.0, 1.0),
            0.0, 1.0,
        )
        spatial_target = 1.0 - (1.0 - spatial_raw) * conf_weight
        self.spatial_coherence_ema = 0.88 * self.spatial_coherence_ema + 0.12 * spatial_target
        state.spatial_coherence = self.spatial_coherence_ema

        # Level 2: Path integral phase (temporal coherence)
        # Accumulate instantaneous angular change along the actual motion path
        vy_now = state.global_y
        vz_now = state.global_z
        vy_u, vz_u, vn = _unit(vy_now, vz_now)
        pvy_u, pvz_u, pvn = _unit(self.prev_vy_dir, self.prev_vz_dir)
        if vn > 1e-9 and pvn > 1e-9 and in_contact:
            cross = pvy_u * vz_u - pvz_u * vy_u
            dot_path = _clip(pvy_u * vy_u + pvz_u * vz_u, -1.0, 1.0)
            d_angle = math.atan2(cross, dot_path)
            self.path_integral_accum += d_angle
        self.prev_vy_dir = vy_now
        self.prev_vz_dir = vz_now
        winding_number = abs(self.path_integral_accum) / TAU
        temporal_raw = _clip(1.0 - winding_number * 0.5, 0.0, 1.0)
        if recovering and progress > 0.5:
            self.path_integral_accum *= 0.92
        state.path_integral_phase = self.path_integral_accum
        state.temporal_coherence = 0.90 * state.temporal_coherence + 0.10 * temporal_raw

        # Combined: both must be high for full coherence
        state.phase_coherence = state.spatial_coherence * state.temporal_coherence

        mechanical_recenter_fault = (
            in_contact
            and conflict > 0.30
            and state.local_confidence > 0.70
            and state.shared_release_phase < 0.24
            and stall > 0.08
            and not recovering
        )
        pde_false_fault = (
            in_contact
            and state.local_confidence > 0.82
            and state.chart_validity > 0.72
            and state.barrier_score > 0.55
            and (stall > 0.16 or state.shared_alignment_phase < 0.18 or conflict > 0.30)
            and not recovering
        )
        state.mechanical_recenter = _clip(
            0.88 * state.mechanical_recenter + (0.18 if mechanical_recenter_fault else -0.085 if recovering else -0.025), 0.0, 1.0
        )
        state.pde_false_confidence = _clip(
            0.88 * state.pde_false_confidence + (0.16 if pde_false_fault else -0.080 if recovering else -0.020), 0.0, 1.0
        )
        pause_fault = (
            in_contact
            and energy > 520.0
            and not recovering
            and (conflict > 0.42 or state.pde_unstable > 0.48 or state.contact_edge_phase > 0.55 or state.contact_pose_conflict > 0.45)
        )
        state.contact_pause = _clip(0.82 * state.contact_pause + (0.08 if pause_fault else -0.18 if recovering else -0.055), 0.0, 1.0)
        state.contact_pose_conflict = stall * state.attitude_confidence * state.barrier_score * (1.0 - 0.45 * visual_need)
        state.visual_conflict = 0.0
        state.pde_unstable = stall * state.local_confidence * state.chart_validity * state.barrier_score
        force_hint = _clip(energy / 650.0, 0.0, 1.0)
        contact_tightness = _clip(
            0.30 * force_hint
            + 0.28 * state.contact_edge_phase
            + 0.20 * state.shared_release_phase
            + 0.14 * state.contact_pause
            + 0.08 * state.attitude_spiral_strength,
            0.0,
            1.0,
        )
        hole_tightness = _clip(
            0.28 * state.homotopy_conflict
            + 0.24 * state.pde_unstable
            + 0.20 * state.mechanical_route_conflict
            + 0.18 * (1.0 - state.shared_alignment_phase)
            + 0.10 * state.pde_false_confidence,
            0.0,
            1.0,
        )
        target_tightness = max(contact_tightness, hole_tightness) if in_contact else 0.0
        state.contact_tightness = 0.84 * state.contact_tightness + 0.16 * contact_tightness
        state.hole_tightness = 0.84 * state.hole_tightness + 0.16 * hole_tightness
        state.dual_tightness = 0.86 * state.dual_tightness + 0.14 * target_tightness
        release_target = _clip(state.contact_tightness * (0.55 + 0.45 * force_hint) * (1.0 - 0.45 * state.shared_insertion_phase), 0.0, 1.0)
        recapture_target = _clip(
            (state.shared_release_phase + state.contact_pause + 0.55 * state.release_gate)
            * (1.0 - 0.70 * state.contact_tightness)
            * (0.35 + 0.65 * visual_need)
            * (1.0 - 0.55 * state.hole_tightness),
            0.0,
            1.0,
        )
        state.release_gate = 0.82 * state.release_gate + 0.18 * release_target
        state.recapture_gate = 0.78 * state.recapture_gate + 0.22 * recapture_target
        phase_conflict_target = _clip(
            max(state.phase_diff, state.pde_phase_diff)
            * (0.35 + 0.65 * stall)
            * (0.35 + 0.65 * force_hint)
            * (0.55 + 0.45 * state.local_confidence)
            * (1.0 if state.phase_conflict_trend > -0.015 else 0.55),
            0.0,
            1.0,
        ) if in_contact else 0.0
        state.phase_conflict_energy = 0.86 * state.phase_conflict_energy + 0.14 * phase_conflict_target
        release_recapture_fault = (
            in_contact
            and not recovering
            and progress < 0.82
            and (
                (
                    state.phase_conflict_energy > self.release_phase_conflict_threshold
                    and energy > self.release_energy_threshold
                    and (state.contact_pause > 0.35 or state.homotopy_conflict > self.release_homotopy_threshold)
                )
                or (state.contact_pause > self.release_pause_threshold and energy > self.release_pause_energy_threshold)
            )
        )
        state.release_recapture = _clip(
            0.86 * state.release_recapture + (0.14 if release_recapture_fault else -0.16 if recovering else -0.045),
            0.0,
            1.0,
        )
        if (
            release_recapture_fault
            and self.retreat_cooldown <= 0
            and self.retreat_frames <= 0
        ):
            self.retreat_frames = self.micro_retreat_frames
            self.retreat_cooldown = self.micro_retreat_cooldown
        if self.retreat_frames > 0:
            self.retreat_frames -= 1
            state.micro_retreat = 1.0
        else:
            state.micro_retreat = 0.0
        self.retreat_cooldown = max(0, self.retreat_cooldown - 1)
        micro_retreat_just_ended = self.prev_micro_retreat > 0.5 and state.micro_retreat < 0.5
        recapture_settle_fault = (
            in_contact
            and state.release_recapture > 0.35
            and state.phase_convergence > 0.45
            and (
                micro_retreat_just_ended
                or state.contact_pause > 0.30
                or energy < self.prev_energy + 10.0
            )
        )
        phase_lock_target = (
            state.phase_convergence
            * (1.0 - 0.65 * state.phase_divergence)
            * _clip(1.0 - visual_need, 0.0, 1.0)
            * _clip(1.0 - state.contact_tightness, 0.0, 1.0)
        )
        state.phase_lock_confidence = 0.86 * state.phase_lock_confidence + 0.14 * phase_lock_target
        slow_reentry_fault = (
            in_contact
            and state.recapture_settle > 0.35
            and state.phase_lock_confidence > 0.38
            and state.phase_divergence < 0.25
        )
        state.recapture_settle = _clip(
            0.86 * state.recapture_settle + (0.12 if recapture_settle_fault else -0.10 if recovering else -0.035),
            0.0,
            1.0,
        )
        state.slow_reentry = _clip(
            0.88 * state.slow_reentry + (0.12 if slow_reentry_fault else -0.11 if recovering else -0.035),
            0.0,
            1.0,
        )
        if state.slow_reentry > 0.35:
            state.recapture_settle *= 0.93
            state.release_recapture *= 0.96
        self.prev_micro_retreat = state.micro_retreat

        state.local_phase_gate = _clip(
            1.0 - self.local_phase_release_gain * state.release_recapture,
            self.local_phase_gate_min,
            1.0,
        )

        pde_fault = state.pde_unstable > 0.42 and not recovering
        mechanical_fault = state.mechanical_route_conflict > 0.48 and stall > 0.18 and not recovering
        attitude_fault = state.contact_pose_conflict > 0.42 and not recovering

        state.pde_cooldown = _clip(0.86 * state.pde_cooldown + (0.16 if pde_fault else -0.090 if recovering else -0.030), 0.0, 1.0)
        state.mechanical_cooldown = _clip(
            0.86 * state.mechanical_cooldown + (0.14 if mechanical_fault else -0.085 if recovering else -0.025), 0.0, 1.0
        )
        state.attitude_cooldown = _clip(
            0.86 * state.attitude_cooldown + (0.12 if attitude_fault else -0.075 if recovering else -0.020), 0.0, 1.0
        )
        state.pde_trust = _clip(1.0 - 0.55 * state.pde_cooldown, 0.35, 1.0)
        state.mechanical_route_trust = _clip(1.0 - 0.55 * state.mechanical_cooldown, 0.35, 1.0)
        state.attitude_trust = _clip(1.0 - 0.45 * state.attitude_cooldown, 0.45, 1.0)
        terminal_fault = in_contact and progress > 0.88 and lateral_error > 0.010 and (energy > 220.0 or stall > 0.20)
        state.terminal_centering = _clip(
            0.88 * state.terminal_centering + (0.22 if terminal_fault else -0.070 if recovering else -0.025), 0.0, 1.0
        )
        spiral_fault = (
            in_contact
            and energy > 180.0
            and lateral_error < 0.022
            and state.attitude_confidence > 0.38
            and (state.contact_pose_conflict > 0.26 or state.attitude_stall > 0.30 or state.attitude_cooldown > 0.22)
            and not recovering
        )
        state.attitude_spiral_strength = _clip(
            0.90 * state.attitude_spiral_strength + (0.13 if spiral_fault else -0.075 if recovering else -0.030), 0.0, 1.0
        )

        state.attitude_stall = _clip(max(state.attitude_stall, state.contact_pose_conflict), 0.0, 1.0)
        state.homotopy_conflict = 0.85 * state.homotopy_conflict + 0.15 * state.mechanical_route_conflict
        state.chart_validity = _clip(
            1.0
            - _clip(
                0.45 * state.alignment_stall
                + 0.30 * state.insertion_stall
                + 0.35 * state.homotopy_conflict
                + 0.55 * state.pde_unstable
                + 0.12 * state.pde_cooldown
                + 0.10 * state.mechanical_cooldown
                + 0.12 * state.terminal_centering,
                0.0,
                0.9,
            ),
            0.1,
            1.0,
        )
        state.supervisor_alert = max(
            state.alignment_stall,
            state.insertion_stall,
            state.attitude_stall,
            state.homotopy_conflict,
            state.pde_unstable,
            state.pde_cooldown,
            state.mechanical_cooldown,
            state.terminal_centering,
            state.contact_pause,
            state.release_recapture,
        )

        state.axial_permission = (1.0 - 0.45 * state.alignment_stall) * (1.0 - 0.30 * state.terminal_centering) * (1.0 - 0.20 * state.contact_pause)
        state.chart_scale = 1.0 + 1.4 * state.alignment_stall + 1.8 * state.attitude_stall

        if state.supervisor_alert > 0.2:
            state.local_confidence *= _clip(0.75 + 0.25 * state.chart_validity * state.pde_trust, 0.35, 1.0)
            state.attitude_confidence *= (1.0 - 0.12 * state.attitude_stall) * (0.80 + 0.20 * state.attitude_trust)
            state.mechanical_route_y *= (1.0 - 0.20 * state.homotopy_conflict) * (0.75 + 0.25 * state.mechanical_route_trust)
            state.mechanical_route_z *= (1.0 - 0.20 * state.homotopy_conflict) * (0.75 + 0.25 * state.mechanical_route_trust)
            if state.pde_unstable > 0.38 or state.pde_cooldown > 0.35:
                state.local_grad_y *= 1.0 - 0.35 * max(state.pde_unstable, state.pde_cooldown)
                state.local_grad_z *= 1.0 - 0.35 * max(state.pde_unstable, state.pde_cooldown)
                state.local_confidence *= 1.0 - 0.35 * max(state.pde_unstable, state.pde_cooldown)
            state.barrier_score = max(state.barrier_score, state.supervisor_alert)

        # === Online strategy selector ===
        visual_need = _clip(math.hypot(state.global_y, state.global_z), 0.0, 1.0)
        progress_stuck = abs(progress - self.prev_progress) < 0.001

        mode_a = (
            in_contact
            and self.stall_frames > 70
            and state.release_recapture > 0.80
            and progress_stuck
        )
        mode_b = (
            in_contact
            and energy > 950.0
            and state.pde_phase_diff > 0.50
            and state.local_confidence > 0.90
            and self.stall_frames > 30
            and not mode_a
        )
        mode_c = (
            in_contact
            and self.stall_frames > 40
            and state.release_recapture < 0.30
            and visual_need > 0.30
            and progress_stuck
            and not mode_a
            and not mode_b
        )

        if mode_a:
            new_strategy = 2
        elif mode_b:
            new_strategy = 1
        elif mode_c:
            new_strategy = 3
        else:
            new_strategy = 0

        if new_strategy != state.active_strategy:
            if new_strategy != 0:
                state.active_strategy = new_strategy
                state.strategy_frames = 0
            elif state.strategy_frames > 25:
                state.active_strategy = 0
                state.strategy_frames = 0

        if state.active_strategy != 0:
            state.strategy_frames += 1
            if state.strategy_frames > 120:
                state.active_strategy = 0
                state.strategy_frames = 0

        if state.active_strategy == 1:
            state.pde_override = _clip(0.85 * state.pde_override + 0.15, 0.0, 1.0)
            state.visual_boost = _clip(0.85 * state.visual_boost + 0.15 * 0.6, 0.0, 0.8)
            state.reentry_angle = 0.0
        elif state.active_strategy == 2:
            state.pde_override = _clip(0.90 * state.pde_override + 0.10 * 0.5, 0.0, 1.0)
            state.visual_boost = _clip(0.85 * state.visual_boost + 0.15 * 0.4, 0.0, 0.8)
            state.reentry_angle = 0.0
        elif state.active_strategy == 3:
            state.pde_override = 0.0
            state.visual_boost = _clip(0.85 * state.visual_boost + 0.15 * 0.5, 0.0, 0.8)
            state.reentry_angle = _clip(state.reentry_angle + 0.08, 0.0, 1.0)
        else:
            state.pde_override *= 0.88
            state.visual_boost *= 0.88
            state.reentry_angle *= 0.90

        self.prev_progress = progress
        self.prev_energy = energy


class SpiralPhaseController:
    """Shared visual/mechanical topology flow controller."""

    def __init__(
        self,
        axial_base: float = 0.00125,
        contact_threshold: float = 18.0,
        global_gain: float = 0.0028,
        local_gain: float = 0.0016,
        probe_radius: float = 0.00035,
        probe_freq: float = 0.42,
        learn_rate: float = 0.22,
        release_phase_conflict_threshold: float = 0.46,
        release_energy_threshold: float = 620.0,
        release_pause_threshold: float = 0.38,
        release_pause_energy_threshold: float = 560.0,
        release_homotopy_threshold: float = 0.48,
        micro_retreat_speed: float = 0.00016,
        micro_retreat_frames: int = 3,
        micro_retreat_cooldown: int = 48,
        local_phase_release_gain: float = 0.60,
        local_phase_gate_min: float = 0.40,
    ) -> None:
        self.axial_base = axial_base
        self.contact_threshold = contact_threshold
        self.global_gain = global_gain
        self.local_gain = local_gain
        self.probe_radius = probe_radius
        self.probe_freq = probe_freq
        self.learn_rate = learn_rate
        self.micro_retreat_speed = micro_retreat_speed
        self.local_phase_release_gain = local_phase_release_gain
        self.local_phase_gate_min = local_phase_gate_min
        self.state = SharedTopologyState()
        self.supervisor = TopologySupervisor()
        self.supervisor.release_phase_conflict_threshold = release_phase_conflict_threshold
        self.supervisor.release_energy_threshold = release_energy_threshold
        self.supervisor.release_pause_threshold = release_pause_threshold
        self.supervisor.release_pause_energy_threshold = release_pause_energy_threshold
        self.supervisor.release_homotopy_threshold = release_homotopy_threshold
        self.supervisor.micro_retreat_frames = micro_retreat_frames
        self.supervisor.micro_retreat_cooldown = micro_retreat_cooldown
        self.supervisor.local_phase_release_gain = local_phase_release_gain
        self.supervisor.local_phase_gate_min = local_phase_gate_min

        self.prev_energy: float | None = None
        self.prev_probe = (0.0, 0.0, 0.0, 0.0)
        self.prev_vy = 0.0
        self.prev_vz = 0.0
        self.prev_yaw = 0.0
        self.prev_pitch = 0.0
        self.contact_frames = 0
        self.forward_score = 0.0
        self.f_dc_y = 0.0
        self.f_dc_z = 0.0
        self.f_tangent_ema = 0.0
        self.f_normal_ema = 0.0
        self.cycle_accum_y = 0.0
        self.cycle_accum_z = 0.0
        self.cycle_steps = 0
        self.prev_phase_wrap = 0.0
        self.cycle_dc_y = 0.0
        self.cycle_dc_z = 0.0
        self.probe_test_state = 0
        self.probe_test_timer = 0
        self.probe_test_cooldown = 0
        self.probe_test_dir_y = 0.0
        self.probe_test_dir_z = 0.0
        self.probe_test_f_before_y = 0.0
        self.probe_test_f_before_z = 0.0
        self.probe_test_f_after_y = 0.0
        self.probe_test_f_after_z = 0.0
        self.probe_test_result = 0.0
        self.no_progress_frames = 0
        self.prev_progress_for_probe = 0.0
        self.retreat_count = 0
        self.post_retreat_frames = 0
        self.retreat_rotation = 0.0
        self.lyap_fz_buf: list = []
        self.lyap_prog_buf: list = []
        self.lyap_sign: float = 0.0
        self.prev_col_dir_y: float = 0.0
        self.prev_col_dir_z: float = 0.0
        self.dir_change_rate: float = 0.0
        self.torque_force_ratio: float = 0.0
        self.contact_regime: str = "normal"
        self.regime_frames: int = 0
        self.progress_ema: float = 0.0
        self.prev_progress_ema: float = 0.0

    @staticmethod
    def _energy(fx: float, fy: float, fz: float, tx: float, ty: float) -> float:
        return abs(fx) + 0.35 * abs(fy) + 0.12 * abs(fz) + 4.0 * abs(tx) + 8.0 * abs(ty)

    def _write_visual_topology(self, err_y: float, err_z: float, clearance: float, in_contact: bool) -> None:
        y_scale = max(clearance * 1.4, 0.010)
        z_scale = max(clearance * 1.2, 0.010)
        self.state.global_y = -math.tanh(err_y / y_scale)
        self.state.global_z = -math.tanh(err_z / z_scale)
        self.state.global_yaw = _clip(-0.055 * err_y, -0.04, 0.04)
        self.state.global_pitch = _clip(-0.045 * err_z, -0.03, 0.03)
        _, _, err_norm = _unit(err_y, err_z)
        base_conf = _clip(err_norm / max(clearance * 0.6, 0.005), 0.15, 1.0)
        self.state.global_confidence = base_conf * (0.85 if in_contact else 1.0)

    def _write_mechanical_topology(
        self,
        energy: float,
        probe_y: float,
        probe_z: float,
        probe_yaw: float,
        probe_pitch: float,
        in_chart: bool,
        tx: float,
        ty: float,
    ) -> None:
        if self.prev_energy is None:
            self.prev_energy = energy
            self.prev_probe = (probe_y, probe_z, probe_yaw, probe_pitch)
            self.state.local_energy = energy
            return

        dy = probe_y - self.prev_probe[0]
        dz = probe_z - self.prev_probe[1]
        dyaw = probe_yaw - self.prev_probe[2]
        dpitch = probe_pitch - self.prev_probe[3]
        d_energy = energy - self.prev_energy
        norm2 = dy * dy + dz * dz + 0.35 * dyaw * dyaw + 0.35 * dpitch * dpitch

        if in_chart and norm2 > 1e-10 and abs(d_energy) > 0.5:
            pred = (
                self.state.local_grad_y * dy
                + self.state.local_grad_z * dz
                + 0.35 * self.state.local_grad_yaw * dyaw
                + 0.35 * self.state.local_grad_pitch * dpitch
            )
            residual = d_energy - pred
            scale = self.learn_rate * residual / (norm2 + 1e-9)
            self.state.local_grad_y = 0.90 * self.state.local_grad_y + scale * dy
            self.state.local_grad_z = 0.90 * self.state.local_grad_z + scale * dz
            self.state.local_grad_yaw = 0.90 * self.state.local_grad_yaw + scale * dyaw
            self.state.local_grad_pitch = 0.90 * self.state.local_grad_pitch + scale * dpitch
            self.state.local_grad_y = _clip(self.state.local_grad_y, -1800.0, 1800.0)
            self.state.local_grad_z = _clip(self.state.local_grad_z, -1800.0, 1800.0)
            self.state.local_grad_yaw = _clip(self.state.local_grad_yaw, -1600.0, 1600.0)
            self.state.local_grad_pitch = _clip(self.state.local_grad_pitch, -1600.0, 1600.0)
        else:
            decay = 0.985 if in_chart else 0.92
            self.state.local_grad_y *= decay
            self.state.local_grad_z *= decay
            self.state.local_grad_yaw *= decay
            self.state.local_grad_pitch *= decay

        self.state.local_energy = 0.85 * self.state.local_energy + 0.15 * energy
        self.state.barrier_score = _clip(self.state.local_energy / 260.0, 0.0, 1.0)
        grad_norm = math.hypot(self.state.local_grad_y, self.state.local_grad_z)
        self.state.local_confidence = _clip(grad_norm / 160.0, 0.0, 1.0)

        # Mechanical topology writes back into the shared global route.
        # Torque is often the only directional signal when front contact is axial.
        mech_y = -0.55 * ty - 0.25 * self.state.local_grad_y
        mech_z = 0.55 * tx - 0.25 * self.state.local_grad_z
        my, mz, _ = _unit(mech_y, mech_z)
        route_conf = self.state.barrier_score * max(self.state.local_confidence, _clip((abs(tx) + abs(ty)) / 8.0, 0.0, 1.0))
        self.state.mechanical_route_y = (1.0 - 0.18 * route_conf) * self.state.mechanical_route_y + 0.18 * route_conf * my
        self.state.mechanical_route_z = (1.0 - 0.18 * route_conf) * self.state.mechanical_route_z + 0.18 * route_conf * mz

        torque_conf = _clip((abs(tx) + abs(ty)) / 10.0, 0.0, 1.0) * self.state.barrier_score
        torque_yaw = _clip(-0.0045 * ty, -0.035, 0.035)
        torque_pitch = _clip(0.0045 * tx, -0.030, 0.030)
        self.state.local_yaw = (1.0 - 0.16 * torque_conf) * self.state.local_yaw + 0.16 * torque_conf * torque_yaw
        self.state.local_pitch = (1.0 - 0.16 * torque_conf) * self.state.local_pitch + 0.16 * torque_conf * torque_pitch
        self.state.attitude_confidence = max(self.state.attitude_confidence * 0.98, torque_conf)

        self.prev_energy = energy
        self.prev_probe = (probe_y, probe_z, probe_yaw, probe_pitch)

    def _write_experience_topology(self, progress: float, energy: float, in_contact: bool) -> None:
        progress_gain = progress - self.supervisor.prev_progress
        energy_drop = self.supervisor.prev_energy - energy
        command_norm = math.hypot(self.prev_vy, self.prev_vz) + 0.35 * math.hypot(self.prev_yaw, self.prev_pitch)
        useful = in_contact and command_norm > 1e-7 and (progress_gain > 0.00015 or energy_drop > 35.0 or progress > 0.88)
        harmful = in_contact and command_norm > 1e-7 and progress_gain < 0.00003 and energy_drop < -35.0

        if useful:
            self.state.memory_y = 0.84 * self.state.memory_y + 0.16 * self.prev_vy
            self.state.memory_z = 0.84 * self.state.memory_z + 0.16 * self.prev_vz
            self.state.memory_yaw = 0.84 * self.state.memory_yaw + 0.16 * self.prev_yaw
            self.state.memory_pitch = 0.84 * self.state.memory_pitch + 0.16 * self.prev_pitch
            self.state.memory_confidence = _clip(self.state.memory_confidence + 0.08, 0.0, 1.0)
        elif harmful:
            self.state.memory_confidence = _clip(self.state.memory_confidence - 0.06, 0.0, 1.0)
            self.state.memory_y *= -0.25
            self.state.memory_z *= -0.25
            self.state.memory_yaw *= 0.65
            self.state.memory_pitch *= 0.65
        else:
            self.state.memory_confidence *= 0.996

        self.state.channel_likelihood = _clip(0.75 * self.state.channel_likelihood + 0.25 * progress, 0.0, 1.0)
        if in_contact and energy > 420.0 and progress < 0.55:
            self.state.wedge_score = _clip(self.state.wedge_score + 0.05, 0.0, 1.0)
        else:
            self.state.wedge_score *= 0.96
        if in_contact and energy > 180.0 and progress > 0.45:
            self.state.edge_score = _clip(self.state.edge_score + 0.035, 0.0, 1.0)
        else:
            self.state.edge_score *= 0.97

    def update(
        self,
        fz: float,
        fx: float,
        fy: float,
        tx: float,
        ty: float,
        err_y: float,
        err_z: float,
        progress: float,
        lateral_error: float,
        clearance: float,
    ) -> PhaseOutput:
        in_contact = fz > self.contact_threshold
        energy = self._energy(fx, fy, fz, tx, ty)
        in_chart = in_contact and energy > 70.0

        if in_contact:
            self.contact_frames += 1
        else:
            self.contact_frames = 0
            self.prev_energy = None
            self.state.local_grad_y *= 0.90
            self.state.local_grad_z *= 0.90
            self.state.local_grad_yaw *= 0.90
            self.state.local_grad_pitch *= 0.90
            self.state.mechanical_route_y *= 0.92
            self.state.mechanical_route_z *= 0.92
            self.state.local_yaw *= 0.92
            self.state.local_pitch *= 0.92
            self.state.attitude_confidence *= 0.92
            self.state.barrier_score *= 0.92
            self.state.local_confidence *= 0.92

        self.forward_score = 0.90 * self.forward_score + 0.10 * progress
        # Torque/force ratio: high → contact off-axis (surface collision), low → on-axis (channel)
        f_lat = math.hypot(fy, fz)
        if f_lat > 30.0:
            t_mag = math.hypot(tx, ty)
            ratio_now = t_mag / f_lat
            self.torque_force_ratio = 0.88 * self.torque_force_ratio + 0.12 * ratio_now
        else:
            self.torque_force_ratio *= 0.92
        self.state.path_open_score = self.forward_score
        self._write_visual_topology(err_y, err_z, clearance, in_contact)

        if in_chart:
            self.state.phase = (self.state.phase + self.probe_freq) % TAU
            probe_amp = self.probe_radius * self.state.chart_scale * min(self.contact_frames / 10.0, 1.0)
            # Torque-gated radius expansion: off-axis → widen search
            if self.torque_force_ratio > 0.003:
                expand = _clip((self.torque_force_ratio - 0.003) / 0.012, 0.0, 1.0)
                probe_amp *= (1.0 + 3.5 * expand)
        else:
            self.state.phase *= 0.90
            probe_amp = 0.0
        probe_y = probe_amp * math.cos(self.state.phase)
        probe_z = probe_amp * math.sin(self.state.phase)
        attitude_probe_amp = 0.0
        probe_yaw = attitude_probe_amp * math.sin(self.state.phase + 0.5 * math.pi)
        probe_pitch = 0.75 * attitude_probe_amp * math.cos(self.state.phase + 0.5 * math.pi)
        self._write_mechanical_topology(energy, probe_y, probe_z, probe_yaw, probe_pitch, in_chart, tx, ty)
        self._write_experience_topology(progress, energy, in_contact)
        self.supervisor.update(self.state, progress, energy, lateral_error, in_contact)
        if self.state.attitude_spiral_strength > 0.02:
            self.state.attitude_spiral_phase = (self.state.attitude_spiral_phase + 0.54 + 0.18 * self.state.attitude_spiral_strength) % TAU
        else:
            self.state.attitude_spiral_phase *= 0.90

        # One shared topology flow. Visual and mechanical topology first share the route data.
        route_mix = (
            self.state.barrier_score
            * self.state.chart_validity
            * self.state.mechanical_route_trust
            * (1.0 - 0.65 * self.state.homotopy_conflict)
            * _clip(math.hypot(self.state.mechanical_route_y, self.state.mechanical_route_z), 0.0, 1.0)
        )
        shared_global_y = (1.0 - 0.45 * route_mix) * self.state.global_y + 0.45 * route_mix * self.state.mechanical_route_y
        shared_global_z = (1.0 - 0.45 * route_mix) * self.state.global_z + 0.45 * route_mix * self.state.mechanical_route_z
        gy, gz, g_norm = _unit(shared_global_y, shared_global_z)

        # local correction follows downhill: -grad(E)
        ly, lz, l_norm = _unit(-self.state.local_grad_y, -self.state.local_grad_z)
        dot = ly * gy + lz * gz
        lpy = ly - dot * gy
        lpz = lz - dot * gz
        lpy, lpz, _ = _unit(lpy, lpz)

        terminal_bias = 1.0 + 0.45 * self.state.terminal_centering
        recapture_bias = 1.0
        strategy_pde_suppress = 1.0
        wg = self.global_gain * self.state.global_confidence * (1.0 + 0.35 * self.state.alignment_stall) * terminal_bias * recapture_bias
        wl = (
            self.local_gain
            * self.state.local_confidence
            * self.state.barrier_score
            * self.state.chart_validity
            * self.state.pde_trust
            * (1.0 - 0.45 * self.state.terminal_centering)
            * (1.0 - 0.15 * self.state.contact_pause)
            * self.state.local_phase_gate
        )
        probe_y *= (1.0 - 0.60 * self.state.terminal_centering) * (1.0 - 0.20 * self.state.contact_pause)
        probe_z *= (1.0 - 0.60 * self.state.terminal_centering) * (1.0 - 0.20 * self.state.contact_pause)
        vy = wg * gy + wl * lpy + probe_y
        vz = wg * gz + wl * lpz + probe_z

        theta = self.state.attitude_spiral_phase
        spiral_strength = self.state.attitude_spiral_strength * (0.65 + 0.35 * self.state.attitude_trust)
        spiral_radius = min(max(clearance * 0.055, 0.00012), 0.00034) * spiral_strength
        spiral_y = spiral_radius * math.cos(theta)
        spiral_z = 0.65 * spiral_radius * math.sin(theta)
        # Riemannian metric deflects spiral away from force direction
        rot_y, rot_z, rot_n = _unit(self.state.topo_rotation_y, self.state.topo_rotation_z)
        if rot_n > 1e-9 and self.state.topo_tightness > 0.03:
            dot_sf = spiral_y * rot_y + spiral_z * rot_z
            if dot_sf > 0.0:
                spiral_y -= self.state.topo_tightness * dot_sf * rot_y
                spiral_z -= self.state.topo_tightness * dot_sf * rot_z
        vy += spiral_y
        vz += spiral_z

        spiral_yaw = 0.012 * spiral_strength * math.sin(theta + 0.5 * math.pi)
        spiral_pitch = 0.008 * spiral_strength * math.cos(theta + 0.5 * math.pi)
        spiral_axial_scale = 1.0 - 0.28 * spiral_strength + 0.10 * spiral_strength * math.cos(theta)

        max_speed = 0.0038
        speed = math.hypot(vy, vz)
        if speed > max_speed:
            s = max_speed / speed
            vy *= s
            vz *= s

        # === Spiral-phase synchronous demodulation: full-cycle lock-in ===
        phi = self.state.phase
        cos_phi = math.cos(phi)
        sin_phi = math.sin(phi)

        # F projected onto probe frame
        f_tangent = fy * cos_phi + fz * sin_phi
        f_normal = -fy * sin_phi + fz * cos_phi
        self.f_tangent_ema = 0.90 * self.f_tangent_ema + 0.10 * f_tangent
        self.f_normal_ema = 0.90 * self.f_normal_ema + 0.10 * f_normal

        # Full-cycle synchronous demodulation:
        # ∫ f_tangent·cos(φ) dφ = 0 for friction, ≠ 0 for collision
        self.cycle_accum_y += f_tangent * cos_phi
        self.cycle_accum_z += f_tangent * sin_phi
        self.cycle_steps += 1
        phase_wrapped = phi < self.prev_phase_wrap and self.cycle_steps > 10
        self.prev_phase_wrap = phi
        if phase_wrapped and self.cycle_steps > 0:
            self.cycle_dc_y = self.cycle_accum_y / self.cycle_steps
            self.cycle_dc_z = self.cycle_accum_z / self.cycle_steps
            self.cycle_accum_y = 0.0
            self.cycle_accum_z = 0.0
            self.cycle_steps = 0
        self.f_dc_y = 0.85 * self.f_dc_y + 0.15 * self.cycle_dc_y
        self.f_dc_z = 0.85 * self.f_dc_z + 0.15 * self.cycle_dc_z

        collision_force = math.hypot(self.f_dc_y, self.f_dc_z)
        col_dir_y, col_dir_z, col_n = _unit(self.f_dc_y, self.f_dc_z)
        friction_amp = math.hypot(self.f_tangent_ema, self.f_normal_ema)

        self.state.collision_force = collision_force
        self.state.collision_dir_y = col_dir_y
        self.state.collision_dir_z = col_dir_z
        self.state.friction_amplitude = friction_amp

        # Direction stability: how fast is collision_dir rotating?
        if col_n > 1e-9:
            cos_theta = self.prev_col_dir_y * col_dir_y + self.prev_col_dir_z * col_dir_z
            cos_theta = _clip(cos_theta, -1.0, 1.0)
            angle_change = math.acos(cos_theta)
            self.dir_change_rate = 0.85 * self.dir_change_rate + 0.15 * angle_change
            self.prev_col_dir_y = col_dir_y
            self.prev_col_dir_z = col_dir_z

        # Demodulation-driven metric correction (70x separation: normal<5, collision>200)
        tightness_raw = _clip((collision_force - 50.0) / 300.0, 0.0, 0.70)
        self.state.topo_tightness = 0.88 * self.state.topo_tightness + 0.12 * tightness_raw
        self.state.topo_rotation_y = col_dir_y
        self.state.topo_rotation_z = col_dir_z

        # Lateral suppression in collision direction
        if self.state.topo_tightness > 0.05 and col_n > 1e-9 and in_contact:
            dot_vc = vy * col_dir_y + vz * col_dir_z
            if dot_vc > 0.0:
                suppress = self.state.topo_tightness * dot_vc
                vy -= suppress * col_dir_y
                vz -= suppress * col_dir_z

        # Torque/force ratio diagnostic (6-30x separation: normal<0.001, stuck>0.003)
        # Available as self.torque_force_ratio for future use

        # Lyapunov sign: dF/dx > 0 means diverging (stuck), < 0 means converging (normal)
        self.lyap_fz_buf.append(fz)
        self.lyap_prog_buf.append(progress)
        if len(self.lyap_fz_buf) > 30:
            self.lyap_fz_buf.pop(0)
            self.lyap_prog_buf.pop(0)
        if len(self.lyap_fz_buf) >= 25:
            p0 = sum(self.lyap_prog_buf[:10]) / 10.0
            p1 = sum(self.lyap_prog_buf[-10:]) / 10.0
            f0 = sum(self.lyap_fz_buf[:10]) / 10.0
            f1 = sum(self.lyap_fz_buf[-10:]) / 10.0
            dp = p1 - p0
            df = f1 - f0
            if abs(dp) > 0.005:
                slope = df / (dp * 1000.0)
                self.lyap_sign = 0.90 * self.lyap_sign + 0.10 * _clip(slope, -1.0, 1.0)
            elif df > 50.0:
                self.lyap_sign = 0.90 * self.lyap_sign + 0.10 * 1.0
            else:
                self.lyap_sign *= 0.95

        # Generic contact regime: relief -> recenter -> recommit.
        self.prev_progress_ema = self.progress_ema
        self.progress_ema = 0.92 * self.progress_ema + 0.08 * progress
        progress_rate = self.progress_ema - self.prev_progress_ema
        high_force = in_contact and energy > 760.0
        severe_force = in_contact and energy > 1250.0
        stalled = in_contact and progress_rate < 0.00035 and self.lyap_sign > 0.10
        near_channel = lateral_error < clearance * 1.35 and self.torque_force_ratio < 0.009
        force_safe = energy < 720.0

        next_regime = self.contact_regime
        if not in_contact:
            next_regime = "normal"
        elif severe_force or (high_force and stalled):
            next_regime = "relief"
        elif self.contact_regime == "relief" and (self.regime_frames > 8 or energy < 760.0):
            next_regime = "recenter"
        elif self.contact_regime == "recenter" and (near_channel or self.regime_frames > 16):
            next_regime = "recommit"
        elif self.contact_regime == "recommit" and (force_safe or progress_rate > 0.0008):
            next_regime = "normal"
        elif self.contact_regime == "recommit" and high_force:
            next_regime = "relief"
        if next_regime != self.contact_regime:
            self.contact_regime = next_regime
            self.regime_frames = 0
        else:
            self.regime_frames += 1

        if self.contact_regime == "relief":
            relief = _clip((energy - 650.0) / 900.0, 0.25, 1.0)
            vy += 0.00045 * relief * gy + 0.00025 * math.sin(self.state.phase)
            vz += 0.00045 * relief * gz + 0.00018 * math.cos(self.state.phase)
        elif self.contact_regime == "recenter":
            vy += 0.0018 * gy + 0.00035 * lpy
            vz += 0.0018 * gz + 0.00035 * lpz
        elif self.contact_regime == "recommit" and near_channel:
            vy *= 0.45
            vz *= 0.45

        # Axial flow follows path openness and resistance; release-recapture may emit a short safe micro-retreat.
        resistance = self.state.barrier_score
        axial_scale = 1.0 - 0.65 * resistance
        if in_chart:
            axial_scale = min(axial_scale, 0.35)
        axial_scale = max(0.18, axial_scale) * self.state.axial_permission
        axial_speed = self.axial_base * max(0.08, axial_scale) * _clip(spiral_axial_scale, 0.62, 1.05)
        if self.contact_regime == "relief":
            axial_speed = -min(self.micro_retreat_speed * 1.10, 0.24 * self.axial_base)
        elif self.contact_regime == "recenter":
            axial_speed = min(axial_speed, 0.06 * self.axial_base)
        elif self.contact_regime == "recommit":
            axial_speed = max(axial_speed, 0.42 * self.axial_base)
            axial_speed = min(axial_speed, 0.68 * self.axial_base)
        if self.state.micro_retreat > 0.5:
            axial_speed = -min(self.micro_retreat_speed, 0.18 * self.axial_base)

        attitude_mix = self.state.attitude_confidence * self.state.barrier_score * self.state.attitude_trust * (1.0 - 0.45 * self.state.terminal_centering)
        yaw = _clip(
            (1.0 - 0.45 * attitude_mix) * self.state.global_yaw
            + 0.45 * attitude_mix * self.state.local_yaw
            + spiral_yaw,
            -0.045,
            0.045,
        )
        pitch = _clip(
            (1.0 - 0.45 * attitude_mix) * self.state.global_pitch
            + 0.45 * attitude_mix * self.state.local_pitch
            + spiral_pitch,
            -0.035,
            0.035,
        )

        self.prev_vy = vy
        self.prev_vz = vz
        self.prev_yaw = yaw
        self.prev_pitch = pitch

        if not in_contact:
            mode = "shared_visual"
        elif self.contact_regime == "relief":
            mode = "generic_force_relief"
        elif self.contact_regime == "recenter":
            mode = "generic_recenter"
        elif self.contact_regime == "recommit":
            mode = "generic_low_force_recommit"
        elif self.state.micro_retreat > 0.5:
            mode = "world_phase_micro_retreat"
        elif self.state.release_recapture > 0.35 and self.state.phase_divergence > 0.35:
            mode = "world_phase_unlock"
        elif self.state.recapture_settle > 0.35:
            mode = "world_phase_relock_settle"
        elif self.state.slow_reentry > 0.35:
            mode = "world_phase_slow_reentry"
        elif self.state.contact_pause > 0.35:
            mode = "world_contact_pause"
        elif self.state.recapture_gate > 0.35:
            mode = "world_vtec_recapture"
        elif self.state.release_gate > 0.35:
            mode = "world_vtec_release"
        elif self.state.attitude_spiral_strength > 0.35:
            mode = "world_attitude_spiral_release"
        elif self.state.terminal_centering > 0.35:
            mode = "world_terminal_centering"
        elif self.state.pde_cooldown > 0.35:
            mode = "world_pde_cooldown"
        elif self.state.mechanical_cooldown > 0.35:
            mode = "world_mechanical_cooldown"
        elif self.state.pde_unstable > 0.35:
            mode = "world_pde_unstable"
        elif self.state.mechanical_route_conflict > 0.35:
            mode = "world_mechanical_route_conflict"
        elif self.state.contact_pose_conflict > 0.35:
            mode = "world_contact_pose_conflict"
        elif self.state.homotopy_conflict > 0.35:
            mode = "world_homotopy_conflict"
        elif self.state.alignment_stall > 0.35:
            mode = "world_alignment_stall"
        elif self.state.insertion_stall > 0.35:
            mode = "world_insertion_stall"
        elif self.state.attitude_stall > 0.35:
            mode = "world_attitude_stall"
        elif self.state.local_confidence > 0.3:
            mode = "shared_projected_pde"
        elif in_chart:
            mode = "shared_chart_probe"
        else:
            mode = "shared_contact"

        return PhaseOutput(
            axial_speed=axial_speed,
            vy=vy,
            vz=vz,
            yaw=yaw,
            pitch=pitch,
            forward_winding=self.state.path_open_score,
            reverse_winding=l_norm,
            tightness=max(self.state.barrier_score, self.state.dual_tightness),
            action_phase=self.state.phase,
            contact_phase=self.state.phase,
            coupling=self.state.local_confidence,
            mode=mode,
        )
