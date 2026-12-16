# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward design for the G1 gait task: weights and computation of every reward term live in this file.

Each step, :func:`compute_rewards` returns one raw value per term. The environment multiplies each value
by the weight of the same name in :class:`RewardsCfg` and by ``step_dt``, then sums them into the reward.

Edit only the blocks framed by ``TODO: EDIT BELOW`` and ``TODO: END``.

The default terms and weights follow Isaac Lab's G1 rough-terrain velocity task.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from .env import HumanoidGaitRlEnv


@configclass
class RewardsCfg:
    """Reward weights, one per term name returned by :func:`compute_rewards`, and the term parameters."""

    # ==================== TODO: EDIT BELOW (reward weights and parameters) ====================
    # weights: positive encourages the behavior, negative penalizes it, zero disables the term
    termination = -200.0
    track_lin_vel_xy_exp = 1.5
    track_ang_vel_z_exp = 1.0
    ang_vel_xy_l2 = -0.05
    flat_orientation_l2 = -1.0
    dof_torques_l2 = -1.5e-7
    dof_acc_l2 = -1.25e-7
    action_rate_l2 = -0.003
    dof_pos_limits = -0.3
    joint_deviation_hip = -0.1
    joint_deviation_arms = -0.05
    joint_deviation_fingers = -0.05
    joint_deviation_torso = -0.1
    feet_air_time = 0.5
    feet_slide = -0.1
    sprint_progress = 2.0
    sprint_finish = 10.0
    sprint_lateral = -1.0
    sprint_heading = -1.0
    pillar_proximity = 0.0
    level3_forward_speed = 1.0
    speed_multiplier = 1.3  # LEVEL3 reward target only
    level3_speed_cap = 4.5  # W1 fallback. Calibrate from agent_6000 replay before training.
    level3_overspeed = -1.0

    startup_training = True
    base_height = 1.5
    upright = 1.0
    hip_pitch_excess = 0.0

    bicycle_training = True
    recovery_training = False
    fallen_fraction = 1.0
    recovery_launch = 2.0
    recovery_landing = 3.0
    recovery_impact = -1.0
    pedal_b2 = False
    level3_pedal_b2 = True
    level3_reset_on_fall = False  # True forces A.1 for all worlds.
    level3_gait_fraction = 0.60
    level3_drill_fraction = 0.20
    level3_drill_seconds = 8.0
    level3_drill_replay = False
    recovery_settle_s = 0.30
    recovery_upright_progress = 3.0
    recovery_feet_under_base = 2.0
    recovery_push_progress = 2.0
    recovery_height_35 = 2.0
    recovery_height_45 = 3.0
    recovery_height_55 = 4.0
    level3_recovery_stand = 8.0
    level3_recovery_resume = 10.0
    fallen_action_scale = 0.10
    fallen_motion_scale = 0.20
    recovery_push = 0.5
    level3_stand_seconds = 0.5
    level3_resume_m = 1.0
    fallen_time = -4.0  # A.2 reward per second, integrated by _get_rewards.
    pedal_quarter = 0.2
    pedal_half = 0.3
    pedal_three_quarters = 0.5
    pedal_pair = 0.5
    pedal_rate_gap = -0.25
    pedal_push_switch = 0.1
    pedal_x_m = 0.18
    pedal_z_m = 0.075
    pedal_center_z_m = -0.58
    pedal_hz = 1.0
    pedal_motion = 3.0
    pedal_alternate = 1.0
    pedal_reverse = -0.5
    pedal_turn = 1.5
    pedal_push = 0.6
    recovery_lift = 3.0
    recovery_stand = 6.0
    recovery_resume = 8.0

    round_hip_motion = 0.0
    round_hip_phase = 0.0
    round_hip_clockwise = False
    round_hip_reverse = -0.5
    stance_wrong_way = -0.5

    # term parameters
    round_hip_pitch_radius = 0.24  # [rad]
    round_hip_roll_radius = 0.10  # [rad]
    round_hip_left_frequency = 1.0  # [Hz]
    round_hip_right_frequency = 1.0  # [Hz]
    pillar_clearance_m = 0.55  # [m], root-to-pillar margin
    tracking_std = 0.5  # velocity error at which the tracking rewards drop to exp(-1)
    feet_air_time_max = 0.4  # [s], single-stance time rewarded per step
    feet_contact_force_threshold = 1.0  # [N], a foot pushing harder than this counts as touching the ground
    # ==================== TODO: END ====================


def startup_failed(height, up):
    """Detect a low pelvis or a tilt beyond 60 degrees."""
    return (height < 0.45) | (up < 0.5)


def level3_reset_mask(count, device, cfg):
    """Fixed cohorts prevent short gait episodes from displacing recovery practice."""
    if not 0 <= cfg.level3_gait_fraction <= 1 or not 0 <= cfg.fallen_motion_scale <= 1:
        raise ValueError("LEVEL3 gait fraction and fallen motion scale must be in [0, 1]")
    gait_count = round(count * cfg.level3_gait_fraction) if count > 1 else 0
    return torch.arange(count, device=device) < (count if cfg.level3_reset_on_fall else gait_count)


def level3_drill_mask(count, device, cfg):
    """Keep dedicated short recovery episodes separate from normal starts."""
    if not 0 <= cfg.level3_drill_fraction <= 1 - cfg.level3_gait_fraction:
        raise ValueError("LEVEL3 gait and drill fractions must sum to at most one")
    if not (0 <= cfg.recovery_settle_s < cfg.level3_drill_seconds and cfg.level3_speed_cap > 0):
        raise ValueError("Invalid LEVEL3 recovery duration or speed cap")
    drills = round(count * cfg.level3_drill_fraction) if count > 1 else int(cfg.level3_drill_replay)
    return (torch.arange(count, device=device) >= count - drills) & (not cfg.level3_reset_on_fall)


def level3_fall_masks(height, up, reset_on_fall):
    """A.1 terminates on a fall. A.2 charges only the steps spent down."""
    fallen = startup_failed(height, up)
    return fallen, fallen & reset_on_fall


def startup_scores(height, up, pitch_left, pitch_right):
    """Use pitch deviations from rest. Allow ordinary strides within 0.65 rad."""
    height_score = 1.0 / (1.0 + ((height - 0.74) / 0.12) ** 2)
    upright_score = ((up - 0.5) * 2.0).clamp(0.0, 1.0)
    left = (abs(pitch_left) - 0.65).clamp_min(0.0)
    right = (abs(pitch_right) - 0.65).clamp_min(0.0)
    return height_score, upright_score, (left**2 + right**2) * 0.5


def clockwise_score(radius, signed_speed, speed_error):
    """Partial credit near the target ellipse, with no credit at rest or in reverse."""
    radius_fit = 1.0 / (1.0 + 2.0 * (radius - 1.0) ** 2)
    return radius_fit * signed_speed.clamp(0.0, 1.0) / (1.0 + speed_error)


def advance_turn(winding, delta, valid):
    """Signed radians. Reverse travel cancels progress, invalid arcs break the lap."""
    progress = (winding + delta).clamp_min(0.0) * valid
    complete = progress >= 2.0 * torch.pi
    return progress - complete.float() * (2.0 * torch.pi), complete


def heading_forward(velocity, yaw):
    """Project planar world velocity onto the robot's horizontal forward axis."""
    return velocity[..., 0] * yaw.cos() + velocity[..., 1] * yaw.sin()


def pedal_scores(env, cfg, metrics):
    """Evaluate ankle paths in the pelvis frame. The environment owns all temporal state."""
    state = env._pedals
    speed = state.delta / (2.0 * torch.pi * env.step_dt)
    fit = 1.0 / (1.0 + 2.0 * (state.radius - 1.0).square())
    ratio = speed / cfg.pedal_hz
    motion = fit * ratio.clamp(0.0, 1.0) / (1.0 + (ratio - 1.0).square())
    opposite = -(state.unit[:, 0] * state.unit[:, 1]).sum(-1)
    alternating = opposite.clamp_min(0.0) * ratio.clamp(0.0, 1.0).mean(1)
    data = env._robot.data
    forward = data.root_lin_vel_w.torch[:, 0]
    if env.track.level.name == "LEVEL3":
        forward = heading_forward(data.root_lin_vel_w.torch, data.heading_w.torch)
    gate = (forward / env.race.speed[0].clamp_min(0.1)).clamp(0.0, 1.0)
    gate = gate * (-data.projected_gravity_b.torch[:, 2]).clamp(0.0, 1.0) * ~env._failed
    if env.track.level.name == "LEVEL3":
        gate = gate * ~env._fallen
    if cfg.recovery_training:
        # Leave both legs free to push together. Resume the gait objective when upright.
        gate = gate * ~state.down
    turn_credit = state.turn.float()
    bonuses = {}
    if cfg.recovery_training:
        bonuses = {
            "recovery_launch": state.launch_event.float() / env.step_dt,
            "recovery_landing": state.land_event.float() / env.step_dt,
            "recovery_impact": state.impact,
        }
    if cfg.pedal_b2:
        # Require both legs for phase credit and discount implausibly fast small loops.
        alternating = opposite.clamp_min(0.0) * motion.amin(1)
        event_gate = gate / env.step_dt
        quality = fit / (1.0 + (ratio - 1.0).square())
        turn_credit = turn_credit * quality
        gap = (state.rate[:, 0] - state.rate[:, 1]).abs() / cfg.pedal_hz
        bonuses = {
            "pedal_quarter": ((state.milestone == 1) * quality).mean(1) * event_gate,
            "pedal_half": ((state.milestone == 2) * quality).mean(1) * event_gate,
            "pedal_three_quarters": ((state.milestone == 3) * quality).mean(1) * event_gate,
            "pedal_pair": state.paired.float() * quality.mean(1) * event_gate,
            "pedal_rate_gap": gap.clamp_max(1.0),
            "pedal_push_switch": state.push_switch.float() * event_gate,
        }
        if metrics is not None:
            metrics["pedal_pairs_per_s"] = state.paired.float() / env.step_dt
            metrics["pedal_rate_gap_hz"] = gap * cfg.pedal_hz
            metrics["pedal_switches_per_s"] = state.push_switch.float() / env.step_dt
    if env.track.level.name == "LEVEL3":
        bonuses["recovery_push"] = state.push_event.float() / env.step_dt
        bonuses["recovery_upright_progress"] = state.up_gain / env.step_dt
        bonuses["recovery_feet_under_base"] = state.foot_gain / env.step_dt
        bonuses["recovery_push_progress"] = state.push_gain / env.step_dt
        for i, cm in enumerate((35, 45, 55)):
            bonuses[f"recovery_height_{cm}"] = state.crossed[:, i].float() / env.step_dt
        bonuses["level3_recovery_stand"] = state.stand_event.float() / env.step_dt
        bonuses["level3_recovery_resume"] = state.resume_event.float() / env.step_dt
        if cfg.pedal_b2:
            bonuses["pedal_rate_gap"] *= ~state.down
    else:
        bonuses["recovery_stand"] = state.stand_event.float() / env.step_dt
        bonuses["recovery_resume"] = state.resume_event.float() / env.step_dt
    if metrics is not None:
        metrics["pedal_left_hz"] = speed[:, 0]
        metrics["pedal_right_hz"] = speed[:, 1]
        metrics["pedal_opposition"] = opposite
        metrics["pedal_left_turns_per_s"] = state.turn[:, 0].float() / env.step_dt
        metrics["pedal_right_turns_per_s"] = state.turn[:, 1].float() / env.step_dt
    return {
        **bonuses,
        "pedal_motion": motion.mean(1) * gate,
        "pedal_alternate": alternating * gate,
        "pedal_reverse": (-ratio).clamp(0.0, 1.0).mean(1) * ~state.down,
        "pedal_turn": turn_credit.mean(1) * gate / env.step_dt,
        "pedal_push": state.push * gate,
        "recovery_lift": state.lift,
    }


def compute_rewards(
    env: HumanoidGaitRlEnv, cfg: RewardsCfg, metrics: dict[str, torch.Tensor] | None = None
) -> dict[str, torch.Tensor]:
    """Raw value of every reward term.

    Returns ``{term name: tensor of shape (num_envs,)}``; every name needs a weight in :class:`RewardsCfg`.
    Only read from ``env``: writing to it changes the task itself.
    """
    # ==================== TODO: EDIT BELOW (reward terms) ====================
    data = env._robot.data
    contact = env._contact_sensor.data
    commands = env._commands
    joint_pos = data.joint_pos.torch
    default_joint_pos = data.default_joint_pos.torch
    moving = torch.linalg.norm(commands[:, :2], dim=1) > 0.1

    # velocity tracking: linear in the gravity-aligned (yaw) frame, yaw rate in world frame
    vel_yaw = quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch[:, :3])
    level3 = env.track.level.name == "LEVEL3"
    target_xy = commands[:, :2]
    if level3:
        # Preserve the original short-lookahead slowdown in pillars, bends and sharp turns.
        cruise = env.cfg.forward_speed or env.race.speed[0]
        accelerate = (commands[:, 0] >= cruise - 1e-5) & (commands[:, 0] > 0.1)
        target_xy = target_xy.clone()
        target_xy[:, 0] *= torch.where(accelerate, cfg.speed_multiplier, 1.0)
    lin_vel_error = torch.sum(torch.square(target_xy - vel_yaw[:, :2]), dim=1)
    yaw_rate_error = torch.square(commands[:, 2] - data.root_ang_vel_w.torch[:, 2])

    # base stability
    ang_vel_xy = torch.sum(torch.square(data.root_ang_vel_b.torch[:, :2]), dim=1)
    flat_orientation = torch.sum(torch.square(data.projected_gravity_b.torch[:, :2]), dim=1)

    # joint effort / smoothness
    joint_torques = torch.sum(
        torch.square(env._robot.actuators.applied_effort.torch[:, env._leg_torque_joint_ids]), dim=1
    )
    joint_accel = torch.sum(torch.square(data.joint_acc.torch[:, env._leg_acc_joint_ids]), dim=1)
    action_rate = torch.sum(torch.square(env._actions - env._previous_actions), dim=1)

    # ankle soft limits
    ankle_pos = joint_pos[:, env._ankle_joint_ids]
    ankle_limits = data.soft_joint_pos_limits.torch[:, env._ankle_joint_ids]
    joint_pos_limits = torch.sum(
        -(ankle_pos - ankle_limits[..., 0]).clip(max=0.0) + (ankle_pos - ankle_limits[..., 1]).clip(min=0.0), dim=1
    )

    # deviation from the default pose of joints not essential for walking
    def joint_deviation(joint_ids):
        return torch.sum(torch.abs(joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids]), dim=1)

    # feet: reward single-stance steps
    air_time = contact.current_air_time.torch[:, env._feet_sensor_ids]
    contact_time = contact.current_contact_time.torch[:, env._feet_sensor_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    feet_air_time = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    feet_air_time = torch.clamp(feet_air_time, max=cfg.feet_air_time_max) * moving

    # feet sliding while pressed on the ground
    feet_forces = contact.net_normal_forces_w_history.torch[:, :, env._feet_sensor_ids]
    feet_contact = feet_forces.norm(dim=-1).max(dim=1)[0] > cfg.feet_contact_force_threshold
    feet_vel = data.body_lin_vel_w.torch[:, env._feet_body_ids, :2]
    feet_slide = torch.sum(feet_vel.norm(dim=-1) * feet_contact, dim=1)

    startup = cfg.startup_training
    fallen_time = torch.zeros_like(lin_vel_error)
    if level3:
        # Only continuing worlds pay the time penalty. A.1 keeps its terminal cost.
        recovering = env._fallen & ~env._failed
        fallen_time = recovering.float()
        motion_scale = torch.where(recovering, cfg.fallen_motion_scale, 1.0)
        action_rate = action_rate * torch.where(recovering, cfg.fallen_action_scale, 1.0)
        joint_accel = joint_accel * motion_scale
        ang_vel_xy = ang_vel_xy * motion_scale
    if level3 and metrics is not None:
        metrics["fallen_fraction"] = env._fallen.float()
    base_height = upright_score = pitch_excess = torch.zeros_like(lin_vel_error)
    tracking_gate = 1.0
    if startup:
        pitch_ids = env._round_hip_joint_ids[::2]
        pitch = joint_pos[:, pitch_ids] - default_joint_pos[:, pitch_ids]
        base_height, upright_score, pitch_excess = startup_scores(
            env._pelvis_clearance if level3 else data.root_pos_w.torch[:, 2] - env._terrain.env_origins[:, 2],
            -data.projected_gravity_b.torch[:, 2],
            pitch[:, 0],
            pitch[:, 1],
        )
        tracking_gate = base_height * upright_score * ~env._failed
        if level3:
            tracking_gate = tracking_gate * ~env._fallen
            upright_score = upright_score * ~recovering

    arm_deviation = joint_deviation(env._arm_joint_ids)
    hip_deviation = joint_deviation(env._hip_joint_ids)
    torso_deviation = joint_deviation(env._torso_joint_ids)
    if level3:
        arm_deviation = arm_deviation * ~recovering
        hip_deviation = hip_deviation * motion_scale
        torso_deviation = torso_deviation * motion_scale
    if cfg.recovery_training:
        down = env._pedals.down
        pitch_excess = pitch_excess * ~down
        arm_deviation = arm_deviation * ~down
        ang_vel_xy = torch.where(down, 0.2 * ang_vel_xy, ang_vel_xy)
        tracking_gate = tracking_gate * ~down
    pedal_terms = pedal_scores(env, cfg, metrics) if cfg.bicycle_training else {}

    round_hip_motion = torch.zeros_like(lin_vel_error)
    round_hip_phase = torch.zeros_like(lin_vel_error)
    round_hip_reverse = torch.zeros_like(lin_vel_error)
    stance_wrong_way = torch.zeros_like(lin_vel_error)
    straight_hips = cfg.round_hip_clockwise and env.track.level.name == "LEVEL1"
    clockwise = straight_hips or (cfg.round_hip_clockwise and env.track.level.name == "LEVEL2")
    if (
        not cfg.bicycle_training
        and (not startup or straight_hips)
        and (cfg.round_hip_motion or cfg.round_hip_phase or clockwise)
        and env.track.level.name in ("LEVEL1", "LEVEL2")
    ):
        hip_ids = env._round_hip_joint_ids
        # Mirror the right roll axis so positive roll has the same meaning on either leg.
        scale = joint_pos.new_tensor(
            [
                [cfg.round_hip_pitch_radius, cfg.round_hip_roll_radius],
                [cfg.round_hip_pitch_radius, -cfg.round_hip_roll_radius],
            ]
        )
        angular_rate = 2.0 * torch.pi * joint_pos.new_tensor(
            [cfg.round_hip_left_frequency, cfg.round_hip_right_frequency]
        )
        offset = (joint_pos[:, hip_ids] - default_joint_pos[:, hip_ids]).reshape(-1, 2, 2) / scale
        velocity = data.joint_vel.torch[:, hip_ids].reshape(-1, 2, 2) / scale
        radius = offset.norm(dim=-1)
        direction = offset / radius.clamp_min(0.25).unsqueeze(-1)
        tangent = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
        if clockwise:
            # Horizontal pitch, vertical outward roll. Penalize each leg before averaging.
            tangent = -tangent
            signed_speed = (velocity * tangent).sum(dim=-1) / angular_rate
            enabled = moving & ~env._failed
            round_hip_reverse = (-signed_speed).clamp(0.0, 1.0).mean(dim=1) * enabled

            # A stance foot should travel backward relative to the pelvis along the command.
            heading = yaw_quat(data.root_quat_w.torch)[:, None, :].expand(-1, feet_vel.shape[1], -1)
            relative = data.body_lin_vel_w.torch[:, env._feet_body_ids, :3] - data.root_lin_vel_w.torch[:, None, :3]
            relative_xy = quat_apply_inverse(heading.contiguous(), relative)[..., :2]
            command_xy = torch.nn.functional.normalize(commands[:, :2], dim=1)
            forward = (relative_xy * command_xy[:, None, :]).sum(dim=-1)
            stance_wrong_way = (forward.clamp(0.0, 1.0) * feet_contact).sum(dim=1) * enabled
        speed_error = (velocity / angular_rate[:, None] - tangent).square().sum(dim=-1)
        radius_score = torch.exp(-4.0 * (radius - 1.0).square())
        upright = (-data.projected_gravity_b.torch[:, 2] - 0.5).clamp(0.0, 0.5) * 2.0
        active = upright * moving * ~env._failed
        motion_score = radius_score * torch.exp(-speed_error)
        if straight_hips:
            motion_score = clockwise_score(radius, signed_speed, speed_error)
            # Suppress in-place cycling. Use world forward speed, independent of yaw.
            active = active * (data.root_lin_vel_w.torch[:, 0] / env.race.speed[0].clamp_min(0.1)).clamp(0.0, 1.0)
            if metrics is not None:
                # Signed angular speed in turns/s, attenuated near the ellipse centre.
                hz = signed_speed * angular_rate / (2.0 * torch.pi * radius.clamp_min(0.25))
                metrics["hip_left_hz"] = hz[:, 0]
                metrics["hip_right_hz"] = hz[:, 1]
        elif clockwise:
            motion_score = motion_score * (signed_speed > 0.0)
        round_hip_motion = motion_score.mean(dim=1) * active
        phase_dot = (direction[:, 0] * direction[:, 1]).sum(dim=-1).clamp(-1.0, 1.0)
        round_hip_phase = (-phase_dot).clamp_min(0.0) * radius_score.prod(dim=1) * active
        if clockwise:
            round_hip_phase = round_hip_phase * (signed_speed > 0.0).all(dim=1)

    # Level 1 runs along world +X. Cap the speed incentive above the target.
    sprint_progress = torch.zeros_like(lin_vel_error)
    sprint_finish = torch.zeros_like(lin_vel_error)
    sprint_lateral = torch.zeros_like(lin_vel_error)
    sprint_heading = torch.zeros_like(lin_vel_error)
    if env.track.level.name == "LEVEL1":
        # Normalize against cruise speed, so yawing away cannot inflate progress.
        target_speed = env.race.speed[0].clamp_min(0.1)
        lateral = env._position()[:, 1]
        sprint_lateral = (lateral / 0.5).square() + data.root_lin_vel_w.torch[:, 1].square()
        sprint_heading = 1.0 - data.heading_w.torch.cos()
        forward_ratio = data.root_lin_vel_w.torch[:, 0] / target_speed
        sprint_progress = forward_ratio.clamp(-1.0, 1.0) * ~env._failed
        # Rewards are integrated over step_dt in the environment. Pay once at crossing.
        sprint_finish = env._finished.float() / env.step_dt

    level3_forward_speed = torch.zeros_like(lin_vel_error)
    overspeed = torch.zeros_like(lin_vel_error)
    if level3:
        speed, inside = env.race.lane_speed(env._position(), data.root_lin_vel_w.torch[:, :2])
        valid = inside & ~env._fallen & ~env._finished
        # Plateau at the tracking target. Faster motion cannot earn more speed credit.
        ceiling = target_xy[:, 0].clamp(0.0, cfg.level3_speed_cap)
        level3_forward_speed = torch.minimum(speed.clamp_min(-1.0), ceiling) * valid * accelerate
        overspeed = (speed - cfg.level3_speed_cap).clamp_min(0.0).square() * valid
        if metrics is not None:
            metrics["valid_forward_mps"] = speed.clamp_min(0.0) * valid
            metrics["lane_speed_mps"] = speed * inside
            metrics["target_error_xy"] = lin_vel_error.sqrt()

    pillar_proximity = torch.zeros_like(lin_vel_error)
    if cfg.pillar_proximity and env.race.pillar_bounds is not None:
        clearance = env.race.pillar_clearance(env._position(), data.root_lin_vel_w.torch[:, :2])
        # Clearance is measured from the root to the pillar footprint.
        pillar_proximity = (1.0 - clearance / cfg.pillar_clearance_m).clamp(0.0, 1.0).square()

    return {
        **pedal_terms,
        "base_height": base_height,
        "upright": upright_score,
        "hip_pitch_excess": pitch_excess,
        "termination": env._failed.float(),
        "fallen_time": fallen_time,
        "track_lin_vel_xy_exp": tracking_gate * torch.exp(-lin_vel_error / cfg.tracking_std**2),
        "track_ang_vel_z_exp": tracking_gate * torch.exp(-yaw_rate_error / cfg.tracking_std**2),
        "ang_vel_xy_l2": ang_vel_xy,
        "flat_orientation_l2": flat_orientation,
        "dof_torques_l2": joint_torques,
        "dof_acc_l2": joint_accel,
        "action_rate_l2": action_rate,
        "dof_pos_limits": joint_pos_limits,
        "joint_deviation_hip": hip_deviation,
        "joint_deviation_arms": arm_deviation,
        "joint_deviation_fingers": joint_deviation(env._finger_joint_ids),
        "joint_deviation_torso": torso_deviation,
        "feet_air_time": feet_air_time,
        "feet_slide": feet_slide,
        "sprint_progress": sprint_progress,
        "sprint_finish": sprint_finish,
        "sprint_lateral": sprint_lateral,
        "sprint_heading": sprint_heading,
        "pillar_proximity": pillar_proximity,
        "level3_forward_speed": level3_forward_speed,
        "level3_overspeed": overspeed,
        "round_hip_motion": round_hip_motion,
        "round_hip_phase": round_hip_phase,
        "round_hip_reverse": round_hip_reverse,
        "stance_wrong_way": stance_wrong_way,
    }
    # ==================== TODO: END ====================
