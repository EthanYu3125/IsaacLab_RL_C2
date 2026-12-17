# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward design for the G1 gait task: weights and computation of every reward term live in this file.

Each step, :func:`compute_rewards` returns one raw value per term. The environment multiplies each value
by the weight of the same name in :class:`RewardsCfg` and by ``step_dt``, then sums them into the reward.

Edit only the blocks framed by ``TODO: EDIT BELOW`` and ``TODO: END``.

All levels share gait, command tracking, course progress and finish rewards.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, wrap_to_pi, yaw_quat

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel

if TYPE_CHECKING:
    from .env import HumanoidGaitRlEnv


@configclass
class RewardsCfg:
    """Reward weights, one per term name returned by :func:`compute_rewards`, and the term parameters."""

    # ==================== TODO: EDIT BELOW (reward weights and parameters) ====================
    # weights: positive encourages the behavior, negative penalizes it, zero disables the term
    termination = -100.0  # Base penalty for the first failure in an episode, before the distance discount.
    obstacle_collision = -10.0
    track_lin_vel_y_exp = 10.0
    track_ang_vel_z_exp = 15.0
    sideways_command_error = -2.0
    turning_command_error = -3.0
    ang_vel_xy_l2 = -0.01
    flat_orientation_l2 = -0.5
    torso_backward_lean_l2 = -3.0
    torso_heading_error_l2 = -1.5
    torso_lateral_lean_l2 = -3.0
    dof_torques_l2 = -1.5e-7
    dof_acc_l2 = -1.25e-9
    action_rate_l2 = -0.0001
    dof_pos_limits = -0.0001
    joint_deviation_hip = -0.0001
    joint_deviation_arms = -0.0001
    joint_deviation_torso = -0.0001
    feet_air_time = 0.25
    feet_slide = -0.3
    feet_toe_out_l2 = -1.0
    feet_toe_first_l2 = -0.15
    upright_height = 0
    knee_ground_contact = -0.5

    # Weights for command tracking, event bonuses, and penalties.
    forward_progress = 10
    course_progress = 10.0  # Points per metre, up to the distance commanded per step.
    finish_bonus = 800.0
    terrain_pass_bonus = 100.0
    pillar_pass_bonus = 200.0
    pillar_row_pass_bonus = 50.0
    both_feet_airborne = 0
    prolonged_double_support = 0
    double_support_grace_steps = 2.0
    standstill = -0.5  # Penalty per policy step.
    overspeed_l2 = -0.30  # Maximum penalty per policy step on Level 3.
    fence_proximity_l2 = -0.20  # Maximum penalty per policy step on Level 3 outside pillars.
    ankle_target_excess_l2 = -0.05  # Upper bound on the magnitude of the penalty per policy step.
    push_recovery_bonus = 3.0
    same_leading_foot_l2 = 0
    swing_hip_flexion = 0
    alternating_touchdown = 5.0
    relative_foot_speed_cap = 1.0  # m/s along the torso's forward axis
    forward_progress_max_stride = 0.5  # m, same-foot stride cap for alternating_touchdown
    standstill_speed_threshold = 0.1  # m/s
    pillar_tracking_scale = 0.0  # Sideways and yaw tracking in unguided pillar sections.
    gait_min_forward_speed = 0.3  # m/s
    gait_max_yaw_rate = 0.35  # rad/s
    gait_lead_separation = 0.10  # m
    gait_lead_grace = 0.60  # s
    gait_lead_full_penalty = 1.00  # s
    hip_flexion_speed_cap = 1.0  # rad/s

    # term parameters
    fence_proximity_margin = 0.8  # m, measured inward from the edge of each lane.
    ankle_target_error_tolerance = 1.0  # rad, target minus measured joint position.
    ankle_target_error_scale = 10.0  # rad, keeps the penalty graded for large target errors.
    torso_backward_lean_free_angle = math.radians(10.0)  # rad
    torso_heading_free_angle = math.radians(10.0)  # rad
    torso_lateral_lean_free_angle = math.radians(5.0)  # rad
    torso_corner_lean_extra_max = math.radians(5.0)  # rad
    tracking_std = 0.5  # linear velocity error (m/s) at which tracking drops to exp(-1)
    yaw_tracking_std = 1.0  # yaw-rate error (rad/s) at which tracking drops to exp(-1)
    sideways_error_tolerance = 0.15  # m/s
    turning_error_tolerance = 0.15  # rad/s
    feet_air_time_max = 0.4  # [s], single-stance time rewarded per step
    feet_contact_force_threshold = 1.0  # [N], a foot pushing harder than this counts as touching the ground
    knee_ground_force_threshold = 1.0  # N, after excluding pillar and fence contacts
    # ==================== TODO: END ====================


def velocity_command_errors(env: HumanoidGaitRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Planar error in the robot's yaw frame and yaw-rate error in the world frame."""
    data = env._robot.data
    vel_yaw = quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch[:, :3])
    return env._commands[:, :2] - vel_yaw[:, :2], env._commands[:, 2] - data.root_ang_vel_w.torch[:, 2]


def finish_bonus_scale(env: HumanoidGaitRlEnv) -> torch.Tensor:
    elapsed = env.episode_length_buf.clamp_min(1) * env.step_dt
    return env._finished * (env.track.timeout / elapsed)


def compute_rewards(
    env: HumanoidGaitRlEnv,
    cfg: RewardsCfg,
    *,
    command_errors: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Raw value of every reward term.

    Returns ``{term name: tensor of shape (num_envs,)}``; every name needs a weight in :class:`RewardsCfg`.
    Only read from ``env``: writing to it changes the task itself.
    """
    # ==================== TODO: EDIT BELOW (reward terms) ====================
    lin_delta, yaw_delta = velocity_command_errors(env) if command_errors is None else command_errors
    planar_squared_error = lin_delta.square()
    forward_error, sideways_error = planar_squared_error.unbind(dim=1)
    yaw_rate_error = yaw_delta.square()
    data = env._robot.data
    joint_pos = data.joint_pos.torch
    default_joint_pos = data.default_joint_pos.torch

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
    ankle_target = env._processed_actions[:, env._ankle_joint_ids]
    ankle_target_excess = ((ankle_target - ankle_pos).abs() - cfg.ankle_target_error_tolerance).clamp_min(0.0)
    # A bounded curve with no flat region above the tolerance.
    ankle_target_score = (2.0 / math.pi) * (ankle_target_excess / cfg.ankle_target_error_scale).atan()

    # deviation from the default pose of joints not essential for walking
    def joint_deviation(joint_ids):
        return torch.sum(torch.abs(joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids]), dim=1)

    common = {
        "dof_torques_l2": joint_torques,
        "dof_acc_l2": joint_accel,
        "action_rate_l2": action_rate,
        "dof_pos_limits": joint_pos_limits,
        "ankle_target_excess_l2": ankle_target_score.square().mean(dim=1) / env.step_dt,
    }
    contact = env._contact_sensor.data
    commands = env._commands
    command_speed = torch.linalg.norm(commands[:, :2], dim=1)
    moving = command_speed > 0.1
    tracking_requested = moving | (commands[:, 2].abs() > 0.1)
    blocked = env._failed | env._failure_active | env._fence_contact_active | env._pillar_contact_active
    in_pillars = env.race.in_pillars
    unguided_pillars = in_pillars & ~env.race.pillar_guidance_active
    directional_scale = torch.where(unguided_pillars, cfg.pillar_tracking_scale, 1.0)
    directional_scale = directional_scale.masked_fill(~tracking_requested | blocked, 0.0)

    def command_penalty(target, error, tolerance):
        actual = target - error
        opposite = (target.abs() > tolerance) & (target.sign() * actual < -tolerance)
        return (error.abs() > tolerance).float() + 2.0 * opposite

    sideways_penalty = command_penalty(commands[:, 1], lin_delta[:, 1], cfg.sideways_error_tolerance)
    turning_penalty = command_penalty(commands[:, 2], yaw_delta, cfg.turning_error_tolerance)

    ang_vel_xy = torch.sum(torch.square(data.root_ang_vel_b.torch[:, :2]), dim=1)
    flat_orientation = torch.sum(torch.square(data.projected_gravity_b.torch[:, :2]), dim=1)

    torso_quat = data.body_quat_w.torch[:, env._torso_body_id]
    qx, qy, qz, qw = torso_quat.unbind(dim=-1)
    # The forward axis of the torso points up when it leans backward (xyzw quaternion).
    forward_z = 2.0 * (qx * qz - qy * qw)
    backward_angle = forward_z.clamp(-1.0, 1.0).asin()
    backward_excess = (backward_angle - cfg.torso_backward_lean_free_angle) / math.radians(10.0)
    backward_lean = backward_excess.clamp(0.0, 2.0).square()

    # Measure the torso itself, including rotation relative to the pelvis.
    torso_heading = torch.atan2(2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qy.square() + qz.square()))
    if env.track.level == RaceLevel.LEVEL1:
        heading_error = torso_heading
    else:
        tangent_x, tangent_y = env.race.course_tangent.unbind(dim=1)
        heading_error = wrap_to_pi(torso_heading - torch.atan2(tangent_y, tangent_x))
    heading_excess = (heading_error.abs() - cfg.torso_heading_free_angle) / math.radians(20.0)

    lateral_z = 2.0 * (qy * qz + qx * qw)
    up_z = 1.0 - 2.0 * (qx.square() + qy.square())
    torso_roll = torch.atan2(lateral_z, up_z)
    # Turning allows extra bank proportional to the commanded lateral acceleration.
    corner_lean = (command_speed * commands[:, 2].abs() / 9.81).atan().clamp_max(cfg.torso_corner_lean_extra_max)
    lateral_excess = (torso_roll.abs() - cfg.torso_lateral_lean_free_angle - corner_lean) / math.radians(10.0)
    tracking_pose = tracking_requested & ~env._failure_active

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
    feet_vel_w = data.body_lin_vel_w.torch[:, env._feet_body_ids]
    feet_slide = torch.sum(feet_vel_w[..., :2].norm(dim=-1) * feet_contact, dim=1)

    completion = (env.race.farthest_valid_progress / env.track.length).clamp(0.0, 1.0)
    failure_scale = 1.0 - 0.8 * completion
    rewards = {
        "termination": env._termination_penalty_due * failure_scale / env.step_dt,
        "obstacle_collision": env._new_obstacle_collision.float() / env.step_dt,
        "track_lin_vel_y_exp": torch.exp(-sideways_error / cfg.tracking_std**2) * directional_scale,
        "track_ang_vel_z_exp": torch.exp(-yaw_rate_error / cfg.yaw_tracking_std**2) * directional_scale,
        "sideways_command_error": sideways_penalty.masked_fill(in_pillars, 0.0),
        "turning_command_error": turning_penalty.masked_fill(in_pillars, 0.0),
        "ang_vel_xy_l2": ang_vel_xy,
        "flat_orientation_l2": flat_orientation,
        "torso_backward_lean_l2": backward_lean,
        "torso_heading_error_l2": torch.where(
            tracking_pose & ~in_pillars, heading_excess.clamp(0.0, 2.0).square(), 0.0
        ),
        "torso_lateral_lean_l2": torch.where(tracking_pose, lateral_excess.clamp(0.0, 2.0).square(), 0.0),
        **common,
        "joint_deviation_hip": joint_deviation(env._hip_joint_ids),
        "joint_deviation_arms": joint_deviation(env._arm_joint_ids),
        "joint_deviation_torso": joint_deviation(env._torso_joint_ids),
        "feet_air_time": feet_air_time,
        "feet_slide": feet_slide,
    }
    # Event amounts undo the aggregate time-step multiplier.
    rewards["finish_bonus"] = finish_bonus_scale(env) / env.step_dt
    rewards["terrain_pass_bonus"] = env.race.terrain_passes.float() / env.step_dt
    rewards["pillar_pass_bonus"] = env.race.pillar_passed.float() / env.step_dt
    rewards["pillar_row_pass_bonus"] = env.race.pillar_rows_passed.float() / env.step_dt
    support = env._touchdowns.support
    left_support, right_support = support.unbind(dim=1)
    stance_height = data.body_pos_w.torch[:, env._feet_body_ids, 2].masked_fill(~support, 0.0)
    support_count = support.sum(dim=1)
    mean_foot_height = stance_height.sum(dim=1) / support_count.clamp_min(1)
    pelvis_height = data.body_pos_w.torch[:, env._pelvis_body_id, 2] - mean_foot_height
    height_score = ((pelvis_height - 0.42) / (0.68 - 0.42)).clamp(0.0, 1.0)
    upright_score = ((up_z - 0.85) / 0.15).clamp(0.0, 1.0)
    grounded_upright = (support_count > 0) & ~env._knee_on_ground & ~env._failure_active
    rewards["upright_height"] = (height_score * upright_score).masked_fill(~grounded_upright, 0.0)
    rewards["knee_ground_contact"] = env._knee_on_ground.float() / env.step_dt
    rewards["both_feet_airborne"] = (~support.any(dim=1)).float()
    support_steps = env._touchdowns.double_support_steps
    rewards["prolonged_double_support"] = (support_steps > cfg.double_support_grace_steps).float()
    planar_velocity = data.root_lin_vel_w.torch[:, :2]
    planar_speed = torch.linalg.norm(planar_velocity, dim=1)
    rewards["standstill"] = (moving & (planar_speed < cfg.standstill_speed_threshold)).float() / env.step_dt
    if env.track.level == RaceLevel.LEVEL1:
        forward_speed = planar_velocity[:, 0]
    else:
        forward_speed = (planar_velocity * env.race.course_tangent).sum(dim=1)
    tracking_error = forward_error / cfg.tracking_std**2
    tracking = torch.where(in_pillars, commands[:, 0].abs() > 0.1, tracking_requested)
    tracking_score = torch.exp(-tracking_error).masked_fill(~tracking | blocked, 0.0)
    rewards["forward_progress"] = tracking_score
    max_progress = commands[:, 0].clamp_min(0.0) * env.step_dt
    rewards["course_progress"] = torch.minimum(env.race.forward_progress, max_progress) / env.step_dt
    # A long stride earns full credit when the robot follows the forward speed command.
    stride = env._touchdowns.forward_step_length.clamp_max(cfg.forward_progress_max_stride)
    stride = stride.masked_fill(~(forward_speed > 0.0), 0.0)
    rewards["alternating_touchdown"] = stride * tracking_score / env.step_dt
    if env.track.level == RaceLevel.LEVEL3:
        speed_excess = forward_speed - commands[:, 0]
        overspeed = ((speed_excess - 0.5) / (1.0 - 0.5)).clamp(0.0, 1.0).square()
        rewards["overspeed_l2"] = overspeed / env.step_dt
        race = env.race
        # Reconstruct the centerline point from the station already projected this step.
        station = race._previous_station
        valid_station = station.isfinite()
        num_segments = len(race.center)
        segment_position = (station.masked_fill(~valid_station, 0.0) / race.ds).remainder(num_segments)
        segment = segment_position.long().remainder(num_segments)
        fraction = (segment_position - segment_position.floor()).unsqueeze(-1)
        start = race._route_centers[race._route, segment]
        delta = race._segment_delta[race._route, segment]
        offset = (race.previous - start - fraction * delta).norm(dim=1)
        clearance = race.half_widths - offset
        proximity = (1.0 - clearance / cfg.fence_proximity_margin).clamp(0.0, 1.0).square()
        rewards["fence_proximity_l2"] = proximity.masked_fill(in_pillars | ~valid_station, 0.0) / env.step_dt
    else:
        rewards["overspeed_l2"] = torch.zeros_like(forward_speed)
        rewards["fence_proximity_l2"] = torch.zeros_like(forward_speed)
    rewards["push_recovery_bonus"] = (
        env._push_recovery.awarded.float() / env.step_dt
        if env._push_recovery is not None
        else torch.zeros_like(forward_speed)
    )

    active = moving & ~(env._failure_active | env._fence_contact_active | env._pillar_contact_active)

    fx, fy, fz, fw = data.body_quat_w.torch[:, env._feet_body_ids].unbind(dim=-1)
    foot_forward = torch.stack(
        (1.0 - 2.0 * (fy.square() + fz.square()), 2.0 * (fx * fy + fz * fw), 2.0 * (fx * fz - fy * fw)), dim=-1
    )
    foot_yaw = torch.atan2(foot_forward[..., 1], foot_forward[..., 0])
    loaded = active[:, None] & support
    travel_yaw = torch.atan2(planar_velocity[:, 1], planar_velocity[:, 0])
    toe_angle = wrap_to_pi(foot_yaw - travel_yaw[:, None]).abs()
    toe_deviation = ((toe_angle - math.radians(10.0)) / math.radians(20.0)).clamp(0.0, 1.0).square()
    loaded_while_travelling = loaded & (planar_speed >= cfg.standstill_speed_threshold)[:, None]
    rewards["feet_toe_out_l2"] = toe_deviation.masked_fill(~loaded_while_travelling, 0.0).amax(dim=1)

    foot_force = contact.net_normal_forces_w.torch[:, env._feet_sensor_ids]
    surface_normal = foot_force / foot_force.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    foot_pitch_sine = (foot_forward * surface_normal).sum(dim=-1)
    toe_or_heel_first = foot_pitch_sine.abs() > math.sin(math.radians(12.0))
    early_support = loaded & (contact_time > 0.0) & (contact_time <= 0.10) & (surface_normal[..., 2] >= 0.7)
    rewards["feet_toe_first_l2"] = (toe_or_heel_first & early_support).any(dim=1).float() / env.step_dt

    # Measure each foot against the torso in the horizontal plane during single support.
    torso_vel_w = data.body_lin_vel_w.torch[:, env._torso_body_id]
    torso_yaw = yaw_quat(torso_quat)
    relative_x = quat_apply_inverse(torso_yaw[:, None], feet_vel_w - torso_vel_w[:, None])[..., 0]
    single_support = active & (left_support ^ right_support)
    lead_seconds = env._touchdowns.same_lead_steps * env.step_dt
    lead_fraction = (lead_seconds - cfg.gait_lead_grace) / (cfg.gait_lead_full_penalty - cfg.gait_lead_grace)
    rewards["same_leading_foot_l2"] = lead_fraction.clamp(0.0, 1.0).square()
    # G1's +Y hip pitch rotates the hanging thigh backward. Negative pitch rate flexes it forward.
    hip_flexion = -data.joint_vel.torch[:, env._hip_pitch_joint_ids] / cfg.hip_flexion_speed_cap
    foot_advance = relative_x / cfg.relative_foot_speed_cap
    swing_drive = hip_flexion.clamp(0.0, 1.0) * foot_advance.clamp(0.0, 1.0)
    rewards["swing_hip_flexion"] = swing_drive.masked_fill(support, 0.0).amax(dim=1) * (
        single_support & env._touchdowns.forward_gait
    )
    return rewards
    # ==================== TODO: END ====================
