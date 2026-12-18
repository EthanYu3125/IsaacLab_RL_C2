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
    termination = -200.0
    obstacle_collision = -15.0
    terrain_pass_bonus = 40.0
    pillar_pass_bonus = 80.0
    pillar_row_pass_bonus = 20.0
    track_lin_vel_xy_exp = 5
    track_ang_vel_z_exp = 7.5
    ang_vel_xy_l2 = -0.5
    flat_orientation_l2 = -3
    torso_backward_lean_l2 = -2.0
    torso_heading_error_l2 = -2.5
    torso_lateral_lean_l2 = -3.0
    dof_torques_l2 = -1.5e-7
    dof_acc_l2 = -1.25e-7
    action_rate_l2 = -0.01
    dof_pos_limits = -1.0
    joint_deviation_hip = -0.001
    joint_deviation_arms = -0.001
    joint_deviation_fingers = -0.0
    joint_deviation_torso = -0.001
    feet_air_time = 0.25
    feet_slide = -0.1

    # Weights for progress per meter, event bonuses, and penalties per second.
    forward_progress = 6
    level3_forward_progress = 8  # Points per metre of valid Level 3 progress.
    finish_bonus = 1000.0
    both_feet_airborne = -0.1
    prolonged_double_support = -0.5
    double_support_grace_steps = 10
    standstill = -3.0
    alternating_touchdown = 0.8
    level3_alternating_touchdown = 1.0  # The gait tracker reports points per confirmed step.
    forward_swing_progress = 3.0  # Maximum points per metre of forward travel while swinging.
    prolonged_same_support = -0.08  # Maximum penalty per policy step.
    overspeed_l2 = -0.20  # Level 3 maximum penalty per policy step.
    swing_clearance_l2 = -0.06  # Level 3 maximum penalty per policy step.
    underpace_l2 = -0.10  # Level 3 maximum penalty per policy step.
    rapid_short_touchdown = -0.04  # Per rapid short landing on a straight.
    terrain_foothold = 0.20  # Per cleared swing followed by stable support.
    straight_short_stride_l2 = -0.06  # Maximum penalty per measured straight landing.
    sustained_torso_lean_l2 = -0.10  # Maximum penalty per policy step before posture scaling.
    straight_lateral_drift_l2 = -0.08  # Maximum penalty per policy step for uncommanded sideways travel.
    swing_foot_forward = 0.1
    stance_foot_backward = 0.05
    swing_foot_forward_relative = 0.05
    swing_foot_speed_cap = 1.0  # m/s projected along the translation command
    relative_foot_speed_cap = 1.0  # m/s along the torso's forward axis
    forward_progress_max_stride = 0.5  # m, same-foot stride cap for alternating_touchdown
    straight_stride_min = 0.30  # m between successive landings of the same foot.
    straight_speed_tracking_std = 0.25  # m/s, Level 3 straight forward-velocity error scale.
    posture_scale_at_finish = 0.35  # Fraction of posture correction retained after one full lap.
    standstill_speed_threshold = 0.1  # m/s
    sprint_tracking_std_xy = 0.5  # m/s
    sprint_tracking_std_yaw = 0.5  # rad/s

    # term parameters
    torso_backward_lean_free_angle = math.radians(10.0)  # rad
    torso_heading_free_angle = math.radians(10.0)  # rad
    torso_lateral_lean_free_angle = math.radians(5.0)  # rad
    torso_corner_lean_extra_max = math.radians(5.0)  # rad
    tracking_std = 0.5  # velocity error at which the tracking rewards drop to exp(-1)
    feet_air_time_max = 0.4  # [s], single-stance time rewarded per step
    feet_contact_force_threshold = 1.0  # [N], a foot pushing harder than this counts as touching the ground
    # ==================== TODO: END ====================


def velocity_command_errors(env: HumanoidGaitRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Planar error in the robot's yaw frame and yaw-rate error in the world frame."""
    data = env._robot.data
    vel_yaw = quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch[:, :3])
    return env._commands[:, :2] - vel_yaw[:, :2], env._commands[:, 2] - data.root_ang_vel_w.torch[:, 2]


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
    yaw_rate_error = yaw_delta.square()
    data = env._robot.data
    planar_velocity = data.root_lin_vel_w.torch[:, :2]
    level3 = env.track.level == RaceLevel.LEVEL3
    forward_speed = (
        planar_velocity[:, 0]
        if env.track.level == RaceLevel.LEVEL1
        else (planar_velocity * env.race.course_tangent).sum(dim=1)
    )
    if level3:
        in_pillars = env.race.in_pillars
        cautious = env.race.cautious_pace
        target_speed = env.race.reward_forward_speed
        upper_speed = target_speed + torch.where(cautious, 0.0, 0.20)
        speed_error = (target_speed - forward_speed).clamp_min(0.0) + (forward_speed - upper_speed).clamp_min(0.0)
        forward_std = torch.where(cautious, cfg.tracking_std, cfg.straight_speed_tracking_std)
        lateral_error = lin_delta[:, 1].masked_fill(in_pillars, 0.0)
        lin_tracking_error = (speed_error / forward_std).square() + (lateral_error / cfg.tracking_std).square()
        yaw_rate_error = yaw_rate_error.masked_fill(in_pillars, 0.0)
    else:
        lin_vel_error = lin_delta.square().sum(dim=1)
        lin_tracking_error = lin_vel_error / cfg.tracking_std**2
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

    # deviation from the default pose of joints not essential for walking
    def joint_deviation(joint_ids):
        return torch.sum(torch.abs(joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids]), dim=1)

    common = {
        "dof_torques_l2": joint_torques,
        "dof_acc_l2": joint_accel,
        "action_rate_l2": action_rate,
        "dof_pos_limits": joint_pos_limits,
    }
    finger_deviation = joint_deviation(env._finger_joint_ids)

    contact = env._contact_sensor.data
    commands = env._commands
    command_speed = torch.linalg.norm(commands[:, :2], dim=1)
    moving = command_speed > 0.1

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
    tracking_pose = (moving | (commands[:, 2].abs() > 0.1)) & ~env._failure_active
    tracking_heading = tracking_pose & ~in_pillars if level3 else tracking_pose

    # feet sliding while pressed on the ground
    feet_forces = contact.net_normal_forces_w_history.torch[:, :, env._feet_sensor_ids]
    feet_contact = feet_forces.norm(dim=-1).max(dim=1)[0] > cfg.feet_contact_force_threshold
    feet_vel_w = data.body_lin_vel_w.torch[:, env._feet_body_ids]
    feet_slide = torch.sum(feet_vel_w[..., :2].norm(dim=-1) * feet_contact, dim=1)

    rewards = {
        "termination": env._failed.float(),
        "track_lin_vel_xy_exp": torch.exp(-lin_tracking_error),
        "track_ang_vel_z_exp": torch.exp(-yaw_rate_error / cfg.tracking_std**2),
        "ang_vel_xy_l2": ang_vel_xy,
        "flat_orientation_l2": flat_orientation,
        "torso_backward_lean_l2": backward_lean,
        "torso_heading_error_l2": torch.where(tracking_heading, heading_excess.clamp(0.0, 2.0).square(), 0.0),
        "torso_lateral_lean_l2": torch.where(tracking_pose, lateral_excess.clamp(0.0, 2.0).square(), 0.0),
        **common,
        "joint_deviation_hip": joint_deviation(env._hip_joint_ids),
        "joint_deviation_arms": joint_deviation(env._arm_joint_ids),
        "joint_deviation_fingers": finger_deviation,
        "joint_deviation_torso": joint_deviation(env._torso_joint_ids),
        "feet_slide": feet_slide,
    }
    if level3:
        forward_requested = commands[:, 0] > 0.1
        straight = ~cautious & forward_requested & ~env._failure_active
        pace_ratio = forward_speed / target_speed
        turn_credit = torch.where(forward_requested, (pace_ratio / 0.35).clamp(0.0, 1.0), 1.0)
        rewards["track_ang_vel_z_exp"] = rewards["track_ang_vel_z_exp"] * turn_credit.masked_fill(in_pillars, 0.0)
        cautious_underpace = (1.0 - pace_ratio / 0.65).clamp(0.0, 1.0).square()
        straight_underpace = ((0.90 - pace_ratio) / 0.45).clamp(0.0, 1.0)
        underpace = torch.where(cautious, cautious_underpace, straight_underpace)
        rewards["underpace_l2"] = underpace.masked_fill(~forward_requested | env._failure_active, 0.0) / env.step_dt
        rewards["obstacle_collision"] = env._new_obstacle_collision.float() / env.step_dt
        rewards["terrain_pass_bonus"] = env.race.terrain_passes.float() / env.step_dt
        rewards["pillar_pass_bonus"] = env.race.pillar_passed.float() / env.step_dt
        rewards["pillar_row_pass_bonus"] = env.race.pillar_rows_passed.float() / env.step_dt
    # Distance and finish are event amounts. Undo the aggregate time-step multiplier.
    distance = env.race.forward_progress
    if level3:
        distance = torch.minimum(distance, target_speed * env.step_dt)
    else:
        error = lin_vel_error / cfg.sprint_tracking_std_xy**2 + yaw_rate_error / cfg.sprint_tracking_std_yaw**2
        distance = distance * (-error).exp().nan_to_num(nan=0.0)
    progress_distance = distance * torch.where(cautious, 1.0, 1.25) if level3 else distance
    rewards["forward_progress"] = progress_distance / env.step_dt
    elapsed_time = env.episode_length_buf.clamp_min(1) * env.step_dt
    rewards["finish_bonus"] = env._finished.float() * (env.track.timeout / elapsed_time) / env.step_dt
    support = env._touchdowns.support
    rewards["both_feet_airborne"] = (~support.any(dim=1)).float()
    support_steps = env._touchdowns.double_support_steps
    rewards["prolonged_double_support"] = (support_steps > cfg.double_support_grace_steps).float()
    if level3:
        touchdown = env._touchdowns
        interval = touchdown.landing_interval_steps * env.step_dt
        gait = env._forward_steps
        rewards["alternating_touchdown"] = gait.landing_points / env.step_dt
        swing_scale = torch.where(cautious, 1.0, 4.0 / 3.0)
        rewards["forward_swing_progress"] = distance * gait.swing_score * swing_scale / env.step_dt
        grace = torch.where(cautious, 0.60, 0.45)
        ramp = torch.where(cautious, 0.35, 0.30)
        held = ((gait.same_support_seconds - grace) / ramp).clamp(0.0, 1.0)
        rewards["prolonged_same_support"] = held / env.step_dt
        rapid = (~cautious) & forward_requested & (interval < 0.18 - 1e-6)
        short = touchdown.measured_landings & (touchdown.landing_strides < 0.18)
        rewards["rapid_short_touchdown"] = (rapid[:, None] & short).sum(dim=1) / env.step_dt
        short_stride = ((cfg.straight_stride_min - touchdown.landing_strides) / 0.18).clamp(0.0, 1.0).square()
        scored_landing = touchdown.measured_landings & (straight & (forward_speed >= 0.25))[:, None]
        rewards["straight_short_stride_l2"] = short_stride.masked_fill(~scored_landing, 0.0).sum(dim=1) / env.step_dt

        lean = ((env._torso_roll_average.abs() - math.radians(3.0)) / math.radians(9.0)).clamp(0.0, 1.0).square()
        rewards["sustained_torso_lean_l2"] = lean.masked_fill(~straight, 0.0) / env.step_dt
        tangent_x, tangent_y = env.race.course_tangent.unbind(dim=1)
        normal_speed = tangent_x * planar_velocity[:, 1] - tangent_y * planar_velocity[:, 0]
        yaw = data.heading_w.torch
        commanded_normal = commands[:, 1] * (tangent_x * yaw.cos() + tangent_y * yaw.sin())
        lateral = (((normal_speed - commanded_normal).abs() - 0.12) / 0.38).clamp(0.0, 1.0).square()
        rewards["straight_lateral_drift_l2"] = lateral.masked_fill(~straight, 0.0) / env.step_dt

        lap_fraction = (env.race.valid_distance / env.track.length).clamp(0.0, 1.0)
        posture_scale = 1.0 - (1.0 - cfg.posture_scale_at_finish) * lap_fraction
        for name in (
            "ang_vel_xy_l2",
            "flat_orientation_l2",
            "torso_backward_lean_l2",
            "torso_heading_error_l2",
            "torso_lateral_lean_l2",
            "joint_deviation_hip",
            "joint_deviation_arms",
            "joint_deviation_fingers",
            "joint_deviation_torso",
            "sustained_torso_lean_l2",
        ):
            rewards[name] *= posture_scale
        rewards["terrain_foothold"] = gait.cleared_landings / env.step_dt
        speed_limit = target_speed + torch.where(cautious, 0.10, 0.20)
        speed_excess = ((forward_speed - speed_limit) / 0.40).clamp(0.0, 1.0)
        rewards["overspeed_l2"] = speed_excess.square() / env.step_dt
        clearance_deficit = ((0.04 - env._swing_clearance) / 0.12).clamp(0.0, 1.0)
        rewards["swing_clearance_l2"] = clearance_deficit.square().amax(dim=1) / env.step_dt
        return rewards

    stride = env._touchdowns.forward_step_length.clamp_max(cfg.forward_progress_max_stride)
    planar_speed = torch.linalg.norm(planar_velocity, dim=1)
    rewards["standstill"] = (moving & (planar_speed < cfg.standstill_speed_threshold)).float()
    rewards["alternating_touchdown"] = stride.masked_fill(~(forward_speed > 0.0), 0.0) / env.step_dt

    air_time = contact.current_air_time.torch[:, env._feet_sensor_ids]
    contact_time = contact.current_contact_time.torch[:, env._feet_sensor_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = in_contact.sum(dim=1) == 1
    feet_air_time = torch.where(single_stance[:, None], in_mode_time, 0.0).amin(dim=1)
    rewards["feet_air_time"] = feet_air_time.clamp_max(cfg.feet_air_time_max) * moving

    # Compare the swing foot's motion and the translation command in the same yaw frame.
    feet_vel_yaw = quat_apply_inverse(yaw_quat(data.root_quat_w.torch)[:, None], feet_vel_w)[..., :2]
    command_direction = commands[:, :2] / command_speed.clamp_min(0.1)[:, None]
    along_command = (feet_vel_yaw * command_direction[:, None]).sum(dim=-1)
    swing_speed = along_command.masked_fill(support, 0.0).amax(dim=1)
    active = moving & ~(env._failure_active | env._fence_contact_active)
    rewards["swing_foot_forward"] = swing_speed.clamp(0.0, cfg.swing_foot_speed_cap) * active

    # Measure each foot against the torso in the horizontal plane during single support.
    torso_vel_w = data.body_lin_vel_w.torch[:, env._torso_body_id]
    torso_yaw = yaw_quat(torso_quat)
    relative_x = quat_apply_inverse(torso_yaw[:, None], feet_vel_w - torso_vel_w[:, None])[..., 0]
    single_support = active & (support[:, 0] ^ support[:, 1])
    stance_speed = (-relative_x).masked_fill(~support, 0.0).amax(dim=1)
    relative_swing_speed = relative_x.masked_fill(support, 0.0).amax(dim=1)
    # Limit stance credit to forward torso motion so sliding a planted foot back cannot add reward.
    torso_forward = quat_apply_inverse(torso_yaw, torso_vel_w)[:, 0].clamp(0.0, cfg.relative_foot_speed_cap)
    rewards["stance_foot_backward"] = torch.minimum(stance_speed, torso_forward) * single_support
    rewards["swing_foot_forward_relative"] = (
        relative_swing_speed.clamp(0.0, cfg.relative_foot_speed_cap) * single_support
    )
    return rewards
    # ==================== TODO: END ====================
