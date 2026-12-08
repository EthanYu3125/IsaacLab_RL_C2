# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward design for the G1 gait task: weights and computation of every reward term live in this file.

Each step, :func:`compute_rewards` returns one raw value per term. The environment multiplies each value
by the weight of the same name in :class:`RewardsCfg`. Continuous terms are integrated over ``step_dt``.

Edit only the blocks framed by ``TODO: EDIT BELOW`` and ``TODO: END``.

The default terms and weights follow Isaac Lab's G1 rough-terrain velocity task.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from Miislab_humanoid_gait_RL.assets.g1_crawl import SUPPORT_RADIUS

if TYPE_CHECKING:
    from .env import HumanoidGaitRlEnv


CRAWL_TERMINAL_TERMS = frozenset(("crawl_finish", "crawl_failure"))


@configclass
class RewardsCfg:
    """Reward weights, one per term name returned by :func:`compute_rewards`, and the term parameters."""

    # ==================== TODO: EDIT BELOW (reward weights and parameters) ====================
    # weights: positive encourages the behavior, negative penalizes it, zero disables the term
    termination = -200.0
    track_lin_vel_xy_exp = 1.0
    track_ang_vel_z_exp = 2.0
    ang_vel_xy_l2 = -0.05
    flat_orientation_l2 = -1.0
    dof_torques_l2 = -1.5e-7
    dof_acc_l2 = -1.25e-7
    action_rate_l2 = -0.005
    dof_pos_limits = -1.0
    joint_deviation_hip = -0.1
    joint_deviation_arms = -0.1
    joint_deviation_fingers = -0.05
    joint_deviation_torso = -0.1
    feet_air_time = 0.25
    feet_slide = -0.1

    # Level 1 crawl. Terminal weights are per outcome, the others are per second.
    crawl_finish = 60.0
    crawl_failure = -20.0
    crawl_progress = 2.5
    crawl_speed_tracking = 0.8
    crawl_center_error = -3.0
    crawl_heading_error = -1.6
    crawl_yaw_tracking = 0.35
    crawl_lateral_speed = -0.8
    crawl_attitude_error = -2.0
    crawl_height_error = -2.0
    crawl_ang_velocity = -0.12
    crawl_support_loss = -1.5
    crawl_touchdown = 1.0
    crawl_slip = -0.5
    crawl_posture = -0.15
    crawl_contact_threshold = 5.0  # N per pad
    crawl_min_swing_time = 0.08  # s

    # term parameters
    tracking_std = 0.5  # velocity error at which the tracking rewards drop to exp(-1)
    feet_air_time_max = 0.4  # [s], single-stance time rewarded per step
    feet_contact_force_threshold = 1.0  # [N], a foot pushing harder than this counts as touching the ground
    # ==================== TODO: END ====================


def compute_rewards(env: HumanoidGaitRlEnv, cfg: RewardsCfg) -> dict[str, torch.Tensor]:
    """Raw value of every reward term.

    Returns ``{term name: tensor of shape (num_envs,)}``; every name needs a weight in :class:`RewardsCfg`.
    Only read from ``env``: writing to it changes the task itself.
    """
    # ==================== TODO: EDIT BELOW (reward terms) ====================
    if env.cfg.quadruped:
        return compute_crawl_rewards(env, cfg)

    data = env._robot.data
    contact = env._contact_sensor.data
    commands = env._commands
    joint_pos = data.joint_pos.torch
    default_joint_pos = data.default_joint_pos.torch
    moving = torch.linalg.norm(commands[:, :2], dim=1) > 0.1

    # velocity tracking: linear in the gravity-aligned (yaw) frame, yaw rate in world frame
    vel_yaw = quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch[:, :3])
    lin_vel_error = torch.sum(torch.square(commands[:, :2] - vel_yaw[:, :2]), dim=1)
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

    return {
        "termination": env._failed.float(),
        "track_lin_vel_xy_exp": torch.exp(-lin_vel_error / cfg.tracking_std**2),
        "track_ang_vel_z_exp": torch.exp(-yaw_rate_error / cfg.tracking_std**2),
        "ang_vel_xy_l2": ang_vel_xy,
        "flat_orientation_l2": flat_orientation,
        "dof_torques_l2": joint_torques,
        "dof_acc_l2": joint_accel,
        "action_rate_l2": action_rate,
        "dof_pos_limits": joint_pos_limits,
        "joint_deviation_hip": joint_deviation(env._hip_joint_ids),
        "joint_deviation_arms": joint_deviation(env._arm_joint_ids),
        "joint_deviation_fingers": joint_deviation(env._finger_joint_ids),
        "joint_deviation_torso": joint_deviation(env._torso_joint_ids),
        "feet_air_time": feet_air_time,
        "feet_slide": feet_slide,
    }


def compute_crawl_rewards(env: HumanoidGaitRlEnv, cfg: RewardsCfg) -> dict[str, torch.Tensor]:
    """Reward signed progress along the track with stable palm and sole contacts."""
    data = env._robot.data
    sensor = env._contact_sensor
    contact = sensor.data
    velocity = data.root_com_lin_vel_w.torch
    angular_velocity = data.root_ang_vel_w.torch
    command = env._commands
    forward = velocity[:, 0]
    moving = (forward / command[:, 0].clamp_min(0.1)).clamp(0.0, 1.0)
    center_error = env._position()[:, 1] / (0.5 * env.track.width)
    height = data.root_pos_w.torch[:, 2] - env._terrain.env_origins[:, 2] - 0.04
    height_error = (height - env.cfg.scene.robot.init_state.pos[2]) / 0.15

    ids = env._support_sensor_ids
    load = contact.net_normal_forces_w.torch[:, ids, 2].clamp_min(0.0)
    grounded = load > cfg.crawl_contact_threshold
    # Treat front and rear support separately so hand-only or foot-only travel loses support credit.
    support = (load.reshape(-1, 2, 2).sum(dim=2) / (2 * cfg.crawl_contact_threshold)).clamp(0, 1)
    support_loss = (1.0 - support).sum(dim=1)
    touchdown = (sensor.compute_first_contact(env.step_dt).torch[:, ids] > 0) & grounded
    valid_swing = contact.last_air_time.torch[:, ids] > cfg.crawl_min_swing_time
    stepping = (touchdown & valid_swing).float().sum(dim=1) * support.prod(dim=1)

    bodies = env._support_body_ids
    pad_centers = data.body_pos_w.torch[:, bodies] + quat_apply(data.body_quat_w.torch[:, bodies], env._support_offsets)
    contact_offsets = pad_centers - data.body_com_pos_w.torch[:, bodies]
    contact_offsets[..., 2] -= SUPPORT_RADIUS
    pad_velocity = data.body_com_lin_vel_w.torch[:, bodies] + torch.cross(
        data.body_com_ang_vel_w.torch[:, bodies], contact_offsets, dim=-1
    )
    slip = (pad_velocity[..., :2].norm(dim=-1) * grounded).sum(dim=1)
    gravity_error = (data.projected_gravity_b.torch - env._crawl_gravity).square().sum(dim=1)
    joint_error = (data.joint_pos.torch - data.default_joint_pos.torch).square().mean(dim=1)

    return {
        "crawl_finish": env._finished.float(),
        "crawl_failure": env._failed.float(),
        "crawl_progress": forward.clamp(-2.0, 2.0),
        "crawl_speed_tracking": torch.exp(-((forward - command[:, 0]) / cfg.tracking_std).square()) * moving,
        "crawl_center_error": center_error.square(),
        "crawl_heading_error": 1.0 - data.heading_w.torch.cos(),
        "crawl_yaw_tracking": torch.exp(-((angular_velocity[:, 2] - command[:, 2]) / cfg.tracking_std).square())
        * moving,
        "crawl_lateral_speed": velocity[:, 1].square(),
        "crawl_attitude_error": gravity_error,
        "crawl_height_error": height_error.square(),
        "crawl_ang_velocity": angular_velocity[:, :2].square().sum(dim=1),
        "crawl_support_loss": support_loss,
        "crawl_touchdown": stepping * moving,
        "crawl_slip": slip,
        "crawl_posture": joint_error,
        "action_rate_l2": (env._actions - env._previous_actions).square().sum(dim=1),
    }


# ==================== TODO: END ====================
