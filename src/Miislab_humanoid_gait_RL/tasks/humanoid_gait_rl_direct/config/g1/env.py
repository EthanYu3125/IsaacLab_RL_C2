# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

from isaaclab.envs import DirectRLEnv
from isaaclab.utils import index_fill_
from isaaclab.utils.math import quat_apply_inverse, wrap_to_pi, yaw_quat
from isaaclab.utils.warp import convert_to_warp_mesh

from Miislab_humanoid_gait_RL.assets.g1_crawl import CRAWL_PITCH, SUPPORT_LINKS, SUPPORT_OFFSETS, UNSAFE_LINKS
from Miislab_humanoid_gait_RL.assets.race_track import FACES, RaceLevel, RaceTrack

from .race import RaceProgress, finish_vertices
from .race_kernels import check_finish_crossing, scan_track_height
from .rewards import CRAWL_TERMINAL_TERMS, compute_rewards

if TYPE_CHECKING:
    from .env_cfg import HumanoidGaitRlEnvCfg


class HumanoidGaitRlEnv(DirectRLEnv):
    """Unitree G1 learning to follow commands on three race courses."""

    cfg: HumanoidGaitRlEnvCfg

    def __init__(self, cfg: HumanoidGaitRlEnvCfg, render_mode: str | None = None, **kwargs):
        self.track = RaceTrack(cfg.race_level, cfg.track_width, cfg.sprint_length, cfg.oval_length)
        cfg.configure_race(self.track)
        super().__init__(cfg, render_mode, **kwargs)

        self._robot, self._contact_sensor, self._height_scanner, self._terrain = [
            self.scene[name] for name in ("robot", "contact_forces", "height_scanner", "terrain")
        ]

        # A centered clone grid puts world 0 away from the world-space camera origin.
        single_world_views = [
            viz
            for viz in self.sim.visualizers
            if viz.cfg.max_visible_envs == 1
            and viz.cfg.visible_env_indices is None
            and viz.cfg.eye == (4.0, -4.0, 3.0)
            and viz.cfg.lookat == (0.0, 0.0, 0.0)
        ]
        if single_world_views:
            origin = self._terrain.env_origins[0].cpu().numpy()
            target = origin + np.array([min(self.track.length / 2, 4.0), 0.0, 0.0])
            eye = target + np.array([1.0, -6.0, 4.5])
            for viz in single_world_views:
                viz.set_camera_view(tuple(eye), tuple(target))

        # actions
        self._actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)

        # commands: [lin_vel_x, lin_vel_y, ang_vel_z]; ang_vel_z is derived from the heading error every step
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        self.race = RaceProgress(self.track, self.num_envs, self.device, cfg.forward_speed)
        self._failed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._finished = self._failed.clone()
        self._wp_device = wp.device_from_torch(self.device)
        self._env_origins_wp = wp.from_torch(self._terrain.env_origins, dtype=wp.vec3)
        if self.track.level == RaceLevel.LEVEL1:
            offsets, vertices, radii = finish_vertices(self._robot, self.device)
            self._finish_offsets = wp.from_torch(offsets)
            self._finish_vertices = wp.from_torch(vertices, dtype=wp.vec3)
            self._finish_radii = wp.from_torch(radii)
            dim = (self.num_envs, len(radii))
            self._finish_query_dim = dim
            self._previous_finish_positions = wp.zeros(dim, dtype=wp.vec3, device=self._wp_device)
            self._previous_finish_rotations = wp.zeros(dim, dtype=wp.quat, device=self._wp_device)
            self._has_finish_pose = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            self._has_finish_pose_wp = wp.from_torch(self._has_finish_pose, dtype=wp.bool)
            self._finish_crossed = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
            self._finish_crossed_wp = wp.from_torch(self._finish_crossed)
        self._track_height_scan = self._actions.new_empty(self.num_envs, self._height_scanner.num_rays)
        self._track_height_scan_wp = wp.from_torch(self._track_height_scan)
        colliders = [p.vertices for p in self.track.pieces if p.collision]
        faces = np.asarray(FACES)[None, :, :] + 8 * np.arange(len(colliders))[:, None, None]
        self._track_mesh = convert_to_warp_mesh(np.concatenate(colliders), faces.reshape(-1, 3), self.device)
        # joint groups used by the rewards
        self._leg_torque_joint_ids, _ = self._robot.find_joints([".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"])
        self._leg_acc_joint_ids, _ = self._robot.find_joints([".*_hip_.*", ".*_knee_joint"])
        self._ankle_joint_ids, _ = self._robot.find_joints([".*_ankle_pitch_joint", ".*_ankle_roll_joint"])
        self._hip_joint_ids, _ = self._robot.find_joints([".*_hip_yaw_joint", ".*_hip_roll_joint"])
        self._arm_joint_ids, _ = self._robot.find_joints(
            [
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_pitch_joint",
                ".*_elbow_roll_joint",
            ]
        )
        self._finger_joint_ids, _ = self._robot.find_joints([".*_(zero|one|two|three|four|five|six)_joint"])
        self._torso_joint_ids, _ = self._robot.find_joints(["torso_joint"])

        # bodies: contact sensor indices and the matching articulation body indices, feet ordered [left, right]
        self._feet_sensor_ids, _ = self._contact_sensor.find_sensors(".*_ankle_roll_link")
        self._torso_sensor_ids, _ = self._contact_sensor.find_sensors("torso_link")
        self._feet_body_ids, _ = self._robot.find_bodies(".*_ankle_roll_link")

        if cfg.quadruped:
            self._support_sensor_ids, _ = self._contact_sensor.find_sensors(list(SUPPORT_LINKS), preserve_order=True)
            self._support_body_ids, _ = self._robot.find_bodies(list(SUPPORT_LINKS), preserve_order=True)
            self._unsafe_sensor_ids, _ = self._contact_sensor.find_sensors(list(UNSAFE_LINKS))
            self._support_offsets = self._actions.new_tensor(SUPPORT_OFFSETS)
            self._crawl_gravity = self._actions.new_tensor([math.sin(CRAWL_PITCH), 0.0, -math.cos(CRAWL_PITCH)])

        # logging: per-episode sum of each reward term, created the first time a term is seen
        self._episode_sums: dict[str, torch.Tensor] = {}
        # per-episode velocity tracking error, summed over steps and averaged at reset
        self._error_vel_xy_sum = torch.zeros(self.num_envs, device=self.device)
        self._error_vel_yaw_sum = torch.zeros(self.num_envs, device=self.device)

    def _position(self):
        return self._robot.data.root_pos_w.torch[:, :2] - self._terrain.env_origins[:, :2]

    def _update_commands(self):
        pos = self._position()
        heading = self._robot.data.heading_w.torch
        self._commands[:] = self.race.commands(pos, heading)
        if self.cfg.quadruped:
            # Feed a centerline correction through the existing yaw-rate observation.
            desired_heading = torch.atan2(-pos[:, 1], torch.full_like(heading, 1.5))
            self._commands[:, 2] = (2.0 * wrap_to_pi(desired_heading - heading)).clamp(-1, 1)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._actions = actions.clone()
        self._processed_actions = self.cfg.action_scale * self._actions + self._robot.data.default_joint_pos.torch

    def _apply_action(self) -> None:
        self._robot.set_joint_position_target_index(target=self._processed_actions)

    def _query_stream(self):
        if self._wp_device.is_cuda:
            return wp.stream_from_torch(torch.cuda.current_stream(self.device))
        return None

    def _get_observations(self) -> dict:
        self._previous_actions = self._actions.clone()
        data = self._robot.data
        self._update_commands()
        # Intersect the lane on Torch's stream without a device-wide synchronization.
        scanner_data = self._height_scanner.data
        wp.launch(
            scan_track_height,
            dim=self._track_height_scan.shape,
            inputs=[
                self._track_mesh.id,
                self._height_scanner.ray_starts_w.warp,
                self._height_scanner.ray_directions_w.warp,
                scanner_data.ray_hits_w.warp,
                scanner_data.pos_w.warp,
                self._env_origins_wp,
            ],
            outputs=[self._track_height_scan_wp],
            device=self._wp_device,
            stream=self._query_stream(),
        )
        obs = torch.cat(
            (
                data.root_com_lin_vel_b.torch,  # 3
                data.root_com_ang_vel_b.torch,  # 3
                data.projected_gravity_b.torch,  # 3
                self._commands,  # 3
                data.joint_pos.torch - data.default_joint_pos.torch,  # 37
                data.joint_vel.torch - data.default_joint_vel.torch,  # 37
                self._actions,  # 37
                self._track_height_scan,  # 187
            ),
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        reward = torch.zeros(self.num_envs, device=self.device)
        for name, value in compute_rewards(self, self.cfg.rewards).items():
            weight = getattr(self.cfg.rewards, name, None)
            if weight is None:
                raise KeyError(f"Reward term '{name}' has no weight: add `{name} = ...` to RewardsCfg in rewards.py")
            scale = 1.0 if name in CRAWL_TERMINAL_TERMS else self.step_dt
            value = value * weight * scale
            if name not in self._episode_sums:
                self._episode_sums[name] = torch.zeros(self.num_envs, device=self.device)
            self._episode_sums[name] += value
            reward += value

        # tracking errors for logging only, they do not enter the reward
        data = self._robot.data
        vel_yaw = quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch[:, :3])
        self._error_vel_xy_sum += torch.linalg.norm(self._commands[:, :2] - vel_yaw[:, :2], dim=1)
        self._error_vel_yaw_sum += torch.abs(self._commands[:, 2] - data.root_ang_vel_w.torch[:, 2])
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length
        if self.track.level == RaceLevel.LEVEL1:
            data = self._robot.data
            self._finish_crossed.zero_()
            wp.launch(
                check_finish_crossing,
                dim=self._finish_query_dim,
                inputs=[
                    data.body_pos_w.warp,
                    data.body_quat_w.warp,
                    self._finish_offsets,
                    self._finish_vertices,
                    self._finish_radii,
                    self._env_origins_wp,
                    self.track.length,
                    self.track.width / 2,
                    self._has_finish_pose_wp,
                ],
                outputs=[self._previous_finish_positions, self._previous_finish_rotations, self._finish_crossed_wp],
                device=self._wp_device,
                stream=self._query_stream(),
            )
            self._has_finish_pose.fill_(True)
            torso = self._contact_sensor.data.net_normal_forces_w_history.torch[:, :, self._torso_sensor_ids]
            fence = self.scene["fence_contact"].data.normal_force_matrix_w_history.torch
            self._failed[:] = (torso.norm(dim=-1).flatten(1).amax(1) > self.cfg.torso_contact_threshold) | (
                fence.norm(dim=-1).flatten(1).amax(1) > 0
            )
            if self.cfg.quadruped:
                body_contacts = self._contact_sensor.data.net_normal_forces_w_history.torch[
                    :, :, self._unsafe_sensor_ids
                ]
                self._failed |= body_contacts.norm(dim=-1).flatten(1).amax(1) > self.cfg.torso_contact_threshold
                alignment = (data.projected_gravity_b.torch * self._crawl_gravity).sum(1)
                height = data.root_pos_w.torch[:, 2] - self._terrain.env_origins[:, 2]
                self._failed |= (alignment < math.cos(0.65)) | (height < 0.24)
            else:
                self._failed |= data.projected_gravity_b.torch[:, 2] > -0.5
            self._finished[:] = (self._finish_crossed != 0) & ~self._failed
        else:
            self._finished[:] = self.race.update(self._position())
        terminated = self._failed | self._finished
        return terminated, time_out & ~terminated

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = wp.to_torch(self._robot._ALL_INDICES)
        # Save the actual episode length before clearing its buffers.
        episode_steps = self.episode_length_buf[env_ids].float().clamp_min(1.0)
        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        index_fill_(self._actions, env_ids, 0.0)
        index_fill_(self._previous_actions, env_ids, 0.0)

        # Start centered on the stripe and facing the first straight.
        root_pose = self._robot.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] += self._terrain.env_origins[env_ids]
        root_pose[:, 2] += 0.04
        if not self.cfg.quadruped:
            root_pose[:, 3:7] = self.race.spawn_quat
        root_vel = self._robot.data.default_root_vel.torch[env_ids].clone()
        # joints: default pose at rest
        joint_pos = self._robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        self._robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self._robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
        self._robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        # Reset checkpoint progression only for the worlds that just ended.
        self.race.reset(env_ids)
        if self.track.level == RaceLevel.LEVEL1:
            self._has_finish_pose[env_ids] = False

        # logging
        extras = dict()
        for key in self._episode_sums:
            extras["Episode_Reward/" + key] = torch.mean(self._episode_sums[key][env_ids]) / self.max_episode_length_s
            index_fill_(self._episode_sums[key], env_ids, 0.0)
        extras["Episode_Termination/failed"] = self._failed[env_ids].sum()
        extras["Episode_Termination/finished"] = self._finished[env_ids].sum()
        self._failed[env_ids] = False
        self._finished[env_ids] = False
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids])
        extras["Metrics/error_vel_xy"] = torch.mean(self._error_vel_xy_sum[env_ids] / episode_steps)
        extras["Metrics/error_vel_yaw"] = torch.mean(self._error_vel_yaw_sum[env_ids] / episode_steps)
        index_fill_(self._error_vel_xy_sum, env_ids, 0.0)
        index_fill_(self._error_vel_yaw_sum, env_ids, 0.0)
        self.extras["log"] = extras
