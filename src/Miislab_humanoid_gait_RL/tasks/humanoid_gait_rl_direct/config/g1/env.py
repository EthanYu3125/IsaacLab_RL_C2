# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

from isaaclab.envs import DirectRLEnv
from isaaclab.utils import index_fill_
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

from Miislab_humanoid_gait_RL.assets.race_track import FACES, RaceLevel, RaceTrack

from .race import RaceProgress, finish_vertices
from .rewards import compute_rewards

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

        # actions
        self._actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)

        # commands: [lin_vel_x, lin_vel_y, ang_vel_z]; ang_vel_z is derived from the heading error every step
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        self.race = RaceProgress(
            self.track, self.num_envs, self.device, cfg.forward_speed, randomize_speed=cfg.level3_speed_randomization
        )
        self._failed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._finished = self._failed.clone()
        self._play_outcomes = (
            torch.zeros(4, dtype=torch.int64, device=self.device) if cfg.report_play_outcomes else None
        )
        if self.track.level == RaceLevel.LEVEL1:
            self._finish_bodies, self._finish_vertices = finish_vertices(self._robot, self.device)
            self._previous_finish_xy = torch.zeros(self.num_envs, len(self._finish_bodies), 2, device=self.device)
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

        # logging: per-episode sum of each reward term, created the first time a term is seen
        self._episode_sums: dict[str, torch.Tensor] = {}
        # per-episode velocity tracking error, summed over steps and averaged at reset
        self._error_vel_xy_sum = torch.zeros(self.num_envs, device=self.device)
        self._error_vel_yaw_sum = torch.zeros(self.num_envs, device=self.device)

    def _position(self):
        return self._robot.data.root_pos_w.torch[:, :2] - self._terrain.env_origins[:, :2]

    def _update_commands(self):
        self._commands[:] = self.race.commands(self._position(), self._robot.data.heading_w.torch)

    def step(self, action: torch.Tensor):
        result = super().step(action)
        if self._play_outcomes is not None and not self.sim.is_running():
            # The playback loop treats window closure like Ctrl+C and closes the environment.
            raise KeyboardInterrupt
        return result

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._actions = actions.clone()
        self._processed_actions = self.cfg.action_scale * self._actions + self._robot.data.default_joint_pos.torch

    def _apply_action(self) -> None:
        self._robot.set_joint_position_target_index(target=self._processed_actions)

    def _get_observations(self) -> dict:
        self._previous_actions = self._actions.clone()
        data = self._robot.data
        self._update_commands()
        # Preserve the mounted scanner's yaw-aligned ray grid. Intersect the local lane
        # in addition to the global ground, excluding G1 and other cloned worlds.
        ground = self._height_scanner.data.ray_hits_w.torch[..., 2]
        rays = self._height_scanner.ray_starts_w.torch - self._terrain.env_origins[:, None, :]
        hits = raycast_mesh(rays, self._height_scanner.ray_directions_w.torch, self._track_mesh)[0][..., 2]
        surface = torch.maximum(ground, torch.where(hits.isfinite(), hits + self._terrain.env_origins[:, 2:3], ground))
        height_scan = (self._height_scanner.data.pos_w.torch[:, 2:3] - surface - 0.5).clip(-1.0, 1.0)
        obs = torch.cat(
            (
                data.root_com_lin_vel_b.torch,  # 3
                data.root_com_ang_vel_b.torch,  # 3
                data.projected_gravity_b.torch,  # 3
                self._commands,  # 3
                data.joint_pos.torch - data.default_joint_pos.torch,  # 37
                data.joint_vel.torch - data.default_joint_vel.torch,  # 37
                self._actions,  # 37
                height_scan,  # 187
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
            value = value * weight * self.step_dt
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
            points = (
                quat_apply(
                    data.body_quat_w.torch[:, self._finish_bodies], self._finish_vertices.expand(self.num_envs, -1, -1)
                )
                + data.body_pos_w.torch[:, self._finish_bodies]
            )
            points = points - self._terrain.env_origins[:, None, :]
            previous = self._previous_finish_xy
            dx = points[..., 0] - previous[..., 0]
            alpha = ((self.track.length - previous[..., 0]) / dx.clamp_min(1e-8)).clamp(0.0, 1.0)
            crossing_y = previous[..., 1] + alpha * (points[..., 1] - previous[..., 1])
            crossed = (
                (previous[..., 0] < self.track.length)
                & (points[..., 0] >= self.track.length)
                & (crossing_y.abs() <= self.track.width / 2)
            ).any(1)
            previous.copy_(points[..., :2])
            torso = self._contact_sensor.data.net_normal_forces_w_history.torch[:, :, self._torso_sensor_ids]
            fence = self.scene["fence_contact"].data.normal_force_matrix_w_history.torch
            self._failed[:] = (torso.norm(dim=-1).flatten(1).amax(1) > self.cfg.torso_contact_threshold) | (
                fence.norm(dim=-1).flatten(1).amax(1) > 0
            )
            self._failed |= data.projected_gravity_b.torch[:, 2] > -0.5
            self._finished[:] = crossed & ~self._failed
        else:
            self._finished[:] = self.race.update(self._position())
        terminated = self._failed | self._finished
        truncated = time_out & ~terminated
        if self._play_outcomes is not None:
            completed = self._finished.sum()
            finish_steps = (self.episode_length_buf * self._finished).sum()
            self._play_outcomes.add_(
                torch.stack((completed, terminated.sum() - completed, truncated.sum(), finish_steps))
            )
        return terminated, truncated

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
            self._previous_finish_xy[env_ids] = 0.0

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

    def close(self):
        """Print the accumulated play outcomes once, before releasing the simulator."""
        try:
            outcomes = getattr(self, "_play_outcomes", None)
            if outcomes is not None:
                completed, failed, timed_out, finish_steps = outcomes.tolist()
                counts = (completed, failed, timed_out)
                total = sum(counts)
                labels = ("成功完賽", "失敗", "超時 (timeout)")
                rows = [
                    f"  {label}  {count} 回合（{count / (total or 1):.2%}）"
                    for label, count in zip(labels, counts, strict=True)
                ]
                mean_finish_time = (
                    f"{finish_steps * self.step_dt / completed:.2f} 秒" if completed else "無成功完賽回合"
                )
                rows.append(f"  平均完賽時間  {mean_finish_time}")
                print("\n".join([f"[G1 Play] 已結束回合共 {total} 個", *rows]), flush=True)
                self._play_outcomes = None
        finally:
            super().close()
