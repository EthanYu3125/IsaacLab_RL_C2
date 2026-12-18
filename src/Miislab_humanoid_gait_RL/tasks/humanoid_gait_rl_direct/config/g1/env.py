# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.envs import DirectRLEnv
from isaaclab.utils import index_fill_
from isaaclab.utils.math import quat_apply
from isaaclab.utils.warp import convert_to_warp_mesh

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack, combine_piece_meshes

from .height_scan import compute_track_heights
from .race import RaceProgress, finish_vertices
from .race_geometry import Level3Geometry
from .rewards import compute_rewards, velocity_command_errors
from .touchdown import AlternatingTouchdowns, ForwardSteps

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

        # Commands are refreshed for the next action in _get_observations.
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        self.race = RaceProgress(self.track, self.num_envs, self.device, cfg.forward_speed)
        self._failed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._failure_active = self._failed.clone()
        self._fence_contact_active = self._failed.clone()
        self._finished = self._failed.clone()
        self._play_outcomes = (
            torch.zeros(3, dtype=torch.int64, device=self.device) if cfg.report_play_outcomes else None
        )
        self._touchdowns = AlternatingTouchdowns(
            self.num_envs, self.device, debounce=self.track.level == RaceLevel.LEVEL3
        )
        (self._torso_body_id,), _ = self._robot.find_bodies("torso_link")
        if self.track.level == RaceLevel.LEVEL1:
            self._finish_bodies, self._finish_vertices = finish_vertices(self._robot, self.device)
            self._previous_finish_xy = torch.zeros(self.num_envs, len(self._finish_bodies), 2, device=self.device)
        elif self.track.level == RaceLevel.LEVEL3:
            self._level3_geometry = Level3Geometry(self._robot, self.track, self._torso_body_id, self.device)
            self._failure_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            self._failure_limit_steps = math.ceil(1.0 / self.step_dt)
            self._pillar_contact_active = self._failed.clone()
            self._new_obstacle_collision = self._failed.clone()
            self._pillar_torso_sensor_ids, _ = self.scene["pillar_contact"].find_sensors("torso_link")
        vertices, faces = combine_piece_meshes([p for p in self.track.pieces if p.collision])
        self._track_mesh = convert_to_warp_mesh(vertices, faces, self.device)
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
        feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self._feet_sensor_ids, _ = self._contact_sensor.find_sensors(feet, preserve_order=True)
        self._torso_sensor_ids, _ = self._contact_sensor.find_sensors("torso_link")
        self._fence_torso_sensor_ids, _ = self.scene["fence_contact"].find_sensors("torso_link")
        self._feet_body_ids, _ = self._robot.find_bodies(feet, preserve_order=True)
        if self.track.level == RaceLevel.LEVEL3:
            self._level3_geometry.configure_toes(self._feet_body_ids)
            self._swing_clearance = self._commands.new_full((self.num_envs, 2), torch.inf)
            self._forward_steps = ForwardSteps(self.num_envs, self.device, self.step_dt)
            self._torso_roll_average = self._commands.new_zeros(self.num_envs)
            self._roll_smoothing = -math.expm1(-self.step_dt / 0.25)
            self._gait_counts = self._commands.new_zeros((self.num_envs, 6))

        # logging: per-episode sum of each reward term, created the first time a term is seen
        self._episode_sums: dict[str, torch.Tensor] = {}
        # per-episode velocity tracking error, summed over steps and averaged at reset
        self._error_vel_xy_sum = torch.zeros(self.num_envs, device=self.device)
        self._error_vel_yaw_sum = torch.zeros(self.num_envs, device=self.device)

    def _setup_scene(self) -> None:
        """Place the initial preview camera relative to the first race environment."""
        camera = self.cfg.sim.default_visualizer_cfg
        if camera is None or "newton_gl" not in self.sim.resolve_visualizer_types():
            return

        origin = self.scene.env_origins[0].tolist()
        eye = tuple(center + offset for center, offset in zip(origin, camera.eye, strict=True))
        target = tuple(center + offset for center, offset in zip(origin, camera.lookat, strict=True))
        self.sim.set_camera_view(eye, target)

    def _position(self):
        return self._robot.data.root_pos_w.torch[:, :2] - self._terrain.env_origins[:, :2]

    def _update_commands(self):
        self._commands[:] = self.race.commands(self._position(), self._robot.data.heading_w.torch)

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
        scanner = self._height_scanner
        scan_data = scanner.data
        height_scan = compute_track_heights(
            self._track_mesh,
            scan_data.ray_hits_w.torch,
            scanner.ray_starts_w.torch,
            scanner.ray_directions_w.torch,
            scan_data.pos_w.torch,
            self._terrain.env_origins,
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
                height_scan,  # 187
            ),
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        errors = velocity_command_errors(self)
        reward = torch.zeros(self.num_envs, device=self.device)
        terms = compute_rewards(self, self.cfg.rewards, command_errors=errors)
        if self.track.level == RaceLevel.LEVEL3:
            cautious = self.race.cautious_pace & ~self._failure_active
            straight = ~self.race.cautious_pace & ~self._failure_active & (self._commands[:, 0] > 0.1)
            velocity = self._robot.data.root_lin_vel_w.torch[:, :2]
            along_speed = (velocity * self.race.course_tangent).sum(dim=1)
            straight_landing = self._touchdowns.measured_landings & ~self.race.cautious_pace[:, None]
            short_landing = straight_landing & (self._touchdowns.landing_strides < self.cfg.rewards.straight_stride_min)
            self._gait_counts += torch.stack(
                (
                    short_landing.sum(dim=1),
                    straight_landing.sum(dim=1),
                    cautious & (terms["overspeed_l2"] > 0.0),
                    cautious,
                    along_speed.masked_fill(~straight, 0.0),
                    straight,
                ),
                dim=1,
            )
        for name, value in terms.items():
            level3_weight = self.track.level == RaceLevel.LEVEL3 and name in (
                "forward_progress",
                "alternating_touchdown",
            )
            weight_name = "level3_" + name if level3_weight else name
            weight = getattr(self.cfg.rewards, weight_name, None)
            if weight is None:
                raise KeyError(f"Reward term '{name}' has no weight: add `{name} = ...` to RewardsCfg in rewards.py")
            value = value * weight * self.step_dt
            if name not in self._episode_sums:
                self._episode_sums[name] = torch.zeros(self.num_envs, device=self.device)
            self._episode_sums[name] += value
            reward += value

        lin_vel_error, yaw_rate_error = errors
        self._error_vel_xy_sum += torch.linalg.norm(lin_vel_error, dim=1)
        self._error_vel_yaw_sum += yaw_rate_error.abs()
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length
        data = self._robot.data
        contact = self._contact_sensor.data
        torso = contact.net_normal_forces_w_history.torch[:, :, self._torso_sensor_ids]
        fence = self.scene["fence_contact"].data.normal_force_matrix_w_history.torch
        # Obstacle contact can occur while upright, so subtract its force from the torso signal.
        torso = torso - fence[:, :, self._fence_torso_sensor_ids].sum(dim=-2)
        fence_contact = fence[:, 0].ne(0).flatten(1).any(1)
        level = self.track.level
        level3 = level == RaceLevel.LEVEL3
        new_fence_contact = fence_contact & ~self._fence_contact_active
        if level3:
            pillar = self.scene["pillar_contact"].data.normal_force_matrix_w_history.torch
            torso = torso - pillar[:, :, self._pillar_torso_sensor_ids].sum(dim=-2)
            pillar_contact = pillar[:, 0].ne(0).flatten(1).any(1)
            new_pillar_contact = pillar_contact & ~self._pillar_contact_active
            self._new_obstacle_collision.copy_(new_fence_contact | new_pillar_contact)
            self._pillar_contact_active.copy_(pillar_contact)
            outside, penetrated = self._level3_geometry.check(
                data.body_pos_w.torch, data.body_quat_w.torch, self._terrain.env_origins
            )
        torso_contact = torso.norm(dim=-1).flatten(1).amax(1) > self.cfg.torso_contact_threshold
        tipped_over = data.projected_gravity_b.torch[:, 2] > -0.5
        fallen = torso_contact | tipped_over
        if level3:
            fallen |= penetrated
            invalid_traversal = fallen | outside
            self._failure_steps.copy_(torch.where(invalid_traversal, self._failure_steps + 1, 0))
            reset_for_failure = self._failure_steps >= self._failure_limit_steps
            self._failed.copy_(fallen & ~self._failure_active)
            failure = invalid_traversal | fence_contact | pillar_contact
        else:
            reset_for_failure = fallen
            self._failed.copy_(fallen | new_fence_contact)
            failure = fallen | fence_contact
        self._failure_active.copy_(fallen)
        self._fence_contact_active.copy_(fence_contact)
        position = self._position()
        if level == RaceLevel.LEVEL1:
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
            self.race.record_sprint_progress(position, failure)
        else:
            crossed = self.race.update(position, failure, terrain_failed=invalid_traversal if level3 else None)
        foot_forces_z = contact.net_normal_forces_w.torch[:, self._feet_sensor_ids, 2]
        foot_positions = data.body_pos_w.torch[:, self._feet_body_ids]
        self._touchdowns.update(
            foot_forces_z,
            self.episode_length_buf,
            foot_positions[..., :2],
            failure,
            self.cfg.rewards,
            course_tangent=None if level == RaceLevel.LEVEL1 else self.race.course_tangent,
        )
        if level3:
            tangent = self.race.course_tangent
            feet_vel = data.body_lin_vel_w.torch[:, self._feet_body_ids, :2]
            advancing = (feet_vel * tangent[:, None]).sum(dim=-1) > 0.05
            support = self._touchdowns.support
            air_time = contact.current_air_time.torch[:, self._feet_sensor_ids]
            checking = self.race.raised_terrain & ~failure & (support.sum(dim=1) == 1)
            swinging = checking[:, None] & ~support & advancing & (air_time >= 0.06)
            self._swing_clearance = self._level3_geometry.swing_clearance(
                foot_positions,
                data.body_quat_w.torch[:, self._feet_body_ids],
                self._terrain.env_origins,
                tangent,
                swinging,
            )
            upright = ~failure & (data.projected_gravity_b.torch[:, 2] <= -math.cos(math.radians(25.0)))
            x, y, z, w = data.body_quat_w.torch[:, self._torso_body_id].unbind(dim=1)
            roll = torch.atan2(2.0 * (y * z + x * w), 1.0 - 2.0 * (x.square() + y.square()))
            track_roll = upright & ~self.race.cautious_pace & (self._commands[:, 0] > 0.1) & roll.isfinite()
            self._torso_roll_average.lerp_(roll.masked_fill(~track_roll, 0.0), self._roll_smoothing)
            self._torso_roll_average.masked_fill_(~track_roll, 0.0)
            self._forward_steps.update(
                support=support,
                forces=foot_forces_z,
                foot_xy=foot_positions[..., :2],
                foot_vel_xy=feet_vel,
                tangent=tangent,
                distance=self.race.forward_progress,
                clearance=self._swing_clearance,
                terrain=self.race.raised_terrain,
                cautious=self.race.cautious_pace,
                active=upright & (self._commands[:, 0] > 0.1),
                contact_threshold=self.cfg.rewards.feet_contact_force_threshold,
                fallen=fallen,
            )
            stalled = self.race.record_stalls(
                (self._commands[:, 0] > 0.1) & ~invalid_traversal & ~crossed, self.step_dt
            )
            self.extras["level3_stall"] = {
                "mask": stalled,
                "station_m": self.race.course_station.masked_fill(~stalled, torch.nan),
                "position_xy_m": position.masked_fill(~stalled[:, None], torch.nan),
                "clockwise": self.race._route.bool(),
            }
        self._finished.copy_(crossed & ~(invalid_traversal if level3 else fallen))
        terminated = self._finished | reset_for_failure
        truncated = time_out & ~terminated
        outcomes = getattr(self, "_play_outcomes", None)
        if outcomes is not None:
            completed = self._finished.sum()
            outcomes.add_(torch.stack((completed, terminated.sum() - completed, truncated.sum())))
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

        # Start centered on the stripe in the local race frame.
        root_pose = self._robot.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] += self._terrain.env_origins[env_ids]
        root_pose[:, 2] += self.track.surface_height
        root_pose[:, 3:7] = self.race.spawn_quat[env_ids]
        root_vel = self._robot.data.default_root_vel.torch[env_ids].clone()
        joint_pos = self._robot.data.default_joint_pos.torch[env_ids]
        self._robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self._robot.write_joint_state_to_sim_index(
            position=joint_pos, velocity=torch.zeros_like(joint_pos), env_ids=env_ids
        )
        self._robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)

        extras = {}
        if self.track.level == RaceLevel.LEVEL3:
            extras["Metrics/stalls_per_episode"] = self.race.stall_count[env_ids].float().mean()
            extras["Metrics/valid_distance_m"] = self.race.valid_distance[env_ids].mean()
            left, right = self._forward_steps.confirmed_steps[env_ids].float().mean(dim=0).unbind()
            extras["Metrics/confirmed_forward_steps_left"] = left
            extras["Metrics/confirmed_forward_steps_right"] = right
            reached = self.race.raised_reached[env_ids].sum(dim=0).unbind()
            passed = self.race.raised_passed[env_ids].sum(dim=0).unbind()
            for name, count, success in zip(self.track.raised_sections, reached, passed, strict=True):
                extras[f"Terrain/{name}_reached"] = count
                extras[f"Terrain/{name}_passed"] = success

        # Reset checkpoint progression only for the worlds that just ended.
        self.race.reset(env_ids)
        self._touchdowns.reset(env_ids)
        if self.track.level == RaceLevel.LEVEL1:
            self._previous_finish_xy[env_ids] = 0.0
        elif self.track.level == RaceLevel.LEVEL3:
            self._failure_steps[env_ids] = 0
            self._pillar_contact_active[env_ids] = False
            self._new_obstacle_collision[env_ids] = False
            self._forward_steps.reset(env_ids)
            self._torso_roll_average[env_ids] = 0.0

        # logging
        if self.track.level == RaceLevel.LEVEL3:
            short, landings, fast, cautious, straight_speed, straight_steps = self._gait_counts[env_ids].sum(dim=0)
            extras["Metrics/straight_short_step_fraction"] = short / landings.clamp_min(1)
            extras["Metrics/cautious_overspeed_fraction"] = fast / cautious.clamp_min(1)
            extras["Metrics/straight_forward_speed_mps"] = straight_speed / straight_steps.clamp_min(1)
            self._gait_counts[env_ids] = 0.0
            self._swing_clearance[env_ids] = torch.inf
        for key in self._episode_sums:
            extras["Episode_Reward/" + key] = torch.mean(self._episode_sums[key][env_ids]) / self.max_episode_length_s
            index_fill_(self._episode_sums[key], env_ids, 0.0)
        extras["Episode_Termination/failed"] = (self.reset_terminated[env_ids] & ~self._finished[env_ids]).sum()
        extras["Episode_Termination/finished"] = self._finished[env_ids].sum()
        self._failed[env_ids] = False
        self._failure_active[env_ids] = False
        self._fence_contact_active[env_ids] = False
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
                self._play_outcomes = None
                counts = outcomes.tolist()
                total = sum(counts)
                labels = ("成功完賽", "失敗", "超時 (timeout)")
                rows = [
                    f"  {label}  {count} 回合（{count / (total or 1):.2%}）"
                    for label, count in zip(labels, counts, strict=True)
                ]
                print("\n".join([f"[G1 Play] 已結束回合共 {total} 個", *rows]), flush=True)
        finally:
            super().close()
