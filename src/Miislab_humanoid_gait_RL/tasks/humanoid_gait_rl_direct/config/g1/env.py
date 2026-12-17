# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from newton import ModelFlags

from isaaclab.cloner.clone_plan import ClonePlan
from isaaclab.envs import DirectRLEnv
from isaaclab.utils import index_fill_
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from isaaclab.utils.warp import convert_to_warp_mesh

from Miislab_humanoid_gait_RL.assets.race_track import (
    TRACK_VARIATION,
    RaceLevel,
    RaceTrack,
    combine_piece_meshes,
    track_material,
)

from .fence import FenceBoundary
from .ground_penetration import GroundPenetration
from .height_scan import compute_track_heights
from .numerics import inspect_physics_state, inspect_rewards
from .race import RaceProgress
from .rewards import compute_rewards, finish_bonus_scale, velocity_command_errors
from .touchdown import AlternatingTouchdowns

if TYPE_CHECKING:
    from .env_cfg import HumanoidGaitRlEnvCfg


PUSH_INTERVAL_STEPS = 50
PUSH_RECOVERY_STEPS = 5


class PushRecovery:
    """Track actual push exposure and reward five consecutive upright steps after it."""

    def __init__(self, count: int, device: torch.device | str):
        self.remaining = torch.zeros(count, dtype=torch.long, device=device)
        self.awarded = torch.zeros(count, dtype=torch.bool, device=device)

    def update(self, pushed: torch.Tensor, fallen: torch.Tensor) -> None:
        self.awarded.copy_((self.remaining == 1) & ~pushed & ~fallen)
        remaining = torch.where(pushed, PUSH_RECOVERY_STEPS, (self.remaining - 1).clamp_min(0))
        self.remaining.copy_(torch.where(fallen, 0, remaining))

    def reset(self, env_ids: torch.Tensor) -> None:
        self.remaining[env_ids] = 0
        self.awarded[env_ids] = False


def world_track_layouts(
    plan: ClonePlan,
    layouts: dict[str, tuple[RaceTrack, bool]],
) -> list[tuple[RaceTrack, bool]]:
    """Select the same track assets as the physics cloner, in environment order."""
    assets = {}
    for index, cfg in enumerate(plan.asset_cfgs):
        spawn = getattr(cfg, "spawn", None)
        choices = getattr(spawn, "assets_cfg", ())
        path = getattr(choices[0] if choices else spawn, "usd_path", None)
        if isinstance(path, str) and path in layouts:
            assets[index] = layouts[path]
    topology = plan.topology
    selected = {}
    for prototype in np.unique(topology.world_prototype_layout):
        start, end = topology.world_prototype_starts[prototype + 1 : prototype + 3]
        (selected[prototype],) = (assets[i] for i in topology.world_prototypes[start:end] if i in assets)
    return [selected[prototype] for prototype in topology.world_prototype_layout]


class HumanoidGaitRlEnv(DirectRLEnv):
    """Unitree G1 learning to follow commands on three race courses."""

    cfg: HumanoidGaitRlEnvCfg

    def __init__(self, cfg: HumanoidGaitRlEnvCfg, render_mode: str | None = None, **kwargs):
        from .finite_ppo import install_gait_ppo

        cfg.numerics.validate_limits()
        install_gait_ppo(HumanoidGaitRlEnv)
        self.track = RaceTrack(cfg.race_level, cfg.track_width, cfg.sprint_length, cfg.oval_length)
        layouts = cfg.configure_race(self.track)
        super().__init__(cfg, render_mode, **kwargs)
        world_layouts = (
            [next(iter(layouts.values()))] * self.num_envs
            if len(layouts) == 1
            else world_track_layouts(self.scene.clone_plan, layouts)
        )
        if cfg.track_friction_randomization:
            self._randomize_track_friction(world_layouts)

        self._robot, self._contact_sensor, self._height_scanner, self._terrain = [
            self.scene[name] for name in ("robot", "contact_forces", "height_scanner", "terrain")
        ]

        # actions
        self._actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._invalid_transition = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._numerics_step: dict[str, torch.Tensor] = {}
        self._reward_weight_cache: tuple[tuple[float, ...], torch.Tensor] | None = None
        self._logged_step: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._previous_actions = torch.zeros_like(self._actions)

        # Commands are refreshed for the next action in _get_observations.
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        self.race = RaceProgress(
            self.track,
            self.num_envs,
            self.device,
            cfg.forward_speed,
            randomize_speed=cfg.level3_speed_randomization,
            pillar_route_guidance=cfg.pillar_route_guidance,
            lane_widths=[track.width for track, _ in world_layouts],
        )
        self._failed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._new_fall = self._failed.clone()
        self._termination_penalty_due = self._failed.clone()
        self._termination_penalty_paid = self._failed.clone()
        self._new_obstacle_collision = self._failed.clone()
        self._failure_active = self._failed.clone()
        self._knee_on_ground = self._failed.clone()
        self._fence_contact_active = self._failed.clone()
        self._pillar_contact_active = self._failed.clone()
        self._finished = self._failed.clone()
        self._play_outcomes = (
            torch.zeros(4, dtype=torch.int64, device=self.device) if cfg.report_play_outcomes else None
        )
        self._touchdowns = AlternatingTouchdowns(self.num_envs, self.device)
        (self._torso_body_id,), _ = self._robot.find_bodies("torso_link")
        (self._pelvis_body_id,), _ = self._robot.find_bodies("pelvis")
        self._push_force_w = self._commands.new_zeros((self.num_envs, 1, 3)) if cfg.flat_ground_pushes else None
        self._push_recovery = PushRecovery(self.num_envs, self.device) if cfg.flat_ground_pushes else None
        self._push_duration_steps = max(1, round(0.10 / self.step_dt))
        if self.track.level == RaceLevel.LEVEL3:
            self._fallen_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._fence_boundary = FenceBoundary(self._robot, world_layouts, self.device)
        boundary_links = self._fence_boundary.link_ids
        core = (boundary_links == self._pelvis_body_id) | (boundary_links == self._torso_body_id)
        self._ground_penetration = GroundPenetration(
            world_layouts, boundary_links[core], self._fence_boundary.vertices[core], self.device
        )
        if self.track.level == RaceLevel.LEVEL1:
            self._finish_bodies = self._fence_boundary.link_ids
            self._finish_vertices = self._fence_boundary.vertices
            self._previous_finish_xy = torch.zeros(self.num_envs, len(self._finish_bodies), 2, device=self.device)
        meshes = {}
        for track, _ in world_layouts:
            if track not in meshes:
                colliders = [p for p in track.pieces if p.collision]
                vertices, faces = combine_piece_meshes(colliders)
                meshes[track] = convert_to_warp_mesh(vertices, faces, self.device)
        self._track_meshes = tuple(meshes.values())
        self._track_mesh_ids = (
            wp.array([meshes[track].id for track, _ in world_layouts], dtype=wp.uint64, device=self.device)
            if len(meshes) > 1
            else None
        )
        # joint groups used by the rewards
        self._leg_torque_joint_ids, _ = self._robot.find_joints([".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"])
        self._leg_acc_joint_ids, _ = self._robot.find_joints([".*_hip_.*", ".*_knee_joint"])
        self._ankle_joint_ids, _ = self._robot.find_joints([".*_ankle_pitch_joint", ".*_ankle_roll_joint"])
        self._hip_joint_ids, _ = self._robot.find_joints([".*_hip_yaw_joint", ".*_hip_roll_joint"])
        self._hip_pitch_joint_ids, _ = self._robot.find_joints(
            ["left_hip_pitch_joint", "right_hip_pitch_joint"], preserve_order=True
        )
        self._arm_joint_ids, _ = self._robot.find_joints(
            [
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_pitch_joint",
                ".*_elbow_roll_joint",
            ]
        )
        self._torso_joint_ids, _ = self._robot.find_joints(["torso_joint"])

        # bodies: contact sensor indices and the matching articulation body indices, feet ordered [left, right]
        feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self._feet_sensor_ids, _ = self._contact_sensor.find_sensors(feet, preserve_order=True)
        knees = ["left_knee_link", "right_knee_link"]
        self._knee_sensor_ids, _ = self._contact_sensor.find_sensors(knees, preserve_order=True)
        self._torso_sensor_ids, _ = self._contact_sensor.find_sensors("torso_link")
        self._fence_torso_sensor_ids, _ = self.scene["fence_contact"].find_sensors("torso_link")
        self._fence_knee_sensor_ids, _ = self.scene["fence_contact"].find_sensors(knees, preserve_order=True)
        if self.track.level == RaceLevel.LEVEL3:
            self._pillar_torso_sensor_ids, _ = self.scene["pillar_contact"].find_sensors("torso_link")
            self._pillar_knee_sensor_ids, _ = self.scene["pillar_contact"].find_sensors(knees, preserve_order=True)
        self._feet_body_ids, _ = self._robot.find_bodies(feet, preserve_order=True)

        # logging: per-episode sum of each reward term, created the first time a term is seen
        self._episode_sums: dict[str, torch.Tensor] = {}
        # per-episode velocity tracking error, summed over steps and averaged at reset
        self._error_vel_xy_sum = torch.zeros(self.num_envs, device=self.device)
        self._error_vel_yaw_sum = torch.zeros(self.num_envs, device=self.device)

    def _randomize_track_friction(self, world_layouts: list[tuple[RaceTrack, bool]]) -> None:
        manager = self.sim.physics_manager
        model = manager.get_model()
        parts = {p.name: p.material for p in world_layouts[0][0].pieces if p.collision}
        materials = {name: i for i, name in enumerate(sorted(set(parts.values())))}
        material_ids = {
            name: [materials[track_material(material, swap)] for swap in (False, self.track.level == RaceLevel.LEVEL3)]
            for name, material in parts.items()
        }
        shape_ids, codes = [], []
        swaps = np.array([swap for _, swap in world_layouts], dtype=np.intp)
        worlds = model.shape_world.numpy()
        for index, label in enumerate(model.shape_label):
            if worlds[index] < 0 or "/RaceTrack/" not in label:
                continue
            if (ids := material_ids.get(label.rsplit("/", 1)[-1])) is not None:
                shape_ids.append(index)
                codes.append(ids[swaps[worlds[index]]])
        if len(shape_ids) != self.num_envs * len(parts):
            raise RuntimeError("Friction randomization did not find every cloned race track collider")
        scale = np.random.uniform(1 - TRACK_VARIATION, 1 + TRACK_VARIATION, (self.num_envs, len(materials)))
        friction = wp.to_torch(model.shape_material_mu)
        indices = torch.as_tensor(shape_ids, device=friction.device)
        friction[indices] *= torch.as_tensor(
            scale[worlds[shape_ids], codes], device=friction.device, dtype=friction.dtype
        )
        manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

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

    def step(self, action: torch.Tensor):
        self.extras.pop("log", None)
        self._step_reset_causes = None
        result = super().step(action)
        self.extras["numerics"] = self._numerics_step
        self._logged_step = None
        if self._step_reset_causes is not None and self._play_outcomes is None:
            outside, fall, stationary = self._step_reset_causes
            valid = ~self._invalid_transition
            magnitude = action.abs().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
            self.extras["gait_diagnostics"] = {
                "Metrics/action_abs_max": magnitude.amax(),
                "Metrics/action_abs_mean": magnitude.mean(),
                "Metrics/ankle_target_abs_mean": self._processed_actions[:, self._ankle_joint_ids].abs().mean(),
                "Episode_Termination/outside": (outside & valid).sum(),
                "Episode_Termination/fall": (fall & valid).sum(),
                "Episode_Termination/stationary": (stationary & valid).sum(),
                "Episode_Termination/numerical": self._invalid_transition.sum(),
            }
        if self._play_outcomes is not None:
            self._record_play_outcomes(result[2], result[3])
            if not self.sim.is_running():
                # The playback loop handles Ctrl+C and closes the environment on that path.
                raise KeyboardInterrupt
        return result

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._invalid_transition = ~torch.isfinite(actions).all(dim=1)
        self._numerics_step = {"Non-finite action": self._invalid_transition.sum()}
        self._actions = actions.masked_fill(self._invalid_transition[:, None], 0.0)
        self._processed_actions = self.cfg.action_scale * self._actions + self._robot.data.default_joint_pos.torch
        if self._push_force_w is not None:
            phase = (self.common_step_counter + 1) % PUSH_INTERVAL_STEPS
            self._update_flat_ground_push(phase)

    def _update_flat_ground_push(self, phase: int) -> None:
        if phase >= self._push_duration_steps:
            if phase == self._push_duration_steps:
                self._push_force_w.zero_()
            return
        upright_on_road = self.race.can_receive_push() & ~self._failure_active
        if phase != 0:
            # Leaving the eligible area or falling ends this push.
            self._push_force_w.mul_(upright_on_road[:, None, None])
            return
        velocity = self._robot.data.root_lin_vel_w.torch[:, :2]
        moving = (self._commands[:, :2].square().sum(dim=1) > 0.10**2) & (velocity.square().sum(dim=1) >= 0.15**2)
        draws = torch.rand_like(self._push_force_w[:, 0])
        selected = upright_on_road & moving & (draws[:, 0] < 0.30)
        angle = draws[:, 1] * (2 * np.pi)
        magnitude = (100.0 + 100.0 * draws[:, 2]) * selected
        self._push_force_w[:, 0, 0] = angle.cos() * magnitude
        self._push_force_w[:, 0, 1] = angle.sin() * magnitude

    def _apply_action(self) -> None:
        self._robot.set_joint_position_target_index(target=self._processed_actions)
        if self._push_force_w is not None:
            phase = (self.common_step_counter + 1) % PUSH_INTERVAL_STEPS
            if phase < self._push_duration_steps:
                self._robot.instantaneous_wrench_composer.add_forces_and_torques_index(
                    forces=self._push_force_w, body_ids=[self._torso_body_id], is_global=True
                )

    def _reset_envs_from_buffer(self):
        # DirectRLEnv has computed rewards but has not yet selected the reset indices.
        self._mark_invalid_transitions()
        self._capturing_final_obs = True
        try:
            return super()._reset_envs_from_buffer()
        finally:
            self._capturing_final_obs = False

    def _mark_invalid_transitions(self):
        bad = self._invalid_transition
        self.reset_terminated |= bad
        self.reset_time_outs &= ~bad
        self.reset_buf |= bad
        self._finished &= ~bad
        self.reward_buf.masked_fill_(bad, 0.0)
        self.extras["invalid_transition"] = bad

    def _compute_observations(self):
        # Scanner and observation noise are evaluated after the normal reset pass.
        obs = super()._compute_observations()
        bad = ~torch.isfinite(obs["policy"]).all(dim=1)
        if getattr(self, "_capturing_final_obs", False):
            terminal_bad = bad & self.reset_buf
            self._numerics_step["Non-finite terminal observation"] = terminal_bad.sum()
            self._discard_logged_step(terminal_bad.nonzero(as_tuple=True)[0])
            self._invalid_transition |= terminal_bad
            self._mark_invalid_transitions()
            obs["policy"] = obs["policy"].masked_fill(bad[:, None], 0.0)
            return obs
        self._numerics_step["Non-finite policy observation"] = bad.sum()
        ids = bad.nonzero(as_tuple=False).flatten().int()
        if len(ids):
            if hasattr(self, "reward_buf") and self.reward_buf is not None:
                # The normal reset pass has already cleared the episode sums of its worlds.
                self._discard_logged_step(ids[~self.reset_buf[ids]])
                self._invalid_transition |= bad
                self._mark_invalid_transitions()
            self._reset_idx(ids)
            self.scene.write_data_to_sim()
            self.sim.forward()
            fresh = super()._compute_observations()["policy"][ids]
            if not torch.isfinite(fresh).all():
                raise FloatingPointError(f"Non-finite G1 observations after reset in environments {ids.tolist()}")
            obs["policy"][ids] = fresh
        return obs

    def _get_observations(self) -> dict:
        self._previous_actions = self._actions.clone()
        data = self._robot.data
        self._update_commands()
        # Preserve the mounted scanner's yaw-aligned ray grid. Intersect the local lane
        # in addition to the global ground, excluding G1 and other cloned worlds.
        scanner = self._height_scanner
        scan_data = scanner.data
        height_scan = compute_track_heights(
            self._track_meshes[0],
            scan_data.ray_hits_w.torch,
            scanner.ray_starts_w.torch,
            scanner.ray_directions_w.torch,
            scan_data.pos_w.torch,
            self._terrain.env_origins,
            world_mesh_ids=self._track_mesh_ids,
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
        data = self._robot.data
        limits = self.cfg.numerics
        bad_state, state_stats = inspect_physics_state(data, self._contact_sensor.data, limits)
        errors = velocity_command_errors(self)
        terms = compute_rewards(self, self.cfg.rewards, command_errors=errors)
        values = torch.stack(tuple(terms.values()))
        names = tuple(terms)
        weights = tuple(getattr(self.cfg.rewards, name) for name in names)
        if self._reward_weight_cache is None or self._reward_weight_cache[0] != weights:
            self._reward_weight_cache = (weights, values.new_tensor(weights))
        weight_tensor = self._reward_weight_cache[1]
        expected_finish = self.cfg.rewards.finish_bonus * finish_bonus_scale(self)
        weighted, reward, bad_reward, reward_stats = inspect_rewards(
            values, weight_tensor, self.step_dt, names.index("finish_bonus"), expected_finish, limits.step_reward_limit
        )
        self._invalid_transition |= bad_state | bad_reward
        self._numerics_step.update(state_stats)
        self._numerics_step.update(reward_stats)

        # Keep previous valid steps when an episode ends on an invalid transition.
        bad = self._invalid_transition
        logged_rewards = weighted.masked_fill(bad, 0.0)
        if not self._episode_sums:
            self._episode_sums = dict(zip(names, torch.zeros_like(logged_rewards), strict=True))
        for name, value in zip(names, logged_rewards, strict=True):
            self._episode_sums[name] += value

        lin_vel_error, yaw_rate_error = errors
        xy_error = torch.linalg.vector_norm(lin_vel_error, dim=1).masked_fill(bad, 0.0)
        yaw_error = yaw_rate_error.abs().masked_fill(bad, 0.0)
        self._error_vel_xy_sum += xy_error
        self._error_vel_yaw_sum += yaw_error
        self._logged_step = logged_rewards, xy_error, yaw_error
        return reward.masked_fill(bad, 0.0)

    def _discard_logged_step(self, ids):
        """Remove an invalid step discovered when computing observations."""
        if self._logged_step is None or len(ids) == 0:
            return
        rewards, xy_error, yaw_error = self._logged_step
        for total, value in zip(self._episode_sums.values(), rewards, strict=True):
            total[ids] -= value[ids]
        self._error_vel_xy_sum[ids] -= xy_error[ids]
        self._error_vel_yaw_sum[ids] -= yaw_error[ids]

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length
        level = self.track.level
        data = self._robot.data
        contact = self._contact_sensor.data
        torso = contact.net_normal_forces_w_history.torch[:, :, self._torso_sensor_ids]
        fence = self.scene["fence_contact"].data.normal_force_matrix_w_history.torch
        # Remove obstacle forces before treating torso contact as a fall.
        torso_fence = fence[:, :, self._fence_torso_sensor_ids].sum(dim=-2)
        torso = torso - torso_fence
        knee_forces = contact.net_normal_forces_w.torch[:, self._knee_sensor_ids]
        knee_ground_forces = knee_forces - fence[:, 0, self._fence_knee_sensor_ids].sum(dim=-2)
        fence_contact = fence[:, 0].ne(0).flatten(1).any(1)
        new_collision = fence_contact & ~self._fence_contact_active
        if level == RaceLevel.LEVEL3:
            pillar = self.scene["pillar_contact"].data.normal_force_matrix_w_history.torch
            torso = torso - pillar[:, :, self._pillar_torso_sensor_ids].sum(dim=-2)
            knee_ground_forces = knee_ground_forces - pillar[:, 0, self._pillar_knee_sensor_ids].sum(dim=-2)
            pillar_contact = pillar[:, 0].ne(0).flatten(1).any(1)
            new_collision |= pillar_contact & ~self._pillar_contact_active
            self._pillar_contact_active.copy_(pillar_contact)
        torso_contact = torso.norm(dim=-1).flatten(1).amax(1) > self.cfg.torso_contact_threshold
        tipped_over = data.projected_gravity_b.torch[:, 2] > -0.5
        penetrated = self._ground_penetrated()
        fallen = torso_contact | tipped_over | penetrated
        outside = self._fence_exceeded()
        failure = fallen | outside | fence_contact | self._pillar_contact_active
        if level == RaceLevel.LEVEL3:
            new_fall = fallen & ~self._failure_active
            self._fallen_steps[:] = torch.where(fallen, self._fallen_steps + 1, 0)
            reset_for_fall = self._fallen_steps >= 50
        else:
            new_fall = reset_for_fall = fallen
        self._failed[:] = new_fall | new_collision | outside
        self._new_fall.copy_(new_fall)
        self._new_obstacle_collision.copy_(new_collision)
        self._failure_active.copy_(fallen)
        self._fence_contact_active.copy_(fence_contact)
        position = self._position()
        reset_for_stationary = self.race.stationary_timeout(position, fallen, self.step_dt)
        planar_velocity = data.root_lin_vel_w.torch[:, :2]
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
                & (crossing_y.abs() <= self.race.half_widths[:, None])
            ).any(1)
            previous.copy_(points[..., :2])
            self.race.record_sprint_progress(position, failure)
            forward_speed = planar_velocity[:, 0]
        else:
            crossed = self.race.update(position, failure, fallen=fallen | outside)
            forward_speed = (planar_velocity * self.race.course_tangent).sum(dim=1)
        rewards_cfg = self.cfg.rewards
        self._knee_on_ground.copy_((knee_ground_forces.norm(dim=-1) > rewards_cfg.knee_ground_force_threshold).any(1))
        foot_forces_z = contact.net_normal_forces_w.torch[:, self._feet_sensor_ids, 2]
        foot_pos = data.body_pos_w.torch[:, self._feet_body_ids]
        foot_separation = foot_pos[:, 0] - foot_pos[:, 1]
        self._touchdowns.update(
            foot_forces_z,
            self.episode_length_buf,
            foot_pos[..., :2],
            failure,
            rewards_cfg,
            course_tangent=None if level == RaceLevel.LEVEL1 else self.race.course_tangent,
        )
        torso_yaw = yaw_quat(data.body_quat_w.torch[:, self._torso_body_id])
        left_ahead = quat_apply_inverse(torso_yaw, foot_separation)[:, 0]
        forward_gait = (
            ~failure
            & self.race.on_flat_road()
            & (forward_speed >= rewards_cfg.gait_min_forward_speed)
            & (self._commands[:, 0] >= rewards_cfg.gait_min_forward_speed)
            & (self._commands[:, 1].abs() <= rewards_cfg.sideways_error_tolerance)
            & (self._commands[:, 2].abs() <= rewards_cfg.gait_max_yaw_rate)
        )
        self._touchdowns.update_leading_foot(left_ahead, forward_gait, rewards_cfg.gait_lead_separation)
        if self._push_recovery is not None:
            self._push_recovery.update(self._push_force_w.ne(0).any(dim=(1, 2)), fallen)
        self._finished[:] = crossed & ~(fallen | outside | self._invalid_transition)
        failure_event = (new_fall | outside | reset_for_stationary) & ~self._finished
        self._termination_penalty_due.copy_(failure_event & ~self._termination_penalty_paid)
        self._termination_penalty_paid |= self._termination_penalty_due
        terminated = self._finished | outside | reset_for_fall | reset_for_stationary
        truncated = time_out & ~terminated
        # Count each world once, with numerical failure taking precedence after observations.
        self._step_reset_causes = (
            outside,
            reset_for_fall & ~outside,
            reset_for_stationary & ~(outside | reset_for_fall | self._finished),
        )
        if self._play_outcomes is not None:
            self._play_finish_steps = self.episode_length_buf * self._finished
        return terminated, truncated

    def _fence_exceeded(self):
        data = self._robot.data
        return self._fence_boundary.exceeded(data.body_pos_w.torch, data.body_quat_w.torch, self._terrain.env_origins)

    def _ground_penetrated(self):
        data = self._robot.data
        return self._ground_penetration.exceeded(
            data.body_pos_w.torch, data.body_quat_w.torch, self._terrain.env_origins
        )

    def _record_play_outcomes(self, terminated, truncated):
        finish_steps = self._play_finish_steps.masked_fill(self._invalid_transition, 0)
        completed = finish_steps.count_nonzero()
        self._play_outcomes.add_(
            torch.stack((completed, terminated.sum() - completed, truncated.sum(), finish_steps.sum()))
        )

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = wp.to_torch(self._robot._ALL_INDICES)
        # Save the actual episode length before clearing its buffers.
        episode_steps = self.episode_length_buf[env_ids].float().clamp_min(1.0)
        self._robot.reset(env_ids)
        if self._push_force_w is not None:
            self._push_force_w[env_ids] = 0.0
            self._push_recovery.reset(env_ids)
        super()._reset_idx(env_ids)
        index_fill_(self._actions, env_ids, 0.0)
        index_fill_(self._previous_actions, env_ids, 0.0)

        # Start centered on the stripe in the local race frame.
        default_root_pose = self._robot.data.default_root_pose.torch[env_ids]
        root_pose = default_root_pose.clone()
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

        # Sample episode progress before clearing the course state for these worlds.
        extras = {
            "Metrics/farthest_valid_progress_m": self.race.farthest_valid_progress[env_ids].mean(),
        }
        if self.track.level == RaceLevel.LEVEL3:
            extras["Metrics/terrain_pass_fraction"] = self.race.terrain_pass_fraction(env_ids)

        # Reset checkpoint progression only for the worlds that just ended.
        self.race.reset(env_ids, spawn_xy=default_root_pose[:, :2])
        self._touchdowns.reset(env_ids)
        if self.track.level == RaceLevel.LEVEL1:
            self._previous_finish_xy[env_ids] = 0.0
        if self.track.level == RaceLevel.LEVEL3:
            self._fallen_steps[env_ids] = 0

        # logging
        for key in self._episode_sums:
            totals = self._episode_sums[key][env_ids]
            extras["Episode_Reward/" + key] = totals.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).mean() / (
                self.max_episode_length_s
            )
            index_fill_(self._episode_sums[key], env_ids, 0.0)
        extras["Episode_Termination/failed"] = (self.reset_terminated[env_ids] & ~self._finished[env_ids]).sum()
        extras["Episode_Termination/finished"] = self._finished[env_ids].sum()
        self._failed[env_ids] = False
        self._new_fall[env_ids] = False
        self._termination_penalty_due[env_ids] = False
        self._termination_penalty_paid[env_ids] = False
        self._new_obstacle_collision[env_ids] = False
        self._failure_active[env_ids] = False
        self._knee_on_ground[env_ids] = False
        self._fence_contact_active[env_ids] = False
        self._pillar_contact_active[env_ids] = False
        self._finished[env_ids] = False
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids])
        for name, errors in (("error_vel_xy", self._error_vel_xy_sum), ("error_vel_yaw", self._error_vel_yaw_sum)):
            per_step = errors[env_ids] / episode_steps
            extras["Metrics/" + name] = per_step.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).mean()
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
