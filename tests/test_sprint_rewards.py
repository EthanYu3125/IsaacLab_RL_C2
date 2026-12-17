"""Regression tests for shared gait and race rewards."""

import math
from types import SimpleNamespace

import pytest
import torch

from isaaclab.utils.math import quat_from_euler_xyz

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv, PushRecovery
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.numerics import NumericsCfg
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.rewards import RewardsCfg, compute_rewards
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.touchdown import AlternatingTouchdowns

pytestmark = pytest.mark.unit

GAIT_TERMS = {
    "termination",
    "obstacle_collision",
    "track_lin_vel_y_exp",
    "track_ang_vel_z_exp",
    "sideways_command_error",
    "turning_command_error",
    "ang_vel_xy_l2",
    "flat_orientation_l2",
    "torso_backward_lean_l2",
    "torso_heading_error_l2",
    "torso_lateral_lean_l2",
    "dof_torques_l2",
    "dof_acc_l2",
    "action_rate_l2",
    "dof_pos_limits",
    "ankle_target_excess_l2",
    "joint_deviation_hip",
    "joint_deviation_arms",
    "joint_deviation_torso",
    "feet_air_time",
    "feet_slide",
    "feet_toe_out_l2",
    "feet_toe_first_l2",
    "upright_height",
    "knee_ground_contact",
}


def add_neutral_gait_state(env, forces):
    """Supply zero gait penalties without a simulation, using body 0 for torso and 1/2 for feet."""
    count = env._commands.shape[0]
    joints = torch.zeros(count, 37)
    data = env._robot.data
    if not hasattr(data, "root_pos_w"):
        data.root_pos_w = SimpleNamespace(torch=torch.zeros(count, 3))
    if not hasattr(data, "root_quat_w"):
        data.root_quat_w = SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.0, 1.0]] * count))
    if not hasattr(data, "body_quat_w"):
        data.body_quat_w = SimpleNamespace(torch=data.root_quat_w.torch[:, None])
    if data.body_quat_w.torch.shape[1] == 1:
        data.body_quat_w.torch = data.body_quat_w.torch.expand(-1, 3, -1).clone()
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.ones(count, dtype=torch.long)
    if isinstance(env.race, SimpleNamespace):
        env.race.forward_progress = torch.zeros(count)
        env.race.farthest_valid_progress = torch.zeros(count)
        env.race.terrain_passes = torch.zeros(count, dtype=torch.long)
        env.race.pillar_passed = torch.zeros(count, dtype=torch.bool)
        env.race.pillar_rows_passed = torch.zeros(count, dtype=torch.long)
        env.race.in_pillars = torch.zeros(count, dtype=torch.bool)
        env.race.pillar_guidance_active = torch.zeros(count, dtype=torch.bool)
        env.race.approaching_pillars = torch.zeros(count, dtype=torch.bool)
    data.joint_pos = SimpleNamespace(torch=joints)
    data.default_joint_pos = SimpleNamespace(torch=joints)
    data.joint_acc = SimpleNamespace(torch=joints)
    data.joint_vel = SimpleNamespace(torch=joints.clone())
    data.soft_joint_pos_limits = SimpleNamespace(torch=torch.stack((joints - 1.0, joints + 1.0), dim=-1))
    data.root_ang_vel_b = SimpleNamespace(torch=torch.zeros(count, 3))
    data.projected_gravity_b = SimpleNamespace(torch=torch.tensor([[0.0, 0.0, -1.0]] * count))
    data.body_lin_vel_w = SimpleNamespace(torch=torch.zeros(count, 3, 3))
    if not hasattr(data, "body_pos_w"):
        data.body_pos_w = SimpleNamespace(torch=torch.zeros(count, 3, 3))
    if data.body_pos_w.torch.shape[1] == 1:
        data.body_pos_w.torch = data.body_pos_w.torch.expand(-1, 3, -1).clone()
    env._robot.actuators = SimpleNamespace(applied_effort=SimpleNamespace(torch=joints))
    current_forces = torch.cat((forces[:, 0], forces.new_zeros((count, 2, 3))), dim=1)
    current_forces[:, 1:3, 2] = 5.0
    env._contact_sensor = SimpleNamespace(
        data=SimpleNamespace(
            current_air_time=SimpleNamespace(torch=torch.zeros(count, 3)),
            current_contact_time=SimpleNamespace(torch=torch.zeros(count, 3)),
            net_normal_forces_w=SimpleNamespace(torch=current_forces),
            net_normal_forces_w_history=SimpleNamespace(torch=forces),
        ),
    )
    env._actions = env._previous_actions = joints
    env._processed_actions = joints.clone()
    env._leg_torque_joint_ids = env._leg_acc_joint_ids = [0, 1]
    env._ankle_joint_ids = env._hip_joint_ids = [0, 1]
    env._hip_pitch_joint_ids = [2, 3]
    env._arm_joint_ids = env._torso_joint_ids = [0]
    env._feet_sensor_ids = env._feet_body_ids = [1, 2]
    env._knee_sensor_ids = [3, 4]
    env._fence_knee_sensor_ids = [1, 2]
    env._pillar_knee_sensor_ids = [2, 3]
    env._pelvis_body_id = 0
    env._torso_body_id = 0
    env._failure_active = env._failed.clone()
    env._invalid_transition = torch.zeros(count, dtype=torch.bool)
    env._numerics_step = {}
    env._reward_weight_cache = None
    env._outside_fence = torch.zeros(count, dtype=torch.bool)
    env._fence_exceeded = lambda: env._outside_fence
    env._below_ground = torch.zeros(count, dtype=torch.bool)
    env._ground_penetrated = lambda: env._below_ground
    if not hasattr(env, "_play_outcomes"):
        env._play_outcomes = None
    env._knee_on_ground = torch.zeros_like(env._failed)
    env._new_fall = torch.zeros_like(env._failed)
    env._termination_penalty_due = torch.zeros_like(env._failed)
    env._termination_penalty_paid = torch.zeros_like(env._failed)
    env._new_obstacle_collision = torch.zeros_like(env._failed)
    env._fence_contact_active = torch.zeros_like(env._failed)
    env._pillar_contact_active = torch.zeros_like(env._failed)
    env._touchdowns = AlternatingTouchdowns(count, "cpu")
    env._touchdowns.support.fill_(True)
    env._push_recovery = None


def test_progress_credits_new_in_lane_distance_only():
    race = RaceProgress(RaceTrack(), 2, "cpu")
    active = torch.tensor([False, False])
    for x0, y0, x1, y1, expected in (
        (0.0, 0.0, 2.0, 0.0, [0, 2]),
        (1.0, 0.0, 1.0, 0.0, [1, 0]),
        (0.5, 0.0, 2.0, 0.0, [0, 0]),
        (1.0, 0.0, 3.0, 2.0, [0, 0]),
        (4.0, 2.0, 4.0, 0.0, [0, 0]),
        (2.0, 0.0, 5.0, 0.0, [0, 1]),
        (5.0, 0.0, 11.0, 0.0, [1, 5]),
    ):
        race.record_sprint_progress(torch.tensor([[x0, y0], [x1, y1]]), active)
        torch.testing.assert_close(race.forward_progress, torch.tensor(expected, dtype=torch.float32))
    race.reset(torch.tensor([0]))
    assert race.farthest_progress.tolist() == [0, 10]
    assert race.farthest_valid_progress.tolist() == [0, 10]
    assert race.forward_progress.tolist() == [0, 5]
    race.record_sprint_progress(torch.tensor([[2.0, 0.0], [10.0, 0.0]]), torch.tensor([True, False]))
    assert race.forward_progress.tolist() == [0, 0]
    assert race.farthest_valid_progress.tolist() == [0, 10]


@pytest.mark.parametrize("level", list(RaceLevel))
def test_termination_penalty_scales_with_course_completion(level):
    track = RaceTrack(level)
    progress = torch.tensor([-0.1, 0.0, 0.25, 0.5, 0.75, 1.0, 1.1, 0.5])
    count = len(progress)
    race = RaceProgress(track, count, "cpu")
    race.farthest_valid_progress.copy_(progress * track.length)
    env = SimpleNamespace(
        track=track,
        race=race,
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(count, 3)))),
        _commands=torch.zeros(count, 3),
        _finished=torch.zeros(count, dtype=torch.bool),
        _failed=torch.zeros(count, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    env._termination_penalty_due[:-1] = True
    weights = RewardsCfg()
    actual = compute_rewards(env, weights, command_errors=(env._commands[:, :2], env._commands[:, 2]))["termination"]
    expected = torch.tensor([1.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.2, 0.0]) * weights.termination
    torch.testing.assert_close(actual * env.step_dt * weights.termination, expected)

    env._commands[:, 0] = torch.tensor([1.0, 0.0, 1.0, 0.8, 1.0, 0.8, 0.0, -1.0])
    race.forward_progress.copy_(torch.tensor([0.02, 0.0, 0.035, 0.03, 0.01, 0.0, 0.01, 0.01]))
    progress_reward = compute_rewards(env, weights, command_errors=(env._commands[:, :2], env._commands[:, 2]))
    actual_progress = progress_reward["course_progress"] * env.step_dt * weights.course_progress
    torch.testing.assert_close(actual_progress, torch.tensor([0.2, 0.0, 0.2, 0.16, 0.1, 0.0, 0.0, 0.0]))


def test_pillar_relaxation_allows_steering_and_keeps_collision_penalty():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 6, "cpu")
    race.course_tangent[:] = torch.tensor([1.0, 0.0])
    gait_quat = quat_from_euler_xyz(torch.zeros(6), torch.zeros(6), torch.full((6,), 0.4))
    data = SimpleNamespace(
        root_lin_vel_w=SimpleNamespace(
            torch=torch.tensor(
                [
                    [0.5, 0.8, 0.0],
                    [0.25, 0.8, 0.0],
                    [0.25, 0.8, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, -0.5, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            )
        ),
        root_ang_vel_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.8]] * 6)),
        body_quat_w=SimpleNamespace(torch=gait_quat[:, None]),
    )
    commands = torch.tensor([[1.0, 0.0, 0.0]] * 4 + [[0.0, 0.5, 0.0], [0.0, 0.0, 0.5]])
    env = SimpleNamespace(
        track=track,
        race=race,
        step_dt=0.02,
        _robot=SimpleNamespace(data=data),
        _commands=commands,
        _finished=torch.zeros(6, dtype=torch.bool),
        _failed=torch.zeros(6, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(6, 1, 3, 3))
    env._touchdowns.forward_step_length.fill_(0.3)
    race.in_pillars[2] = True
    env._new_obstacle_collision[2] = True
    cfg = RewardsCfg()
    terms = compute_rewards(env, cfg)
    for name in ("sideways_command_error", "turning_command_error", "torso_heading_error_l2"):
        assert terms[name][1] > 0
        assert terms[name][2] == 0
    for name in ("track_lin_vel_y_exp", "track_ang_vel_z_exp"):
        assert terms[name][1] > 0
        assert terms[name][2] == 0
    torch.testing.assert_close(
        terms["alternating_touchdown"] * env.step_dt,
        torch.tensor([0.3 * math.exp(-1.0), 0.3 * math.exp(-2.25), 0.3 * math.exp(-2.25), 0.0, 0.0, 0.0]),
    )
    assert terms["obstacle_collision"][2] * cfg.obstacle_collision * env.step_dt == cfg.obstacle_collision

    race.pillar_guidance_active[2] = True
    guided_terms = compute_rewards(env, cfg)
    for name in ("track_lin_vel_y_exp", "track_ang_vel_z_exp"):
        torch.testing.assert_close(guided_terms[name][2], terms[name][1])
    for name in ("sideways_command_error", "turning_command_error", "torso_heading_error_l2", "obstacle_collision"):
        torch.testing.assert_close(guided_terms[name], terms[name])

    race.in_pillars[2] = False
    after_exit = compute_rewards(env, cfg)
    for name in ("sideways_command_error", "turning_command_error", "torso_heading_error_l2"):
        assert after_exit[name][2] == terms[name][1]


def test_persistent_lead_and_hip_flexion_reward_follow_the_swing_foot():
    count = 4
    track = RaceTrack()
    cfg = RewardsCfg()
    data = SimpleNamespace(
        root_lin_vel_w=SimpleNamespace(torch=torch.tensor([[0.8, 0.0, 0.0]] * count)),
        root_ang_vel_w=SimpleNamespace(torch=torch.zeros(count, 3)),
    )
    env = SimpleNamespace(
        track=track,
        race=RaceProgress(track, count, "cpu"),
        step_dt=0.02,
        _robot=SimpleNamespace(data=data),
        _commands=torch.tensor([[0.8, 0.0, 0.0]] * count),
        _finished=torch.zeros(count, dtype=torch.bool),
        _failed=torch.zeros(count, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    env._touchdowns.support[:, 0] = False
    env._touchdowns.support[1] = torch.tensor([True, False])
    data.joint_vel.torch[:, 2:4] = torch.tensor([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [-1.0, 0.0]])
    data.body_lin_vel_w.torch[:, 1:, 0] = 1.0
    eligible = torch.tensor([True, True, True, False])
    for _ in range(30):
        env._touchdowns.update_leading_foot(torch.full((count,), 0.2), eligible, cfg.gait_lead_separation)
    assert not compute_rewards(env, cfg)["same_leading_foot_l2"].any()
    for _ in range(20):
        env._touchdowns.update_leading_foot(torch.tensor([0.0, -0.2, 0.2, 0.2]), eligible, cfg.gait_lead_separation)
    env._push_recovery = PushRecovery(count, "cpu")
    env._push_recovery.awarded[2] = True
    terms = compute_rewards(env, cfg)
    torch.testing.assert_close(terms["same_leading_foot_l2"], torch.tensor([1.0, 0.0, 1.0, 0.0]))
    torch.testing.assert_close(terms["swing_hip_flexion"], torch.tensor([1.0, 1.0, 0.0, 0.0]))
    torch.testing.assert_close(
        terms["push_recovery_bonus"] * cfg.push_recovery_bonus * env.step_dt,
        torch.tensor([0.0, 0.0, cfg.push_recovery_bonus, 0.0]),
    )


@pytest.mark.parametrize("long_stride", [0.5, 0.6])
def test_touchdown_reward_follows_same_foot_stride_and_requires_forward_motion(long_stride):
    track = RaceTrack()
    race = RaceProgress(track, 4, "cpu")
    data = SimpleNamespace(
        root_lin_vel_w=SimpleNamespace(torch=torch.tensor([[1.0, 0, 0], [0, 0, 0], [-1.0, 0, 0], [1.05, 0, 0]])),
        root_ang_vel_w=SimpleNamespace(torch=torch.tensor([[0.0, 0, 0], [0, 0.0, 0.5], [0, 0, 0], [0, 0, 0]])),
    )
    env = SimpleNamespace(
        track=track,
        race=race,
        step_dt=0.02,
        _robot=SimpleNamespace(data=data),
        _commands=torch.tensor([[1.0, 0, 0]] * 4),
        _finished=torch.zeros(4, dtype=torch.bool),
        _failed=torch.zeros(4, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(4, 1, 3, 3))
    weights = RewardsCfg()
    env._touchdowns.support.zero_()
    landings = torch.tensor([[10, 0], [10, 0], [0, 10], [0, 10]], dtype=torch.float32)
    previous_x = torch.tensor([[-0.15, 0.0], [-0.2, 0.0], [0.0, -0.2], [0.0, 0.4 - long_stride]])
    current_x = torch.tensor([[0.15, 0.0], [0.3, 0.0], [0.0, 0.3], [0.0, 0.4]])
    previous_xy = torch.stack((previous_x, torch.zeros_like(previous_x)), dim=-1)
    current_xy = torch.stack((current_x, torch.zeros_like(current_x)), dim=-1)
    env._touchdowns.update(landings, torch.full((4,), 2), previous_xy, env._failed, weights)
    env._touchdowns.update(torch.zeros_like(landings), torch.full((4,), 3), previous_xy, env._failed, weights)
    env._touchdowns.update(landings, torch.full((4,), 4), current_xy, env._failed, weights)
    terms = compute_rewards(env, weights)
    assert set(terms) == GAIT_TERMS | {
        "forward_progress",
        "course_progress",
        "finish_bonus",
        "terrain_pass_bonus",
        "pillar_pass_bonus",
        "pillar_row_pass_bonus",
        "both_feet_airborne",
        "prolonged_double_support",
        "standstill",
        "alternating_touchdown",
        "overspeed_l2",
        "fence_proximity_l2",
        "push_recovery_bonus",
        "same_leading_foot_l2",
        "swing_hip_flexion",
    }
    assert all(isinstance(getattr(weights, name), (int, float)) for name in terms)
    assert all(value.shape == (4,) for value in terms.values())
    assert not terms["terrain_pass_bonus"].any()
    assert not terms["pillar_pass_bonus"].any()
    assert not terms["pillar_row_pass_bonus"].any()
    expected = torch.tensor([0.30, 0.0, 0.0, 0.50 * math.exp(-0.01)]) * weights.alternating_touchdown
    touchdown_bonus = terms["alternating_touchdown"] * env.step_dt * weights.alternating_touchdown
    torch.testing.assert_close(touchdown_bonus, expected)
    for level in (RaceLevel.LEVEL2, RaceLevel.LEVEL3):
        env.track = RaceTrack(level)
        race = env.race = RaceProgress(env.track, 4, "cpu")
        race.course_tangent[:] = torch.tensor([1.0, 0.0])
        circuit_terms = compute_rewards(env, weights)
        assert set(circuit_terms) == set(terms)
        for name, value in circuit_terms.items():
            torch.testing.assert_close(value, terms[name])
    race.terrain_passes[0] = 1
    race.pillar_passed[1] = True
    race.pillar_rows_passed[1] = 1
    circuit_terms = compute_rewards(env, weights)
    for name, counts in (("terrain_pass_bonus", [1.0, 0.0, 0.0, 0.0]), ("pillar_pass_bonus", [0.0, 1.0, 0.0, 0.0])):
        weight = getattr(weights, name)
        torch.testing.assert_close(circuit_terms[name] * env.step_dt * weight, torch.tensor(counts) * weight)
    row_reward = circuit_terms["pillar_row_pass_bonus"] * env.step_dt * weights.pillar_row_pass_bonus
    torch.testing.assert_close(row_reward, torch.tensor([0.0, weights.pillar_row_pass_bonus, 0.0, 0.0]))


def test_command_tracking_scores_and_grades_sideways_and_turning_errors():
    commands = torch.tensor([[1.0, 0.0, 0.0]] * 4 + [[1.0, 0.5, -0.5]] * 3 + [[1.0, -0.5, 0.5]])
    actual = torch.tensor(
        [
            [1.0, 0.0, 0.0],  # All commands matched.
            [0.5, 0.0, 0.0],  # Forward error only.
            [1.0, 0.2, 0.0],  # Lateral drift with a zero sideways command.
            [1.0, 0.0, -0.2],  # Yaw drift with a zero turning command.
            [1.0, 0.4, -0.4],  # Both errors within tolerance.
            [1.0, 0.2, 0.0],  # Undertracking without a strong opposite motion.
            [1.0, -0.2, 0.2],
            [1.0, 0.2, -0.2],
        ]
    )
    count = len(commands)
    track = RaceTrack()
    inactive = torch.zeros(count, dtype=torch.bool)
    env = SimpleNamespace(
        track=track,
        race=RaceProgress(track, count, "cpu"),
        step_dt=0.02,
        _robot=SimpleNamespace(
            data=SimpleNamespace(
                root_lin_vel_w=SimpleNamespace(torch=torch.column_stack((actual[:, :2], torch.zeros(count)))),
                root_ang_vel_w=SimpleNamespace(torch=torch.column_stack((torch.zeros(count, 2), actual[:, 2]))),
            )
        ),
        _commands=commands,
        _finished=inactive,
        _failed=inactive,
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    cfg = RewardsCfg()
    terms = compute_rewards(env, cfg)

    assert cfg.tracking_std == 0.5 and cfg.yaw_tracking_std == 1.0
    expected = torch.exp(-((commands - actual) / torch.tensor([0.5, 0.5, 1.0])).square())
    assert "track_lin_vel_x_exp" not in terms
    torch.testing.assert_close(terms["track_lin_vel_y_exp"], expected[:, 1])
    torch.testing.assert_close(terms["track_ang_vel_z_exp"], expected[:, 2])
    torch.testing.assert_close(terms["sideways_command_error"], torch.tensor([0.0, 0, 1, 0, 0, 1, 3, 3]))
    torch.testing.assert_close(terms["turning_command_error"], torch.tensor([0.0, 0, 0, 1, 0, 1, 3, 3]))


def test_forward_progress_and_stride_track_only_forward_inside_and_outside_pillars():
    commands = torch.tensor([[0.8, 0.4, 0.5]] * 12 + [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 0.5]])
    count = len(commands)
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, count, "cpu")
    race.course_tangent[:] = torch.tensor([1.0, 0.0])
    race.in_pillars[4:8] = True
    race.in_pillars[14] = True
    race.pillar_guidance_active[4:8] = True
    actual = commands.clone()
    actual[[1, 5], 0] -= 0.5
    actual[[2, 6], 1] -= 0.5
    actual[[3, 7], 2] -= 1.0
    velocity = torch.zeros(count, 3)
    velocity[:, :2] = actual[:, :2]
    env = SimpleNamespace(
        track=track,
        race=race,
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=velocity))),
        _commands=commands,
        _finished=torch.zeros(count, dtype=torch.bool),
        _failed=torch.zeros(count, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    env._touchdowns.forward_step_length.fill_(0.6)
    env._failed[8] = True
    env._failure_active[9] = True
    env._fence_contact_active[10] = True
    env._pillar_contact_active[11] = True
    cfg = RewardsCfg()
    terms = compute_rewards(env, cfg, command_errors=(commands[:, :2] - actual[:, :2], commands[:, 2] - actual[:, 2]))
    partial = math.exp(-1)
    expected = torch.tensor([1.0, partial, 1.0, 1.0, 1.0, partial, 1.0, 1.0, 0, 0, 0, 0, 0, 1, 0])
    torch.testing.assert_close(terms["forward_progress"], expected)
    assert terms["forward_progress"].max() * env.step_dt * cfg.forward_progress == pytest.approx(0.20)
    stride_rewards = terms["alternating_touchdown"] * env.step_dt * cfg.alternating_touchdown
    torch.testing.assert_close(stride_rewards[:12], expected[:12] * (0.5 * cfg.alternating_touchdown))
    sideways = terms["track_lin_vel_y_exp"] * env.step_dt * cfg.track_lin_vel_y_exp
    turning = terms["track_ang_vel_z_exp"] * env.step_dt * cfg.track_ang_vel_z_exp
    torch.testing.assert_close(sideways[:3], torch.tensor([0.20, 0.20, 0.20 * partial]))
    torch.testing.assert_close(turning[[0, 1, 3]], torch.tensor([0.30, 0.30, 0.30 * partial]))
    assert not sideways[8:13].any() and not turning[8:13].any()


@pytest.mark.parametrize("level", list(RaceLevel))
def test_torso_backward_lean_penalty_uses_the_torso_and_respects_tolerance_and_cap(level):
    rear = torch.deg2rad(torch.tensor([0.0, -20.0, 0.0, 10.0, 15.0, 20.0, 30.0, 40.0, 20.0]))
    roll = torch.deg2rad(torch.tensor([0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 15.0]))
    yaw = torch.deg2rad(torch.tensor([0.0, 0.0, 90.0, 0.0, 0.0, 0.0, 0.0, 0.0, 140.0]))
    count = rear.numel()
    inactive = torch.zeros(count, dtype=torch.bool)
    track = RaceTrack(level)
    env = SimpleNamespace(
        track=track,
        race=RaceProgress(track, count, "cpu"),
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(count, 3)))),
        _commands=torch.zeros(count, 3),
        _finished=inactive,
        _failed=inactive,
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    # The pelvis stays upright in every case, while the torso can pitch independently.
    env._robot.data.body_quat_w.torch[:, 0] = quat_from_euler_xyz(roll, -rear, yaw)
    cfg = RewardsCfg()
    terms = compute_rewards(env, cfg, command_errors=(env._commands[:, :2], env._commands[:, 2]))
    assert not terms["flat_orientation_l2"].any()
    torch.testing.assert_close(
        terms["torso_backward_lean_l2"],
        torch.tensor([0.0, 0.0, 0.0, 0.0, 0.25, 1.0, 4.0, 4.0, 1.0]),
    )


@pytest.mark.parametrize("level", list(RaceLevel))
def test_torso_heading_and_lean_penalties_follow_the_course_symmetrically(level):
    course_yaw = torch.deg2rad(torch.tensor([0.0, 0.0, 0.0, 0.0, 60.0, -60.0, 175.0, 0.0, 0.0, 0.0]))
    if level == RaceLevel.LEVEL1:
        course_yaw.zero_()
    yaw_delta = torch.tensor([0.0, 30.0, -30.0, 8.0, 0.0, 0.0, 20.0, 30.0, 30.0, 30.0])
    roll = torch.tensor([0.0, 15.0, -15.0, 4.0, 9.0, -9.0, 0.0, 15.0, 15.0, 0.0])
    pitch = torch.deg2rad(torch.full_like(roll, 20.0))
    commands = torch.column_stack(
        (
            torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 2.0, 0.0]),
            torch.zeros_like(roll),
            torch.tensor([0.0, 0.0, 0.0, 0.0, 0.4, -0.4, 0.0, 0.0, 0.0, -0.5]),
        )
    )
    count = len(roll)
    track = RaceTrack(level)
    race = RaceProgress(track, count, "cpu")
    race.course_tangent = torch.column_stack((course_yaw.cos(), course_yaw.sin()))
    env = SimpleNamespace(
        track=track,
        race=race,
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(count, 3)))),
        _commands=commands,
        _finished=torch.zeros(count, dtype=torch.bool),
        _failed=torch.zeros(count, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    # A torso twist must count even while the pelvis pose is upright and facing forward.
    env._robot.data.body_quat_w.torch[:, 0] = quat_from_euler_xyz(
        torch.deg2rad(roll), pitch, course_yaw + torch.deg2rad(yaw_delta)
    )
    env._failure_active[8] = True
    terms = compute_rewards(env, RewardsCfg(), command_errors=(commands[:, :2], commands[:, 2]))
    torch.testing.assert_close(
        terms["torso_heading_error_l2"], torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 1.0])
    )
    torch.testing.assert_close(
        terms["torso_lateral_lean_l2"], torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    )


@pytest.mark.parametrize("level", list(RaceLevel))
@pytest.mark.parametrize("pitch_sign", [1.0, -1.0], ids=["toe-first", "heel-first"])
def test_foot_penalties_respect_travel_direction_surface_slope_and_contact_phase(level, pitch_sign):
    count = 9
    track = RaceTrack(level)
    inactive = torch.zeros(count, dtype=torch.bool)
    commands = torch.tensor([[1.0, 0.0, 0.0]] * count)
    commands[-1, 0] = 0.0
    env = SimpleNamespace(
        track=track,
        race=RaceProgress(track, count, "cpu"),
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(count, 3)))),
        _commands=commands,
        _finished=inactive,
        _failed=inactive,
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    env._robot.data.root_lin_vel_w.torch[:, 0] = 1.0
    left_yaw = torch.tensor([30.0, 0, -30, 30, 0, 0, 0, 0, 0])
    right_yaw = torch.tensor([0.0, -30, 30, 0, 0, 0, 0, 0, 0])
    left_pitch = pitch_sign * torch.tensor([0.0, 8, 0, 0, 32, 32, 22, 35, 32])
    zero = torch.zeros(count)
    quat = env._robot.data.body_quat_w.torch
    quat[:, 1] = quat_from_euler_xyz(zero, torch.deg2rad(left_pitch), torch.deg2rad(left_yaw))
    quat[:, 2] = quat_from_euler_xyz(zero, zero, torch.deg2rad(right_yaw))
    env._touchdowns.support[3, 0] = False
    contact = env._contact_sensor.data
    contact.current_contact_time.torch[:, 1:] = 0.04
    contact.current_contact_time.torch[5, 1] = 0.12
    slope = pitch_sign * math.radians(22.0)
    contact.net_normal_forces_w.torch[6, 1] = 5.0 * torch.tensor([math.sin(slope), 0.0, math.cos(slope)])
    contact.net_normal_forces_w.torch[7, 1] = torch.tensor([-8.0, 0.0, 2.0])
    cfg = RewardsCfg()
    terms = compute_rewards(env, cfg, command_errors=(commands[:, :2], commands[:, 2]))
    torch.testing.assert_close(
        terms["feet_toe_out_l2"],
        torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )
    torch.testing.assert_close(
        terms["feet_toe_first_l2"] * cfg.feet_toe_first_l2 * env.step_dt,
        torch.tensor([0.0, 0.0, 0.0, 0.0, cfg.feet_toe_first_l2, 0.0, 0.0, 0.0, 0.0]),
    )
    # Opposite toe/heel contact on the other foot still triggers only one penalty.
    quat[4, 2] = quat_from_euler_xyz(zero[4], -pitch_sign * math.radians(14.0) + zero[4], zero[4])
    both_feet = compute_rewards(env, cfg, command_errors=(commands[:, :2], commands[:, 2]))["feet_toe_first_l2"]
    torch.testing.assert_close(both_feet, terms["feet_toe_first_l2"])


@pytest.mark.unit
def test_toe_deviation_uses_ground_velocity_and_the_largest_loaded_foot_angle():
    travel_yaw = torch.deg2rad(torch.tensor([60.0, 60, 179, 179, 60, 60, 60]))
    left_yaw = torch.deg2rad(torch.tensor([80.0, 40, -161, -175, 90, 90, 80]))
    right_yaw = travel_yaw.clone()
    right_yaw[-1] = math.pi / 2
    count = travel_yaw.numel()
    zero = torch.zeros(count)
    speed = torch.ones(count)
    speed[4] = 0.09
    velocity = torch.stack((speed * travel_yaw.cos(), speed * travel_yaw.sin(), zero), dim=1)
    track = RaceTrack()
    env = SimpleNamespace(
        track=track,
        race=RaceProgress(track, count, "cpu"),
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=velocity))),
        _commands=torch.tensor([[1.0, 0.0, 0.0]] * count),
        _finished=torch.zeros(count, dtype=torch.bool),
        _failed=torch.zeros(count, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    quat = env._robot.data.body_quat_w.torch
    quat[:, 1] = quat_from_euler_xyz(zero, zero, left_yaw)
    quat[:, 2] = quat_from_euler_xyz(zero, zero, right_yaw)
    env._touchdowns.support[5, 0] = False
    errors = env._commands[:, :2] - velocity[:, :2], zero
    actual = compute_rewards(env, RewardsCfg(), command_errors=errors)["feet_toe_out_l2"]
    expected = torch.tensor([0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 1.0])
    torch.testing.assert_close(actual, expected)


def test_upright_height_measures_support_relative_height_and_rejects_kneeling_or_jumping():
    count = 6
    env = SimpleNamespace(
        track=RaceTrack(),
        race=RaceProgress(RaceTrack(), count, "cpu"),
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(count, 3)))),
        _commands=torch.zeros(count, 3),
        _finished=torch.zeros(count, dtype=torch.bool),
        _failed=torch.zeros(count, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    data = env._robot.data
    data.body_pos_w.torch[:, :, 2] = torch.tensor(
        [[0.68, 0.0, 0.0], [0.90, 0.20, 0.24], [0.55, 0.0, 0.0], [0.68, 0.0, 0.0], [0.9, 0.1, 0.1], [0.5, 0.2, 0.2]]
    )
    data.body_quat_w.torch[3, 0] = quat_from_euler_xyz(torch.tensor(0.0), torch.tensor(math.pi / 4), torch.tensor(0.0))
    env._touchdowns.support[4:] = False
    env._knee_on_ground[5] = True
    cfg = RewardsCfg()
    terms = compute_rewards(env, cfg, command_errors=(env._commands[:, :2], env._commands[:, 2]))
    torch.testing.assert_close(terms["upright_height"], torch.tensor([1.0, 1.0, 0.5, 0.0, 0.0, 0.0]))
    knee_penalty = terms["knee_ground_contact"] * cfg.knee_ground_contact * env.step_dt
    torch.testing.assert_close(knee_penalty, torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, -0.5]))


@pytest.mark.parametrize("level", list(RaceLevel))
@pytest.mark.parametrize("step_dt", [0.02, 0.04])
def test_overspeed_penalizes_speed_along_the_course_everywhere_on_level3(level, step_dt):
    track = RaceTrack(level)
    speed = torch.tensor([1.49, 1.5, 1.75, 2.0, 2.25, -2.5, 0.75, 0.0])
    count = speed.numel()
    race = RaceProgress(track, count, "cpu")
    velocity = torch.zeros(count, 3)
    velocity[:, 0] = speed
    if level != RaceLevel.LEVEL1:
        # Heading west on the return straight still counts as positive course speed.
        race.course_tangent[:] = torch.tensor([-1.0, 0.0])
        velocity[:, 0].neg_()
    velocity[-1, 1] = 2.5  # Lateral velocity does not count as forward overspeed.
    commands = torch.tensor([[1.0, 0, 0]] * count)
    commands[-2] = torch.tensor([0.0, 0.0, 1.0])  # Turning in place commands zero forward speed.
    env = SimpleNamespace(
        track=track,
        race=race,
        step_dt=step_dt,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=velocity))),
        _commands=commands,
        _finished=torch.zeros(count, dtype=torch.bool),
        _failed=torch.zeros(count, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    cfg = RewardsCfg()
    if level == RaceLevel.LEVEL3:
        race.approaching_pillars[:3] = True
        race.in_pillars[3:5] = True
    terms = compute_rewards(env, cfg, command_errors=(commands[:, :2], commands[:, 2]))
    expected = torch.zeros(count)
    if level == RaceLevel.LEVEL3:
        expected[2:5] = torch.tensor([-0.075, -0.3, -0.3])
        expected[6] = -0.075
    torch.testing.assert_close(terms["overspeed_l2"] * cfg.overspeed_l2 * step_dt, expected)


def test_fence_proximity_uses_lane_width_and_route_and_excludes_pillars():
    track = RaceTrack(RaceLevel.LEVEL3)
    count = 8
    race = RaceProgress(track, count, "cpu", lane_widths=[2.4, 2.4, 1.6, 1.6, 2.4, 2.4, 1.6, 1.6])
    env = SimpleNamespace(
        track=track,
        race=race,
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(count, 3)))),
        _commands=torch.zeros(count, 3),
        _finished=torch.zeros(count, dtype=torch.bool),
        _failed=torch.zeros(count, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    segment = int(30.0 / race.ds)
    race._previous_station.fill_((segment + 0.25) * race.ds)
    center = race._route_centers[race._route, segment] + 0.25 * race._segment_delta[race._route, segment]
    tx, ty = race._segment_tangent[race._route, segment].unbind(dim=1)
    offsets = torch.tensor([0.2, 0.8, 0.8, 0.8, -0.2, -0.8, -0.8, -0.8])
    race.previous.copy_(center + offsets[:, None] * torch.stack((-ty, tx), dim=1))
    race.in_pillars[3] = True
    race._previous_station[-1] = torch.nan
    cfg = RewardsCfg()
    terms = compute_rewards(env, cfg, command_errors=(env._commands[:, :2], env._commands[:, 2]))
    expected = torch.tensor([0.0, -0.05, -0.20, 0.0, 0.0, -0.05, -0.20, 0.0])
    actual = terms["fence_proximity_l2"] * env.step_dt * cfg.fence_proximity_l2
    torch.testing.assert_close(actual, expected)


def test_ankle_target_penalty_is_symmetric_bounded_and_graded_at_large_errors():
    count = 6
    track = RaceTrack()
    env = SimpleNamespace(
        track=track,
        race=RaceProgress(track, count, "cpu"),
        step_dt=0.04,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(count, 3)))),
        _commands=torch.zeros(count, 3),
        _finished=torch.zeros(count, dtype=torch.bool),
        _failed=torch.zeros(count, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    ankle_ids = env._ankle_joint_ids
    env._robot.data.joint_pos.torch[:, ankle_ids] = 0.25
    target_errors = torch.tensor([1.0, 11.0, -11.0, 26.0, 35.0, 100.0])
    env._processed_actions[:, ankle_ids] = target_errors[:, None] + 0.25
    cfg = RewardsCfg()
    terms = compute_rewards(env, cfg, command_errors=(env._commands[:, :2], env._commands[:, 2]))
    penalty = terms["ankle_target_excess_l2"] * env.step_dt * cfg.ankle_target_excess_l2
    torch.testing.assert_close(penalty[:3], torch.tensor([0.0, -0.0125, -0.0125]))
    assert cfg.ankle_target_excess_l2 < penalty[5] < penalty[4] < penalty[3] < penalty[1]


def test_airborne_penalty_requires_no_current_support_from_either_foot():
    env = SimpleNamespace(
        track=RaceTrack(),
        race=SimpleNamespace(forward_progress=torch.zeros(4)),
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(4, 3)))),
        _commands=torch.zeros(4, 3),
        _finished=torch.zeros(4, dtype=torch.bool),
        _failed=torch.zeros(4, dtype=torch.bool),
    )
    # All feet touched earlier. Only the first environment lost both supports on this step.
    force_history = torch.zeros(4, 2, 3, 3)
    force_history[:, 1, 1:, 2] = 5.0
    add_neutral_gait_state(env, force_history)
    forces = env._contact_sensor.data.net_normal_forces_w.torch
    forces[:, 1:3, 2] = torch.tensor([[0.0, 1.0], [1.1, 0.0], [0.0, 1.1], [5.0, 5.0]])
    forces[0, 1, 1] = 50.0  # A lateral contact does not support the foot.
    weights = RewardsCfg()
    env._touchdowns.update(
        forces[:, 1:3, 2], torch.ones(4, dtype=torch.long), torch.zeros(4, 2, 2), env._failed, weights
    )
    errors = torch.zeros(4, 2), torch.zeros(4)
    term = compute_rewards(env, weights, command_errors=errors)["both_feet_airborne"]
    torch.testing.assert_close(term, torch.tensor([1.0, 0.0, 0.0, 0.0]))


def test_prolonged_double_support_penalty_starts_after_configured_grace_and_clears():
    cfg = RewardsCfg()
    speed = torch.zeros(2)
    failed = torch.zeros(2, dtype=torch.bool)
    env = SimpleNamespace(
        track=RaceTrack(),
        race=SimpleNamespace(forward_progress=torch.zeros(2)),
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(2, 3)))),
        _commands=torch.zeros(2, 3),
        _finished=torch.zeros(2, dtype=torch.bool),
        _failed=failed,
    )
    add_neutral_gait_state(env, torch.zeros(2, 1, 3, 3))
    tracker = env._touchdowns
    forces = torch.full((2, 2), 5.0)
    foot_xy = torch.zeros(2, 2, 2)
    errors = torch.zeros(2, 2), speed
    for step in range(1, 13):
        tracker.update(forces, torch.full((2,), step), foot_xy, failed, cfg)
        term = compute_rewards(env, cfg, command_errors=errors)["prolonged_double_support"]
        expected = float(step > cfg.double_support_grace_steps)
        torch.testing.assert_close(term, torch.full((2,), expected))

    forces[0, 1] = 0.0
    tracker.update(forces, torch.full((2,), 13), foot_xy, failed, cfg)
    term = compute_rewards(env, cfg, command_errors=errors)["prolonged_double_support"]
    assert term.tolist() == [0, 1]
    forces[0, 1] = 5.0
    tracker.update(forces, torch.full((2,), 14), foot_xy, failed, cfg)
    assert tracker.double_support_steps.tolist() == [1, 14]
    tracker.reset(torch.tensor([1]))
    assert tracker.double_support_steps.tolist() == [1, 0]


@pytest.mark.parametrize("step_dt", [0.02, 0.04])
def test_standstill_penalty_requires_a_translation_command_and_low_planar_speed(step_dt):
    velocity = torch.tensor([[0.0, 0, 0], [0.05, 0, 1], [0.1, 0, 0], [0, 0.2, 0], [0, 0, 0]])
    env = SimpleNamespace(
        track=RaceTrack(),
        race=SimpleNamespace(forward_progress=torch.zeros(5)),
        step_dt=step_dt,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=velocity))),
        _commands=torch.tensor([[1.0, 0, 0]] * 4 + [[0.0, 0, 1.0]]),
        _finished=torch.zeros(5, dtype=torch.bool),
        _failed=torch.zeros(5, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(5, 1, 3, 3))
    weights = RewardsCfg()
    errors = env._commands[:, :2] - velocity[:, :2], env._commands[:, 2]
    term = compute_rewards(env, weights, command_errors=errors)["standstill"]
    torch.testing.assert_close(
        term * weights.standstill * env.step_dt, torch.tensor([1, 1, 0, 0, 0]) * weights.standstill
    )


def test_same_foot_can_earn_consecutive_stride_rewards_without_a_cooldown():
    touchdowns = AlternatingTouchdowns(1, "cpu")
    cfg = RewardsCfg()
    for step, force, left_x, right_x, failed, expected in (
        (1, 5.0, -0.1, -0.05, False, 0.0),  # Establish initial support.
        (2, 0.0, 0.0, 0.05, False, 0.0),
        (3, 5.0, 0.0, 0.05, False, 0.0),  # First landing records a position.
        (4, 0.0, 0.15, 0.05, False, 0.0),
        (5, 5.0, 0.15, 0.05, False, 0.15),
        (6, 5.0, 0.25, 0.18, False, 0.0),  # Continued support cannot earn a reward.
        (7, 0.0, 0.25, 0.18, False, 0.0),
        (8, 5.0, 0.25, 0.18, True, 0.0),
        (9, 0.0, 0.28, 0.18, False, 0.0),
        (10, 5.0, 0.28, 0.18, False, 0.13),  # The failed landing did not replace the reference.
    ):
        touchdowns.update(
            torch.tensor([[force, 5.0]]),
            torch.tensor([step]),
            torch.tensor([[[left_x, 0.0], [right_x, 0.0]]]),
            torch.tensor([failed]),
            cfg,
        )
        assert touchdowns.forward_step_length.item() == pytest.approx(expected)


def test_touchdown_reset_clears_stride_history_only_for_selected_environment():
    touchdowns = AlternatingTouchdowns(2, "cpu")
    cfg = RewardsCfg()
    foot_xy = torch.zeros(2, 2, 2)
    foot_xy[:, 0, 0] = -0.3
    failed = torch.zeros(2, dtype=torch.bool)
    touchdowns.update(torch.full((2, 2), 5.0), torch.full((2,), 2), foot_xy, failed, cfg)
    assert not touchdowns.forward_step_length.any()
    touchdowns.reset(torch.tensor([0]))
    touchdowns.update(torch.zeros(2, 2), torch.tensor([1, 3]), foot_xy, failed, cfg)
    foot_xy[:, 0, 0] = 0.3
    touchdowns.update(torch.full((2, 2), 5.0), torch.tensor([2, 4]), foot_xy, failed, cfg)
    torch.testing.assert_close(touchdowns.forward_step_length, torch.tensor([0.0, 0.6]))


def test_stride_requires_the_other_foot_strictly_between_forward_landings():
    count = 8
    touchdowns = AlternatingTouchdowns(count, "cpu")
    cfg = RewardsCfg()
    failed = torch.zeros(count, dtype=torch.bool)
    landing = torch.tensor([[5.0, 0.0]] * count)
    previous_xy = torch.zeros(count, 2, 2)
    spawn_xy = previous_xy.clone()
    spawn_xy[:, 0, 0] = -1.0
    spawn_xy[:, 1, 0] = -0.5
    no_contact = torch.zeros_like(landing)

    def update(forces, step, xy):
        touchdowns.update(forces, torch.full((count,), step), xy, failed, cfg)

    update(landing, 1, spawn_xy)
    update(no_contact, 2, spawn_xy)
    previous_xy[:, 1, 0] = -0.5
    update(landing, 3, previous_xy)
    assert not touchdowns.forward_step_length.any()

    update(no_contact, 4, previous_xy)
    foot_x = torch.tensor(
        [
            [0.6, 0.3],
            [0.6, -0.2],
            [0.6, 0.8],
            [0.6, 0.0],
            [0.6, 0.6],
            [-0.6, -0.3],
            [0.6, 0.3],
            [0.6, 0.3],
        ]
    )
    foot_xy = torch.stack((foot_x, torch.full_like(foot_x, 3.0)), dim=-1)
    failed[6] = True
    touchdowns.reset(torch.tensor([7]))
    update(landing, 5, foot_xy)
    torch.testing.assert_close(touchdowns.forward_step_length, torch.tensor([0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))

    # Ongoing support cannot score or update the recorded touchdown.
    later_xy = foot_xy.clone()
    later_xy[:, 0, 0] = 1.5
    update(landing, 6, later_xy)
    assert not touchdowns.forward_step_length.any()
    update(no_contact, 7, later_xy)
    failed[6] = False
    later_xy[:, 0, 0] = 1.0
    later_xy[:, 1, 0] = 0.8
    update(landing, 8, later_xy)
    torch.testing.assert_close(touchdowns.forward_step_length, torch.tensor([0.4, 0.4, 0.4, 0.4, 0.4, 1.6, 1.0, 0.4]))


@pytest.mark.parametrize("finish_time", [15.0, 12.0, 9.0])
def test_sprint_scales_finish_bonus_and_prioritizes_failures(finish_time):
    count = 5
    track = RaceTrack()
    step_dt = 0.02
    max_episode_length = round(track.timeout / step_dt)
    cfg = SimpleNamespace(torso_contact_threshold=1.0, rewards=RewardsCfg(), numerics=NumericsCfg())
    positions = torch.tensor([[10.1, 0.0, 0.1]] * count)
    positions[2, 0] = 9.8  # Fence contact before the finish line.
    positions[3, 0] = 9.9  # Reverse crossing.
    positions[4, 1] = 2.0  # Outside the lane.
    torso = torch.zeros(count, 1, 3, 3)
    torso[1, 0, 0, 2] = 5.0
    fence = torch.zeros(count, 1, 3, 1, 3)
    fence[2, 0, 0, 0, 1] = 5.0
    torso[2, 0, 0, 1] = 5.0  # A torso-to-fence impact alone is not a fall.
    zero_velocity = SimpleNamespace(torch=torch.zeros(count, 3))
    quat = torch.tensor([[0.0, 0, 0, 1]] * count)
    origins = torch.tensor([[5.0, -17.0, 0.0]] * count)
    data = SimpleNamespace(
        body_quat_w=SimpleNamespace(torch=quat[:, None]),
        body_pos_w=SimpleNamespace(torch=(positions + origins)[:, None]),
        root_quat_w=SimpleNamespace(torch=quat),
        root_lin_vel_w=zero_velocity,
        root_ang_vel_w=zero_velocity,
    )
    env = SimpleNamespace(
        cfg=cfg,
        track=track,
        race=RaceProgress(track, count, "cpu"),
        num_envs=count,
        device="cpu",
        step_dt=step_dt,
        episode_length_buf=torch.full((count,), max_episode_length),
        max_episode_length=max_episode_length,
        _robot=SimpleNamespace(data=data),
        _terrain=SimpleNamespace(env_origins=origins),
        _position=lambda: positions[:, :2],
        _finish_bodies=[0],
        _finish_vertices=torch.zeros(1, 3),
        _previous_finish_xy=torch.tensor([[[9.9, 0.0]]] * count),
        _failed=torch.zeros(count, dtype=torch.bool),
        _finished=torch.zeros(count, dtype=torch.bool),
        _commands=torch.zeros(count, 3),
        _episode_sums={},
        _error_vel_xy_sum=torch.zeros(count),
        _error_vel_yaw_sum=torch.zeros(count),
        _torso_sensor_ids=[0],
        _fence_torso_sensor_ids=[0],
        scene={
            "fence_contact": SimpleNamespace(
                data=SimpleNamespace(normal_force_matrix_w_history=SimpleNamespace(torch=fence))
            )
        },
    )
    add_neutral_gait_state(env, torso)
    env._outside_fence[4] = True
    env.episode_length_buf[:3] = round(finish_time / step_dt)
    env._previous_finish_xy[3, 0, 0] = 10.1
    env._previous_finish_xy[4, 0, 1] = 2.0
    env.race.farthest_progress.fill_(10.0)  # Isolate the transition reward.
    env.race.farthest_valid_progress[1] = track.length / 2
    terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
    assert terminated.tolist() == [True, True, False, False, True]
    assert truncated.tolist() == [False, False, finish_time == track.timeout, True, False]
    reward = HumanoidGaitRlEnv._get_rewards(env)
    finish_bonus = cfg.rewards.finish_bonus * track.timeout / finish_time
    fall = 0.6 * cfg.rewards.termination
    outside = cfg.rewards.termination
    collision = cfg.rewards.obstacle_collision
    torch.testing.assert_close(reward, torch.tensor([finish_bonus, fall, collision, 0.0, outside]))
    torch.testing.assert_close(env._episode_sums["termination"], torch.tensor([0.0, fall, 0.0, 0.0, outside]))
    torch.testing.assert_close(env._episode_sums["obstacle_collision"], torch.tensor([0.0, 0.0, collision, 0.0, 0.0]))
    data.projected_gravity_b.torch[4, 2] = -0.4
    terminated, _ = HumanoidGaitRlEnv._get_dones(env)
    assert terminated[4]
    HumanoidGaitRlEnv._get_rewards(env)
    assert env._episode_sums["termination"][4].item() == pytest.approx(outside)
    torch.testing.assert_close(env._episode_sums["finish_bonus"], torch.tensor([finish_bonus, 0, 0, 0, 0]))

    env.episode_length_buf[3] = 150
    env.race._stationary_anchor[3] = positions[3, :2]
    env.race._stationary_steps[3] = 150
    terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
    assert terminated[3] and not truncated[3]
    assert not env._new_fall[3]
    assert env._termination_penalty_due[3]
    HumanoidGaitRlEnv._get_rewards(env)
    assert env._episode_sums["termination"][3].item() == pytest.approx(0.208 * cfg.rewards.termination)
    contact = env._contact_sensor.data.net_normal_forces_w.torch
    contact[3, 1:3] = 0.0
    contact[3, 3, 2] = 2.0
    HumanoidGaitRlEnv._get_dones(env)
    assert env._knee_on_ground[3] and not env._touchdowns.support[3].any()


@pytest.mark.parametrize("level", [RaceLevel.LEVEL2, RaceLevel.LEVEL3])
def test_circuit_rewards_forward_touchdown_failure_onset_and_finish(level):
    track = RaceTrack(level)
    race = RaceProgress(track, 1, "cpu")
    # Use the course tangent on the return straight.
    station = 0.5 * track.length
    point, normal = track.frame(station)
    tangent = torch.tensor([normal[1], -normal[0]], dtype=torch.float32)
    assert abs(tangent[0]) > 0.5
    position = torch.as_tensor(point, dtype=torch.float32)[None]
    race.gate.fill_(math.ceil(station / track.length * len(race.gates)) - 1)
    race.previous.copy_(position)
    race.farthest_progress.fill_(station)
    velocity = torch.zeros(1, 3)
    velocity[0, :2] = tangent
    step_dt = 0.02
    cfg = SimpleNamespace(torso_contact_threshold=1.0, rewards=RewardsCfg(), numerics=NumericsCfg())
    fence = torch.zeros(1, 3, 3, 1, 3)
    torso_history = torch.zeros(1, 3, 3, 3)
    env = SimpleNamespace(
        cfg=cfg,
        track=track,
        race=race,
        num_envs=1,
        device="cpu",
        step_dt=step_dt,
        episode_length_buf=torch.tensor([2]),
        max_episode_length=round(track.timeout / step_dt),
        _robot=SimpleNamespace(
            data=SimpleNamespace(
                root_lin_vel_w=SimpleNamespace(torch=velocity),
                root_ang_vel_w=SimpleNamespace(torch=torch.zeros(1, 3)),
            )
        ),
        _position=lambda: position,
        _commands=torch.zeros(1, 3),
        _play_outcomes=torch.zeros(4, dtype=torch.int64),
        _failed=torch.zeros(1, dtype=torch.bool),
        _finished=torch.zeros(1, dtype=torch.bool),
        _episode_sums={},
        _error_vel_xy_sum=torch.zeros(1),
        _error_vel_yaw_sum=torch.zeros(1),
        _torso_sensor_ids=[0],
        _fence_torso_sensor_ids=[0],
        scene={
            "fence_contact": SimpleNamespace(
                data=SimpleNamespace(normal_force_matrix_w_history=SimpleNamespace(torch=fence))
            )
        },
    )

    def get_dones():
        result = HumanoidGaitRlEnv._get_dones(env)
        HumanoidGaitRlEnv._record_play_outcomes(env, *result)
        return result

    add_neutral_gait_state(env, torso_history)
    if level == RaceLevel.LEVEL3:
        pillar = torch.zeros(1, 3, 4, 3, 3)
        env.scene["pillar_contact"] = SimpleNamespace(
            data=SimpleNamespace(normal_force_matrix_w_history=SimpleNamespace(torch=pillar))
        )
        env._pillar_torso_sensor_ids = [1]
        env._fallen_steps = torch.zeros(1, dtype=torch.long)
    env._touchdowns.support[0, 1] = False
    data = env._robot.data
    yaw = torch.atan2(tangent[1], tangent[0]).reshape(1)
    data.root_quat_w.torch[:] = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    env._commands[0, 0] = 1.0
    data.body_pos_w.torch[0, 2, :2] = -0.3 * tangent
    get_dones()
    assert not env._touchdowns.forward_step_length.any()
    contact = env._contact_sensor.data.net_normal_forces_w.torch
    contact[0, 2, 2] = 0.0
    env.episode_length_buf += 1
    get_dones()
    contact[0, 2, 2] = 5.0
    env.episode_length_buf += 1
    data.body_pos_w.torch[0, 2, :2] = 0.3 * tangent
    terminated, truncated = get_dones()
    assert not (terminated | truncated).item()
    HumanoidGaitRlEnv._get_rewards(env)
    assert env._episode_sums["alternating_touchdown"].item() == pytest.approx(0.5 * cfg.rewards.alternating_touchdown)
    assert env._episode_sums["forward_progress"].item() == pytest.approx(step_dt * cfg.rewards.forward_progress)

    for current, previous in ((5.0, 0.0), (5.0, 5.0), (0.0, 5.0), (5.0, 0.0)):
        forces = torch.tensor([current, previous])
        fence[0, :2, 0, 0, 0] = forces
        torso_history[0, :2, 0, 0] = forces
        terminated, truncated = get_dones()
        assert not (terminated | truncated).item()
        HumanoidGaitRlEnv._get_rewards(env)
    assert env._episode_sums["termination"].item() == 0
    collision_penalty = cfg.rewards.obstacle_collision
    assert env._episode_sums["obstacle_collision"].item() == pytest.approx(2 * collision_penalty)
    if level == RaceLevel.LEVEL3:
        # A non-torso pillar impact happens while the existing fence contact continues.
        pillar[0, 0, 2, 2, 0] = 5.0
        data_contact = env._contact_sensor.data.net_normal_forces_w.torch
        data_contact[0, 3, 0] = 5.0
        for expected_hits in (3, 3):
            terminated, truncated = get_dones()
            assert not (terminated | truncated).item()
            assert env._fallen_steps.item() == 0
            assert not env._knee_on_ground.item()
            HumanoidGaitRlEnv._get_rewards(env)
            assert env._episode_sums["obstacle_collision"].item() == pytest.approx(expected_hits * collision_penalty)
        data_contact[0, 3].zero_()
    fence.zero_()
    torso_history.zero_()
    if level == RaceLevel.LEVEL3:
        pillar.zero_()
        get_dones()
        # A new torso impact also incurs the penalty, without counting as a fall.
        pillar[0, :, 1, 1, 0] = 5.0
        torso_history[:, :, 0, 0] = 5.0
        terminated, truncated = get_dones()
        assert not (terminated | truncated).item()
        assert env._failed.item() and env._fallen_steps.item() == 0
        HumanoidGaitRlEnv._get_rewards(env)
        assert env._episode_sums["obstacle_collision"].item() == pytest.approx(4 * collision_penalty)
        fence.zero_()
        pillar.zero_()
        torso_history.zero_()
        get_dones()
        fence[0, 0, 0, 0, 0] = 5.0
        torso_history[0, 0, 0, 0] = 5.0
        pillar[0, 0, 0, 2, 0] = 5.0
        get_dones()
        HumanoidGaitRlEnv._get_rewards(env)
        assert env._episode_sums["obstacle_collision"].item() == pytest.approx(5 * collision_penalty)
        assert env._episode_sums["termination"].item() == 0
        # A separate ground contact counts as a fall, even during pillar contact.
        fence.zero_()
        torso_history[:, :, 0, 0] = 0.0
        torso_history[:, 0, 0, 2] = 4.0
        for _ in range(20):
            terminated, truncated = get_dones()
            assert not (terminated | truncated).item()
            HumanoidGaitRlEnv._get_rewards(env)
        assert env._fallen_steps.item() == 20
        assert env._episode_sums["termination"].item() == pytest.approx(0.6 * cfg.rewards.termination)
        torso_history[:, :, 0, 2] = 0.0
        get_dones()
        assert env._fallen_steps.item() == 0

    race.gate.fill_(len(race.gates) - 1)
    before_finish = torch.as_tensor(track.frame(track.length - 0.05)[0])
    race.previous[0] = before_finish
    position[0] = torch.as_tensor(track.frame(track.length + 0.05)[0])
    env.episode_length_buf.fill_(round(track.timeout / (2 * step_dt)))
    gravity = env._robot.data.projected_gravity_b.torch
    gravity[0, 2] = -0.4
    terminated, truncated = get_dones()
    assert terminated.item() == (level == RaceLevel.LEVEL2) and not truncated.item()
    HumanoidGaitRlEnv._get_rewards(env)
    assert env._episode_sums["finish_bonus"].item() == 0.0
    if level == RaceLevel.LEVEL3:
        fall_sum = env._episode_sums["termination"].clone()
        assert fall_sum.item() == pytest.approx(0.6 * cfg.rewards.termination)
        for _ in range(48):
            terminated, truncated = get_dones()
            HumanoidGaitRlEnv._get_rewards(env)
            assert not (terminated | truncated).item()
        assert env._fallen_steps.item() == 49
        terminated, truncated = get_dones()
        assert terminated.item() and not truncated.item()
        HumanoidGaitRlEnv._get_rewards(env)
        torch.testing.assert_close(env._episode_sums["termination"], fall_sum)
    gravity[0, 2] = -1.0
    race.previous[0] = before_finish
    terminated, truncated = get_dones()
    assert terminated.item() and not truncated.item()
    HumanoidGaitRlEnv._get_rewards(env)
    get_dones()
    HumanoidGaitRlEnv._get_rewards(env)
    assert env._episode_sums["finish_bonus"].item() == pytest.approx(2 * cfg.rewards.finish_bonus)

    position[0] = before_finish
    env.episode_length_buf.fill_(env.max_episode_length - 1)
    terminated, truncated = get_dones()
    assert not (terminated | truncated).item()
    env.episode_length_buf.fill_(env.max_episode_length)
    terminated, truncated = get_dones()
    assert not terminated.item() and truncated.item()
    assert env._play_outcomes.tolist() == [1, 1, 1, round(track.timeout / (2 * step_dt))]

    # Crossing the finish stripe with a link outside the fence is a failure.
    race.previous[0] = before_finish
    position[0] = torch.as_tensor(track.frame(track.length + 0.05)[0])
    env._outside_fence[0] = True
    terminated, truncated = get_dones()
    assert terminated.item() and not truncated.item() and not env._finished.item()
    assert env._play_outcomes[:3].tolist() == [1, 2, 1]

    # Penetration blocks the finish and follows the level's fall reset delay.
    env._outside_fence.zero_()
    env._below_ground.fill_(True)
    env.episode_length_buf.fill_(1)
    race.previous[0] = before_finish
    terminated, truncated = get_dones()
    assert terminated.item() == (level == RaceLevel.LEVEL2)
    assert not truncated.item() and not env._finished.item()
    assert env._new_fall.item()
    if level == RaceLevel.LEVEL3:
        assert env._fallen_steps.item() == 1
        env._below_ground.zero_()
        terminated, truncated = get_dones()
        assert not (terminated | truncated).item() and env._fallen_steps.item() == 0
        env._below_ground.fill_(True)
        for step in range(1, 50):
            terminated, truncated = get_dones()
            assert not (terminated | truncated).item()
            assert env._new_fall.item() == (step == 1)
        assert env._fallen_steps.item() == 49
        terminated, truncated = get_dones()
        assert terminated.item() and not truncated.item() and not env._new_fall.item()
    assert env._play_outcomes[:3].tolist() == [1, 3, 1]


@pytest.mark.unit
def test_play_step_stops_after_the_last_visualizer_closes(monkeypatch):
    from isaaclab.envs import DirectRLEnv

    empty = torch.zeros(1, dtype=torch.bool)
    result = ({}, torch.zeros(1), empty, empty, {})
    monkeypatch.setattr(DirectRLEnv, "step", lambda env, action: result)
    env = HumanoidGaitRlEnv.__new__(HumanoidGaitRlEnv)
    env._play_outcomes = torch.zeros(4, dtype=torch.int64)
    env._play_finish_steps = torch.zeros(1, dtype=torch.int64)
    env._invalid_transition = empty
    env._numerics_step = {}
    env.extras = {}
    running = True
    env.sim = SimpleNamespace(is_running=lambda: running)
    assert env.step(torch.empty(0)) is result

    running = False
    with pytest.raises(KeyboardInterrupt):
        env.step(torch.empty(0))

    env._play_outcomes = None
    assert env.step(torch.empty(0)) is result


def test_play_summary_percentages_and_idempotent_close(capsys, monkeypatch):
    from isaaclab.envs import DirectRLEnv

    cleaned_up = []

    def close_backend(env):
        cleaned_up.append(env)

    monkeypatch.setattr(DirectRLEnv, "close", close_backend)
    env = HumanoidGaitRlEnv.__new__(HumanoidGaitRlEnv)
    env._play_outcomes = torch.tensor([3, 1, 2, 1900])
    env.cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.005), decimation=4)
    env.close()
    env.close()
    report = capsys.readouterr().out
    assert report.count("[G1 Play]") == 1
    assert "成功完賽  3 回合（50.00%）" in report
    assert "失敗  1 回合（16.67%）" in report
    assert "超時 (timeout)  2 回合（33.33%）" in report
    assert "平均完賽時間  12.67 秒" in report
    assert cleaned_up == [env, env]

    env._play_outcomes = torch.zeros(4, dtype=torch.int64)
    env.close()
    report = capsys.readouterr().out
    assert "已結束回合共 0 個" in report
    assert report.count("0.00%") == 3
    assert "平均完賽時間  無成功完賽回合" in report
