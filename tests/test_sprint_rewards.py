"""Regression tests for shared gait and race rewards."""

import math
from types import SimpleNamespace

import pytest
import torch

from isaaclab.utils.math import quat_from_euler_xyz

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.rewards import RewardsCfg, compute_rewards
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.touchdown import AlternatingTouchdowns

pytestmark = pytest.mark.unit

GAIT_TERMS = {
    "termination",
    "track_lin_vel_xy_exp",
    "track_ang_vel_z_exp",
    "ang_vel_xy_l2",
    "flat_orientation_l2",
    "torso_backward_lean_l2",
    "torso_heading_error_l2",
    "torso_lateral_lean_l2",
    "dof_torques_l2",
    "dof_acc_l2",
    "action_rate_l2",
    "dof_pos_limits",
    "joint_deviation_hip",
    "joint_deviation_arms",
    "joint_deviation_fingers",
    "joint_deviation_torso",
    "feet_air_time",
    "feet_slide",
}


def add_neutral_gait_state(env, forces):
    """Supply zero gait penalties without a simulation, using body 0 for torso and 1/2 for feet."""
    count = env._commands.shape[0]
    joints = torch.zeros(count, 37)
    data = env._robot.data
    if not hasattr(data, "root_quat_w"):
        data.root_quat_w = SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.0, 1.0]] * count))
    if not hasattr(data, "body_quat_w"):
        data.body_quat_w = SimpleNamespace(torch=data.root_quat_w.torch[:, None].clone())
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.ones(count, dtype=torch.long)
    data.joint_pos = SimpleNamespace(torch=joints)
    data.default_joint_pos = SimpleNamespace(torch=joints)
    data.joint_acc = SimpleNamespace(torch=joints)
    data.soft_joint_pos_limits = SimpleNamespace(torch=torch.stack((joints - 1.0, joints + 1.0), dim=-1))
    data.root_ang_vel_b = SimpleNamespace(torch=torch.zeros(count, 3))
    data.projected_gravity_b = SimpleNamespace(torch=torch.tensor([[0.0, 0.0, -1.0]] * count))
    data.body_lin_vel_w = SimpleNamespace(torch=torch.zeros(count, 3, 3))
    if not hasattr(data, "body_pos_w"):
        data.body_pos_w = SimpleNamespace(torch=torch.zeros(count, 3, 3))
    elif data.body_pos_w.torch.shape[1] == 1:
        data.body_pos_w.torch = data.body_pos_w.torch.expand(-1, 3, -1).clone()
    env._robot.actuators = SimpleNamespace(applied_effort=SimpleNamespace(torch=joints))
    current_forces = forces[:, 0].clone()
    current_forces[:, 1:, 2] = 5.0
    env._contact_sensor = SimpleNamespace(
        data=SimpleNamespace(
            current_air_time=SimpleNamespace(torch=torch.zeros(count, 3)),
            current_contact_time=SimpleNamespace(torch=torch.zeros(count, 3)),
            net_normal_forces_w=SimpleNamespace(torch=current_forces),
            net_normal_forces_w_history=SimpleNamespace(torch=forces),
        ),
    )
    env._actions = env._previous_actions = joints
    env._leg_torque_joint_ids = env._leg_acc_joint_ids = [0, 1]
    env._ankle_joint_ids = env._hip_joint_ids = [0, 1]
    env._arm_joint_ids = env._finger_joint_ids = env._torso_joint_ids = [0]
    env._feet_sensor_ids = env._feet_body_ids = [1, 2]
    env._torso_body_id = 0
    env._failure_active = env._failed.clone()
    env._fence_contact_active = torch.zeros_like(env._failed)
    env._pillar_contact_active = torch.zeros_like(env._failed)
    env._new_obstacle_collision = torch.zeros_like(env._failed)
    env._touchdowns = AlternatingTouchdowns(count, "cpu")
    env._touchdowns.support.fill_(True)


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
    assert race.forward_progress.tolist() == [0, 5]
    race.record_sprint_progress(torch.tensor([[2.0, 0.0], [10.0, 0.0]]), torch.tensor([True, False]))
    assert race.forward_progress.tolist() == [0, 0]


def test_progress_reward_multiplies_distance_by_command_match():
    track = RaceTrack()
    race = RaceProgress(track, 4, "cpu")
    positions = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    race.record_sprint_progress(positions, torch.zeros(4, dtype=torch.bool))
    # The second environment's world velocity matches its command in its rotated yaw frame.
    half_sqrt = math.sqrt(0.5)
    poses = torch.tensor([[0, 0, 0, 1], [0, 0, half_sqrt, half_sqrt], [0, 0, 0, 1], [0, 0, 0, 1]])
    data = SimpleNamespace(
        root_quat_w=SimpleNamespace(torch=poses),
        root_lin_vel_w=SimpleNamespace(torch=torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [1.5, 0, 0], [1.0, 0, 0]])),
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
    env._touchdowns.forward_step_length[:] = torch.tensor([0.7, 0.0, 0.1, 0.0])
    terms = compute_rewards(env, weights)
    assert set(terms) == GAIT_TERMS | {
        "forward_progress",
        "finish_bonus",
        "both_feet_airborne",
        "prolonged_double_support",
        "standstill",
        "alternating_touchdown",
        "swing_foot_forward",
        "stance_foot_backward",
        "swing_foot_forward_relative",
    }
    assert all(isinstance(getattr(weights, name), (int, float)) for name in terms)
    assert all(value.shape == (4,) for value in terms.values())
    expected = torch.tensor([1.0, math.exp(-1), math.exp(-1), 2.0])
    torch.testing.assert_close(terms["forward_progress"] * env.step_dt, expected)
    touchdown_bonus = terms["alternating_touchdown"] * env.step_dt * weights.alternating_touchdown
    torch.testing.assert_close(touchdown_bonus, torch.tensor([0.5, 0.0, 0.1, 0.0]) * weights.alternating_touchdown)
    for level in (RaceLevel.LEVEL2, RaceLevel.LEVEL3):
        env.track = RaceTrack(level)
        env.race = RaceProgress(env.track, 4, "cpu")
        env.race.forward_progress.copy_(race.forward_progress)
        env.race.course_tangent[:] = torch.tensor([1.0, 0.0])
        circuit_terms = compute_rewards(env, weights)
        for name, value in terms.items():
            torch.testing.assert_close(circuit_terms[name], value)
        for name in set(circuit_terms) - set(terms):
            assert not circuit_terms[name].any()
    data.root_lin_vel_w.torch[0, 0] = -1.0
    data.root_lin_vel_w.torch[2, 0] = 0.0
    assert not compute_rewards(env, weights)["alternating_touchdown"].any()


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
        terms["torso_backward_lean_l2"] * cfg.torso_backward_lean_l2 * env.step_dt,
        torch.tensor([0.0, 0.0, 0.0, 0.0, -0.01, -0.04, -0.16, -0.16, -0.04]),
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
    forces[:, 1:, 2] = torch.tensor([[0.0, 1.0], [1.1, 0.0], [0.0, 1.1], [5.0, 5.0]])
    forces[0, 1, 1] = 50.0  # A lateral contact does not support the foot.
    weights = RewardsCfg()
    env._touchdowns.update(
        forces[:, 1:, 2], torch.ones(4, dtype=torch.long), torch.zeros(4, 2, 2), env._failed, weights
    )
    errors = torch.zeros(4, 2), torch.zeros(4)
    term = compute_rewards(env, weights, command_errors=errors)["both_feet_airborne"]
    torch.testing.assert_close(term, torch.tensor([1.0, 0.0, 0.0, 0.0]))


def test_prolonged_double_support_penalty_starts_on_step_eleven_and_clears():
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
    foot_xy = torch.zeros(2, 2, 2)
    forces = torch.full((2, 2), 5.0)
    errors = torch.zeros(2, 2), speed
    for step in range(1, 13):
        tracker.update(forces, torch.full((2,), step), foot_xy, failed, cfg)
        term = compute_rewards(env, cfg, command_errors=errors)["prolonged_double_support"]
        expected = float(step > 10)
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


def test_standstill_penalty_requires_a_translation_command_and_low_planar_speed():
    velocity = torch.tensor([[0.0, 0, 0], [0.05, 0, 1], [0.1, 0, 0], [0, 0.2, 0], [0, 0, 0]])
    env = SimpleNamespace(
        track=RaceTrack(),
        race=SimpleNamespace(forward_progress=torch.zeros(5)),
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=velocity))),
        _commands=torch.tensor([[1.0, 0, 0]] * 4 + [[0.0, 0, 1.0]]),
        _finished=torch.zeros(5, dtype=torch.bool),
        _failed=torch.zeros(5, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(5, 1, 3, 3))
    weights = RewardsCfg()
    errors = env._commands[:, :2] - velocity[:, :2], env._commands[:, 2]
    term = compute_rewards(env, weights, command_errors=errors)["standstill"]
    torch.testing.assert_close(term * weights.standstill * env.step_dt, torch.tensor([-0.06, -0.06, 0.0, 0.0, 0.0]))


def test_swing_reward_uses_the_best_unloaded_foot_along_the_command():
    count = 7
    commands = torch.tensor([[1.0, 0, 0]] * count)
    commands[4] = torch.tensor([0.0, 0.0, 1.0])  # Rotation only.
    commands[5] = torch.tensor([0.0, 0.5, 0.0])  # Lateral translation.
    env = SimpleNamespace(
        track=RaceTrack(),
        race=SimpleNamespace(forward_progress=torch.zeros(count)),
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(count, 3)))),
        _commands=commands,
        _finished=torch.zeros(count, dtype=torch.bool),
        _failed=torch.tensor([False] * (count - 1) + [True]),
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    half_sqrt = math.sqrt(0.5)
    env._robot.data.root_quat_w.torch[1] = torch.tensor([0.0, 0.0, half_sqrt, half_sqrt])
    env._robot.data.body_lin_vel_w.torch[:, 1:, :2] = torch.tensor(
        [
            [[0.6, 0.0], [3.0, 0.0]],
            [[0.0, 0.5], [0.0, 0.3]],
            [[-0.7, 0.0], [0.0, 0.8]],
            [[2.0, 0.0], [0.0, 0.0]],
            [[0.8, 0.0], [0.0, 0.0]],
            [[0.0, 0.4], [0.8, 0.0]],
            [[0.8, 0.0], [0.0, 0.0]],
        ]
    )
    env._touchdowns.support.fill_(False)
    env._touchdowns.support[0, 1] = True
    cfg = RewardsCfg()
    terms = compute_rewards(env, cfg, command_errors=(commands[:, :2], commands[:, 2]))
    torch.testing.assert_close(
        terms["swing_foot_forward"],
        torch.tensor([0.6, 0.5, 0.0, 1.0, 0.0, 0.4, 0.0]),
    )


def test_single_support_foot_rewards_use_motion_relative_to_the_torso():
    count = 8
    zeros = torch.zeros(count)
    commands = torch.tensor([[1.0, 0, 0]] * count)
    commands[6, 0] = 0.0
    env = SimpleNamespace(
        track=RaceTrack(),
        race=SimpleNamespace(forward_progress=zeros),
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(count, 3)))),
        _commands=commands,
        _finished=torch.zeros(count, dtype=torch.bool),
        _failed=torch.tensor([False] * (count - 1) + [True]),
    )
    add_neutral_gait_state(env, torch.zeros(count, 1, 3, 3))
    env._robot.data.body_quat_w.torch[1, 0] = torch.tensor([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)])
    env._robot.data.body_lin_vel_w.torch[..., :2] = torch.tensor(
        [
            [[0.6, 0], [-0.4, 0], [0.9, 0]],  # Rearward sliding adds no stance credit.
            [[0, 0.5], [0, 2.0], [0, 0]],  # Other foot supports; torso faces +Y; swing speed caps.
            [[0.6, 0], [0.7, 0], [0.5, 0]],  # Both feet move the wrong way relative to the torso.
            [[0.6, 0], [0, 0], [1.2, 0]],  # Both feet supporting.
            [[0.6, 0], [0, 0], [1.2, 0]],  # Both feet airborne.
            [[0, 0], [-1.0, 0], [0.6, 0]],  # Stationary torso and an independently advancing swing foot.
            [[0.6, 0], [0, 0], [1.2, 0]],
            [[0.6, 0], [0, 0], [1.2, 0]],
        ]
    )
    env._touchdowns.support[:] = torch.tensor(
        [[True, False], [False, True], [True, False], [True, True], [False, False], *([[True, False]] * 3)]
    )
    cfg = RewardsCfg()
    terms = compute_rewards(env, cfg, command_errors=(commands[:, :2], zeros))
    torch.testing.assert_close(terms["stance_foot_backward"], torch.tensor([0.6, 0.5, 0, 0, 0, 0, 0, 0]))
    torch.testing.assert_close(terms["swing_foot_forward_relative"], torch.tensor([0.3, 1.0, 0, 0, 0, 0.6, 0, 0]))


@pytest.mark.parametrize("course_tangent", [None, torch.tensor([[0.0, -1.0]])])
def test_same_foot_stride_requires_advance_and_the_other_foot_between_landings(course_tangent):
    touchdowns = AlternatingTouchdowns(1, "cpu")
    cfg = RewardsCfg()
    for step, force, left, right, failed, expected in (
        (1, 5.0, -0.1, 0.0, False, 0.0),  # Initial support only.
        (2, 0.0, 0.0, 0.0, False, 0.0),
        (3, 5.0, 0.0, 0.0, False, 0.0),  # First landing has no reference.
        (4, 0.0, 0.3, 0.1, False, 0.0),
        (5, 5.0, 0.3, 0.1, False, 0.3),
        (6, 5.0, 0.4, 0.35, False, 0.0),  # Continued support.
        (7, 0.0, 0.5, 0.4, False, 0.0),
        (8, 5.0, 0.5, 0.4, True, 0.0),
        (9, 0.0, 0.65, 0.5, False, 0.0),
        (10, 5.0, 0.65, 0.5, False, 0.35),  # Failed landing did not update the reference.
        (11, 0.0, 0.8, 0.65, False, 0.0),
        (12, 5.0, 0.8, 0.65, False, 0.0),  # The other foot equals the old landing.
        (13, 0.0, 0.7, 0.75, False, 0.0),
        (14, 5.0, 0.7, 0.75, False, 0.0),  # Backward landing.
    ):
        axis = torch.tensor([1.0, 0.0]) if course_tangent is None else course_tangent[0]
        feet = torch.tensor([[left, right]])[..., None] * axis
        touchdowns.update(
            torch.tensor([[force, 5.0]]),
            torch.tensor([step]),
            feet,
            torch.tensor([failed]),
            cfg,
            course_tangent=course_tangent,
        )
        assert touchdowns.forward_step_length.item() == pytest.approx(expected)


def test_touchdown_reset_clears_landing_history_only_for_selected_environment():
    touchdowns = AlternatingTouchdowns(2, "cpu")
    cfg = RewardsCfg()
    feet = torch.tensor([[[-0.3, 0], [0, 0]]] * 2)
    failed = torch.zeros(2, dtype=torch.bool)
    touchdowns.update(torch.full((2, 2), 5.0), torch.full((2,), 2), feet, failed, cfg)
    touchdowns.reset(torch.tensor([0]))
    touchdowns.update(torch.zeros(2, 2), torch.tensor([1, 3]), feet, failed, cfg)
    feet[:, 0, 0] = 0.3
    touchdowns.update(torch.full((2, 2), 5.0), torch.tensor([2, 4]), feet, failed, cfg)
    torch.testing.assert_close(touchdowns.forward_step_length, torch.tensor([0.0, 0.6]))


@pytest.mark.parametrize(("finish_time", "finish_multiplier"), [(15.0, 1.0), (12.0, 1.25), (9.0, 5 / 3)])
def test_sprint_pays_time_scaled_finish_once_and_prioritizes_failures(finish_time, finish_multiplier):
    count = 5
    track = RaceTrack()
    step_dt = 0.02
    max_episode_length = round(track.timeout / step_dt)
    cfg = SimpleNamespace(torso_contact_threshold=1.0, rewards=RewardsCfg())
    positions = torch.tensor([[10.1, 0.0, 0.1]] * count)
    positions[2, 0] = 9.8  # Fence contact before the finish line.
    positions[3, 0] = 9.9  # Reverse crossing.
    positions[4, 1] = 2.0  # Outside the lane.
    torso = torch.zeros(count, 1, 3, 3)
    torso[1, 0, 0, 2] = 5.0
    fence = torch.zeros(count, 1, 1, 1, 3)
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
    env.episode_length_buf[:3] = round(finish_time / step_dt)
    env._previous_finish_xy[3, 0, 0] = 10.1
    env._previous_finish_xy[4, 0, 1] = 2.0
    env.race.farthest_progress.fill_(10.0)  # Isolate the transition reward.
    terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
    assert terminated.tolist() == [True, True, False, False, False]
    assert truncated.tolist() == [False, False, finish_time == track.timeout, True, True]
    reward = HumanoidGaitRlEnv._get_rewards(env)
    finish_bonus = cfg.rewards.finish_bonus * finish_multiplier
    tracking = step_dt * (cfg.rewards.track_lin_vel_xy_exp + cfg.rewards.track_ang_vel_z_exp)
    torch.testing.assert_close(reward, torch.tensor([finish_bonus, -4.0, -4.0, 0.0, 0.0]) + tracking)
    torch.testing.assert_close(env._episode_sums["termination"], torch.tensor([0.0, -4.0, -4.0, 0.0, 0.0]))
    data.projected_gravity_b.torch[4, 2] = -0.4
    terminated, _ = HumanoidGaitRlEnv._get_dones(env)
    assert terminated[4]
    HumanoidGaitRlEnv._get_rewards(env)
    torch.testing.assert_close(env._episode_sums["finish_bonus"], torch.tensor([finish_bonus, 0, 0, 0, 0]))


def add_level3_collision_state(env, fence):
    pillar = torch.zeros_like(fence)
    env.scene["pillar_contact"] = SimpleNamespace(
        data=SimpleNamespace(normal_force_matrix_w_history=SimpleNamespace(torch=pillar))
    )
    outside = torch.zeros_like(env._failed)
    penetrated = torch.zeros_like(env._failed)
    robot_data = env._robot.data
    robot_data.body_pos_w = SimpleNamespace(torch=torch.zeros_like(robot_data.body_lin_vel_w.torch))
    env._terrain = SimpleNamespace(env_origins=torch.zeros((len(outside), 3)))
    env._level3_geometry = SimpleNamespace(check=lambda *_: (outside, penetrated))
    env._pillar_torso_sensor_ids = [0]
    env._failure_steps = torch.zeros_like(env.episode_length_buf)
    env._failure_limit_steps = 50
    return pillar, outside, penetrated


def test_level3_shared_failure_timer_requires_fifty_consecutive_steps():
    track = RaceTrack(RaceLevel.LEVEL3)
    zeros = torch.zeros(4, dtype=torch.bool)
    fence = torch.zeros(4, 3, 1, 1, 3)
    env = SimpleNamespace(
        track=track,
        race=RaceProgress(track, 4, "cpu"),
        step_dt=0.02,
        episode_length_buf=torch.full((4,), 100),
        max_episode_length=12000,
        cfg=SimpleNamespace(torso_contact_threshold=1.0, rewards=RewardsCfg()),
        _position=lambda: torch.zeros(4, 2),
        _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=SimpleNamespace(torch=torch.zeros(4, 3)))),
        _commands=torch.zeros(4, 3),
        _failed=zeros.clone(),
        _finished=zeros.clone(),
        _torso_sensor_ids=[0],
        _fence_torso_sensor_ids=[0],
        scene={
            "fence_contact": SimpleNamespace(
                data=SimpleNamespace(normal_force_matrix_w_history=SimpleNamespace(torch=fence))
            )
        },
    )
    torso_history = torch.zeros(4, 3, 3, 3)
    add_neutral_gait_state(env, torso_history)
    pillar, outside, penetrated = add_level3_collision_state(env, fence)
    gravity = env._robot.data.projected_gravity_b.torch
    for step in range(50):
        gravity[0, 2] = -0.4 if step < 16 else -1.0
        outside[:] = torch.tensor([16 <= step < 33, step != 48, False, False])
        penetrated[:] = torch.tensor([step >= 33, False, True, False])
        # Both obstacles continuously touch the torso of world 3. Their forces do not count as falling.
        fence[3, 0, 0, 0, 0] = 5
        pillar[3, 0, 0, 0, 0] = 5
        torso_history[3, 0, 0, 0] = 10
        terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
        assert not truncated.any()
        assert terminated.tolist() == [step == 49, False, step == 49, False]
        assert env._new_obstacle_collision.tolist() == [False, False, False, step == 0]
    assert env._failure_steps.tolist() == [50, 1, 50, 0]


def test_level3_pillar_tracking_and_event_amounts():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu")
    race.in_pillars[1] = True
    race.course_tangent[:] = torch.tensor([1.0, 0.0])
    race.forward_progress[:] = 0.01
    race.terrain_passes[1] = 1
    race.pillar_passed[1] = True
    race.pillar_rows_passed[1] = 1
    yaw = torch.full((2,), 0.6)
    poses = quat_from_euler_xyz(torch.zeros(2), torch.zeros(2), yaw)
    env = SimpleNamespace(
        track=track,
        race=race,
        step_dt=0.02,
        _robot=SimpleNamespace(
            data=SimpleNamespace(
                root_lin_vel_w=SimpleNamespace(torch=torch.ones(2, 3)),
                body_quat_w=SimpleNamespace(torch=poses[:, None]),
            )
        ),
        _commands=torch.tensor([[0.6, 0.0, 0.0]] * 2),
        _failed=torch.zeros(2, dtype=torch.bool),
        _finished=torch.zeros(2, dtype=torch.bool),
    )
    add_neutral_gait_state(env, torch.zeros(2, 1, 3, 3))
    env._new_obstacle_collision[:] = True
    cfg = RewardsCfg()
    errors = torch.tensor([[0.0, 1.0]] * 2), torch.ones(2)
    terms = compute_rewards(env, cfg, command_errors=errors)
    assert terms["track_lin_vel_xy_exp"][1] == 1 and terms["track_lin_vel_xy_exp"][0] < 1
    for term in ("track_ang_vel_z_exp", "torso_heading_error_l2"):
        assert terms[term][0] > 0 and terms[term][1] == 0
    assert terms["forward_progress"][0] < terms["forward_progress"][1]
    assert (terms["forward_progress"][1] * env.step_dt).item() == pytest.approx(0.01)
    for name, expected in (
        ("obstacle_collision", [-15.0, -15.0]),
        ("terrain_pass_bonus", [0.0, 40.0]),
        ("pillar_pass_bonus", [0.0, 80.0]),
        ("pillar_row_pass_bonus", [0.0, 20.0]),
    ):
        torch.testing.assert_close(terms[name] * getattr(cfg, name) * env.step_dt, torch.tensor(expected))


@pytest.mark.parametrize("level", [RaceLevel.LEVEL2, RaceLevel.LEVEL3])
def test_circuit_rewards_forward_touchdown_failure_onset_and_finish(level):
    track = RaceTrack(level)
    race = RaceProgress(track, 1, "cpu")
    # Start on the return straight where running along the course means moving toward negative world X.
    station = 0.5 * track.length
    point, normal = track.frame(station)
    tangent = torch.tensor([normal[1], -normal[0]], dtype=torch.float32)
    assert tangent[0] < -0.5
    position = torch.as_tensor(point, dtype=torch.float32)[None]
    race.gate.fill_(math.ceil(station / track.length * len(race.gates)) - 1)
    race.previous.copy_(position)
    race.farthest_progress.fill_(station)
    velocity = torch.zeros(1, 3)
    velocity[0, :2] = tangent
    step_dt = 0.02
    cfg = SimpleNamespace(torso_contact_threshold=1.0, rewards=RewardsCfg())
    fence = torch.zeros(1, 3, 1, 1, 3)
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
        _play_outcomes=torch.zeros(3, dtype=torch.int64),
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
    add_neutral_gait_state(env, torso_history)
    if level == RaceLevel.LEVEL3:
        pillar, _, _ = add_level3_collision_state(env, fence)
    env._touchdowns.support[0, 1] = False
    terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
    assert not (terminated | truncated).item()
    contact = env._contact_sensor.data.net_normal_forces_w.torch
    foot_xy = env._robot.data.body_pos_w.torch[0, 2, :2]
    foot_xy[:] = -0.3 * tangent
    env._touchdowns.support[0, 1] = False
    HumanoidGaitRlEnv._get_dones(env)
    contact[0, 2, 2] = 0.0
    env.episode_length_buf += 1
    HumanoidGaitRlEnv._get_dones(env)
    contact[0, 2, 2] = 5.0
    foot_xy[:] = 0.3 * tangent
    env.episode_length_buf += 1
    HumanoidGaitRlEnv._get_dones(env)
    HumanoidGaitRlEnv._get_rewards(env)
    assert env._episode_sums["alternating_touchdown"].item() == pytest.approx(0.5 * cfg.rewards.alternating_touchdown)

    resets_on_failure = level == RaceLevel.LEVEL2
    for current, previous in ((5.0, 0.0), (5.0, 5.0), (0.0, 5.0), (5.0, 0.0)):
        forces = torch.tensor([current, previous])
        fence[0, :2, 0, 0, 0] = forces
        torso_history[0, :2, 0, 0] = forces
        terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
        assert not (terminated | truncated).item()
        HumanoidGaitRlEnv._get_rewards(env)
    if level == RaceLevel.LEVEL3:
        assert env._episode_sums["termination"].item() == 0.0
        assert env._episode_sums["obstacle_collision"].item() == -30.0
        # A first pillar contact counts while an earlier fence contact persists.
        pillar[0, 0, 0, 0, 0] = 5
        torso_history[0, 0, 0, 0] = 10
        terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
        HumanoidGaitRlEnv._get_rewards(env)
        assert not (terminated | truncated).item()
        assert env._episode_sums["obstacle_collision"].item() == -45.0
        assert env._failure_steps.item() == 0
        pillar.zero_()
    else:
        assert env._episode_sums["termination"].item() == pytest.approx(2 * cfg.rewards.termination * step_dt)

    fence.zero_()
    torso_history.zero_()
    race.gate.fill_(len(race.gates) - 1)
    before_finish = torch.as_tensor(track.frame(track.length - 0.05)[0])
    race.previous[0] = before_finish
    position[0] = torch.as_tensor(track.frame(track.length + 0.05)[0])
    env.episode_length_buf.fill_(round(track.timeout / (2 * step_dt)))
    if resets_on_failure:
        gravity = env._robot.data.projected_gravity_b.torch
        gravity[0, 2] = -0.4
        terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
        assert terminated.item() and not truncated.item()
        HumanoidGaitRlEnv._get_rewards(env)
        assert env._episode_sums["finish_bonus"].item() == 0.0
        gravity[0, 2] = -1.0
        race.previous[0] = before_finish
    terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
    assert terminated.item() and not truncated.item()
    HumanoidGaitRlEnv._get_rewards(env)
    HumanoidGaitRlEnv._get_dones(env)
    HumanoidGaitRlEnv._get_rewards(env)
    assert env._episode_sums["finish_bonus"].item() == pytest.approx(2 * cfg.rewards.finish_bonus)

    position[0] = before_finish
    env.episode_length_buf.fill_(env.max_episode_length)
    terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
    assert not terminated.item() and truncated.item()
    assert env._play_outcomes.tolist() == [1, int(resets_on_failure), 1]


def test_play_summary_percentages_and_idempotent_close(capsys, monkeypatch):
    from isaaclab.envs import DirectRLEnv

    cleaned_up = []

    def close_backend(env):
        cleaned_up.append(env)

    monkeypatch.setattr(DirectRLEnv, "close", close_backend)
    env = HumanoidGaitRlEnv.__new__(HumanoidGaitRlEnv)
    env._play_outcomes = torch.tensor([3, 1, 2])
    env.close()
    env.close()
    report = capsys.readouterr().out
    assert report.count("[G1 Play]") == 1
    assert "成功完賽  3 回合（50.00%）" in report
    assert "失敗  1 回合（16.67%）" in report
    assert "超時 (timeout)  2 回合（33.33%）" in report
    assert cleaned_up == [env, env]

    env._play_outcomes = torch.zeros(3, dtype=torch.int64)
    env.close()
    report = capsys.readouterr().out
    assert "已結束回合共 0 個" in report
    assert report.count("0.00%") == 3
