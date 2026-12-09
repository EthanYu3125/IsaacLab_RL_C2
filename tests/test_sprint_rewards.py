"""Regression tests for LEVEL1 progress and finish rewards."""

import math
from types import SimpleNamespace

import pytest
import torch

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.rewards import RewardsCfg, compute_rewards

pytestmark = pytest.mark.unit

GAIT_WEIGHTS = {
    "termination": -200.0,
    "track_lin_vel_xy_exp": 1.0,
    "track_ang_vel_z_exp": 2.0,
    "ang_vel_xy_l2": -0.05,
    "flat_orientation_l2": -1.0,
    "dof_torques_l2": -1.5e-7,
    "dof_acc_l2": -1.25e-7,
    "action_rate_l2": -0.005,
    "dof_pos_limits": -1.0,
    "joint_deviation_hip": -0.1,
    "joint_deviation_arms": -0.1,
    "joint_deviation_fingers": -0.05,
    "joint_deviation_torso": -0.1,
    "feet_air_time": 0.25,
    "feet_slide": -0.1,
}


def add_neutral_gait_state(env, forces):
    """Supply zero gait penalties without a simulation, using body 0 for torso and 1/2 for feet."""
    count = env._commands.shape[0]
    joints = torch.zeros(count, 37)
    data = env._robot.data
    data.joint_pos = SimpleNamespace(torch=joints)
    data.default_joint_pos = SimpleNamespace(torch=joints)
    data.joint_acc = SimpleNamespace(torch=joints)
    data.soft_joint_pos_limits = SimpleNamespace(torch=torch.stack((joints - 1.0, joints + 1.0), dim=-1))
    data.root_ang_vel_b = SimpleNamespace(torch=torch.zeros(count, 3))
    data.projected_gravity_b = SimpleNamespace(torch=torch.tensor([[0.0, 0.0, -1.0]] * count))
    data.body_lin_vel_w = SimpleNamespace(torch=torch.zeros(count, 3, 3))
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
    assert race.farthest_x.tolist() == [0, 10]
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
    terms = compute_rewards(env, weights)
    assert set(terms) == set(GAIT_WEIGHTS) | {"forward_progress", "finish_bonus", "both_feet_airborne"}
    assert {name: getattr(weights, name) for name in GAIT_WEIGHTS} == GAIT_WEIGHTS
    assert all(value.shape == (4,) for value in terms.values())
    expected = torch.tensor([1.0, math.exp(-1), math.exp(-1), 2.0])
    torch.testing.assert_close(terms["forward_progress"] * env.step_dt * weights.forward_progress, expected)
    for level in (RaceLevel.LEVEL2, RaceLevel.LEVEL3):
        env.track = RaceTrack(level)
        circuit_terms = compute_rewards(env, weights)
        assert set(circuit_terms) == set(GAIT_WEIGHTS)
        for name, value in circuit_terms.items():
            torch.testing.assert_close(value, terms[name])


def test_airborne_penalty_requires_no_current_support_from_either_foot():
    env = SimpleNamespace(
        track=RaceTrack(),
        race=SimpleNamespace(forward_progress=torch.zeros(4)),
        step_dt=0.02,
        _robot=SimpleNamespace(data=SimpleNamespace()),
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
    errors = torch.zeros(4, 2), torch.zeros(4)
    term = compute_rewards(env, weights, command_errors=errors)["both_feet_airborne"]
    torch.testing.assert_close(term * weights.both_feet_airborne * env.step_dt, torch.tensor([-0.04, 0.0, 0.0, 0.0]))


def test_sprint_pays_finish_once_and_prioritizes_failures():
    count = 5
    track = RaceTrack()
    cfg = SimpleNamespace(torso_contact_threshold=1.0, rewards=RewardsCfg())
    positions = torch.tensor([[10.1, 0.0, 0.1]] * count)
    positions[3, 0] = 9.9  # Reverse crossing.
    positions[4, 1] = 2.0  # Outside the lane.
    torso = torch.zeros(count, 1, 3, 3)
    torso[1, 0, 0, 2] = 5.0
    fence = torch.zeros(count, 1, 1, 3)
    fence[2, 0, 0, 1] = 5.0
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
        step_dt=0.02,
        episode_length_buf=torch.full((count,), 500),
        max_episode_length=500,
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
        scene={
            "fence_contact": SimpleNamespace(
                data=SimpleNamespace(normal_force_matrix_w_history=SimpleNamespace(torch=fence))
            )
        },
    )
    add_neutral_gait_state(env, torso)
    env._previous_finish_xy[3, 0, 0] = 10.1
    env._previous_finish_xy[4, 0, 1] = 2.0
    env.race.farthest_x.fill_(10.0)  # Isolate the transition reward.
    terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
    assert terminated.tolist() == [True, True, True, False, False]
    assert truncated.tolist() == [False, False, False, True, True]
    reward = HumanoidGaitRlEnv._get_rewards(env)
    torch.testing.assert_close(reward, torch.tensor([60.0, -4.0, -4.0, 0.0, 0.0]) + 0.06)
    torch.testing.assert_close(env._episode_sums["termination"], torch.tensor([0.0, -4.0, -4.0, 0.0, 0.0]))
    HumanoidGaitRlEnv._get_dones(env)
    HumanoidGaitRlEnv._get_rewards(env)
    torch.testing.assert_close(env._episode_sums["finish_bonus"], torch.tensor([60.0, 0, 0, 0, 0]))
