"""Regression tests for LEVEL1 progress and finish rewards."""

import math
from types import SimpleNamespace

import pytest
import torch

from Miislab_humanoid_gait_RL.assets.race_track import RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.rewards import RewardsCfg, compute_rewards

pytestmark = pytest.mark.unit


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
    )
    weights = RewardsCfg()
    terms = compute_rewards(env, weights)
    assert set(terms) == {"forward_progress", "finish_bonus"}
    expected = torch.tensor([1.0, math.exp(-1), math.exp(-1), 2.0])
    torch.testing.assert_close(terms["forward_progress"] * env.step_dt * weights.forward_progress, expected)


def test_sprint_pays_finish_once_and_prioritizes_failures():
    count = 5
    track = RaceTrack()
    cfg = SimpleNamespace(torso_contact_threshold=1.0, rewards=RewardsCfg())
    positions = torch.tensor([[10.1, 0.0, 0.1]] * count)
    positions[3, 0] = 9.9  # Reverse crossing.
    positions[4, 1] = 2.0  # Outside the lane.
    torso = torch.zeros(count, 1, 1, 3)
    torso[1, 0, 0, 2] = 5.0
    fence = torch.zeros_like(torso)
    fence[2, 0, 0, 1] = 5.0
    zero_velocity = SimpleNamespace(torch=torch.zeros(count, 3))
    quat = torch.tensor([[0.0, 0, 0, 1]] * count)
    origins = torch.tensor([[5.0, -17.0, 0.0]] * count)
    data = SimpleNamespace(
        body_quat_w=SimpleNamespace(torch=quat[:, None]),
        body_pos_w=SimpleNamespace(torch=(positions + origins)[:, None]),
        projected_gravity_b=SimpleNamespace(torch=torch.tensor([[0.0, 0, -1]] * count)),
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
        _contact_sensor=SimpleNamespace(
            data=SimpleNamespace(net_normal_forces_w_history=SimpleNamespace(torch=torso)),
        ),
        scene={
            "fence_contact": SimpleNamespace(
                data=SimpleNamespace(normal_force_matrix_w_history=SimpleNamespace(torch=fence))
            )
        },
    )
    env._previous_finish_xy[3, 0, 0] = 10.1
    env._previous_finish_xy[4, 0, 1] = 2.0
    env.race.farthest_x.fill_(10.0)  # Isolate the transition reward.
    terminated, truncated = HumanoidGaitRlEnv._get_dones(env)
    assert terminated.tolist() == [True, True, True, False, False]
    assert truncated.tolist() == [False, False, False, True, True]
    torch.testing.assert_close(HumanoidGaitRlEnv._get_rewards(env), torch.tensor([60.0, 0, 0, 0, 0]))
    HumanoidGaitRlEnv._get_dones(env)
    assert not HumanoidGaitRlEnv._get_rewards(env).any()
