"""Test LEVEL1 joint-angle randomization through the environment reset callback."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs import DirectRLEnv

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env_cfg import HumanoidGaitRlEnvCfg
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.touchdown import AlternatingTouchdowns

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("level", "noise", "randomized"),
    [
        (RaceLevel.LEVEL1, 0.05, True),
        (RaceLevel.LEVEL1, 0.0, False),
        (RaceLevel.LEVEL2, 0.05, False),
        (RaceLevel.LEVEL3, 0.05, False),
    ],
)
def test_reset_joint_noise_is_seeded_bounded_and_local(monkeypatch, level, noise, randomized):
    monkeypatch.setattr(DirectRLEnv, "_reset_idx", lambda self, env_ids: None)
    env = object.__new__(HumanoidGaitRlEnv)
    env.cfg = HumanoidGaitRlEnvCfg(race_level=level, sprint_reset_joint_noise=noise)
    env.scene = SimpleNamespace(num_envs=3)
    env.track = RaceTrack(level)
    env.race = RaceProgress(env.track, 3, "cpu")
    env.extras = {}
    env._episode_sums = {}
    env.episode_length_buf = torch.ones(3)
    env.reset_time_outs = torch.zeros(3, dtype=torch.bool)
    env._failed = torch.zeros(3, dtype=torch.bool)
    env._finished = torch.zeros(3, dtype=torch.bool)
    env._error_vel_xy_sum = torch.zeros(3)
    env._error_vel_yaw_sum = torch.zeros(3)
    env._actions = torch.zeros(3, 37)
    env._previous_actions = torch.zeros_like(env._actions)
    env._previous_finish_xy = torch.zeros(3, 1, 2)
    env._touchdowns = AlternatingTouchdowns(3, "cpu")
    env._touchdowns.support.fill_(True)
    env._touchdowns.double_support_steps.fill_(11)
    origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, -10.0, 0.0], [20.0, -10.0, 0.0]])
    env._terrain = SimpleNamespace(env_origins=origins)

    nominal = torch.full((3, 37), 0.2)
    limits = torch.stack((nominal - 1.0, nominal + 1.0), dim=-1)
    limits[:, 0] = torch.tensor([0.195, 0.205])
    root_pose = torch.tensor([[0.0, 0.0, 0.74, 0.0, 0.0, 0.0, 1.0]] * 3)
    root_vel = torch.zeros(3, 6)
    data = SimpleNamespace(
        default_joint_pos=SimpleNamespace(torch=nominal),
        soft_joint_pos_limits=SimpleNamespace(torch=limits),
        default_root_pose=SimpleNamespace(torch=root_pose),
        default_root_vel=SimpleNamespace(torch=root_vel),
    )
    simulator_joints = torch.full((3, 37), 2.0)
    simulator_velocities = torch.full((3, 37), 3.0)
    simulator_pose = torch.zeros_like(root_pose)
    simulator_root_vel = torch.ones_like(root_vel)

    def write_positions(position, env_ids):
        simulator_joints[env_ids] = position

    def write_velocities(velocity, env_ids):
        simulator_velocities[env_ids] = velocity

    def write_pose(root_pose, env_ids):
        simulator_pose[env_ids] = root_pose

    def write_root_velocity(root_velocity, env_ids):
        simulator_root_vel[env_ids] = root_velocity

    env._robot = SimpleNamespace(
        data=data,
        reset=lambda ids: None,
        write_joint_position_to_sim_index=write_positions,
        write_joint_velocity_to_sim_index=write_velocities,
        write_root_pose_to_sim_index=write_pose,
        write_root_velocity_to_sim_index=write_root_velocity,
    )
    ids = torch.tensor([0, 2])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        env._reset_idx(ids)
        first = simulator_joints[ids].clone()
        torch.manual_seed(42)
        env._reset_idx(ids)
        torch.testing.assert_close(simulator_joints[ids], first, atol=0.0, rtol=0.0)
        env._reset_idx(ids)

    if randomized:
        assert (first - nominal[ids]).abs().max() <= noise + 1e-7
        assert (first >= limits[ids, :, 0]).all() and (first <= limits[ids, :, 1]).all()
        assert not torch.equal(first[0], first[1])
        assert first[0].unique().numel() > 1
        assert not torch.equal(simulator_joints[ids], first)
    else:
        torch.testing.assert_close(first, nominal[ids], atol=0.0, rtol=0.0)
        torch.testing.assert_close(simulator_joints[ids], first, atol=0.0, rtol=0.0)

    torch.testing.assert_close(nominal, torch.full_like(nominal, 0.2))
    torch.testing.assert_close(simulator_joints[1], torch.full((37,), 2.0))
    torch.testing.assert_close(simulator_velocities[1], torch.full((37,), 3.0))
    assert not simulator_velocities[ids].any()
    assert not simulator_root_vel[ids].any()
    torch.testing.assert_close(simulator_pose[ids, :3], origins[ids] + torch.tensor([0.0, 0.0, 0.78]))
    torch.testing.assert_close(simulator_pose[ids, 3:], env.race.spawn_quat.expand(2, -1))
    expected_contact = [level != RaceLevel.LEVEL1, True, level != RaceLevel.LEVEL1]
    assert env._touchdowns.support.all(dim=1).tolist() == expected_contact
    assert env._touchdowns.double_support_steps.tolist() == [11 * contact for contact in expected_contact]


@pytest.mark.parametrize("noise", [-0.05, float("inf"), float("nan")])
def test_invalid_reset_joint_noise_is_rejected_before_building_scene(noise):
    cfg = HumanoidGaitRlEnvCfg(sprint_reset_joint_noise=noise)
    with pytest.raises(ValueError, match="sprint_reset_joint_noise"):
        cfg.configure_race(RaceTrack())
