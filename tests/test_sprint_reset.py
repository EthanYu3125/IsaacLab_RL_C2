"""Test the default standing pose through the environment reset callback."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs import DirectRLEnv

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv, PushRecovery
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env_cfg import HumanoidGaitRlEnvCfg
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.touchdown import AlternatingTouchdowns

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("level", list(RaceLevel))
def test_reset_restores_default_pose_without_sampling_joints(monkeypatch, level):
    monkeypatch.setattr(DirectRLEnv, "_reset_idx", lambda self, env_ids: None)
    env = object.__new__(HumanoidGaitRlEnv)
    env.cfg = HumanoidGaitRlEnvCfg(race_level=level)
    env.scene = SimpleNamespace(num_envs=3)
    env.track = RaceTrack(level)
    env.race = RaceProgress(env.track, 3, "cpu")
    env._fallen_steps = torch.full((3,), 49, dtype=torch.long)
    env.extras = {}
    env._episode_sums = {}
    env.episode_length_buf = torch.ones(3)
    env.reset_time_outs = torch.zeros(3, dtype=torch.bool)
    env.reset_terminated = torch.zeros(3, dtype=torch.bool)
    env._failed = torch.zeros(3, dtype=torch.bool)
    env._new_fall = torch.ones(3, dtype=torch.bool)
    env._termination_penalty_due = torch.ones(3, dtype=torch.bool)
    env._termination_penalty_paid = torch.ones(3, dtype=torch.bool)
    env._new_obstacle_collision = torch.ones(3, dtype=torch.bool)
    env._push_force_w = torch.ones(3, 1, 3)
    env._push_recovery = PushRecovery(3, "cpu")
    env._push_recovery.remaining.fill_(3)
    env._failure_active = torch.ones(3, dtype=torch.bool)
    env._knee_on_ground = torch.ones(3, dtype=torch.bool)
    env._fence_contact_active = torch.ones(3, dtype=torch.bool)
    env._pillar_contact_active = torch.ones(3, dtype=torch.bool)
    env._finished = torch.zeros(3, dtype=torch.bool)
    env._error_vel_xy_sum = torch.zeros(3)
    env._error_vel_yaw_sum = torch.zeros(3)
    env._actions = torch.zeros(3, 37)
    env._previous_actions = torch.zeros_like(env._actions)
    env._previous_finish_xy = torch.ones(3, 1, 2)
    env._touchdowns = AlternatingTouchdowns(3, "cpu")
    env._touchdowns.support.fill_(True)
    env._touchdowns.double_support_steps.fill_(11)
    env._touchdowns.same_lead_steps.fill_(40)
    origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, -10.0, 0.0], [20.0, -10.0, 0.0]])
    env._terrain = SimpleNamespace(env_origins=origins)

    nominal = torch.full((3, 37), 0.2)
    root_pose = torch.tensor([[0.0, 0.0, 0.74, 0.0, 0.0, 0.0, 1.0]] * 3)
    root_vel = torch.full((3, 6), 0.25)
    data = SimpleNamespace(
        default_joint_pos=SimpleNamespace(torch=nominal),
        default_root_pose=SimpleNamespace(torch=root_pose),
        default_root_vel=SimpleNamespace(torch=root_vel),
    )
    simulator_joints = torch.full((3, 37), 2.0)
    simulator_velocities = torch.full((3, 37), 3.0)
    simulator_pose = torch.zeros_like(root_pose)
    simulator_root_vel = torch.ones_like(root_vel)

    def write_joints(position, velocity, env_ids):
        simulator_joints[env_ids] = position
        simulator_velocities[env_ids] = velocity

    def write_pose(root_pose, env_ids):
        simulator_pose[env_ids] = root_pose

    def write_root_velocity(root_velocity, env_ids):
        simulator_root_vel[env_ids] = root_velocity

    env._robot = SimpleNamespace(
        data=data,
        reset=lambda ids: None,
        write_joint_state_to_sim_index=write_joints,
        write_root_pose_to_sim_index=write_pose,
        write_root_velocity_to_sim_index=write_root_velocity,
    )
    ids = torch.tensor([0, 2])
    env.race.farthest_valid_progress[ids] = 2.0
    if level == RaceLevel.LEVEL3:
        env.race._terrain_paid[ids, : env.race._section_count] = True
    with torch.random.fork_rng(devices=[]):
        for run, seed in enumerate((42, 31)):
            torch.manual_seed(seed)
            rng_state = torch.get_rng_state()
            env._reset_idx(ids)
            assert env.extras["log"]["Metrics/farthest_valid_progress_m"].item() == (2.0 if run == 0 else 0.0)
            if level == RaceLevel.LEVEL3:
                assert env.extras["log"]["Metrics/terrain_pass_fraction"].item() == (1.0 if run == 0 else 0.0)
            assert torch.equal(torch.get_rng_state(), rng_state)
            torch.testing.assert_close(simulator_joints[ids], nominal[ids], atol=0.0, rtol=0.0)

    torch.testing.assert_close(simulator_pose[ids, 2], origins[ids, 2] + 0.78)
    torch.testing.assert_close(simulator_pose[ids, 3:], env.race.spawn_quat[ids])
    if level == RaceLevel.LEVEL2:
        torch.testing.assert_close(simulator_pose[0, 3:], torch.tensor([0.0, 0.0, 0.0, 1.0]))
        torch.testing.assert_close(simulator_pose[2, 3:], torch.tensor([0.0, 0.0, 1.0, 0.0]))
    torch.testing.assert_close(simulator_root_vel[ids], root_vel[ids])
    torch.testing.assert_close(nominal, torch.full_like(nominal, 0.2))
    torch.testing.assert_close(simulator_joints[1], torch.full((37,), 2.0))
    torch.testing.assert_close(simulator_velocities[1], torch.full((37,), 3.0))
    assert not simulator_velocities[ids].any()
    torch.testing.assert_close(simulator_pose[ids, :2], origins[ids, :2])
    expected_contact = [level != RaceLevel.LEVEL1, True, level != RaceLevel.LEVEL1]
    assert env._previous_finish_xy.bool().any(dim=(1, 2)).tolist() == expected_contact
    assert env._touchdowns.support.all(dim=1).tolist() == [False, True, False]
    assert env._touchdowns.double_support_steps.tolist() == [0, 11, 0]
    assert env._touchdowns.same_lead_steps.tolist() == [0, 40, 0]
    assert env._failure_active.tolist() == [False, True, False]
    assert env._termination_penalty_due.tolist() == [False, True, False]
    assert env._termination_penalty_paid.tolist() == [False, True, False]
    assert env._knee_on_ground.tolist() == [False, True, False]
    assert env._fence_contact_active.tolist() == [False, True, False]
    assert env._pillar_contact_active.tolist() == [False, True, False]
    assert env._push_force_w.bool().any(dim=(1, 2)).tolist() == [False, True, False]
    assert env._push_recovery.remaining.tolist() == [0, 3, 0]
    if level == RaceLevel.LEVEL3:
        assert env._fallen_steps.tolist() == [0, 49, 0]
