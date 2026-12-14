"""Exercise G1 reset and skrl data boundaries on CPU without simulation."""

from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from skrl.utils.runner.torch import Runner

from isaaclab.envs import DirectRLEnv

from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1 import finite_ppo
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv

pytestmark = pytest.mark.unit


def test_isolate_invalid_worlds(monkeypatch):
    env = HumanoidGaitRlEnv.__new__(HumanoidGaitRlEnv)
    env.cfg = SimpleNamespace(action_scale=0.5, observation_noise_model=None)
    env._push_force_w = None
    env._finished = torch.zeros(5, dtype=torch.bool)
    env.reset_buf = env._finished.clone()
    env.reset_terminated = env._finished.clone()
    env.reset_time_outs = env._finished.clone()
    env.extras = {}
    env.reward_buf = torch.tensor([1.0, 2.0, 3.0, float("inf"), 5.0])
    data = SimpleNamespace()
    for key in (
        "root_pos_w",
        "root_quat_w",
        "root_lin_vel_w",
        "root_ang_vel_w",
        "joint_pos",
        "joint_vel",
        "joint_acc",
        "projected_gravity_b",
        "default_joint_pos",
    ):
        setattr(data, key, SimpleNamespace(torch=torch.zeros(5, 3)))
    data.joint_vel.torch[2, 1] = float("nan")
    env._robot = SimpleNamespace(data=data)
    env._contact_sensor = SimpleNamespace(data=SimpleNamespace(net_normal_forces_w=data.root_pos_w))
    actions = torch.ones(5, 3)
    actions[1, 0] = float("-inf")
    env._pre_physics_step(actions)
    assert env._processed_actions.isfinite().all()
    assert env._actions[1].eq(0).all()
    monkeypatch.setattr(DirectRLEnv, "_reset_envs_from_buffer", lambda self: self.reset_buf.nonzero().flatten())
    assert env._reset_envs_from_buffer().tolist() == [1, 2, 3]
    assert env.reward_buf.tolist() == [1, 0, 0, 0, 5]
    assert env.reset_terminated.tolist() == [False, True, True, True, False]
    readings = torch.ones(5, 310)
    readings[4, -1] = float("nan")
    scans = iter([readings, torch.zeros_like(readings)])
    env._get_observations = lambda: {"policy": next(scans)}
    resets = []
    env._reset_idx = lambda ids: resets.extend(ids.tolist())
    env.scene = SimpleNamespace(write_data_to_sim=lambda: None)
    env.sim = SimpleNamespace(forward=lambda: None)
    obs = env._compute_observations()["policy"]
    assert resets == [4]
    assert obs[4].eq(0).all() and obs[:4].eq(1).all()
    assert env.extras["invalid_transition"].tolist() == [False, True, True, True, True]


def test_runner_excludes_bad_samples_and_blocks_nan_gradients(tmp_path, monkeypatch):
    class Task:
        pass

    monkeypatch.setattr(Runner, "_component", Runner._component)
    finite_ppo.install_gait_ppo(Task)
    cfg = Runner.load_cfg_from_yaml(str(Path(finite_ppo.__file__).parent / "agents/skrl_ppo_cfg.yaml"))
    cfg["agent"].update(rollouts=2, mini_batches=1, learning_epochs=1)
    cfg["agent"]["experiment"].update(directory=str(tmp_path), write_interval=0, checkpoint_interval=0)
    cfg["trainer"]["close_environment_at_exit"] = False
    env = SimpleNamespace(
        _unwrapped=Task(),
        device=torch.device("cpu"),
        num_envs=3,
        num_agents=1,
        observation_space=gym.spaces.Box(-1, 1, shape=(310,)),
        state_space=None,
        action_space=gym.spaces.Box(-1, 1, shape=(37,)),
    )
    agent = Runner(env, cfg).agent
    assert isinstance(agent, finite_ppo.FinitePPO)
    agent.training = True
    obs = torch.zeros(3, 310)
    for i in range(2):
        with torch.no_grad():
            actions, _ = agent.act(obs, None, timestep=i, timesteps=2)
            actions[0, 0] = float("nan")
            agent.record_transition(
                observations=obs,
                states=None,
                actions=actions,
                rewards=torch.ones(3, 1),
                next_observations=obs,
                next_states=None,
                terminated=torch.zeros(3, 1, dtype=torch.bool),
                truncated=torch.zeros(3, 1, dtype=torch.bool),
                infos={"invalid_transition": torch.tensor([False, True, False])},
                timestep=i,
                timesteps=2,
            )
    assert agent.memory.tensors["actions"].isfinite().all()
    assert agent.invalid_worlds.tolist() == [True, True, False]
    agent.update(timestep=1, timesteps=2)
    assert not agent.invalid_worlds.any()
    assert agent.memory.num_envs == 3
    assert agent.optimizer.state
    param = next(agent.policy.parameters())
    before = param.detach().clone()
    state = agent.optimizer.state[param]["exp_avg"].clone()
    param.grad = torch.full_like(param, float("nan"))
    with pytest.raises(finite_ppo.InvalidUpdate):
        agent.optimizer.step()
    torch.testing.assert_close(param, before)
    torch.testing.assert_close(agent.optimizer.state[param]["exp_avg"], state)
    agent.invalid_worlds.fill_(True)
    agent.update(timestep=3, timesteps=6)
    torch.testing.assert_close(param, before)
    assert not agent.invalid_worlds.any()
    assert agent.tracking_data["Numerics / Aborted updates"][-1] == 1
    agent.update(timestep=5, timesteps=6)
    assert agent.tracking_data["Numerics / Aborted updates"][-1] == 0
    assert param.isfinite().all()
