"""Exercise G1 reset and skrl data boundaries on CPU without simulation."""

from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from skrl.utils.runner.torch import Runner
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from isaaclab.envs import DirectRLEnv

from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1 import env as env_module
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1 import finite_ppo
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.numerics import NumericsCfg

pytestmark = pytest.mark.unit


def test_isolate_invalid_worlds_before_accumulating_rewards(monkeypatch):
    env = HumanoidGaitRlEnv.__new__(HumanoidGaitRlEnv)
    count = 12
    env.cfg = SimpleNamespace(
        action_scale=0.5,
        observation_noise_model=None,
        numerics=NumericsCfg(step_reward_limit=1_000.0),
        rewards=SimpleNamespace(dense=1.0, opposite=1.0, finish_bonus=800.0, disabled=0.0),
        sim=SimpleNamespace(dt=0.005),
        decimation=4,
    )
    env.track = SimpleNamespace(timeout=180)
    env.episode_length_buf = torch.full((count,), 100)
    env._push_force_w = None
    env._finished = torch.zeros(count, dtype=torch.bool)
    env.reset_buf = env._finished.clone()
    env.reset_terminated = env._finished.clone()
    env.reset_time_outs = env._finished.clone()
    env.extras = {}
    env._episode_sums = {}
    env._reward_weight_cache = None
    env._error_vel_xy_sum = torch.zeros(count)
    env._error_vel_yaw_sum = torch.zeros(count)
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
        setattr(data, key, SimpleNamespace(torch=torch.zeros(count, 3)))
    env._robot = SimpleNamespace(data=data)
    env._contact_sensor = SimpleNamespace(data=SimpleNamespace(net_normal_forces_w=data.root_pos_w))
    terms = {
        "dense": torch.full((count,), 1.0 / env.step_dt),
        "opposite": torch.zeros(count),
        "finish_bonus": torch.zeros(count),
        "disabled": torch.zeros(count),
    }
    monkeypatch.setattr(env_module, "velocity_command_errors", lambda env: (torch.zeros(count, 2), torch.zeros(count)))
    monkeypatch.setattr(env_module, "compute_rewards", lambda *args, **kwargs: terms)
    actions = torch.ones(count, 3)
    env._pre_physics_step(actions)
    torch.testing.assert_close(env._get_rewards(), torch.ones(count))

    actions[1, 0] = float("-inf")
    data.joint_vel.torch[2, 1] = float("nan")
    data.joint_acc.torch[3, 0] = 1e6
    data.root_lin_vel_w.torch[4, 0] = 30.0
    data.root_ang_vel_w.torch[5, 0] = 100.0
    terms["dense"][6] = -1e12
    terms["disabled"][7] = float("nan")
    env._finished[[6, 8]] = True
    terms["finish_bonus"][[6, 8]] = 72_000.0 / (env.step_dt * env.cfg.rewards.finish_bonus)
    terms["dense"][9] = float("inf")
    terms["dense"][10] = 2_000.0 / env.step_dt
    terms["opposite"][10] = -2_000.0 / env.step_dt  # Large opposing terms can cancel in the sum.
    env._pre_physics_step(actions)
    assert env._processed_actions.isfinite().all()
    assert env._actions[1].eq(0).all()
    env.reward_buf = env._get_rewards()
    monkeypatch.setattr(DirectRLEnv, "_reset_envs_from_buffer", lambda self: self.reset_buf.nonzero().flatten())
    env.reset_time_outs[6] = True
    assert env._reset_envs_from_buffer().tolist() == [1, 2, 3, 4, 5, 6, 9, 10]
    torch.testing.assert_close(env.reward_buf, torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 1, 72_001, 0, 0, 1]))
    assert not env.reset_time_outs.any()
    assert not env._finished[6] and env._finished[8]
    assert all(tensor.isfinite().all() for tensor in env._episode_sums.values())
    assert env._episode_sums["disabled"].eq(0).all()
    assert env._episode_sums["dense"][6].item() == 1.0
    assert env._numerics_step["Joint acceleration (max)"].item() == 1e6
    assert env._numerics_step["Root linear speed (max)"].item() == 30
    assert env._numerics_step["Root angular speed (max)"].item() == 100
    assert env._numerics_step["Step reward (min)"].item() == pytest.approx(-2e10 + 72_000.0)
    assert env._numerics_step["Step reward (max)"].item() == pytest.approx(72_001)
    assert env._numerics_step["Disabled non-finite reward terms"].item() == 1
    assert env._numerics_step["Non-finite enabled reward"].item() == 1
    assert env._numerics_step["Reward above limit"].item() == 2

    readings = torch.ones(count, 310)
    readings[-1, -1] = float("nan")
    scans = iter([readings, torch.zeros_like(readings)])
    env._get_observations = lambda: {"policy": next(scans)}
    resets = []
    env._reset_idx = lambda ids: resets.extend(ids.tolist())
    env.scene = SimpleNamespace(write_data_to_sim=lambda: None)
    env.sim = SimpleNamespace(forward=lambda: None)
    obs = env._compute_observations()["policy"]
    assert resets == [11]
    assert obs[-1].eq(0).all() and obs[:-1].eq(1).all()
    assert env.extras["invalid_transition"].nonzero().flatten().tolist() == [1, 2, 3, 4, 5, 6, 9, 10, 11]
    assert env._numerics_step["Non-finite policy observation"].item() == 1
    assert env._episode_sums["dense"][11].item() == 1.0


def make_gait_runner(tmp_path, monkeypatch, *, freeze_shared_on_resume=None):
    class Task:
        pass

    monkeypatch.setattr(Runner, "_component", Runner._component)
    finite_ppo.install_gait_ppo(Task)
    cfg = Runner.load_cfg_from_yaml(str(Path(finite_ppo.__file__).parent / "agents/skrl_ppo_cfg.yaml"))
    assert cfg["agent"]["learning_epochs"] == 3
    assert cfg["agent"]["learning_rate"] == 3e-6
    assert cfg["agent"]["entropy_loss_scale"] == 0.0
    assert cfg["agent"]["ratio_clip"] == 0.1
    assert cfg["agent"]["learning_rate_scheduler_kwargs"]["max_lr"] == 1e-5
    assert not cfg["agent"]["freeze_shared_on_resume"]
    if freeze_shared_on_resume is not None:
        cfg["agent"]["freeze_shared_on_resume"] = freeze_shared_on_resume
    cfg["agent"].update(rollouts=2, mini_batches=1, learning_epochs=1)
    cfg["agent"]["experiment"].update(directory=str(tmp_path), write_interval=2, checkpoint_interval=0)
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
    return Runner(env, cfg)


def test_runner_excludes_bad_samples_and_blocks_nan_gradients(tmp_path, monkeypatch):
    agent = make_gait_runner(tmp_path, monkeypatch).agent
    assert isinstance(agent, finite_ppo.FinitePPO)
    agent.training = True
    obs = torch.zeros(3, 310)
    for i in range(2):
        with torch.no_grad():
            actions, _ = agent.act(obs, None, timestep=i, timesteps=2)
            if i == 0:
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
                infos={
                    "invalid_transition": torch.tensor([False, i == 0, False]),
                    "numerics": {
                        "Joint acceleration (max)": torch.tensor(1e6 if i == 0 else 200.0),
                        "Joint acceleration above limit": torch.tensor(1 if i == 0 else 0),
                        "Step reward (min)": torch.tensor(-1e10 if i == 0 else -30.0),
                    },
                },
                timestep=i,
                timesteps=2,
            )
    assert agent.memory.tensors["actions"].isfinite().all()
    assert agent.invalid_worlds.tolist() == [True, True, False]
    agent.update(timestep=1, timesteps=2)
    assert not agent.invalid_worlds.any()
    assert agent.memory.num_envs == 3
    assert agent.optimizer.state
    agent.write_tracking_data(timestep=2, timesteps=2)
    agent.writer.flush()
    events = EventAccumulator(agent.experiment_dir).Reload()
    assert events.Scalars("Numerics / Joint acceleration above limit (count)")[-1].value == 1
    assert events.Scalars("Numerics / Joint acceleration (max)")[-1].value == 1e6
    assert events.Scalars("Numerics / Step reward (min)")[-1].value == pytest.approx(-1e10)
    assert events.Scalars("Numerics / Excluded environments")[-1].value == 2
    assert not agent._numeric_window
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
    agent.writer.close()


@pytest.mark.parametrize("freeze_shared", [True, False])
def test_gait_resume_respects_freeze_setting_and_keeps_checkpoint_compatible(tmp_path, monkeypatch, freeze_shared):
    runner = make_gait_runner(tmp_path, monkeypatch, freeze_shared_on_resume=freeze_shared)
    agent = runner.agent
    assert all(param.requires_grad for param in agent.policy.parameters())
    assert [layer.out_features for layer in agent.policy.net_container if isinstance(layer, torch.nn.Linear)] == [
        512,
        256,
        128,
    ]
    obs = torch.linspace(-1.0, 1.0, 3 * 310).reshape(3, 310)
    before = {name: tensor.detach().clone() for name, tensor in agent.policy.state_dict().items()}
    with torch.no_grad():
        expected, _ = agent.policy.compute({"observations": obs, "states": None}, role="policy")
    assert expected.shape == (3, 37)
    source = tmp_path / "source.pt"
    torch.save({"policy": before, "value": before}, source)
    agent.load(str(source))
    assert not agent.optimizer.state
    agent.training = True
    agent.invalid_worlds.fill_(True)
    agent.update(timestep=0, timesteps=2)
    assert agent.policy.log_std_parameter.requires_grad is (not freeze_shared)
    for step in range(2):
        with torch.no_grad():
            actions, outputs = agent.act(obs, None, timestep=step, timesteps=2)
        if step == 0:
            torch.testing.assert_close(outputs["mean_actions"], expected, rtol=0.0, atol=0.0)
        agent.record_transition(
            observations=obs,
            states=None,
            actions=actions,
            rewards=torch.tensor([[1.0], [0.0], [-1.0]]),
            next_observations=obs,
            next_states=None,
            terminated=torch.zeros(3, 1, dtype=torch.bool),
            truncated=torch.zeros(3, 1, dtype=torch.bool),
            infos={
                "gait_diagnostics": {
                    "Metrics/action_abs_max": torch.tensor(3.0 + step),
                    "Metrics/action_abs_mean": torch.tensor(0.5 + step),
                    "Metrics/ankle_target_abs_mean": torch.tensor(1.0 + step),
                    "Episode_Termination/outside": torch.tensor(2),
                    "Episode_Termination/fall": torch.tensor(step),
                    "Episode_Termination/stationary": torch.tensor(0),
                    "Episode_Termination/numerical": torch.tensor(1),
                },
            },
            timestep=step,
            timesteps=2,
        )
    agent.update(timestep=1, timesteps=2)
    for name, param in agent.policy.named_parameters():
        frozen = freeze_shared and (name.startswith("net_container.") or name == "log_std_parameter")
        assert param.requires_grad is not frozen
        assert torch.equal(param, before[name]) is frozen
    assert len(agent.optimizer.param_groups[0]["params"]) == len(before)

    target = tmp_path / "fine_tuned.pt"
    agent.save(str(target))
    saved = torch.load(target, weights_only=True)
    assert set(saved) == {"policy", "value", "optimizer"}
    assert {name: tensor.shape for name, tensor in saved["policy"].items()} == {
        name: tensor.shape for name, tensor in before.items()
    }
    agent.policy.load_state_dict(saved["policy"], strict=True)
    agent.write_tracking_data(timestep=2, timesteps=2)
    agent.writer.flush()
    events = EventAccumulator(agent.experiment_dir).Reload()
    for tag, value in {
        "Metrics/action_abs_max": 4,
        "Metrics/action_abs_mean": 1,
        "Metrics/ankle_target_abs_mean": 1.5,
        "Episode_Termination/outside": 4,
        "Episode_Termination/fall": 1,
        "Episode_Termination/stationary": 0,
        "Episode_Termination/numerical": 2,
    }.items():
        assert events.Scalars(tag)[-1].value == pytest.approx(value)
    assert events.Scalars("Metrics/approx_kl")[-1].value >= 0
    assert events.Scalars("Metrics/policy_action_drift")[-1].value > 0
    agent.writer.close()
