"""Synthetic ankle paths and contact traces for bicycle training."""

import math
from types import SimpleNamespace as NS

import torch

from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import PedalState
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.rewards import pedal_scores


def make_env():
    def field(*shape):
        return NS(torch=torch.zeros(2, *shape))

    cfg = NS(pedal_x_m=0.18, pedal_z_m=0.075, pedal_center_z_m=-0.58, pedal_hz=1.0, recovery_training=False)
    data = NS(root_pos_w=field(3), root_quat_w=field(4), body_pos_w=field(2, 3), root_lin_vel_w=field(3),
              body_lin_vel_w=field(2, 3), projected_gravity_b=field(3))
    data.root_quat_w.torch[:, 3] = 1.0
    data.root_lin_vel_w.torch[:, 0] = 1.2
    data.projected_gravity_b.torch[:, 2] = -1.0
    contact = NS(net_normal_forces_w_history=field(3, 2, 3))
    env = NS(cfg=NS(rewards=cfg), num_envs=2, device="cpu", step_dt=0.02, _robot=NS(data=data),
             _contact_sensor=NS(data=contact), _feet_sensor_ids=[0, 1], _feet_body_ids=[0, 1],
             _terrain=NS(env_origins=torch.zeros(2, 3)), _failed=torch.zeros(2, dtype=torch.bool),
             episode_length_buf=torch.full((2,), 30), race=NS(speed=torch.tensor([1.2])))
    env._pedals = PedalState(env)
    return env


def step(env, angle):
    data = env._robot.data
    for i, a in enumerate((angle, -angle)):
        for j, sign in enumerate((1, -1)):
            offset = torch.tensor([sign * 0.18 * math.cos(a), 0.0, -0.58 - sign * 0.075 * math.sin(a)])
            data.body_pos_w.torch[i, j] = data.root_pos_w.torch[i] + offset
    env._pedals.update(env)


def test_rotation_and_reset():
    env = make_env()
    turns = torch.zeros(2, 2)
    for i in range(103):
        step(env, math.tau * i / 50)
        turns += env._pedals.turn
    assert turns.tolist() == [[2, 2], [0, 0]]
    scores = pedal_scores(env, env.cfg.rewards, {})
    assert scores["pedal_motion"][0] > 0.99 and scores["pedal_alternate"][0] > 0.99
    assert scores["pedal_motion"][1] == 0 and scores["pedal_reverse"][1] > 0.99
    env._pedals.reset(torch.tensor([0]))
    assert not env._pedals.previous[0].any() and env._pedals.previous[1].any()
    for i in range(100):
        step(env, 0.5 * math.sin(i))
        assert not env._pedals.turn.any()


def test_contact_recovery():
    env = make_env()
    env.cfg.rewards.recovery_training = True
    state = env._pedals
    data = env._robot.data
    data.root_pos_w.torch[:, 2] = 0.25
    data.root_lin_vel_w.torch[:, 2] = 0.2
    force = env._contact_sensor.data.net_normal_forces_w_history.torch
    force[:, 0, 0, 2] = 50.0
    for i in range(10):
        step(env, i * 0.13)
    assert state.pushed.tolist() == [True, False]
    data.root_pos_w.torch[:, 2] = 0.78
    data.root_lin_vel_w.torch[:, 2] = 0.0
    for _ in range(99):
        step(env, 1.17)
    assert not state.stood.any()
    step(env, 1.17)
    assert state.stand_event.tolist() == [True, False]
    data.root_pos_w.torch[:, 0] = 1.1
    step(env, 1.17)
    assert not state.stand_event.any() and state.resume_event.tolist() == [True, False]
    step(env, 1.17)
    assert not state.resume_event.any()
    state.reset(torch.tensor([0]))
    assert not state.pushed.any() and not state.resumed.any()
