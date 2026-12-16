"""Synthetic ankle paths and contact traces for bicycle training."""

import math
from types import SimpleNamespace as NS

import torch

from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import PedalState
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.rewards import (
    RewardsCfg, level3_fall_masks, pedal_scores,
)


def make_env():
    def field(*shape):
        return NS(torch=torch.zeros(2, *shape))

    cfg = NS(pedal_x_m=0.18, pedal_z_m=0.075, pedal_center_z_m=-0.58, pedal_hz=1.0, pedal_b2=False, recovery_training=False)
    data = NS(root_pos_w=field(3), root_quat_w=field(4), body_pos_w=field(2, 3), root_lin_vel_w=field(3),
              body_lin_vel_w=field(2, 3), projected_gravity_b=field(3))
    data.root_quat_w.torch[:, 3] = 1.0
    data.root_lin_vel_w.torch[:, 0] = 1.2
    data.projected_gravity_b.torch[:, 2] = -1.0
    contact = NS(net_normal_forces_w_history=field(3, 2, 3))
    env = NS(cfg=NS(rewards=cfg), track=NS(level=NS(name="LEVEL1")), num_envs=2,
             device="cpu", step_dt=0.02, _robot=NS(data=data),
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


def test_level3_falls_and_recovery():
    cfg = RewardsCfg()
    height = torch.tensor([0.74, 0.44, 0.74, 0.45])
    up = torch.tensor([1.0, 1.0, 0.49, 0.5])
    down, failed = level3_fall_masks(height, up, cfg.level3_reset_on_fall)
    assert down.tolist() == [False, True, True, False]
    assert torch.equal(down, failed)
    down, failed = level3_fall_masks(height, up, False)
    assert not failed.any()
    for dt in (0.01, 0.02):
        total = down.float() * cfg.fallen_time * dt * int(2 / dt)
        assert torch.allclose(total, torch.tensor([0.0, -8.0, -8.0, 0.0]))
    down, failed = level3_fall_masks(torch.ones(4), torch.ones(4), False)
    assert not down.any() and not failed.any()


def test_level3_pedal_gate_follows_heading():
    env = make_env()
    env.track.level.name = "LEVEL3"
    env._fallen = torch.zeros_like(env._failed)
    env.cfg.rewards.pedal_b2 = True
    data = env._robot.data
    data.heading_w = NS(torch=torch.tensor([math.pi / 2, math.pi]))
    data.root_lin_vel_w.torch[:, :2] = torch.tensor([[0.0, 1.2], [-1.2, 0.0]])
    step(env, 0.0)
    env._pedals.delta.fill_(math.tau * env.step_dt)
    env._pedals.radius.fill_(1.0)
    env._pedals.unit.zero_()
    for fallen in (False, True):
        env._fallen[1] = fallen
        scores = pedal_scores(env, env.cfg.rewards, {})
        assert torch.allclose(scores["pedal_motion"], torch.tensor([1.0, float(not fallen)]))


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
    state.fallen_start[0] = True
    data.root_pos_w.torch[:, 2] = 0.25
    data.root_lin_vel_w.torch[:, 2] = 0.2
    force = env._contact_sensor.data.net_normal_forces_w_history.torch
    force[:, 0, 0, 2] = 50.0
    for i in range(10):
        step(env, i * 0.13)
    assert state.pushed.tolist() == [True, False]
    data.root_pos_w.torch[:, 2] = 0.78
    data.root_lin_vel_w.torch[:, 2] = 0.0
    step(env, 1.17)
    assert state.launch_event.tolist() == [True, False]
    for _ in range(9):
        step(env, 1.17)
    assert state.land_event.tolist() == [True, False]
    for _ in range(89):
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


def test_b2_milestones_and_partial_reset():
    env = make_env()
    cfg = env.cfg.rewards
    cfg.pedal_b2 = True
    names = ("pedal_quarter", "pedal_half", "pedal_three_quarters", "pedal_turn", "pedal_pair")
    totals = torch.zeros(2, len(names))
    for i in range(103):
        step(env, math.tau * i / 50)
        scores = pedal_scores(env, cfg, {})
        totals += torch.stack([scores[k] for k in names], dim=1) * env.step_dt
    assert torch.allclose(totals[0], torch.full((5,), 2.0), atol=1e-4)
    assert not totals[1].any()
    env._pedals.reset(torch.tensor([1]))
    assert env._pedals.turn_counts.tolist() == [[2, 2], [0, 0]]
    assert not env._pedals.rate[1].any()
    env._pedals.reset(torch.tensor([0]))
    for i in range(18):
        step(env, 0.1 * i)
    for i in range(12):
        step(env, 1.4 if i % 2 == 0 else 1.8)
        assert not env._pedals.milestone[0].any()


def test_b2_unilateral_motion_and_push_switch():
    env = make_env()
    cfg = env.cfg.rewards
    cfg.pedal_b2 = True
    state = env._pedals
    feet = env._robot.data.body_pos_w.torch
    force = env._contact_sensor.data.net_normal_forces_w_history.torch
    for i in range(55):
        a = math.tau * i / 50
        feet[:, 0] = torch.tensor([0.18 * math.cos(a), 0.0, -0.58 - 0.075 * math.sin(a)])
        feet[:, 1] = torch.tensor([-0.18, 0.0, -0.58])
        force[:, 0, 0, 2] = 50.0
        state.update(env)
        scores = pedal_scores(env, cfg, {})
        assert not scores["pedal_pair"].any() and not scores["pedal_alternate"].any()
        assert not state.push_switch.any()
    assert (scores["pedal_rate_gap"] > 0).all()
    force.zero_()
    force[:, 0, 1, 2] = 50.0
    step(env, math.pi + 0.1)
    step(env, math.pi + 0.2)
    assert state.push_switch[0]
    step(env, math.pi + 0.3)
    assert not state.push_switch[0]


def test_supine_cohort_and_impact():
    env = make_env()
    cfg = env.cfg.rewards
    cfg.recovery_training = True
    state = env._pedals
    pose = torch.zeros(2, 7)
    pose[:, 2] = 0.78
    pose[:, 6] = 1.0
    ids = torch.arange(2)
    state.sample_starts(ids, pose, env._terrain.env_origins, 0.0)
    assert not state.fallen_start.any() and (pose[:, 2] == 0.78).all()
    state.sample_starts(ids, pose, env._terrain.env_origins, 1.0)
    assert (pose[:, 2] == 0.36).all() and torch.allclose(pose[:, 3:].norm(dim=1), torch.ones(2))
    data = env._robot.data
    data.root_pos_w.torch[:, 2] = 0.25
    data.root_lin_vel_w.torch[:, 2] = 0.4
    env._contact_sensor.data.net_normal_forces_w_history.torch[:, 0, 0, 2] = 50
    env.episode_length_buf[:] = 5
    step(env, 0)
    assert not state.pushed.any()
    env.episode_length_buf[:] = 30
    step(env, 0)
    assert state.pushed.all()
    data.root_pos_w.torch[0, 2] += 0.20
    step(env, 0)
    scores = pedal_scores(env, cfg, {})
    assert scores["recovery_launch"][0] > 0 and not state.launched[1]
    assert not scores["pedal_motion"].any()
    data.root_lin_vel_w.torch[:, 2] = -2.0
    step(env, 0)
    assert state.impact[0] > 0 and not state.impact[1]
    assert not state.launch_event.any()
    state.reset(torch.tensor([0]))
    assert not state.launched.any() and state.pushed.tolist() == [False, True]
    for _ in range(32):
        step(env, 0)
    data.root_pos_w.torch[1, 2] += 0.3
    step(env, 0)
    assert not state.launched[1]
