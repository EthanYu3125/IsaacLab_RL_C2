"""Synthetic ankle paths and contact traces for bicycle training."""

import math
from collections import deque
from types import SimpleNamespace as NS

import torch

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import (
    HumanoidGaitRlEnv, PedalState, check_finite_batch, describe_pre_physics, handle_invalid_reward, place_drill_starts,
    CH_FRONT, CH_LEFT, CH_RIGHT, CURL, invalid_batch_limit, place_curl_starts, place_prone_starts, place_squat_starts,
    randomize_floor_yaw, sample_drill_kinds,
    variant_metrics,
)
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.rewards import (
    RewardsCfg, compute_rewards, configure_c2, level3_drill_mask, level3_fall_masks, level3_reset_mask, path_clearance,
    pedal_scores,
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
    env = NS(cfg=NS(rewards=cfg), track=NS(level=RaceLevel.LEVEL1), num_envs=2,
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
    down, failed = level3_fall_masks(height, up, True)
    assert down.tolist() == [False, True, True, False]
    assert torch.equal(down, failed)
    down, failed = level3_fall_masks(height, up, False)
    assert not failed.any()
    for dt in (0.01, 0.02):
        total = down.float() * cfg.fallen_time * dt * int(2 / dt)
        assert torch.allclose(total, torch.tensor([0.0, -8.0, -8.0, 0.0]))
    down, failed = level3_fall_masks(torch.ones(4), torch.ones(4), False)
    assert not down.any() and not failed.any()


def make_level3():
    env = make_env()
    env.track.level = RaceLevel.LEVEL3
    env._fallen = torch.zeros_like(env._failed)
    env._pelvis_clearance = torch.full((2,), 0.74)
    env.race.tangents = torch.tensor([[0.0, 1.0]])
    env.race.gate = torch.zeros(2, dtype=torch.long)
    env.cfg.rewards = RewardsCfg()
    env.cfg.rewards.pedal_b2 = True
    env._robot.data.heading_w = NS(torch=torch.zeros(2))
    return env


def make_reward_env():
    env = make_level3()
    env.cfg.forward_speed = 1.0
    data = env._robot.data
    data.root_ang_vel_w = data.root_ang_vel_b = NS(torch=torch.zeros(2, 3))
    data.joint_pos = data.default_joint_pos = NS(torch=torch.zeros(2, 4))
    data.joint_acc = NS(torch=torch.ones(2, 4))
    data.soft_joint_pos_limits = NS(torch=torch.zeros(2, 4, 2))
    env._robot.actuators = NS(applied_effort=NS(torch=torch.zeros(2, 4)))
    contact = env._contact_sensor.data
    contact.current_air_time = contact.current_contact_time = NS(torch=torch.zeros(2, 2))
    env._commands = torch.zeros(2, 3)
    env._actions = torch.ones(2, 4)
    env._previous_actions = torch.zeros_like(env._actions)
    env._round_hip_joint_ids = [0, 1, 2, 3]
    env._leg_torque_joint_ids = env._leg_acc_joint_ids = env._ankle_joint_ids = [0]
    env._hip_joint_ids = env._arm_joint_ids = env._finger_joint_ids = env._torso_joint_ids = [0]
    env._finished = torch.zeros_like(env._failed)
    env._position = lambda: data.root_pos_w.torch[:, :2]
    env.race.lane_speed = lambda xy, vel: (vel[:, 0], xy[:, 1].abs() <= 1.25)
    return env


def test_level4_fall_continues_until_timeout(monkeypatch):
    from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1 import env as env_module

    env = make_c2(0, variant="d0")
    env.track.level = RaceLevel.LEVEL4
    env.cfg.rewards.level3_gait_fraction = 0
    env._reset_on_fall = level3_reset_mask(2, "cpu", env.cfg.rewards)
    env._drill.zero_()
    env._drill_kind = torch.full((2,), -1)
    env._drill_steps = 400
    env._finish_seconds = torch.zeros(2)
    env._down_rays = torch.zeros(2, 1, 3)
    env._track_mesh = None
    env._robot.data.root_pos_w.torch[:, 2] = 0.25
    env.race.update = lambda xy: torch.zeros(2, dtype=torch.bool)
    monkeypatch.setattr(env_module, "raycast_mesh", lambda rays, *_: (torch.zeros_like(rays),))
    env._pedals = PedalState(env)
    env.episode_length_buf[:] = torch.tensor([500, env.max_episode_length])
    failed, timeout = HumanoidGaitRlEnv._get_dones(env)
    assert env._fallen.all() and not failed.any()
    assert timeout.tolist() == [False, True]
    step(env, 0)
    assert compute_rewards(env, env.cfg.rewards)["fallen_time"].all()


def test_single_drill_failure_and_repeat_guard():
    env = make_reward_env()
    env._drill = torch.tensor([False, True])
    env._drill_kind = torch.tensor([-1, 4])
    env._finish_seconds = torch.zeros(2)
    env.reset_buf = torch.zeros_like(env._drill)
    env.reset_time_outs = env._drill.clone()
    env.reset_terminated = torch.zeros_like(env._drill)
    env._robot.data.joint_vel = NS(torch=torch.zeros(2, 4))
    env._drill_steps = 400
    env._last_invalid_step = torch.full_like(env._drill_kind, -401)
    env._invalid_batch_limit = invalid_batch_limit(env.num_envs, env.cfg.rewards)
    env.common_step_counter = 167
    env._invalid_reset_count = 0
    env._invalid_recovery_count = 0
    reward = torch.tensor([1., math.nan])
    terms = {"termination": torch.zeros(2), "dof_acc_l2": reward.clone()}
    metrics = {"height": env._pelvis_clearance}
    handle_invalid_reward(env, reward, terms, metrics)
    assert reward.tolist() == [1., -4.] and torch.equal(sum(terms.values()), reward)
    assert env.reset_terminated.tolist() == [False, True]
    assert torch.equal(env.reset_buf, env.reset_terminated) and not env.reset_time_outs.any()
    assert metrics["height"][1] == 0 and env._pelvis_clearance[1] > 0
    assert env._invalid_reset_count == 1
    for step_id, values in ((168, [0., math.inf]), (900, [math.nan, 0.]), (901, [math.nan, math.nan])):
        env.common_step_counter = step_id
        try:
            handle_invalid_reward(env, torch.tensor(values), terms, metrics)
        except FloatingPointError as exc:
            assert "episode_steps" in str(exc) and "max_joint_acc" in str(exc)
        else:
            raise AssertionError("Repeated, race or multi-world failures must stop training")


def test_nonfinite_policy_boundary():
    for name, width in (("actions", 37), ("observations", 310)):
        batch = torch.zeros(2, width)
        check_finite_batch(name, batch)
        batch[1, 3] = math.nan
        try:
            check_finite_batch(name, batch)
        except FloatingPointError as exc:
            assert name in str(exc) and "[1, 3]" in str(exc)
        else:
            raise AssertionError("Invalid policy batches must stop training")


def test_level3_speed_bonus():
    env = make_reward_env()
    cfg = env.cfg.rewards
    env._commands[:, 0] = 1.0
    data = env._robot.data
    data.root_lin_vel_w.torch[:, 0] = torch.tensor([1.3, 2.2])
    step(env, 0.0)
    scores = compute_rewards(env, cfg, {})
    assert torch.all(env._commands[:, 0] == 1.0)
    assert scores["track_lin_vel_xy_exp"][0] == 1.0
    assert torch.allclose(scores["level3_forward_speed"], torch.tensor([1.3, 1.3]))
    assert not scores["level3_overspeed"].any()
    data.root_lin_vel_w.torch[:, 0] = torch.tensor([3.7, 5.0])
    cfg.level3_speed_cap = 3.7
    scores = compute_rewards(env, cfg, {})
    assert torch.allclose(scores["level3_forward_speed"], torch.tensor([1.3, 1.3]))
    assert torch.allclose(scores["level3_overspeed"], torch.tensor([0., 1.69]))
    env._fallen[0] = True
    data.root_pos_w.torch[1, 1] = 2.0
    assert not compute_rewards(env, cfg, {})["level3_forward_speed"].any()
    env._fallen.zero_()
    env._finished[0] = True
    data.root_pos_w.torch[1, 1] = 0.0
    data.root_lin_vel_w.torch[1, 0] = -2.0
    assert compute_rewards(env, cfg, {})["level3_forward_speed"].tolist() == [0.0, -1.0]


def test_level3_slowdowns_keep_original_targets():
    env = make_reward_env()
    for commands in (torch.tensor([0.65, 0.87]), torch.tensor([0.0, 0.5])):
        env._commands[:, 0] = commands
        env._robot.data.root_lin_vel_w.torch[:, 0] = commands
        step(env, 0.0)
        scores = compute_rewards(env, env.cfg.rewards, {})
        assert torch.equal(env._commands[:, 0], commands)
        assert torch.all(scores["track_lin_vel_xy_exp"] == 1)
        assert not scores["level3_forward_speed"].any()


def test_lane_speed_uses_local_direction():
    race = RaceProgress.__new__(RaceProgress)
    race.center = torch.tensor([[0., 0.], [4., 0.], [4., 4.], [0., 4.]])
    race.track = NS(width=2.5)
    race.ds = 4.0
    race.gates = race.center
    race.gate = torch.tensor([0, 1, 2])
    speed, inside = race.lane_speed(torch.tensor([[2., 0.], [4., 2.], [2., 6.]]),
                                    torch.tensor([[1., 2.], [1., 2.], [1., 2.]]))
    assert speed.tolist() == [1, 2, -1]
    assert inside.tolist() == [True, True, False]


def test_level3_commands_preserve_local_speed_and_heading_limits():
    race = RaceProgress.__new__(RaceProgress)
    race.track = NS(level=RaceLevel.LEVEL3)
    race.closed = True
    race.ds = 0.5
    race.center = torch.stack((torch.arange(24) * race.ds, torch.zeros(24)), dim=1)
    race.gates = race.center[3::4]
    race.gate = torch.tensor([0, 1, 2, 3])
    race.speed = torch.ones(24)
    race.speed[6] = 0.65
    race.speed[10] = 0.82
    xy = race.center[[2, 6, 10, 14]]
    cmd = race.commands(xy, torch.tensor([0., 0., 0., 1.2]))
    assert torch.allclose(cmd[:, 0], torch.tensor([1., 0.65, 0.82, 0.]))
    assert cmd[-1, 2] == -1


def test_level3_fallen_rewards():
    env = make_reward_env()
    env._fallen.fill_(True)
    env._failed[0] = True
    env._pelvis_clearance.fill_(0.25)
    step(env, 0.0)
    scores = compute_rewards(env, env.cfg.rewards, {})
    assert scores["termination"].tolist() == [1, 0]
    assert scores["fallen_time"].tolist() == [0, 1]
    assert scores["upright"].tolist() == [1, 0]
    assert torch.allclose(scores["action_rate_l2"], torch.tensor([4.0, 0.4]))
    assert torch.allclose(scores["dof_acc_l2"], torch.tensor([1.0, 0.2]))
    env._fallen.zero_()
    env._failed.zero_()
    env._pelvis_clearance.fill_(0.74)
    step(env, 0.0)
    scores = compute_rewards(env, env.cfg.rewards, {})
    assert scores["action_rate_l2"].tolist() == [4, 4]
    assert not scores["fallen_time"].any()


def test_drill_starts_and_cohorts():
    cfg = RewardsCfg()
    gait = level3_reset_mask(512, "cpu", cfg)
    drills = level3_drill_mask(512, "cpu", cfg)
    assert gait.sum() == 307 and drills.sum() == 102 and not (gait & drills).any()
    assert not level3_drill_mask(1, "cpu", cfg).any()
    cfg.level3_drill_replay = True
    assert level3_drill_mask(1, "cpu", cfg).all()
    pose = torch.zeros(6, 7)
    pose[:, 5:] = math.sqrt(0.5)
    joint = torch.ones(6, 6)
    for n in (0, 5):
        place_drill_starts(pose, joint, torch.arange(n), torch.arange(n), [0, 1], [2, 3], [4, 5])
    assert torch.allclose(pose[:, 3:].norm(dim=1), torch.ones(6))
    assert (joint[4, :2] == -1.5).all() and (joint[5] == 1).all()
    assert (pose[:4, 2] < 0.45).all() and pose[5, 2] == 0


def test_c2_curriculum_and_foot_clearance():
    cfg = RewardsCfg()
    cfg.c2_stage = 1
    configure_c2(cfg)
    assert cfg.level3_recovery_stand == 12 and RewardsCfg().level3_recovery_stand == 8
    ids = level3_drill_mask(512, "cpu", cfg).nonzero().flatten()
    kinds = sample_drill_kinds(ids, 512, cfg)
    assert len(ids) == 154 and (kinds == 5).sum() == 102 and (kinds >= 6).sum() == 52
    assert not level3_reset_mask(512, "cpu", cfg)[ids].any()
    cfg.c2_stage = 2
    cfg.c2_floor_share = 1.0
    assert (sample_drill_kinds(ids, 512, cfg) < 5).all()
    pose = torch.zeros(4, 7)
    pose[:, 5:] = math.sqrt(0.5)
    joints = torch.zeros(4, 6)
    for n in (0, 3):
        place_squat_starts(pose, joints, torch.arange(n), torch.arange(5, 5 + n), [0, 1], [2, 3], [4, 5], cfg)
    assert torch.allclose(pose[:, 3:].norm(dim=1), torch.ones(4))
    assert pose[0, 2] < 0.45 and (pose[1:3, 2] > 0.45).all() and not joints[3].any()
    pitch = 2 * torch.atan2(pose[:3, 4], pose[:3, 6])
    assert torch.allclose(joints[:3, ::2].sum(1) + pitch, torch.zeros(3), atol=1e-6)
    assert (joints[:3, 0] > -2.35).all() and (joints[:3, 2] < 2.54).all()


def make_c2(stage=1, balance_first=False, variant="base"):
    env = make_reward_env()
    env.max_episode_length = 7000
    cfg = env.cfg.rewards
    cfg.c2_stage = stage
    cfg.c2_balance_first = balance_first
    cfg.c_variant = variant
    configure_c2(cfg)
    env._drill = torch.tensor([True, False])
    env._control_history = deque(maxlen=4)
    env._robot.joint_names = ["hip", "knee", "ankle", "arm"]
    env._robot.data.joint_vel = NS(torch=torch.zeros_like(env._actions))
    env._torso_sensor_ids = [2]
    env._mass_properties = (torch.zeros(2, 3), torch.tensor([0.5, 0.5]))
    data = env._robot.data
    data.body_quat_w = NS(torch=data.root_quat_w.torch[:, None].expand(-1, 2, -1))
    if cfg.c_variant in ("ch", "d7"):
        env._hip_pitch_body_ids = [2, 3]
        env._torso_body_ids = [4]
        data.body_pos_w.torch = torch.zeros(2, 5, 3)
        data.body_quat_w.torch = data.root_quat_w.torch[:, None].expand(-1, 5, -1)
        env._mass_properties = (torch.zeros(5, 3), torch.tensor([0.5, 0.5, 0., 0., 0.]))
        env.race.pillar_boxes = torch.tensor([[[0., -0.16, 0.04], [1., -0.16, 0.04]],
                                              [[0.32, 0.16, 1.14], [1.32, 0.16, 1.14]]])
    data.root_lin_vel_w.torch.zero_()
    env._commands[:, 0] = 1.0
    forces = torch.zeros(2, 3, 3, 3)
    forces[:, 0, :2, 2] = 60
    env._contact_sensor.data.net_normal_forces_w_history.torch = forces
    env._pedals = PedalState(env)
    return env


def test_variants_select_only_the_balance_baseline():
    for name in ("cc", "cd", "ce", "cf", "cg", "ch"):
        cfg = make_c2(0, variant=name).cfg.rewards
        assert cfg.c2_stage == 2 and cfg.c2_balance_first
        assert cfg.recovery_balance == 6 and cfg.level3_recovery_resume == 6
        assert cfg.level3_drill_fraction == 0.25 and cfg.pillar_proximity == 0
    for stage, name in [(3, "cc"), (1, "cd"), (0, "cc+cd"), (1, "ce"), (3, "cf"), (0, "ce+cf"), (3, "cg")]:
        try:
            make_c2(stage, variant=name)
        except ValueError:
            continue
        raise AssertionError("invalid combined curriculum")


def test_d_variants_preserve_legacy_stages_and_d6_drills():
    for i, name in enumerate(("base", "cc", "cd", "ce", "cf", "cg", "ch", "d7")):
        cfg = make_c2(0, variant=f"D{i}").cfg.rewards
        assert cfg.c_variant == name and cfg.c2_balance_first and cfg.c2_stage == 2
        if i >= 6:
            kinds = sample_drill_kinds(torch.arange(384, 512), 512, cfg)
            assert [(kinds == k).sum().item() for k in (CH_LEFT, CH_RIGHT, CH_FRONT)] == [16, 16, 8]


def test_d7_local_speed_target_preserves_commands_and_slower_turns():
    env = make_c2(0, variant="d7")
    env._drill.zero_()
    data, cfg = env._robot.data, env.cfg.rewards
    data.root_pos_w.torch[:, 0] = torch.tensor([-0.7, -3.])
    data.root_lin_vel_w.torch[:, 0] = torch.tensor([0.50, 1.30])
    original = env._commands.clone()
    step(env, 0.)
    metrics = {}
    scores = compute_rewards(env, cfg, metrics)
    assert torch.equal(env._commands, original)
    assert torch.allclose(scores["track_lin_vel_xy_exp"], torch.ones(2))
    assert not scores["d7_pillar_hit"].any() and not any(k.startswith("cc_") for k in scores)
    assert variant_metrics(metrics, torch.arange(2))["d7_zone_mps"] == 0.5
    env._commands[:, 0] = 0.3
    data.root_lin_vel_w.torch[:, 0] = 0.3
    step(env, 0.)
    assert torch.allclose(compute_rewards(env, cfg, {})["track_lin_vel_xy_exp"], torch.ones(2))


def test_d7_same_body_contact_only_and_no_duplicate_hits():
    env = make_c2(0, variant="d7")
    env._drill.zero_()
    cfg, data = env.cfg.rewards, env._robot.data
    env._terrain.env_origins[1] = torch.tensor([100., 20., 2.])
    origins = env._terrain.env_origins
    env._position = lambda: data.root_pos_w.torch[:, :2] - origins[:, :2]
    data.root_pos_w.torch[:] = origins + torch.tensor([-0.30, 0., 0.74])
    data.body_pos_w.torch[:, 4] = origins + torch.tensor([-0.12, 0., 0.78])
    forces = env._contact_sensor.data.net_normal_forces_w_history.torch
    forces[:, 1, 2, 0] = -40  # Torso contact in recent physics history.
    data.body_pos_w.torch[0, 4, 1] = 1.1  # Wall, feet near pillar with vertical force only.
    step(env, 0.)
    metrics = {}
    scores = compute_rewards(env, cfg, metrics)
    assert (scores["d7_pillar_hit"] * cfg.d7_pillar_hit * env.step_dt).tolist() == [0., -0.5]
    assert variant_metrics(metrics, torch.arange(2))["d7_hit_rate"] == 0.5
    forces[:, 0, 0, 0] = -30  # Ankle contact, same pillar.
    step(env, 0.)
    assert env._pedals.pillars.hit.tolist() == [True, False]
    for _ in range(12):
        step(env, 0.)
        assert not env._pedals.pillars.hit.any()
    env._pedals.reset(torch.tensor([1]))
    step(env, 0.)
    assert env._pedals.pillars.hit.tolist() == [False, True]
    forces.zero_()
    for _ in range(10):
        step(env, 0.)
    forces[:, 0, 2, 0] = -20
    step(env, 0.)
    assert env._pedals.pillars.hit.tolist() == [False, True]


def test_d7_excludes_drills_and_recovery_but_counts_impact_on_fall():
    env = make_c2(0, variant="d7")
    env._fallen.fill_(True)
    env._robot.data.body_pos_w.torch[:, 4, 2] = 0.5
    forces = env._contact_sensor.data.net_normal_forces_w_history.torch
    forces[:, 0, 2, 0] = 25
    step(env, 0.)
    assert env._pedals.pillars.hit.tolist() == [False, True]
    env._robot.data.body_pos_w.torch[:, 4, 0] = 1.0
    step(env, 0.)
    assert not env._pedals.pillars.hit.any()
    env.race.pillar_boxes = None
    env._pedals = PedalState(env)
    step(env, 0.)
    assert not env._pedals.pillars.zone.any() and not env._pedals.pillars.hit.any()


def make_final_variant(name):
    env = make_c2(0, variant=name)
    env._drill.zero_()
    env.race.pillar_bounds = torch.tensor([[[0., -0.16]], [[0.32, 0.16]]])
    return env


def test_final_variants_use_d0_drills_and_isolate_rewards():
    ids = torch.arange(384, 512)
    original = make_final_variant("d0").cfg.rewards
    for name in ("d8", "d9", "d10"):
        env = make_final_variant(name)
        cfg = env.cfg.rewards
        assert cfg.c2_stage == 2 and cfg.c2_balance_first and cfg.level3_speed_cap == 4.5
        with torch.random.fork_rng(devices=[]):
            expected = sample_drill_kinds(ids, 512, original)
        assert torch.equal(sample_drill_kinds(ids, 512, cfg), expected)
        assert env._pedals.rise_times is not None
        step(env, 0)
        scores = compute_rewards(env, cfg, {})
        assert all(hasattr(cfg, k) for k in scores)
        assert not any(k.startswith(("cc_", "cf_", "cg_", "d7_")) for k in scores)
        assert ("d8_pillar_closing" in scores) == (name == "d8")
        assert ("d9_long_recovery" in scores) == (name == "d9")


def test_continuous_pillar_clearance_at_corner_hit_and_stationary():
    bounds = torch.tensor([[[0., 0.]], [[1., 1.]]])
    xy = torch.tensor([[-1., 1.], [2., 0.5], [-0.3, -0.4], [0.5, -1.], [0.5, 0.5]])
    v = torch.tensor([[3., 3.], [-10., 0.], [0., 0.], [0., 1.], [0., 0.]])
    expected = torch.tensor([math.sqrt(0.5), 0., 0.5, 0.6, 0.])
    assert torch.allclose(path_clearance(bounds, xy, v, 0.4)[:, 0], expected)


def test_d8_only_counts_dangerous_closing_speed():
    env = make_final_variant("d8")
    data, cfg = env._robot.data, env.cfg.rewards
    data.root_pos_w.torch[:, :2] = torch.tensor([[-0.6, 0.], [0.1, 0.3]])
    data.root_lin_vel_w.torch[:, 0] = 1.5
    step(env, 0)
    scores = compute_rewards(env, cfg, {})
    assert torch.allclose(scores["d8_pillar_closing"] * cfg.d8_pillar_closing, torch.tensor([-3., 0.]))
    assert torch.allclose(scores["level3_forward_speed"], torch.full((2,), 1.3))
    data.root_pos_w.torch[:, 0] = -0.2
    data.root_lin_vel_w.torch[:, 0] = torch.tensor([0.5, -2.0])
    assert not compute_rewards(env, cfg, {})["d8_pillar_closing"].any()
    data.root_pos_w.torch[:, 1] = 0.
    data.root_lin_vel_w.torch[:, 0] = 3.
    env.race.pillar_bounds = env.race.pillar_bounds.repeat(1, 2, 1)
    assert (compute_rewards(env, cfg, {})["d8_pillar_closing"] * cfg.d8_pillar_closing).tolist() == [-6.75] * 2
    env._drill[0] = True
    env._pedals.gait_scale[1] = 0
    assert not compute_rewards(env, cfg, {})["d8_pillar_closing"].any()


def test_d9_extra_cost_resets_after_each_recovery():
    env = make_final_variant("d9")
    state, cfg = env._pedals, env.cfg.rewards
    env._fallen.fill_(True)
    env._pelvis_clearance.fill_(0.25)
    step(env, 0.)
    for ages, expected in [([250, 375], [0., -1.]), ([500, 700], [-2., -2.])]:
        state.cf_age[:] = torch.tensor(ages)
        scores = compute_rewards(env, cfg, {})
        assert scores["fallen_time"].all()
        assert (scores["d9_long_recovery"] * cfg.d9_long_recovery).tolist() == expected
    env._fallen.zero_()
    env._pelvis_clearance.fill_(0.74)
    for _ in range(50):
        step(env, 0.)
    assert state.stood.all() and not state.cf_age.any()
    env._fallen.fill_(True)
    env._pelvis_clearance.fill_(0.25)
    env._finished[1] = True
    step(env, 0.)
    assert state.cf_age.tolist() == [1, 0]
    assert not compute_rewards(env, cfg, {})["d9_long_recovery"].any()


def test_d10_only_raises_clear_cruise_target():
    env = make_final_variant("d10")
    data, cfg = env._robot.data, env.cfg.rewards
    data.root_pos_w.torch[:, 0] = torch.tensor([-3., -2.])
    data.root_lin_vel_w.torch[:, 0] = 1.45
    step(env, 0)
    original = env._commands.clone()
    metrics = {}
    scores = compute_rewards(env, cfg, metrics)
    assert torch.equal(env._commands, original)
    assert torch.allclose(scores["level3_forward_speed"], torch.tensor([1.45, 1.3]))
    assert scores["track_lin_vel_xy_exp"][0] == 1 and scores["track_lin_vel_xy_exp"][1] < 1
    assert variant_metrics(metrics, torch.arange(2))["d10_straight_mps"] == 1.45
    data.root_pos_w.torch[:, 0] = -4.
    env._commands[0, 2] = 0.5
    env._commands[1, 0] = 0.65
    assert torch.allclose(compute_rewards(env, cfg, {})["level3_forward_speed"], torch.tensor([1.3, 0.]))
    env._commands.copy_(original)
    env._pedals.gait_scale[0] = 0.5
    env._drill[1] = True
    assert torch.allclose(compute_rewards(env, cfg, {})["level3_forward_speed"], torch.tensor([0.65, 1.3]))


def test_cc_braking_only_near_pillars_and_no_command_change():
    env = make_c2(0, variant="cc")
    env._drill.zero_()
    data, cfg = env._robot.data, env.cfg.rewards
    env.race.pillar_bounds = torch.tensor([[[0., -0.16]], [[0.32, 0.16]]])
    env.race.pillar_distances = lambda xy, v: RaceProgress.pillar_distances(env.race, xy, v)
    data.root_pos_w.torch[:, 0] = torch.tensor([-0.7, -3.])
    data.root_lin_vel_w.torch[:, 0] = 1.3
    original = env._commands.clone()
    step(env, 0)
    metrics = {}
    scores = compute_rewards(env, cfg, metrics)
    assert not any(k.startswith("cd_") for k in scores)
    assert torch.equal(env._commands, original)
    assert torch.allclose(scores["cc_pillar_overspeed"], torch.tensor([0.75**2, 0.]))
    assert scores["cc_pillar_approach"][0] > 0 and scores["cc_pillar_approach"][1] == 0
    assert torch.allclose(scores["level3_forward_speed"], torch.tensor([0., 1.3]))
    assert scores["track_lin_vel_xy_exp"][1] == 1
    zone = variant_metrics(metrics, torch.arange(2))
    assert zone["cc_zone_mps"] == 1.3 and zone["cc_risk_fraction"] == 1
    data.root_pos_w.torch[:, 0] = torch.tensor([-0.7, -1.4])
    data.root_lin_vel_w.torch[:, 0] = torch.tensor([0.55, 0.925])
    scores = compute_rewards(env, cfg, {})
    assert torch.allclose(scores["track_lin_vel_xy_exp"], torch.ones(2))
    assert torch.allclose(scores["cc_pillar_overspeed"], torch.zeros(2))
    data.root_lin_vel_w.torch[:, 0] = torch.tensor([-1., 3.])
    env._fallen[1] = True
    scores = compute_rewards(env, cfg, {})
    assert not scores["cc_pillar_approach"].any() and not scores["cc_pillar_overspeed"].any()
    env._commands[:, 0] = 0.
    data.root_lin_vel_w.torch.zero_()
    assert compute_rewards(env, cfg, {})["track_lin_vel_xy_exp"][0] == 1


def test_cd_prepares_while_supine_before_first_lift_only():
    env = make_c2(0, variant="cd")
    env._drill[:] = True
    cfg, state = env.cfg.rewards, env._pedals
    data = env._robot.data
    env.race.navigation_target = lambda xy: (None, torch.tensor([[1., 0.], [1., 0.]]))
    env._pelvis_clearance.fill_(0.25)
    env._fallen[:] = True
    # Same supine tilt, opposite Z rotations. Horizontal projection of local X vanishes.
    data.root_quat_w.torch[:] = torch.tensor([[0., -1., 0., 1.], [1., 0., 1., 0.]]) / math.sqrt(2)
    for _ in range(15):
        step(env, 0)
    scores = compute_rewards(env, cfg, {})
    assert not any(k.startswith("cc_") for k in scores)
    assert torch.allclose(scores["cd_heading_error"], torch.tensor([0., 1.]))
    # Both face the target at lift, but only world zero aligned beforehand.
    data.root_quat_w.torch[:] = torch.tensor([0., 0., 0., 1.])
    env._fallen.zero_()
    env._pelvis_clearance.fill_(0.70)
    step(env, 0)
    metrics = {}
    scores = compute_rewards(env, cfg, metrics)
    assert variant_metrics(metrics, torch.arange(2))["cd_prepared_rate"] == 0.5
    assert (scores["cd_unaligned_lift"] * cfg.cd_unaligned_lift * env.step_dt).tolist() == [0., -3.]
    for _ in range(24):
        step(env, 0)
        assert not state.heading.unaligned_lift.any()
    assert state.stand_event.all()
    scores = compute_rewards(env, cfg, {})
    assert (scores["cd_aligned_stand"] * cfg.cd_aligned_stand * env.step_dt).tolist() == [4., 0.]
    env._fallen[:] = True
    env._pelvis_clearance.fill_(0.25)
    for _ in range(6):
        step(env, 0)
    state.reset(torch.tensor([0]))
    assert state.heading.steps.tolist() == [0, 6]
    assert state.heading.low_seen.tolist() == [False, True]


def test_cd_yaw_sampling_is_local_and_preserves_horizontal_poses():
    pose = torch.zeros(5, 7)
    pose[:, 6] = 1
    rows = torch.tensor([1, 3])
    randomize_floor_yaw(pose, rows, 180)
    place_drill_starts(pose, torch.zeros(5, 6), rows, torch.tensor([0, 1]), [0, 1], [2, 3], [4, 5])
    assert torch.allclose(pose[:, 3:].norm(dim=1), torch.ones(5))
    assert (pose[[0, 2, 4], 6] == 1).all()
    assert torch.allclose(pose[rows, 3:5].square().sum(1), torch.full((2,), 0.5))


def test_ce_signed_width_rotates_with_heading_and_scores_only_landings():
    env = make_c2(0, variant="ce")
    env._drill.zero_()
    cfg, data = env.cfg.rewards, env._robot.data
    feet = data.body_pos_w.torch
    loads = env._contact_sensor.data.net_normal_forces_w_history.torch[:, 0, :2, 2]
    env._pedals.update(env)
    state = env._pedals.step_width
    assert not state.event.any()  # Initial stance.
    loads.zero_()
    env._pedals.update(env)
    data.heading_w.torch[1] = math.pi / 2
    feet[:, 0, :2] = torch.tensor([[0.45, 0.], [-0.18, 0.45]])
    loads.fill_(60)
    env._pedals.update(env)
    metrics = {}
    scores = compute_rewards(env, cfg, metrics)
    assert "cf_backward" not in scores
    assert torch.allclose(scores["ce_step_width"] * cfg.ce_step_width * env.step_dt, torch.tensor([-0.5, 0.]))
    rates = variant_metrics(metrics, torch.arange(2))
    assert torch.isclose(rates["ce_width_m"], torch.tensor(0.09))
    assert rates["ce_narrow_rate"] == 0.5 and rates["ce_cross_rate"] == 0
    env._pedals.update(env)
    assert not compute_rewards(env, cfg, {})["ce_step_width"].any()
    loads.zero_()
    env._pedals.update(env)
    feet[:, 0, :2] = torch.tensor([[0., -0.10], [-0.38, 0.]])
    loads.fill_(60)
    env._pedals.update(env)
    scores = compute_rewards(env, cfg, metrics)
    assert torch.allclose(scores["ce_step_width"] * cfg.ce_step_width * env.step_dt, torch.tensor([-1., -0.5]))
    rates = variant_metrics(metrics, torch.arange(2))
    assert rates["ce_cross_rate"] == rates["ce_wide_rate"] == 0.5


def test_ce_remembers_support_through_flight_but_not_reset_or_recovery():
    env = make_c2(0, variant="ce")
    env._drill.zero_()
    state = env._pedals.step_width
    loads = env._contact_sensor.data.net_normal_forces_w_history.torch[:, 0, :2, 2]
    loads[:, 1] = 0
    feet = env._robot.data.body_pos_w.torch
    feet[:, 0, 1] = 0.08
    env._pedals.update(env)
    loads.zero_()
    env._pedals.update(env)
    loads[:, 0] = 60
    env._pedals.update(env)
    assert not state.event.any()  # Same-foot tap.
    loads.zero_()
    env._pedals.update(env)
    env._pedals.reset(torch.tensor([0]))
    feet[:, 0, 1] = -0.3  # Swing position must not replace the last landing.
    feet[:, 1, 1] = -0.08
    loads[:, 1] = 60
    env._pedals.update(env)
    assert state.event.tolist() == [False, True] and torch.isclose(state.width[1], torch.tensor(0.16))
    env._fallen[0] = True
    env._commands[1, 0] = 0
    loads.fill_(60)
    env._pedals.update(env)
    assert not state.event.any() and not state.last.any()


def test_cf_only_penalizes_excess_reverse_along_track_after_grace():
    env = make_c2(0, variant="cf")
    cfg, data = env.cfg.rewards, env._robot.data
    env.race.lane_speed = lambda xy, vel: (vel[:, 1], torch.ones(2, dtype=torch.bool))
    data.heading_w.torch.fill_(math.pi)
    data.root_lin_vel_w.torch[:, :2] = torch.tensor([[2., -1.], [-2., 1.]])
    env._fallen.fill_(True)
    env._pelvis_clearance.fill_(0.24)
    for _ in range(15):
        step(env, 0.)
        assert not env._pedals.cf_active.any()
    step(env, 0.)
    metrics = {}
    scores = compute_rewards(env, cfg, metrics)
    assert "ce_step_width" not in scores and scores["fallen_time"].all()
    assert torch.allclose(scores["cf_backward"] * cfg.cf_backward, torch.tensor([-7.2, 0.]))
    rates = variant_metrics(metrics, torch.arange(2))
    assert rates["cf_backward_mps"] == rates["cf_reverse_fraction"] == 0.5
    data.root_lin_vel_w.torch[:, 1] = torch.tensor([-5., -0.10])
    step(env, 0.)
    assert (compute_rewards(env, cfg, {})["cf_backward"] * cfg.cf_backward).tolist() == [-12., 0.]
    env._pedals.reset(torch.tensor([0]))
    assert env._pedals.cf_active.tolist() == [False, True]


def test_cf_restarts_grace_after_standing_and_excludes_squat_only():
    env = make_c2(0, variant="cf")
    state = env._pedals
    env._fallen[1] = True
    env._pelvis_clearance[:] = torch.tensor([0.56, 0.25])
    for _ in range(20):
        step(env, 0.)
    assert state.cf_active.tolist() == [False, True]
    env._fallen.zero_()
    env._pelvis_clearance[1] = 0.56
    step(env, 0.)
    assert state.cf_active[1]
    env._pelvis_clearance[1] = 0.74
    for _ in range(25):
        step(env, 0.)
    assert state.stood[1] and not state.cf_active.any() and not state.cf_age.any()
    env._fallen[1] = True
    env._pelvis_clearance[1] = 0.25
    step(env, 0.)
    assert state.cf_age[1] == 1 and not state.cf_active.any()


def test_cg_releases_ground_motion_and_scales_supported_reverse():
    env = make_c2(0, variant="cg")
    cfg, data = env.cfg.rewards, env._robot.data
    data.root_lin_vel_w.torch[:, 0] = -1
    env._fallen.fill_(True)
    env._pelvis_clearance.fill_(0.24)
    for _ in range(16):
        step(env, 0.)
    metrics = {}
    scores = compute_rewards(env, cfg, metrics)
    assert "cf_backward" not in scores and scores["fallen_time"].all()
    assert metrics["cf_frames"].all() and not scores["cg_backward"].any()
    env._fallen.zero_()
    env._pelvis_clearance[:] = torch.tensor([0.525, 0.60])
    step(env, 0.)
    cost = compute_rewards(env, cfg, {})["cg_backward"] * cfg.cg_backward
    assert torch.allclose(cost, torch.tensor([-3.6, -7.2]))
    data.projected_gravity_b.torch[:, 2] = torch.tensor([-0.50, -0.65])
    step(env, 0.)
    cost = compute_rewards(env, cfg, {})["cg_backward"] * cfg.cg_backward
    assert torch.allclose(cost, torch.tensor([0., -3.6]))
    data.projected_gravity_b.torch[:, 2] = -1
    loads = env._contact_sensor.data.net_normal_forces_w_history.torch[:, 0]
    loads[0, 2, 2] = 60  # Torso on ground.
    loads[1, :2, 2] = 0  # No foot support.
    step(env, 0.)
    assert not compute_rewards(env, cfg, {})["cg_backward"].any()


def test_cg_counts_each_stand_and_tracks_unfinished_recovery_separately():
    env = make_c2(0, variant="cg")
    env._drill.zero_()
    state = env._pedals
    times = state.rise_times
    for fallen_steps in (26, 76):
        env._fallen.fill_(True)
        env._pelvis_clearance.fill_(0.24)
        for _ in range(fallen_steps):
            step(env, 0.)
        env._fallen.zero_()
        env._pelvis_clearance.fill_(0.74)
        for _ in range(25):
            step(env, 0.)
        assert not state.cf_active.any()
    assert times.count.tolist() == [2, 2]
    assert times.steps[1, :2].tolist() == [50, 100]
    state.reset(torch.tensor([0]))
    assert not times.steps[0].any() and times.count.tolist() == [0, 2]
    state.cf_age[:] = torch.tensor([501, 250])
    extras = {}
    times.log(env, extras, torch.arange(2), state.cf_age)
    assert extras["Metrics/cg_rise_count"] == 2 and extras["Metrics/cg_unfinished"] == 2
    assert extras["Metrics/cg_timeout_over_10s"] == 1
    assert extras["Metrics/cg_rise_mean_s"] == 1.5
    assert torch.isclose(extras["Metrics/cg_rise_p90_s"], torch.tensor(1.90))
    assert torch.isclose(extras["Metrics/cg_rise_p95_s"], torch.tensor(1.95))
    assert extras["Metrics/cg_over_5s_rate"] == extras["Metrics/cg_over_10s_rate"] == 0.25
    env._finished.fill_(True)
    step(env, 0.)
    assert not state.cf_age.any() and times.count.tolist() == [0, 2]
    extras = {}
    times.log(env, extras, torch.tensor([0]), state.cf_age)
    assert extras["Metrics/cg_rise_count"] == 0 and "Metrics/cg_rise_p95_s" not in extras


def test_cg_rejects_empty_transition_ranges():
    for low, high in [("cg_start_height", "c2_stand_height"), ("cg_start_up", "c2_dynamic_up")]:
        cfg = RewardsCfg()
        cfg.c_variant = "cg"
        setattr(cfg, low, getattr(cfg, high))
        try:
            configure_c2(cfg)
        except ValueError as exc:
            assert "C.g" in str(exc)
        else:
            raise AssertionError("zero-length ramp")


def test_ch_prone_cohorts_are_stable_and_replay_cycles_only_in_drill_mode():
    cfg = make_c2(0, variant="ch").cfg.rewards
    ids = level3_drill_mask(512, "cpu", cfg).nonzero().flatten()
    kinds = sample_drill_kinds(ids, 512, cfg)
    assert len(ids) == 128 and level3_reset_mask(512, "cpu", cfg).sum() == 307
    assert [(kinds == k).sum().item() for k in (CH_LEFT, CH_RIGHT, CH_FRONT, CURL)] == [16, 16, 8, 19]
    assert (kinds < 5).sum() == 18 and ((kinds >= 5) & (kinds < CURL)).sum() == 51
    selected = kinds >= CH_LEFT
    assert torch.equal(sample_drill_kinds(ids[selected].flip(0), 512, cfg), kinds[selected].flip(0))
    assert not level3_drill_mask(1, "cpu", cfg).any()
    cfg.level3_drill_replay = True
    assert level3_drill_mask(1, "cpu", cfg).all()
    previous = torch.tensor([-1])
    for kind in (CH_LEFT, CH_RIGHT, CH_FRONT, CH_LEFT):
        previous = sample_drill_kinds(torch.tensor([0]), 1, cfg, previous)
        assert previous.item() == kind


def test_ch_pelvis_faces_down_while_torso_turns_independently():
    cfg = make_c2(0, variant="ch").cfg.rewards
    rows = torch.tensor([3, 0, 2])
    kinds = torch.tensor([CH_LEFT, CH_RIGHT, CH_FRONT])
    pose, joints = torch.zeros(4, 7), torch.ones(4, 12)
    pose[:, 5:] = torch.tensor([math.sin(0.4), math.cos(0.4)])
    original = pose.clone()
    for subset in (rows[:0], rows):
        place_prone_starts(pose, joints, subset, kinds[:len(subset)], [0, 10, 1, 11], [2, 3], [4, 5, 6, 7], [8], cfg)
    assert torch.equal(pose[1], original[1]) and joints[1].eq(1).all()
    assert torch.allclose(pose[rows, 3:].norm(dim=1), torch.ones(3))
    assert (pose[rows, 2] == cfg.ch_height_m).all()
    x, y, z, w = pose[rows, 3:].unbind(1)
    assert torch.allclose(2 * (w * y - x * z), torch.full_like(x, math.sin(math.radians(105))))
    assert torch.allclose(z / w, torch.full_like(z, math.tan(0.4)))
    assert joints[rows, :2].eq(cfg.ch_hip_rad).all() and joints[rows, 2:4].eq(cfg.ch_knee_rad).all()
    assert (joints[rows, 10] == cfg.ch_hip_roll_rad).all() and (joints[rows, 11] == -cfg.ch_hip_roll_rad).all()
    assert cfg.ch_hip_rad < -1.9 and cfg.ch_knee_rad > 2.2 and cfg.ch_hip_roll_rad > 0
    assert not joints[rows, 4:8].any() and joints[:, 9].eq(1).all()
    left, right, front = torch.rad2deg(joints[rows, 8])
    assert 60 <= left <= 90 and -90 <= right <= -60 and abs(front) <= 10


def test_ch_keeps_c3_rewards_and_samples_pose_after_impact():
    env, base = make_c2(0, variant="ch"), make_c2(2, True)
    env._robot.data.body_pos_w.torch[:, env._hip_pitch_body_ids] = torch.tensor([[0.02, 0., -0.58], [-0.06, 0., -0.58]])
    for sim in (env, base):
        sim._fallen.fill_(True)
        sim._pelvis_clearance.fill_(0.22)
        sim._robot.data.projected_gravity_b.torch[:] = torch.tensor([1., 0., 0.])
        sim._robot.data.joint_pos.torch[:, 0] = torch.tensor([1., -1.])
        sim._robot.data.root_lin_vel_w.torch[:, 0] = -1.
        for _ in range(15):
            step(sim, 0.)
        sim._robot.data.joint_pos.torch.zero_()
        sim._robot.data.body_pos_w.torch[:, 2:] = 0
        step(sim, 0.)
    pose = env._pedals.settled_pose
    assert torch.allclose(pose[:, 0], torch.rad2deg(torch.tensor([1., -1.]))) and pose[:, 1].eq(1).all()
    assert torch.allclose(pose[:, 2:], torch.tensor([[0.16, 0.12], [0.16, 0.12]]))
    scores = compute_rewards(env, env.cfg.rewards, {})
    standard = compute_rewards(base, base.cfg.rewards, {})
    assert scores.keys() == standard.keys() and all(torch.equal(scores[k], standard[k]) for k in scores)
    assert all(getattr(env.cfg.rewards, k) == getattr(base.cfg.rewards, k) for k in scores)
    extras = {}
    env._pedals.rise_times.log(env, extras, torch.tensor([1]), env._pedals.cf_age)
    assert extras["Metrics/ch_unfinished"] == 1 and "Metrics/cg_unfinished" not in extras
    env._pedals.reset(torch.tensor([0]))
    assert not pose[0].any() and pose[1, 0] < 0


def test_c22_fixed_cohorts_and_weights():
    for stage in (2, 3):
        cfg = make_c2(stage).cfg.rewards
        gait = level3_reset_mask(512, "cpu", cfg)
        drills = level3_drill_mask(512, "cpu", cfg)
        assert gait.sum() == 307 and (~gait & ~drills).sum() == 77
        ids = drills.nonzero().flatten()
        kinds = sample_drill_kinds(ids, 512, cfg)
        assert (kinds < 5).sum() == 77 and (kinds == 5).sum() == 34 and (kinds > 5).sum() == 17
        assert torch.equal(sample_drill_kinds(ids[::3], 512, cfg) < 5, kinds[::3] < 5)
        assert (cfg.recovery_balance, cfg.recovery_stable_hold, cfg.recovery_angular_damping) == (4, 5, -0.25)
    assert make_c2().cfg.rewards.recovery_balance == 3


def test_balance_first_curl_cohort_and_partial_reset():
    cfg = make_c2(2, True).cfg.rewards
    ids = level3_drill_mask(512, "cpu", cfg).nonzero().flatten()
    kinds = sample_drill_kinds(ids, 512, cfg)
    assert (kinds == CURL).sum() == 19 and (kinds < 5).sum() == 58
    assert ((kinds >= 5) & (kinds < CURL)).sum() == 51
    assert torch.equal(sample_drill_kinds(ids[::4], 512, cfg) == CURL, kinds[::4] == CURL)
    assert not level3_drill_mask(1, "cpu", cfg).any()
    cfg.level3_drill_replay = True
    assert sample_drill_kinds(torch.tensor([0]), 1, cfg).item() == CURL
    race = RaceProgress(RaceTrack("LEVEL3", 2.5, 10, 50), 6, "cpu", 1.0)
    origins = torch.arange(18).reshape(6, 3).float()
    pose, joints = torch.zeros(3, 7), torch.ones(3, 8)
    rows, worlds = torch.tensor([0, 2]), torch.tensor([5, 1])
    for subset in (rows[:0], rows):
        place_curl_starts(pose, joints, subset, worlds[:len(subset)], origins, race,
                          [0, 1], [2, 3], [4, 5, 6, 7], cfg)
    assert not pose[1].any() and joints[1].eq(1).all()
    assert torch.allclose(pose[rows, 3:].norm(dim=1), torch.ones(2))
    assert (pose[rows, 2] == cfg.c2_curl_height_m).all()
    assert (joints[rows, :2] == cfg.c2_curl_hip).all() and (joints[rows, 2:4] == cfg.c2_curl_knee).all()
    assert not joints[rows, 4:].any()
    gate = race.gate[worlds]
    assert (race.gate > 0).sum() == 2 and ((gate / len(race.gates) - 0.89).abs() < 0.01).all()
    xy = pose[rows, :2] - origins[worlds, :2]
    assert torch.allclose(xy, race.previous[worlds])
    assert torch.allclose((xy - race.gates[gate - 1]).norm(dim=1), torch.full((2,), 0.85))
    assert not race.update(race.previous.clone()).any()
    assert torch.equal(gate, race.gate[worlds])


def test_balance_first_corrective_steps_pause_and_resume_distance():
    env = make_c2(2, True)
    state, cfg = env._pedals, env.cfg.rewards
    forces = env._contact_sensor.data.net_normal_forces_w_history.torch
    data = env._robot.data
    for i in range(40):
        forces[0, 0, :2, 2] = 60 if i % 5 == 4 else 0
        step(env, 0)
    assert state.stand_event.tolist() == [True, False] and state.stability.dynamic[0]
    assert state.pause_steps.tolist() == [25, 0] and state.balance[0] > 0
    data.root_lin_vel_w.torch[:, 0] = 1.3
    for _ in range(25):
        data.root_pos_w.torch[0, 1] += 0.05
        step(env, 0)
        assert state.gait_scale.tolist() == [0, 1] and not state.resume_event.any()
    terms = compute_rewards(env, cfg, {})
    assert torch.allclose(terms["recovery_rush"], torch.tensor([0.25, 0.0]))
    assert terms["track_lin_vel_xy_exp"].tolist() == [0, 1]
    assert torch.allclose(terms["level3_forward_speed"], torch.tensor([0., 1.3]))
    assert all(hasattr(cfg, key) and torch.isfinite(value).all() for key, value in terms.items())
    for i in range(50):
        step(env, 0)
        assert abs(state.gait_scale[0] - (i + 1) / 50) < 1e-5
        assert not state.resume_event.any() and not state.rush.any()
    data.root_pos_w.torch[0, 1] += 1.1
    step(env, 0)
    assert state.resume_event.tolist() == [True, False]


def test_balance_first_refall_restarts_pause_without_bonus():
    env = make_c2(2, True)
    state = env._pedals
    for _ in range(40):
        step(env, 0)
    assert state.stand_event[0] and not state.stability.dynamic.any()
    env._fallen[0] = True
    env._pelvis_clearance[0] = 0.25
    env._robot.data.root_lin_vel_w.torch[0, 0] = 3
    step(env, 0)
    assert state.refall_event[0] and not state.pause_steps.any() and not state.rush.any()
    env._fallen[0] = False
    env._pelvis_clearance[0] = 0.74
    for _ in range(25):
        step(env, 0)
        assert not state.stand_event.any() and not state.refall_event.any()
    assert state.pause_steps[0] == 25 and state.rush[0] == 1
    state.reset(torch.tensor([0]))
    assert not state.pause_steps.any() and state.gait_scale.eq(1).all()


def test_c22_running_stand_and_stability_events():
    env = make_c2(2)
    state, cfg = env._pedals, env.cfg.rewards
    forces = env._contact_sensor.data.net_normal_forces_w_history.torch
    env._robot.data.projected_gravity_b.torch[0, 2] = -0.82
    for i in range(40):
        forces[0, 0, :2, 2] = 60 if i % 5 == 4 else 0
        env._robot.data.root_pos_w.torch[0, 1] += 0.02
        step(env, 0)
        assert state.stand_event.tolist() == [i == 39, False]
    assert state.stability.dynamic[0] and not state.recovering[0]
    assert state.gait_scale[0] == 0
    rewards = []
    for i in range(1, 106):
        forces[0, 0, :2, 2] = 60 if i % 5 == 0 else 0
        env._robot.data.root_pos_w.torch[0, 1] += 0.025
        step(env, 0)
        if state.stability_events.any():
            terms = compute_rewards(env, cfg, {})
            value = sum(terms[key][0] * getattr(cfg, key) * env.step_dt for key in
                        ("recovery_stable_05s", "recovery_stable_1s", "recovery_stable_2s"))
            rewards.append((i, round(value.item(), 4)))
    assert rewards == [(25, 2), (50, 3), (100, 5)]
    assert state.resumed[0] and state.gait_scale[0] == 1
    env._fallen[0] = True
    env._pelvis_clearance[0] = 0.25
    step(env, 0)
    assert not state.refall_event.any() and state.recovering[0]


def test_c22_rejects_flight_reverse_and_torso_contact():
    env = make_c2(2)
    state = env._pedals
    env._robot.data.projected_gravity_b.torch[:, 2] = -0.82
    forces = env._contact_sensor.data.net_normal_forces_w_history.torch
    for i in range(100):
        forces[0, 0, :2, 2] = 0 if i < 35 else 60
        forces[0, 0, 2, 2] = 50 if i >= 65 else 0
        env._robot.data.root_pos_w.torch[0, 1] += -0.1 if 35 <= i < 65 else 0.1
        step(env, 0)
        assert not state.stood.any()


def test_c22_static_stand_refall_and_reset():
    env = make_c2(2)
    state, cfg = env._pedals, env.cfg.rewards
    env._drill[:] = True
    for _ in range(40):
        step(env, 0)
    assert state.stand_event.all() and not state.stability.dynamic.any()
    for _ in range(49):
        step(env, 0)
    env._fallen[0] = True
    env._pelvis_clearance[0] = 0.25
    step(env, 0)
    assert state.refall_event.tolist() == [True, False]
    penalty = pedal_scores(env, cfg, {})["recovery_refall_2s"] * cfg.recovery_refall_2s * env.step_dt
    assert penalty.tolist() == [-5, 0] and not state.stability_events[0].any()
    env._fallen[0] = False
    env._pelvis_clearance[0] = 0.74
    for _ in range(105):
        step(env, 0)
        assert not state.refall_event.any() and not state.stability_events[0].any() and not state.stand_event.any()
    assert not state.recovering.any() and state.stability.earned[0].tolist() == [True, False, False]
    extras = {}
    state.stability.log(env, extras, "drill", torch.arange(2))
    assert extras["Metrics/drill_stable_2s"] == extras["Metrics/drill_refell_2s"] == 0.5
    state.reset(torch.tensor([0]))
    assert not state.stability.history[0].any() and not state.stability.refell.any()
    assert not state.stability.earned[0].any() and state.stability.earned[1].all()


def test_c22_finish_counts_exclude_falls_after_finish():
    env = make_c2(2)
    env._drill.zero_()
    env._finish_seconds = torch.tensor([0., 94.])
    env.common_step_counter = 7000
    env._finished[1] = True
    env._fallen[:] = True
    env._pelvis_clearance[:] = 0.2
    step(env, 0)
    extras = {}
    env._pedals.stability.log_race(env, extras, torch.arange(2))
    assert extras["Metrics/race_finish_rate"] == 0.5 and extras["Metrics/race_fell"] == 1
    assert extras["Metrics/race_finish_seconds_sum"] == 94.
    assert extras["Metrics/race_finish_rate_after_fall"] == 0
    env._finished[0] = True
    env._finish_seconds[0] = 110.
    env._pedals.stability.log_race(env, extras, torch.arange(2))
    assert extras["Metrics/race_finish_seconds_sum"] == 204.
    assert extras["Metrics/race_finished_after_fall"] == extras["Metrics/race_finish_rate_after_fall"] == 1


def test_c2_hold_gait_and_second_fall():
    env = make_c2()
    cfg, state = env.cfg.rewards, env._pedals
    env._pelvis_clearance[0] = 0.56
    for _ in range(90):
        step(env, 0.0)
    assert state.recovery_trial.tolist() == [True, False] and not state.stood.any()
    assert state.best_hold.tolist() == [25, 0] and not state.hold_gain.any()
    assert state.high_steps.tolist() == [75, 0] and not state.high_errors.any()
    assert state.balance_paid[0] <= cfg.c2_balance_budget_s and not state.balance.any()
    env._robot.data.root_lin_vel_w.torch[:, 0] = 1.3
    scores = compute_rewards(env, cfg, {})
    assert scores["fallen_time"].tolist() == [1, 0]
    assert scores["track_lin_vel_xy_exp"].tolist() == [0, 1]
    assert torch.allclose(scores["level3_forward_speed"], torch.tensor([0., 1.3]))
    assert all(hasattr(cfg, key) and torch.isfinite(value).all() for key, value in scores.items())
    env._robot.data.root_lin_vel_w.torch.zero_()
    env._pelvis_clearance[0] = 0.65
    for _ in range(25):
        step(env, 0.0)
    assert state.stand_event.tolist() == [True, False] and state.gait_scale[0] == 0
    step(env, 0.0)
    assert 0 < state.gait_scale[0] < 1
    for _ in range(25):
        step(env, 0.0)
    assert state.gait_scale[0] == 1
    env._fallen[0] = True
    env._pelvis_clearance[0] = 0.2
    step(env, 0.0)
    assert state.gait_scale[0] == 0 and state.recovering[0]
    env._fallen[0] = False
    env._pelvis_clearance[0] = 0.65
    for _ in range(25):
        step(env, 0.0)
        assert not state.stand_event.any()
    env._robot.data.root_pos_w.torch[0, 1] = 1.1
    step(env, 0.0)
    assert state.resume_event.tolist() == [True, False]
    state.reset(torch.tensor([0]))
    assert not state.best_hold.any() and not state.balance_paid.any() and (state.gait_scale == 1).all()
    assert not state.high_steps.any() and not state.high_errors.any()


def test_c2_push_requires_sustained_vertical_load_and_free_torso():
    env = make_c2()
    forces = env._contact_sensor.data.net_normal_forces_w_history.torch[:, 0]
    forces[0, :2, 2] = 0
    forces[0, :2, 0] = 90
    env._pelvis_clearance[0] = 0.3
    env._robot.data.root_lin_vel_w.torch[0, 2] = 0.3
    for _ in range(16):
        step(env, 0.0)
    env._pelvis_clearance[0] += 0.01
    step(env, 0.0)
    assert not env._pedals.pushed.any()
    forces[0, :, 2] = 50
    for _ in range(4):
        env._pelvis_clearance[0] += 0.01
        step(env, 0.0)
    assert not env._pedals.pushed.any()
    forces[0, 2, 2] = 0
    for i in range(3):
        env._pelvis_clearance[0] += 0.01
        step(env, 0.0)
        assert bool(env._pedals.push_event[0]) == (i == 2)


def make_guard_env(stage=2):
    env = make_c2(stage)
    env.cfg.action_scale = 0.5
    env._reset_on_fall = torch.zeros_like(env._drill)
    env._drill_kind = torch.tensor([7, -1])
    env._finish_seconds = torch.zeros(2)
    env.reset_buf = torch.zeros_like(env._drill)
    env.reset_time_outs = torch.zeros_like(env._drill)
    env.reset_terminated = torch.zeros_like(env._drill)
    env._drill_steps = 400
    env._last_invalid_step = torch.full_like(env._drill_kind, -401)
    env._invalid_batch_limit = invalid_batch_limit(env.num_envs, env.cfg.rewards)
    env._invalid_reset_count = 0
    env._invalid_recovery_count = 0
    env.common_step_counter = 57497
    env.episode_length_buf[0] = 2
    env._peak_speed = torch.zeros(2)
    env._hip_metric_sums = {}
    env._episode_sums = {}
    env._error_vel_xy_sum = torch.zeros(2)
    env._error_vel_yaw_sum = torch.zeros(2)
    return env


def test_c2_invalid_physics_preserves_trace_and_isolates_only_failed_drill():
    env = make_guard_env(stage=1)
    data = env._robot.data
    actions = torch.zeros_like(env._actions)
    for value in (91., 3., -143.741):
        actions[0, 1] = value
        data.joint_vel.torch[0, 2] = value / 2
        HumanoidGaitRlEnv._pre_physics_step(env, actions)
    assert torch.allclose(env._processed_actions, actions * 0.5)
    data.joint_vel.torch[0] = math.nan
    data.joint_acc.torch[0] = math.nan
    data.root_lin_vel_w.torch[0] = math.nan
    env._pelvis_clearance[0] = math.nan
    trace = describe_pre_physics(env, torch.tensor([0]))
    assert "91.000" not in trace and "nan" not in trace
    assert trace.index("a=knee/3.000") < trace.index("a=knee/-143.741")
    assert "dq=ankle/" in trace
    reward = HumanoidGaitRlEnv._get_rewards(env)
    assert reward[0] == -4 and torch.isfinite(reward).all()
    assert env.reset_buf.tolist() == [True, False] and env._invalid_reset_count == 1
    assert all(torch.isfinite(x).all() for x in (*env._episode_sums.values(), *env._hip_metric_sums.values(),
                                                 env._error_vel_xy_sum, env._error_vel_yaw_sum))


def test_c22_detects_runaway_before_nan_without_clipping():
    env = make_guard_env()
    data = env._robot.data
    env.common_step_counter = 2406
    env.episode_length_buf[1] = 2406
    data.root_lin_vel_w.torch[1, 0] = 9.399
    data.root_ang_vel_w.torch[1, 0] = 53.123
    data.joint_vel.torch[1, 1] = 116.6
    actions = torch.zeros_like(env._actions)
    actions[1, 3] = -58.442
    HumanoidGaitRlEnv._pre_physics_step(env, actions)
    assert torch.equal(env._processed_actions, actions * 0.5)
    # Post-step state is the next pre-physics sample in the supplied trace.
    data.root_lin_vel_w.torch[1, 0] = 21.253
    data.root_ang_vel_w.torch[1, 0] = 108.445
    data.joint_vel.torch[1, 1] = 149.371
    reward = HumanoidGaitRlEnv._get_rewards(env)
    assert reward[1] == -4 and torch.isfinite(reward).all()
    assert env.reset_terminated.tolist() == [False, True] and torch.equal(env.reset_buf, env.reset_terminated)
    assert env._invalid_reset_count == 0 and env._invalid_recovery_count == 1
    assert not env.reset_time_outs.any() and env._failed.tolist() == [False, True]
    assert data.root_lin_vel_w.torch[1, 0] == 21.253
    for key, total in env._episode_sums.items():
        assert total[1] == (-4 if key == "termination" else 0)


def test_c22_recovery_nan_fallback_and_fail_fast():
    env = make_guard_env()
    env.common_step_counter = 2409
    data = env._robot.data
    data.root_lin_vel_w.torch[1] = math.nan
    data.root_ang_vel_w.torch[1] = math.nan
    data.joint_vel.torch[1] = math.nan
    data.joint_acc.torch[1] = math.nan
    env._pelvis_clearance[1] = math.nan
    reward = HumanoidGaitRlEnv._get_rewards(env)
    assert reward[1] == -4 and env._invalid_recovery_count == 1
    assert all(torch.isfinite(x).all() for x in (*env._episode_sums.values(), *env._hip_metric_sums.values(),
                                                 env._error_vel_xy_sum, env._error_vel_yaw_sum))
    for mode in ("repeat", "gait", "replay", "multiple"):
        env = make_guard_env()
        if mode == "repeat":
            env._last_invalid_step[1] = env.common_step_counter - 400
        elif mode == "gait":
            env._reset_on_fall[1] = True
        elif mode == "replay":
            env.num_envs = 1
        bad = torch.tensor([math.nan if mode == "multiple" else 0.0, math.nan])
        try:
            handle_invalid_reward(env, bad, {"termination": bad.clone()}, {})
        except FloatingPointError:
            assert not env.reset_buf.any()
        else:
            raise AssertionError(mode)


def test_invalid_repeat_window_tracks_each_world_across_resets():
    env = make_guard_env()
    env._drill[:] = True
    env._drill_kind[:] = torch.tensor([7, 4])
    for step_id, world in ((30842, 0), (30843, 1), (31242, 0), (31243, 0)):
        env.common_step_counter = step_id
        env.reset_buf.zero_()
        env._failed.zero_()
        reward = torch.ones(2)
        reward[world] = math.nan
        try:
            rejected = handle_invalid_reward(env, reward, {"termination": torch.zeros(2)}, {})
        except FloatingPointError as exc:
            assert step_id == 31242 and "stop=repeat" in str(exc) and "previous_steps=[30842]" in str(exc)
            assert not env.reset_buf.any() and env._invalid_reset_count == 2
        else:
            assert step_id != 31242 and rejected.tolist() == [world]
            assert reward[world] == -4 and reward[1 - world] == 1
            assert env.reset_buf.sum() == 1 and env.reset_buf[world]
    assert env._last_invalid_step.tolist() == [31243, 30843]
    assert env._invalid_reset_count == 3 and env._invalid_recovery_count == 0


def test_invalid_mixed_batch_and_atomic_stop():
    env = make_guard_env()
    env.num_envs = 512
    cfg = env.cfg.rewards
    env._invalid_batch_limit = invalid_batch_limit(env.num_envs, cfg)
    assert env._invalid_batch_limit == 6
    env._drill = level3_drill_mask(512, "cpu", cfg)
    env._reset_on_fall = level3_reset_mask(512, "cpu", cfg)
    env._drill_kind = torch.where(env._drill, 4, -1)
    env._last_invalid_step = torch.full_like(env._drill_kind, -401)
    env._finish_seconds = torch.ones(512)
    env._pelvis_clearance = torch.ones(512)
    env.episode_length_buf = torch.full((512,), 43)
    env._actions = torch.zeros(512, 4)
    for key in ("reset_buf", "reset_terminated", "reset_time_outs", "_failed", "_finished"):
        setattr(env, key, torch.zeros(512, dtype=torch.bool))
    for key in ("root_lin_vel_w", "root_ang_vel_w", "joint_vel", "joint_acc"):
        setattr(env._robot.data, key, NS(torch=torch.zeros(512, 3)))
    # Reproduce the recorded velocity guard with a finite reward.
    affected = [310, 311, 386, 387, 388]
    env._robot.data.root_lin_vel_w.torch[affected] = torch.tensor([-3.496, 9.676, 18.420])
    env._robot.data.root_ang_vel_w.torch[affected, 0] = 80.762
    reward = torch.ones(512)
    terms = {"termination": torch.zeros(512), "other": reward.clone()}
    metrics = {"speed": reward.clone()}
    ids = handle_invalid_reward(env, reward, terms, metrics)
    assert ids.tolist() == affected and torch.equal(reward, sum(terms.values()))
    assert reward[ids].eq(-4).all() and reward[~env.reset_buf].eq(1).all()
    assert env.reset_buf.sum() == 5 and env.reset_terminated[ids].all() and metrics["speed"][ids].eq(0).all()
    assert env._invalid_reset_count == 3 and env._invalid_recovery_count == 2
    env.reset_buf.zero_()
    env.common_step_counter += 1
    last = env._last_invalid_step.clone()
    for worlds, reason in (([312, 388], "repeat"), ([1, 390], "protected_world"),
                           ([390, 391, 392, 393, 394, 395], "simultaneous")):
        mask = torch.zeros(512, dtype=torch.bool)
        mask[worlds] = True
        try:
            handle_invalid_reward(env, reward, terms, metrics, mask)
        except FloatingPointError as exc:
            assert f"stop={reason}" in str(exc)
            assert not env.reset_buf.any() and torch.equal(last, env._last_invalid_step)
            assert env._invalid_reset_count == 3 and env._invalid_recovery_count == 2
        else:
            raise AssertionError(reason)


def test_c22_speed_guard_requires_both_signals():
    for stage in (1, 2):
        env = make_guard_env(stage)
        data = env._robot.data
        data.root_lin_vel_w.torch[:, 0] = torch.tensor([21.253, 10.604])
        data.root_ang_vel_w.torch[:, 0] = torch.tensor([53.123, 141.56])
        if stage == 1:
            data.root_lin_vel_w.torch[1, 0] = 60.819
        HumanoidGaitRlEnv._get_rewards(env)
        assert not env.reset_buf.any()


def test_c2_timed_push_only_for_running_non_drills():
    env = make_c2()
    env.cfg.rewards.c2_stage = 3
    env.cfg.action_scale = 0.5
    env._reset_on_fall = torch.zeros_like(env._drill)
    env.episode_length_buf.fill_(400)
    writes = []
    env._robot.write_root_velocity_to_sim_index = lambda **kwargs: writes.append(kwargs)
    for step_id, scale in ((0, 1), (399, 1), (400, 0.5), (400, 1)):
        env.episode_length_buf.fill_(step_id)
        env._pedals.gait_scale[1] = scale
        HumanoidGaitRlEnv._pre_physics_step(env, env._actions)
    assert len(writes) == 1 and writes[0]["env_ids"].tolist() == [1]
    velocity = writes[0]["root_velocity"]
    assert 0.3 <= velocity[0, :2].norm() <= 0.9 and not velocity[0, 2:].any()


def test_level3_mixed_recovery():
    env = make_level3()
    cfg = env.cfg.rewards
    assert not level3_reset_mask(1, "cpu", cfg).any()
    mask = level3_reset_mask(2, "cpu", cfg)
    assert mask.tolist() == [True, False]
    state = env._pedals
    data = env._robot.data
    env._contact_sensor.data.net_normal_forces_w_history.torch[:, 0, 0, 2] = 50
    step(env, 0.0)
    assert not state.recovery_trial.any()
    env._pelvis_clearance.fill_(0.25)
    env._fallen.fill_(True)
    env._failed[:] = mask
    step(env, 0.0)
    assert state.recovery_trial.tolist() == [False, True]
    data.projected_gravity_b.torch[:, 2] = 0
    for _ in range(math.ceil(cfg.recovery_settle_s / env.step_dt) - 1):
        step(env, 0.0)
    assert not state.push_event.any() and not state.up_gain.any()
    data.projected_gravity_b.torch[:, 2] = -1
    data.root_lin_vel_w.torch[:, 2] = 0.3
    env._pelvis_clearance.fill_(0.35)
    step(env, 0.0)
    scores = pedal_scores(env, cfg, {})
    assert torch.allclose(scores["recovery_push"] * env.step_dt, torch.tensor([0.0, 1.0]))
    assert torch.allclose(scores["recovery_lift"] * env.step_dt, torch.tensor([0.0, 0.10]))
    assert state.crossed[1].tolist() == [True, False, False]
    assert state.up_gain.tolist() == [0, 1]
    step(env, 0.0)
    assert not state.push_event.any() and not state.lift.any()
    assert not state.up_gain.any() and not state.crossed.any()
    env._pelvis_clearance.fill_(0.25)
    step(env, 0.0)
    env._pelvis_clearance.fill_(0.5)
    step(env, 0.0)
    assert state.crossed[1].tolist() == [False, True, False]
    assert torch.allclose(state.push_gain, torch.tensor([0., 0.15]))
    env._fallen.zero_()
    env._failed.zero_()
    env._pelvis_clearance.fill_(0.74)
    data.root_lin_vel_w.torch[:, 2] = 0
    for _ in range(math.ceil(cfg.level3_stand_seconds / env.step_dt)):
        step(env, 0.0)
    assert state.stand_event.tolist() == [False, True]
    data.root_pos_w.torch[:, 0] = 2
    step(env, 0.0)
    assert not state.resume_event.any() and not state.stand_event.any()
    data.root_pos_w.torch[:, 1] = 1.1
    step(env, 0.0)
    assert state.resume_event.tolist() == [False, True]
    step(env, 0.0)
    assert not state.resume_event.any()
    state.reset(torch.tensor([1]))
    assert not state.recovery_trial.any() and not state.stood.any() and not state.resumed.any()


def test_level3_pedal_gate_follows_heading():
    env = make_level3()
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
