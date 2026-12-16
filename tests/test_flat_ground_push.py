"""Exercise flat-road eligibility and the policy-step push schedule."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv, PushRecovery
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress

pytestmark = pytest.mark.unit


def test_push_samples_each_world_and_clears_after_five_steps(monkeypatch):
    env = HumanoidGaitRlEnv.__new__(HumanoidGaitRlEnv)
    count = 7
    env._push_duration_steps = 5
    env._push_force_w = torch.zeros(count, 1, 3)
    env.cfg = SimpleNamespace(action_scale=0.5)
    env._torso_body_id = 1
    env._commands = torch.tensor([[0.4, 0.0, 0.0]] * count)
    env._commands[6].zero_()
    road = torch.tensor([True, True, True, False, True, True, True])
    env.race = SimpleNamespace(can_receive_push=lambda: road)
    env._failure_active = torch.zeros(count, dtype=torch.bool)
    support = torch.ones(count, 2, dtype=torch.bool)
    support[5] = False
    env._touchdowns = SimpleNamespace(support=support)
    velocity = torch.tensor([[0.4, 0.0, 0.0]] * count)
    velocity[4].zero_()
    actions = torch.zeros(count, 37)
    calls = []
    env._robot = SimpleNamespace(
        data=SimpleNamespace(
            default_joint_pos=SimpleNamespace(torch=actions),
            root_lin_vel_w=SimpleNamespace(torch=velocity),
        ),
        set_joint_position_target_index=lambda **kwargs: None,
        instantaneous_wrench_composer=SimpleNamespace(
            add_forces_and_torques_index=lambda **kwargs: calls.append(kwargs | {"forces": kwargs["forces"].clone()})
        ),
    )
    draws = torch.tensor([[0.1, 0.0, 0.5], [0.1, 0.25, 0.8], [0.3, 0.0, 0.5]] + [[0.1, 0.0, 0.5]] * 4)
    monkeypatch.setattr(torch, "rand_like", lambda _: draws)

    for step in range(49, 57):
        env.common_step_counter = step - 1
        env._pre_physics_step(actions)
        env._apply_action()
    assert len(calls) == 5
    expected = torch.zeros(count, 1, 3)
    expected[0, 0, 0] = 150
    expected[1, 0, 1] = 180
    expected[5, 0, 0] = 150
    for call in calls:
        assert call["body_ids"] == [1] and call["is_global"]
        torch.testing.assert_close(call["forces"], expected, atol=1e-4, rtol=0.0)
    assert not env._push_force_w.any()

    env.common_step_counter = 99
    env._pre_physics_step(actions)
    assert env._push_force_w.any()
    road[[0, 5]] = False
    env._failure_active[1] = True
    env.common_step_counter = 100
    env._pre_physics_step(actions)
    assert not env._push_force_w.any()
    road[0] = True
    env._failure_active[1] = False
    env.common_step_counter = 101
    env._pre_physics_step(actions)
    assert not env._push_force_w.any()

    env._push_force_w = None
    env.common_step_counter = 149
    env._pre_physics_step(actions)
    env._apply_action()
    assert len(calls) == 5


def test_push_recovery_only_pays_on_fifth_upright_unforced_step():
    recovery = PushRecovery(5, "cpu")
    upright = torch.zeros(5, dtype=torch.bool)
    exposed = torch.tensor([True, True, True, False, True])
    for _ in range(5):
        recovery.update(exposed, upright)
        assert not recovery.awarded.any()

    recovery.reset(torch.tensor([4]))
    recovery.update(upright, upright)
    recovery.update(upright, torch.tensor([False, True, False, False, False]))
    recovery.update(upright, upright)
    recovery.update(upright, upright)
    assert not recovery.awarded.any()
    recovery.update(upright, torch.tensor([False, False, True, False, False]))
    assert recovery.awarded.tolist() == [True, False, False, False, False]
    recovery.update(upright, upright)
    assert not recovery.awarded.any()


def test_sprint_pushes_use_the_actual_lane_width():
    race = RaceProgress(RaceTrack(), 4, "cpu", lane_widths=[2.0, 3.0, 2.5, 2.5])
    positions = torch.tensor([[2.0, 1.2], [2.0, 1.2], [-0.2, 0.0], [10.2, 0.0]])
    race.record_sprint_progress(positions, torch.zeros(4, dtype=torch.bool))
    assert race.on_flat_road().tolist() == [False, True, False, False]


@pytest.mark.parametrize("level", [RaceLevel.LEVEL2, RaceLevel.LEVEL3])
def test_push_road_mask_only_excludes_pillars_on_assigned_routes(level):
    track = RaceTrack(level)
    race = RaceProgress(track, 2, "cpu")
    # Sample an ordinary bend on the oval or the ordinary straight before the hill on Level 3.
    stations = [(track.length * 0.15, True)] if level == RaceLevel.LEVEL2 else [(2.0, True)]
    if level == RaceLevel.LEVEL3:
        stations += [
            (float(np.mean(bounds)), True) for bounds in (*track.raised_sections.values(), *track.surface_bends)
        ]
        stations += [(float(np.mean(bounds)), False) for bounds in track.pillar_section_bounds]
    for station, flat in stations:
        reverse_travel = station if level == RaceLevel.LEVEL2 else track.length - station
        travel = torch.tensor([station, reverse_travel])
        race.gate[:] = (travel * len(race.gates) / track.length).long()
        point = track.frame(station)[0]
        clockwise_point = point * [-1, 1] if level == RaceLevel.LEVEL2 else point
        xy = race.center.new_tensor(np.stack([point, clockwise_point]))
        race.update(xy)
        assert race.can_receive_push().tolist() == [flat, flat]
