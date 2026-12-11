import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env_cfg import HumanoidGaitRlEnvCfg
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress


@pytest.mark.parametrize(
    ("level", "length", "timeout"),
    [(RaceLevel.LEVEL1, 12.0, 15), (RaceLevel.LEVEL2, 63.0, 50), (RaceLevel.LEVEL3, 110.655, 40)],
)
def test_track_geometry_and_speed_budget(level, length, timeout):
    track = RaceTrack(level, sprint_length=12, oval_length=63)
    assert track.length == pytest.approx(length, abs=0.001)
    assert track.timeout == timeout
    race = RaceProgress(track, 2, "cpu")
    assert float((race.ds / race.speed).sum()) < timeout
    start_yaw = torch.tensor([0.0, math.pi]) if level == RaceLevel.LEVEL2 else torch.zeros(2)
    commands = race.commands(torch.zeros(2, 2), start_yaw)
    assert torch.all(commands[:, 0] > 0) and torch.all(commands[:, 1] == 0)
    if level == RaceLevel.LEVEL1:
        default_track = RaceTrack()
        default_race = RaceProgress(default_track, 2, "cpu")
        expected_speed = 1.05 * default_track.length / 9.0
        torch.testing.assert_close(
            default_race.commands(torch.zeros(2, 2), torch.zeros(2))[:, 0], torch.full((2,), expected_speed)
        )
        manual = RaceProgress(track, 2, "cpu", speed=0.8)
        torch.testing.assert_close(manual.commands(torch.zeros(2, 2), torch.zeros(2))[:, 0], torch.full((2,), 0.8))
        assert commands[:, 2].abs().sum() == 0
    else:
        assert race.commands(torch.zeros(2, 2), start_yaw + math.pi)[:, 0].sum() == 0
        if level == RaceLevel.LEVEL2:
            default_race = RaceProgress(RaceTrack(level), 1, "cpu")
            assert default_race.speed[0].item() == pytest.approx(1.25 * 50.0 / (0.9 * 25.0))


def test_play_mode_shows_all_environments_and_enables_outcome_report():
    cfg = HumanoidGaitRlEnvCfg()
    cfg.scene.num_envs = 128
    assert cfg.sim.default_visualizer_cfg.max_visible_envs == 1
    cfg.play_mode()
    assert cfg.scene.num_envs == 128
    assert cfg.sim.default_visualizer_cfg.max_visible_envs is None
    assert cfg.report_play_outcomes
    assert cfg.observation_noise_model is None


@pytest.mark.parametrize("speed", [0.0, 1.6, 8.0])
def test_level2_scales_the_previous_straight_and_capped_bend_speeds(speed):
    track = RaceTrack(RaceLevel.LEVEL2)
    race = RaceProgress(track, 2, "cpu", speed=speed)
    center = track.center
    angle = np.unwrap(np.arctan2(*np.gradient(center, axis=0)[:, ::-1].T))
    old_cap = 0.88 / np.maximum(np.abs(np.gradient(angle, race.ds))[:-1], 0.001)
    old_profile = np.minimum(speed or track.length / (0.9 * 25), old_cap)

    for station_fraction, scale in ((0.0, 1.25), (0.25, 0.75), (0.5, 1.25), (0.75, 0.75)):
        station = station_fraction * track.length
        index = round(station / race.ds)
        assert race.speed[index].item() == pytest.approx(scale * old_profile[index])
        race.gate.fill_(max(0, math.ceil(station_fraction * len(race.gates)) - 1))
        point = torch.as_tensor(center[index], dtype=torch.float32)
        xy = point * torch.tensor([[1.0, 1.0], [-1.0, 1.0]])
        yaw = float(angle[index])
        cmd = race.commands(xy, torch.tensor([yaw, math.pi - yaw]))
        torch.testing.assert_close(cmd[:, 0], race.speed[index].expand(2))


def test_sprint_commands_steer_to_centerline_and_keep_pointing_forward_after_finish():
    track = RaceTrack(sprint_length=12.0)
    xy = torch.tensor(
        [[4.0, 0.0], [4.0, 0.6], [4.0, -0.6], [4.0, 0.0], [4.0, 0.0], [11.5, 0.1], [12.0, 0.0], [12.2, 0.6]]
    )
    yaw = torch.tensor([0.0, 0.0, 0.0, 3.0, math.tau - 0.25, 0.0, 0.0, 0.0])
    race = RaceProgress(track, len(xy), "cpu", speed=0.8)
    commands = race.commands(xy, yaw)

    correction = 2 * math.atan2(0.6, 1.5)
    end_correction = 2 * math.atan2(0.1, 0.5)
    torch.testing.assert_close(
        commands,
        torch.tensor(
            [
                [0.8, 0.0, 0.0],
                [0.8, 0.0, -correction],
                [0.8, 0.0, correction],
                [0.0, 0.0, -1.0],
                [0.8, 0.0, 0.5],
                [0.8, 0.0, -end_correction],
                [0.8, 0.0, 0.0],
                [0.8, 0.0, 0.0],
            ]
        ),
    )


def test_sprint_environment_refreshes_commands_from_each_worlds_local_pose():
    track = RaceTrack()
    origins = torch.tensor([[0.0, 0.0, 0.0], [15.0, 10.0, 0.0]])
    data = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=origins + torch.tensor([[3.0, 0.4, 0.8], [3.0, -0.4, 0.8]])),
        heading_w=SimpleNamespace(torch=torch.zeros(2)),
    )
    env = SimpleNamespace(
        track=track,
        race=RaceProgress(track, 2, "cpu", speed=0.8),
        _commands=torch.zeros(2, 3),
        _robot=SimpleNamespace(data=data),
        _terrain=SimpleNamespace(env_origins=origins),
    )
    env._position = lambda: HumanoidGaitRlEnv._position(env)
    HumanoidGaitRlEnv._update_commands(env)
    turn = 2 * math.atan2(0.4, 1.5)
    torch.testing.assert_close(env._commands, torch.tensor([[0.8, 0.0, -turn], [0.8, 0.0, turn]]))

    data.root_pos_w.torch[0] = origins[0] + torch.tensor([0.0, 0.0, 0.8])
    data.heading_w.torch[1] = -1.0
    HumanoidGaitRlEnv._update_commands(env)
    torch.testing.assert_close(env._commands, torch.tensor([[0.8, 0.0, 0.0], [0.0, 0.0, 1.0]]))


@pytest.mark.parametrize(("count", "counterclockwise"), [(1, 1), (4, 2), (5, 3)])
def test_level2_assigns_fixed_directions_by_environment_index(count, counterclockwise):
    race = RaceProgress(RaceTrack(RaceLevel.LEVEL2), count, "cpu")
    expected = torch.tensor([1.0] * counterclockwise + [-1.0] * (count - counterclockwise))
    torch.testing.assert_close(race.course_tangent[:, 0], expected)
    torch.testing.assert_close(race.spawn_quat[:, 2].square(), (expected < 0).float())
    before_reset = race.spawn_quat.clone()
    race.course_tangent[-1].zero_()
    race.gate[-1] = 1
    race.reset(torch.tensor([count - 1]))
    torch.testing.assert_close(race.course_tangent[:, 0], expected)
    torch.testing.assert_close(race.spawn_quat, before_reset)
    assert race.gate[-1] == 0


def test_level2_opposite_laps_have_matching_progress_and_mirrored_commands():
    track = RaceTrack(RaceLevel.LEVEL2, oval_length=53.7, width=3.0)
    race = RaceProgress(track, 2, "cpu")
    mirror = torch.tensor([[1.0, 1.0], [-1.0, 1.0]])
    np.testing.assert_allclose(track.center[::-1], track.center * [-1, 1], atol=1e-10)
    credited = torch.zeros(2)
    finishes = torch.zeros(2, dtype=torch.long)
    saw_turn = False
    for station in np.linspace(0.1, track.length + 0.1, 280):
        center, normal = track.frame(station)
        xy = torch.as_tensor(center, dtype=torch.float32) * mirror
        finishes += race.update(xy)
        credited += race.forward_progress
        yaw = math.atan2(-normal[0], normal[1])
        commands = race.commands(xy, torch.tensor([yaw, math.pi - yaw]))
        torch.testing.assert_close(commands[0], commands[1] * torch.tensor([1.0, 1.0, -1.0]), atol=2e-6, rtol=0.0)
        torch.testing.assert_close(race.course_tangent[0], race.course_tangent[1] * mirror[1])
        velocity = torch.tensor([normal[1], -normal[0]], dtype=torch.float32) * mirror
        assert ((race.course_tangent * velocity).sum(dim=1) > 0.99).all()
        saw_turn |= commands[0, 2].item() > 0.1
    assert saw_turn
    assert finishes.tolist() == [1, 1]
    torch.testing.assert_close(credited, torch.full((2,), track.length), atol=0.001, rtol=0.0)

    race.reset(torch.arange(2))
    for station in (-0.1, -1.0, 0.1, track.length - 2.0, 0.1):
        position = torch.as_tensor(track.frame(station)[0], dtype=torch.float32) * mirror
        assert not race.update(position).any()


@pytest.mark.parametrize("level", [RaceLevel.LEVEL2, RaceLevel.LEVEL3])
def test_ordered_lap_and_independent_reset(level):
    track = RaceTrack(level)
    race = RaceProgress(track, 2, "cpu")
    assert not race.update(torch.zeros(2, 2)).any()
    # World 1 remains at start as world 0 completes a full lap.
    results = []
    distance = torch.zeros(2)
    for s in np.arange(0.10, track.length + 0.2, 0.1):
        xy = np.stack([track.frame(s)[0], np.zeros(2)])
        results.append(race.update(torch.tensor(xy, dtype=torch.float32)).clone())
        distance += race.forward_progress
    result = torch.stack(results)
    assert result[:, 0].sum() == 1 and result[:, 1].sum() == 0
    torch.testing.assert_close(distance, torch.tensor([track.length, 0.0]), atol=0.001, rtol=0)
    race.reset(torch.tensor([0]))
    assert race.gate.tolist() == [0, 0]
    # Crossing the start stripe backwards or jumping to the last gate cannot finish.
    for s in (-0.1, -1.0, 0.1, track.length - 2.0, 0.1):
        assert not race.update(torch.tensor([track.frame(s)[0].tolist()] * 2)).any()


@pytest.mark.parametrize("level", [RaceLevel.LEVEL2, RaceLevel.LEVEL3])
def test_circuit_progress_does_not_credit_backtracking_or_reentry(level):
    track = RaceTrack(level)
    race = RaceProgress(track, 1, "cpu")
    for station, lateral, failed, expected in (
        (0.4, 0.0, False, 0.4),
        (0.2, 0.0, False, 0.0),
        (0.4, 0.0, False, 0.0),
        (0.7, 3.0, False, 0.0),
        (0.8, 0.0, False, 0.0),
        (1.0, 0.0, False, 0.2),
        (1.2, 0.0, True, 0.0),
        (1.4, 0.0, False, 0.2),
    ):
        point, normal = track.frame(station)
        xy = torch.as_tensor(point + lateral * normal, dtype=torch.float32)[None]
        assert not race.update(xy, torch.tensor([failed])).item()
        assert race.forward_progress.item() == pytest.approx(expected, abs=0.01)


def test_obstacles_and_friction_are_in_collision_asset():
    track = RaceTrack(RaceLevel.LEVEL3)
    stage = Usd.Stage.Open(track.usd_path())
    parts = {p.name.split("_")[0] for p in track.pieces if p.collision}
    assert {"Pillar", "Box", "Stair", "Rough", "Wave", "Hill", "Fence"} <= parts
    assert sum(p.name.startswith("Pillar") for p in track.pieces) == 5
    for material, friction in (("mud", 0.24), ("road", 1.0)):
        part = next(p for p in track.pieces if p.material == material and p.collision)
        prim = stage.GetPrimAtPath("/RaceTrack/" + part.name)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert len(UsdGeom.Mesh(prim).GetPointsAttr().Get()) == 8
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        assert UsdPhysics.MaterialAPI(bound.GetPrim()).GetDynamicFrictionAttr().Get() == pytest.approx(friction)
