import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from newton import ShapeFlags
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from isaaclab_newton.physics.newton_manager import NewtonManager

from Miislab_humanoid_gait_RL.assets.race_track import (
    TERRAIN_HEIGHT_SCALES,
    TERRAIN_SECTIONS,
    RaceLevel,
    RaceTrack,
    sample_terrain_profiles,
)
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env_cfg import (
    HumanoidGaitRlEnvCfg,
    RaceCollisionPipelineCfg,
)
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress


@pytest.mark.parametrize(
    ("level", "length", "timeout"),
    [(RaceLevel.LEVEL1, 12.0, 15), (RaceLevel.LEVEL2, 63.0, 50), (RaceLevel.LEVEL3, 110.655, 140)],
)
def test_track_geometry_and_speed_budget(level, length, timeout):
    track = RaceTrack(level, sprint_length=12, oval_length=63)
    assert track.length == pytest.approx(length, abs=0.001)
    assert track.timeout == timeout
    race = RaceProgress(track, 2, "cpu")
    assert float((race.ds / race.speed).sum()) < timeout
    start_yaw = 2 * torch.atan2(race.spawn_quat[:, 2], race.spawn_quat[:, 3])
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
    assert not cfg.level3_speed_randomization
    assert not cfg.level3_terrain_randomization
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


@pytest.mark.unit
@pytest.mark.parametrize("speed", [0.0, 1.6, 8.0])
def test_level3_scales_previous_speed_at_the_same_world_stations_in_both_directions(speed):
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu", speed=speed)
    angle = np.unwrap(np.arctan2(*np.gradient(track.center, axis=0)[:, ::-1].T))
    curvature = np.abs(np.gradient(angle, race.ds))[:-1]
    cap = 0.88 / np.maximum(curvature, 0.001)
    station_fraction = track.stations[:-1] / track.length
    pillars = (station_fraction > 0.275) & (station_fraction < 0.32)
    bends = curvature >= 0.15
    factor = np.where(pillars, 0.65, 1.0)
    cruise = track.length / 36.0
    while np.sum(race.ds / np.minimum(cruise * factor, cap)) > 36.0:
        cruise *= 1.04
    previous = np.minimum((speed or cruise) * factor, cap)
    expected = previous * np.where(pillars, 0.50, np.where(bends, 0.75, 1.0)) * 0.60
    expected *= np.where(pillars | ~bends, 1.20, 1.0)
    np.testing.assert_allclose(race.speed.numpy(), expected, rtol=1e-6)

    inside_pillars = (track.stations[:-1] > track.pillar_starts[0]) & (
        track.stations[:-1] < track.pillar_starts[-1] + track.pillar_depth
    )
    pillar = np.flatnonzero(inside_pillars)[0]
    bend = np.flatnonzero(bends & (station_fraction > 0.4))[0]
    straight = np.flatnonzero(~bends & ~pillars)[1]
    for index in (pillar, bend, straight):
        fraction = station_fraction[index]
        race.gate[:] = torch.tensor([math.ceil(s * len(race.gates)) - 1 for s in (fraction, 1 - fraction)])
        xy = torch.as_tensor(track.center[index], dtype=torch.float32).expand(2, -1)
        yaw = torch.tensor([angle[index], angle[index] + math.pi], dtype=torch.float32)
        torch.testing.assert_close(race.commands(xy, yaw)[:, 0], race.speed[index].expand(2))


def test_level3_brakes_three_metres_before_each_direction_enters_the_pillars():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu")
    first, last = track.pillar_starts[0], track.pillar_starts[-1] + track.pillar_depth

    def command_at(distance):
        stations = [first - distance, last + distance]
        travel = torch.tensor([stations[0], track.length - stations[1]])
        race.gate[:] = (travel / track.length * len(race.gates)).floor().long()
        points, normals = zip(*(track.frame(station) for station in stations), strict=True)
        xy = torch.as_tensor(np.stack(points), dtype=torch.float32)
        yaw = torch.as_tensor([math.atan2(-n[0], n[1]) for n in normals], dtype=torch.float32)
        yaw[1] += math.pi
        return race.commands(xy, yaw)[:, 0]

    assert (command_at(3.01) > 0.0).all()
    assert not race.pillar_slow_zone.any()
    command_at(2.99)
    assert race.pillar_slow_zone.all()
    approach = command_at(2.5)
    indices = torch.tensor([round((first - 2.5) / race.ds), round((last + 2.5) / race.ds)])
    assert (approach < race.speed[indices]).all()
    assert (command_at(0.01) <= approach).all()
    command_at(-(last - first) - 0.01)
    assert not race.pillar_slow_zone.any()


def test_level3_speed_is_sampled_per_world_at_reset_and_fixed_for_the_episode():
    count = 8
    track = RaceTrack(RaceLevel.LEVEL3)
    nominal = RaceProgress(track, count, "cpu")
    randomized = RaceProgress(track, count, "cpu", randomize_speed=True)
    ids = torch.arange(count)
    xy = torch.zeros(count, 2)
    yaw = 2 * torch.atan2(nominal.spawn_quat[:, 2], nominal.spawn_quat[:, 3])
    expected = nominal.commands(xy, yaw)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        randomized.reset(ids)
        first = randomized.commands(xy, yaw)
        nominal.reset(ids)
        torch.testing.assert_close(nominal.commands(xy, yaw), expected)
        torch.testing.assert_close(randomized.commands(xy, yaw), first)
        ratio = first[:, 0] / expected[:, 0]
        assert ((ratio >= 0.6) & (ratio <= 1.4)).all()
        assert ratio.unique().numel() == count
        torch.testing.assert_close(first[:, 1:], expected[:, 1:])
        randomized.reset(ids[:1])
        next_command = randomized.commands(xy, yaw)
        assert next_command[0, 0] != first[0, 0]
        torch.testing.assert_close(next_command[1:], first[1:])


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


@pytest.mark.parametrize("level", [RaceLevel.LEVEL2, RaceLevel.LEVEL3])
def test_off_center_robots_receive_only_forward_and_turn_commands(level):
    track = RaceTrack(level)
    race = RaceProgress(track, 2, "cpu", speed=0.8)
    station = 0.10 * track.length
    center, normal = track.frame(station)
    if level == RaceLevel.LEVEL2:
        centers = np.stack((center, center * [-1, 1]))
        normals = np.stack((normal, normal * [-1, 1]))
        travel = np.full(2, station)
    else:
        centers = np.stack((center, center))
        normals = np.stack((normal, normal))
        travel = np.array([station, track.length - station])
    race.gate[:] = torch.as_tensor(np.floor(travel * len(race.gates) / track.length), dtype=torch.long)
    yaw = math.atan2(-normal[0], normal[1])
    headings = torch.tensor([yaw, math.pi - yaw if level == RaceLevel.LEVEL2 else yaw + math.pi])
    centered_yaw_command = race.commands(torch.as_tensor(centers, dtype=torch.float32), headings)[:, 2]
    for offset in (-0.4, 0.4, -0.14, 0.14):
        xy = torch.as_tensor(centers + offset * normals, dtype=torch.float32)
        cmd = race.commands(xy, headings)
        assert (cmd[:, 0] > 0).all()
        assert not cmd[:, 1].any()
        assert ((cmd[:, 2] - centered_yaw_command).abs() > 0.01).all()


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


@pytest.mark.unit
@pytest.mark.parametrize("count", [1, 4, 5])
def test_level3_assigns_fixed_directions_by_environment_index(count):
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, count, "cpu")
    _, normal = track.frame(0)
    direction = torch.where(torch.arange(count) < (count + 1) // 2, 1.0, -1.0)
    yaw = 2 * torch.atan2(race.spawn_quat[:, 2], race.spawn_quat[:, 3])
    heading = torch.stack([yaw.cos(), yaw.sin()], dim=1)
    torch.testing.assert_close(heading, direction[:, None] * torch.tensor([normal[1], -normal[0]], dtype=torch.float32))
    start_tangent = race.course_tangent.clone()
    assert ((heading * start_tangent).sum(dim=1) > 0.99).all()
    race.course_tangent[-1].zero_()
    race.gate[-1] = 1
    race.reset(torch.tensor([count - 1]))
    torch.testing.assert_close(race.course_tangent, start_tangent)
    assert race.gate[-1] == 0


@pytest.mark.unit
def test_level3_both_directions_follow_the_asymmetric_track_and_finish():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu")
    direction = torch.tensor([[1.0], [-1.0]])
    credited = torch.zeros(2)
    finishes = torch.zeros(2, dtype=torch.long)
    saw_turn = torch.zeros(2, dtype=torch.bool)
    for station in np.linspace(0.1, track.length + 0.1, 450):
        frames = [track.frame(station), track.frame(-station)]
        xy = torch.as_tensor(np.array([p for p, n in frames]), dtype=torch.float32)
        tangent = torch.as_tensor(np.array([[n[1], -n[0]] for p, n in frames]), dtype=torch.float32) * direction
        finishes += race.update(xy)
        credited += race.forward_progress
        yaw = torch.atan2(tangent[:, 1], tangent[:, 0])
        commands = race.commands(xy, yaw)
        assert (commands[:, 0] > 0).all()
        assert ((race.course_tangent * tangent).sum(dim=1) > 0.99).all()
        saw_turn |= commands[:, 2].abs() > 0.1
    assert saw_turn.all()
    assert finishes.tolist() == [1, 1]
    torch.testing.assert_close(credited, torch.full((2,), track.length), atol=0.001, rtol=0.0)

    race.reset(torch.arange(2))
    for station in (-0.1, -1.0, 0.1, track.length - 2.0, 0.1):
        points = np.stack([track.frame(station)[0], track.frame(-station)[0]])
        assert not race.update(torch.as_tensor(points, dtype=torch.float32)).any()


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
    cfg = HumanoidGaitRlEnvCfg(race_level=RaceLevel.LEVEL3)
    cfg.configure_race(track)
    assert cfg.episode_length_s == 140
    assert not cfg.level3_terrain_randomization
    assert cfg.sim.physics.solver_cfg.use_mujoco_contacts
    assert all(getattr(cfg.scene, f"track_{name.lower()}") is None for name in TERRAIN_SECTIONS)
    assert cfg.scene.pillar_contact.prim_path == cfg.scene.fence_contact.prim_path
    assert cfg.scene.pillar_contact.filter_shape_prim_expr == ["{ENV_REGEX_NS}/RaceTrack/Pillar_.*"]
    stage = Usd.Stage.Open(cfg.scene.race_track.spawn.usd_path)
    parts = {p.name.split("_")[0] for p in track.pieces if p.collision}
    assert {"Pillar", "Box", "Stair", "Rough", "Wave", "Hill", "Fence"} <= parts
    pillars = [part for part in track.pieces if part.collision and part.name.startswith("Pillar_")]
    start = 0.28 * track.length
    lateral = 0.55 * track.width / 2
    layout = [(start, -lateral), (start, lateral), (start + 0.95, 0.0), (start + 1.9, -lateral), (start + 1.9, lateral)]
    for pillar, (station, offset) in zip(pillars, layout, strict=True):
        for face, s in (([0, 3], station), ([1, 2], station + track.pillar_depth)):
            center, normal = track.frame(s)
            np.testing.assert_allclose(pillar.vertices[face, :2].mean(axis=0), center + offset * normal)
        assert stage.GetPrimAtPath("/RaceTrack/" + pillar.name).HasAPI(UsdPhysics.CollisionAPI)
    for material, friction in (("mud", 0.24), ("road", 1.0)):
        part = next(p for p in track.pieces if p.material == material and p.collision)
        prim = stage.GetPrimAtPath("/RaceTrack/" + part.name)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert len(UsdGeom.Mesh(prim).GetPointsAttr().Get()) == 8
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        assert UsdPhysics.MaterialAPI(bound.GetPrim()).GetDynamicFrictionAttr().Get() == pytest.approx(friction)


def test_level3_height_prototypes_are_seeded_and_scale_five_sections():
    weights = np.ones(len(TERRAIN_HEIGHT_SCALES) ** len(TERRAIN_SECTIONS))
    random_state = np.random.get_state()
    try:
        np.random.seed(42)
        first = sample_terrain_profiles(weights, 1600)
        np.random.seed(42)
        np.testing.assert_array_equal(sample_terrain_profiles(weights, 1600), first)
        assert len(np.unique(first)) == 1600
    finally:
        np.random.set_state(random_state)

    track = RaceTrack(RaceLevel.LEVEL3)
    cfg = HumanoidGaitRlEnvCfg(race_level=RaceLevel.LEVEL3, level3_terrain_randomization=True)
    cfg.configure_race(track)
    assert cfg.scene.replicate_physics and not cfg.sim.physics.solver_cfg.use_mujoco_contacts
    assert cfg.scene.clone_cfg.clone_strategy is sample_terrain_profiles
    base = Usd.Stage.Open(cfg.scene.race_track.spawn.usd_path)
    for name in TERRAIN_SECTIONS:
        spawner = getattr(cfg.scene, f"track_{name.lower()}").spawn
        assert len(spawner.assets_cfg) == len(TERRAIN_HEIGHT_SCALES)
        nominal = max(track.terrain_partition[1][name], key=lambda piece: piece.vertices[:, 2].max())
        path = "/RaceTrack/" + nominal.name
        assert not base.GetPrimAtPath(path)
        for variant, scale in zip(spawner.assets_cfg[::8], TERRAIN_HEIGHT_SCALES[::8], strict=True):
            stage = Usd.Stage.Open(variant.usd_path)
            prim = stage.GetPrimAtPath(path)
            assert prim.HasAPI(UsdPhysics.CollisionAPI)
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            np.testing.assert_allclose(vertices[:, :2], nominal.vertices[:, :2], atol=3e-6)
            np.testing.assert_allclose(
                vertices[:, 2], track.surface_height + (nominal.vertices[:, 2] - track.surface_height) * scale
            )


def test_terrain_randomization_skips_regions_absent_from_short_tracks():
    track = RaceTrack(RaceLevel.LEVEL3, width=0.1)
    cfg = HumanoidGaitRlEnvCfg(race_level=RaceLevel.LEVEL3, level3_terrain_randomization=True)
    cfg.configure_race(track)
    assert 0 < len(track.terrain_partition[1]) < len(TERRAIN_SECTIONS)
    for name in TERRAIN_SECTIONS:
        assert (getattr(cfg.scene, f"track_{name.lower()}") is not None) == (name in track.terrain_partition[1])
    cfg.level3_terrain_randomization = False
    cfg.configure_race(track)
    assert cfg.sim.physics.solver_cfg.use_mujoco_contacts
    assert all(getattr(cfg.scene, f"track_{name.lower()}") is None for name in TERRAIN_SECTIONS)


def test_race_collision_buffer_skips_static_pairs_but_counts_global_colliders(monkeypatch):
    def buffer(values):
        return SimpleNamespace(numpy=lambda: np.array(values))

    collide = int(ShapeFlags.COLLIDE_SHAPES)
    model = SimpleNamespace(
        world_count=2,
        shape_flags=buffer([collide] * 6 + [0]),
        shape_world=buffer([-1, -1, 0, 0, 0, 1, 1]),
        shape_body=buffer([-1, 0, -1, -1, 1, 2, 3]),
    )
    monkeypatch.setattr(NewtonManager, "get_model", lambda: model)
    # World zero contributes seven possible pairs, world one three, and the global segment one.
    assert RaceCollisionPipelineCfg(broad_phase="sap").to_pipeline_args()["shape_pairs_max"] == 11
