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
    [(RaceLevel.LEVEL1, 12.0, 15), (RaceLevel.LEVEL2, 63.0, 50), (RaceLevel.LEVEL3, 110.655, 240)],
)
def test_track_geometry_and_speed_budget(level, length, timeout):
    track = RaceTrack(level, sprint_length=12, oval_length=63)
    assert track.length == pytest.approx(length, abs=0.001)
    assert track.timeout == timeout
    race = RaceProgress(track, 2, "cpu")
    assert float((race.ds / race.speed).sum()) < timeout
    start_yaw = torch.tensor([0.0, math.pi]) if level == RaceLevel.LEVEL2 else torch.zeros(2)
    if level == RaceLevel.LEVEL3:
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
    elif level == RaceLevel.LEVEL2:
        assert race.commands(torch.zeros(2, 2), start_yaw + math.pi)[:, 0].sum() == 0
        default_race = RaceProgress(RaceTrack(level), 1, "cpu")
        assert default_race.speed[0].item() == pytest.approx(1.25 * 50.0 / (0.9 * 25.0))
    else:
        torch.testing.assert_close(race.commands(torch.zeros(2, 2), start_yaw + math.pi)[:, 0], torch.ones(2))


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
    assert sum(p.name.startswith("Pillar") for p in track.pieces) == 9
    for material, friction in (("mud", 0.5), ("dirt", 1.5), ("road", 1.0)):
        part = next(p for p in track.pieces if p.material == material and p.collision)
        prim = stage.GetPrimAtPath("/RaceTrack/" + part.name)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert len(UsdGeom.Mesh(prim).GetPointsAttr().Get()) == 8
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        assert UsdPhysics.MaterialAPI(bound.GetPrim()).GetDynamicFrictionAttr().Get() == pytest.approx(friction)


def test_level3_fixed_width_terrain_and_continuous_fence():
    track = RaceTrack(RaceLevel.LEVEL3)
    assert track.width == 3.5
    points, faces = track.fence_footprint()
    triangles = points[faces]
    forward = triangles[:, 1] - triangles[:, 0]
    lateral = triangles[:, 2] - triangles[:, 0]
    assert (np.cross(forward, lateral)[:, 2] > 0).all()
    edges = points.reshape(-1, 2, 3)
    np.testing.assert_allclose(np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1), 3.7502)
    # The inner and outer boundary curves never cross themselves or each other.
    starts = np.concatenate([side[:-1, :2] for side in edges.transpose(1, 0, 2)])
    ends = np.concatenate([side[1:, :2] for side in edges.transpose(1, 0, 2)])

    def side_of_segment(p):
        direction = (ends - starts)[:, None, :]
        offset = p[None, :, :] - starts[:, None, :]
        return direction[..., 0] * offset[..., 1] - direction[..., 1] * offset[..., 0]

    straddles = side_of_segment(starts) * side_of_segment(ends) < -1e-12
    assert not (straddles & straddles.T).any()

    np.testing.assert_allclose(np.diff(track.pillar_starts), 1.275)
    assert track.pillar_bounds[1] <= track.surface_bends[1, 0] - 1.0 + 1e-8
    assert tuple(map(len, track.pillar_rows)) == (2, 1, 3, 2, 1)
    pieces = {part.name: part for part in track.pieces}
    fences = [part for name, part in pieces.items() if name.startswith("Fence_")]
    assert len(fences) == 2 * (len(track._panel_breaks) - 1)
    assert all(part.collision and not part.visible and part.vertices[:, 2].max() == 0.91 for part in fences)
    assert all(
        not part.collision and part.visible
        for name, part in pieces.items()
        if name.startswith(("FencePost_", "FenceRail_"))
    )

    tops = {
        name: sorted(
            {
                round(float(z), 6)
                for key, part in pieces.items()
                if key.startswith(name + "_")
                for z in part.vertices[:4, 2]
            }
        )
        for name in track.raised_sections
    }
    assert tops["Hill"][-1] == pytest.approx(0.342)
    assert tops["Wave"][-1] == pytest.approx(0.217, abs=1e-3)
    assert tops["Rough"] == pytest.approx([0.05875, 0.09625, 0.13375, 0.19])
    assert tops["Stair"] == pytest.approx([0.151375, 0.26275, 0.374125, 0.4855])
    assert tops["Box"] == pytest.approx([0.065, 0.14, 0.24])


def sample_level3_at(race, travel, offset=0.0):
    track = race.track
    travel = np.asarray(travel)
    race.gate[:] = torch.from_numpy(np.floor(travel / track.length * len(race.gates)).astype(np.int64))
    world_stations = np.where(race._route.numpy() == 0, travel, -travel)
    frames = [track.frame(station) for station in world_stations]
    xy = torch.as_tensor(np.stack([point + offset * normal for point, normal in frames]), dtype=torch.float32)
    yaw = torch.tensor([math.atan2(-normal[0], normal[1]) for _, normal in frames]) + race._route * math.pi
    return xy, yaw


def test_level3_pillar_entry_and_exit_switch_commands_in_both_directions():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu", speed=2.0)
    entries, exits = race._pillar_bounds.numpy().T
    for distance, speed, inside in ((2.1, 1.0, False), (1.0, 0.8, False), (-0.1, 0.6, True)):
        xy, yaw = sample_level3_at(race, entries - distance, offset=0.2)
        cmd = race.commands(xy, yaw)
        torch.testing.assert_close(cmd[:, 0], torch.full((2,), speed), atol=1e-3, rtol=0)
        assert race.in_pillars.tolist() == [inside, inside]
        if inside:
            assert not cmd[:, 1:].any()
        else:
            assert (cmd[:, 1].abs() > 0.1).all()
    xy, yaw = sample_level3_at(race, exits + 0.2, offset=0.2)
    cmd = race.commands(xy, yaw)
    torch.testing.assert_close(cmd[:, 0], torch.ones(2))
    assert (cmd[:, 1].abs() > 0.1).all()


def test_level3_both_directions_credit_sections_and_complete_exactly_once():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu")
    finishes = torch.zeros(2, dtype=torch.long)
    payouts = torch.zeros(3, 2, dtype=torch.long)
    for station in np.arange(0.0, track.length + 0.15, 0.05):
        xy = torch.as_tensor(np.stack([track.frame(s)[0] for s in (station, -station)]), dtype=torch.float32)
        finishes += race.update(xy)
        payouts += torch.stack((race.terrain_passes, race.pillar_passed, race.pillar_rows_passed))
    assert finishes.tolist() == [1, 1]
    assert payouts.tolist() == [[7, 7], [1, 1], [5, 5]]
    race.reset(torch.tensor([0]))
    assert not race._terrain_paid[0].any()
    assert race._terrain_paid[1].all()


def test_level3_reward_pace_brakes_for_raised_terrain_without_changing_commands():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu")
    low, high = track.raised_sections["Stair"]
    entry = np.array([low, track.length - high])
    exit = np.array([high, track.length - low])
    for position, expected, raised in (
        (entry - 1.0, 1.0, False),
        (entry - 0.4, 0.825, True),
        (entry + 0.1, 0.65, True),
        (exit + 0.5, 0.825, False),
    ):
        xy, yaw = sample_level3_at(race, position, offset=0.0)
        cmd = race.commands(xy, yaw)
        race.update(xy)
        torch.testing.assert_close(cmd[:, 0], torch.ones(2))
        torch.testing.assert_close(race.reward_forward_speed, torch.full((2,), expected), atol=4e-3, rtol=0)
        assert race.raised_terrain.tolist() == [raised, raised]


def test_level3_reward_pace_handles_bends_pillars_and_the_lap_seam():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu")
    low, high = track.surface_bends[1]
    entry = np.array([low, track.length - high])
    xy, yaw = sample_level3_at(race, entry + 4.0, offset=0.0)
    torch.testing.assert_close(race.commands(xy, yaw)[:, 0], torch.ones(2))
    race.update(xy)
    torch.testing.assert_close(race.reward_forward_speed, torch.full((2,), 0.75))
    race._update_reward_pace(race._pillar_bounds.mean(dim=1))
    torch.testing.assert_close(race.reward_forward_speed, torch.full((2,), 0.60))
    race._update_reward_pace(torch.tensor([-0.04, 0.04]))
    near_start = race.reward_forward_speed.clone()
    race._update_reward_pace(torch.tensor([track.length - 0.04, track.length + 0.04]))
    torch.testing.assert_close(race.reward_forward_speed, near_start)
    race._update_reward_pace(torch.tensor([torch.nan, torch.inf]))
    assert race.reward_forward_speed.isfinite().all()


def test_level3_stall_windows_use_valid_progress_and_reset_independently():
    race = RaceProgress(RaceTrack(RaceLevel.LEVEL3), 2, "cpu")
    moving = torch.tensor([True, True])
    race.course_station.fill_(18.0)
    race.forward_progress[1] = 0.0021
    for _ in range(149):
        assert not race.record_stalls(moving, 0.02).any()
    assert race.record_stalls(moving, 0.02).tolist() == [True, False]
    assert not race.record_stalls(moving, 0.02).any()
    race.reset(torch.tensor([0]))
    assert race.stall_count.tolist() == [0, 0]
    assert race._stall_steps[1] > 0


def test_level3_valid_distance_excludes_invalid_and_repeated_displacement():
    race = RaceProgress(RaceTrack(RaceLevel.LEVEL3), 2, "cpu")
    valid = torch.tensor([True, False])
    race._record_progress(torch.tensor([1.0, 2.0]), valid)
    race._record_progress(torch.tensor([0.9, 2.0]), ~valid)
    race._record_progress(torch.tensor([2.0, 3.0]), torch.ones(2, dtype=torch.bool))
    torch.testing.assert_close(race.valid_distance, torch.tensor([2.0, 1.0]))
    race.reset(torch.tensor([1]))
    torch.testing.assert_close(race.valid_distance, torch.tensor([2.0, 0.0]))


def test_level3_terrain_entry_counts_a_fall_at_the_entrance():
    race = RaceProgress(RaceTrack(RaceLevel.LEVEL3), 2, "cpu")
    low, high = race.track.raised_sections["Box"]
    entries = np.array([low, race.track.length - high])
    for delta, failed in ((-0.10, False), (0.10, True)):
        xy, _ = sample_level3_at(race, entries + delta, offset=0.0)
        race.update(xy, terrain_failed=torch.full((2,), failed))
    assert race.raised_reached[:, -1].all()
    assert not race.raised_passed.any()


def test_level3_invalid_or_incomplete_traversal_cannot_earn_section_credit():
    race = RaceProgress(RaceTrack(RaceLevel.LEVEL3), 1, "cpu")
    entry, exit = race.track.raised_sections["Hill"]
    for station, failed, paid in (
        (entry + 0.2, False, 0),  # Starting inside does not count.
        (exit + 0.2, False, 0),
        (entry - 0.2, False, 0),
        (entry + 0.2, False, 0),
        ((entry + exit) / 2, True, 0),
        (exit + 0.2, False, 0),
        (entry - 0.2, False, 0),
        (entry + 0.2, False, 0),
        (exit - 0.2, False, 0),
        (exit + 0.2, False, 1),
        (entry - 0.2, False, 0),
        (entry + 0.2, False, 0),
        (exit + 0.2, False, 0),
    ):
        xy, _ = sample_level3_at(race, [station])
        race.update(xy, terrain_failed=torch.tensor([failed]))
        assert race.terrain_passes.item() == paid
