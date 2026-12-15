import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from Miislab_humanoid_gait_RL.assets.race_track import WIDTH_MULTIPLIERS, PillarShape, RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env import HumanoidGaitRlEnv
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.env_cfg import HumanoidGaitRlEnvCfg
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress


@pytest.mark.parametrize(
    ("level", "length", "timeout"),
    [(RaceLevel.LEVEL1, 12.0, 15), (RaceLevel.LEVEL2, 63.0, 50), (RaceLevel.LEVEL3, 200.0, 180)],
)
def test_track_geometry_and_speed_budget(level, length, timeout):
    track = RaceTrack(level, sprint_length=12, oval_length=63)
    assert track.length == pytest.approx(length, abs=0.001)
    assert track.timeout == timeout
    race = RaceProgress(track, 2, "cpu")
    ideal_time = float((race.ds / race.speed).sum())
    if level == RaceLevel.LEVEL3:
        assert track.width == 3.5
        assert ideal_time == pytest.approx(202.8, abs=0.2)
    else:
        assert track.width == 2.5
        assert ideal_time < timeout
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
    assert cfg.level3_speed_randomization
    assert cfg.pillar_layout_randomization
    assert cfg.pillar_shape_randomization
    assert cfg.terrain_height_randomization
    assert cfg.stair_count_randomization
    assert cfg.flat_ground_pushes
    assert cfg.sim.default_visualizer_cfg.max_visible_envs == 1
    cfg.play_mode()
    assert not cfg.level3_speed_randomization
    assert not cfg.pillar_layout_randomization
    assert not cfg.pillar_shape_randomization
    assert not cfg.terrain_height_randomization
    assert not cfg.stair_count_randomization
    assert not cfg.flat_ground_pushes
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


@pytest.mark.unit
def test_level3_uses_fixed_terrain_speeds_at_the_same_world_stations_in_both_directions():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu")
    angle = np.unwrap(np.arctan2(*np.gradient(track.center, axis=0)[:, ::-1].T))
    station_fraction = track.stations[:-1] / track.length
    stations = track.stations[:-1]
    pillar_entries, pillar_exits = track.pillar_section_bounds.T
    pillars = ((stations[:, None] >= pillar_entries) & (stations[:, None] <= pillar_exits)).any(1)
    np.testing.assert_allclose(race.speed.numpy(), np.where(pillars, 0.8, 1.0), rtol=1e-6)

    pillar = np.flatnonzero(pillars)[0]
    bend = round(track.surface_bends[1].mean() / race.ds)
    straight = round(track.raised_sections["Hill"].mean() / race.ds)
    for index in (pillar, bend, straight):
        fraction = station_fraction[index]
        race.gate[:] = torch.tensor([math.ceil(s * len(race.gates)) - 1 for s in (fraction, 1 - fraction)])
        xy = torch.as_tensor(track.center[index], dtype=torch.float32).expand(2, -1)
        yaw = torch.tensor([angle[index], angle[index] + math.pi], dtype=torch.float32)
        torch.testing.assert_close(race.commands(xy, yaw)[:, 0], race.speed[index].expand(2))


@pytest.mark.parametrize("section", [0, 1, 2])
def test_level3_reduces_speed_one_and_a_half_metres_before_both_pillar_entrances(section):
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu")
    first, last = track.pillar_section_bounds[section]

    def command_at(distance):
        stations = [first - distance, last + distance]
        travel = torch.tensor([stations[0], track.length - stations[1]])
        race.gate[:] = (travel / track.length * len(race.gates)).floor().long()
        points, normals = zip(*(track.frame(station) for station in stations), strict=True)
        xy = torch.as_tensor(np.stack(points), dtype=torch.float32)
        yaw = torch.as_tensor([math.atan2(-n[0], n[1]) for n in normals], dtype=torch.float32)
        yaw[1] += math.pi
        return race.commands(xy, yaw)[:, 0]

    for distance, expected in ((1.51, 1.0), (0.75, 0.9), (-0.01, 0.8), (first - last - 0.05, 1.0)):
        torch.testing.assert_close(command_at(distance), torch.full((2,), expected), atol=2e-5, rtol=0)
        assert race.approaching_pillars.tolist() == [distance == 0.75] * 2


@pytest.mark.unit
def test_centerline_penalty_accumulates_caps_and_resets_per_world():
    race = RaceProgress(RaceTrack(), 2, "cpu")
    xy = torch.tensor([[2.0, 0.6], [2.0, -1.1]])
    race.record_sprint_progress(xy, torch.zeros(2, dtype=torch.bool))
    torch.testing.assert_close(race.centerline_penalty(1.0, 0.10, 0.5, 1.5), torch.tensor([0.75, 1.5]))
    torch.testing.assert_close(race.centerline_penalty(4.0, 0.10, 0.5, 1.5), torch.tensor([1.25, 1.75]))
    xy[0, 1] = 0.08
    race.record_sprint_progress(xy, torch.zeros(2, dtype=torch.bool))
    torch.testing.assert_close(race.centerline_penalty(1.0, 0.10, 0.5, 1.5), torch.tensor([0.0, 1.75]))
    race.reset(torch.tensor([1]))
    assert not race._centerline_integral.any()


@pytest.mark.unit
def test_stationary_timeout_uses_fixed_radius_and_resets_only_selected_worlds():
    race = RaceProgress(RaceTrack(), 4, "cpu")
    xy = torch.tensor([[0.30, 0.0], [0.0, 0.0], [0.0, 0.0], [0.25, 0.25]])
    fallen = torch.tensor([False, False, True, False])
    step_dt = 0.02
    for step in range(150):
        # Each individual step is small, but this world keeps leaving its original radius.
        xy[1, 0] = step * 0.01
        assert not race.stationary_timeout(xy, fallen, step_dt).any()
    assert race.stationary_timeout(xy, fallen, step_dt).tolist() == [True, False, False, False]

    race.reset(torch.tensor([0]), spawn_xy=torch.tensor([[2.0, 1.0]]))
    xy[0] = torch.tensor([2.20, 1.0])
    assert race.stationary_timeout(xy, fallen, step_dt).tolist() == [False, False, False, True]
    for _ in range(149):
        assert not race.stationary_timeout(xy, fallen, step_dt)[0]
    assert race.stationary_timeout(xy, fallen, step_dt)[0]


@pytest.mark.unit
@pytest.mark.parametrize("section", [0, 1, 2])
def test_pillar_exemption_uses_the_same_physical_range_for_both_directions(section):
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu")
    first, last = track.pillar_section_bounds[section]

    def sample(stations):
        travel = torch.tensor([stations[0], track.length - stations[1]])
        race.gate[:] = (travel / track.length * len(race.gates)).floor().long()
        positions = [point + 0.5 * normal for point, normal in (track.frame(s) for s in stations)]
        race.update(torch.as_tensor(np.stack(positions), dtype=torch.float32))
        return race.centerline_penalty(0.5, 0.10, 0.5, 1.5)

    torch.testing.assert_close(sample([first - 0.20, last + 0.20]), torch.full((2,), 0.5), atol=2e-3, rtol=0)
    assert not sample([first + 0.20, last - 0.20]).any()
    torch.testing.assert_close(sample([last + 0.20, first - 0.20]), torch.full((2,), 0.5), atol=2e-3, rtol=0)


@pytest.mark.unit
def test_level3_awards_all_ten_sections_on_both_lap_routes():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 2, "cpu")
    payouts = torch.zeros(2, 2, dtype=torch.long)
    for station in np.linspace(0.0, track.length, 520):
        xy = np.stack([track.frame(station)[0], track.frame(-station)[0]])
        race.update(torch.as_tensor(xy, dtype=torch.float32))
        payouts += torch.stack((race.terrain_passes, race.pillar_passed))
    assert payouts.tolist() == [[7, 7], [3, 3]]
    assert race._terrain_paid.all()
    race.reset(torch.tensor([0]))
    assert not race._terrain_paid[0].any()
    assert race._terrain_paid[1].all()


@pytest.mark.unit
@pytest.mark.parametrize("interruption", ["skip", "start_inside", "off_course", "fall", "reverse", "collision"])
def test_level3_terrain_pass_requires_continuous_traversal_and_pays_once(interruption):
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 1, "cpu")
    entry, exit = track.raised_sections["Hill"]

    def sample(station, *, collision=False, fallen=False, offset=0.0):
        race.gate[:] = math.floor(station / track.length * len(race.gates))
        point, normal = track.frame(station)
        race.update(
            torch.as_tensor((point + offset * normal)[None], dtype=torch.float32),
            torch.tensor([collision or fallen]),
            fallen=torch.tensor([fallen]),
        )
        return race.terrain_passes.item()

    if interruption == "reverse":
        for station in (exit + 0.3, exit - 0.2, entry + 0.2, entry - 0.3):
            assert sample(station) == 0
    else:
        if interruption != "start_inside":
            assert sample(entry - 0.3) == 0
        if interruption != "skip":
            first_sample = (entry + exit) / 2 if interruption == "start_inside" else entry + 0.2
            assert sample(first_sample) == 0
            interrupted = sample(
                (entry + exit) / 2,
                offset=2.0 if interruption == "off_course" else 0.0,
                fallen=interruption == "fall",
                collision=interruption == "collision",
            )
            assert interrupted == 0
            assert sample(exit - 0.2) == 0
        assert sample(exit + 0.3, collision=interruption == "collision") == int(interruption == "collision")

    def complete_section():
        assert sample(entry - 0.3) == 0
        assert sample(entry + 0.2) == 0
        assert sample(exit - 0.2) == 0
        return sample(exit + 0.3)

    assert complete_section() == int(interruption != "collision")
    assert complete_section() == 0
    race.reset(torch.tensor([0]))
    assert complete_section() == 1


@pytest.mark.unit
@pytest.mark.parametrize("width_scale", WIDTH_MULTIPLIERS)
def test_pillar_rows_and_nominal_terrain_heights(width_scale):
    width = 3.5 * width_scale
    track = RaceTrack(RaceLevel.LEVEL3).with_lane_width(width)
    _, lower, upper = track.pillar_section_bounds
    assert 0.0 < lower[0] < lower[1] < track.raised_sections["Hill"][0]
    assert track.surface_bends[1, 1] < upper[0] < upper[1] < track.raised_sections["Rough"][0]
    for variant, small_forms in (
        (track, ((3, 2, 1), (1, 2, 3))),
        (track.with_swapped_small_pillar_layouts(), ((1, 2, 3), (3, 2, 1))),
    ):
        pillars = iter(p for p in variant.pieces if p.name.startswith("Pillar"))
        forms = tuple(tuple(map(len, rows)) for _, rows in variant.pillar_sections)
        assert forms == ((2, 1, 3, 2, 1), *small_forms)
        np.testing.assert_array_equal(variant.pillar_section_bounds, track.pillar_section_bounds)
        for starts, rows in variant.pillar_sections:
            np.testing.assert_allclose(np.diff(starts), 1.275)
            for start, sides in zip(starts, rows, strict=True):
                size = 0.20 if len(sides) == 3 else 0.32
                point, normal = track.frame(start + (track.pillar_depth - size) / 2)
                edges = [(next(pillars).vertices[[0, 3], :2] - point) @ normal for _ in sides]
                half = width / 2 - 0.005
                np.testing.assert_allclose(np.diff(edges, axis=1), size)
                gaps = np.diff(np.r_[-half, np.ravel(edges), half])[::2]
                np.testing.assert_allclose(gaps, (2 * half - len(sides) * size) / (len(sides) + 1))
        assert next(pillars, None) is None

    tops = {
        kind: sorted({round(float(z), 6) for p in track.pieces if p.name.startswith(kind) for z in p.vertices[:4, 2]})
        for kind in ("Hill", "Wave", "Rough", "Stair", "Box")
    }
    assert tops["Hill"][-1] == pytest.approx(0.342)
    assert tops["Wave"][-1] == pytest.approx(0.217, abs=1e-3)
    assert tops["Rough"] == pytest.approx([0.05875, 0.09625, 0.13375, 0.190])
    assert tops["Stair"][-1] == pytest.approx(0.4855)
    assert tops["Box"] == pytest.approx([0.065, 0.140, 0.240])


@pytest.mark.unit
def test_terrain_height_randomization_scales_elevation_above_road_only():
    track = RaceTrack(RaceLevel.LEVEL3)
    variant = track.with_terrain_height_scales((0.7, 1.3, 0.73, 1.21, 1.1))
    assert variant.terrain_height_scales != track.terrain_height_scales
    for nominal, scaled in zip(track.pieces, variant.pieces, strict=True):
        assert nominal.name == scaled.name
        np.testing.assert_array_equal(nominal.vertices[:, :2], scaled.vertices[:, :2])
        kind = nominal.name.split("_")[0]
        factor = variant.terrain_height_scales.get(kind, 1.0)
        np.testing.assert_allclose(
            scaled.vertices[:4, 2] - track.surface_height,
            (nominal.vertices[:4, 2] - track.surface_height) * factor,
        )
        np.testing.assert_array_equal(nominal.vertices[4:, 2], scaled.vertices[4:, 2])


@pytest.mark.unit
@pytest.mark.parametrize("count", [1, 4, 5])
def test_level3_assigns_alternating_bend_material_layouts(count):
    track = RaceTrack(RaceLevel.LEVEL3)
    cfg = HumanoidGaitRlEnvCfg()
    cfg.scene.num_envs = count
    cfg.play_mode()
    cfg.configure_race(track)
    assert cfg.sim.physics.solver_cfg.use_mujoco_contacts
    spawn = cfg.scene.race_track.spawn
    if count == 1:
        assert spawn.usd_path == track.usd_path()
        return
    assert [asset.usd_path for asset in spawn.assets_cfg] == [
        track.usd_path(),
        track.usd_path(swap_bend_materials=True),
    ]
    layout = cfg.scene.clone_cfg.clone_strategy(np.ones(2), count)
    np.testing.assert_array_equal(layout, np.arange(count) % 2)


@pytest.mark.parametrize("randomize_width", [False, True])
def test_training_swaps_complementary_small_pillar_layouts(monkeypatch, randomize_width):
    def asset_path(track, *, swap_bend_materials, prioritize_friction):
        choices = tuple(len(rows[0]) for _, rows in track.pillar_sections[1:])
        return f"track-{track.width}-{choices}-{track.pillar_shape}-{swap_bend_materials}.usda"

    monkeypatch.setattr(RaceTrack, "usd_path", asset_path)
    track = RaceTrack(RaceLevel.LEVEL3)
    cfg = HumanoidGaitRlEnvCfg()
    cfg.track_width_randomization = randomize_width
    cfg.seed = 42
    cfg.scene.num_envs = 4000
    layouts = list(cfg.configure_race(track).values())
    assert len(layouts) == (80 if randomize_width else 16)
    assert not cfg.sim.physics.solver_cfg.use_mujoco_contacts
    choices = cfg.scene.clone_cfg.clone_strategy(np.ones(len(layouts)), cfg.scene.num_envs)
    np.testing.assert_array_equal(choices % 2, np.arange(cfg.scene.num_envs) % 2)
    assert (np.bincount(choices, minlength=len(layouts)) > 0).all()
    assert {t.pillar_shape for t, _ in layouts} == set(PillarShape)
    assert {t.stair_count for t, _ in layouts} == {3, 4, 5, 6}
    heights = np.array([list(t.terrain_height_scales.values()) for t, _ in layouts])
    assert ((heights >= 0.7) & (heights <= 1.3)).all()
    assert (np.ptp(heights, axis=0) > 0.0).all()
    np.testing.assert_array_equal(heights[::2], heights[1::2])
    assert {tuple(tuple(map(len, rows)) for _, rows in t.pillar_sections[1:]) for t, _ in layouts} == {
        ((3, 2, 1), (1, 2, 3)),
        ((1, 2, 3), (3, 2, 1)),
    }


@pytest.mark.unit
def test_small_level3_runs_only_author_sampled_prototypes_and_keep_assignments(monkeypatch):
    generated = []

    def asset_path(track, *, swap_bend_materials, prioritize_friction):
        key = track._usd_cache_key(swap_bend_materials, prioritize_friction)
        generated.append(key)
        return f"{key}.usda"

    monkeypatch.setattr(RaceTrack, "usd_path", asset_path)

    def assignments(count):
        generated.clear()
        cfg = HumanoidGaitRlEnvCfg()
        cfg.scene.num_envs = count
        cfg.seed = 42
        layouts = cfg.configure_race(RaceTrack(RaceLevel.LEVEL3))
        order = cfg.scene.clone_cfg.clone_strategy(np.ones(len(layouts)), count)
        paths = list(layouts)
        assert len(generated) == len(layouts) == len(np.unique(order))
        assert not cfg.sim.physics.solver_cfg.use_mujoco_contacts
        assert [layouts[paths[index]][1] for index in order] == [bool(i % 2) for i in range(count)]
        return [paths[index] for index in order]

    first = assignments(16)
    assert first == assignments(16) == assignments(64)[:16]
    assert len(set(first)) == 16


@pytest.mark.unit
def test_stair_count_randomization_works_with_fixed_height(monkeypatch):
    def asset_path(track, *, swap_bend_materials, prioritize_friction):
        return f"{track.stair_count}-{swap_bend_materials}.usda"

    monkeypatch.setattr(RaceTrack, "usd_path", asset_path)
    cfg = HumanoidGaitRlEnvCfg()
    cfg.seed = 42
    cfg.scene.num_envs = 64
    cfg.track_width_randomization = False
    cfg.pillar_layout_randomization = False
    cfg.pillar_shape_randomization = False
    cfg.terrain_height_randomization = False
    layouts = cfg.configure_race(RaceTrack(RaceLevel.LEVEL3))
    assert {track.stair_count for track, _ in layouts.values()} == {3, 4, 5, 6}
    assert all(track.terrain_height_scales["Stair"] == 1.0 for track, _ in layouts.values())


@pytest.mark.unit
def test_race_usd_cache_hits_before_build_and_distinguishes_variants(tmp_path, monkeypatch):
    from Miislab_humanoid_gait_RL.assets import race_track

    monkeypatch.setattr(race_track.tempfile, "gettempdir", lambda: str(tmp_path))
    track = RaceTrack(RaceLevel.LEVEL3)
    path = track.usd_path()
    assert Usd.Stage.Open(path).GetDefaultPrim().GetName() == "RaceTrack"

    def no_build(*args, **kwargs):
        pytest.fail("A cached asset should not run the USD builder")

    with monkeypatch.context() as patches:
        patches.setattr(RaceTrack, "_build_usd", no_build)
        repeated = RaceTrack(RaceLevel.LEVEL3)
        assert repeated.usd_path() == path
        assert "pieces" not in repeated.__dict__

    variant = track.with_stair_count(5)
    paths = {
        path,
        variant.usd_path(),
        track.with_terrain_height_scales([1.3] * 5).usd_path(),
        track.usd_path(swap_bend_materials=True),
        track.usd_path(prioritize_friction=True),
    }
    assert len(paths) == 5
    assert all(Usd.Stage.Open(file) for file in paths)


@pytest.mark.unit
@pytest.mark.parametrize("level", list(RaceLevel))
def test_width_variants_preserve_centerline_and_geometry_names(level):
    track = RaceTrack(level)
    narrow, wide = (track.with_lane_width(width) for width in (2.0, 3.0))
    assert narrow.center is wide.center is track.center
    assert narrow.length == wide.length == track.length
    assert [part.name for part in narrow.pieces] == [part.name for part in wide.pieces]
    for variant, expected_width in ((narrow, 2.0), (wide, 3.0)):
        panel = next(part for part in variant.pieces if part.name.startswith("Surface_"))
        assert np.linalg.norm(panel.vertices[0] - panel.vertices[3]) == pytest.approx(expected_width)


@pytest.mark.unit
def test_sprint_progress_uses_width_of_each_lane():
    race = RaceProgress(RaceTrack(), 2, "cpu", lane_widths=[2.0, 3.0])
    race.record_sprint_progress(torch.tensor([[1.0, 1.25], [1.0, 1.25]]), torch.tensor([False, False]))
    torch.testing.assert_close(race.forward_progress, torch.tensor([0.0, 1.0]))


@pytest.mark.unit
def test_lap_gate_uses_width_of_each_lane():
    race = RaceProgress(RaceTrack(RaceLevel.LEVEL2), 2, "cpu", lane_widths=[2.0, 3.0])
    gate = race._route, race.gate
    center = race._route_gates[gate] + 1.25 * race._route_normals[gate]
    tangent = race._route_tangents[gate]
    race.previous.copy_(center - 0.1 * tangent)
    race.update(center + 0.1 * tangent)
    assert race.gate.tolist() == [0, 1]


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

        # Both route directions use the same sampled factor on the pillar approach.
        first_pillar, last_pillar = track.pillar_starts[[0, -1]]
        ccw_station = first_pillar - 0.75
        cw_station = last_pillar + track.pillar_depth + 0.75
        half = count // 2
        stations = [ccw_station] * half + [cw_station] * half
        travel = torch.tensor(stations[:half] + [track.length - cw_station] * half)
        gates = (travel / track.length * len(nominal.gates)).floor().long()
        nominal.gate.copy_(gates)
        randomized.gate.copy_(gates)
        points, normals = zip(*(track.frame(station) for station in stations), strict=True)
        approach_xy = torch.as_tensor(
            np.stack(points) + (track.width / 2 - 0.35) * np.stack(normals), dtype=torch.float32
        )
        approach_yaw = torch.tensor([math.atan2(-n[0], n[1]) for n in normals])
        approach_yaw[half:] += math.pi
        approach = nominal.commands(approach_xy, approach_yaw)
        sampled_approach = randomized.commands(approach_xy, approach_yaw)
        assert (approach[:, 0] > 0).all()
        assert (approach[:, 1].abs() > 0.1).all()
        torch.testing.assert_close(sampled_approach[:, 0], approach[:, 0] * ratio)
        torch.testing.assert_close(sampled_approach[:, 1:], approach[:, 1:])

        randomized.gate.zero_()
        randomized.reset(ids[:1])
        next_command = randomized.commands(xy, yaw)
        assert next_command[0, 0] != first[0, 0]
        torch.testing.assert_close(next_command[1:], first[1:])


def test_sprint_commands_steer_to_centerline_and_keep_pointing_forward_after_finish():
    track = RaceTrack(sprint_length=12.0)
    xy = torch.tensor(
        [[4.0, 0.0], [4.0, 0.8], [4.0, -0.9], [4.0, 0.4], [4.0, 0.0], [11.5, 0.5], [12.0, 0.0], [12.2, 0.6]]
    )
    yaw = torch.tensor([0.0, 0.0, 0.0, 3.0, math.tau - 0.25, 0.0, 0.0, 0.0])
    race = RaceProgress(track, len(xy), "cpu", speed=0.8)
    commands = race.commands(xy, yaw)

    left_correction = 2 * math.atan2(0.055, 1.5)
    right_correction = 2 * math.atan2(0.155, 1.5)
    torch.testing.assert_close(
        commands,
        torch.tensor(
            [
                [0.8, 0.0, 0.0],
                [0.8, -0.044, -left_correction],
                [0.8, 0.124, right_correction],
                [0.0, 0.0, -1.0],
                [0.8, 0.0, 0.5],
                [0.8, 0.0, 0.0],
                [0.8, 0.0, 0.0],
                [0.8, 0.0, 0.0],
            ]
        ),
    )


def test_sprint_environment_refreshes_commands_from_each_worlds_local_pose():
    track = RaceTrack()
    origins = torch.tensor([[0.0, 0.0, 0.0], [15.0, 10.0, 0.0]])
    data = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=origins + torch.tensor([[3.0, 0.8, 0.8], [3.0, -0.8, 0.8]])),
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
    turn = 2 * math.atan2(0.055, 1.5)
    torch.testing.assert_close(env._commands, torch.tensor([[0.8, -0.044, -turn], [0.8, 0.044, turn]]))

    data.heading_w.torch[0] = 0.2
    HumanoidGaitRlEnv._update_commands(env)
    torch.testing.assert_close(env._commands[0], torch.tensor([0.8, -0.044 * math.cos(0.2), -turn - 0.4]))

    data.root_pos_w.torch[0] = origins[0] + torch.tensor([0.0, 0.0, 0.8])
    data.heading_w.torch[0] = 0.0
    data.heading_w.torch[1] = -1.0
    HumanoidGaitRlEnv._update_commands(env)
    torch.testing.assert_close(env._commands, torch.tensor([[0.8, 0.0, 0.0], [0.0, 0.0, 1.0]]))


@pytest.mark.parametrize("level", [RaceLevel.LEVEL2, RaceLevel.LEVEL3])
def test_lap_sideways_commands_follow_the_centerline_in_both_directions(level):
    track = RaceTrack(level)
    race = RaceProgress(track, 2, "cpu")
    point, normal = track.frame(0.8)
    if level == RaceLevel.LEVEL2:
        mirror = np.array([-1.0, 1.0])
        opposite_point = point * mirror
        opposite_normal = -(normal * mirror)
    else:
        opposite_point, opposite_normal = track.frame(-0.8)
        opposite_normal = -opposite_normal
    centers = torch.as_tensor(np.stack((point, opposite_point)), dtype=torch.float32)
    left = torch.as_tensor(np.stack((normal, opposite_normal)), dtype=torch.float32)
    yaw = torch.atan2(-left[:, 0], left[:, 1])

    nominal = race.commands(centers, yaw)
    for offset in (-0.49, 0.06, 0.49):
        torch.testing.assert_close(race.commands(centers + offset * left, yaw), nominal, atol=1e-4, rtol=0.0)
    near_fence = track.width / 2 - 0.45
    for offset, expected in ((near_fence, -0.044), (-near_fence, 0.044)):
        commands = race.commands(centers + offset * left, yaw)
        assert (commands[:, 0] > 0.0).all()
        torch.testing.assert_close(commands[:, 1], torch.full((2,), expected), atol=0.01, rtol=0.0)
        assert ((commands[:, 2] - nominal[:, 2]) * offset < 0.0).all()


def test_fence_threshold_uses_each_worlds_actual_width():
    race = RaceProgress(RaceTrack(), 2, "cpu", lane_widths=[2.0, 3.0])
    yaw = torch.zeros(2)
    within_lane = torch.tensor([[4.0, 0.495], [4.0, -0.995]])
    torch.testing.assert_close(race.commands(within_lane, yaw)[:, 1:], torch.zeros((2, 2)), atol=1e-6, rtol=0)
    near_fence = within_lane + torch.tensor([[0.0, 0.10], [0.0, -0.10]])
    torch.testing.assert_close(race.commands(near_fence, yaw)[:, 1], torch.tensor([-0.08, 0.08]))


@pytest.mark.parametrize("level", [RaceLevel.LEVEL2, RaceLevel.LEVEL3])
def test_lap_turns_along_a_bend_without_pulling_toward_center(level):
    track = RaceTrack(level)
    race = RaceProgress(track, 2, "cpu")
    bend = 0.25 * track.length if level == RaceLevel.LEVEL2 else np.mean(track.surface_bends[1])
    stations = torch.tensor([bend, bend if level == RaceLevel.LEVEL2 else track.length - bend])
    race.gate.copy_((stations / track.length * len(race.gates)).floor().long())
    indices = (stations / race.ds).round().long()
    centers = race._route_centers[race._route, indices]
    tangent = race._segment_tangent[race._route, indices]
    left = torch.stack((-tangent[:, 1], tangent[:, 0]), dim=1)
    yaw = torch.atan2(tangent[:, 1], tangent[:, 0])

    nominal = race.commands(centers, yaw)
    assert (nominal[:, 2].abs() > 0.01).all()
    for offset in (-0.40, 0.40):
        torch.testing.assert_close(race.commands(centers + offset * left, yaw)[:, 1:], nominal[:, 1:])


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


@pytest.mark.parametrize("shape", list(PillarShape))
def test_obstacles_and_friction_are_in_collision_asset(shape):
    track = RaceTrack(RaceLevel.LEVEL3).with_pillar_shape(shape)
    cfg = HumanoidGaitRlEnvCfg()
    cfg.play_mode()
    cfg.configure_race(track)
    assert cfg.episode_length_s == 180
    assert cfg.scene.pillar_contact.filter_shape_prim_expr == ["{ENV_REGEX_NS}/RaceTrack/Pillar_.*"]
    assert cfg.scene.pillar_contact.prim_path == cfg.scene.fence_contact.prim_path
    stage = Usd.Stage.Open(track.usd_path())
    parts = {p.name.split("_")[0] for p in track.pieces if p.collision}
    assert {"Pillar", "Box", "Stair", "Rough", "Wave", "Hill", "Fence"} <= parts
    pillars = [p for p in track.pieces if p.name.startswith("Pillar")]
    assert len(pillars) == 21
    vertex_counts = {PillarShape.SQUARE: 8, PillarShape.CIRCLE: 32, PillarShape.TRIANGLE: 6, PillarShape.HEXAGON: 12}
    for pillar in pillars:
        prim = stage.GetPrimAtPath(f"/RaceTrack/{pillar.name}")
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert len(pillar.vertices) == vertex_counts[shape]
        np.testing.assert_allclose(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()), pillar.vertices, atol=1e-5)
    swapped = Usd.Stage.Open(track.usd_path(swap_bend_materials=True))
    for material, friction, other in (("mud", 0.5, 1.5), ("dirt", 1.5, 0.5), ("road", 1.0, 1.0)):
        part = next(p for p in track.pieces if p.material == material and p.collision)
        path = "/RaceTrack/" + part.name
        points = UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get()
        assert len(points) == 8
        for layout, expected in ((stage, friction), (swapped, other)):
            prim = layout.GetPrimAtPath(path)
            assert prim.HasAPI(UsdPhysics.CollisionAPI)
            assert UsdGeom.Mesh(prim).GetPointsAttr().Get() == points
            bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            physics = UsdPhysics.MaterialAPI(bound.GetPrim())
            assert physics.GetStaticFrictionAttr().Get() == pytest.approx(expected)
            assert physics.GetDynamicFrictionAttr().Get() == pytest.approx(expected)
            if material != "road":
                assert prim.GetAttribute("mjc:priority").Get() == 1
