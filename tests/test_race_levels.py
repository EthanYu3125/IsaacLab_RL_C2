from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress, build_race_track


@pytest.mark.parametrize(
    ("level", "length", "timeout"),
    [(RaceLevel.LEVEL1, 12.0, 10), (RaceLevel.LEVEL2, 63.0, 25), (RaceLevel.LEVEL3, 110.655, 40),
     (RaceLevel.LEVEL4, 110.655, 140)],
)
def test_track_geometry_and_speed_budget(level, length, timeout):
    track = RaceTrack(level, sprint_length=12, oval_length=63)
    assert track.length == pytest.approx(length, abs=0.001)
    assert track.timeout == timeout
    race = RaceProgress(track, 2, "cpu")
    assert float((race.ds / race.speed).sum()) < timeout
    commands = race.commands(torch.zeros(2, 2), torch.zeros(2))
    assert torch.all(commands[:, 0] > 0) and torch.all(commands[:, 1] == 0)
    if level == RaceLevel.LEVEL1:
        assert commands[:, 2].abs().sum() == 0
    else:
        reverse = race.commands(torch.zeros(2, 2), torch.full((2,), 3.14))
        if level == RaceLevel.LEVEL2:
            assert (reverse[:, 0] > 0).all()
        else:
            assert reverse[:, 0].sum() == 0


def test_sprint_steering_and_speed_floor():
    race = RaceProgress(RaceTrack(RaceLevel.LEVEL1), 7, "cpu", speed=1.2)
    xy = torch.zeros(7, 2)
    xy[-2:, 1] = torch.tensor([0.5, -0.5])
    yaw = torch.tensor([0.0, 0.999, 1.001, np.pi / 2, -3.14, 0.0, 0.0], dtype=torch.float32)
    cmd = race.commands(xy, yaw)
    assert cmd[0, 0].item() == pytest.approx(1.2)
    assert cmd[1, 0] > cmd[2, 0] > cmd[3, 0]
    assert (cmd[1, 0] - cmd[2, 0]).item() < 0.005
    assert torch.allclose(cmd[3:5, 0], torch.full((2,), 0.18))
    assert cmd[3, 2] < 0 < cmd[4, 2]
    assert cmd[5, 2] < 0 < cmd[6, 2]


@pytest.mark.parametrize("level", [RaceLevel.LEVEL2, RaceLevel.LEVEL3, RaceLevel.LEVEL4])
def test_ordered_lap_and_independent_reset(level):
    track = RaceTrack(level)
    race = RaceProgress(track, 2, "cpu")
    assert not race.update(torch.zeros(2, 2)).any()
    # World 1 remains at start as world 0 completes a full lap.
    results = []
    for s in np.arange(0.10, track.length + 0.2, 0.1):
        xy = np.stack([track.frame(s)[0], np.zeros(2)])
        results.append(race.update(torch.tensor(xy, dtype=torch.float32)).clone())
    result = torch.stack(results)
    assert result[:, 0].sum() == 1 and result[:, 1].sum() == 0
    race.reset(torch.tensor([0]))
    assert race.gate.tolist() == [0, 0]
    # Crossing the start stripe backwards or jumping to the last gate cannot finish.
    for s in (-0.1, -1.0, 0.1, track.length - 2.0, 0.1):
        assert not race.update(torch.tensor([track.frame(s)[0].tolist()] * 2)).any()


def test_level4_huang_geometry_and_commands():
    cfg = SimpleNamespace(race_level="LEVEL4", track_width=2.5, level3_solid_walls=True)
    track = build_race_track(cfg)
    assert track.width == 3.5 and len(track.pillar_starts) == 5
    assert sum(p.name.startswith("Pillar_") for p in track.pieces) == 9
    assert max(p.vertices[:, 2].max() for p in track.pieces if p.name.startswith("Stair_")) == pytest.approx(0.4855)
    fences = [p for p in track.pieces if p.name.startswith("Fence_")]
    assert len(fences) == 222 and all(p.collision and not p.visible for p in fences)
    assert all(p.vertices[:, 2].max() == 0.91 for p in fences)
    assert not any(p.collision for p in track.pieces if p.name.startswith(("FencePost_", "FenceRail_")))
    stage = Usd.Stage.Open(track.usd_path())
    for material, friction in (("mud", 0.5), ("dirt", 1.5)):
        part = next(p for p in track.pieces if p.material == material and p.collision)
        prim = stage.GetPrimAtPath("/RaceTrack/" + part.name)
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        assert UsdPhysics.MaterialAPI(bound.GetPrim()).GetDynamicFrictionAttr().Get() == pytest.approx(friction)
    race = RaceProgress(track, 2, "cpu")
    assert race.commands(torch.zeros(2, 2), torch.zeros(2))[:, 0].tolist() == [1., 1.]
    assert race.speed.max() == 1.
    rows = np.searchsorted(track.stations, track.pillar_starts + 0.16)
    assert torch.allclose(race.speed[rows], torch.full((5,), 0.65))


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


def test_level3_solid_walls_match_road_and_usd():
    cfg = SimpleNamespace(race_level="LEVEL3", track_width=2.5, sprint_length=10, oval_length=50,
                          level3_solid_walls=True)
    track = build_race_track(cfg)
    cfg.level3_solid_walls = False
    original = build_race_track(cfg)
    assert track.usd_path() != original.usd_path()
    stage = Usd.Stage.Open(track.usd_path())
    assert not any(p.GetName().startswith("Fence_") for p in stage.Traverse())
    roads = [p for p in track.pieces if p.name.startswith("Surface_")]
    assert len(roads) == 111
    for side, inner in (("Left", [0, 1]), ("Right", [3, 2])):
        walls = [p for p in track.pieces if p.name.startswith(f"Wall_{side}_")]
        assert len(walls) == len(roads)
        for wall, road, following in zip(walls, roads, walls[1:] + walls[:1], strict=True):
            v = wall.vertices
            assert wall.collision and wall.material == "fence"
            np.testing.assert_array_equal(v[inner, :2], road.vertices[[3, 2] if side == "Left" else [0, 1], :2])
            np.testing.assert_allclose(v[[1, 2, 5, 6]], following.vertices[[0, 3, 4, 7]], atol=1e-10)
            np.testing.assert_allclose(v[:, 2], [1.30] * 4 + [0.0] * 4)
            np.testing.assert_allclose(np.linalg.norm(v[[0, 1]] - v[[3, 2]], axis=1), 0.12)
            prim = stage.GetPrimAtPath("/RaceTrack/" + wall.name)
            assert prim.HasAPI(UsdPhysics.CollisionAPI)
            assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull"
            np.testing.assert_array_equal(UsdGeom.Mesh(prim).GetPointsAttr().Get(), v.astype(np.float32))
    # Only the boundary changes. Everything else, including randomized terrain, must match.
    before = [p for p in original.pieces if not p.name.startswith("Fence_")]
    after = [p for p in track.pieces if not p.name.startswith("Wall_")]
    for a, b in zip(before, after, strict=True):
        assert (a.name, a.material, a.collision) == (b.name, b.material, b.collision)
        np.testing.assert_array_equal(a.vertices, b.vertices)


@pytest.mark.parametrize("level", list(RaceLevel))
def test_original_fences_available_on_all_levels(level):
    cfg = SimpleNamespace(race_level=level, track_width=2.5, sprint_length=10, oval_length=50,
                          level3_solid_walls=level != RaceLevel.LEVEL3)
    track = build_race_track(cfg)
    assert any(p.name.startswith("Fence_") and p.collision for p in track.pieces)
    assert track.usd_path() == RaceTrack(level).usd_path()
