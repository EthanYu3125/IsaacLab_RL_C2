import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from Miislab_humanoid_gait_RL.assets.race_track import FENCE_OUTSIDE_OFFSET_M, RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1 import fence

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("level", list(RaceLevel))
def test_fence_colliders_share_panel_edges(level):
    track = RaceTrack(level)
    for width in (track.width * 0.8, track.width * 1.2):
        variant = track.with_lane_width(width)
        walls = [piece for piece in variant.pieces if piece.name.startswith("Fence_")]
        panel_count = math.ceil(variant.length + 2.0) if level == RaceLevel.LEVEL1 else math.ceil(variant.length)
        assert len(walls) == 2 * panel_count
        for side in (walls[::2], walls[1::2]):
            vertices = np.stack([wall.vertices for wall in side])
            np.testing.assert_array_equal(vertices[:-1, [1, 2, 5, 6]], vertices[1:, [0, 3, 4, 7]])
            np.testing.assert_allclose(vertices[:, :4, 2], 0.91)
            np.testing.assert_array_equal(vertices[:, 4:, 2], 0.0)
            if level != RaceLevel.LEVEL1:
                np.testing.assert_allclose(vertices[-1, [1, 2, 5, 6]], vertices[0, [0, 3, 4, 7]], atol=1e-9)


def test_fence_usd_separates_visible_rails_and_posts_from_colliders():
    track = RaceTrack()
    walls = [piece for piece in track.pieces if piece.material == "fence" and piece.collision]
    visuals = [piece for piece in track.pieces if piece.material == "fence" and piece.visible]
    assert len(visuals) == 3 * len(walls)
    assert all(not piece.visible for piece in walls)
    assert all(not piece.collision for piece in visuals)

    stage = Usd.Stage.Open(track.usd_path(prioritize_friction=True))
    visible_fence = stage.GetPrimAtPath("/RaceTrack/Visual_fence")
    points = UsdGeom.Mesh(visible_fence).GetPointsAttr().Get()
    np.testing.assert_allclose(np.asarray(points), np.concatenate([piece.vertices for piece in visuals]), atol=1e-6)
    assert not visible_fence.HasAPI(UsdPhysics.CollisionAPI)
    for wall in walls:
        prim = stage.GetPrimAtPath(f"/RaceTrack/{wall.name}")
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdGeom.Mesh(prim).GetPurposeAttr().Get() == "guide"
        assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull"
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        assert material.GetPath().name == "fence"
        assert prim.GetAttribute("mjc:priority").Get() == 1


@pytest.mark.parametrize("level", list(RaceLevel))
def test_rotated_link_vertices_cross_each_worlds_fence(level, monkeypatch):
    track = RaceTrack(level)
    wide = track.with_lane_width(track.width + 0.6)
    names = ["pelvis", "left_elbow_roll_link", "left_palm_link", "right_palm_link", "left_two_link", "right_six_link"]
    robot = SimpleNamespace(body_names=names)
    # The forearm extends 0.25 m along its local X. The hand vertices below are already outside.
    vertices = torch.zeros(len(names), 3)
    vertices[1, 0] = 0.25
    monkeypatch.setattr(fence, "finish_vertices", lambda *_: (torch.arange(len(names)), vertices))
    boundary = fence.FenceBoundary(robot, [(track, False), (wide, False), (track, False)], "cpu")
    # Match the authored fence cross-section at a bend or on the sprint run-out.
    station = track.length + 0.5 if level == RaceLevel.LEVEL1 else track._panel_breaks[len(track._panel_breaks) // 4]
    center, normal = track.frame(station)
    center = torch.tensor(np.r_[center, 0.0], dtype=torch.float32)
    normal = torch.tensor(np.r_[normal, 0.0], dtype=torch.float32)
    origins = torch.tensor([[0.0, 0.0, 0.0], [25.0, 30.0, 1.0], [-50.0, 20.0, 0.0]])
    positions = (origins + center)[:, None, :].expand(-1, len(names), -1).clone()
    positions[:, 1] += (track.width / 2 + FENCE_OUTSIDE_OFFSET_M - 0.17) * normal
    positions[:, 1, 2] += 1.2  # A forearm above the top rail still counts.
    positions[:, 2:] += (wide.width / 2 + FENCE_OUTSIDE_OFFSET_M + 0.2) * normal
    angles = torch.tensor([math.atan2(normal[1], normal[0])] * 2 + [math.atan2(-normal[1], -normal[0])])
    rotations = torch.zeros(3, len(names), 4)
    rotations[..., 3] = 1.0
    rotations[:, 1, 2] = (angles / 2).sin()
    rotations[:, 1, 3] = (angles / 2).cos()

    assert boundary.exceeded(positions, rotations, origins).tolist() == [True, False, False]
    positions[0, 1] -= 0.12 * normal
    assert not boundary.exceeded(positions, rotations, origins).any()
    # The full geometry is still available to the other checks.
    torch.testing.assert_close(boundary.link_ids, torch.arange(len(names)))
