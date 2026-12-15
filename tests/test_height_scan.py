"""Check that the fused height scan preserves the policy's ray-hit observations."""

import numpy as np
import pytest
import torch
import warp as wp

from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

from Miislab_humanoid_gait_RL.assets.race_track import PillarShape, RaceLevel, RaceTrack, combine_piece_meshes
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.height_scan import compute_track_heights


@pytest.mark.unit
def test_track_height_scan_matches_raycast_reference():
    vertices = np.array([[0, 0, 0.3], [2, 0, 0.3], [2, 2, 0.3], [0, 2, 0.3]], dtype=np.float32)
    mesh = convert_to_warp_mesh(vertices, np.array([[0, 1, 2], [0, 2, 3]]), "cpu")
    origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, -7.0, 2.0]])
    local_starts = torch.tensor([[0.5, 1.0, 20.0], [1.5, 1.0, 20.0], [3.0, 1.0, 20.0], [4.0, 1.0, 20.0]])
    starts = local_starts[None] + origins[:, None]
    directions = torch.zeros_like(starts)
    directions[..., 2] = -1.0
    ground_hits = torch.zeros_like(starts)
    ground_hits[..., 2] = torch.tensor([0.0, 0.5, 0.0, float("inf")]) + origins[:, 2:3]
    scanner_positions = origins + torch.tensor([0.0, 0.0, 0.7])

    local_hits = raycast_mesh(starts - origins[:, None], directions, mesh)[0][..., 2]
    ground = ground_hits[..., 2]
    surface = torch.maximum(ground, torch.where(local_hits.isfinite(), local_hits + origins[:, 2:3], ground))
    expected = (scanner_positions[:, 2:3] - surface - 0.5).clamp(-1.0, 1.0)
    actual = compute_track_heights(mesh, ground_hits, starts, directions, scanner_positions, origins)

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[0], torch.tensor([-0.1, -0.3, 0.2, -1.0]), atol=2e-6, rtol=0)


@pytest.mark.unit
def test_track_scan_uses_world_lane_width():
    vertices = np.array([[0, -1, 0.3], [2, -1, 0.3], [2, 1, 0.3], [0, 1, 0.3]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    narrow = convert_to_warp_mesh(vertices, faces, "cpu")
    vertices[:, 1] *= 1.5
    wide = convert_to_warp_mesh(vertices, faces, "cpu")
    origins = torch.zeros(2, 3)
    starts = torch.tensor([[[0.5, 1.25, 20.0]]] * 2)
    directions = torch.tensor([[[0.0, 0.0, -1.0]]] * 2)
    ground = torch.zeros_like(starts)
    scanner = torch.tensor([[0.0, 0.0, 0.7]] * 2)
    mesh_ids = wp.array([narrow.id, wide.id], dtype=wp.uint64, device="cpu")
    actual = compute_track_heights(narrow, ground, starts, directions, scanner, origins, world_mesh_ids=mesh_ids)
    torch.testing.assert_close(actual, torch.tensor([[0.2], [-0.1]]))


@pytest.mark.parametrize("shape", list(PillarShape))
def test_track_scan_detects_each_worlds_small_pillar_layout(shape):
    track = RaceTrack(RaceLevel.LEVEL3).with_pillar_shape(shape)
    variants = [track, track.with_swapped_small_pillar_layouts()]
    meshes = []
    for variant in variants:
        colliders = [piece for piece in variant.pieces if piece.collision]
        vertices, faces = combine_piece_meshes(colliders)
        meshes.append(convert_to_warp_mesh(vertices, faces, "cpu"))

    starts, _ = track.pillar_sections[1]
    (first_point, first_normal), (middle_point, middle_normal), (last_point, last_normal) = [
        track.frame(start + track.pillar_depth / 2) for start in starts
    ]
    outer = 0.32 + (track.width - 0.010 - 3 * 0.32) / 4
    pair_center = (0.32 + (track.width - 0.010 - 2 * 0.32) / 3) / 2
    xy = np.stack(
        [
            first_point + first_normal * outer,
            middle_point,
            middle_point + middle_normal * pair_center,
            last_point + last_normal * outer,
        ]
    )
    ray_starts = torch.tensor(np.column_stack([xy, np.full(len(xy), 2.0)]), dtype=torch.float32).repeat(2, 1, 1)
    ray_directions = torch.zeros_like(ray_starts)
    ray_directions[..., 2] = -1.0
    mesh_ids = wp.array([mesh.id for mesh in meshes], dtype=wp.uint64, device="cpu")
    origins = torch.zeros(2, 3)
    scanner = torch.tensor([[0.0, 0.0, 0.7]] * 2)
    actual = compute_track_heights(
        meshes[0], torch.zeros_like(ray_starts), ray_starts, ray_directions, scanner, origins, world_mesh_ids=mesh_ids
    )
    torch.testing.assert_close(actual, torch.tensor([[-0.94, 0.16, -0.94, 0.16], [0.16, 0.16, -0.94, -0.94]]))


def test_track_scan_hits_the_simplified_fence_between_posts():
    track = RaceTrack().with_lane_width(2.0)
    vertices, faces = combine_piece_meshes([piece for piece in track.pieces if piece.collision])
    mesh = convert_to_warp_mesh(vertices, faces, "cpu")
    # At mid-panel, a ray over the old rail now hits the full-height collider.
    starts = torch.tensor([[[0.5, -1.06, 2.0], [0.5, 0.0, 2.0], [0.5, 1.06, 2.0]]])
    directions = torch.tensor([[[0.0, 0.0, -1.0]] * 3])
    scanner = torch.tensor([[0.0, 0.0, 0.7]])
    actual = compute_track_heights(
        mesh, torch.zeros_like(starts), starts, directions, scanner, torch.zeros_like(scanner)
    )
    torch.testing.assert_close(actual, torch.tensor([[-0.71, 0.16, -0.71]]))


def test_track_scan_matches_fixed_hill_height_at_different_widths():
    track = RaceTrack(RaceLevel.LEVEL3)
    variants = [track.with_lane_width(width) for width in (2.8, 4.2)]
    meshes = []
    for variant in variants:
        vertices, faces = combine_piece_meshes([piece for piece in variant.pieces if piece.collision])
        meshes.append(convert_to_warp_mesh(vertices, faces, "cpu"))

    xy, _ = track.frame(track.raised_sections["Hill"].mean())
    origins = torch.zeros(2, 3)
    starts = torch.tensor([*xy, 2.0], dtype=torch.float32).expand(2, 1, 3).contiguous()
    directions = torch.tensor([[[0.0, 0.0, -1.0]]] * 2)
    scanner = torch.tensor([[0.0, 0.0, 0.7]] * 2)
    mesh_ids = wp.array([mesh.id for mesh in meshes], dtype=wp.uint64, device="cpu")
    heights = compute_track_heights(
        meshes[0], torch.zeros_like(starts), starts, directions, scanner, origins, world_mesh_ids=mesh_ids
    )
    expected_surface = torch.full((2, 1), 0.342)
    torch.testing.assert_close(heights, 0.7 - expected_surface - 0.5)


@pytest.mark.parametrize("width", [2.8, 4.2])
def test_fixed_four_level_stair_matches_usd_and_scan(width):
    from pxr import Usd, UsdGeom

    base = RaceTrack(RaceLevel.LEVEL3)
    variant = base.with_lane_width(width)
    count = 4
    pieces = [piece for piece in variant.pieces if piece.name.startswith("Stair_")]
    # Newton articulation views depend on uniform collider counts across worlds.
    assert [piece.name for piece in variant.pieces if piece.collision] == [
        piece.name for piece in base.pieces if piece.collision
    ]
    levels = [round(piece.vertices[0, 2], 9) for piece in pieces]
    levels = [level for i, level in enumerate(levels) if i == 0 or level != levels[i - 1]]
    height = 0.4455
    expected = variant.surface_height + height * np.r_[1:count, count, count - 1 : 0 : -1] / count
    np.testing.assert_allclose(levels, expected, atol=1e-8, rtol=0)

    stage = Usd.Stage.Open(variant.usd_path())
    for piece in pieces:
        usd = UsdGeom.Mesh(stage.GetPrimAtPath("/RaceTrack/" + piece.name))
        np.testing.assert_allclose(np.asarray(usd.GetPointsAttr().Get()), piece.vertices, atol=5e-6)

    vertices, faces = combine_piece_meshes(pieces)
    mesh = convert_to_warp_mesh(vertices, faces, "cpu")
    a, b = variant.raised_sections["Stair"]
    treads = np.r_[np.linspace(a, a + (b - a) / 3, count), np.linspace(b - (b - a) / 3, b, count)]
    xy = np.stack([variant.frame(s)[0] for s in (treads[:-1] + treads[1:]) / 2])
    starts = torch.tensor(np.column_stack([xy, np.full(len(xy), 2.0)]), dtype=torch.float32)[None]
    directions = torch.zeros_like(starts)
    directions[..., 2] = -1.0
    scanner = torch.tensor([[0.0, 0.0, 0.7]])
    actual = compute_track_heights(mesh, torch.zeros_like(starts), starts, directions, scanner, torch.zeros(1, 3))
    torch.testing.assert_close(actual, torch.as_tensor((0.2 - expected)[None], dtype=torch.float32))
