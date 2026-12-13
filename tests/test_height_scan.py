"""Check that the fused height scan preserves the policy's ray-hit observations."""

import numpy as np
import pytest
import torch
import warp as wp

from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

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
