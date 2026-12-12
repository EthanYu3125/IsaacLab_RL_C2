"""Validate the nominal race-mesh height observation."""

import numpy as np
import pytest
import torch

from isaaclab.utils.warp import convert_to_warp_mesh

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.height_scan import (
    compute_track_heights,
    track_scan_mesh,
)


@pytest.mark.unit
def test_track_height_scan_uses_highest_surface_and_clips():
    vertices = np.array([[0, 0, 0.3], [2, 0, 0.3], [2, 2, 0.3], [0, 2, 0.3]], dtype=np.float32)
    mesh = convert_to_warp_mesh(vertices, np.array([[0, 1, 2], [0, 2, 3]]), "cpu")
    origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, -7.0, 2.0]])
    local_starts = torch.tensor(
        [[0.5, 1.0, 20.0], [1.5, 1.0, 20.0], [3.0, 1.0, 20.0], [4.0, 1.0, 20.0], [5.0, 1.0, 20.0]]
    )
    starts = local_starts[None] + origins[:, None]
    directions = torch.zeros_like(starts)
    directions[..., 2] = -1.0
    ground_hits = torch.zeros_like(starts)
    ground_hits[..., 2] = torch.tensor([0.0, 0.5, 0.0, float("inf"), -2.0]) + origins[:, 2:3]
    scanner_positions = origins + torch.tensor([0.0, 0.0, 0.7])

    actual = compute_track_heights(mesh, ground_hits, starts, directions, scanner_positions, origins)

    expected = torch.tensor([[-0.1, -0.3, 0.2, -1.0, 1.0]]).expand(2, -1)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)


@pytest.mark.unit
def test_level3_worlds_scan_the_same_obstacles_at_nominal_heights():
    track = RaceTrack(RaceLevel.LEVEL3)
    mesh = track_scan_mesh(track.pieces, "cpu")
    # Stairs, boxes and pillars have level tops at the ray probe.
    parts = [
        max(
            (part for part in track.pieces if part.name.startswith(prefix)),
            key=lambda part: part.vertices[0, 2],
        )
        for prefix in ("Stair_", "Box_", "Pillar_")
    ]
    probes = [[*part.vertices[:4, :2].mean(axis=0), 20.0] for part in parts]
    origins = torch.tensor([[0.0, 0.0, 0.0], [60.0, -20.0, 2.0]])
    local_starts = torch.tensor(np.asarray(probes), dtype=torch.float32)
    starts = local_starts[None] + origins[:, None]
    directions = torch.zeros_like(starts)
    directions[..., 2] = -1.0
    ground_hits = torch.zeros_like(starts)
    ground_hits[..., 2] = origins[:, 2:3]
    actual = compute_track_heights(
        mesh,
        ground_hits,
        starts,
        directions,
        origins + torch.tensor([0.0, 0.0, 0.7]),
        origins,
    )
    expected = torch.tensor([0.2 - part.vertices[0, 2] for part in parts], dtype=torch.float32)
    torch.testing.assert_close(actual, expected.expand(2, -1), atol=4e-6, rtol=0.0)
