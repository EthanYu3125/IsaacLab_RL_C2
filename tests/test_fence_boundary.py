import math

import numpy as np
import pytest
import torch

from Miislab_humanoid_gait_RL.assets.race_track import FENCE_OUTSIDE_OFFSET_M, RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1 import fence

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("level", list(RaceLevel))
def test_rotated_link_vertices_cross_each_worlds_fence(level, monkeypatch):
    track = RaceTrack(level)
    wide = track.with_lane_width(track.width + 0.6)
    # Both link origins remain in the lane. The hand extends 0.25 m along its local X.
    vertices = torch.tensor([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
    monkeypatch.setattr(fence, "finish_vertices", lambda *_: (torch.tensor([0, 1]), vertices))
    boundary = fence.FenceBoundary(None, [(track, False), (wide, False), (track, False)], "cpu")
    # Match the authored fence cross-section at a bend or on the sprint run-out.
    station = track.length + 0.5 if level == RaceLevel.LEVEL1 else track._panel_breaks[len(track._panel_breaks) // 4]
    center, normal = track.frame(station)
    center = torch.tensor(np.r_[center, 0.0], dtype=torch.float32)
    normal = torch.tensor(np.r_[normal, 0.0], dtype=torch.float32)
    origins = torch.tensor([[0.0, 0.0, 0.0], [25.0, 30.0, 1.0], [-50.0, 20.0, 0.0]])
    positions = (origins + center)[:, None, :].expand(-1, 2, -1).clone()
    positions[:, 1] += (track.width / 2 + FENCE_OUTSIDE_OFFSET_M - 0.17) * normal
    positions[:, 1, 2] += 1.2  # A hand above the top rail still counts.
    angles = torch.tensor([math.atan2(normal[1], normal[0])] * 2 + [math.atan2(-normal[1], -normal[0])])
    rotations = torch.zeros(3, 2, 4)
    rotations[:, 0, 3] = 1.0
    rotations[:, 1, 2] = (angles / 2).sin()
    rotations[:, 1, 3] = (angles / 2).cos()

    assert boundary.exceeded(positions, rotations, origins).tolist() == [True, False, False]
    positions[0, 1] -= 0.12 * normal
    assert not boundary.exceeded(positions, rotations, origins).any()
