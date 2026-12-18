"""Verify the Level 3 geometry kernels on CPU."""

from types import SimpleNamespace

import numpy as np
import torch

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1 import race_geometry


def test_level3_geometry_detects_finger_crossing_and_core_penetration(monkeypatch):
    track = RaceTrack(RaceLevel.LEVEL3)
    # The three representative link vertices lie at the pelvis, torso and a fingertip.
    monkeypatch.setattr(race_geometry, "finish_vertices", lambda *_: (torch.arange(3), torch.zeros(3, 3)))
    robot = SimpleNamespace(find_bodies=lambda _: ([0], ["pelvis"]))
    geometry = race_geometry.Level3Geometry(robot, track, torso_body_id=1, device="cpu")
    point, normal = track.frame(np.mean(track.raised_sections["Hill"]))
    positions = torch.tensor([*point, 0.8], dtype=torch.float32).expand(4, 3, 3).clone()
    positions[1, 2, :2] += torch.as_tensor(track.width / 2 * normal + 0.20 * normal, dtype=torch.float32)
    positions[2, 0, 2] = 0.25
    positions[3, 2, 2] = 0.25
    origins = torch.tensor([[0.0, 0.0, 0.0], [101.0, 0.0, 0.0], [0.0, 100.0, 0.0], [101.0, 100.0, 0.0]])
    rotations = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(4, 3, 4).contiguous()
    outside, penetrated = geometry.check(positions + origins[:, None, :], rotations, origins)
    assert outside.tolist() == [False, True, False, False]
    assert penetrated.tolist() == [False, False, True, False]
