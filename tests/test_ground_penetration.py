import numpy as np
import torch

from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.ground_penetration import GroundPenetration


def test_penetration_uses_body_vertices_and_each_worlds_drivable_surface():
    flat = RaceTrack()
    level3 = RaceTrack(RaceLevel.LEVEL3)
    narrow = level3.with_lane_width(2.8)
    wide = level3.with_lane_width(4.2)
    center, normal = level3.frame(np.mean(level3.raised_sections["Hill"]))
    hill_edge = center + 1.65 * normal
    pillar_start = level3.pillar_sections[1][0][0]  # The first row's single pillar is on the centerline.
    pillar_xy, _ = level3.frame(pillar_start + level3.pillar_depth / 2)
    layouts = [(flat, False), (flat, False), (wide, False), (narrow, False), (wide, True)]
    origins = torch.tensor([[0, 0, 0], [20, 5, 0], [40, 60, 0], [50, 100, 0], [-20, -50, 0]], dtype=torch.float32)
    # The link origins are above the tested vertices by 8 cm.
    points = torch.tensor(
        [[4.0, 0.0, -0.02], [4.0, 0.0, 0.01], [*hill_edge, 0.24], [*hill_edge, 0.24], [*pillar_xy, 0.30]],
        dtype=torch.float32,
    )
    positions = torch.stack((points + origins + torch.tensor([0, 0, 0.08]), points + origins + 1.0), dim=1)
    rotations = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(len(layouts), 2, 4).contiguous()
    penetration = GroundPenetration(layouts, torch.tensor([0, 1]), torch.tensor([[0, 0, -0.08], [0, 0, 0]]), "cpu")
    assert penetration.exceeded(positions, rotations, origins).tolist() == [True, False, True, False, False]
