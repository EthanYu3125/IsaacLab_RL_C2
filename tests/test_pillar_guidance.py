import math

import numpy as np
import pytest
import torch

from Miislab_humanoid_gait_RL.assets.race_track import WIDTH_MULTIPLIERS, RaceLevel, RaceTrack
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.pillar_guidance import (
    PILLAR_GUIDANCE_TRANSITION_M,
    PillarRouteGuidance,
)
from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race import RaceProgress


@pytest.mark.parametrize("width_scale", WIDTH_MULTIPLIERS)
def test_both_pillar_routes_clear_the_collision_geometry(width_scale):
    base = RaceTrack(RaceLevel.LEVEL3)
    track = base.with_lane_width(base.width * width_scale)
    stations = []
    for first, last in track.pillar_section_bounds:
        start = track.length - last - PILLAR_GUIDANCE_TRANSITION_M
        end = track.length - first + PILLAR_GUIDANCE_TRANSITION_M
        stations.extend(np.linspace(start, end, math.ceil((end - start) / 0.02) + 1))
    samples = torch.tensor(stations, dtype=torch.float32)
    guidance = PillarRouteGuidance(track, [track.width] * (2 * len(samples)), "cpu")
    guidance.route_choices[len(samples) :] = 1
    offset, _, active = guidance.sample(samples.repeat(2))
    assert active.all()
    left, right = offset.chunk(2)
    assert left.max() > 0.2
    torch.testing.assert_close(left, -right)

    frames = np.stack([track.frame(-station) for station in samples.tolist()])
    points = frames[:, 0] - frames[:, 1] * left.numpy()[:, None]
    mirrored = frames[:, 0] - frames[:, 1] * right.numpy()[:, None]
    points = np.concatenate((points, mirrored))
    colliders = [p for p in track.pieces if p.name.startswith(("Pillar_", "Fence_")) and p.collision]
    for part in colliders:
        # Measure distance to the actual top polygon, treating its interior as zero clearance.
        vertices = part.vertices[:4, :2]
        edge = np.roll(vertices, -1, axis=0) - vertices
        relative = points[:, None] - vertices
        along = np.clip((relative * edge).sum(axis=-1) / (edge * edge).sum(axis=-1), 0.0, 1.0)
        distance = np.linalg.norm(relative - along[..., None] * edge, axis=-1)
        cross = edge[:, 0] * relative[..., 1] - edge[:, 1] * relative[..., 0]
        assert not ((cross >= 0.0).all(axis=1) | (cross <= 0.0).all(axis=1)).any()
        assert distance.min() >= 0.225 - 1e-4


def test_pillar_route_sampling_is_seeded_and_reset_is_per_environment():
    track = RaceTrack(RaceLevel.LEVEL3)
    race = RaceProgress(track, 16, "cpu", pillar_route_guidance=True)
    ids = torch.arange(16)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        race.reset(ids)
        before = race.pillar_guidance.route_choices.clone()
        torch.manual_seed(42)
        race.reset(ids)
        torch.testing.assert_close(race.pillar_guidance.route_choices, before)
        assert ((before == 0).any(dim=0) & (before == 1).any(dim=0)).all()
        torch.manual_seed(75)
        race.reset(ids[:4])
    after_reset = race.pillar_guidance.route_choices.clone()
    assert not torch.equal(after_reset[:4], before[:4])
    torch.testing.assert_close(after_reset[4:], before[4:])
    race.commands(torch.zeros(16, 2), torch.zeros(16))
    torch.testing.assert_close(race.pillar_guidance.route_choices, after_reset)


def test_guided_commands_follow_the_same_physical_path_in_both_directions():
    track = RaceTrack(RaceLevel.LEVEL3)
    guided = RaceProgress(track, 2, "cpu", pillar_route_guidance=True)
    ordinary = RaceProgress(track, 2, "cpu")
    first, last = track.pillar_section_bounds[0]
    entry = track.length - last - PILLAR_GUIDANCE_TRANSITION_M
    exit = track.length - first + PILLAR_GUIDANCE_TRANSITION_M

    def commands(race, station):
        travel = torch.tensor([track.length - station, station])
        race.gate[:] = (travel / track.length * len(race.gates)).long()
        point, normal = track.frame(-station)
        yaw = math.atan2(-normal[0], normal[1])
        return race.commands(torch.tensor(point, dtype=torch.float32).expand(2, -1), torch.tensor([yaw, yaw + math.pi]))

    for station in (entry, exit):
        offset, slope, _ = guided.pillar_guidance.sample(torch.full((2,), station))
        torch.testing.assert_close(offset, torch.zeros(2))
        torch.testing.assert_close(slope, torch.zeros(2))
    for station in (entry - 0.01, entry + 0.001, exit - 0.001, exit + 0.01):
        torch.testing.assert_close(commands(guided, station), commands(ordinary, station), atol=0.004, rtol=0)

    inside = track.length - last + track.pillar_depth / 2
    cmd = commands(guided, inside)
    plain = commands(ordinary, inside)
    torch.testing.assert_close(cmd[:, 0], plain[:, 0])
    assert guided.pillar_guidance_active.all()
    assert not ordinary.pillar_guidance_active.any()
    assert cmd[0, 1] < 0 and cmd[1, 1] > 0
    torch.testing.assert_close(cmd[0, 1], -cmd[1, 1], atol=3e-5, rtol=0)
    assert cmd[0, 2] < plain[0, 2] and cmd[1, 2] > plain[1, 2]

    # An unsupported narrow lane falls back to the same ordinary commands.
    narrow = track.with_lane_width(0.5)
    fallback = RaceProgress(narrow, 2, "cpu", pillar_route_guidance=True)
    torch.testing.assert_close(commands(fallback, inside), commands(RaceProgress(narrow, 2, "cpu"), inside))
    assert not fallback.pillar_guidance_active.any()
