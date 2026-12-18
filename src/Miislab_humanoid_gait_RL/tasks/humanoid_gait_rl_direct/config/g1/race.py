"""Centerline commands, ordered lap gates, and robot finish-line geometry."""

import math

import numpy as np
import torch

from Miislab_humanoid_gait_RL.assets.race_track import Piece, RaceLevel, RaceTrack


def build_race_track(cfg) -> RaceTrack:
    """Build the shared geometry before USD generation and the height-scan mesh."""
    if cfg.race_level == RaceLevel.LEVEL4:
        # Keep Huang's 3.5 m lane and hidden fence colliders, independent of our LEVEL3 wall toggle.
        return RaceTrack(RaceLevel.LEVEL4)
    track = RaceTrack(cfg.race_level, cfg.track_width, cfg.sprint_length, cfg.oval_length)
    if track.level != RaceLevel.LEVEL3 or not cfg.level3_solid_walls:
        return track

    # Use the road cross-sections verbatim so adjacent convex walls meet even
    # around bends and the start seam. Extend outwards to preserve lane width.
    thickness = 0.12
    top = 1.30  # Measured from the wall base at track-local z = 0.
    pieces = []
    for part in track.pieces:
        if part.name.startswith("Fence_"):
            continue
        pieces.append(part)
        if not part.name.startswith("Surface_"):
            continue
        right = part.vertices[[0, 1], :2]
        left = part.vertices[[3, 2], :2]
        offset = (left - right) * (thickness / track.width)
        for side, lo, hi in (("Right", right - offset, right), ("Left", left, left + offset)):
            xy = np.vstack((lo, hi[::-1]))
            vertices = np.empty((8, 3))
            vertices[:4, :2] = vertices[4:, :2] = xy
            vertices[:4, 2] = top
            vertices[4:, 2] = 0.0
            pieces.append(Piece(f"Wall_{side}_{part.name}", vertices, "fence"))
    # RaceTrack.pieces is cached per instance. Both consumers read this same list.
    track.pieces[:] = pieces
    return track


def steering_scale(error):
    """Keep a crawl command while turning, including when facing backward."""
    return 0.15 + 0.85 * error.cos().clamp_min(0.0).square()


class RaceProgress:
    def __init__(self, track, count, device, speed=0.0):
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("forward_speed must be finite and nonnegative")
        self.track = track
        self.closed = track.level.value != "LEVEL1"
        self.center = torch.as_tensor(track.center[:-1].copy(), device=device, dtype=torch.float32)
        self.ds = track.stations[1]
        pillars = [piece.vertices for piece in track.pieces if piece.name.startswith("Pillar_")]
        if pillars:
            vertices = np.stack(pillars)
            self.pillar_boxes = self.center.new_tensor(np.stack((vertices.min(axis=1), vertices.max(axis=1))))
            self.pillar_bounds = self.pillar_boxes[:, :, :2]
        else:
            self.pillar_boxes = None
            self.pillar_bounds = None
        self.previous = torch.zeros((count, 2), device=device)
        self.gate = torch.zeros(count, device=device, dtype=torch.long)
        gates = np.linspace(0, track.length, max(4, math.ceil(track.length / 2)) + 1)[1:]
        frames = [track.frame(s) for s in gates]
        self.gates = self.center.new_tensor(np.array([p for p, n in frames]))
        self.normals = self.center.new_tensor(np.array([n for p, n in frames]))
        self.tangents = torch.stack([self.normals[:, 1], -self.normals[:, 0]], dim=-1)
        _, n = track.frame(0)
        yaw = math.atan2(-n[0], n[1])
        self.spawn_quat = self.center.new_tensor([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)])
        # Curvature caps leave margin under the yaw-rate limit. Scale straight speed
        # until the ideal travel time leaves 10% of the episode for startup.
        tangent = np.gradient(track.center, axis=0)
        angle = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        cap = 0.88 / np.maximum(np.abs(np.gradient(angle, self.ds))[:-1], 0.001)
        factor = np.ones_like(cap)
        if track.level.value == "LEVEL3":
            factor[(track.stations[:-1] > 0.275 * track.length) & (track.stations[:-1] < 0.32 * track.length)] = 0.65
        elif track.level == RaceLevel.LEVEL4:
            # Same reduction as LEVEL3, covering the full five-row forest on this course.
            first, last = track.pillar_bounds
            factor[(track.stations[:-1] >= first) & (track.stations[:-1] <= last)] = 0.65
            speed = speed or 1.0
        cruise = track.length / (0.9 * track.timeout)
        for _ in range(120):
            if np.sum(self.ds / np.minimum(cruise * factor, cap)) <= 0.9 * track.timeout:
                break
            cruise *= 1.04
        self.speed = self.center.new_tensor(np.minimum((speed or cruise) * factor, cap))

    def pillar_clearance(self, xy, velocity_xy):
        """Minimum distance to a pillar footprint along a short projected path."""
        return self.pillar_distances(xy, velocity_xy).amin(dim=(1, 2))

    def pillar_distances(self, xy, velocity_xy):
        """For each pillar, return current and projected distances at 0, 0.2 and 0.4 s."""
        lower, upper = self.pillar_bounds
        half_step = 0.2 * velocity_xy
        samples = torch.stack((xy, xy + half_step, xy + 2 * half_step), dim=1)
        samples = samples[:, :, None, :]
        separation = torch.maximum(lower - samples, samples - upper).clamp_min(0.0)
        return separation.norm(dim=-1)

    def reset(self, ids):
        self.previous[ids] = 0
        self.gate[ids] = 0

    def _nearby(self, xy):
        # Use the same neighborhood for steering and scoring to exclude adjacent lanes.
        gate_end = ((self.gate + 1) * len(self.center) / len(self.gates)).long()
        offsets = torch.arange(-math.ceil(4 / self.ds), math.ceil(1 / self.ds) + 1, device=xy.device)
        return (gate_end[:, None] + offsets) % len(self.center)

    def lane_speed(self, xy, velocity_xy):
        """Project velocity onto the closest local centerline segment."""
        indices = self._nearby(xy)
        start = self.center[indices]
        segment = self.center[(indices + 1) % len(self.center)] - start
        delta = xy[:, None, :] - start
        fraction = (delta * segment).sum(-1) / segment.square().sum(-1).clamp_min(1e-8)
        offset = delta - fraction.clamp(0, 1).unsqueeze(-1) * segment
        distance_sq, nearest = offset.square().sum(-1).min(1)
        direction = segment[torch.arange(len(xy), device=xy.device), nearest]
        tangent = torch.nn.functional.normalize(direction, dim=1)
        return (velocity_xy * tangent).sum(1), distance_sq <= (self.track.width / 2) ** 2

    def navigation_target(self, xy):
        """Use the same local 1.5 m lookahead for navigation and recovery training."""
        candidates = self._nearby(xy)
        i = (self.center[candidates] - xy[:, None, :]).square().sum(-1).argmin(1)
        nearest = candidates.gather(1, i[:, None]).flatten()
        return nearest, self.center[(nearest + round(1.5 / self.ds)) % len(self.center)] - xy

    def commands(self, xy, yaw):
        cmd = xy.new_zeros(len(xy), 3)
        if not self.closed:
            # Aim 1.5 m ahead on the centre line, including after lateral drift.
            error = torch.atan2(-xy[:, 1], torch.full_like(yaw, 1.5)) - yaw
            error = torch.atan2(error.sin(), error.cos())
            cmd[:, 0] = self.speed[0] * steering_scale(error)
            cmd[:, 2] = (2 * error).clamp(-1, 1)
            return cmd
        nearest, delta = self.navigation_target(xy)
        error = torch.atan2(delta[:, 1], delta[:, 0]) - yaw
        error = torch.atan2(error.sin(), error.cos())
        scale = steering_scale(error) if self.track.level.value == "LEVEL2" else (error.abs() < 1.0)
        cmd[:, 0] = self.speed[nearest] * scale
        cmd[:, 2] = (2 * error).clamp(-1, 1)
        return cmd

    def update(self, xy):
        point = self.gates[self.gate]
        tangent = self.tangents[self.gate]
        before = ((self.previous - point) * tangent).sum(1)
        after = ((xy - point) * tangent).sum(1)
        alpha = (-before / (after - before).clamp_min(1.0e-8)).clamp(0, 1)
        crossing = self.previous + alpha[:, None] * (xy - self.previous)
        inside = ((crossing - point) * self.normals[self.gate]).sum(1).abs() <= self.track.width / 2
        passed = (before < 0) & (after >= 0) & inside
        done = passed & (self.gate == len(self.gates) - 1)
        self.gate = (self.gate + passed.long()).clamp_max(len(self.gates) - 1)
        self.previous.copy_(xy)
        return done


def finish_vertices(robot, device):
    """Compute each rigid link's support vertices, including fingers without colliders."""
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull

    from isaaclab.utils.assets import retrieve_file_path

    stage = Usd.Stage.Open(retrieve_file_path(robot.cfg.spawn.usd_path))
    cache = UsdGeom.XformCache()
    names = list(robot.body_names)
    link_points = {name: [] for name in names}
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh):
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        elif prim.IsA(UsdGeom.Cube):
            half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
            vertices = np.array(np.meshgrid(*[[-half, half]] * 3)).reshape(3, -1).T
        else:
            continue
        owner = prim
        while owner and owner.GetName() not in link_points:
            owner = owner.GetParent()
        if owner and vertices.size:
            transform = np.asarray(
                cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(owner).GetInverse()
            )
            link_points[owner.GetName()].append(vertices @ transform[:3, :3] + transform[3, :3])
    bodies, points = [], []
    for body, name in enumerate(names):
        clouds = link_points[name]
        verts = np.concatenate(clouds) if clouds else np.zeros((1, 3))
        if len(verts) > 4 and np.linalg.matrix_rank(verts - verts[0]) == 3:
            verts = verts[ConvexHull(verts).vertices]
        bodies.extend([body] * len(verts))
        points.extend(verts)
    return torch.tensor(bodies, device=device), torch.as_tensor(np.asarray(points), device=device, dtype=torch.float32)
