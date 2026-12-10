"""Centerline commands, ordered lap gates, and robot finish-line geometry."""

import math

import numpy as np
import torch


class RaceProgress:
    def __init__(self, track, count, device, speed=0.0):
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("forward_speed must be finite and nonnegative")
        self.track = track
        self.closed = track.level.value != "LEVEL1"
        self.center = torch.as_tensor(track.center[:-1].copy(), device=device, dtype=torch.float32)
        self.ds = track.stations[1]
        self.previous = torch.zeros((count, 2), device=device)
        self.gate = torch.zeros(count, device=device, dtype=torch.long)
        if not self.closed:
            self.farthest_x = self.previous.new_zeros(count)
            self.forward_progress = torch.zeros_like(self.farthest_x)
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
        # Keep the LEVEL1 walking speed independent of the episode timeout.
        travel_budget = 0.9 * (track.timeout if self.closed else 10.0)
        cruise = track.length / travel_budget
        for _ in range(120):
            if np.sum(self.ds / np.minimum(cruise * factor, cap)) <= travel_budget:
                break
            cruise *= 1.04
        if not self.closed:
            cruise *= 1.05
        self.speed = self.center.new_tensor(np.minimum((speed or cruise) * factor, cap))

    def reset(self, ids):
        self.previous[ids] = 0
        self.gate[ids] = 0
        if not self.closed:
            self.farthest_x[ids] = 0
            self.forward_progress[ids] = 0

    def record_sprint_progress(self, xy, failed):
        """Credit new forward distance only while the robot stays inside the lane."""
        x, y = xy.unbind(dim=1)
        inside = (y.abs() <= self.track.width / 2) & (self.previous[:, 1].abs() <= self.track.width / 2)
        bounded_x = torch.where(x.isfinite(), x.clamp(0.0, self.track.length), self.farthest_x)
        farthest_x = torch.maximum(self.farthest_x, bounded_x)
        self.forward_progress[:] = torch.where(inside & ~failed, farthest_x - self.farthest_x, 0.0)
        # Keep the high-water mark even on invalid steps so that re-entry cannot earn it again.
        self.farthest_x.copy_(farthest_x)
        self.previous.copy_(xy)

    def commands(self, xy, yaw):
        cmd = xy.new_zeros(len(xy), 3)
        if not self.closed:
            x, y = xy.unbind(dim=1)
            target_x = (x + 1.5).clamp(0.0, self.track.length)
            target_yaw = torch.where(x < self.track.length, torch.atan2(-y, target_x - x), 0.0)
            speed = self.speed[0]
        else:
            # Search only near the next ordered gate to avoid switching to an adjacent lane.
            gate_end = ((self.gate + 1) * len(self.center) / len(self.gates)).long()
            offsets = torch.arange(-math.ceil(4 / self.ds), math.ceil(1 / self.ds) + 1, device=xy.device)
            candidates = (gate_end[:, None] + offsets) % len(self.center)
            i = (self.center[candidates] - xy[:, None, :]).square().sum(-1).argmin(1)
            nearest = candidates.gather(1, i[:, None]).flatten()
            delta = self.center[(nearest + round(1.5 / self.ds)) % len(self.center)] - xy
            target_yaw = torch.atan2(delta[:, 1], delta[:, 0])
            speed = self.speed[nearest]
        error = target_yaw - yaw
        error = torch.atan2(error.sin(), error.cos())
        cmd[:, 0] = speed * (error.abs() < 1.0)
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
