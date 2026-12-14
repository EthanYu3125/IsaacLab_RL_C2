"""Centerline commands, ordered lap gates, and robot finish-line geometry."""

import math

import numpy as np
import torch


class RaceProgress:
    def __init__(self, track, count, device, speed=0.0, *, randomize_speed=False):
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("forward_speed must be finite and nonnegative")
        self.track = track
        self.closed = track.level.value != "LEVEL1"
        self._level3 = track.level.value == "LEVEL3"
        self.center = torch.as_tensor(track.center[:-1].copy(), device=device, dtype=torch.float32)
        self.ds = track.stations[1]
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
        self.speed = self._speed_profile(speed)
        self.speed_scale = self.center.new_ones(count) if self._level3 and randomize_speed else None
        if self._level3:
            self._segment_delta = self.center.roll(-1, dims=0) - self.center
            segment_length = self._segment_delta.norm(dim=1, keepdim=True)
            self._segment_tangent = self._segment_delta / segment_length
            self._segment_inverse_length = segment_length.squeeze(1).reciprocal()
            self._section_entries = self.center.new_tensor([track.pillar_bounds[0], *track.bend_speed_bounds[:, 0]])
            entry_indices = (self._section_entries / self.ds).ceil().long()
            self._section_entry_speeds = self.speed[entry_indices % len(self.center)]

    def _speed_profile(self, speed):
        track = self.track
        tangent = np.gradient(track.center, axis=0)
        angle = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        curvature = np.abs(np.gradient(angle, self.ds))[:-1]
        if self._level3:
            stations = track.stations[:-1]
            profile = np.where(curvature >= 0.15, 0.8, 1.8)
            for (entry, exit), bend_speed in zip(track.bend_speed_bounds, (0.8, 1.2), strict=True):
                profile[(stations >= entry) & (stations < exit)] = bend_speed
            entry, exit = track.pillar_bounds
            profile[(stations >= entry) & (stations <= exit)] = 0.7
            return self.center.new_tensor(profile)

        # Curvature caps leave margin under the yaw-rate limit. Scale straight speed
        # until the ideal travel time leaves 10% of the episode for startup.
        cap = 0.88 / np.maximum(curvature, 0.001)
        cruise = track.length / (0.9 * track.timeout)
        for _ in range(120):
            if np.sum(self.ds / np.minimum(cruise, cap)) <= 0.9 * track.timeout:
                break
            cruise *= 1.04
        return self.center.new_tensor(np.minimum(speed or cruise, cap))

    def reset(self, ids):
        self.previous[ids] = 0
        self.gate[ids] = 0
        if self.speed_scale is not None:
            self.speed_scale[ids] = self.speed_scale.new_empty(len(ids)).uniform_(0.6, 1.4)

    def commands(self, xy, yaw):
        cmd = xy.new_zeros(len(xy), 3)
        if not self.closed:
            cmd[:, 0] = self.speed[0]
            return cmd
        # Search only near the next ordered gate to avoid switching to an adjacent lane.
        gate_end = ((self.gate + 1) * len(self.center) / len(self.gates)).long()
        offsets = torch.arange(-math.ceil(4 / self.ds), math.ceil(1 / self.ds) + 1, device=xy.device)
        candidates = (gate_end[:, None] + offsets) % len(self.center)
        i = (self.center[candidates] - xy[:, None, :]).square().sum(-1).argmin(1)
        nearest = candidates.gather(1, i[:, None]).flatten()
        lookahead = self.center[(nearest + round(1.5 / self.ds)) % len(self.center)]
        delta = lookahead - xy
        speed = self.speed[nearest]
        if self._level3:
            center = self.center[nearest]
            tangent_x, tangent_y = self._segment_tangent[nearest].unbind(dim=1)
            center_dx, center_dy = (center - xy).unbind(dim=1)
            lateral_error = tangent_x * center_dy - tangent_y * center_dx
            correction = (lateral_error.abs() - 0.50).clamp_min(0.0) * lateral_error.sign()
            normal = torch.stack((-tangent_y, tangent_x), dim=1)
            delta = lookahead - center + correction[:, None] * normal
            speed = self._section_approach_speed(xy, nearest, speed)
            if self.speed_scale is not None:
                speed = speed * self.speed_scale
        error = torch.atan2(delta[:, 1], delta[:, 0]) - yaw
        error = torch.atan2(error.sin(), error.cos())
        aligned = error.abs() < 1.0
        cmd[:, 0] = speed * aligned
        if self._level3:
            lateral_projection = tangent_x * yaw.cos() + tangent_y * yaw.sin()
            cmd[:, 1] = (0.8 * correction).clamp(-0.40, 0.40) * lateral_projection * aligned
        cmd[:, 2] = (2 * error).clamp(-1, 1)
        return cmd

    def _section_approach_speed(self, xy, nearest, speed):
        sections = torch.stack((nearest - 1, nearest), dim=1) % len(self.center)
        offsets = xy[:, None, :] - self.center[sections]
        tangent = self._segment_tangent[sections]
        fraction = ((offsets * tangent).sum(dim=-1) * self._segment_inverse_length[sections]).clamp(0.0, 1.0)
        distance_sq = (offsets - fraction[..., None] * self._segment_delta[sections]).square().sum(dim=-1)
        closest = distance_sq.argmin(dim=1, keepdim=True)
        station = ((sections + fraction).gather(1, closest).squeeze(1) * self.ds) % self.track.length
        remaining = self._section_entries - station[:, None]
        blend = (1.0 - remaining / 1.5).clamp(0.0, 1.0)
        speed = speed[:, None]
        ramp = torch.lerp(speed, self._section_entry_speeds, blend)
        return torch.where(remaining > -self.ds / 2, torch.minimum(speed, ramp), speed).amin(dim=1)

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
