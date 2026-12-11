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
        self._xy_sign = None
        if track.level.value == "LEVEL2":
            # The oval is symmetric about local x=0. Keep a fixed direction per environment.
            clockwise = torch.arange(count, device=device) >= (count + 1) // 2
            self._xy_sign = self.center.new_ones((count, 2))
            self._xy_sign[clockwise, 0] = -1.0
        self.ds = track.stations[1]
        self.previous = torch.zeros((count, 2), device=device)
        self.gate = torch.zeros(count, device=device, dtype=torch.long)
        self.farthest_progress = self.previous.new_zeros(count)
        self.forward_progress = torch.zeros_like(self.farthest_progress)
        gates = np.linspace(0, track.length, max(4, math.ceil(track.length / 2)) + 1)[1:]
        frames = [track.frame(s) for s in gates]
        self.gates = self.center.new_tensor(np.array([p for p, n in frames]))
        self.normals = self.center.new_tensor(np.array([n for p, n in frames]))
        self.tangents = torch.stack([self.normals[:, 1], -self.normals[:, 0]], dim=-1)
        if self.closed:
            gate_numbers = torch.arange(1, len(gates) + 1, device=device)
            gate_end = gate_numbers * len(self.center) // len(gates)
            offsets = torch.arange(-math.ceil(4 / self.ds), math.ceil(1 / self.ds) + 1, device=device)
            # Keep unwrapped indices for distance before the start and across the lap seam.
            self._nearby_segments = gate_end[:, None] + offsets
            self._nearby_indices = self._nearby_segments % len(self.center)
            self._segment_delta = self.center.roll(-1, dims=0) - self.center
            length = self._segment_delta.norm(dim=1, keepdim=True).clamp_min(1e-8)
            self._segment_tangent = self._segment_delta / length
            self._segment_inverse_length = length.squeeze(1).reciprocal()
            self._on_course = torch.ones(count, device=device, dtype=torch.bool)
            self.course_tangent = self._segment_tangent[0].expand(count, -1).clone()
            if self._xy_sign is not None:
                self.course_tangent *= self._xy_sign
        _, n = track.frame(0)
        yaw = math.atan2(-n[0], n[1])
        spawn_quat = self.center.new_tensor([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)])
        self.spawn_quat = spawn_quat.expand(count, -1)
        if self._xy_sign is not None:
            clockwise_yaw = math.pi - yaw
            clockwise_quat = self.center.new_tensor([0, 0, math.sin(clockwise_yaw / 2), math.cos(clockwise_yaw / 2)])
            self.spawn_quat = torch.where(self._xy_sign[:, :1] < 0, clockwise_quat, spawn_quat)
        # Curvature caps leave margin under the yaw-rate limit. Scale straight speed
        # until the ideal travel time leaves 10% of the episode for startup.
        tangent = np.gradient(track.center, axis=0)
        angle = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        cap = 0.88 / np.maximum(np.abs(np.gradient(angle, self.ds))[:-1], 0.001)
        factor = np.ones_like(cap)
        if track.level.value == "LEVEL3":
            factor[(track.stations[:-1] > 0.275 * track.length) & (track.stations[:-1] < 0.32 * track.length)] = 0.65
        # Preserve the LEVEL1 and LEVEL2 pace when the episode timeout increases.
        pace_time = {"LEVEL1": 10.0, "LEVEL2": 25.0}.get(track.level.value, track.timeout)
        travel_budget = 0.9 * pace_time
        cruise = track.length / travel_budget
        for _ in range(120):
            if np.sum(self.ds / np.minimum(cruise * factor, cap)) <= travel_budget:
                break
            cruise *= 1.04
        if not self.closed:
            cruise *= 1.05
        profile = np.minimum((speed or cruise) * factor, cap)
        if track.level.value == "LEVEL2":
            # The semicircles extend beyond the ends of the two straight sections.
            on_bend = np.abs(track.center[:-1, 0]) > track.oval_radius
            profile *= np.where(on_bend, 0.75, 1.25)
        self.speed = self.center.new_tensor(profile)

    def reset(self, ids):
        self.previous[ids] = 0
        self.gate[ids] = 0
        self.farthest_progress[ids] = 0
        self.forward_progress[ids] = 0
        if self.closed:
            self._on_course[ids] = True
            tangent = self._segment_tangent[0]
            self.course_tangent[ids] = tangent if self._xy_sign is None else tangent * self._xy_sign[ids]

    def _record_progress(self, station, eligible):
        station = torch.where(station.isfinite(), station.clamp(0.0, self.track.length), self.farthest_progress)
        farthest = torch.maximum(self.farthest_progress, station)
        self.forward_progress[:] = torch.where(eligible, farthest - self.farthest_progress, 0.0)
        # Keep the high-water mark even on invalid steps so re-entry cannot earn that distance again.
        self.farthest_progress.copy_(farthest)

    def record_sprint_progress(self, xy, failed):
        """Credit new forward distance only while the robot stays inside the lane."""
        x, y = xy.unbind(dim=1)
        inside = (y.abs() <= self.track.width / 2) & (self.previous[:, 1].abs() <= self.track.width / 2)
        self._record_progress(x, inside & ~failed)
        self.previous.copy_(xy)

    def _record_lap_progress(self, xy, failed):
        indices = self._nearby_indices[self.gate]
        offset = xy[:, None, :] - self.center[indices]
        tangent = self._segment_tangent[indices]
        fraction = ((offset * tangent).sum(dim=-1) * self._segment_inverse_length[indices]).clamp(0.0, 1.0)
        distance_sq = (offset - fraction[..., None] * self._segment_delta[indices]).square().sum(dim=-1)
        closest = distance_sq.argmin(dim=1, keepdim=True)
        segment = self._nearby_segments[self.gate].gather(1, closest).squeeze(1)
        station = (segment + fraction.gather(1, closest).squeeze(1)) * self.ds
        inside = distance_sq.gather(1, closest).squeeze(1) <= (self.track.width / 2) ** 2
        eligible = inside & self._on_course
        if failed is not None:
            eligible &= ~failed
        self._record_progress(station, eligible)
        self._on_course.copy_(inside)
        course_tangent = self._segment_tangent[segment % len(self.center)]
        if self._xy_sign is not None:
            course_tangent = course_tangent * self._xy_sign
        self.course_tangent.copy_(course_tangent)

    def commands(self, xy, yaw):
        if self._xy_sign is not None:
            xy = xy * self._xy_sign
            yaw = torch.where(self._xy_sign[:, 0] < 0, math.pi - yaw, yaw)
        cmd = xy.new_zeros(len(xy), 3)
        if not self.closed:
            x, y = xy.unbind(dim=1)
            target_x = (x + 1.5).clamp(0.0, self.track.length)
            target_yaw = torch.where(x < self.track.length, torch.atan2(-y, target_x - x), 0.0)
            speed = self.speed[0]
        else:
            # Search only near the next ordered gate to avoid switching to an adjacent lane.
            candidates = self._nearby_indices[self.gate]
            i = (self.center[candidates] - xy[:, None, :]).square().sum(-1).argmin(1)
            nearest = candidates.gather(1, i[:, None]).flatten()
            delta = self.center[(nearest + round(1.5 / self.ds)) % len(self.center)] - xy
            target_yaw = torch.atan2(delta[:, 1], delta[:, 0])
            speed = self.speed[nearest]
        error = target_yaw - yaw
        error = torch.atan2(error.sin(), error.cos())
        cmd[:, 0] = speed * (error.abs() < 1.0)
        if self._xy_sign is not None:
            error = error * self._xy_sign[:, 0]
        cmd[:, 2] = (2 * error).clamp(-1, 1)
        return cmd

    def update(self, xy, failed=None):
        if self._xy_sign is not None:
            xy = xy * self._xy_sign
        point = self.gates[self.gate]
        tangent = self.tangents[self.gate]
        before = ((self.previous - point) * tangent).sum(1)
        after = ((xy - point) * tangent).sum(1)
        alpha = (-before / (after - before).clamp_min(1.0e-8)).clamp(0, 1)
        crossing = self.previous + alpha[:, None] * (xy - self.previous)
        inside = ((crossing - point) * self.normals[self.gate]).sum(1).abs() <= self.track.width / 2
        passed = (before < 0) & (after >= 0) & inside
        done = passed & (self.gate == len(self.gates) - 1)
        self._record_lap_progress(xy, failed)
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
