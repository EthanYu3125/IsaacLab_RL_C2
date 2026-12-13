"""Centerline commands, ordered lap gates, and robot finish-line geometry."""

import math

import numpy as np
import torch


class RaceProgress:
    def __init__(self, track, count, device, speed=0.0, *, randomize_speed=False, lane_widths=None):
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("forward_speed must be finite and nonnegative")
        self.track = track
        self.closed = track.level.value != "LEVEL1"
        self._level3 = track.level.value == "LEVEL3"
        self._randomize_speed = self._level3 and randomize_speed
        self.center = torch.as_tensor(track.center[:-1].copy(), device=device, dtype=torch.float32)
        self.ds = track.stations[1]
        self.previous = torch.zeros((count, 2), device=device)
        self.half_widths = (
            self.previous.new_full((count,), track.width / 2)
            if lane_widths is None
            else self.previous.new_tensor(lane_widths) / 2
        )
        self.gate = torch.zeros(count, device=device, dtype=torch.long)
        self.farthest_progress = self.previous.new_zeros(count)
        self.forward_progress = torch.zeros_like(self.farthest_progress)
        if self._randomize_speed:
            self.speed_scale = self.center.new_ones(count)
        gates = np.linspace(0, track.length, max(4, math.ceil(track.length / 2)) + 1)[1:]
        frames = [track.frame(s) for s in gates]
        self.gates = self.center.new_tensor(np.array([p for p, n in frames]))
        self.normals = self.center.new_tensor(np.array([n for p, n in frames]))
        self.tangents = torch.stack([self.normals[:, 1], -self.normals[:, 0]], dim=-1)
        self.speed = self._speed_profile(speed)
        _, n = track.frame(0)
        yaw = math.atan2(-n[0], n[1])
        spawn_quat = self.center.new_tensor([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)])
        self.spawn_quat = spawn_quat.expand(count, -1)
        if self.closed:
            # Keep a fixed direction per environment, giving the extra world to CCW.
            self._route = (torch.arange(count, device=device) >= (count + 1) // 2).long()
            self._prepare_lap_routes(gates)
            clockwise_yaw = math.pi - yaw if track.level.value == "LEVEL2" else yaw + math.pi
            clockwise_quat = self.center.new_tensor([0, 0, math.sin(clockwise_yaw / 2), math.cos(clockwise_yaw / 2)])
            self.spawn_quat = torch.stack([spawn_quat, clockwise_quat])[self._route]
        if self._level3:
            pillars = [track.pillar_starts[0], track.pillar_starts[-1] + track.pillar_depth]
            sections = np.vstack([pillars, track.surface_bends])
            self._section_entries = self.center.new_tensor(np.stack([sections[:, 0], track.length - sections[:, 1]]))
            entry_index = self._section_entries / self.ds
            lower = entry_index.floor().long()
            route = torch.arange(2, device=device)[:, None]
            entry_speed = torch.lerp(
                self._route_speeds[route, lower % len(self.center)],
                self._route_speeds[route, (lower + 1) % len(self.center)],
                entry_index - lower,
            )
            # Bend boundaries follow the physical panels. Take their target speed
            # from the first sample inside, so a preceding straight cannot raise it.
            entry_speed[:, 1:] = self._route_speeds[route, entry_index[:, 1:].ceil().long() % len(self.center)]
            self._section_entry_speeds = entry_speed
            self._entry_margin = self.center.new_tensor([0.0, self.ds / 2, self.ds / 2])

    def _speed_profile(self, speed):
        track = self.track
        # Curvature caps leave margin under the yaw-rate limit. Scale straight speed
        # until the ideal travel time leaves 10% of the reference time for startup.
        tangent = np.gradient(track.center, axis=0)
        angle = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        curvature = np.abs(np.gradient(angle, self.ds))[:-1]
        cap = 0.88 / np.maximum(curvature, 0.001)
        factor = np.ones_like(cap)
        if track.level.value == "LEVEL3":
            stations = track.stations[:-1]
            pillars = (stations > 0.275 * track.length) & (stations < 0.32 * track.length)
            factor[pillars] = 0.65
        # Keep command pacing independent of the episode time limits.
        pace_time = {"LEVEL1": 10.0, "LEVEL2": 25.0, "LEVEL3": 40.0}[track.level.value]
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
        elif track.level.value == "LEVEL3":
            entries, exits = track.surface_bends.T
            surfaced_bend = ((stations[:, None] >= entries) & (stations[:, None] < exits)).any(axis=1)
            profile *= np.where(pillars, 0.50, np.where((curvature >= 0.15) | surfaced_bend, 0.75, 1.0))
        return self.center.new_tensor(profile)

    def _prepare_lap_routes(self, gates):
        device = self.center.device
        if self.track.level.value == "LEVEL2":
            # The oval is symmetric about local x=0.
            mirror = self.center.new_tensor([-1.0, 1.0])
            clockwise_center = self.center * mirror
            clockwise_gates = self.gates * mirror
            clockwise_normals = self.normals * mirror
            clockwise_tangents = self.tangents * mirror
            clockwise_speed = self.speed
        else:
            # Reverse the asymmetric course at the shared start/finish stripe.
            reverse = (-torch.arange(len(self.center), device=device)) % len(self.center)
            clockwise_center = self.center[reverse]
            clockwise_speed = self.speed[reverse]
            frames = [self.track.frame(-s) for s in gates]
            clockwise_gates = self.center.new_tensor(np.array([p for p, n in frames]))
            clockwise_normals = -self.center.new_tensor(np.array([n for p, n in frames]))
            clockwise_tangents = torch.stack([clockwise_normals[:, 1], -clockwise_normals[:, 0]], dim=-1)
        self._route_centers = torch.stack([self.center, clockwise_center])
        self._route_gates = torch.stack([self.gates, clockwise_gates])
        self._route_normals = torch.stack([self.normals, clockwise_normals])
        self._route_tangents = torch.stack([self.tangents, clockwise_tangents])
        self._route_speeds = torch.stack([self.speed, clockwise_speed])

        gate_numbers = torch.arange(1, len(gates) + 1, device=device)
        gate_end = gate_numbers * len(self.center) // len(gates)
        offsets = torch.arange(-math.ceil(4 / self.ds), math.ceil(1 / self.ds) + 1, device=device)
        # Keep unwrapped indices for distance before the start and across the lap seam.
        self._nearby_segments = gate_end[:, None] + offsets
        self._nearby_indices = self._nearby_segments % len(self.center)
        self._segment_delta = self._route_centers.roll(-1, dims=1) - self._route_centers
        length = self._segment_delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self._segment_tangent = self._segment_delta / length
        self._segment_inverse_length = length.squeeze(-1).reciprocal()
        self._on_course = torch.ones_like(self.gate, dtype=torch.bool)
        self.course_tangent = self._segment_tangent[self._route, 0]

    def reset(self, ids):
        self.previous[ids] = 0
        self.gate[ids] = 0
        self.farthest_progress[ids] = 0
        self.forward_progress[ids] = 0
        if self.closed:
            self._on_course[ids] = True
            self.course_tangent[ids] = self._segment_tangent[self._route[ids], 0]
        if self._randomize_speed:
            self.speed_scale[ids] = self.speed_scale.new_empty(len(ids)).uniform_(0.6, 1.4)

    def _record_progress(self, station, eligible):
        station = torch.where(station.isfinite(), station.clamp(0.0, self.track.length), self.farthest_progress)
        farthest = torch.maximum(self.farthest_progress, station)
        self.forward_progress[:] = torch.where(eligible, farthest - self.farthest_progress, 0.0)
        # Keep the high-water mark even on invalid steps so re-entry cannot earn that distance again.
        self.farthest_progress.copy_(farthest)

    def record_sprint_progress(self, xy, failed):
        """Credit new forward distance only while the robot stays inside the lane."""
        x, y = xy.unbind(dim=1)
        inside = (y.abs() <= self.half_widths) & (self.previous[:, 1].abs() <= self.half_widths)
        self._record_progress(x, inside & ~failed)
        self.previous.copy_(xy)

    def _record_lap_progress(self, xy, failed):
        indices = self._route[:, None], self._nearby_indices[self.gate]
        offset = xy[:, None, :] - self._route_centers[indices]
        tangent = self._segment_tangent[indices]
        fraction = ((offset * tangent).sum(dim=-1) * self._segment_inverse_length[indices]).clamp(0.0, 1.0)
        distance_sq = (offset - fraction[..., None] * self._segment_delta[indices]).square().sum(dim=-1)
        closest = distance_sq.argmin(dim=1, keepdim=True)
        segment = self._nearby_segments[self.gate].gather(1, closest).squeeze(1)
        station = (segment + fraction.gather(1, closest).squeeze(1)) * self.ds
        inside = distance_sq.gather(1, closest).squeeze(1) <= self.half_widths.square()
        eligible = inside & self._on_course
        if failed is not None:
            eligible &= ~failed
        self._record_progress(station, eligible)
        self._on_course.copy_(inside)
        self.course_tangent.copy_(self._segment_tangent[self._route, segment % len(self.center)])

    def commands(self, xy, yaw):
        cmd = xy.new_zeros(len(xy), 3)
        if not self.closed:
            x, y = xy.unbind(dim=1)
            before_finish = x < self.track.length
            target_x = (x + 1.5).clamp(0.0, self.track.length)
            target_yaw = torch.where(before_finish, torch.atan2(-y, target_x - x), 0.0)
            speed = self.speed[0]
            lateral_error = torch.where(before_finish, -y, 0.0)
            lateral_projection = yaw.cos()
        else:
            # Search only near the next ordered gate to avoid switching to an adjacent lane.
            candidates = self._nearby_indices[self.gate]
            i = (self._route_centers[self._route[:, None], candidates] - xy[:, None, :]).square().sum(-1).argmin(1)
            nearest = candidates.gather(1, i[:, None]).flatten()
            lookahead = (nearest + round(1.5 / self.ds)) % len(self.center)
            delta = self._route_centers[self._route, lookahead] - xy
            target_yaw = torch.atan2(delta[:, 1], delta[:, 0])
            center_dx, center_dy = (self._route_centers[self._route, nearest] - xy).unbind(dim=1)
            tangent_x, tangent_y = self._segment_tangent[self._route, nearest].unbind(dim=1)
            lateral_error = tangent_x * center_dy - tangent_y * center_dx
            # Project the course normal onto the robot's left axis, in the yaw frame.
            lateral_projection = tangent_x * yaw.cos() + tangent_y * yaw.sin()
            speed = self._route_speeds[self._route, nearest]
            if self._level3:
                speed = self._section_approach_speed(xy, nearest, speed)
        if self._randomize_speed:
            speed = speed * self.speed_scale
        error = target_yaw - yaw
        error = torch.atan2(error.sin(), error.cos())
        aligned = error.abs() < 1.0
        cmd[:, 0] = speed * aligned
        # Correct lateral drift outside a 0.10 m deadband, capped at 0.40 m/s.
        lateral_speed = 0.8 * (lateral_error.abs() - 0.10).clamp_min(0.0)
        cmd[:, 1] = lateral_speed.clamp_max(0.40) * lateral_error.sign() * lateral_projection * aligned
        cmd[:, 2] = (2 * error).clamp(-1, 1)
        return cmd

    def _section_approach_speed(self, xy, nearest, speed):
        # Project on the segments adjoining the nearest station in the assigned direction.
        segments = torch.stack((nearest - 1, nearest), dim=1) % len(self.center)
        indices = self._route[:, None], segments
        offset = xy[:, None, :] - self._route_centers[indices]
        tangent = self._segment_tangent[indices]
        fraction = ((offset * tangent).sum(dim=-1) * self._segment_inverse_length[indices]).clamp(0.0, 1.0)
        distance_sq = (offset - fraction[..., None] * self._segment_delta[indices]).square().sum(dim=-1)
        closest = distance_sq.argmin(dim=1, keepdim=True)
        station = ((segments + fraction).gather(1, closest).squeeze(1) * self.ds) % self.track.length
        remaining = self._section_entries[self._route] - station[:, None]
        approach_distance = 3.0
        blend = (1.0 - remaining / approach_distance).clamp(0.0, 1.0)
        speed = speed[:, None]
        ramp = torch.lerp(speed, self._section_entry_speeds[self._route], blend)
        # Keep the bend cap at entry even when the nearest sample is still outside.
        limits = torch.where(remaining > -self._entry_margin, torch.minimum(speed, ramp), speed)
        return limits.amin(dim=1)

    def update(self, xy, failed=None):
        gate = self._route, self.gate
        point = self._route_gates[gate]
        tangent = self._route_tangents[gate]
        before = ((self.previous - point) * tangent).sum(1)
        after = ((xy - point) * tangent).sum(1)
        alpha = (-before / (after - before).clamp_min(1.0e-8)).clamp(0, 1)
        crossing = self.previous + alpha[:, None] * (xy - self.previous)
        inside = ((crossing - point) * self._route_normals[gate]).sum(1).abs() <= self.half_widths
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
