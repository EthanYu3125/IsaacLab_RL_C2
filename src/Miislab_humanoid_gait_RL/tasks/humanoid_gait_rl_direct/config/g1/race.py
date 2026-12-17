"""Centerline commands, ordered lap gates, and robot finish-line geometry."""

import math

import numpy as np
import torch

from .pillar_guidance import PillarRouteGuidance

STATIONARY_RADIUS_M = 0.30
STATIONARY_TIMEOUT_S = 3.0
PILLAR_APPROACH_DISTANCE_M = 3.0


class RaceProgress:
    def __init__(
        self, track, count, device, speed=0.0, *, randomize_speed=False, lane_widths=None, pillar_route_guidance=False
    ):
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("forward_speed must be finite and nonnegative")
        self.track = track
        self.closed = track.level.value != "LEVEL1"
        self._level3 = track.level.value == "LEVEL3"
        self._randomize_speed = self._level3 and randomize_speed
        self.center = torch.as_tensor(track.center[:-1].copy(), device=device, dtype=torch.float32)
        self.ds = track.stations[1]
        self.previous = torch.zeros((count, 2), device=device)
        self._stationary_anchor = torch.zeros_like(self.previous)
        self._stationary_steps = torch.zeros(count, device=device, dtype=torch.long)
        self.half_widths = (
            self.previous.new_full((count,), track.width / 2)
            if lane_widths is None
            else self.previous.new_tensor(lane_widths) / 2
        )
        self.gate = torch.zeros(count, device=device, dtype=torch.long)
        self.farthest_progress = self.previous.new_zeros(count)
        self.farthest_valid_progress = torch.zeros_like(self.farthest_progress)
        self.forward_progress = torch.zeros_like(self.farthest_progress)
        self.in_pillars = torch.zeros(count, device=device, dtype=torch.bool)
        self.pillar_guidance_active = torch.zeros_like(self.in_pillars)
        self.pillar_guidance = None
        if self._level3 and pillar_route_guidance:
            self.pillar_guidance = PillarRouteGuidance(
                track, [track.width] * count if lane_widths is None else lane_widths, device
            )
        self.approaching_pillars = torch.zeros_like(self.in_pillars)
        self.terrain_passes = torch.zeros(count, device=device, dtype=torch.long)
        self.pillar_passed = torch.zeros_like(self.terrain_passes)
        self.pillar_rows_passed = torch.zeros_like(self.terrain_passes)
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
            # The extra world on an odd-sized batch runs counterclockwise.
            self._route = (torch.arange(count, device=device) >= (count + 1) // 2).long()
            self._prepare_lap_routes(gates)
            clockwise_yaw = math.pi - yaw if track.level.value == "LEVEL2" else yaw + math.pi
            clockwise_quat = self.center.new_tensor([0, 0, math.sin(clockwise_yaw / 2), math.cos(clockwise_yaw / 2)])
            self.spawn_quat = torch.stack([spawn_quat, clockwise_quat])[self._route]
        if self._level3:
            road_sections = [*track.raised_sections.values(), *track.surface_bends]
            self._ordinary_section_count = len(road_sections)
            self._section_count = self._ordinary_section_count + len(track.pillar_section_bounds)
            row_starts = np.concatenate([starts for starts, _ in track.pillar_sections])
            row_bounds = np.column_stack([row_starts, row_starts + track.pillar_depth])
            bounds = np.vstack([road_sections, track.pillar_section_bounds, row_bounds])
            self._terrain_bounds = self.center.new_tensor(np.stack([bounds, track.length - bounds[:, ::-1]]))
            self._previous_station = torch.full_like(self.farthest_progress, torch.nan)
            self._terrain_active = torch.zeros((count, len(bounds)), device=device, dtype=torch.bool)
            self._terrain_paid = torch.zeros_like(self._terrain_active)
            self._route_pillar_bounds = self._terrain_bounds[:, self._ordinary_section_count : self._section_count]

    def _speed_profile(self, speed):
        track = self.track
        if self._level3:
            stations = track.stations[:-1, None]
            entries, exits = track.pillar_section_bounds.T
            pillars = ((stations >= entries) & (stations <= exits)).any(axis=1)
            return self.center.new_tensor(np.where(pillars, 0.8, 1.0))

        tangent = np.gradient(track.center, axis=0)
        angle = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        curvature = np.abs(np.gradient(angle, self.ds))[:-1]
        # Leave margin under the yaw-rate limit and allow 10% of the reference time for startup.
        cap = 0.88 / np.maximum(curvature, 0.001)
        # Keep command pacing independent of the episode time limits.
        pace_time = 25.0 if self.closed else 10.0
        travel_budget = 0.9 * pace_time
        cruise = track.length / travel_budget
        for _ in range(120):
            if np.sum(self.ds / np.minimum(cruise, cap)) <= travel_budget:
                break
            cruise *= 1.04
        if not self.closed:
            cruise *= 1.05
        profile = np.minimum(speed or cruise, cap)
        if track.level.value == "LEVEL2":
            # The semicircles extend beyond the ends of the two straight sections.
            on_bend = np.abs(track.center[:-1, 0]) > track.oval_radius
            profile *= np.where(on_bend, 0.75, 1.25)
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

    def reset(self, ids, *, spawn_xy=None):
        self.previous[ids] = 0
        self._stationary_anchor[ids] = 0 if spawn_xy is None else spawn_xy
        self._stationary_steps[ids] = 0
        self.gate[ids] = 0
        self.farthest_progress[ids] = 0
        self.farthest_valid_progress[ids] = 0
        self.forward_progress[ids] = 0
        self.in_pillars[ids] = False
        self.pillar_guidance_active[ids] = False
        self.approaching_pillars[ids] = False
        self.terrain_passes[ids] = 0
        self.pillar_passed[ids] = 0
        self.pillar_rows_passed[ids] = 0
        if self._level3:
            self._previous_station[ids] = torch.nan
            self._terrain_active[ids] = False
            self._terrain_paid[ids] = False
        if self.closed:
            self._on_course[ids] = True
            self.course_tangent[ids] = self._segment_tangent[self._route[ids], 0]
        if self._randomize_speed:
            self.speed_scale[ids] = self.speed_scale.new_empty(len(ids)).uniform_(0.6, 1.4)
        if self.pillar_guidance is not None:
            self.pillar_guidance.reset(ids)

    def stationary_timeout(self, xy: torch.Tensor, fallen: torch.Tensor, step_dt: float) -> torch.Tensor:
        """Check continuous time within a fixed horizontal radius while upright."""
        distance_sq = (xy - self._stationary_anchor).square().sum(dim=1)
        stayed = (distance_sq <= STATIONARY_RADIUS_M**2) & ~fallen
        self._stationary_anchor.copy_(torch.where(stayed[:, None], self._stationary_anchor, xy))
        self._stationary_steps.copy_(torch.where(stayed, self._stationary_steps + 1, 0))
        return self._stationary_steps > math.floor(STATIONARY_TIMEOUT_S / step_dt)

    def _record_progress(self, station, eligible):
        finite = station.isfinite()
        station = torch.where(finite, station.clamp(0.0, self.track.length), self.farthest_progress)
        valid_station = station.masked_fill(~(eligible & finite), 0.0)
        self.farthest_valid_progress.copy_(torch.maximum(self.farthest_valid_progress, valid_station))
        farthest = torch.maximum(self.farthest_progress, station)
        self.forward_progress[:] = torch.where(eligible, farthest - self.farthest_progress, 0.0)
        # Keep the high-water mark even on invalid steps so re-entry cannot earn that distance again.
        self.farthest_progress.copy_(farthest)

    def terrain_pass_fraction(self, ids):
        """Mean fraction of special terrain sections passed by the selected Level 3 worlds."""
        return self._terrain_paid[ids, : self._section_count].float().mean()

    def on_flat_road(self):
        """Select ordinary road inside the lane, including ordinary bends."""
        if not self.closed:
            x, y = self.previous.unbind(dim=1)
            return (x >= 0.0) & (x < self.track.length) & (y.abs() <= self.half_widths)
        if self._level3:
            station = self._previous_station[:, None]
            entry, exit = self._terrain_bounds[self._route, : self._section_count].unbind(dim=-1)
            special = ((station >= entry) & (station <= exit)).any(dim=1)
            return self._on_course & self._previous_station.isfinite() & ~special
        return self._on_course

    def can_receive_push(self):
        if not self.closed:
            return self.on_flat_road()
        return self._on_course & ~self.in_pillars

    def record_sprint_progress(self, xy, failed):
        """Credit new forward distance only while the robot stays inside the lane."""
        x, y = xy.unbind(dim=1)
        inside = (y.abs() <= self.half_widths) & (self.previous[:, 1].abs() <= self.half_widths)
        self._record_progress(x, inside & ~failed)
        self.previous.copy_(xy)

    def _record_terrain_passes(self, station, valid):
        entry, exit = self._terrain_bounds[self._route].unbind(dim=-1)
        previous = self._previous_station[:, None]
        current = station[:, None]
        valid = valid[:, None]
        in_section = (current >= entry) & (current < exit)
        entered = (previous < entry) & in_section
        exited = (previous < exit) & (current >= exit)
        # An attempt must already have an in-section sample before it can pay out.
        passed = valid & exited & self._terrain_active & ~self._terrain_paid
        self._terrain_paid |= passed
        self._terrain_active.copy_(valid & in_section & (entered | self._terrain_active) & ~self._terrain_paid)
        self._previous_station.copy_(station)
        self.terrain_passes.copy_(passed[:, : self._ordinary_section_count].sum(dim=1))
        self.pillar_passed.copy_(passed[:, self._ordinary_section_count : self._section_count].sum(dim=1))
        self.pillar_rows_passed.copy_(passed[:, self._section_count :].sum(dim=1))

    def _record_lap_progress(self, xy, failed, fallen=None):
        indices = self._route[:, None], self._nearby_indices[self.gate]
        offset = xy[:, None, :] - self._route_centers[indices]
        tangent = self._segment_tangent[indices]
        fraction = ((offset * tangent).sum(dim=-1) * self._segment_inverse_length[indices]).clamp(0.0, 1.0)
        distance_sq = (offset - fraction[..., None] * self._segment_delta[indices]).square().sum(dim=-1)
        closest = distance_sq.argmin(dim=1, keepdim=True)
        segment = self._nearby_segments[self.gate].gather(1, closest).squeeze(1)
        station = (segment + fraction.gather(1, closest).squeeze(1)) * self.ds
        nearest_distance_sq = distance_sq.gather(1, closest).squeeze(1)
        if self._level3:
            entries, exits = self._route_pillar_bounds[self._route].unbind(dim=-1)
            course_station = (station % self.track.length)[:, None]
            self.in_pillars.copy_(((course_station >= entries) & (course_station <= exits)).any(dim=1))
        inside = nearest_distance_sq <= self.half_widths.square()
        eligible = inside & self._on_course
        if self._level3:
            # Contact with an obstacle is penalized separately. An actual fall invalidates the traversal.
            self._record_terrain_passes(station, eligible if fallen is None else eligible & ~fallen)
        if failed is not None:
            eligible &= ~failed
        self._record_progress(station, eligible)
        self._on_course.copy_(inside)
        self.course_tangent.copy_(self._segment_tangent[self._route, segment % len(self.center)])

    def commands(self, xy, yaw):
        cmd = xy.new_zeros(len(xy), 3)
        steering_error = None
        if not self.closed:
            x, y = xy.unbind(dim=1)
            before_finish = x < self.track.length
            target_x = (x + 1.5).clamp(0.0, self.track.length)
            steering_x = torch.where(before_finish, target_x - x, 1.0)
            steering_y = tangent_y = torch.zeros_like(x)
            tangent_x = torch.ones_like(x)
            speed = self.speed[0]
            lateral_error = torch.where(before_finish, -y, 0.0)
        else:
            # Search only near the next ordered gate to avoid switching to an adjacent lane.
            candidates = self._nearby_indices[self.gate]
            i = (self._route_centers[self._route[:, None], candidates] - xy[:, None, :]).square().sum(-1).argmin(1)
            nearest = candidates.gather(1, i[:, None]).flatten()
            lookahead = (nearest + round(1.5 / self.ds)) % len(self.center)
            nearest_center = self._route_centers[self._route, nearest]
            steering_x, steering_y = (self._route_centers[self._route, lookahead] - nearest_center).unbind(dim=1)
            station, tangent, lateral_error = self._project_command_position(xy, nearest)
            tangent_x, tangent_y = tangent.unbind(dim=1)
            speed = self._route_speeds[self._route, nearest]
            if self._level3:
                speed, approaching = self._pillar_approach_speed(station)
            if self.pillar_guidance is not None:
                clockwise = self._route == 1
                clockwise_station = torch.where(clockwise, station, self.track.length - station)
                offset, slope, active = self.pillar_guidance.sample(clockwise_station)
                # Reversing the route flips both the lateral axis and the station axis.
                # The two sign changes cancel for the lateral slope.
                offset = torch.where(clockwise, offset, -offset)
                self.pillar_guidance_active.copy_(active)
                lateral_error = lateral_error + offset
                # Follow the local path slope instead of aiming across successive pillar rows.
                lookahead_distance = torch.hypot(steering_x, steering_y)
                steering_error = lateral_error + slope * lookahead_distance
        if self._randomize_speed:
            speed = speed * self.speed_scale
        if steering_error is None:
            steering_error = lateral_error
        target_yaw = torch.atan2(steering_y + tangent_x * steering_error, steering_x - tangent_y * steering_error)
        error = target_yaw - yaw
        error = torch.atan2(error.sin(), error.cos())
        if self._level3:
            self.approaching_pillars.copy_(approaching)
        cmd[:, 0] = speed
        # Project the inward lateral speed onto the robot's left axis, in the yaw frame.
        lateral_projection = tangent_x * yaw.cos() + tangent_y * yaw.sin()
        cmd[:, 1] = (0.8 * lateral_error).clamp(-0.40, 0.40) * lateral_projection
        cmd[:, 2] = (2 * error).clamp(-1, 1)
        return cmd

    def _project_command_position(self, xy, nearest):
        # Project on the segments adjoining the nearest station in the assigned direction.
        segments = torch.stack((nearest - 1, nearest), dim=1) % len(self.center)
        indices = self._route[:, None], segments
        offset = xy[:, None, :] - self._route_centers[indices]
        tangent = self._segment_tangent[indices]
        fraction = ((offset * tangent).sum(dim=-1) * self._segment_inverse_length[indices]).clamp(0.0, 1.0)
        residual = offset - fraction[..., None] * self._segment_delta[indices]
        closest = residual.square().sum(dim=-1).argmin(dim=1, keepdim=True)
        station = ((segments + fraction).gather(1, closest).squeeze(1) * self.ds) % self.track.length
        selected = closest[..., None].expand(-1, -1, 2)
        line_tangent = tangent.gather(1, selected).squeeze(1)
        dx, dy = residual.gather(1, selected).squeeze(1).unbind(dim=1)
        tangent_x, tangent_y = line_tangent.unbind(dim=1)
        return station, line_tangent, tangent_y * dx - tangent_x * dy

    def _pillar_approach_speed(self, station):
        entry, exit = self._route_pillar_bounds[self._route].unbind(dim=-1)
        remaining = entry - station[:, None]
        inside = ((remaining <= 0.0) & (station[:, None] <= exit)).any(dim=1)
        approach = (remaining > 0.0) & (remaining < PILLAR_APPROACH_DISTANCE_M)
        ramp = 0.8 + 0.2 * remaining / PILLAR_APPROACH_DISTANCE_M
        speed = torch.where(approach, ramp, 1.0).amin(dim=1)
        return speed.masked_fill(inside, 0.8), approach.any(dim=1) & ~inside

    def update(self, xy, failed=None, *, fallen=None):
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
        self._record_lap_progress(xy, failed, fallen)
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
