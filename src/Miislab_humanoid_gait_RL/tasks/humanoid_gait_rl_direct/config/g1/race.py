"""Centerline commands, ordered lap gates, and robot finish-line geometry."""

import math

import numpy as np
import torch

PILLAR_APPROACH_M = 2.0
LEVEL3_CRUISE_SPEED = 1.0
PILLAR_SPEED = 0.6


class RaceProgress:
    def __init__(self, track, count, device, speed=0.0):
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("forward_speed must be finite and nonnegative")
        self.track = track
        self.closed = track.level.value != "LEVEL1"
        self._level3 = track.level.value == "LEVEL3"
        self.center = torch.as_tensor(track.center[:-1].copy(), device=device, dtype=torch.float32)
        self.ds = track.stations[1]
        self.previous = torch.zeros((count, 2), device=device)
        self.gate = torch.zeros(count, device=device, dtype=torch.long)
        self.farthest_progress = self.previous.new_zeros(count)
        self.forward_progress = torch.zeros_like(self.farthest_progress)
        self.in_pillars = torch.zeros_like(self.gate, dtype=torch.bool)
        gates = np.linspace(0, track.length, max(4, math.ceil(track.length / 2)) + 1)[1:]
        frames = [track.frame(s) for s in gates]
        self.gates = self.center.new_tensor(np.array([p for p, _ in frames]))
        self.normals = self.center.new_tensor(np.array([n for _, n in frames]))
        self.tangents = torch.stack([self.normals[:, 1], -self.normals[:, 0]], dim=-1)
        self.speed = self._speed_profile(speed)
        _, normal = track.frame(0)
        yaw = math.atan2(-normal[0], normal[1])
        if not self.closed:
            self.spawn_quat = self.center.new_tensor([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)]).expand(count, -1)
            return

        # The first half (with one extra for odd counts) travels counterclockwise.
        self._route = (torch.arange(count, device=device) >= (count + 1) // 2).long()
        self._prepare_routes(gates)
        clockwise_yaw = yaw + math.pi if self._level3 else math.pi - yaw
        spawn_yaw = self.center.new_tensor([yaw, clockwise_yaw])[self._route]
        self.spawn_quat = self.previous.new_zeros((count, 4))
        self.spawn_quat[:, 2] = (spawn_yaw / 2).sin()
        self.spawn_quat[:, 3] = (spawn_yaw / 2).cos()

        if self._level3:
            road_sections = [*track.raised_sections.values(), *track.surface_bends]
            row_bounds = np.column_stack((track.pillar_starts, track.pillar_starts + track.pillar_depth))
            bounds = np.vstack([road_sections, track.pillar_bounds, row_bounds])
            self._ordinary_section_count = len(road_sections)
            self._terrain_bounds = self.center.new_tensor(np.stack((bounds, track.length - bounds[:, ::-1])))
            self._pillar_bounds = self._terrain_bounds[:, self._ordinary_section_count]
            self._previous_station = self.previous.new_full((count,), torch.nan)
            self._terrain_active = torch.zeros((count, len(bounds)), device=device, dtype=torch.bool)
            self._terrain_paid = torch.zeros_like(self._terrain_active)
            self.terrain_passes = torch.zeros_like(self.gate)
            self.pillar_passed = torch.zeros_like(self.in_pillars)
            self.pillar_rows_passed = torch.zeros_like(self.gate)
            self._bend_reward_speeds = self._level3_bend_speed_profile()
            self.reward_forward_speed = self.previous.new_full((count,), LEVEL3_CRUISE_SPEED)
            self.cautious_pace = torch.zeros_like(self.in_pillars)
            self.raised_terrain = torch.zeros_like(self.in_pillars)
            self.raised_reached = torch.zeros_like(self._terrain_active[:, : len(track.raised_sections)])
            self.valid_distance = torch.zeros_like(self.forward_progress)
            self.stall_count = torch.zeros_like(self.gate)
            self._stall_steps = torch.zeros_like(self.gate)
            self._stall_progress = torch.zeros_like(self.forward_progress)

    def _level3_bend_speed_profile(self):
        """Precompute the curvature-based pace with direction-specific approaches."""
        centers = self.track.center[:-1]
        span = max(1, round(1.0 / self.ds))
        incoming = centers - np.roll(centers, span, axis=0)
        outgoing = np.roll(centers, -span, axis=0) - centers
        cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
        turn = np.abs(np.arctan2(cross, (incoming * outgoing).sum(axis=1))) / (span * self.ds)
        bend_speed = 1.0 - 0.25 * np.clip((turn - 0.045) / 0.09, 0.0, 1.0)
        profiles = []
        for reverse in (False, True):
            base = bend_speed if not reverse else bend_speed[(-np.arange(len(centers))) % len(centers)]
            curve_pace = base.copy()
            for direction, distance in ((-1, 1.5), (1, 1.0)):
                for step in range(1, math.ceil(distance / self.ds)):
                    shifted = np.roll(base, direction * step)
                    curve_pace = np.minimum(curve_pace, shifted + (1.0 - shifted) * step * self.ds / distance)
            profiles.append(curve_pace)
        return self.center.new_tensor(np.stack(profiles))

    def _update_reward_pace(self, station):
        valid = station.isfinite()
        station = station.masked_fill(~valid, 0.0).remainder(self.track.length)
        sample = station / self.ds
        lower = sample.floor()
        index = lower.long() % len(self.center)
        speed = torch.lerp(
            self._bend_reward_speeds[self._route, index],
            self._bend_reward_speeds[self._route, (index + 1) % len(self.center)],
            sample - lower,
        )
        entry, exit = self._pillar_bounds[self._route].unbind(dim=1)
        distance = (entry - station).remainder(self.track.length)
        inside = (station >= entry) & (station < exit)
        pillar_speed = PILLAR_SPEED + (LEVEL3_CRUISE_SPEED - PILLAR_SPEED) * (distance / PILLAR_APPROACH_M).clamp_max(
            1.0
        )
        speed = torch.minimum(speed, pillar_speed.masked_fill(inside, PILLAR_SPEED))
        low, high = self._terrain_bounds[self._route, : self._ordinary_section_count].unbind(dim=-1)
        count_raised = len(self.track.raised_sections)
        raised = torch.arange(low.shape[1], device=station.device) < count_raised
        entry_distance = (low - station[:, None]).remainder(self.track.length)
        exit_distance = (station[:, None] - high).remainder(self.track.length)
        inside_section = (station[:, None] >= low) & (station[:, None] < high)
        ramp = torch.minimum(entry_distance / torch.where(raised, 0.8, 1.5), exit_distance).clamp_max(1.0)
        target = torch.where(raised, 0.65, 0.75)
        section_speed = target + (1.0 - target) * ramp.masked_fill(inside_section, 0.0)
        speed = torch.minimum(speed, section_speed.amin(dim=1)).masked_fill(~valid, LEVEL3_CRUISE_SPEED)
        self.reward_forward_speed.copy_(speed)
        self.cautious_pace.copy_(speed < LEVEL3_CRUISE_SPEED - 1e-4)
        self.raised_terrain.copy_(valid & (raised & (inside_section | (entry_distance <= 0.8))).any(dim=1))

    def _speed_profile(self, speed):
        if self._level3:
            low, high = self.track.pillar_bounds
            stations = self.track.stations[:-1]
            return self.center.new_tensor(
                np.where((stations >= low) & (stations < high), PILLAR_SPEED, LEVEL3_CRUISE_SPEED)
            )
        # Preserve the LEVEL1 and LEVEL2 pace, independent of their episode timeouts.
        tangent = np.gradient(self.track.center, axis=0)
        angle = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        cap = 0.88 / np.maximum(np.abs(np.gradient(angle, self.ds))[:-1], 0.001)
        travel_budget = 0.9 * (25.0 if self.closed else 10.0)
        cruise = self.track.length / travel_budget
        for _ in range(120):
            if np.sum(self.ds / np.minimum(cruise, cap)) <= travel_budget:
                break
            cruise *= 1.04
        if not self.closed:
            cruise *= 1.05
        profile = np.minimum(speed or cruise, cap)
        if self.closed:
            # The semicircles extend beyond the ends of the two straight sections.
            on_bend = np.abs(self.track.center[:-1, 0]) > self.track.oval_radius
            profile *= np.where(on_bend, 0.75, 1.25)
        return self.center.new_tensor(profile)

    def _prepare_routes(self, gates):
        if self._level3:
            reverse = (-torch.arange(len(self.center), device=self.center.device)) % len(self.center)
            clockwise_center = self.center[reverse]
            frames = [self.track.frame(-s) for s in gates]
            clockwise_gates = self.center.new_tensor(np.array([p for p, _ in frames]))
            clockwise_normals = -self.center.new_tensor(np.array([n for _, n in frames]))
            clockwise_tangents = torch.stack([clockwise_normals[:, 1], -clockwise_normals[:, 0]], dim=-1)
        else:
            mirror = self.center.new_tensor([-1.0, 1.0])
            clockwise_center = self.center * mirror
            clockwise_gates = self.gates * mirror
            clockwise_normals = self.normals * mirror
            clockwise_tangents = self.tangents * mirror

        self._route_centers = torch.stack((self.center, clockwise_center))
        self._route_gates = torch.stack((self.gates, clockwise_gates))
        self._route_normals = torch.stack((self.normals, clockwise_normals))
        self._route_tangents = torch.stack((self.tangents, clockwise_tangents))
        gate_numbers = torch.arange(1, len(gates) + 1, device=self.center.device)
        gate_end = gate_numbers * len(self.center) // len(gates)
        offsets = torch.arange(-math.ceil(4 / self.ds), math.ceil(1 / self.ds) + 1, device=self.center.device)
        # Keep unwrapped indices before the start and across the lap seam.
        self._nearby_segments = gate_end[:, None] + offsets
        self._nearby_indices = self._nearby_segments % len(self.center)
        self._segment_delta = self._route_centers.roll(-1, dims=1) - self._route_centers
        length = self._segment_delta.norm(dim=2, keepdim=True).clamp_min(1e-8)
        self._segment_tangent = self._segment_delta / length
        self._segment_inverse_length = length.squeeze(2).reciprocal()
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
        if self._level3:
            self.in_pillars[ids] = False
            self._previous_station[ids] = torch.nan
            self._terrain_active[ids] = False
            self._terrain_paid[ids] = False
            self.terrain_passes[ids] = 0
            self.pillar_passed[ids] = False
            self.pillar_rows_passed[ids] = 0
            self.reward_forward_speed[ids] = LEVEL3_CRUISE_SPEED
            self.cautious_pace[ids] = False
            self.raised_terrain[ids] = False
            self.raised_reached[ids] = False
            self.valid_distance[ids] = 0.0
            self.stall_count[ids] = 0
            self._stall_steps[ids] = 0
            self._stall_progress[ids] = 0.0

    @property
    def course_station(self):
        return self._previous_station

    @property
    def raised_passed(self):
        return self._terrain_paid[:, : len(self.track.raised_sections)]

    def record_stalls(self, moving, step_dt):
        """Count three-second windows without 30 cm of valid forward progress."""
        active = moving & self._on_course & self.course_station.isfinite()
        progress = self._stall_progress + self.forward_progress
        steps = self._stall_steps + 1
        watching = active & (progress < 0.30 - 1e-6)
        event = watching & (steps >= math.ceil(3.0 / step_dt - 1e-7))
        self.stall_count.add_(event)
        keep = watching & ~event
        self._stall_steps.copy_(steps.masked_fill(~keep, 0))
        self._stall_progress.copy_(progress.masked_fill(~keep, 0.0))
        return event

    def _record_progress(self, station, eligible):
        station = torch.where(station.isfinite(), station.clamp(0.0, self.track.length), self.farthest_progress)
        farthest = torch.maximum(self.farthest_progress, station)
        self.forward_progress[:] = torch.where(eligible, farthest - self.farthest_progress, 0.0)
        if self._level3:
            self.valid_distance.add_(self.forward_progress)
        # Keep the high-water mark even on invalid steps so re-entry cannot earn that distance again.
        self.farthest_progress.copy_(farthest)

    def record_sprint_progress(self, xy, failed):
        """Credit new forward distance only while the robot stays inside the lane."""
        x, y = xy.unbind(dim=1)
        inside = (y.abs() <= self.track.width / 2) & (self.previous[:, 1].abs() <= self.track.width / 2)
        self._record_progress(x, inside & ~failed)
        self.previous.copy_(xy)

    def _record_terrain_passes(self, station, valid, on_course):
        entry, exit = self._terrain_bounds[self._route].unbind(dim=-1)
        previous = self._previous_station[:, None]
        current = station[:, None]
        valid = valid[:, None]
        in_section = (current >= entry) & (current < exit)
        entered = (previous < entry) & in_section
        # A fall at the entrance still counts as reaching the section.
        self.raised_reached |= entered[:, : len(self.track.raised_sections)] & on_course[:, None]
        exited = (previous < exit) & (current >= exit)
        passed = valid & exited & self._terrain_active & ~self._terrain_paid
        self._terrain_paid |= passed
        self._terrain_active.copy_(valid & in_section & (entered | self._terrain_active) & ~self._terrain_paid)
        self._previous_station.copy_(station)
        self.terrain_passes.copy_(passed[:, : self._ordinary_section_count].sum(dim=1))
        self.pillar_passed.copy_(passed[:, self._ordinary_section_count])
        self.pillar_rows_passed.copy_(passed[:, self._ordinary_section_count + 1 :].sum(dim=1))

    def _project_position(self, xy, segments):
        indices = self._route[:, None], segments % len(self.center)
        offset = xy[:, None, :] - self._route_centers[indices]
        tangent = self._segment_tangent[indices]
        fraction = ((offset * tangent).sum(dim=-1) * self._segment_inverse_length[indices]).clamp(0.0, 1.0)
        residual = offset - fraction[..., None] * self._segment_delta[indices]
        distance_sq = residual.square().sum(dim=-1)
        closest = distance_sq.argmin(dim=1, keepdim=True)
        selected_tangent = tangent.gather(1, closest[..., None].expand(-1, -1, 2)).squeeze(1)
        selected_residual = residual.gather(1, closest[..., None].expand(-1, -1, 2)).squeeze(1)
        station = (segments + fraction).gather(1, closest).squeeze(1) * self.ds
        return station, selected_tangent, selected_residual, distance_sq.gather(1, closest).squeeze(1)

    def _record_lap_progress(self, xy, failed, terrain_failed):
        station, tangent, _, distance_sq = self._project_position(xy, self._nearby_segments[self.gate])
        inside = distance_sq <= (self.track.width / 2) ** 2
        eligible = inside & self._on_course
        if self._level3:
            valid = eligible if terrain_failed is None else eligible & ~terrain_failed
            self._record_terrain_passes(station, valid, eligible)
            self._update_reward_pace(station)
        if failed is not None:
            eligible &= ~failed
        self._record_progress(station, eligible)
        self._on_course.copy_(inside)
        self.course_tangent.copy_(tangent)

    def commands(self, xy, yaw):
        cmd = xy.new_zeros(len(xy), 3)
        if not self.closed:
            x, y = xy.unbind(dim=1)
            target_x = (x + 1.5).clamp(0.0, self.track.length)
            target_yaw = torch.where(x < self.track.length, torch.atan2(-y, target_x - x), 0.0)
            speed = self.speed[0]
        else:
            candidates = self._nearby_segments[self.gate]
            centers = self._route_centers[self._route[:, None], candidates % len(self.center)]
            i = (centers - xy[:, None, :]).square().sum(-1).argmin(1)
            nearest = candidates.gather(1, i[:, None]).squeeze(1)
            lookahead = (nearest + round(1.5 / self.ds)) % len(self.center)
            target = self._route_centers[self._route, lookahead]
            if self._level3:
                return self._level3_commands(xy, yaw, nearest, target)
            delta_x, delta_y = (target - xy).unbind(dim=1)
            target_yaw = torch.atan2(delta_y, delta_x)
            speed = self.speed[nearest % len(self.center)]
        error = target_yaw - yaw
        error = torch.atan2(error.sin(), error.cos())
        cmd[:, 0] = speed * (error.abs() < 1.0)
        cmd[:, 2] = (2 * error).clamp(-1, 1)
        return cmd

    def _level3_commands(self, xy, yaw, nearest, target):
        segments = torch.stack((nearest - 1, nearest), dim=1)
        station, tangent, residual, _ = self._project_position(xy, segments)
        station = station.remainder(self.track.length)
        entry, exit = self._pillar_bounds[self._route].unbind(dim=1)
        self.in_pillars.copy_((station >= entry) & (station < exit))
        distance_to_entry = (entry - station).remainder(self.track.length)
        ramp = (distance_to_entry / PILLAR_APPROACH_M).clamp_max(1.0)
        speed = PILLAR_SPEED + (LEVEL3_CRUISE_SPEED - PILLAR_SPEED) * ramp

        tangent_x, tangent_y = tangent.unbind(dim=1)
        dx, dy = residual.unbind(dim=1)
        lateral_error = tangent_y * dx - tangent_x * dy
        look_x, look_y = (target - self._route_centers[self._route, nearest % len(self.center)]).unbind(dim=1)
        target_yaw = torch.atan2(look_y + tangent_x * lateral_error, look_x - tangent_y * lateral_error)
        error = target_yaw - yaw
        lateral_projection = tangent_x * yaw.cos() + tangent_y * yaw.sin()
        cmd = torch.stack(
            (
                speed,
                (0.8 * lateral_error).clamp(-0.4, 0.4) * lateral_projection,
                (2 * torch.atan2(error.sin(), error.cos())).clamp(-1.0, 1.0),
            ),
            dim=1,
        )
        cmd[:, 0].masked_fill_(self.in_pillars, PILLAR_SPEED)
        cmd[:, 1:].masked_fill_(self.in_pillars[:, None], 0.0)
        return cmd

    def update(self, xy, failed=None, *, terrain_failed=None):
        gate = self._route, self.gate
        point = self._route_gates[gate]
        tangent = self._route_tangents[gate]
        before = ((self.previous - point) * tangent).sum(1)
        after = ((xy - point) * tangent).sum(1)
        alpha = (-before / (after - before).clamp_min(1.0e-8)).clamp(0, 1)
        crossing = self.previous + alpha[:, None] * (xy - self.previous)
        inside = ((crossing - point) * self._route_normals[gate]).sum(1).abs() <= self.track.width / 2
        passed = (before < 0) & (after >= 0) & inside
        done = passed & (self.gate == len(self.gates) - 1)
        self._record_lap_progress(xy, failed, terrain_failed)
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
