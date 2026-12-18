"""Per-environment tracking for same-foot strides and sustained support."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .rewards import RewardsCfg


class AlternatingTouchdowns:
    """Measure valid same-foot strides at touchdown."""

    def __init__(self, count: int, device: torch.device | str, *, debounce: bool = False):
        self._debounce = debounce
        self.support = torch.zeros((count, 2), dtype=torch.bool, device=device)
        self.forward_step_length = torch.zeros(count, device=device)
        self._last_landing_xy = torch.zeros((count, 2, 2), device=device)
        self._has_landed = torch.zeros_like(self.support)
        self.double_support_steps = torch.zeros(count, dtype=torch.long, device=device)
        if debounce:
            self._previous_contact = torch.zeros_like(self.support)
            self._last_landing_step = torch.zeros_like(self.double_support_steps)
            self._last_single_foot = torch.zeros_like(self.support)
            self.alternating_stride = torch.zeros_like(self.forward_step_length)
            self.landing_interval_steps = torch.zeros_like(self.double_support_steps)
            self.measured_landings = torch.zeros_like(self.support)
            self.landing_strides = self._last_landing_xy.new_zeros((count, 2))

    def update(
        self,
        upward_forces: torch.Tensor,
        step: torch.Tensor,
        foot_xy: torch.Tensor,
        failed: torch.Tensor,
        cfg: RewardsCfg,
        *,
        course_tangent: torch.Tensor | None = None,
    ) -> None:
        support = upward_forces > cfg.feet_contact_force_threshold
        if self._debounce:
            confirmed = (support == self._previous_contact) | (step <= 1)[:, None]
            self._previous_contact.copy_(support)
            support = torch.where(confirmed, support, self.support)
        landed = support & ~self.support
        # The first sample establishes the previous contact state after reset.
        valid = (step > 1) & ~failed
        separation = foot_xy[:, 0] - foot_xy[:, 1]
        displacement = foot_xy - self._last_landing_xy
        if course_tangent is None:
            left_lead = separation[:, 0]
            stride = displacement[..., 0]
        else:
            left_lead = (separation * course_tangent).sum(dim=-1)
            stride = (displacement * course_tangent[:, None, :]).sum(dim=-1)

        valid_landing = landed & valid[:, None] & foot_xy.isfinite().all(dim=-1)
        # Also require the other foot to lie strictly between the previous and current landing.
        lead = torch.stack((left_lead, -left_lead), dim=1)
        eligible = valid_landing & self._has_landed & (lead > 0.0) & (lead < stride) & stride.isfinite()
        self.forward_step_length.copy_(stride.masked_fill(~eligible, 0.0).amax(dim=1))
        if self._debounce:
            single = valid_landing.sum(dim=1) == 1
            alternating = single & (valid_landing & self._last_single_foot.flip(dims=(1,))).any(dim=1)
            self.alternating_stride.copy_(self.forward_step_length.masked_fill(~alternating, 0.0))
            self.landing_interval_steps.copy_(step - self._last_landing_step)
            self._last_landing_step.copy_(torch.where(valid_landing.any(dim=1), step, self._last_landing_step))
            self._last_single_foot.copy_(torch.where(single[:, None], valid_landing, self._last_single_foot))
            self.measured_landings.copy_(valid_landing & self._has_landed & stride.isfinite())
            self.landing_strides.copy_(stride.masked_fill(~self.measured_landings, 0.0))
        self._last_landing_xy.copy_(torch.where(valid_landing[..., None], foot_xy, self._last_landing_xy))
        self._has_landed |= valid_landing
        self.double_support_steps[:] = torch.where(support.all(dim=1), self.double_support_steps + 1, 0)
        self.support.copy_(support)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.support[env_ids] = False
        self.forward_step_length[env_ids] = 0.0
        self._last_landing_xy[env_ids] = 0.0
        self._has_landed[env_ids] = False
        self.double_support_steps[env_ids] = 0
        if self._debounce:
            self._previous_contact[env_ids] = False
            self._last_landing_step[env_ids] = 0
            self._last_single_foot[env_ids] = False
            self.alternating_stride[env_ids] = 0.0
            self.landing_interval_steps[env_ids] = 0
            self.measured_landings[env_ids] = False
            self.landing_strides[env_ids] = 0.0


class ForwardSteps:
    """Track forward foot placement and sustained transfers of weight in Level 3."""

    def __init__(self, count: int, device: torch.device | str, step_dt: float):
        self._dt = step_dt
        self._settle_steps = math.ceil(0.06 / step_dt - 1e-7)
        self._min_air_steps = math.ceil(0.08 / step_dt - 1e-7)
        self._landing_window_steps = math.ceil(0.18 / step_dt - 1e-7)
        self.swing_score = torch.zeros(count, device=device)
        self.landing_points = torch.zeros_like(self.swing_score)
        self.cleared_landings = torch.zeros_like(self.swing_score)
        self.same_support_seconds = torch.zeros_like(self.swing_score)
        # Leading dimension indexes environments. Reset only the worlds that ended.
        self._previous_support = torch.zeros((count, 2), dtype=torch.bool, device=device)
        self._swing = torch.zeros_like(self._previous_support)
        self._clear_previous = torch.zeros_like(self._previous_support)
        self._cleared = torch.zeros_like(self._previous_support)
        self._terrain_takeoff = torch.zeros_like(self._previous_support)
        self._last_paid_foot = torch.zeros_like(self._previous_support)
        self._bearing_foot = torch.zeros_like(self._previous_support)
        self._flight_steps = torch.zeros((count, 2), dtype=torch.long, device=device)
        self._pending_steps = torch.zeros_like(self._flight_steps)
        self._loading_steps = torch.zeros_like(self._flight_steps)
        self._bearing_steps = torch.zeros_like(self._flight_steps)
        self.confirmed_steps = torch.zeros_like(self._flight_steps)
        self._same_bearing_steps = torch.zeros(count, dtype=torch.long, device=device)
        self._start_xy = torch.zeros((count, 2, 2), device=device)
        self._start_relative_xy = torch.zeros_like(self._start_xy)
        self._body_advance = torch.zeros((count, 2), device=device)
        self._landing_scale = torch.zeros_like(self._body_advance)
        self._body_goal = torch.zeros_like(self._body_advance)
        self._pending_clearance = torch.zeros_like(self._previous_support)

    def update(
        self,
        *,
        support,
        forces,
        foot_xy,
        foot_vel_xy,
        tangent,
        distance,
        clearance,
        terrain,
        cautious,
        active,
        contact_threshold,
        fallen=None,
    ):
        valid = active & foot_xy.isfinite().all(dim=(1, 2)) & tangent.isfinite().all(dim=1)
        valid &= forces.isfinite().all(dim=1) & foot_vel_xy.isfinite().all(dim=(1, 2))
        usable = valid[:, None]
        loaded = forces > contact_threshold
        lift = self._previous_support & ~support & ~loaded & usable
        landing = ~self._previous_support & support & loaded & usable
        self._start_xy.copy_(torch.where(lift[..., None], foot_xy, self._start_xy))
        relative_xy = foot_xy - foot_xy.flip(dims=(1,))
        self._start_relative_xy.copy_(torch.where(lift[..., None], relative_xy, self._start_relative_xy))
        self._swing.copy_((self._swing | lift) & usable)
        self._terrain_takeoff.copy_(torch.where(lift, terrain[:, None], self._terrain_takeoff))
        in_air = self._swing & ~support & ~loaded
        # Confirmed liftoff represents two consecutive unloaded samples.
        self._flight_steps.copy_(torch.where(lift, 2, self._flight_steps + in_air.long()))

        clear = in_air & clearance.isfinite() & (clearance >= 0.04)
        self._cleared.copy_((self._cleared & ~lift) | (clear & self._clear_previous))
        delta = foot_xy - self._start_xy
        own_advance = (delta * tangent[:, None, :]).sum(dim=2)
        relative_advance = ((relative_xy - self._start_relative_xy) * tangent[:, None, :]).sum(dim=2)
        advance = torch.minimum(own_advance, relative_advance)
        along_velocity = (foot_vel_xy * tangent[:, None, :]).sum(dim=2)
        relative_velocity = along_velocity - along_velocity.flip(dims=(1,))
        swing_velocity = torch.minimum(along_velocity, relative_velocity)
        dominant = (
            support & usable & (forces >= 20.0) & (forces >= 0.55 * forces.clamp_min(0.0).sum(dim=1, keepdim=True))
        )
        swing_goal = torch.where(cautious, 0.15, 0.35)[:, None]
        single_stance = support.sum(dim=1, keepdim=True) == 1
        swinging = in_air & single_stance & dominant.flip(dims=(1,))
        swing_score = (advance / swing_goal).clamp(0.0, 1.0) * (swing_velocity / 0.50).clamp(0.0, 1.0)
        self.swing_score.copy_(swing_score.masked_fill(~swinging, 0.0).sum(dim=1))

        lead = (relative_xy * tangent[:, None, :]).sum(dim=2)
        lead_goal = torch.where(cautious, 0.08, 0.20)[:, None]
        qualify = landing & self._swing & (self._flight_steps >= self._min_air_steps) & (lead > 0.0) & (advance > 0.0)
        continuing = usable & loaded & support & (self._pending_steps > 0)
        age = torch.where(qualify, 1, torch.where(continuing, self._pending_steps + 1, 0))
        pending = (age > 0) & (age <= self._landing_window_steps)
        body = torch.where(lift, distance[:, None], self._body_advance + distance[:, None])
        self._body_advance.copy_(body.masked_fill(~(self._swing | pending), 0.0))
        cap = torch.where(cautious, 0.30, 0.75)[:, None]
        placement = cap * (lead / lead_goal).clamp(0.0, 1.0) * (advance / swing_goal).clamp(0.0, 1.0)
        self._landing_scale.copy_(torch.where(qualify, placement, self._landing_scale))
        self._body_goal.copy_(torch.where(qualify, torch.where(cautious, 0.03, 0.08)[:, None], self._body_goal))
        cleared_terrain = self._cleared & (terrain[:, None] | self._terrain_takeoff)
        self._pending_clearance.copy_(torch.where(qualify, cleared_terrain, self._pending_clearance))
        load_steps = torch.where(pending & dominant, self._loading_steps + 1, 0)
        confirmed = load_steps >= self._settle_steps
        eligible = confirmed & ~self._last_paid_foot & (self._body_advance > 0.0)
        score = self._landing_scale * (self._body_advance / self._body_goal.clamp_min(1e-6)).clamp(0.0, 1.0)
        # A foot already ahead in the episode's step count earns less on a straight.
        ahead_in_count = self.confirmed_steps > self.confirmed_steps.flip(dims=(1,))
        balance = torch.where(ahead_in_count & ~cautious[:, None], 0.5, 1.0)
        self.landing_points.copy_((score * balance).masked_fill(~eligible, 0.0).sum(dim=1))
        self.cleared_landings.copy_((eligible & self._pending_clearance).sum(dim=1))
        self.confirmed_steps.add_(eligible)
        self._last_paid_foot.copy_(torch.where(eligible.any(dim=1, keepdim=True), eligible, self._last_paid_foot))
        if fallen is not None:
            self._last_paid_foot.masked_fill_(fallen[:, None], False)
        pending &= ~confirmed
        self._pending_steps.copy_(age.masked_fill(~pending, 0))
        self._loading_steps.copy_(load_steps.masked_fill(~pending, 0))

        # A brief touch or balanced double support does not reset the previous bearing foot.
        self._bearing_steps.copy_(torch.where(dominant, self._bearing_steps + 1, 0))
        sustained = self._bearing_steps >= self._settle_steps
        changed = (sustained & ~self._bearing_foot).any(dim=1)
        self._bearing_foot.copy_(torch.where(changed[:, None], sustained, self._bearing_foot) & usable)
        same = (dominant & self._bearing_foot).any(dim=1)
        self._same_bearing_steps.copy_(torch.where(changed | ~valid, 0, self._same_bearing_steps + same.long()))
        self.same_support_seconds.copy_(self._same_bearing_steps * self._dt * same)

        self._swing &= ~support
        self._flight_steps.masked_fill_(~self._swing, 0)
        self._cleared &= self._swing
        self._clear_previous.copy_(clear)
        self._previous_support.copy_(support & usable)

    def reset(self, env_ids):
        for value in vars(self).values():
            if isinstance(value, torch.Tensor):
                value[env_ids] = 0
