"""Per-environment tracking for alternating touchdowns and sustained support."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .rewards import RewardsCfg


class AlternatingTouchdowns:
    """Track changes in foot support and enforce alternating rewarded landings."""

    def __init__(self, count: int, device: torch.device | str):
        self.support = torch.zeros((count, 2), dtype=torch.bool, device=device)
        self.awarded = torch.zeros(count, dtype=torch.bool, device=device)
        self.reward_scale = torch.zeros(count, device=device)
        self.forward_step_length = torch.zeros_like(self.reward_scale)
        self._last_landing_xy = torch.zeros((count, 2, 2), device=device)
        self._has_landed = torch.zeros_like(self.support)
        self.double_support_steps = torch.zeros(count, dtype=torch.long, device=device)
        self.same_lead_steps = torch.zeros_like(self.double_support_steps)
        self.forward_gait = torch.zeros_like(self.awarded)
        self._leading_foot = torch.zeros(count, device=device)
        self._expect_first_foot = torch.zeros_like(self.awarded)
        self._last_reward_step = torch.full((count,), -1, dtype=torch.long, device=device)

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
        landed = support & ~self.support
        # The first sample establishes the previous contact state after reset.
        valid_landing = (step > 1) & ~failed
        foot_separation = foot_xy[:, 0] - foot_xy[:, 1]
        landing_displacement = foot_xy - self._last_landing_xy
        if course_tangent is None:
            left_step_length = foot_separation[:, 0]
            stride_lengths = landing_displacement[..., 0]
        else:
            left_step_length = (foot_separation * course_tangent).sum(dim=-1)
            stride_lengths = (landing_displacement * course_tangent[:, None, :]).sum(dim=-1)

        valid_landings = landed & valid_landing[:, None] & foot_xy.isfinite().all(dim=-1)
        # The other foot is strictly between the two landings when its gap behind the new landing
        # is positive and smaller than the stride.
        lead = torch.stack((left_step_length, -left_step_length), dim=1)
        eligible = valid_landings & self._has_landed & (lead > 0.0) & (lead < stride_lengths)
        eligible &= stride_lengths.isfinite()
        self.forward_step_length.copy_(stride_lengths.masked_fill(~eligible, 0.0).amax(dim=1))
        self._last_landing_xy.copy_(torch.where(valid_landings[..., None], foot_xy, self._last_landing_xy))
        self._has_landed |= valid_landings

        first_reward = self._last_reward_step < 0
        min_length = cfg.touchdown_min_step_length
        first_foot = landed[:, 0] & (left_step_length >= min_length) & (first_reward | self._expect_first_foot)
        second_foot = landed[:, 1] & (-left_step_length >= min_length) & (first_reward | ~self._expect_first_foot)
        ready = first_reward | (step - self._last_reward_step >= cfg.touchdown_min_interval_steps)
        self.awarded[:] = valid_landing & ready & (first_foot | second_foot)
        length_error = (left_step_length.abs() - cfg.touchdown_target_step_length) / cfg.touchdown_step_length_std
        self.reward_scale.copy_(torch.where(self.awarded, (1.0 + length_error.square()).reciprocal(), 0.0))
        self._expect_first_foot[:] = torch.where(self.awarded, ~first_foot, self._expect_first_foot)
        self._last_reward_step[:] = torch.where(self.awarded, step, self._last_reward_step)
        self.double_support_steps[:] = torch.where(support.all(dim=1), self.double_support_steps + 1, 0)
        self.support.copy_(support)

    def update_leading_foot(self, left_ahead, eligible, separation):
        # Keep the established leader through the deadband. A real pass by the other foot restarts the timer.
        leader = torch.where(left_ahead.abs() >= separation, left_ahead.sign(), self._leading_foot)
        self.same_lead_steps.copy_(
            torch.where(
                eligible & (leader != 0),
                torch.where(leader == self._leading_foot, self.same_lead_steps + 1, 1),
                0,
            )
        )
        self._leading_foot.copy_(torch.where(eligible, leader, 0))
        self.forward_gait.copy_(eligible)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.support[env_ids] = False
        self.awarded[env_ids] = False
        self.reward_scale[env_ids] = 0.0
        self.forward_step_length[env_ids] = 0.0
        self._last_landing_xy[env_ids] = 0.0
        self._has_landed[env_ids] = False
        self.double_support_steps[env_ids] = 0
        self.same_lead_steps[env_ids] = 0
        self.forward_gait[env_ids] = False
        self._leading_foot[env_ids] = 0
        self._expect_first_foot[env_ids] = False
        self._last_reward_step[env_ids] = -1
