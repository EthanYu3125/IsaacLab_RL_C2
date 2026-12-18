"""Per-environment tracking for same-foot strides and sustained support."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .rewards import RewardsCfg


class AlternatingTouchdowns:
    """Measure valid same-foot strides at touchdown."""

    def __init__(self, count: int, device: torch.device | str):
        self.support = torch.zeros((count, 2), dtype=torch.bool, device=device)
        self.forward_step_length = torch.zeros(count, device=device)
        self._last_landing_xy = torch.zeros((count, 2, 2), device=device)
        self._has_landed = torch.zeros_like(self.support)
        self.double_support_steps = torch.zeros(count, dtype=torch.long, device=device)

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
