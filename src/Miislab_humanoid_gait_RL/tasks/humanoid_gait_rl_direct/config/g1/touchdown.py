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
        self.double_support_steps = torch.zeros(count, dtype=torch.long, device=device)
        self._expect_first_foot = torch.zeros_like(self.awarded)
        self._last_reward_step = torch.full((count,), -1, dtype=torch.long, device=device)

    def update(
        self,
        upward_forces: torch.Tensor,
        step: torch.Tensor,
        forward_speed: torch.Tensor,
        failed: torch.Tensor,
        cfg: RewardsCfg,
    ) -> None:
        support = upward_forces > cfg.feet_contact_force_threshold
        landed = support & ~self.support
        first_reward = self._last_reward_step < 0
        first_foot = landed[:, 0] & (first_reward | self._expect_first_foot)
        second_foot = landed[:, 1] & (first_reward | ~self._expect_first_foot)
        ready = first_reward | (step - self._last_reward_step >= cfg.touchdown_min_interval_steps)
        eligible = (forward_speed >= cfg.touchdown_min_forward_speed) & ~failed
        # The first sample establishes the previous contact state after reset.
        self.awarded[:] = (step > 1) & eligible & ready & (first_foot | second_foot)
        # If both feet land together before the first reward, select just the first foot.
        self._expect_first_foot[:] = torch.where(self.awarded, ~first_foot, self._expect_first_foot)
        self._last_reward_step[:] = torch.where(self.awarded, step, self._last_reward_step)
        self.double_support_steps[:] = torch.where(support.all(dim=1), self.double_support_steps + 1, 0)
        self.support.copy_(support)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.support[env_ids] = False
        self.awarded[env_ids] = False
        self.double_support_steps[env_ids] = 0
        self._expect_first_foot[env_ids] = False
        self._last_reward_step[env_ids] = -1
