"""Find invalid G1 transitions before collecting rewards or PPO samples."""

import math

import torch

from isaaclab.utils import configclass


@configclass
class NumericsCfg:
    joint_acc_limit: float = 20_000.0  # rad/s², per joint
    root_lin_vel_limit: float = 20.0  # m/s, 3D norm
    root_ang_vel_limit: float = 50.0  # rad/s, 3D norm
    step_reward_limit: float = 5_000.0  # weighted reward per step, excluding the expected finish bonus

    def validate_limits(self):
        for name in ("joint_acc_limit", "root_lin_vel_limit", "root_ang_vel_limit", "step_reward_limit"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Numerics {name} must be finite and positive")


def inspect_physics_state(data, contact, cfg: NumericsCfg):
    joint_acc = data.joint_acc.torch
    root_lin_vel = data.root_lin_vel_w.torch
    root_ang_vel = data.root_ang_vel_w.torch
    state = torch.cat(
        (
            data.root_pos_w.torch,
            data.root_quat_w.torch,
            root_lin_vel,
            root_ang_vel,
            data.joint_pos.torch,
            data.joint_vel.torch,
            joint_acc,
            data.projected_gravity_b.torch,
            contact.net_normal_forces_w.torch.flatten(1),
        ),
        dim=1,
    )
    nonfinite = ~torch.isfinite(state).all(dim=1)
    stats = {"Non-finite physics state": nonfinite.sum()}
    bad = nonfinite.clone()
    for label, values, limit in (
        ("Joint acceleration", joint_acc.abs(), cfg.joint_acc_limit),
        (
            "Root linear speed",
            torch.linalg.vector_norm(root_lin_vel, dim=1, keepdim=True, dtype=torch.float64),
            cfg.root_lin_vel_limit,
        ),
        (
            "Root angular speed",
            torch.linalg.vector_norm(root_ang_vel, dim=1, keepdim=True, dtype=torch.float64),
            cfg.root_ang_vel_limit,
        ),
    ):
        finite_values = values.masked_fill(~torch.isfinite(values), -torch.inf)
        exceed = (finite_values > limit).any(dim=1)
        bad |= exceed
        stats[label + " above limit"] = exceed.sum()
        stats[label + " (max)"] = finite_values.amax()
    return bad, stats


def inspect_rewards(raw, weights, step_dt, finish_index, expected_finish, limit):
    """Return weighted terms and unfiltered diagnostic data for one policy step."""
    disabled = (weights == 0)[:, None]
    weighted = (raw.masked_fill(disabled, 0.0) * weights[:, None]) * step_dt
    reward = weighted.sum(dim=0)
    finite = torch.isfinite(reward)
    nonfinite = ~torch.isfinite(weighted).all(dim=0) | ~finite

    unexpected = weighted.clone()
    unexpected[finish_index] -= expected_finish
    outlier = (unexpected.abs() > limit).any(dim=0) | ((reward - expected_finish).abs() > limit)
    stats = {
        "Non-finite enabled reward": nonfinite.sum(),
        "Disabled non-finite reward terms": (disabled & ~torch.isfinite(raw)).sum(),
        "Reward above limit": (outlier & ~nonfinite).sum(),
        "Step reward (min)": reward.masked_fill(~finite, torch.inf).amin(),
        "Step reward (max)": reward.masked_fill(~finite, -torch.inf).amax(),
    }
    return weighted, reward, nonfinite | outlier, stats
