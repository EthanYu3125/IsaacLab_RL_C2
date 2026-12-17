"""Measure G1 policy steering sensitivity and compare saved variants in Level 3 Play."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from modify_checkpoint import GAINS, YAW, load_checkpoint, model_from, variant_path

TASK = "Miislab-Humanoid-Gait-Rl-G1-Direct-v1"
SIGNALS = (
    "x",
    "y",
    "station",
    "farthest",
    "lateral_error",
    "command_yaw",
    "actual_yaw_rate",
    "fence",
    "pillar",
    "fallen",
    "gate",
    "outcome",
)
OUTCOMES = ("active", "passed", "timeout", "stationary", "fall", "outside", "penetration", "invalid", "reset")
SEED = 42
PER_DIRECTION = 4
OBS_SAMPLE_STRIDE = 10


def build_models(source):
    return [model_from(load_checkpoint(variant_path(source, gain))) for gain in GAINS]


def collect_play(source, seconds):
    import gymnasium as gym
    from skrl.utils.runner.torch import Runner

    from isaaclab.app import add_launcher_args, launch_simulation

    from isaaclab_rl.skrl import SkrlVecEnvWrapper

    from isaaclab_tasks.utils import resolve_task_config

    import Miislab_humanoid_gait_RL.tasks  # noqa: F401

    launcher = argparse.ArgumentParser()
    add_launcher_args(launcher)
    args = launcher.parse_args([])
    args.visualizer = "none"
    args.device = "cuda:0"
    cfg, agent_cfg = resolve_task_config(
        TASK, "skrl_cfg_entry_point", play_mode=True, overrides=["env.race_level=LEVEL3"]
    )
    cfg.seed = agent_cfg["seed"] = SEED
    cfg.scene.num_envs = count = 2 * len(GAINS) * PER_DIRECTION
    cfg.sim.visualizer_cfgs = []
    cfg.log_dir = str(variant_path(source, 1, fresh=True).parent)
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0)

    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            base = env.unwrapped
            wrapper = SkrlVecEnvWrapper(env, ml_framework="torch")
            runner = Runner(wrapper, agent_cfg)
            runner.agent.load(str(variant_path(source, 1, fresh=True)))
            runner.agent.enable_training_mode(False, apply_to_models=True)
            assert not runner.agent.optimizer.state
            print(f"Fresh optimizer verified at lr={runner.agent.optimizer.param_groups[0]['lr']}", flush=True)
            models = [model.to(base.device) for model in build_models(source)]
            obs, _ = wrapper.reset()
            probe = obs.clone()
            probe[:, YAW] = torch.linspace(-1, 1, count, device=base.device)
            outputs = runner.agent.act(probe, wrapper.state(), timestep=0, timesteps=0)
            mean_actions = outputs[-1].get("mean_actions", outputs[0])
            torch.testing.assert_close(mean_actions, models[0](probe), rtol=1e-5, atol=5e-6)
            print("Deterministic mean matches the installed skrl Play runner", flush=True)
            return rollout(base, wrapper, obs, models, seconds)
        finally:
            env.close()


def track_position(base):
    """Project onto the same gate-local segments used by lap progress."""
    race = base.race
    indices = race._route[:, None], race._nearby_indices[race.gate]
    xy = base._position()
    delta = xy[:, None] - race._route_centers[indices]
    fraction = ((delta * race._segment_tangent[indices]).sum(-1) * race._segment_inverse_length[indices]).clamp(0, 1)
    distance = (delta - fraction[..., None] * race._segment_delta[indices]).norm(dim=-1)
    nearest = distance.argmin(dim=1, keepdim=True)
    station = (race._nearby_segments[race.gate] + fraction).gather(1, nearest)[:, 0] * race.ds
    return xy, station, distance.gather(1, nearest)[:, 0]


def rollout(base, wrapper, obs, models, seconds):
    race = base.race
    count = base.num_envs
    dt = base.step_dt
    steps = math.ceil(seconds / dt)
    directions = race._route.cpu().numpy()
    gains = np.tile(np.repeat(GAINS, PER_DIRECTION), 2)
    bends = np.asarray(base.track.surface_bends)
    first_bends = np.stack((bends[np.argmin(bends[:, 0])], base.track.length - bends[np.argmax(bends[:, 1]), ::-1]))
    exits = torch.as_tensor(first_bends[directions, 1] + 2, device=base.device)
    active = torch.ones(count, dtype=torch.bool, device=base.device)
    trace = torch.full((steps, count, len(SIGNALS)), torch.nan, device=base.device)
    # Keep a decimated observation stream from each policy for counterfactual replay.
    probes = torch.empty((math.ceil(steps / OBS_SAMPLE_STRIDE), count, obs.shape[1]), device=base.device)
    done_indices = torch.full((count,), steps - 1, device=base.device, dtype=torch.int64)
    get_rewards = base._get_rewards
    reset_idx = base._reset_idx
    tick = 0

    def record():
        reward = get_rewards()
        xy, station, offset = track_position(base)
        passed = (
            (station >= exits)
            & (race.gate >= (exits / 2).floor())
            & (offset <= race.half_widths)
            & ~base._failure_active
            & ~base.reset_buf
        )
        status = torch.zeros_like(race.gate)
        status[passed] = 1
        status[base.reset_buf] = 8
        status[base.reset_time_outs] = 2
        trace[tick] = torch.column_stack(
            (
                xy,
                station,
                race.farthest_progress,
                offset,
                obs[:, YAW],
                base._robot.data.root_ang_vel_w.torch[:, 2],
                base._fence_contact_active,
                base._pillar_contact_active,
                base._failure_active,
                race.gate,
                status,
            )
        )
        return reward

    def record_reset(ids):
        outcome = trace[tick, ids, -1]
        terminated = base.reset_terminated[ids]
        outcome[terminated & (race._stationary_steps[ids] > math.floor(3 / dt))] = 3
        outcome[terminated & (base._fallen_steps[ids] >= 50)] = 4
        outcome[terminated & base._fence_exceeded()[ids]] = 5
        outcome[terminated & base._ground_penetrated()[ids]] = 6
        outcome[base._invalid_transition[ids]] = 7
        trace[tick, ids, -1] = outcome
        reset_idx(ids)

    print(f"First bend [entry, exit] by direction in meters: {first_bends.tolist()}", flush=True)
    base._get_rewards = record
    base._reset_idx = record_reset
    try:
        for tick in range(steps):
            if tick % OBS_SAMPLE_STRIDE == 0:
                probes[tick // OBS_SAMPLE_STRIDE] = obs
            grouped = obs.reshape(2, len(GAINS), PER_DIRECTION, -1)
            actions = torch.stack([model(grouped[:, ix]) for ix, model in enumerate(models)], dim=1)
            obs, *_ = wrapper.step(actions.flatten(0, 2))
            ended = active & (trace[tick, :, -1] != 0)
            done_indices[ended] = tick
            active &= ~ended
            if tick % 50 == 49 and not active.any().item():
                break
            if tick % 500 == 499:
                print(f"Simulation {(tick + 1) * dt:.0f}s, active trials {active.sum().item()}/{count}", flush=True)
    finally:
        base._get_rewards = get_rewards
        base._reset_idx = reset_idx
    return {
        "trace": trace[: tick + 1].cpu().numpy(),
        "probes": probes[: tick // OBS_SAMPLE_STRIDE + 1].cpu().numpy(),
        "probe_stride": OBS_SAMPLE_STRIDE,
        "done_indices": done_indices.clamp_max(tick).cpu().numpy(),
        "dt": dt,
        "directions": directions,
        "gains": gains,
        "first_bends": first_bends,
        "center": base.track.center,
        "joint_names": np.asarray(base._robot.joint_names),
    }


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def estimate_lag(command, actual, dt):
    """Estimate lag by cross-correlation of first differences during steering."""
    dx, dy = np.diff(command), np.diff(actual)
    if dx.size < math.ceil(2 / dt):
        return math.nan
    scores = []
    for lag in range(round(1 / dt) + 1):
        left = dx[: dx.size - lag]
        right = dy[lag:]
        denom = np.linalg.norm(left) * np.linalg.norm(right)
        scores.append(left @ right / denom if denom > 1e-8 else -1.0)
    return np.argmax(scores) * dt if max(scores) >= 0.1 else math.nan


def summarize(result, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trace, dt = result["trace"], result["dt"]
    rows, trials = [], []
    fig, panels = plt.subplots(2, 4, figsize=(16, 6), sharex=True, sharey=True, layout="constrained")
    for trial, end in enumerate(result["done_indices"]):
        route, gain = result["directions"][trial], result["gains"][trial]
        direction = ("CCW", "CW")[route]
        entry, exit_ = result["first_bends"][route]
        series = trace[: end + 1, trial]
        for tick, values in enumerate(series):
            rows.append(
                dict(
                    trial=trial,
                    direction=direction,
                    gain=gain,
                    time_s=(tick + 1) * dt,
                    **dict(zip(SIGNALS, values, strict=True)),
                )
            )
        x, y, station, farthest, offset, command, actual, fence, pillar, fallen, _, status = series.T
        approach = (farthest >= entry - 5) & (farthest <= exit_ + 2)
        turning = approach & (np.abs(command) >= 0.1)
        yaw_error = np.abs(actual[turning] - command[turning])
        wrong = (actual[turning] * command[turning] < 0) & (np.abs(actual[turning]) >= 0.1)
        trials.append(
            dict(
                trial=trial,
                direction=direction,
                gain=gain,
                outcome=OUTCOMES[int(status[-1])] if status[-1] else "time_limit",
                time_s=len(series) * dt,
                farthest_m=float(np.nanmax(farthest)),
                reached_bend=bool(farthest.max() >= entry),
                fence_contacts=int(np.count_nonzero(np.diff(fence, prepend=0) > 0)),
                pillar_contacts=int(np.count_nonzero(np.diff(pillar, prepend=0) > 0)),
                falls=int(np.count_nonzero(np.diff(fallen, prepend=0) > 0)),
                mean_offset_m=float(np.nanmean(offset)),
                max_offset_m=float(np.nanmax(offset)),
                turning_steps=int(turning.sum()),
                yaw_mae=float(yaw_error.mean()) if yaw_error.size else math.nan,
                wrong_turn_ratio=float(wrong.mean()) if wrong.size else math.nan,
                max_command_fraction=float((abs(command[turning]) >= 0.999).mean()) if wrong.size else math.nan,
                estimated_lag_s=estimate_lag(command[approach], actual[approach], dt),
            )
        )
        ax = panels[route, GAINS.index(gain)]
        ax.plot(*result["center"].T, color="0.8", zorder=0)
        ax.plot(x, y, linewidth=1)
        ax.scatter(x[-1], y[-1], color="green" if status[-1] == 1 else "red", s=9, zorder=3)
        ax.set_aspect("equal")
        ax.set_title(f"{direction}, yaw ×{gain:g}")
    fig.supxlabel("Track-local x (m)")
    fig.supylabel("Track-local y (m)")
    fig.savefig(output / "play_trajectories.png", dpi=160)
    plt.close(fig)
    write_csv(output / "play_steps.csv", rows)
    write_csv(output / "play_trials.csv", trials)
    return trials


def sensitivity(source, result, output):
    import matplotlib.pyplot as plt

    samples, labels = [], []
    probe_stride = int(result.get("probe_stride", 1))
    trial_ids = result.get("baseline_ids", np.arange(len(result["done_indices"])))
    for index, trial in enumerate(trial_ids):
        end = result["done_indices"][trial]
        route = result["directions"][trial]
        entry, exit_ = result["first_bends"][route]
        station = result["trace"][: end + 1, trial, 3]
        fail = result["trace"][end, trial, -1] >= 2
        categories = np.where(
            station < entry - 5, "before_approach", np.where(station < entry, "bend_approach", "bend")
        )
        for tick in range(0, end + 1, OBS_SAMPLE_STRIDE):
            category = "before_reset" if fail and (end - tick) * result["dt"] <= 2 else categories[tick]
            if station[tick] <= exit_ + 2:
                samples.append(result["probes"][tick // probe_stride, index])
                labels.append((trial, tick, category, result["gains"][trial]))
    sample_array = np.asarray(samples)
    finite = np.isfinite(sample_array).all(axis=1)
    observations = torch.as_tensor(sample_array[finite])
    labels = [label for label, valid in zip(labels, finite, strict=True) if valid]
    grid = torch.linspace(-1, 1, 9)
    sweep = observations[:, None].repeat(1, len(grid), 1)
    sweep[:, :, YAW] = grid
    rows, joint_rows = [], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    chart_subsets = (
        ("Original policy before reset", [i for i, label in enumerate(labels) if label[2:] == ("before_reset", 1)]),
        ("Actual bend observations", [i for i, label in enumerate(labels) if label[2] == "bend"]),
    )
    for gain, model in zip(GAINS, build_models(source), strict=True):
        with torch.no_grad():
            actions = model(sweep)
            rms_change = (actions - actions[:, 4:5]).square().mean(dim=-1).sqrt()
            finite_diff = ((actions[:, 5] - actions[:, 3]) / 0.5).abs()
        yaw_basis = torch.zeros(observations.shape[1], dtype=observations.dtype)
        yaw_basis[YAW] = 1
        _, directional_derivative = torch.func.jvp(model, (observations,), (yaw_basis.expand_as(observations),))
        jacobian = directional_derivative.detach().abs()
        for ax, (title, subset) in zip(axes, chart_subsets, strict=True):
            ax.set_title(title)
            if subset:
                ax.plot(grid, rms_change[subset].mean(0), marker="o", label=f"yaw ×{gain:g}")
        for (trial, tick, category, source_gain), changes in zip(labels, rms_change, strict=True):
            for command_yaw, change in zip(grid, changes, strict=True):
                rows.append(
                    dict(
                        gain=gain,
                        trial=trial,
                        tick=tick,
                        category=category,
                        source_gain=source_gain,
                        command_yaw=float(command_yaw),
                        rms_action_delta=float(change),
                    )
                )
        for category, source_gain in sorted({label[2:] for label in labels}):
            select = [i for i, label in enumerate(labels) if label[2:] == (category, source_gain)]
            for name, derivative, difference in zip(
                result["joint_names"], jacobian[select].mean(0), finite_diff[select].mean(0), strict=True
            ):
                joint_rows.append(
                    dict(
                        gain=gain,
                        category=category,
                        source_gain=source_gain,
                        samples=len(select),
                        joint=name,
                        abs_jacobian=float(derivative),
                        abs_centered_difference=float(difference),
                    )
                )
    fig.supxlabel("Yaw command (rad/s)")
    fig.supylabel("RMS action change vs. yaw command 0")
    for ax, (_, subset) in zip(axes, chart_subsets, strict=True):
        if subset:
            ax.legend()
        else:
            ax.text(0.5, 0.5, "No observations", ha="center", transform=ax.transAxes)
    fig.savefig(output / "yaw_sensitivity.png", dpi=160)
    plt.close(fig)
    write_csv(output / "sensitivity.csv", rows)
    write_csv(output / "sensitivity_joints.csv", joint_rows)


def write_comparison(output, trials):
    rows = []
    for direction in ("both", "CCW", "CW"):
        for gain in GAINS:
            group = [trial for trial in trials if trial["gain"] == gain and direction in ("both", trial["direction"])]
            turning_steps = sum(trial["turning_steps"] for trial in group)
            rows.append(
                dict(
                    direction=direction,
                    gain=gain,
                    trials=len(group),
                    reached_bend=sum(trial["reached_bend"] for trial in group),
                    passed=sum(trial["outcome"] == "passed" for trial in group),
                    fence_contacts=sum(trial["fence_contacts"] for trial in group),
                    pillar_contacts=sum(trial["pillar_contacts"] for trial in group),
                    falls=sum(trial["falls"] for trial in group),
                    mean_farthest_m=np.mean([trial["farthest_m"] for trial in group]),
                    mean_max_offset_m=np.mean([trial["max_offset_m"] for trial in group]),
                    turning_steps=turning_steps,
                    yaw_mae=(
                        sum(trial["yaw_mae"] * trial["turning_steps"] for trial in group if trial["turning_steps"])
                        / turning_steps
                        if turning_steps
                        else math.nan
                    ),
                )
            )
    write_csv(output / "play_comparison.csv", rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--capture", type=Path, help="Rebuild reports from an existing play_capture.npz")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be a finite positive duration")
    torch.set_num_threads(1)
    source = args.checkpoint.resolve(strict=True)
    output = variant_path(source, 1, fresh=True).parent
    if args.capture is None:
        result = collect_play(source, args.seconds)
        np.savez_compressed(output / "play_capture.npz", **result)
    else:
        with np.load(args.capture, allow_pickle=False) as capture:
            result = dict(capture)
    trials = summarize(result, output)
    write_comparison(output, trials)
    sensitivity(source, result, output)
    print(f"Reports saved to {output}", flush=True)


if __name__ == "__main__":
    main()
