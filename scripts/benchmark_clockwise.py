"""Screen static G1 checkpoint weight changes on the full Level 3 clockwise route."""

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from analyze_checkpoint import TASK, track_position, write_csv
from modify_checkpoint import FIRST_WEIGHT, check_equal, load_checkpoint, model_from, source_hash, variant_path

SEEDS = (42, 43)
FORWARD = slice(9, 10)
SIDEWAYS = slice(10, 11)
YAW = slice(11, 12)
SCAN = slice(123, 310)
SCREEN_TRIALS = 4
FINAL_TRIALS = 8
WORLD_COUNT = 2 * 6 * SCREEN_TRIALS
OUTCOMES = ("time_limit", "finished", "timeout", "stationary", "fall", "outside", "penetration", "invalid", "reset")
SIGNALS = (
    "x",
    "y",
    "station",
    "farthest",
    "lateral_error",
    "along_speed",
    "yaw_rate",
    "vx_command",
    "vy_command",
    "yaw_command",
    "fence",
    "pillar",
    "fallen",
    "outcome",
)


@dataclass(frozen=True)
class Gains:
    yaw: float = 1.0
    forward: float = 1.0
    sideways: float = 1.0
    scan: float = 1.0

    @property
    def name(self):
        return (
            f"yaw{round(100 * self.yaw)}_vx{round(100 * self.forward)}"
            f"_vy{round(100 * self.sideways)}_scan{round(100 * self.scan)}"
        )


class Checkpoints:
    def __init__(self, source, output):
        self.source = source
        self.output = output
        self.digest = source_hash(source)
        self.original = load_checkpoint(source)

    @torch.no_grad()
    def resolve(self, gains):
        if gains.forward == gains.sideways == gains.scan == 1:
            existing = variant_path(self.source, gains.yaw)
            if existing.exists():
                return existing
        changes = (
            (FORWARD, gains.forward),
            (SIDEWAYS, gains.sideways),
            (YAW, gains.yaw),
            (SCAN, gains.scan),
        )
        policy = dict(self.original["policy"])
        weight = policy[FIRST_WEIGHT] = policy[FIRST_WEIGHT].clone()
        for columns, gain in changes:
            weight[:, columns] *= gain
        expected = {**self.original, "policy": policy, "value": policy}
        target = self.output / f"{self.source.stem}_{gains.name}.pt"
        if not target.exists():
            with target.open("xb") as stream:
                torch.save(expected, stream)
        actual = load_checkpoint(target)
        check_equal(actual, expected)
        check = torch.randn(24, weight.shape[1], generator=torch.Generator().manual_seed(42)) * 0.15
        scaled = check.clone()
        for columns, gain in changes:
            scaled[:, columns] *= gain
        torch.testing.assert_close(model_from(actual)(check), model_from(self.original)(scaled), rtol=1e-5, atol=5e-6)
        return target


def describe_sections(track):
    names = [*track.raised_sections, "bend_left", "bend_right"]
    names.extend(("pillars_main", "pillars_small"))
    bounds = np.vstack([*track.raised_sections.values(), track.surface_bends, track.pillar_section_bounds])
    clockwise = track.length - bounds[:, ::-1]
    order = np.argsort(clockwise[:, 0])
    return order, [(names[i], *clockwise[i]) for i in order]


def section_kind(section):
    if section.startswith(("bend_", "pillars_")):
        return "steering"
    return None if section == "" else "terrain"


def follow_up(selected, batches):
    candidates = []
    for gains in selected:
        failures = [row for row in batches[gains] if row["failed_section"]]
        if failures:
            first = min(failures, key=lambda row: row["ordered_passed"])["failed_section"]
            if section_kind(first) == "steering":
                candidates.extend(replace(gains, sideways=value) for value in (1.25, 1.50))
            else:
                candidates.extend(replace(gains, scan=value) for value in (0.85, 1.15))
    return list(dict.fromkeys(candidates))


def ranking(rows):
    return (
        sum(row["goal"] for row in rows),
        sum(row["finished"] for row in rows),
        sum(row["ordered_passed"] for row in rows),
        sum(row["farthest_m"] for row in rows),
        -sum(row["fence_contacts"] + row["pillar_contacts"] + row["falls"] for row in rows),
    )


def contact_events(values):
    return int(np.count_nonzero(np.diff(values, prepend=0) > 0))


class CoursePlay:
    def __init__(self, wrapper, env, checkpoints, seconds):
        self.wrapper = wrapper
        self.env = env
        self.base = env.unwrapped
        self.checkpoints = checkpoints
        self.seconds = seconds
        self.order, self.sections = describe_sections(self.base.track)
        self.section_ids = torch.as_tensor(self.order, device=self.base.device)
        self.trials = []
        self.sections_log = []
        self.trajectories = []

    def run(self, label, candidates, repeats, seed, exact_runner=None):
        base = self.base
        count = len(candidates) * repeats
        if count > base.num_envs // 2:
            raise ValueError("Too many policies for the clockwise environments")
        start = (base.num_envs + 1) // 2
        slots = slice(start, start + count)
        device = base.device
        models = [model_from(load_checkpoint(self.checkpoints.resolve(gains))).to(device) for gains in candidates]
        dt = base.step_dt
        steps = math.ceil(self.seconds / dt)
        # The skrl wrapper only forwards the first reset. Each comparison needs its own start.
        observations, _ = self.env.reset(seed=seed)
        obs = observations["policy"]
        if exact_runner is not None:
            probe = obs.clone()
            probe[:, 9:12] = torch.linspace(-1, 1, base.num_envs, device=device)[:, None]
            for gains, model in zip(candidates, models, strict=True):
                exact_runner.agent.load(str(self.checkpoints.resolve(gains)))
                outputs = exact_runner.agent.act(probe, self.wrapper.state(), timestep=0, timesteps=0)
                torch.testing.assert_close(
                    outputs[-1].get("mean_actions", outputs[0]), model(probe), atol=5e-6, rtol=1e-5
                )
        data = torch.empty((steps, count, len(SIGNALS)), device=device)
        passed_at = torch.full((count, len(self.sections)), -1, dtype=torch.long, device=device)
        active = torch.ones(count, dtype=torch.bool, device=device)
        ended_at = torch.full((count,), steps - 1, dtype=torch.long, device=device)
        actions = obs.new_zeros((base.num_envs, base.cfg.action_space))
        tick = 0
        get_rewards, reset_idx = base._get_rewards, base._reset_idx

        def record_rewards():
            rewards = get_rewards()
            xy, station, offset = track_position(base)
            robot = base._robot.data
            along = (robot.root_lin_vel_w.torch[:, :2] * base.race.course_tangent).sum(dim=1)
            status = torch.zeros_like(base.race.gate)
            status[base.reset_buf] = 8
            status[base.reset_time_outs] = 2
            status[base._finished] = 1
            data[tick] = torch.column_stack(
                (
                    xy[slots],
                    station[slots],
                    base.race.farthest_progress[slots],
                    offset[slots],
                    along[slots],
                    robot.root_ang_vel_w.torch[slots, 2],
                    obs[slots, 9:12],
                    base._fence_contact_active[slots],
                    base._pillar_contact_active[slots],
                    base._failure_active[slots],
                    status[slots],
                )
            )
            new_passes = base.race._terrain_paid[slots][:, self.section_ids] & active[:, None] & (passed_at < 0)
            passed_at.masked_fill_(new_passes, tick)
            return rewards

        def record_reset(ids):
            ids_here = ids[(ids >= start) & (ids < start + count)]
            local = ids_here - start
            status = data[tick, local, -1]
            terminated = base.reset_terminated[ids_here] & ~base._finished[ids_here]
            if len(ids_here):
                status[terminated & (base.race._stationary_steps[ids_here] > math.floor(3 / dt))] = 3
                status[terminated & (base._fallen_steps[ids_here] >= 50)] = 4
                status[terminated & base._fence_exceeded()[ids_here]] = 5
                status[terminated & base._ground_penetrated()[ids_here]] = 6
                status[base._invalid_transition[ids_here]] = 7
                data[tick, local, -1] = status
            reset_idx(ids)

        print(f"{label} seed {seed}: {', '.join(gain.name for gain in candidates)}", flush=True)
        base._get_rewards, base._reset_idx = record_rewards, record_reset
        try:
            for tick in range(steps):
                grouped = obs[slots].reshape(len(models), repeats, -1)
                actions[slots] = torch.cat([model(grouped[i]) for i, model in enumerate(models)]).masked_fill(
                    ~active[:, None], 0
                )
                obs, *_ = self.wrapper.step(actions)
                ended_at[active & (data[tick, :, -1] != 0)] = tick
                active &= data[tick, :, -1] == 0
                if tick % 50 == 49 and not active.any().item():
                    break
                if tick % 500 == 499:
                    print(f"  {dt * (tick + 1):.0f}s simulated, {active.sum().item()}/{count} active", flush=True)
        finally:
            base._get_rewards, base._reset_idx = get_rewards, reset_idx

        trace = data[: tick + 1].cpu().numpy()
        ends = ended_at.clamp_max(tick).cpu().numpy()
        stamps = passed_at.cpu().numpy()
        batch = {gains: [] for gains in candidates}
        for i, end in enumerate(ends):
            gains = candidates[i // repeats]
            trial = trace[: end + 1, i]
            key = dict(stage=label, seed=seed, candidate=gains.name, trial=i % repeats, material_order=(start + i) % 2)
            row = self.record_trial(key, trial, stamps[i], dt)
            batch[gains].append(row)
        self.write_results()
        for gains, rows in batch.items():
            print(
                f"  {gains.name}: rank {ranking(rows)}, failures {[row['failed_section'] for row in rows]}", flush=True
            )
        return batch

    def record_trial(self, key, trace, stamps, dt):
        metrics = dict(zip(SIGNALS, trace.T, strict=True))
        passed = (stamps >= 0) & (stamps < len(trace))
        ordered = 0
        previous_step = -1
        for stamp in stamps:
            if stamp <= previous_step or stamp >= len(trace):
                break
            ordered += 1
            previous_step = stamp
        status = OUTCOMES[int(metrics["outcome"][-1])]
        row = dict(
            **key,
            outcome=status,
            finished=status == "finished",
            goal=ordered == len(self.sections),
            ordered_passed=ordered,
            failed_section=self.sections[ordered][0] if ordered < len(self.sections) else "",
            farthest_m=float(np.nanmax(metrics["farthest"])),
            fence_contacts=contact_events(metrics["fence"]),
            pillar_contacts=contact_events(metrics["pillar"]),
            falls=contact_events(metrics["fallen"]),
            time_s=len(trace) * dt,
        )
        self.trials.append(row)
        self.trajectories.append((key, trace[:, :2].copy()))
        for section, stamp, credited in zip(self.sections, stamps, passed, strict=True):
            name, low, high = section
            mask = (metrics["station"] >= low) & (metrics["station"] < high)
            speed = metrics["along_speed"][mask]
            vx = metrics["vx_command"][mask]
            yaw_command = metrics["yaw_command"][mask]
            yaw_rate = metrics["yaw_rate"][mask]
            self.sections_log.append(
                dict(
                    **key,
                    section=name,
                    entry_m=low,
                    exit_m=high,
                    observed=bool(mask.any()),
                    passed=credited,
                    pass_time_s=(int(stamp) + 1) * dt if credited else "",
                    mean_actual_speed=float(np.mean(speed)) if speed.size else "",
                    mean_command_speed=float(np.mean(vx)) if vx.size else "",
                    speed_mae=float(np.mean(np.abs(speed - vx))) if speed.size else "",
                    yaw_mae=float(np.mean(np.abs(yaw_command - yaw_rate))) if yaw_rate.size else "",
                    max_lateral_error=float(np.max(metrics["lateral_error"][mask])) if speed.size else "",
                    fence_contacts=contact_events(metrics["fence"][mask]),
                    pillar_contacts=contact_events(metrics["pillar"][mask]),
                    falls=contact_events(metrics["fallen"][mask]),
                )
            )
        return row

    def write_results(self):
        output = self.checkpoints.output
        write_csv(output / "course_trials.csv", self.trials)
        write_csv(output / "course_sections.csv", self.sections_log)

    def plot(self, finalists):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        panels = max(1, len(finalists))
        fig, axes = plt.subplots(panels, len(SEEDS), figsize=(10, 2.75 * panels), squeeze=False, layout="constrained")
        for row, gains in enumerate(finalists):
            for column, seed in enumerate(SEEDS):
                ax = axes[row, column]
                ax.plot(*self.base.track.center.T, color="0.77", linewidth=2)
                for key, trace in self.trajectories:
                    if key["stage"] == "final" and key["candidate"] == gains.name and key["seed"] == seed:
                        ax.plot(*trace.T, linewidth=1)
                        ax.scatter(*trace[-1], s=9, color="black")
                ax.set_aspect("equal")
                ax.set_title(f"{gains.name}, seed {seed}")
        fig.supxlabel("Track-local x (m)")
        fig.supylabel("Track-local y (m)")
        fig.savefig(self.checkpoints.output / "course_trajectories.png", dpi=160)
        plt.close(fig)


def accepted(rows):
    return sum(row["goal"] for row in rows) >= 6 and all(
        sum(row["goal"] for row in rows if row["material_order"] == material) >= 3 for material in (0, 1)
    )


def experiment(play, runner, candidates):
    if candidates:
        screening = play.run("follow_up", candidates, SCREEN_TRIALS, SEEDS[0], exact_runner=runner)
    else:
        baselines = [Gains(), Gains(yaw=1.5), Gains(yaw=2)]
        screening = play.run("baseline", baselines, SCREEN_TRIALS, SEEDS[0], exact_runner=runner)
        if not any(all(row["goal"] for row in rows) for rows in screening.values()):
            forward = [Gains(yaw=yaw, forward=gain) for yaw in (1.5, 2) for gain in (0.65, 0.80, 1.15)]
            screening.update(play.run("forward", forward, SCREEN_TRIALS, SEEDS[0]))
            leaders = sorted(screening, key=lambda gain: ranking(screening[gain]), reverse=True)[:2]
            next_candidates = follow_up(leaders, screening)
            if next_candidates and not any(all(row["goal"] for row in screening[gain]) for gain in leaders):
                screening.update(play.run("targeted", next_candidates, SCREEN_TRIALS, SEEDS[0]))

    finalists = sorted(screening, key=lambda gain: ranking(screening[gain]), reverse=True)[:2]
    validation = {gains: [] for gains in finalists}
    qualified = dict.fromkeys(finalists, True)
    for seed in SEEDS:
        for gains, rows in play.run("final", finalists, FINAL_TRIALS, seed, exact_runner=runner).items():
            validation[gains].extend(rows)
            qualified[gains] &= accepted(rows)
    best = max(finalists, key=lambda gains: (qualified[gains], ranking(validation[gains])))
    for gains in finalists:
        print(f"{gains.name}: {ranking(validation[gains])}, qualified={qualified[gains]}", flush=True)
    play.plot(finalists)
    path = play.checkpoints.resolve(best)
    write_csv(
        play.checkpoints.output / "course_selection.csv",
        [
            dict(
                candidate=best.name,
                checkpoint=str(path),
                passed_validation=qualified[best],
                source_sha256=play.checkpoints.digest,
            ),
        ],
    )
    print(f"Selected {path}", flush=True)


def launch(checkpoints, seconds, candidates):
    import gymnasium as gym
    from skrl.utils.runner.torch import Runner

    from isaaclab.app import add_launcher_args, launch_simulation

    from isaaclab_rl.skrl import SkrlVecEnvWrapper

    from isaaclab_tasks.utils import resolve_task_config

    import Miislab_humanoid_gait_RL.tasks  # noqa: F401

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args([])
    args.visualizer, args.device = "none", "cuda:0"
    cfg, agent_cfg = resolve_task_config(
        TASK, "skrl_cfg_entry_point", play_mode=True, overrides=["env.race_level=LEVEL3"]
    )
    cfg.seed = agent_cfg["seed"] = SEEDS[0]
    cfg.scene.num_envs = WORLD_COUNT
    cfg.sim.visualizer_cfgs = []
    cfg.log_dir = str(checkpoints.output)
    if cfg.pillar_route_guidance:
        raise ValueError("This benchmark requires the standard Play configuration with pillar guidance off")
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            wrapper = SkrlVecEnvWrapper(env, ml_framework="torch")
            runner = Runner(wrapper, agent_cfg)
            runner.agent.enable_training_mode(False, apply_to_models=True)
            experiment(CoursePlay(wrapper, env, checkpoints, seconds), runner, candidates)
        finally:
            env.close()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seconds", type=float, default=240)
    parser.add_argument("--candidate", type=float, nargs=4, action="append", metavar=("YAW", "VX", "VY", "SCAN"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if args.candidate and (
        len(args.candidate) > WORLD_COUNT // (2 * SCREEN_TRIALS)
        or any(not math.isfinite(v) or v <= 0 for gains in args.candidate for v in gains)
    ):
        parser.error("Provide up to six candidates, each with four finite positive gains")
    candidates = [Gains(*gains) for gains in args.candidate or []]
    torch.set_num_threads(1)
    source = args.checkpoint.resolve(strict=True)
    output = args.output or source.parent / "yaw_variants" / "clockwise_course"
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = Checkpoints(source, output)
    try:
        launch(checkpoints, args.seconds, candidates)
    finally:
        if source_hash(source) != checkpoints.digest:
            raise RuntimeError("The original checkpoint changed")


if __name__ == "__main__":
    main()
