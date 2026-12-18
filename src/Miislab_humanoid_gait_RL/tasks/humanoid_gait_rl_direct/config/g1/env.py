# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

from isaaclab.envs import DirectRLEnv
from isaaclab.utils import index_fill_
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

from Miislab_humanoid_gait_RL.assets.race_track import MIXED_LEVELS, RaceLevel, combine_piece_meshes

from .race import RaceProgress, build_race_track, finish_vertices
from .rewards import (
    FINAL_VARIANTS, PRONE_VARIANTS, advance_turn, compute_rewards, heading_forward, level3_drill_mask, level3_fall_masks,
    level3_reset_mask, startup_failed,
)

if TYPE_CHECKING:
    from .env_cfg import HumanoidGaitRlEnvCfg


def randomize_floor_yaw(pose, rows, degrees):
    """Rotate the original upright spawn before applying the floor pose, in xyzw order."""
    half = torch.empty(rows.shape, device=pose.device).uniform_(-degrees, degrees) * (math.pi / 360)
    z, w = pose[rows, 5], pose[rows, 6]
    pose[rows, 5] = z * half.cos() + w * half.sin()
    pose[rows, 6] = w * half.cos() - z * half.sin()


def place_drill_starts(pose, joints, rows, kinds, hip_pitch, knees, ankles):
    """Place supine, prone, left/right side and seated starts relative to track yaw."""
    # The original pose is upright and includes the 4 cm road height.
    roll = ((kinds == 2).float() - (kinds == 3).float()) * (math.pi / 4)
    pitch = ((kinds == 1).float() - (kinds == 0).float()) * (math.pi / 4)
    z, w = pose[rows, 5].clone(), pose[rows, 6].clone()
    c = roll.cos() * pitch.cos()
    pose[rows, 3] = w * roll.sin() - z * pitch.sin()
    pose[rows, 4] = z * roll.sin() + w * pitch.sin()
    pose[rows, 5] = z * c
    pose[rows, 6] = w * c
    pose[rows, 2] = torch.where(kinds == 4, 0.30, 0.40)
    joints[rows[:, None], hip_pitch] = -1.5 * (kinds == 4).float()[:, None]
    joints[rows[:, None], knees] = 0.0
    joints[rows[:, None], ankles] = 0.0


PRONE_NAMES = ("ch_left", "ch_right", "ch_front")
DRILL_NAMES = ("supine", "prone", "left_side", "right_side", "seated", "squat", "forward", "backward", "curl",
               *PRONE_NAMES)
CURL = DRILL_NAMES.index("curl")
CH_LEFT, CH_RIGHT, CH_FRONT = (DRILL_NAMES.index(name) for name in PRONE_NAMES)


def sample_drill_kinds(ids, count, cfg, previous=None):
    """Keep the squat/lean split fixed across partial resets. Randomize replay and floor starts."""
    kinds = torch.randint(5, ids.shape, device=ids.device)
    if not cfg.c2_stage:
        return kinds
    if count == 1 and cfg.c2_balance_first:
        # Only called for a drill row. Normal single-world replay has no such row.
        if cfg.c_variant in PRONE_VARIANTS:
            if previous is None:
                return torch.full_like(kinds, CH_LEFT)
            return torch.where((previous >= CH_LEFT) & (previous < CH_FRONT), previous + 1, CH_LEFT)
        return torch.full_like(kinds, CURL)
    deep_share = cfg.c2_squat_fraction / cfg.c2_drill_fraction
    if count == 1:
        deep = torch.rand(ids.shape, device=ids.device) < deep_share
        floor = torch.rand(ids.shape, device=ids.device) < cfg.c2_floor_share
    elif cfg.c2_stage >= 2:
        drills = round(count * cfg.level3_drill_fraction)
        crouches = drills - round(drills * cfg.c2_floor_share)
        floor = ids < count - crouches
        if cfg.c2_balance_first:
            curls = round((drills - crouches) * cfg.c2_curl_share)
            kinds = torch.where(ids < count - drills + curls, CURL, kinds)
            if cfg.c_variant in PRONE_VARIANTS:
                # World IDs stay fixed when a single world resets ahead of the rest.
                local = ids - (count - drills + curls)
                target = min(round(drills * cfg.ch_drill_fraction), drills - crouches - curls)
                per_side = round(target * cfg.ch_side_share / 2)
                prone = torch.where(local < 2 * per_side, CH_LEFT + local.remainder(2), CH_FRONT)
                kinds = torch.where((local >= 0) & (local < target), prone, kinds)
        deep = ids >= count - round(crouches * deep_share)
    else:
        deep = ids >= count - round(count * cfg.c2_squat_fraction)
    squat = torch.where(deep, 5, torch.randint(6, 8, ids.shape, device=ids.device))
    if cfg.c2_stage == 1:
        return squat
    return torch.where(floor, kinds, squat)


def place_prone_starts(pose, joints, rows, kinds, hips, knees, ankles, torso, cfg):
    """Tuck both feet near the hips, spread the knees and twist the torso independently."""
    z, w = pose[rows, 5], pose[rows, 6]
    half = math.radians(cfg.ch_pitch_deg) / 2
    s, c = math.sin(half), math.cos(half)
    pose[rows, 3:7] = torch.stack((-z * s, w * s, z * c, w * c), dim=1)
    pose[rows, 2] = cfg.ch_height_m
    # Ordered left pitch/roll, right pitch/roll by round_hip_names.
    joints[rows[:, None], hips[::2]] = cfg.ch_hip_rad
    joints[rows, hips[1]] = cfg.ch_hip_roll_rad
    joints[rows, hips[3]] = -cfg.ch_hip_roll_rad
    joints[rows[:, None], knees] = cfg.ch_knee_rad
    joints[rows[:, None], ankles] = 0.0
    sample = torch.rand_like(z)
    side = cfg.ch_twist_min_deg + (cfg.ch_twist_max_deg - cfg.ch_twist_min_deg) * sample
    front = cfg.ch_front_deg * (2 * sample - 1)
    degrees = torch.where(kinds == CH_FRONT, front, torch.where(kinds == CH_LEFT, side, -side))
    joints[rows[:, None], torso] = torch.deg2rad(degrees)[:, None]


def place_curl_starts(pose, joints, rows, ids, origins, race, hip_pitch, knees, ankles, cfg):
    """Supine on mud beside either wall. Keep the next gate and crossing history local to this start."""
    gate = round(cfg.c2_curl_station * len(race.gates))
    normal = race.normals[gate - 1]
    side = 2 * torch.randint(2, rows.shape, device=rows.device) - 1
    offset = side * (race.track.width / 2 - cfg.c2_curl_wall_gap_m)
    xy = race.gates[gate - 1] + offset[:, None] * normal
    pose[rows, :2] = origins[ids, :2] + xy
    yaw = torch.atan2(-normal[0], normal[1]) / 2
    # Same yaw then -90 degree pitch as the ordinary supine drill.
    s, c = yaw.sin(), yaw.cos()
    pose[rows, 3:7] = torch.stack((s, -c, s, c)) * math.sqrt(0.5)
    pose[rows, 2] = cfg.c2_curl_height_m
    joints[rows[:, None], hip_pitch] = cfg.c2_curl_hip
    joints[rows[:, None], knees] = cfg.c2_curl_knee
    joints[rows[:, None], ankles] = 0.0
    race.gate[ids] = gate
    race.previous[ids] = xy


def place_squat_starts(pose, joints, rows, kinds, hip_pitch, knees, ankle_pitch, cfg):
    """G1 minimal USD zero-pose offsets in metres, with level soles and yaw preserved."""
    pitch = torch.where(kinds == 5, cfg.c2_deep_pitch,
                        torch.where(kinds == 6, cfg.c2_forward_pitch, cfg.c2_backward_pitch))
    knee = torch.where(kinds == 5, cfg.c2_deep_knee, cfg.c2_half_knee)
    shin = -cfg.c2_ankle_pitch
    thigh = shin - knee
    joints[rows[:, None], hip_pitch] = (thigh - pitch)[:, None]
    joints[rows[:, None], knees] = knee[:, None]
    joints[rows[:, None], ankle_pitch] = cfg.c2_ankle_pitch
    # Pelvis to hip, hip to knee, knee to ankle and ankle to bottom of foot.
    pose[rows, 2] = (0.1027 * pitch.cos() + 0.047964 * thigh.sin() + 0.303206 * thigh.cos()
                     - 0.047964 * math.sin(shin) + 0.296212 * math.cos(shin) + 0.051982 + cfg.c2_sole_gap_m)
    z, w = pose[rows, 5].clone(), pose[rows, 6].clone()
    s, c = (pitch / 2).sin(), (pitch / 2).cos()
    pose[rows, 3:7] = torch.stack((-z * s, w * s, z * c, w * c), dim=1)


def g1_mass_properties(robot, device):
    """Read the fixed asset once. Fold welded children into their simulated parent if needed."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from isaaclab.utils.assets import retrieve_file_path

    stage = Usd.Stage.Open(retrieve_file_path(robot.cfg.spawn.usd_path))
    cache = UsdGeom.XformCache()
    links = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    parents = {}
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(p)
            a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if a and b:
                parents[b[0].name] = a[0].name
    names = list(robot.body_names)
    mass = np.zeros(len(names))
    moment = np.zeros((len(names), 3))
    for name, link in links.items():
        props = UsdPhysics.MassAPI(link)
        m = props.GetMassAttr().Get()
        if not m or m < 1e-5:
            continue
        owner = name
        while owner not in names:
            owner = parents[owner]
        i = names.index(owner)
        transform = cache.GetLocalToWorldTransform(link) * cache.GetLocalToWorldTransform(links[owner]).GetInverse()
        moment[i] += m * np.asarray(transform.Transform(props.GetCenterOfMassAttr().Get()))
        mass[i] += m
    if not mass.sum() or not np.isfinite(moment).all():
        raise ValueError("Invalid G1 mass or centre of mass")
    offsets = moment / mass.clip(min=1e-8)[:, None]
    return (torch.as_tensor(offsets, dtype=torch.float32, device=device),
            torch.as_tensor(mass / mass.sum(), dtype=torch.float32, device=device))


class RecoveryStability:
    """C.2.2 moving stand window and first-stand follow-up, independent across worlds."""

    def __init__(self, env):
        cfg = env.cfg.rewards
        steps = math.ceil(cfg.level3_stand_seconds / env.step_dt)
        self.max_air = math.floor(cfg.c2_max_air_s / env.step_dt)
        self.min_load = math.ceil(steps * cfg.c2_min_load_fraction)
        self.history = torch.zeros(env.num_envs, steps, 5, device=env.device)
        self.milestones = torch.tensor([math.ceil(t / env.step_dt) for t in (0.5, 1.0, 2.0)], device=env.device)
        self.air = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.valid_steps = torch.zeros_like(self.air)
        self.since_stand = torch.zeros_like(self.air)
        self.dynamic = torch.zeros_like(self.air, dtype=torch.bool)
        self.unbroken = torch.zeros_like(self.dynamic)
        self.refell = torch.zeros_like(self.dynamic)
        self.fell_before_finish = torch.zeros_like(self.dynamic)
        self.earned = torch.zeros(env.num_envs, 3, dtype=torch.bool, device=env.device)

    def reset(self, ids):
        for buf in (self.history, self.air, self.valid_steps, self.since_stand, self.dynamic,
                    self.unbroken, self.refell, self.fell_before_finish, self.earned):
            buf[ids] = 0

    def log(self, env, extras, prefix, ids):
        """Use first stands with a full follow-up window as the stability denominator."""
        key = f"Metrics/{prefix}_"
        stood = env._pedals.stood[ids]
        extras[key + "dynamic_stands"] = self.dynamic[ids].sum().float()
        extras[key + "static_stands"] = (stood & ~self.dynamic[ids]).sum().float()
        for i, label in enumerate(("05s", "1s", "2s")):
            observed = self.since_stand[ids] >= self.milestones[i]
            count = observed.sum().float()
            extras[key + "observed_" + label] = count
            extras[key + "stable_" + label] = self.earned[ids, i].sum().float() / count.clamp_min(1)
        extras[key + "refell_2s"] = (self.refell[ids] & observed).sum().float() / count.clamp_min(1)

    def log_race(self, env, extras, ids):
        """Include early numerical terminations as DNFs, without sampling their corrupt state."""
        finished = env._finished[ids]
        fell = self.fell_before_finish[ids]
        after = (finished & fell).sum()
        extras["Metrics/race_episodes"] = finished.new_tensor(len(ids), dtype=torch.float32)
        extras["Metrics/race_finished"] = finished.sum().float()
        # Match the race denominator even when gait resets are logged in the same batch.
        extras["Metrics/race_finish_seconds_sum"] = env._finish_seconds[ids][finished].sum()
        extras["Metrics/race_finish_rate"] = finished.float().mean()
        extras["Metrics/race_fell"] = fell.sum().float()
        extras["Metrics/race_finished_after_fall"] = after.float()
        extras["Metrics/race_finish_rate_after_fall"] = after.float() / fell.sum().clamp_min(1)
        print(f"[C.2] step={env.common_step_counter} race_finished={int(finished.sum())}/{len(ids)} "
              f"finished_after_fall={int(after)}/{int(fell.sum())}", flush=True)

    def update(self, cfg, xy, direction, loaded, upright, recovering, stood, down, static):
        self.air = torch.where(loaded, 0, self.air + 1)
        controlled = upright & (self.air <= self.max_air)
        self.valid_steps = torch.where(controlled & recovering, self.valid_steps + 1, 0)
        # Use a rolling window so old forward motion cannot qualify a later stationary bounce.
        self.history = self.history.roll(-1, dims=1)
        self.history[:, -1, :2] = xy
        self.history[:, -1, 2:4] = direction
        self.history[:, -1, 4] = loaded
        origin = self.history[:, 0]
        progress = ((xy - origin[:, :2]) * origin[:, 2:4]).sum(1)
        moving = ((self.valid_steps >= self.history.shape[1]) & loaded
                  & (self.history[:, :, 4].sum(1) >= self.min_load))
        # Allow short corrective steps without requiring a forward lunge to qualify.
        if cfg.c2_balance_first:
            moving &= ~static & (progress >= -cfg.c2_dynamic_progress_m)
        else:
            moving &= progress >= cfg.c2_dynamic_progress_m
        ready = static | moving
        first = ready & ~stood
        self.dynamic |= first & moving
        # Only the first stand starts a two-second clock. A stumble breaks continuous
        # stability credit, while a true fall can still be penalized up to the deadline.
        self.since_stand += stood.long()
        self.unbroken = first | (self.unbroken & controlled & ~down)
        events = (self.since_stand[:, None] == self.milestones) & self.unbroken[:, None]
        self.earned |= events
        refall = stood & down & ~self.refell & (self.since_stand <= self.milestones[-1])
        self.refell |= refall
        return ready, events, refall


class RecoveryHeading:
    """Remember whether the robot faced the route before each first lift, independently of stand detection."""

    def __init__(self, env):
        cfg = env.cfg.rewards
        self.required = math.ceil(cfg.cd_align_s / env.step_dt)
        self.threshold = math.cos(math.radians(cfg.cd_tolerance_deg))
        self.steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.low_seen = torch.zeros_like(self.steps, dtype=torch.bool)
        self.lifted = torch.zeros_like(self.low_seen)
        self.prepared = torch.zeros_like(self.low_seen)

    def reset(self, ids):
        for buf in (self.steps, self.low_seen, self.lifted, self.prepared):
            buf[ids] = 0

    def update(self, env, recovering, height, stand_event, ready):
        # Twist about world Z remains defined when a supine robot's forward axis points straight up.
        # Ignore the singular upside-down pose and a degenerate navigation vector.
        _, target = env.race.navigation_target(env._position())
        _, _, z, w = env._robot.data.root_quat_w.torch.unbind(1)
        forward = torch.stack((w.square() - z.square(), 2 * w * z), dim=1)
        valid = ((w.square() + z.square()) > 0.05) & (target.norm(dim=1) > 1e-5)
        cosine = torch.nn.functional.cosine_similarity(forward, target, dim=1).clamp(-1, 1)
        aligned = valid & (cosine >= self.threshold)
        low = recovering & (height < env.cfg.rewards.c2_hold_height)
        self.low_seen = (self.low_seen | low) & recovering
        self.lifted &= recovering
        self.prepared &= recovering
        self.lift = self.low_seen & ~self.lifted & ~low
        self.prepared |= self.lift & (self.steps >= self.required) & aligned
        self.lifted |= self.lift
        self.steps = torch.where(low & aligned, self.steps + 1, 0)
        self.error = (1 - cosine) * 0.5 * low * valid
        self.unaligned_lift = self.lift & ~self.prepared
        self.aligned_stand = stand_event & self.prepared & aligned
        self.stand_error_deg = torch.rad2deg(cosine.acos()) * stand_event
        # Another fall may start on the very next step.
        self.low_seen &= ~ready
        self.lifted &= ~ready
        self.prepared &= ~ready


class PillarContacts:
    """Estimate pillar strikes from local collider positions and the same links' contact forces."""

    def __init__(self, env):
        cfg = env.cfg.rewards
        self.zone = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.hit = torch.zeros_like(self.zone)
        self.boxes = env.race.pillar_boxes
        if self.boxes is None:
            return
        self.cooldown = torch.zeros(env.num_envs, self.boxes.shape[1], dtype=torch.long, device=env.device)
        self.release = math.ceil(cfg.d7_release_s / env.step_dt)
        self.bodies = [*env._feet_body_ids, *env._torso_body_ids]
        self.sensors = [*env._feet_sensor_ids, *env._torso_sensor_ids]
        # G1 minimal USD collision mesh centres in the ankle and torso link frames.
        self.centres = self.boxes.new_tensor([[0.035, 0, -0.025], [0.035, 0, -0.025], [-0.006, 0, 0.165]])
        self.radii = self.boxes.new_tensor([cfg.d7_foot_radius_m, cfg.d7_foot_radius_m, cfg.d7_torso_radius_m])

    def reset(self, ids):
        self.zone[ids] = False
        self.hit[ids] = False
        if self.boxes is not None:
            self.cooldown[ids] = 0

    def update(self, env, running):
        if self.boxes is None:
            return
        cfg = env.cfg.rewards
        lower, upper = self.boxes
        xy = env._position()[:, None, :]
        delta = torch.maximum(lower[:, :2] - xy, xy - upper[:, :2]).clamp_min(0)
        self.zone = (delta.square().sum(-1) <= cfg.d7_zone_m**2).any(1)

        data = env._robot.data
        pos = data.body_pos_w.torch[:, self.bodies, :3] - env._terrain.env_origins[:, None, :3]
        rotation = data.body_quat_w.torch[:, self.bodies]
        centre = pos + quat_apply(rotation, self.centres.expand_as(pos).contiguous())
        gap = torch.maximum(lower - centre[:, :, None, :], centre[:, :, None, :] - upper).clamp_min(0)
        near = gap.square().sum(-1) <= self.radii[None, :, None].square()
        history = env._contact_sensor.data.net_normal_forces_w_history.torch
        lateral = history[:, :, self.sensors, :2].square().sum(-1).amax(1) >= cfg.d7_min_force_n**2
        touch = (near & lateral[:, :, None]).any(1)
        # Deduplicate feet/torso and sensor history. A different pillar can still register immediately.
        onset = (touch & (self.cooldown == 0)).any(1)
        self.hit = onset & running & ~env._drill & ~env._finished
        self.cooldown = torch.where(touch, self.release, (self.cooldown - 1).clamp_min(0))


class StepWidth:
    """Compare successive ankle landings, retaining the last support through flight."""

    def __init__(self, env):
        self.xy = torch.zeros(env.num_envs, 2, 2, device=env.device)
        self.contact = torch.zeros(env.num_envs, 2, dtype=torch.bool, device=env.device)
        self.last = torch.zeros_like(self.contact)
        self.event = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.width = torch.zeros(env.num_envs, device=env.device)

    def reset(self, ids):
        self.xy[ids] = 0
        self.contact[ids] = False
        self.last[ids] = False
        self.event[ids] = False
        self.width[ids] = 0

    def update(self, env, forces, gait):
        data = env._robot.data
        walking = ((env._commands[:, 0] > 0.1) & (gait > 0) & ~env._fallen & ~env._failed & ~env._finished)
        loaded = (forces[..., 2] > env.cfg.rewards.c2_support_n) & walking[:, None]
        landed = loaded & ~self.contact
        self.contact = loaded
        # Initial stance seeds the history. Count subsequent double landings only once.
        self.event = (landed & self.last.flip(1)).any(1)
        self.last = torch.where(landed.any(1, keepdim=True), landed, self.last) & walking[:, None]
        self.xy = torch.where(landed[..., None], data.body_pos_w.torch[:, env._feet_body_ids, :2], self.xy)
        delta = self.xy[:, 0] - self.xy[:, 1]
        yaw = data.heading_w.torch
        self.width = delta[:, 1] * yaw.cos() - delta[:, 0] * yaw.sin()


class RiseTimes:
    """Collect individual fall-to-stand intervals before the finish, including repeat falls."""

    def __init__(self, env):
        # Every completed stand consumes at least one full stability window.
        window = math.ceil(env.cfg.rewards.level3_stand_seconds / env.step_dt)
        slots = env.max_episode_length // window + 1
        self.steps = torch.zeros(env.num_envs, slots, dtype=torch.long, device=env.device)
        self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, ids):
        self.steps[ids] = 0
        self.count[ids] = 0

    def record(self, age, ready):
        done = ready & (age > 0)
        self.steps.scatter_(1, self.count[:, None], (age * done)[:, None])
        self.count += done.long()

    def log(self, env, extras, ids, age):
        # Only called for natural race episodes that reached the time limit.
        steps = self.steps[ids]
        completed = steps[steps > 0].float() * env.step_dt
        pending = age[ids].float() * env.step_dt
        observed = torch.cat((completed, pending[pending > 0]))
        stats = {
            "rise_count": completed.new_tensor(completed.numel()),
            "unfinished": (pending > 0).sum().float(),
            "timeout_over_10s": (pending > 10).sum().float(),
        }
        if completed.numel():
            stats["rise_mean_s"] = completed.mean()
            stats["rise_p90_s"], stats["rise_p95_s"] = torch.quantile(completed, completed.new_tensor([0.90, 0.95]))
        if observed.numel():
            for limit in (5, 10):
                stats[f"over_{limit}s_rate"] = (observed > limit).float().mean()
        variant = env.cfg.rewards.c_variant
        for key, value in stats.items():
            extras[f"Metrics/{variant}_{key}"] = value
        if env.num_envs == 1:
            times = [round(t, 2) for t in completed.tolist()]
            label = variant.upper() if variant.startswith("d") else f"C.{variant[-1]}"
            print(f"[{label}] rises_s={times} unfinished_s={float(pending[0]):.2f}")


class PedalState:
    """Per-world history for ankle winding and one-shot recovery milestones."""

    def __init__(self, env):
        cfg = env.cfg.rewards
        if min(cfg.pedal_x_m, cfg.pedal_z_m, cfg.pedal_hz) <= 0:
            raise ValueError("Pedal radii and frequency must be positive")
        self.previous = torch.zeros(env.num_envs, 2, 2, device=env.device)
        self.winding = torch.zeros_like(self.previous[..., 0])
        self.paid_quarters = torch.zeros_like(self.winding, dtype=torch.long)
        self.turn_counts = torch.zeros_like(self.paid_quarters)
        self.rate = torch.zeros_like(self.winding)
        self.last_push = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.down = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.stood = torch.zeros_like(self.down)
        self.resumed = torch.zeros_like(self.down)
        self.pushed = torch.zeros_like(self.down)
        self.fallen_start = torch.zeros_like(self.down)
        self.launched = torch.zeros_like(self.down)
        self.landed = torch.zeros_like(self.down)
        self.push_height = torch.zeros_like(self.winding[:, 0])
        self.window = torch.zeros_like(self.push_height)
        self.walking = torch.zeros_like(self.down)
        self.hold = torch.zeros_like(self.down, dtype=torch.long)
        self.start_x = torch.zeros_like(self.down, dtype=torch.float32)
        self.peak = torch.zeros_like(self.start_x)
        self.recovery_trial = torch.zeros_like(self.down)
        self.stand_xy = torch.zeros_like(self.winding)
        self.stand_direction = torch.zeros_like(self.winding)
        self.recovery_age = torch.zeros_like(self.hold)
        self.best_up = torch.zeros_like(self.peak)
        self.best_foot = torch.zeros_like(self.peak)
        self.paid = torch.zeros(env.num_envs, 3, dtype=torch.bool, device=env.device)
        self.thresholds = self.peak.new_tensor([0.35, 0.45, 0.55])
        self.support_steps = torch.zeros_like(self.hold)
        self.best_hold = torch.zeros_like(self.hold)
        self.low_hold = torch.zeros_like(self.hold)
        self.balance_paid = torch.zeros_like(self.peak)
        self.gait_scale = torch.ones_like(self.peak)
        self.pause_steps = torch.zeros_like(self.hold)
        self.recovering = torch.zeros_like(self.down)
        self.previous_height = torch.zeros_like(self.peak)
        self.high_steps = torch.zeros_like(self.peak)
        self.high_errors = torch.zeros(env.num_envs, 4, device=env.device)
        self.stability = None
        self.heading = None
        self.step_width = None
        self.cf_age = None
        self.rise_times = None
        self.settled_pose = None
        self.pillars = None
        if env.track.level in MIXED_LEVELS and cfg.c2_stage >= 2:
            self.stability = RecoveryStability(env)
            if cfg.c_variant == "cd":
                self.heading = RecoveryHeading(env)
            elif cfg.c_variant == "ce":
                self.step_width = StepWidth(env)
            elif cfg.c_variant in ("cf", "cg", *PRONE_VARIANTS, *FINAL_VARIANTS):
                self.cf_age = torch.zeros_like(self.hold)
                self.cf_active = torch.zeros_like(self.recovering)
                self.cf_grace_steps = math.ceil(cfg.cf_grace_s / env.step_dt)
                if cfg.c_variant != "cf":
                    self.rise_times = RiseTimes(env)
                if cfg.c_variant in PRONE_VARIANTS:
                    self.settled_pose = torch.zeros(env.num_envs, 4, device=env.device)
                if cfg.c_variant == "d7":
                    self.pillars = PillarContacts(env)

    def reset(self, ids):
        for buffer in (self.previous, self.winding, self.paid_quarters, self.turn_counts, self.rate,
                       self.last_push, self.down, self.stood, self.resumed,
                       self.pushed, self.launched, self.landed, self.push_height, self.window,
                       self.walking, self.hold, self.start_x, self.peak,
                       self.recovery_trial, self.stand_xy, self.stand_direction,
                       self.recovery_age, self.best_up, self.best_foot, self.paid,
                       self.support_steps, self.best_hold, self.low_hold, self.balance_paid,
                       self.recovering, self.previous_height, self.high_steps, self.high_errors, self.pause_steps):
            buffer[ids] = 0
        self.gait_scale[ids] = 1
        if self.stability is not None:
            self.stability.reset(ids)
        if self.heading is not None:
            self.heading.reset(ids)
        if self.step_width is not None:
            self.step_width.reset(ids)
        if self.cf_age is not None:
            self.cf_age[ids] = 0
            self.cf_active[ids] = False
        if self.rise_times is not None:
            self.rise_times.reset(ids)
        if self.settled_pose is not None:
            self.settled_pose[ids] = 0
        if self.pillars is not None:
            self.pillars.reset(ids)

    def update_balance(self, env, support, height, up, vz, active):
        """Reward transfer to planted feet, then a controlled hold. No policy input changes."""
        cfg = env.cfg.rewards
        data = env._robot.data
        pos = data.body_pos_w.torch
        offsets, weights = env._mass_properties
        com = ((pos + quat_apply(data.body_quat_w.torch, offsets.expand_as(pos).contiguous()))
               * weights[None, :, None]).sum(1)
        # Project onto the segment between loaded ankles, or the only loaded ankle.
        feet = pos[:, env._feet_body_ids, :2]
        a = torch.where(support[:, :1], feet[:, 0], feet[:, 1])
        b = torch.where(support[:, 1:], feet[:, 1], feet[:, 0])
        ab = b - a
        ac = com[:, :2] - a
        t = ((ac * ab).sum(1) / ab.square().sum(1).clamp_min(1e-8)).clamp(0, 1)
        error = (ac - t[:, None] * ab).norm(dim=1)
        speed = data.root_lin_vel_w.torch[:, :2].norm(dim=1)
        tilt_rate = data.root_ang_vel_b.torch[:, :2].square().sum(1)
        supported = active & (self.support_steps >= math.ceil(cfg.c2_support_s / env.step_dt))
        balancing = supported & (height >= cfg.c2_balance_height) & (up >= 0.5)
        damp = balancing
        if cfg.c2_balance_first:
            # Credit brief loaded steps. Keep momentum free while rolling on the floor.
            elevated = active & (height >= cfg.c2_hold_height) & (up >= cfg.c2_dynamic_up)
            balancing = balancing | (elevated & (self.support_steps > 0))
            damp = balancing | elevated
            self.rush = (speed - cfg.c2_balance_speed).clamp(0, 1).square() * elevated
        quality = 1 / (1 + (error / cfg.c2_balance_radius_m).square() + (speed / cfg.c2_balance_speed).square())
        remaining = (cfg.c2_balance_budget_s - self.balance_paid).clamp_min(0)
        self.balance = torch.minimum(quality * balancing, remaining / env.step_dt)
        self.balance_paid += self.balance * env.step_dt
        self.damping = tilt_rate.clamp(max=cfg.c2_damping_cap**2) * damp
        # Sample only while trying to stabilize above 55 cm. A trial with no such frames is not a zero error.
        high = active & (height >= cfg.c2_hold_height)
        self.high_steps += high
        errors = torch.stack((~supported, error * supported, speed, tilt_rate.sqrt()), dim=1)
        self.high_errors += high[:, None] * errors
        steady = (balancing & (height >= cfg.c2_hold_height) & (up >= 0.85) & (vz.abs() < 0.5)
                  & (error <= cfg.c2_balance_radius_m) & (speed <= cfg.c2_balance_speed))
        limit = math.ceil(cfg.level3_stand_seconds / env.step_dt)
        self.low_hold = torch.where(steady, (self.low_hold + 1).clamp_max(limit), 0)
        self.hold_gain = (self.low_hold - self.best_hold).clamp_min(0).float()
        self.best_hold = torch.maximum(self.low_hold, self.best_hold)

    def update_level3_recovery(self, env, support, relative):
        """Pay milestones once per episode for a non-terminal fall or an explicit squat drill."""
        cfg = env.cfg.rewards
        data = env._robot.data
        height = env._pelvis_clearance
        up = -data.projected_gravity_b.torch[:, 2]
        vz = data.root_lin_vel_w.torch[:, 2]
        self.down = env._fallen & ~env._failed
        loaded = support.any(1)
        self.recovery_trial |= self.down
        if cfg.c2_stage:
            # Half squats may start above the ordinary fall threshold.
            self.recovery_trial |= env._drill
            self.recovering |= self.down | (env._drill & ~self.stood)
            forces = env._contact_sensor.data.net_normal_forces_w_history.torch[:, 0]
            support = forces[:, env._feet_sensor_ids, 2] > cfg.c2_support_n
            torso_free = forces[:, env._torso_sensor_ids].norm(dim=-1).amax(1) < cfg.c2_support_n
            loaded = support.any(1) & torso_free
            self.support_steps = torch.where(loaded, self.support_steps + 1, 0)
        self.recovery_age += self.recovery_trial.long()
        settle = max(1, math.ceil(cfg.recovery_settle_s / env.step_dt))
        baseline = self.recovery_age == settle
        if self.settled_pose is not None:
            # Check whether the commanded reset survived impact and the first policy actions.
            twist = data.joint_pos.torch[:, env._torso_joint_ids[0]]
            hips = data.body_pos_w.torch[:, env._hip_pitch_body_ids, :3]
            gap = (data.body_pos_w.torch[:, env._feet_body_ids, :3] - hips).norm(dim=-1)
            pose = torch.stack((torch.rad2deg(twist), data.projected_gravity_b.torch[:, 0], gap[:, 0], gap[:, 1]), dim=1)
            self.settled_pose = torch.where(baseline[:, None], pose, self.settled_pose)
        active = (self.recovery_age > settle) & ~self.stood
        if cfg.c2_stage:
            balancing = active
            if cfg.c2_balance_first:
                balancing = (self.recovery_age > settle) & (self.recovering | (self.pause_steps > 0))
            self.update_balance(env, support, height, up, vz, balancing)
        # Anchor progress after the initial impact. Repeating a motion cannot repay it.
        foot = ((1 - relative[..., :2].norm(dim=-1) / 0.6).clamp(0, 1) * support).mean(1)
        self.best_up = torch.where(baseline, up, self.best_up)
        self.best_foot = torch.where(baseline, foot, self.best_foot)
        self.up_gain = (up - self.best_up).clamp_min(0.0) * active
        self.foot_gain = (foot - self.best_foot).clamp_min(0.0) * active
        self.best_up += self.up_gain
        self.best_foot += self.foot_gain
        self.peak = torch.where(baseline | (active & ~self.pushed & (height < self.peak)), height, self.peak)
        pushing = active & loaded & (vz > 0.1) & (height > self.peak)
        if cfg.c2_stage:
            pushing &= (self.support_steps >= math.ceil(cfg.c2_support_s / env.step_dt)) & (height > self.previous_height)
            self.previous_height.copy_(height)
        self.push_event = pushing & ~self.pushed
        self.pushed |= self.push_event
        gain = (height.clamp(max=0.72) - self.peak).clamp_min(0.0) * active * self.pushed * loaded
        self.push_gain = gain * pushing
        reached = height[:, None] >= self.thresholds
        self.crossed = reached & ~self.paid & (self.peak[:, None] < self.thresholds)
        self.crossed &= ((gain > 0) & (up >= 0.5))[:, None]
        self.paid |= self.crossed
        self.peak += gain
        self.lift = gain / env.step_dt

        xy = data.root_pos_w.torch[:, :2]
        direction = env.race.tangents[env.race.gate]
        min_height = cfg.c2_stand_height if cfg.c2_stage >= 2 else 0.60
        high = (self.recovery_age > settle) & (height >= min_height)
        stable = high & (up >= 0.85) & loaded & (vz.abs() < 0.5)
        self.hold = torch.where(stable, self.hold + 1, 0)
        ready = self.hold >= math.ceil(cfg.level3_stand_seconds / env.step_dt)
        resume_ok = stable
        if self.stability is not None:
            self.stability.fell_before_finish |= self.down & ~env._finished
            upright = high & (up >= cfg.c2_dynamic_up) & torso_free & ~self.down
            ready, self.stability_events, self.refall_event = self.stability.update(
                cfg, xy, direction, loaded, upright, self.recovering, self.stood, self.down, ready
            )
            resume_ok = upright & loaded
        self.stand_event = ready & ~self.stood
        if self.heading is not None:
            self.heading.update(env, self.recovering, height, self.stand_event, ready)
        self.stood |= ready
        start = ready & ~self.walking
        if cfg.c2_stage:
            # A second fall suspends gait again, without repaying one-shot bonuses.
            ramp = (self.gait_scale + env.step_dt / cfg.c2_ramp_s).clamp_max(1)
            self.gait_scale = torch.where(self.recovering, 0.0, ramp)
            if cfg.c2_balance_first:
                paused = self.pause_steps > 0
                self.gait_scale.masked_fill_(paused, 0)
                self.pause_steps = torch.where(self.recovering & ready, math.ceil(cfg.c2_pause_s / env.step_dt),
                                               (self.pause_steps - 1).clamp_min(0))
                self.pause_steps.masked_fill_(self.down, 0)
                # Account for rounding when accumulating 50 float32 increments of 0.02.
                resume_ok &= self.gait_scale >= 1 - 1e-6
                # Count only ground covered after the balance interval.
                start |= paused & (self.pause_steps == 0) & ~self.down
            self.recovering &= ~ready
        if self.cf_age is not None:
            # A squat drill alone does not start the clock. Continue through partial rises,
            # then clear it at each stand, including subsequent recoveries in one episode.
            recovering_fall = self.recovering & (self.down | (self.cf_age > 0)) & ~env._failed & ~env._finished
            if self.rise_times is not None:
                self.rise_times.record(self.cf_age, ready & ~env._failed & ~env._finished)
            self.cf_age = torch.where(recovering_fall, self.cf_age + 1, 0)
            self.cf_active = self.cf_age > self.cf_grace_steps
        # Re-anchor after another fall so sliding while down cannot earn progress.
        self.stand_xy = torch.where(start[:, None], xy, self.stand_xy)
        self.stand_direction = torch.where(start[:, None], direction, self.stand_direction)
        self.walking = (self.walking | ready) & ~self.down
        distance = ((xy - self.stand_xy) * self.stand_direction).sum(1)
        self.resume_event = self.walking & ~self.resumed & resume_ok & (distance >= cfg.level3_resume_m)
        self.resumed |= self.resume_event

    def sample_starts(self, ids, root_pose, origins, fraction):
        # LEVEL2 starts along +X. Randomize only the supine subset.
        fallen = torch.rand_like(root_pose[:, 2]) < fraction
        self.fallen_start[ids] = fallen
        pitch = torch.empty_like(root_pose[:, 2]).uniform_(-1.57, -1.45)
        root_pose[fallen, 2] = origins[ids, 2][fallen] + 0.36
        root_pose[fallen, 3:7] = 0.0
        root_pose[fallen, 4] = (pitch[fallen] * 0.5).sin()
        root_pose[fallen, 6] = (pitch[fallen] * 0.5).cos()

    def update(self, env):
        cfg = env.cfg.rewards
        data = env._robot.data
        root = data.root_pos_w.torch[:, :3]
        relative = data.body_pos_w.torch[:, env._feet_body_ids, :3] - root[:, None, :]
        quat = data.root_quat_w.torch[:, None, :].expand(-1, 2, -1).contiguous()
        local = quat_apply_inverse(quat, relative)
        x = local[..., 0] / cfg.pedal_x_m
        z = (local[..., 2] - cfg.pedal_center_z_m) / cfg.pedal_z_m
        point = torch.stack((x, z), dim=-1)
        self.radius = point.norm(dim=-1)
        self.unit = point / self.radius.clamp_min(1e-6).unsqueeze(-1)
        # +X right, +Z up. Clockwise means backward travel at the bottom.
        cross = self.previous[..., 1] * x - self.previous[..., 0] * z
        angle = torch.atan2(cross, (self.previous * point).sum(-1))
        good = (self.radius > 0.2) & (self.radius < 2.5)
        valid = good & (self.previous.square().sum(-1) > 0.0) & (angle.abs() < torch.pi / 2)
        self.delta = angle * valid
        self.winding, self.turn = advance_turn(self.winding, self.delta, valid)
        if cfg.pedal_b2:
            # A reversal or invalid sample can erase winding, but cannot repay a milestone.
            quarter = (self.winding / (torch.pi / 2)).long().clamp_max(3)
            self.milestone = torch.where(quarter > self.paid_quarters, quarter, 0)
            self.paid_quarters = torch.where(self.turn, 0, torch.maximum(self.paid_quarters, quarter))
            paired_before = self.turn_counts.amin(1)
            self.turn_counts += self.turn.long()
            self.paired = self.turn_counts.amin(1) > paired_before
            # Smooth signed rates across the stance and swing portions of each stride.
            self.rate.lerp_(self.delta / (2.0 * torch.pi * env.step_dt), min(env.step_dt * cfg.pedal_hz, 1.0))
        self.previous.copy_(self.unit * good.unsqueeze(-1))

        forces = env._contact_sensor.data.net_normal_forces_w_history.torch[:, 0, env._feet_sensor_ids]
        support = forces.norm(dim=-1) > 10.0
        relative_vel = data.root_lin_vel_w.torch[:, None, :2] - data.body_lin_vel_w.torch[:, env._feet_body_ids, :2]
        vx = relative_vel[..., 0]
        if env.track.level in MIXED_LEVELS:
            vx = heading_forward(relative_vel, data.heading_w.torch[:, None])
        drive = vx.clamp(0.0, 1.0) * support * (self.delta > 0) * (z < 0)
        self.push = drive.amax(1)
        if cfg.pedal_b2:
            # Only count a handoff during single support. No repeated bonus for one foot.
            side = (drive[:, 0] > 0.1).long() - (drive[:, 1] > 0.1).long()
            side = side * (support.sum(1) == 1)
            self.push_switch = (side * self.last_push) == -1
            self.last_push = torch.where(side != 0, side, self.last_push)
            self.push = drive.mean(1)
        self.lift = torch.zeros_like(self.peak)
        self.stand_event = torch.zeros_like(self.down)
        self.resume_event = torch.zeros_like(self.down)
        if env.track.level in MIXED_LEVELS:
            if self.pillars is not None:
                # Use pre-impact gait so the strike that caused a fall is still counted.
                self.pillars.update(env, self.gait_scale > 0)
            self.update_level3_recovery(env, support, relative)
            if self.step_width is not None:
                self.step_width.update(env, forces, self.gait_scale)
            return
        if not cfg.recovery_training:
            return

        height = root[:, 2] - env._terrain.env_origins[:, 2] - 0.04
        up = -data.projected_gravity_b.torch[:, 2]
        self.down = (height < 0.60) | (up < 0.85)
        # Only supine starts can earn recovery milestones. Ignore the initial drop.
        loaded = support.any(1)
        vz = data.root_lin_vel_w.torch[:, 2]
        eligible = self.fallen_start & (env.episode_length_buf * env.step_dt > 0.3)
        pushing = eligible & loaded & self.down & (vz > 0.1)
        self.pushed |= pushing
        # Keep the start of each impulse, including any following flight.
        start = pushing & (self.window <= 0)
        self.push_height = torch.where(start, height, self.push_height)
        self.window = torch.where(start, 0.6, (self.window - env.step_dt).clamp_min(0.0))
        impulse = eligible & (self.window > 0)
        gain = (height.clamp(max=0.72) - self.peak).clamp_min(0.0)
        self.lift = gain * impulse / env.step_dt
        self.peak = torch.where(eligible, torch.maximum(self.peak, height.clamp(max=0.72)), height)
        self.launch_event = impulse & ~self.launched & (height - self.push_height >= 0.16)
        self.launched |= self.launch_event
        # Penalize rapid descent and tilt during the landing, including before contact.
        landing = self.launched & ~self.landed
        self.impact = landing * (height > 0.35) * ((-vz - 0.5).clamp(0, 3).square() + (0.85 - up).clamp_min(0))
        stable = self.launched & ~self.down & loaded & (vz.abs() < 0.5)
        self.hold = torch.where(stable, self.hold + 1, 0)
        self.land_event = landing & (self.hold >= math.ceil(0.2 / env.step_dt))
        self.landed |= self.land_event
        ready = self.hold >= math.ceil(2.0 / env.step_dt)
        self.stand_event = ready & ~self.stood
        self.start_x = torch.where(ready & ~self.walking, root[:, 0], self.start_x)
        self.walking = (self.walking | ready) & ~self.down
        self.stood |= ready
        self.resume_event = self.walking & ~self.resumed & loaded & (root[:, 0] - self.start_x >= 1.0)
        self.resumed |= self.resume_event


def variant_metrics(sums, ids):
    """Normalize by observed zone frames or recovery events, not by total episode length."""
    result = {}
    if "d7_hits" in sums:
        hits = sums["d7_hits"][ids]
        reached = (sums["d7_zone"][ids] > 0) | (hits > 0)
        if reached.any():
            result["d7_hit_rate"] = (hits[reached] > 0).float().mean()
            result["d7_hits_per_run"] = hits[reached].mean()
    for count, numerators in (
        ("d10_straight", (("d10_straight_mps", "d10_forward"),)),
        ("d7_zone", (("d7_zone_mps", "d7_forward"),)),
        ("cc_zone", (("cc_zone_mps", "cc_forward"), ("cc_risk_fraction", "cc_risk"))),
        ("cd_lift", (("cd_prepared_rate", "cd_prepared"),)),
        ("cd_stand", (("cd_stand_error_deg", "cd_error"),)),
        ("ce_steps", (("ce_width_m", "ce_width"), ("ce_narrow_rate", "ce_narrow"),
                      ("ce_cross_rate", "ce_cross"), ("ce_wide_rate", "ce_wide"))),
        ("cf_frames", (("cf_backward_mps", "cf_backward_speed"), ("cf_reverse_fraction", "cf_reverse"))),
    ):
        if count in sums:
            n = sums[count][ids].sum()
            if n > 0:
                for key, numerator in numerators:
                    result[key] = sums[numerator][ids].sum() / n
    return result


def check_finite_batch(name, batch, level=RaceLevel.LEVEL3):
    """Never submit invalid actions to physics or invalid observations to PPO."""
    if not torch.isfinite(batch).all():
        indices = (~torch.isfinite(batch)).nonzero()[:8].tolist()
        raise FloatingPointError(f"Non-finite {level} {name}: [env, component]={indices}")


def describe_pre_physics(env, ids):
    """Decode the last control inputs only on failure, without mixing in the preceding episode."""
    history = getattr(env, "_control_history", None)
    if not history:
        return ""
    names = env._robot.joint_names
    frames = torch.stack(tuple(history), dim=1)[ids].cpu()
    width = env._actions.shape[1]
    traces = []
    for row, steps in zip(frames, env.episode_length_buf[ids].tolist(), strict=True):
        trace = []
        for frame in row[-max(1, int(steps)):]:
            action, velocity, linear, angular = frame.split((width, width, 3, 3))
            i = int(action.abs().argmax())
            j = int(velocity.abs().argmax())
            trace.append(f"a={names[i]}/{float(action[i]):.3f} dq={names[j]}/{float(velocity[j]):.3f} "
                         f"root_mps={float(linear.norm()):.3f} root_rad_s={float(angular.norm()):.3f}")
        traces.append(trace)
    return f" pre_physics_oldest_first={traces}"


def level3_invalid_steps(env, reward):
    """Inspect the result of the physics step before it becomes the next policy input."""
    invalid = ~torch.isfinite(reward)
    cfg = env.cfg.rewards
    if cfg.c2_stage >= 2:
        data = env._robot.data
        speed = data.root_lin_vel_w.torch.norm(dim=1)
        spin = data.root_ang_vel_w.torch.norm(dim=1)
        invalid |= ~(torch.isfinite(speed) & torch.isfinite(spin) & torch.isfinite(data.joint_vel.torch).all(dim=1))
        invalid |= (speed > cfg.c2_abort_root_mps) & (spin > cfg.c2_abort_root_rad_s)
    return invalid


def invalid_batch_limit(count, cfg):
    """Allow isolated failures but stop a simultaneous burst, including in small batches."""
    if not 0 < cfg.level3_abort_invalid_fraction <= 1:
        raise ValueError("level3_abort_invalid_fraction must be in (0, 1]")
    return max(2, math.ceil(count * cfg.level3_abort_invalid_fraction))


def handle_invalid_reward(env, reward, weighted, metrics, invalid_mask=None):
    """Validate the whole batch before scheduling any per-world recovery resets."""
    if invalid_mask is None:
        invalid_mask = level3_invalid_steps(env, reward)
    ids = invalid_mask.nonzero().flatten()
    if not ids.numel():
        return ids
    # Limit the diagnostic trace only. Check and reset every affected world.
    sample = ids[:8]
    data = env._robot.data
    terms = [key for key, value in weighted.items() if not torch.isfinite(value[ids]).all()]
    starts = [DRILL_NAMES[k] if k >= 0 else "standing" for k in env._drill_kind[sample].tolist()]
    nonfinite = not torch.isfinite(reward[ids]).all()
    reason = f"Non-finite {env.track.level} reward" if nonfinite else f"Unstable {env.track.level} motion"
    msg = (
        f"{reason}: step={env.common_step_counter} envs={sample.tolist()} invalid_count={ids.numel()} "
        f"episode_steps={env.episode_length_buf[sample].tolist()} starts={starts} "
        f"terms={terms or (['sum'] if nonfinite else [])} clearance={env._pelvis_clearance[sample].tolist()} "
        f"root_vel={data.root_lin_vel_w.torch[sample, :3].tolist()} "
        f"root_rad_s={data.root_ang_vel_w.torch[sample].norm(dim=1).tolist()} "
        f"max_joint_vel={data.joint_vel.torch[sample].abs().amax(1).tolist()} "
        f"max_joint_acc={data.joint_acc.torch[sample].abs().amax(1).tolist()} "
        f"max_action={env._actions[sample].abs().amax(1).tolist()}"
        f"{describe_pre_physics(env, sample)}"
    )
    if env.num_envs == 1:
        raise FloatingPointError(f"{msg} stop=single_world")
    if ids.numel() >= env._invalid_batch_limit:
        raise FloatingPointError(f"{msg} stop=simultaneous limit={env._invalid_batch_limit}")
    drill = env._drill[ids]
    eligible = drill
    if env.cfg.rewards.c2_stage >= 2:
        eligible = drill | ~env._reset_on_fall[ids]
    if not eligible.all():
        raise FloatingPointError(f"{msg} stop=protected_world protected={ids[~eligible].tolist()}")
    previous = env._last_invalid_step[ids]
    repeated = env.common_step_counter - previous <= env._drill_steps
    if repeated.any():
        raise FloatingPointError(f"{msg} stop=repeat repeated={ids[repeated].tolist()} "
                                 f"previous_steps={previous[repeated].tolist()} window={env._drill_steps}")
    penalty = env.cfg.rewards.termination * env.step_dt
    if not math.isfinite(penalty):
        raise FloatingPointError(msg)
    drills = int(drill.sum())
    recoveries = ids.numel() - drills
    group = "mixed" if drills and recoveries else ("drill" if drills else "recovery")
    print(f"[{env.track.level}] isolated {group} reset: {msg} drills={drills} recoveries={recoveries}", flush=True)
    env._last_invalid_step[ids] = env.common_step_counter
    env._invalid_reset_count += drills
    env._invalid_recovery_count += recoveries
    # _get_dones has already run. All three buffers must agree at the reset boundary.
    env.reset_terminated[ids] = True
    env.reset_time_outs[ids] = False
    env.reset_buf[ids] = True
    env._failed[ids] = True
    env._finished[ids] = False
    env._finish_seconds[ids] = 0
    for value in weighted.values():
        value[ids] = 0
    weighted["termination"][ids] = penalty
    reward[ids] = penalty
    # Some metrics alias the robot's state. Never write into those views.
    for name, value in metrics.items():
        metrics[name] = value.index_fill(0, ids, 0)
    return ids


class HumanoidGaitRlEnv(DirectRLEnv):
    """Unitree G1 learning to follow commands on the race courses."""

    cfg: HumanoidGaitRlEnvCfg

    def __init__(self, cfg: HumanoidGaitRlEnvCfg, render_mode: str | None = None, **kwargs):
        self.track = build_race_track(cfg)
        if self.track.level == RaceLevel.LEVEL3:
            boundary = "solid walls" if cfg.level3_solid_walls else "original fences"
            print(f"[LEVEL3] boundary={boundary} width={self.track.width:.2f} m")
        cfg.configure_race(self.track)
        super().__init__(cfg, render_mode, **kwargs)

        self._robot, self._contact_sensor, self._height_scanner, self._terrain = [
            self.scene[name] for name in ("robot", "contact_forces", "height_scanner", "terrain")
        ]

        # actions
        self._actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)

        # commands: [lin_vel_x, lin_vel_y, ang_vel_z]; ang_vel_z is derived from the heading error every step
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        self.race = RaceProgress(self.track, self.num_envs, self.device, cfg.forward_speed)
        self._failed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._finished = self._failed.clone()
        if self.track.level in MIXED_LEVELS:
            self._fallen = self._failed.clone()
            self._finish_seconds = self._commands.new_zeros(self.num_envs)
            self._replay_times: list[float] = []
            self._reset_on_fall = level3_reset_mask(self.num_envs, self.device, cfg.rewards)
            if self.track.level == RaceLevel.LEVEL4:
                print(f"[LEVEL4] stage3.3_huang width={self.track.width:.2f} m cruise={cfg.forward_speed:.2f} m/s "
                      f"fall_resets={int(self._reset_on_fall.sum())}/{self.num_envs} timeout={cfg.episode_length_s}s")
            self._drill = level3_drill_mask(self.num_envs, self.device, cfg.rewards)
            self._drill_steps = math.ceil(cfg.rewards.level3_drill_seconds / self.step_dt)
            self._drill_kind = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
            # Retain per-world history across episode resets, including early terminations.
            self._last_invalid_step = torch.full_like(self._drill_kind, -self._drill_steps - 1)
            self._invalid_batch_limit = invalid_batch_limit(self.num_envs, cfg.rewards)
            print(f"[{self.track.level}] invalid_window={self._drill_steps} simultaneous_limit={self._invalid_batch_limit} "
                  f"num_envs={self.num_envs} balance_first={cfg.rewards.c2_balance_first}")
            self._invalid_reset_count = 0
            self._invalid_recovery_count = 0
            self._control_history = deque(maxlen=4)
            self._peak_speed = torch.zeros_like(self._finish_seconds)
            self._down_rays = self._commands.new_zeros((self.num_envs, 1, 3))
            self._down_rays[..., 2] = -1.0
        if self.track.level == RaceLevel.LEVEL1:
            self._finish_bodies, self._finish_vertices = finish_vertices(self._robot, self.device)
            self._max_lateral = torch.zeros(self.num_envs, device=self.device)
            self._previous_finish_xy = torch.zeros(self.num_envs, len(self._finish_bodies), 2, device=self.device)
        vertices, faces = combine_piece_meshes([p for p in self.track.pieces if p.collision])
        self._track_mesh = convert_to_warp_mesh(vertices, faces, self.device)
        # joint groups used by the rewards
        self._leg_torque_joint_ids, _ = self._robot.find_joints([".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"])
        self._leg_acc_joint_ids, _ = self._robot.find_joints([".*_hip_.*", ".*_knee_joint"])
        self._ankle_joint_ids, _ = self._robot.find_joints([".*_ankle_pitch_joint", ".*_ankle_roll_joint"])
        self._hip_joint_ids, _ = self._robot.find_joints([".*_hip_yaw_joint", ".*_hip_roll_joint"])
        round_hip_names = ("left_hip_pitch_joint", "left_hip_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint")
        round_hip_ids, matched_names = self._robot.find_joints(list(round_hip_names))
        hip_id_by_name = dict(zip(matched_names, round_hip_ids, strict=True))
        self._round_hip_joint_ids = [hip_id_by_name[name] for name in round_hip_names]
        self._knees, _ = self._robot.find_joints([".*_knee_joint"])
        if self.track.level in MIXED_LEVELS and cfg.rewards.c2_stage:
            self._ankle_pitch_ids, _ = self._robot.find_joints([".*_ankle_pitch_joint"])
            self._mass_properties = g1_mass_properties(self._robot, self.device)
            weights = dict(cfg.rewards.c2_weights)
            if cfg.rewards.c2_stage >= 2:
                weights.update(cfg.rewards.c2_stability_weights)
            if cfg.rewards.c2_balance_first:
                weights.update(cfg.rewards.c2_balance_weights, recovery_rush=cfg.rewards.recovery_rush)
                print(f"[C.2.2] balance_first pause={cfg.rewards.c2_pause_s}s ramp={cfg.rewards.c2_ramp_s}s")
            if cfg.rewards.c_variant == "cc":
                print(f"[C.c] pillar braking target={cfg.rewards.cc_target_mps} m/s")
            if cfg.rewards.c_variant == "d7":
                self._torso_body_ids, _ = self._robot.find_bodies("torso_link")
                print(f"[D7] pillar target={cfg.rewards.d7_target_mps} m/s hit={cfg.rewards.d7_pillar_hit}")
            if cfg.rewards.c_variant == "d8":
                print(f"[D8] clearance={cfg.rewards.d8_clearance_m} m free={cfg.rewards.d8_free_mps} m/s "
                      f"closing={cfg.rewards.d8_pillar_closing}")
            if cfg.rewards.c_variant == "d9":
                print(f"[D9] recovery={cfg.rewards.d9_start_s}..{cfg.rewards.d9_full_s} s "
                      f"extra={cfg.rewards.d9_long_recovery}/s")
            if cfg.rewards.c_variant == "d10":
                print(f"[D10] cruise={cfg.rewards.d10_cruise_mps} m/s clearance={cfg.rewards.d10_clearance_m} m "
                      f"yaw={cfg.rewards.d10_max_yaw_rate} rad/s")
            if cfg.rewards.c_variant == "cd":
                print(f"[C.d] pre-lift alignment tolerance={cfg.rewards.cd_tolerance_deg} deg")
            if cfg.rewards.c_variant == "ce":
                print(f"[C.e] step width={cfg.rewards.ce_min_width_m}..{cfg.rewards.ce_max_width_m} m "
                      f"weight={cfg.rewards.ce_step_width}")
            if cfg.rewards.c_variant == "cf":
                print(f"[C.f] backward tolerance={cfg.rewards.cf_tolerance_mps} m/s "
                      f"weight={cfg.rewards.cf_backward}")
            if cfg.rewards.c_variant == "cg":
                print(f"[C.g] height={cfg.rewards.cg_start_height}..{cfg.rewards.c2_stand_height} m "
                      f"up={cfg.rewards.cg_start_up}..{cfg.rewards.c2_dynamic_up} weight={cfg.rewards.cg_backward}")
            print(f"[C.2.{cfg.rewards.c2_stage}] drills={int(self._drill.sum())} weights={weights}")
        self._arm_joint_ids, _ = self._robot.find_joints(
            [
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_pitch_joint",
                ".*_elbow_roll_joint",
            ]
        )
        self._finger_joint_ids, _ = self._robot.find_joints([".*_(zero|one|two|three|four|five|six)_joint"])
        self._torso_joint_ids, _ = self._robot.find_joints(["torso_joint"])

        # bodies: contact sensor indices and the matching articulation body indices, feet ordered [left, right]
        self._feet_sensor_ids, _ = self._contact_sensor.find_sensors(".*_ankle_roll_link")
        self._torso_sensor_ids, _ = self._contact_sensor.find_sensors("torso_link")
        self._feet_body_ids, foot_names = self._robot.find_bodies(".*_ankle_roll_link")
        if cfg.rewards.c_variant in PRONE_VARIANTS:
            ids, names = self._robot.find_bodies(".*_hip_pitch_link")
            hip_ids = dict(zip(names, ids, strict=True))
            self._hip_pitch_body_ids = [hip_ids[name.replace("ankle_roll", "hip_pitch")] for name in foot_names]

        if cfg.rewards.pedal_b2 and (not cfg.rewards.bicycle_training or self.track.level == RaceLevel.LEVEL2):
            raise ValueError("B2 requires LEVEL1, LEVEL3 or LEVEL4 and bicycle_training")
        if cfg.rewards.recovery_training and (not cfg.rewards.bicycle_training or self.track.level != RaceLevel.LEVEL2):
            raise ValueError("Recovery practice requires LEVEL2 and bicycle_training")
        if not 0.0 <= cfg.rewards.fallen_fraction <= 1.0:
            raise ValueError("fallen_fraction must be between 0 and 1")
        self._pedals = PedalState(self) if cfg.rewards.bicycle_training else None

        # logging: per-episode sum of each reward term, created the first time a term is seen
        self._episode_sums: dict[str, torch.Tensor] = {}
        self._hip_metric_sums: dict[str, torch.Tensor] = {}
        # per-episode velocity tracking error, summed over steps and averaged at reset
        self._error_vel_xy_sum = torch.zeros(self.num_envs, device=self.device)
        self._error_vel_yaw_sum = torch.zeros(self.num_envs, device=self.device)

    def _position(self):
        return self._robot.data.root_pos_w.torch[:, :2] - self._terrain.env_origins[:, :2]

    def _update_commands(self):
        self._commands[:] = self.race.commands(self._position(), self._robot.data.heading_w.torch)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if self.track.level in MIXED_LEVELS:
            check_finite_batch("actions", actions, self.track.level)
            cfg = self.cfg.rewards
            if cfg.c2_stage == 3 and self.num_envs > 1:
                interval = math.ceil(cfg.c2_push_interval_s / self.step_dt)
                due = (self.episode_length_buf > 0) & (self.episode_length_buf % interval == 0)
                eligible = ~self._reset_on_fall & ~self._drill & ~self._finished & (self._pedals.gait_scale >= 1)
                ids = (due & eligible).nonzero().flatten()
                if ids.numel():
                    data = self._robot.data
                    velocity = torch.cat((data.root_lin_vel_w.torch[ids], data.root_ang_vel_w.torch[ids]), dim=1)
                    angle = torch.rand(len(ids), device=self.device) * math.tau
                    speed = torch.empty_like(angle).uniform_(cfg.c2_push_min_mps, cfg.c2_push_max_mps)
                    velocity[:, :2] += speed[:, None] * torch.stack((angle.cos(), angle.sin()), dim=1)
                    self._robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
        self._actions = actions.clone()
        self._processed_actions = self.cfg.action_scale * self._actions + self._robot.data.default_joint_pos.torch
        if self.track.level in MIXED_LEVELS:
            # Snapshot simulator views before stepping. Keep on device until a failure needs inspection.
            data = self._robot.data
            self._control_history.append(torch.cat((
                self._actions.detach(), data.joint_vel.torch, data.root_lin_vel_w.torch, data.root_ang_vel_w.torch,
            ), dim=1))

    def _apply_action(self) -> None:
        self._robot.set_joint_position_target_index(target=self._processed_actions)

    def _get_observations(self) -> dict:
        self._previous_actions = self._actions.clone()
        data = self._robot.data
        self._update_commands()
        # Preserve the mounted scanner's yaw-aligned ray grid. Intersect the local lane
        # in addition to the global ground, excluding G1 and other cloned worlds.
        ground = self._height_scanner.data.ray_hits_w.torch[..., 2]
        rays = self._height_scanner.ray_starts_w.torch - self._terrain.env_origins[:, None, :]
        hits = raycast_mesh(rays, self._height_scanner.ray_directions_w.torch, self._track_mesh)[0][..., 2]
        surface = torch.maximum(ground, torch.where(hits.isfinite(), hits + self._terrain.env_origins[:, 2:3], ground))
        height_scan = (self._height_scanner.data.pos_w.torch[:, 2:3] - surface - 0.5).clip(-1.0, 1.0)
        if self.cfg.log_height_scan and self.num_envs == 1:
            step = int(self.episode_length_buf[0].item())
            if step % 5 == 0:
                self._log_height_scan(step, rays, surface - ground, height_scan)
        obs = torch.cat(
            (
                data.root_com_lin_vel_b.torch,  # 3
                data.root_com_ang_vel_b.torch,  # 3
                data.projected_gravity_b.torch,  # 3
                self._commands,  # 3
                data.joint_pos.torch - data.default_joint_pos.torch,  # 37
                data.joint_vel.torch - data.default_joint_vel.torch,  # 37
                self._actions,  # 37
                height_scan,  # 187
            ),
            dim=-1,
        )
        if self.track.level in MIXED_LEVELS:
            check_finite_batch("observations", obs, self.track.level)
        return {"policy": obs}

    def _log_height_scan(self, step, rays, surface_rise, height_scan):
        """Report the forward scan corridor for a single replay environment."""
        position = self._position()[0]
        offsets = rays[0, :, :2] - position
        yaw = self._robot.data.heading_w.torch[0]
        forward = offsets[:, 0] * yaw.cos() + offsets[:, 1] * yaw.sin()
        lateral = -offsets[:, 0] * yaw.sin() + offsets[:, 1] * yaw.cos()
        ahead = (forward > 0) & (lateral.abs() <= 0.25)
        if not ahead.any():
            return
        ahead_rise = surface_rise[0, ahead]
        peak_idx = ahead_rise.argmax()
        peak_rise = float(ahead_rise[peak_idx])
        peak_range = float(forward[ahead][peak_idx])
        ahead_reach = float(forward[ahead].max())
        seen_min = float(height_scan[0, ahead].min())
        seen_max = float(height_scan[0, ahead].max())
        print(
            f"height_scan step={step} x={position[0]:.2f} y={position[1]:.2f} "
            f"ahead_rise={peak_rise:.2f}m peak_range={peak_range:.2f}m "
            f"ahead_reach={ahead_reach:.2f}m policy_range=[{seen_min:.2f},{seen_max:.2f}]"
        )

    def _get_rewards(self) -> torch.Tensor:
        reward = torch.zeros(self.num_envs, device=self.device)
        if self._pedals is not None:
            self._pedals.update(self)
        metrics = {}
        terms = compute_rewards(self, self.cfg.rewards, metrics)
        if self.cfg.rewards.pedal_b2:
            metrics["arm_deviation_rad"] = terms["joint_deviation_arms"]
        for name, value in terms.items():
            weight = getattr(self.cfg.rewards, name, None)
            if weight is None:
                raise KeyError(f"Reward term '{name}' has no weight: add `{name} = ...` to RewardsCfg in rewards.py")
            terms[name] = value * weight * self.step_dt
            reward += terms[name]

        rejected = None
        if self.track.level in MIXED_LEVELS:
            invalid = level3_invalid_steps(self, reward)
            if invalid.any():
                rejected = handle_invalid_reward(self, reward, terms, metrics, invalid)
            self._peak_speed[:] = torch.maximum(self._peak_speed, metrics["valid_forward_mps"])

        for name, value in terms.items():
            if name not in self._episode_sums:
                self._episode_sums[name] = torch.zeros(self.num_envs, device=self.device)
            self._episode_sums[name] += value

        for name, value in metrics.items():
            if name not in self._hip_metric_sums:
                self._hip_metric_sums[name] = torch.zeros_like(value)
            self._hip_metric_sums[name] += value

        # tracking errors for logging only, they do not enter the reward
        data = self._robot.data
        vel_yaw = quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch[:, :3])
        self._error_vel_xy_sum += torch.linalg.norm(self._commands[:, :2] - vel_yaw[:, :2], dim=1)
        self._error_vel_yaw_sum += torch.abs(self._commands[:, 2] - data.root_ang_vel_w.torch[:, 2])
        if rejected is not None:
            self._error_vel_xy_sum[rejected] = 0
            self._error_vel_yaw_sum[rejected] = 0
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length
        if self.track.level in MIXED_LEVELS:
            # Sample the local surface under the pelvis without changing policy observations.
            time_out |= self._drill & (self.episode_length_buf >= self._drill_steps)
            data = self._robot.data
            root = data.root_pos_w.torch[:, :3] - self._terrain.env_origins
            hit_z = raycast_mesh(root[:, None, :], self._down_rays, self._track_mesh)[0][:, 0, 2]
            ground = torch.where(hit_z.isfinite(), hit_z.clamp_min(0.0), 0.0)
            self._pelvis_clearance = root[:, 2] - ground
            self._fallen[:], self._failed[:] = level3_fall_masks(
                self._pelvis_clearance, -data.projected_gravity_b.torch[:, 2], self._reset_on_fall
            )
            first = self.race.update(self._position()) & ~self._fallen & ~self._finished
            # A curled drill starts partway through the course and cannot complete a lap.
            first &= self._drill_kind != CURL
            self._finish_seconds[:] = torch.where(first, self.episode_length_buf * self.step_dt, self._finish_seconds)
            self._finished |= first
            if self.num_envs == 1 and first.item():
                print(f"{self.track.level} first_finish_s={self._finish_seconds[0].item():.2f} peak_mps={self._peak_speed[0].item():.6f}")
            return self._failed.clone(), time_out & ~self._failed
        if self.track.level == RaceLevel.LEVEL1:
            data = self._robot.data
            points = (
                quat_apply(
                    data.body_quat_w.torch[:, self._finish_bodies], self._finish_vertices.expand(self.num_envs, -1, -1)
                )
                + data.body_pos_w.torch[:, self._finish_bodies]
            )
            points = points - self._terrain.env_origins[:, None, :]
            self._max_lateral.copy_(torch.maximum(self._max_lateral, self._position()[:, 1].abs()))
            previous = self._previous_finish_xy
            dx = points[..., 0] - previous[..., 0]
            alpha = ((self.track.length - previous[..., 0]) / dx.clamp_min(1e-8)).clamp(0.0, 1.0)
            crossing_y = previous[..., 1] + alpha * (points[..., 1] - previous[..., 1])
            crossed = (
                (previous[..., 0] < self.track.length)
                & (points[..., 0] >= self.track.length)
                & (crossing_y.abs() <= self.track.width / 2)
            ).any(1)
            previous.copy_(points[..., :2])
            torso = self._contact_sensor.data.net_normal_forces_w_history.torch[:, :, self._torso_sensor_ids]
            fence = self.scene["fence_contact"].data.normal_force_matrix_w_history.torch
            self._failed[:] = (torso.norm(dim=-1).flatten(1).amax(1) > self.cfg.torso_contact_threshold) | (
                fence.norm(dim=-1).flatten(1).amax(1) > 0
            )
            self._failed |= data.projected_gravity_b.torch[:, 2] > -0.5
            self._finished[:] = crossed & ~self._failed
        else:
            self._finished[:] = self.race.update(self._position())
            if self.cfg.rewards.recovery_training or not self.cfg.rewards.startup_training:
                return self._finished.clone(), time_out & ~self._finished
            data = self._robot.data
            height = data.root_pos_w.torch[:, 2] - self._terrain.env_origins[:, 2]
            self._failed[:] = startup_failed(height, -data.projected_gravity_b.torch[:, 2])
            self._finished &= ~self._failed
        terminated = self._failed | self._finished
        return terminated, time_out & ~terminated

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = wp.to_torch(self._robot._ALL_INDICES)
        # Save the actual episode length before clearing its buffers.
        episode_steps = self.episode_length_buf[env_ids].float().clamp_min(1.0)
        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        index_fill_(self._actions, env_ids, 0.0)
        index_fill_(self._previous_actions, env_ids, 0.0)

        # Start centered on the stripe and facing the first straight.
        root_pose = self._robot.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] += self._terrain.env_origins[env_ids]
        root_pose[:, 2] += 0.04
        root_pose[:, 3:7] = self.race.spawn_quat
        if self.cfg.rewards.recovery_training:
            # Save the previous cohort before assigning the next spawn.
            was_fallen = self._pedals.fallen_start[env_ids].clone()
            self._pedals.sample_starts(env_ids, root_pose, self._terrain.env_origins, self.cfg.rewards.fallen_fraction)
        root_vel = self._robot.data.default_root_vel.torch[env_ids].clone()
        # joints: default pose at rest
        joint_pos = self._robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        self.race.reset(env_ids)
        if self.track.level in MIXED_LEVELS:
            rows = self._drill[env_ids].nonzero().flatten()
            cfg = self.cfg.rewards
            kinds = sample_drill_kinds(env_ids[rows], self.num_envs, cfg, self._drill_kind[env_ids[rows]])
            if cfg.c2_stage >= 2 and self.common_step_counter == 0:
                print(f"[{self.track.level}] curl_envs={env_ids[rows[kinds == CURL]].tolist()}")
                if cfg.c_variant in PRONE_VARIANTS:
                    counts = [int((kinds == k).sum()) for k in (CH_LEFT, CH_RIGHT, CH_FRONT)]
                    print(f"[D6 drills] prone left/right/front={counts}")
            floor = kinds < 5
            if cfg.c_variant == "cd":
                randomize_floor_yaw(root_pose, rows[floor], cfg.cd_drill_yaw_deg)
            place_drill_starts(root_pose, joint_pos, rows[floor], kinds[floor], self._round_hip_joint_ids[::2],
                               self._knees, self._ankle_joint_ids)
            if cfg.c_variant in PRONE_VARIANTS:
                prone = kinds >= CH_LEFT
                place_prone_starts(root_pose, joint_pos, rows[prone], kinds[prone], self._round_hip_joint_ids,
                                   self._knees, self._ankle_joint_ids, self._torso_joint_ids, cfg)
            if cfg.c2_balance_first:
                curled = rows[kinds == CURL]
                place_curl_starts(root_pose, joint_pos, curled, env_ids[curled], self._terrain.env_origins,
                                  self.race, self._round_hip_joint_ids[::2], self._knees, self._ankle_joint_ids, cfg)
            if cfg.c2_stage:
                squat = ~floor & (kinds < CURL)
                place_squat_starts(root_pose, joint_pos, rows[squat], kinds[squat], self._round_hip_joint_ids[::2],
                                   self._knees, self._ankle_pitch_ids, cfg)
            root_pose[rows, 2] += self._terrain.env_origins[env_ids[rows], 2] + 0.04
        self._robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self._robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
        self._robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        if self.track.level == RaceLevel.LEVEL1:
            self._previous_finish_xy[env_ids] = 0.0

        # logging
        extras = dict()
        if self.track.level == RaceLevel.LEVEL1:
            deviation = self._max_lateral[env_ids]
            straight = self._finished[env_ids] & (deviation <= 0.5)
            extras["Metrics/max_lateral_m"] = deviation.mean()
            extras["Metrics/straight_finish_rate"] = straight.float().mean()
            if self.num_envs == 1 and episode_steps.numel() and episode_steps[0] > 1:
                print(f"sprint finished={bool(self._finished[0])} max_lateral_m={float(deviation[0]):.3f}")
            self._max_lateral[env_ids] = 0.0
        if self._pedals is not None:
            if self.cfg.rewards.recovery_training:
                count = was_fallen.sum()
                extras["Metrics/recovery_trials"] = count.float()
                summary = []
                for name in ("pushed", "launched", "landed", "stood", "resumed"):
                    success = getattr(self._pedals, name)[env_ids] & was_fallen
                    rate = success.sum().float() / count.clamp_min(1)
                    extras["Metrics/recovery_" + name] = rate
                    if self.num_envs == 1:
                        summary.append(f"{name}={float(rate):.0f}")
                if self.num_envs == 1 and count.item():
                    print("recovery " + " ".join(summary))
            if self.track.level in MIXED_LEVELS:
                # Keep short drills separate from natural falls and ordinary gait resets.
                cohorts = [
                    ("recovery", ~self._reset_on_fall[env_ids] & ~self._drill[env_ids]
                     & ((episode_steps >= self.max_episode_length) | self._failed[env_ids])),
                    ("drill", self._drill[env_ids] & ~self._failed[env_ids] & (episode_steps >= self._drill_steps)),
                ]
                if cfg.c2_stage:
                    previous = self._drill_kind[env_ids]
                    complete = cohorts[1][1]
                    cohorts.extend([("squat", complete & (previous == 5)),
                                    ("lean", complete & ((previous == 6) | (previous == 7)))])
                    if cfg.c2_balance_first:
                        cohorts.append(("curl", complete & (previous == CURL)))
                    if cfg.c2_stage >= 2:
                        cohorts.append(("floor", complete & (previous < 5)))
                    if cfg.c_variant in PRONE_VARIANTS:
                        cohorts.extend((name, complete & (previous == kind))
                                       for kind, name in enumerate(PRONE_NAMES, start=CH_LEFT))
                for prefix, cohort in cohorts:
                    if not cohort.any():
                        continue
                    ids = env_ids[cohort]
                    if prefix in PRONE_NAMES:
                        settled = self._pedals.settled_pose[ids]
                        twist, facing_down = settled[:, :2].mean(0).unbind()
                        extras[f"Metrics/{prefix}_twist_deg"] = twist
                        extras[f"Metrics/{prefix}_facing_down"] = facing_down
                        extras[f"Metrics/{prefix}_max_ankle_hip_m"] = settled[:, 2:].amax(1).mean()
                    if self._pedals.stability is not None:
                        if prefix == "recovery":
                            self._pedals.stability.log_race(self, extras, ids)
                            ids = ids[~self._failed[ids]]
                            if not ids.numel():
                                continue
                            if self._pedals.rise_times is not None:
                                self._pedals.rise_times.log(self, extras, ids, self._pedals.cf_age)
                        self._pedals.stability.log(self, extras, prefix, ids)
                    trials = self._pedals.recovery_trial[ids].sum()
                    extras[f"Metrics/{prefix}_trials"] = trials.float()
                    for name in ("pushed", "stood", "resumed"):
                        count = getattr(self._pedals, name)[ids].sum()
                        extras[f"Metrics/{prefix}_{name}"] = count.float() / trials.clamp_min(1)
                    for i, cm in enumerate((35, 45, 55)):
                        count = self._pedals.paid[ids, i].sum()
                        extras[f"Metrics/{prefix}_height_{cm}"] = count.float() / trials.clamp_min(1)
                    down_steps = self._hip_metric_sums["fallen_fraction"][ids]
                    extras[f"Metrics/{prefix}_down_seconds"] = down_steps.mean() * self.step_dt
                    if cfg.c2_stage:
                        for ms in (100, 250):
                            held = self._pedals.best_hold[ids] >= math.ceil(ms / 1000 / self.step_dt)
                            extras[f"Metrics/{prefix}_hold_{ms}ms"] = held.sum().float() / trials.clamp_min(1)
                        duration = self._hip_metric_sums["recovering_fraction"][ids].sum() * self.step_dt
                        extras[f"Metrics/{prefix}_recovering_seconds"] = duration / trials.clamp_min(1)
                        frames = self._pedals.high_steps[ids].sum()
                        extras[f"Metrics/{prefix}_high_frames"] = frames
                        totals = self._pedals.high_errors[ids].sum(0)
                        unsupported, offset, speed, tilt = totals.unbind()
                        for key, value in (("unsupported", unsupported), ("speed_mps", speed), ("tilt_rad_s", tilt)):
                            extras[f"Metrics/{prefix}_high_{key}"] = value / frames.clamp_min(1)
                        extras[f"Metrics/{prefix}_high_offset_m"] = offset / (frames - unsupported).clamp_min(1)
                if cfg.c2_stage and self.num_envs == 1 and episode_steps[0] > 1:
                    kind = int(previous[0])
                    stability = self._pedals.stability
                    followup = ""
                    if stability is not None:
                        followup = (f" dynamic={int(stability.dynamic[0])} stable_2s={int(stability.earned[0, 2])}"
                                    f" refell_2s={int(stability.refell[0])}")
                        if kind >= CURL and self._pedals.stood[0]:
                            first_stand_s = (episode_steps[0] - stability.since_stand[0]) * self.step_dt
                            followup += f" first_stand_s={float(first_stand_s):.2f}"
                        if kind >= CH_LEFT:
                            twist, facing_down, gap0, gap1 = self._pedals.settled_pose[0].tolist()
                            followup += f" twist_deg={twist:.1f} facing_down={facing_down:.2f}"
                            followup += f" ankle_hip_m=[{gap0:.3f},{gap1:.3f}]"
                    print(f"[C.2] start={DRILL_NAMES[kind] if kind >= 0 else 'standing'} "
                          f"trial={int(self._pedals.recovery_trial[0])} stood={int(self._pedals.stood[0])} "
                          f"resumed={int(self._pedals.resumed[0])}{followup}")
            self._pedals.reset(env_ids)
        if self.track.level in MIXED_LEVELS and self.cfg.rewards.c_variant != "base":
            for group, mask in (("", ~self._drill[env_ids]), ("drill_", self._drill[env_ids])):
                for key, value in variant_metrics(self._hip_metric_sums, env_ids[mask]).items():
                    extras[f"Metrics/{group}{key}"] = value
                    if self.num_envs == 1:
                        print(f"{group}{key}={float(value):.3f}")
        for name, total in self._hip_metric_sums.items():
            if name.startswith(("cc_", "cd_", "ce_", "cf_", "d7_", "d10_")):
                index_fill_(total, env_ids, 0.0)
                continue
            rate = (total[env_ids] / episode_steps).mean()
            extras["Metrics/" + name] = rate
            if self.num_envs == 1 and env_ids.numel():
                print(f"{name}={float(rate):.3f}")
            index_fill_(total, env_ids, 0.0)
        for key in self._episode_sums:
            extras["Episode_Reward/" + key] = torch.mean(self._episode_sums[key][env_ids]) / self.max_episode_length_s
            index_fill_(self._episode_sums[key], env_ids, 0.0)
        extras["Episode_Termination/failed"] = self._failed[env_ids].sum()
        extras["Episode_Termination/finished"] = self._finished[env_ids].sum()
        self._failed[env_ids] = False
        if self.track.level in MIXED_LEVELS:
            self._drill_kind[env_ids[rows]] = kinds
            extras["Metrics/invalid_drill_resets_total"] = self._finish_seconds.new_tensor(self._invalid_reset_count)
            if cfg.c2_stage >= 2:
                extras["Metrics/invalid_recovery_resets_total"] = self._finish_seconds.new_tensor(
                    self._invalid_recovery_count
                )
            times = self._finish_seconds[env_ids]
            if self.num_envs == 1 and times.numel() and episode_steps[0] > 1 and not self._drill[0]:
                self._replay_times.append(times.item())
                print(f"{self.track.level} trial={len(self._replay_times)} finish_s={times.item():.2f} (0 = DNF)")
                if len(self._replay_times) == 20:
                    valid = [t for t in self._replay_times if t > 0]
                    mean = sum(valid) / len(valid) if valid else math.nan
                    best = min(valid, default=math.nan)
                    print(
                        f"{self.track.level} finished={len(valid)}/20 mean_s={mean:.2f} best_s={best:.2f} "
                        f"under40={sum(t < 40 for t in valid)}/20 under30={sum(t < 30 for t in valid)}/20"
                    )
                    self._replay_times.clear()
            completed = times[times > 0]
            if completed.numel():
                extras["Metrics/first_finish_s"] = completed.mean()
                extras["Metrics/lap_speed_mps"] = (self.track.length / completed).mean()
            self._finish_seconds[env_ids] = 0
            self._peak_speed[env_ids] = 0
            self._fallen[env_ids] = False
        self._finished[env_ids] = False
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids])
        extras["Metrics/error_vel_xy"] = torch.mean(self._error_vel_xy_sum[env_ids] / episode_steps)
        extras["Metrics/error_vel_yaw"] = torch.mean(self._error_vel_yaw_sum[env_ids] / episode_steps)
        index_fill_(self._error_vel_xy_sum, env_ids, 0.0)
        index_fill_(self._error_vel_yaw_sum, env_ids, 0.0)
        self.extras["log"] = extras
