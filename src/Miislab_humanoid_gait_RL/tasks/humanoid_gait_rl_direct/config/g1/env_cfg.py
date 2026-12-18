# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

from pathlib import Path

import yaml

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab_newton.physics import (
    KaminoPADMMSolverCfg,
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

from isaaclab_assets import G1_MINIMAL_CFG

from Miislab_humanoid_gait_RL.assets import MIISLAB_HUMANOID_GAIT_RL_ASSETS_DIR
from Miislab_humanoid_gait_RL.assets.race_track import MIXED_LEVELS, RaceLevel, RaceTrack

from .rewards import C1Training, RewardsCfg, configure_c2


@configclass
class HumanoidGaitRlPhysicsCfg(PresetCfg):
    """Physics presets, matching Isaac Lab's G1 rough-terrain locomotion task."""

    isaacsim_physx: PhysxCfg = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    ovphysx: OvPhysxCfg = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=300,
            nconmax=300,
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        num_substeps=2,
        debug_mode=False,
        default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0),
    )
    newton_kamino: NewtonCfg = NewtonCfg(solver_cfg=KaminoPADMMSolverCfg(max_contacts_per_world=64))
    default: NewtonCfg = newton_mjwarp


@configclass
class HumanoidGaitRlSceneCfg(InteractiveSceneCfg):
    """Race circuit with a Unitree G1, a height scanner and contact sensors."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="usd",
        usd_path=str(MIISLAB_HUMANOID_GAIT_RL_ASSETS_DIR / "race_ground.usda"),
        collision_group=-1,
        debug_vis=False,
    )
    race_track: AssetBaseCfg | None = None
    fence_contact: ContactSensorCfg | None = None
    robot: ArticulationCfg = replace(G1_MINIMAL_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    # 17 x 11 = 187 rays cast down from 20 m above the torso.
    # ``global_world_only`` keeps Newton rays from hitting the robot itself; other backends ignore it.
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0),
    )


@configclass
class HumanoidGaitRlEnvCfg(DirectRLEnvCfg):
    """Unitree G1 sprint and circuit training settings."""

    # env
    decimation = 4
    episode_length_s = 10.0
    # - spaces definition (fixed contract: do not change)
    action_space = 37
    observation_space = 310
    state_space = 0

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=decimation,
        physics=HumanoidGaitRlPhysicsCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )

    # scene
    scene: HumanoidGaitRlSceneCfg = HumanoidGaitRlSceneCfg(num_envs=64, env_spacing=2.5, replicate_physics=True)

    # action: joint position target = default + action_scale * action
    action_scale = 0.5

    race_level: RaceLevel = RaceLevel.LEVEL1
    track_width = 2.5
    level3_solid_walls = True  # LEVEL3 兩側實牆。False 可用相同 checkpoint 回放原始柵欄。
    sprint_length = 10.0
    oval_length = 50.0
    # Zero selects a speed derived from the configured length and time budget.
    forward_speed = 0.0
    torso_contact_threshold = 1.0
    log_height_scan = False
    rewards: RewardsCfg = RewardsCfg()

    def configure_race(self, track: RaceTrack):
        """Apply the final CLI overrides before the scene is constructed."""
        self.episode_length_s = 140.0 if track.level in MIXED_LEVELS else track.timeout
        if track.level == RaceLevel.LEVEL4:
            self.track_width = track.width
            self.forward_speed = C1Training.forward_speed
            self.rewards.level3_reset_on_fall = False
            # The LEVEL3 gait cohort also resets on falls, even with the global switch off.
            self.rewards.level3_gait_fraction = 0.0
        if track.level in MIXED_LEVELS:
            configure_c2(self.rewards)
            self.rewards.pedal_b2 = self.rewards.level3_pedal_b2
        self.scene.env_spacing = track.spacing
        self.scene.terrain.env_spacing = track.spacing
        self.scene.race_track = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/RaceTrack", spawn=sim_utils.UsdFileCfg(usd_path=track.usd_path())
        )
        physics = self.sim.physics
        if isinstance(physics, HumanoidGaitRlPhysicsCfg):
            physics = physics.default
        if not isinstance(physics, NewtonCfg) or not isinstance(physics.solver_cfg, MJWarpSolverCfg):
            raise ValueError("The race tasks use Newton MJWarp")
        self.sim.physics = replace(
            physics,
            class_type=None,
            collision_cfg=None,
            solver_cfg=replace(physics.solver_cfg, use_mujoco_contacts=True),
        )
        if track.level == RaceLevel.LEVEL1:
            self.scene.fence_contact = ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/.*",
                filter_shape_prim_expr=["{ENV_REGEX_NS}/RaceTrack/Fence_.*"],
                history_length=1,
            )


def c1_env_cfg() -> HumanoidGaitRlEnvCfg:
    """C.1 defaults are applied before Isaac Lab processes CLI overrides."""
    cfg = HumanoidGaitRlEnvCfg()
    cfg.race_level = RaceLevel.LEVEL3
    cfg.forward_speed = C1Training.forward_speed
    cfg.scene.num_envs = C1Training.num_envs
    cfg.seed = C1Training.seed
    return cfg


def c1_skrl_cfg() -> dict:
    """Reuse the original G1 network and PPO settings, changing only C.1 run parameters."""
    path = Path(__file__).parent / "agents" / "skrl_ppo_cfg.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["seed"] = C1Training.seed
    agent = cfg["agent"]
    agent["learning_rate"] = C1Training.learning_rate
    agent["experiment"]["checkpoint_interval"] = C1Training.checkpoint_interval
    agent["experiment"]["write_interval"] = C1Training.write_interval
    cfg["trainer"]["timesteps"] = C1Training.iterations * agent["rollouts"]
    return cfg
