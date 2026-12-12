# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import numpy as np
from newton import ShapeFlags

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.cloner.cloner_strategies import sequential
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers.visualizer_cfg import VisualizerCfg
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
from Miislab_humanoid_gait_RL.assets.race_track import (
    TERRAIN_HEIGHT_SCALES,
    TERRAIN_SECTIONS,
    RaceLevel,
    RaceTrack,
    sample_terrain_profiles,
)

from .rewards import RewardsCfg


@configclass
class RaceCollisionPipelineCfg(NewtonCollisionPipelineCfg):
    """Size the race collision buffer for pairs that can reach the narrow phase."""

    def to_pipeline_args(self) -> dict:
        from isaaclab_newton.physics.newton_manager import NewtonManager

        args = super().to_pipeline_args()
        model = NewtonManager.get_model()
        if model is not None and self.broad_phase == "sap":
            collidable = (model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES)) != 0
            worlds = model.shape_world.numpy()[collidable] + 1  # Global shapes occupy slot zero.
            attached = model.shape_body.numpy()[collidable] >= 0
            shapes = np.bincount(worlds, minlength=model.world_count + 1)
            moving_shapes = np.bincount(worlds[attached], minlength=len(shapes))
            shapes[1:] += shapes[0]
            moving_shapes[1:] += moving_shapes[0]
            # SAP filters pairs of world-static shapes before it writes candidate pairs.
            possible = moving_shapes * (shapes - moving_shapes) + moving_shapes * (moving_shapes - 1) // 2
            args["shape_pairs_max"] = max(1, int(possible.sum()))
        return args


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
    track_hill: AssetBaseCfg | None = None
    track_wave: AssetBaseCfg | None = None
    track_rough: AssetBaseCfg | None = None
    track_stair: AssetBaseCfg | None = None
    track_box: AssetBaseCfg | None = None
    fence_contact: ContactSensorCfg | None = None
    pillar_contact: ContactSensorCfg | None = None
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
    episode_length_s = 15.0
    # - spaces definition (fixed contract: do not change)
    action_space = 37
    observation_space = 310
    state_space = 0

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=4 * decimation,
        physics=HumanoidGaitRlPhysicsCfg(),
        default_visualizer_cfg=VisualizerCfg(max_visible_envs=1, randomly_sample_visible_envs=False),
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
    sprint_length = 10.0
    oval_length = 50.0
    # Zero selects a speed derived from the configured length and time budget.
    forward_speed = 0.0
    level3_speed_randomization: bool = True
    level3_terrain_randomization: bool = False
    torso_contact_threshold = 1.0
    rewards: RewardsCfg = RewardsCfg()
    report_play_outcomes: bool = False

    def play_mode(self):
        """Show all simulated environments and enable the playback summary."""
        num_envs = self.scene.num_envs
        super().play_mode()
        self.scene.num_envs = num_envs
        if self.sim.default_visualizer_cfg is not None:
            self.sim.default_visualizer_cfg.max_visible_envs = None
        self.report_play_outcomes = True
        self.level3_speed_randomization = False
        self.level3_terrain_randomization = False

    def configure_race(self, track: RaceTrack):
        """Apply the final CLI overrides before the scene is constructed."""
        self.episode_length_s = track.timeout
        self.scene.env_spacing = track.spacing
        self.scene.terrain.env_spacing = track.spacing
        randomize_terrain = track.level == RaceLevel.LEVEL3 and self.level3_terrain_randomization
        pieces, sections = track.terrain_partition if randomize_terrain else (track.pieces, {})
        self.scene.race_track = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/RaceTrack", spawn=sim_utils.UsdFileCfg(usd_path=track.usd_path(pieces))
        )
        if sections:
            self.scene.clone_cfg.clone_strategy = sample_terrain_profiles
        elif self.scene.clone_cfg.clone_strategy is sample_terrain_profiles:
            self.scene.clone_cfg.clone_strategy = sequential
        for name in TERRAIN_SECTIONS:
            section = None
            if name in sections:
                paths = [track.usd_path(track.scaled_section(name, scale)) for scale in TERRAIN_HEIGHT_SCALES]
                section = AssetBaseCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Track{name}",
                    spawn=sim_utils.MultiAssetSpawnerCfg(
                        assets_cfg=[sim_utils.UsdFileCfg(usd_path=path) for path in paths], random_choice=False
                    ),
                )
            setattr(self.scene, f"track_{name.lower()}", section)
        physics = self.sim.physics
        if isinstance(physics, HumanoidGaitRlPhysicsCfg):
            physics = physics.default
        if not isinstance(physics, NewtonCfg) or not isinstance(physics.solver_cfg, MJWarpSolverCfg):
            raise ValueError("The race tasks use Newton MJWarp")
        self.sim.physics = replace(
            physics,
            class_type=None,
            collision_cfg=(
                RaceCollisionPipelineCfg(
                    broad_phase="sap",
                    rigid_contact_max=self.scene.num_envs * (physics.solver_cfg.nconmax or 300),
                    max_triangle_pairs=2_500_000,
                )
                if sections
                else None
            ),
            solver_cfg=replace(physics.solver_cfg, use_mujoco_contacts=not sections),
        )
        self.scene.fence_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*",
            filter_shape_prim_expr=["{ENV_REGEX_NS}/RaceTrack/Fence_.*"],
            history_length=self.scene.contact_forces.history_length,
        )
        if track.level == RaceLevel.LEVEL3:
            self.scene.pillar_contact = ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/.*",
                filter_shape_prim_expr=["{ENV_REGEX_NS}/RaceTrack/Pillar_.*"],
                history_length=self.scene.contact_forces.history_length,
            )
