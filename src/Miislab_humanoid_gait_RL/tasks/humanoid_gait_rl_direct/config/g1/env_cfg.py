# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

from functools import partial

import numpy as np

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
from Miislab_humanoid_gait_RL.assets.pillar_course import ALL_PILLAR_TIMEOUT_S, make_all_pillar_track
from Miislab_humanoid_gait_RL.assets.race_track import WIDTH_MULTIPLIERS, PillarShape, RaceLevel, RaceTrack

from .rewards import RewardsCfg


def _alternate_bend_layouts(weights: np.ndarray, count: int) -> np.ndarray:
    """Alternate the road layout by environment ID, independently of race direction."""
    return np.arange(count) % len(weights)


def _sample_geometry_layouts(weights: np.ndarray, count: int) -> np.ndarray:
    return np.random.randint(len(weights), size=count)


def _sample_geometry_and_bend_layouts(weights: np.ndarray, count: int) -> np.ndarray:
    return 2 * np.random.randint(len(weights) // 2, size=count) + np.arange(count) % 2


def _sample_mixed_pillar_layouts(weights: np.ndarray, count: int, *, ordinary_count: int) -> np.ndarray:
    """Assign the original course to even worlds and the all-pillar course to odd worlds."""
    choices = np.empty(count, dtype=np.intp)
    ordinary = np.arange((count + 1) // 2)
    choices[::2] = 2 * np.random.randint(ordinary_count // 2, size=len(ordinary)) + ordinary % 2
    choices[1::2] = np.random.randint(ordinary_count, len(weights), size=count // 2)
    return choices


@configclass
class RaceCollisionPipelineCfg(NewtonCollisionPipelineCfg):
    """Reserve broad-phase capacity for pairs involving a moving body."""

    def to_pipeline_args(self) -> dict:
        # Let Kit load its USD libraries before importing Newton.
        from newton import ShapeFlags

        from isaaclab_newton.physics.newton_manager import NewtonManager

        args = super().to_pipeline_args()
        model = NewtonManager.get_model()
        if model is not None and self.broad_phase == "sap":
            collidable = (model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES)) != 0
            worlds = model.shape_world.numpy()[collidable] + 1
            attached = model.shape_body.numpy()[collidable] >= 0
            shapes = np.bincount(worlds, minlength=model.world_count + 1)
            moving = np.bincount(worlds[attached], minlength=len(shapes))
            shapes[1:] += shapes[0]
            moving[1:] += moving[0]
            pairs = moving[1:] * (shapes[1:] - moving[1:]) + moving[1:] * (moving[1:] - 1) // 2
            args["shape_pairs_max"] = max(1, int(pairs.sum()))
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
    # For Levels 1 and 2, zero selects a speed from the configured length and time budget.
    forward_speed = 0.0
    level3_speed_randomization: bool = True
    level3_all_pillar_mix: bool = True
    track_width_randomization: bool = True
    pillar_layout_randomization: bool = True
    pillar_shape_randomization: bool = True
    track_friction_randomization: bool = True
    flat_ground_pushes: bool = True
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
        self.level3_all_pillar_mix = False
        self.track_width_randomization = False
        self.pillar_layout_randomization = False
        self.pillar_shape_randomization = False
        self.track_friction_randomization = False
        self.flat_ground_pushes = False

    def configure_race(self, track: RaceTrack) -> dict[str, tuple[RaceTrack, bool]]:
        """Apply the final CLI overrides before the scene is constructed."""
        mixed = self.level3_all_pillar_mix and track.level == RaceLevel.LEVEL3 and self.scene.num_envs > 1
        self.episode_length_s = ALL_PILLAR_TIMEOUT_S if mixed else track.timeout
        widths = (
            [track.with_lane_width(track.width * scale) for scale in WIDTH_MULTIPLIERS]
            if self.track_width_randomization
            else [track]
        )
        randomize_pillars = self.pillar_layout_randomization and track.level == RaceLevel.LEVEL3
        geometries = (
            [variant for width in widths for variant in (width, width.with_swapped_small_pillar_layouts())]
            if randomize_pillars
            else widths
        )
        shapes = PillarShape if self.pillar_shape_randomization and track.level == RaceLevel.LEVEL3 else None
        if shapes is not None:
            geometries = [variant.with_pillar_shape(shape) for variant in geometries for shape in shapes]
        varied_geometry = mixed or len(geometries) > 1
        swap_options = (False, True) if track.level == RaceLevel.LEVEL3 and self.scene.num_envs > 1 else (False,)
        layouts = {
            variant.usd_path(swap_bend_materials=swap, prioritize_friction=self.track_friction_randomization): (
                variant,
                swap,
            )
            for variant in geometries
            for swap in swap_options
        }
        if mixed:
            ordinary_count = len(layouts)
            collision_count = sum(part.collision for part in geometries[0].pieces)
            rng = np.random.default_rng(self.seed if self.seed is not None and self.seed >= 0 else None)
            for width in widths:
                for shape in shapes if shapes is not None else (width.pillar_shape,):
                    shaped = width.with_pillar_shape(shape)
                    for _ in range(2):
                        variant = make_all_pillar_track(shaped, int(rng.integers(2**32)))
                        path = variant.usd_path(
                            prioritize_friction=self.track_friction_randomization, collision_shape_count=collision_count
                        )
                        layouts[path] = (variant, False)
        self.scene.env_spacing = max(variant.spacing for variant in widths)
        self.scene.terrain.env_spacing = self.scene.env_spacing
        spawns = [sim_utils.UsdFileCfg(usd_path=path) for path in layouts]
        if len(spawns) > 1:
            race_track_spawn = sim_utils.MultiAssetSpawnerCfg(
                assets_cfg=spawns,
                random_choice=False,
            )
            if mixed:
                self.scene.clone_cfg.clone_strategy = partial(
                    _sample_mixed_pillar_layouts, ordinary_count=ordinary_count
                )
            elif not varied_geometry:
                self.scene.clone_cfg.clone_strategy = _alternate_bend_layouts
            elif len(swap_options) == 2:
                self.scene.clone_cfg.clone_strategy = _sample_geometry_and_bend_layouts
            else:
                self.scene.clone_cfg.clone_strategy = _sample_geometry_layouts
        else:
            race_track_spawn = spawns[0]
        if len(spawns) == 1:
            strategy = self.scene.clone_cfg.clone_strategy
            if strategy in (_alternate_bend_layouts, _sample_geometry_layouts, _sample_geometry_and_bend_layouts) or (
                isinstance(strategy, partial) and strategy.func is _sample_mixed_pillar_layouts
            ):
                self.scene.clone_cfg.clone_strategy = sequential
        self.scene.race_track = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/RaceTrack", spawn=race_track_spawn)
        physics = self.sim.physics
        if isinstance(physics, HumanoidGaitRlPhysicsCfg):
            physics = physics.default
        if not isinstance(physics, NewtonCfg) or not isinstance(physics.solver_cfg, MJWarpSolverCfg):
            raise ValueError("The race tasks use Newton MJWarp")
        self.sim.physics = replace(
            physics,
            class_type=None,
            # Native CCD shares convex mesh vertices across worlds. Newton uses each world's mesh.
            collision_decimation=1 if varied_geometry else physics.collision_decimation,
            collision_cfg=(
                RaceCollisionPipelineCfg(
                    broad_phase="sap",
                    rigid_contact_max=self.scene.num_envs * (physics.solver_cfg.nconmax or 300),
                    max_triangle_pairs=2_500_000,
                )
                if varied_geometry
                else None
            ),
            solver_cfg=replace(physics.solver_cfg, use_mujoco_contacts=not varied_geometry),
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
        return layouts
