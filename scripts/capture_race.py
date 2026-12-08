"""Capture overview, spawn and detail frames from the actual training environment."""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from newton.sensors import SensorTiledCamera
from PIL import Image
from scipy.spatial.transform import Rotation

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_newton.physics.newton_manager import NewtonManager

from isaaclab_tasks.utils import resolve_task_config

import Miislab_humanoid_gait_RL.tasks  # noqa: F401
from Miislab_humanoid_gait_RL.assets.race_track import RaceLevel

TASK = "Miislab-Humanoid-Gait-Rl-G1-Direct-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=[x.value for x in RaceLevel])
    parser.add_argument("--output", type=Path, default=Path("artifacts/scene_acceptance"))
    add_launcher_args(parser)
    args = parser.parse_args()
    cfg, _ = resolve_task_config(TASK, "", overrides=[f"env.race_level={args.level}"])
    cfg.sim.physics.load_visual_shapes = True
    cfg.scene.num_envs = 1
    cfg.sim.visualizer_cfgs = []
    args.visualizer = "none"
    args.device = cfg.sim.device
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            base = env.unwrapped
            obs, _ = env.reset()
            for _ in range(3):
                obs, *_ = env.step(torch.zeros(1, 37, device=base.device))
            assert obs["policy"].shape == (1, 310) and torch.isfinite(obs["policy"]).all()
            track = base.track
            bounds = np.array([track.center.min(0), track.center.max(0)])
            center = bounds.mean(0)
            span = np.ptp(bounds, axis=0) + track.width + 3
            height = max(span[0] * 0.84, span[1] * 1.4)
            fraction = {RaceLevel.LEVEL1: 1.0, RaceLevel.LEVEL2: 0.18, RaceLevel.LEVEL3: 0.295}[track.level]
            detail, normal = track.frame(track.length * fraction)
            forward = np.array([normal[1], -normal[0]])
            views = [
                ("overview", (*center, height), (*center[:1], center[1] + 0.001, 0)),
                ("start", (-3.2, -3.8, 3.5), (1.2, 0, 0.55)),
                ("detail", (*(detail - 3.8 * forward - 3 * normal), 3.1), (*detail, 0.25)),
            ]
            args.output.mkdir(parents=True, exist_ok=True)
            model = NewtonManager.get_model()
            state = NewtonManager.get_state_0()
            model.bvh_refit_shapes(state)
            camera = SensorTiledCamera(model, default_render_config=SensorTiledCamera.RenderConfig(enable_shadows=True))
            camera.utils.create_default_light()
            width, height = 1440, 900
            rays = camera.utils.compute_camera_rays_pinhole(width, height, camera_fovs=np.deg2rad(52.0))
            color = camera.utils.create_color_image_output(width, height)
            for name, eye, target in views:
                back = np.asarray(eye) - target
                back /= np.linalg.norm(back)
                right = np.cross([0.0, 0.0, 1.0], back)
                right /= np.linalg.norm(right)
                up = np.cross(back, right)
                quat = Rotation.from_matrix(np.column_stack((right, up, back))).as_quat()
                transform = wp.array(
                    np.array([[(*eye, *quat)]], dtype=np.float32), dtype=wp.transform, device=model.device
                )
                camera.update(state, transform, rays, color_image=color)
                rgb = color.numpy().view(np.uint8).reshape(height, width, 4)[:, :, :3]
                if np.unique(rgb[::8, ::8].reshape(-1, 3), axis=0).shape[0] < 10:
                    raise RuntimeError(f"Missing scene geometry in {name} view")
                Image.fromarray(rgb).save(args.output / f"{args.level.lower()}_{name}.png")
            print(f"Captured {args.level}, centerline {track.length:.3f} m")
        finally:
            env.close()


if __name__ == "__main__":
    main()
