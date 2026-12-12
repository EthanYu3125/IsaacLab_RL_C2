"""Compute policy heights from the ground sensor and the shared nominal track mesh."""

import numpy as np
import torch
import warp as wp

from isaaclab.utils.warp import convert_to_warp_mesh

from Miislab_humanoid_gait_RL.assets.race_track import FACES, Piece


def track_scan_mesh(pieces: list[Piece], device: str) -> wp.Mesh:
    """Build the shared mesh from the track's nominal collision geometry."""
    colliders = [part.vertices for part in pieces if part.collision]
    faces = np.asarray(FACES)[None, :, :] + 8 * np.arange(len(colliders))[:, None, None]
    return convert_to_warp_mesh(np.concatenate(colliders), faces.reshape(-1, 3), device)


@wp.kernel
def _track_height_kernel(
    mesh: wp.uint64,
    ground_hits: wp.array2d(dtype=wp.vec3),
    ray_starts: wp.array2d(dtype=wp.vec3),
    ray_directions: wp.array2d(dtype=wp.vec3),
    scanner_positions: wp.array(dtype=wp.vec3),
    env_origins: wp.array(dtype=wp.vec3),
    heights: wp.array2d(dtype=wp.float32),
):
    env_id, ray_id = wp.tid()
    origin = env_origins[env_id]
    start = ray_starts[env_id, ray_id] - origin
    direction = ray_directions[env_id, ray_id]
    surface = ground_hits[env_id, ray_id][2]
    hit = wp.mesh_query_ray(mesh, start, direction, 1.0e6)
    if hit.result:
        local_z = (start + hit.t * direction)[2]
        if wp.isfinite(local_z) and not wp.isnan(surface):
            surface = wp.max(surface, local_z + origin[2])

    height = scanner_positions[env_id][2] - surface - 0.5
    heights[env_id, ray_id] = height if wp.isnan(height) else wp.clamp(height, -1.0, 1.0)


def compute_track_heights(
    mesh: wp.Mesh,
    ground_hits: torch.Tensor,
    ray_starts: torch.Tensor,
    ray_directions: torch.Tensor,
    scanner_positions: torch.Tensor,
    env_origins: torch.Tensor,
) -> torch.Tensor:
    """Enqueue the scan with device-side ordering between the sensor and policy streams."""
    shape = ray_starts.shape[:2]
    heights = torch.empty(shape, device=ray_starts.device, dtype=torch.float32)
    sensor_stream = None
    policy_stream = None
    if ray_starts.is_cuda:
        sensor_stream = wp.get_stream(mesh.device)
        policy_stream = wp.stream_from_torch(torch.cuda.current_stream(ray_starts.device))
        if sensor_stream.cuda_stream != policy_stream.cuda_stream:
            sensor_stream.wait_stream(policy_stream)
        else:
            policy_stream = None
    wp.launch(
        _track_height_kernel,
        dim=shape,
        inputs=[
            mesh.id,
            wp.from_torch(ground_hits, dtype=wp.vec3),
            wp.from_torch(ray_starts, dtype=wp.vec3),
            wp.from_torch(ray_directions, dtype=wp.vec3),
            wp.from_torch(scanner_positions, dtype=wp.vec3),
            wp.from_torch(env_origins, dtype=wp.vec3),
        ],
        outputs=[wp.from_torch(heights)],
        device=mesh.device,
        stream=sensor_stream,
    )
    if policy_stream is not None and sensor_stream is not None:
        policy_stream.wait_stream(sensor_stream)
    return heights
