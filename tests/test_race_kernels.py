"""Regression checks for the batched race geometry queries."""

import numpy as np
import warp as wp

from Miislab_humanoid_gait_RL.tasks.humanoid_gait_rl_direct.config.g1.race_kernels import (
    check_finish_crossing,
    scan_track_height,
)


def test_finish_crossing_uses_swept_lane_width_and_resets_independently():
    device = "cpu"
    positions = wp.zeros((3, 1), dtype=wp.vec3, device=device)
    rotations = wp.array([[[0, 0, 0, 1]]] * 3, dtype=wp.quat, device=device)
    origins = wp.array([[0, 0, 0], [100, 20, 0], [0, 0, 0]], dtype=wp.vec3, device=device)
    offsets = wp.array([0, 1], dtype=wp.int32, device=device)
    vertices = wp.array([[0.2, 0, 0]], dtype=wp.vec3, device=device)
    radii = wp.array([0.20001], dtype=wp.float32, device=device)
    valid = wp.zeros(3, dtype=wp.bool, device=device)
    previous_positions = wp.zeros_like(positions)
    previous_rotations = wp.zeros_like(rotations)
    crossed = wp.zeros(3, dtype=wp.int32, device=device)

    def query(local_positions):
        world_positions = np.asarray(local_positions, dtype=np.float32) + origins.numpy()
        positions.assign(world_positions[:, None, :])
        crossed.zero_()
        wp.launch(
            check_finish_crossing,
            dim=(3, 1),
            inputs=[positions, rotations, offsets, vertices, radii, origins, 10.0, 1.25, valid],
            outputs=[previous_positions, previous_rotations, crossed],
            device=device,
        )
        return crossed.numpy().tolist()

    assert query([[9.7, 0, 0], [9.7, 2, 0], [10.0, 0, 0]]) == [0, 0, 1]
    valid.assign([True, True, True])
    # The first vertex crosses while the root is still short of the stripe.
    # The second crosses outside the lane, and the third moves backwards.
    assert query([[9.9, 0, 0], [9.9, 2, 0], [9.6, 0, 0]]) == [1, 0, 0]
    valid.assign([True, False, True])
    assert query([[10.1, 0, 0], [9.9, 0, 0], [9.9, 0, 0]]) == [0, 1, 1]


def test_scan_takes_higher_local_track_hit_and_falls_back_to_global_ground():
    device = "cpu"
    mesh = wp.Mesh(
        points=wp.array([[-1, -1, 0.4], [1, -1, 0.4], [0, 1, 0.4]], dtype=wp.vec3, device=device),
        indices=wp.array([0, 1, 2], dtype=wp.int32, device=device),
    )
    starts = wp.array([[[10, 0, 20], [12, 0, 20]]], dtype=wp.vec3, device=device)
    directions = wp.array([[[0, 0, -1], [0, 0, -1]]], dtype=wp.vec3, device=device)
    ground = wp.array([[[10, 0, 0], [12, 0, 0]]], dtype=wp.vec3, device=device)
    scanner = wp.array([[10, 0, 0.8]], dtype=wp.vec3, device=device)
    origins = wp.array([[10, 0, 0]], dtype=wp.vec3, device=device)
    out = wp.empty((1, 2), dtype=wp.float32, device=device)
    wp.launch(
        scan_track_height,
        dim=(1, 2),
        inputs=[mesh.id, starts, directions, ground, scanner, origins],
        outputs=[out],
        device=device,
    )
    np.testing.assert_allclose(out.numpy(), [[-0.1, 0.3]], atol=2e-6)
