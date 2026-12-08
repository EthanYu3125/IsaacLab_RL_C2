"""Batched GPU queries shared by the G1 track observations and sprint finish."""

import warp as wp


@wp.kernel(enable_backward=False)
def scan_track_height(
    mesh: wp.uint64,
    ray_origins: wp.array2d(dtype=wp.vec3),
    ray_directions: wp.array2d(dtype=wp.vec3),
    ground_hits: wp.array2d(dtype=wp.vec3),
    scanner_positions: wp.array(dtype=wp.vec3),
    env_origins: wp.array(dtype=wp.vec3),
    output: wp.array2d(dtype=wp.float32),
):
    env, ray = wp.tid()
    start = ray_origins[env, ray]
    direction = ray_directions[env, ray]
    hit = wp.mesh_query_ray(mesh, start - env_origins[env], direction, 1.0e6)
    surface = ground_hits[env, ray][2]
    if hit.result:
        surface = wp.max(surface, start[2] + direction[2] * hit.t)
    output[env, ray] = wp.clamp(scanner_positions[env][2] - surface - 0.5, -1.0, 1.0)


@wp.kernel(enable_backward=False)
def check_finish_crossing(
    body_positions: wp.array2d(dtype=wp.vec3),
    body_rotations: wp.array2d(dtype=wp.quat),
    point_offsets: wp.array(dtype=wp.int32),
    local_points: wp.array(dtype=wp.vec3),
    body_radii: wp.array(dtype=wp.float32),
    env_origins: wp.array(dtype=wp.vec3),
    finish_x: float,
    half_width: float,
    has_previous_pose: wp.array(dtype=wp.bool),
    previous_positions: wp.array2d(dtype=wp.vec3),
    previous_rotations: wp.array2d(dtype=wp.quat),
    crossed: wp.array(dtype=wp.int32),
):
    env, body = wp.tid()
    position = body_positions[env, body] - env_origins[env]
    rotation = body_rotations[env, body]
    radius = body_radii[body]
    # A link can only cross if its current sphere reaches the line and its
    # previous sphere is not entirely beyond it.
    previous_position = previous_positions[env, body]
    previous_rotation = previous_rotations[env, body]
    previous_valid = has_previous_pose[env]
    if position[0] + radius >= finish_x and (not previous_valid or previous_position[0] - radius < finish_x):
        for vertex in range(point_offsets[body], point_offsets[body + 1]):
            point = position + wp.quat_rotate(rotation, local_points[vertex])
            if point[0] < finish_x:
                continue
            before = wp.vec3(0.0)
            if previous_valid:
                before = previous_position + wp.quat_rotate(previous_rotation, local_points[vertex])
            if before[0] < finish_x:
                alpha = wp.clamp((finish_x - before[0]) / wp.max(point[0] - before[0], 1.0e-8), 0.0, 1.0)
                crossing_y = before[1] + alpha * (point[1] - before[1])
                if wp.abs(crossing_y) <= half_width:
                    wp.atomic_max(crossed, env, 1)
                    break
    previous_positions[env, body] = position
    previous_rotations[env, body] = rotation
