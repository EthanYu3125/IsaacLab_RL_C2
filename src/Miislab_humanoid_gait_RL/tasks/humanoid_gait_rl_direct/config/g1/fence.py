"""Test the robot's non-hand link vertices against the outer fence footprint."""

import torch
import warp as wp

from isaaclab.utils.warp import convert_to_warp_mesh

from Miislab_humanoid_gait_RL.assets.race_track import FENCE_OUTSIDE_OFFSET_M

from .race import finish_vertices

G1_HAND_LINKS = {
    f"{side}_{part}_link"
    for side in ("left", "right")
    for part in ("palm", "zero", "one", "two", "three", "four", "five", "six")
}


@wp.kernel
def _check_fence(
    link_ids: wp.array(dtype=wp.int64),
    vertices: wp.array(dtype=wp.vec3),
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.quat),
    origins: wp.array(dtype=wp.vec3),
    limits: wp.array(dtype=wp.float32),
    meshes: wp.array(dtype=wp.uint64),
    exceeded: wp.array(dtype=wp.int32),
):
    world, vertex = wp.tid()
    link = link_ids[vertex]
    point = wp.quat_rotate(rotations[world, link], vertices[vertex]) + positions[world, link] - origins[world]
    if wp.isfinite(point[0]) and wp.isfinite(point[1]):
        if meshes:
            ray = wp.vec3(point[0], point[1], 1.0)
            hit = wp.mesh_query_ray(meshes[world], ray, wp.vec3(0.0, 0.0, -1.0), 2.0)
            outside = not hit.result
        else:
            outside = wp.abs(point[1]) > limits[world]
        if outside:
            wp.atomic_max(exceeded, world, 1)


class FenceBoundary:
    def __init__(self, robot, layouts, device):
        self.link_ids, self.vertices = finish_vertices(robot, device)
        # Keep the full geometry available for the finish line and the ground penetration check.
        checked_links = torch.tensor([name not in G1_HAND_LINKS for name in robot.body_names], device=device)
        checked_vertices = checked_links[self.link_ids]
        self._checked_link_ids = self.link_ids[checked_vertices]
        self._checked_vertices = self.vertices[checked_vertices]
        self.limits = torch.tensor(
            [track.width / 2 + FENCE_OUTSIDE_OFFSET_M + 1e-4 for track, _ in layouts], device=device
        )
        meshes = {}
        for track, _ in layouts:
            if track.level.value != "LEVEL1" and track.width not in meshes:
                vertices, faces = track.fence_footprint()
                meshes[track.width] = convert_to_warp_mesh(vertices, faces, device)
        self.meshes = meshes
        self.mesh_ids = (
            wp.array([meshes[track.width].id for track, _ in layouts], dtype=wp.uint64, device=device)
            if meshes
            else None
        )

    def exceeded(self, positions, rotations, origins):
        result = torch.zeros(len(origins), dtype=torch.int32, device=origins.device)
        wp.launch(
            _check_fence,
            dim=(len(origins), len(self._checked_vertices)),
            inputs=[
                wp.from_torch(self._checked_link_ids),
                wp.from_torch(self._checked_vertices, dtype=wp.vec3),
                wp.from_torch(positions, dtype=wp.vec3),
                wp.from_torch(rotations, dtype=wp.quat),
                wp.from_torch(origins, dtype=wp.vec3),
                wp.from_torch(self.limits),
                self.mesh_ids,
            ],
            outputs=[wp.from_torch(result)],
            device=str(origins.device),
            stream=wp.stream_from_torch(torch.cuda.current_stream(origins.device)) if origins.is_cuda else None,
        )
        return result.bool()
