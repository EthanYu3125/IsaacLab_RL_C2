"""Detect deep penetration of the robot's pelvis or torso into the drivable surface."""

import torch
import warp as wp

from isaaclab.utils.warp import convert_to_warp_mesh

from Miislab_humanoid_gait_RL.assets.race_track import combine_piece_meshes

PENETRATION_TOLERANCE_M = 0.05


@wp.kernel
def _check_ground_penetration(
    link_ids: wp.array(dtype=wp.int64),
    vertices: wp.array(dtype=wp.vec3),
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.quat),
    origins: wp.array(dtype=wp.vec3),
    mesh_ids: wp.array(dtype=wp.uint64),
    surface_ceiling: float,
    penetrated: wp.array(dtype=wp.int32),
):
    world, vertex = wp.tid()
    link = link_ids[vertex]
    origin = origins[world]
    point = wp.quat_rotate(rotations[world, link], vertices[vertex]) + positions[world, link] - origin
    # The shared field in race_ground.usda has its top face at world Z=0.
    field_height = -origin[2]
    if (
        wp.isfinite(point[0])
        and wp.isfinite(point[1])
        and wp.isfinite(point[2])
        and point[2] < wp.max(surface_ceiling, field_height) - PENETRATION_TOLERANCE_M
    ):
        surface = field_height
        if point[2] >= field_height - PENETRATION_TOLERANCE_M:
            ray = wp.vec3(point[0], point[1], surface_ceiling)
            hit = wp.mesh_query_ray(mesh_ids[world], ray, wp.vec3(0.0, 0.0, -1.0), surface_ceiling)
            if hit.result:
                surface = wp.max(surface, surface_ceiling - hit.t)
        if point[2] < surface - PENETRATION_TOLERANCE_M:
            wp.atomic_max(penetrated, world, 1)


class GroundPenetration:
    def __init__(self, layouts, link_ids, vertices, device):
        self.link_ids = link_ids
        self.vertices = vertices
        self.surface_ceiling = 0.0
        meshes = {}
        for track, _ in layouts:
            if track not in meshes:
                ground = [
                    piece
                    for piece in track.pieces
                    if piece.collision and not piece.name.startswith(("Fence_", "Pillar_"))
                ]
                points, faces = combine_piece_meshes(ground)
                self.surface_ceiling = max(self.surface_ceiling, float(points[:, 2].max()))
                meshes[track] = convert_to_warp_mesh(points, faces, device)
        self.surface_ceiling += 0.01  # Start the ray just above the highest drivable surface.
        self.meshes = tuple(meshes.values())
        self.mesh_ids = wp.array([meshes[track].id for track, _ in layouts], dtype=wp.uint64, device=device)

    def exceeded(self, positions, rotations, origins):
        result = torch.zeros(len(origins), dtype=torch.int32, device=origins.device)
        wp.launch(
            _check_ground_penetration,
            dim=(len(origins), len(self.vertices)),
            inputs=[
                wp.from_torch(self.link_ids),
                wp.from_torch(self.vertices, dtype=wp.vec3),
                wp.from_torch(positions, dtype=wp.vec3),
                wp.from_torch(rotations, dtype=wp.quat),
                wp.from_torch(origins, dtype=wp.vec3),
                self.mesh_ids,
                self.surface_ceiling,
            ],
            outputs=[wp.from_torch(result)],
            device=str(origins.device),
            stream=wp.stream_from_torch(torch.cuda.current_stream(origins.device)) if origins.is_cuda else None,
        )
        return result.bool()
