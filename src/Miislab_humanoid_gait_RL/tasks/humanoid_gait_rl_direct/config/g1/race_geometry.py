"""Level 3 boundary and penetration checks against the generated track meshes."""

import torch
import warp as wp

from isaaclab.utils.warp import convert_to_warp_mesh

from Miislab_humanoid_gait_RL.assets.race_track import combine_piece_meshes

from .race import finish_vertices


@wp.kernel
def _check_geometry(
    links: wp.array(dtype=wp.int64),
    vertices: wp.array(dtype=wp.vec3),
    core: wp.array(dtype=wp.bool),
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.quat),
    origins: wp.array(dtype=wp.vec3),
    fence_mesh: wp.uint64,
    road_mesh: wp.uint64,
    road_ceiling: float,
    outside: wp.array(dtype=wp.int32),
    penetrated: wp.array(dtype=wp.int32),
):
    world, vertex = wp.tid()
    link = links[vertex]
    origin = origins[world]
    point = wp.quat_rotate(rotations[world, link], vertices[vertex]) + positions[world, link] - origin
    if wp.isfinite(point[0]) and wp.isfinite(point[1]):
        hit = wp.mesh_query_ray(fence_mesh, wp.vec3(point[0], point[1], 1.0), wp.vec3(0.0, 0.0, -1.0), 2.0)
        if not hit.result:
            wp.atomic_max(outside, world, 1)

        # Compare only pelvis and torso vertices to the local road or shared field surface.
        field_height = -origin[2]
        if core[vertex] and wp.isfinite(point[2]) and point[2] < wp.max(road_ceiling, field_height) - 0.05:
            surface = field_height
            if point[2] >= field_height - 0.05:
                road = wp.mesh_query_ray(
                    road_mesh, wp.vec3(point[0], point[1], road_ceiling), wp.vec3(0.0, 0.0, -1.0), road_ceiling
                )
                if road.result:
                    surface = wp.max(surface, road_ceiling - road.t)
            if point[2] < surface - 0.05:
                wp.atomic_max(penetrated, world, 1)


class Level3Geometry:
    def __init__(self, robot, track, torso_body_id, device):
        self.links, self.vertices = finish_vertices(robot, device)
        (pelvis_body_id,), _ = robot.find_bodies("pelvis")
        self.core = (self.links == torso_body_id) | (self.links == pelvis_body_id)
        self.fence_mesh = convert_to_warp_mesh(*track.fence_footprint(), device)
        road = [piece for piece in track.pieces if piece.collision and not piece.name.startswith(("Fence_", "Pillar_"))]
        vertices, faces = combine_piece_meshes(road)
        self.road_mesh = convert_to_warp_mesh(vertices, faces, device)
        self.road_ceiling = float(vertices[:, 2].max()) + 0.01

    def check(self, positions, rotations, origins):
        outside = torch.zeros(len(origins), dtype=torch.int32, device=origins.device)
        penetrated = torch.zeros_like(outside)
        wp.launch(
            _check_geometry,
            dim=(len(origins), len(self.vertices)),
            inputs=[
                wp.from_torch(self.links),
                wp.from_torch(self.vertices, dtype=wp.vec3),
                wp.from_torch(self.core, dtype=wp.bool),
                wp.from_torch(positions, dtype=wp.vec3),
                wp.from_torch(rotations, dtype=wp.quat),
                wp.from_torch(origins, dtype=wp.vec3),
                self.fence_mesh.id,
                self.road_mesh.id,
                self.road_ceiling,
            ],
            outputs=[wp.from_torch(outside), wp.from_torch(penetrated)],
            device=str(origins.device),
            stream=wp.stream_from_torch(torch.cuda.current_stream(origins.device)) if origins.is_cuda else None,
        )
        return outside.bool(), penetrated.bool()
