"""Level 3 boundary and penetration checks against the generated track meshes."""

import torch
import warp as wp

from isaaclab.utils.math import quat_apply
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


@wp.kernel
def _toe_clearance(
    toes: wp.array2d(dtype=wp.vec3),
    tangent: wp.array2d(dtype=wp.float32),
    swinging: wp.array2d(dtype=wp.bool),
    road_mesh: wp.uint64,
    road_ceiling: float,
    clearance: wp.array2d(dtype=wp.float32),
):
    world, foot = wp.tid()
    if swinging[world, foot]:
        toe = toes[world, foot]
        if wp.isfinite(toe[0]) and wp.isfinite(toe[1]) and wp.isfinite(toe[2]):
            surface = wp.float32(-1.0)
            for sample in range(2):
                look = 0.12 * float(sample)
                start = wp.vec3(toe[0] + look * tangent[world, 0], toe[1] + look * tangent[world, 1], road_ceiling)
                hit = wp.mesh_query_ray(road_mesh, start, wp.vec3(0.0, 0.0, -1.0), road_ceiling)
                if hit.result:
                    surface = wp.max(surface, road_ceiling - hit.t)
            if surface >= 0.0:
                clearance[world, foot] = toe[2] - surface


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

    def configure_toes(self, foot_ids):
        """Use the front edge of the actual sole in the foot link's frame."""
        toes = []
        for foot in foot_ids:
            points = self.vertices[self.links == foot]
            sole = points[points[:, 2] <= points[:, 2].min() + 0.02]
            toes.append(sole[sole[:, 0] >= sole[:, 0].max() - 0.01].mean(dim=0))
        self._toe_points = torch.stack(toes)

    def swing_clearance(self, foot_positions, foot_rotations, origins, tangent, swinging):
        toes = (
            foot_positions - origins[:, None] + quat_apply(foot_rotations, self._toe_points.expand_as(foot_positions))
        )
        clearance = toes.new_full(toes.shape[:2], torch.inf)
        wp.launch(
            _toe_clearance,
            dim=clearance.shape,
            inputs=[
                wp.from_torch(toes.contiguous(), dtype=wp.vec3),
                wp.from_torch(tangent),
                wp.from_torch(swinging, dtype=wp.bool),
                self.road_mesh.id,
                self.road_ceiling,
            ],
            outputs=[wp.from_torch(clearance)],
            device=self.road_mesh.device,
            stream=wp.stream_from_torch(torch.cuda.current_stream(toes.device)) if toes.is_cuda else None,
        )
        return clearance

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
