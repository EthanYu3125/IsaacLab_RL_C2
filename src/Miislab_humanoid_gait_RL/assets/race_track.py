"""Metric race centerlines and their shared USD, collision and scanning geometry."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from copy import copy
from dataclasses import dataclass
from enum import StrEnum
from functools import cache, cached_property
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import ConvexHull


class RaceLevel(StrEnum):
    LEVEL1 = "LEVEL1"
    LEVEL2 = "LEVEL2"
    LEVEL3 = "LEVEL3"


class PillarShape(StrEnum):
    SQUARE = "square"
    CIRCLE = "circle"
    TRIANGLE = "triangle"
    HEXAGON = "hexagon"


FENCE_INNER_OVERHANG_M = 0.005
FENCE_OUTSIDE_OFFSET_M = 0.125


# Counterclockwise top polygon, followed by its lower four vertices.
FACES = [(0, 1, 2), (0, 2, 3), (6, 5, 4), (7, 6, 4)]
for i in range(4):
    j = (i + 1) % 4
    FACES.extend([(i, i + 4, j + 4), (i, j + 4, j)])

COLORS = dict(
    road=(0.65, 0.20, 0.14),
    fence=(0.98, 0.54, 0.035),
    white=(0.93, 0.92, 0.86),
    black=(0.025, 0.03, 0.035),
    obstacle=(0.69, 0.69, 0.68),
    mud=(0.33, 0.21, 0.12),
    dirt=(0.18, 0.09, 0.04),
)
BEND_MATERIALS = ("mud", "dirt")
BEND_FRICTION = {"mud": 0.5, "dirt": 1.5}
RAISED_TERRAIN_FRACTIONS = {
    "Hill": (0.08, 0.13),
    "Wave": (0.16, 0.22),
    "Rough": (0.56, 0.59),
    "Stair": (0.62, 0.66),
    "Box": (0.68, 0.71),
}
STAIR_PLATFORM_HEIGHT_M = 0.4455
STAIR_COUNTS = (3, 4, 5, 6)
TRACK_VARIATION = 0.20
WIDTH_MULTIPLIERS = (0.8, 0.9, 1.0, 1.1, 1.2)


def track_material(material: str, swap_bend_materials: bool) -> str:
    if swap_bend_materials and material in BEND_MATERIALS:
        return "dirt" if material == "mud" else "mud"
    return material


@dataclass(frozen=True)
class Piece:
    name: str
    vertices: np.ndarray
    material: str
    collision: bool = True

    @cached_property
    def faces(self) -> np.ndarray:
        # A sloping top can be nonplanar when the two cross-sections fan out.
        # Use the same convex surface for the visible mesh and the height scanner.
        if len(self.vertices) == 8 and self.vertices[0, 2] == self.vertices[1, 2]:
            return np.asarray(FACES)
        vertices = self.vertices.astype(np.float32)
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        a, b, c = vertices[faces].transpose(1, 0, 2)
        inward = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0.0
        faces[inward] = faces[inward][:, [0, 2, 1]]
        return faces


def combine_piece_meshes(pieces: list[Piece]) -> tuple[np.ndarray, np.ndarray]:
    vertices = [piece.vertices for piece in pieces]
    offsets = np.cumsum([0, *(len(points) for points in vertices[:-1])])
    faces = [piece.faces + offset for piece, offset in zip(pieces, offsets, strict=True)]
    return np.concatenate(vertices), np.concatenate(faces)


@cache
def _asset_builder_digest() -> bytes:
    """Invalidate cached USD when the geometry or authoring code changes."""
    return hashlib.sha256(Path(__file__).read_bytes()).digest()


class RaceTrack:
    surface_height = 0.04
    pillar_depth = 0.32
    pillar_row_spacing = 1.275
    level3_length = 200.0
    pillar_rows = ((-1, 1), (0,), (-1, 0, 1), (-1, 1), (0,))
    small_pillar_rows = ((-1, 0, 1), (-1, 1), (0,))

    def __init__(self, level=RaceLevel.LEVEL1, width=None, sprint_length=10.0, oval_length=50.0):
        self.level = RaceLevel(level)
        width = (3.5 if self.level == RaceLevel.LEVEL3 else 2.5) if width is None else width
        self.width = width
        self.pillar_shape = PillarShape.SQUARE
        self.stair_count = 4
        self.terrain_height_scales = dict.fromkeys(RAISED_TERRAIN_FRACTIONS, 1.0)
        self.timeout = {RaceLevel.LEVEL1: 15, RaceLevel.LEVEL2: 50, RaceLevel.LEVEL3: 180}[self.level]
        if not all(math.isfinite(v) and v > 0 for v in (width, sprint_length, oval_length)):
            raise ValueError("Track dimensions must be finite and positive")
        if self.level == RaceLevel.LEVEL1:
            points = np.array([[0.0, 0.0], [sprint_length, 0.0]])
        elif self.level == RaceLevel.LEVEL2:
            radius = oval_length / (4 + 2 * np.pi)
            if radius <= width / 2 + 0.25:
                raise ValueError("Oval inner radius is too small for the lane width")
            self.oval_radius = radius
            theta = np.linspace(-np.pi / 2, np.pi / 2, 161)
            arc = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)
            points = np.vstack([[0, 0], arc + [radius, radius], -arc + [-radius, radius], [0, 0]])
        else:
            # Trace of the overview, measured in lane widths, with the stripe at (0,0).
            anchors = (
                np.array(
                    [
                        (0, 0),
                        (4, 0),
                        (9, 0),
                        (14, 0),
                        (15.6, 0.45),
                        (16.45, 1.65),
                        (16.45, 2.75),
                        (15.6, 3.8),
                        (14, 4.15),
                        (10, 4.15),
                        (6, 4.15),
                        (3.8, 4.15),
                        (2.9, 3.9),
                        (2, 3.25),
                        (1.25, 3.18),
                        (0.55, 3.55),
                        (-0.05, 4.25),
                        (-1, 4.35),
                        (-1.65, 3.85),
                        (-2.25, 2.35),
                        (-2.65, 0.85),
                        (-2.35, 0.15),
                        (-1.4, 0),
                        (0, 0),
                    ]
                )
                * width
            )
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(anchors, axis=0), axis=1))]
            samples = np.linspace(0, t[-1], 3001)
            points = CubicSpline(t, anchors, axis=0, bc_type="periodic")(samples)
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        if self.level == RaceLevel.LEVEL3:
            scale = self.level3_length / distance[-1]
            points *= scale
            distance *= scale
        self.length = {
            RaceLevel.LEVEL1: float(sprint_length),
            RaceLevel.LEVEL2: float(oval_length),
            RaceLevel.LEVEL3: self.level3_length,
        }[self.level]
        if self.level == RaceLevel.LEVEL3:
            layouts = (
                (0.296809, self.pillar_rows),
                (0.036, self.small_pillar_rows),
                (0.518, self.small_pillar_rows[::-1]),
            )
            self.pillar_sections = [
                (
                    fraction * self.length
                    - self.pillar_depth / 2
                    + self.pillar_row_spacing * (np.arange(len(rows)) - (len(rows) - 1) / 2),
                    rows,
                )
                for fraction, rows in layouts
            ]
            self.pillar_starts, _ = self.pillar_sections[0]
            self.pillar_bounds = (self.pillar_starts[0], self.pillar_starts[-1] + self.pillar_depth)
            self.pillar_section_bounds = np.array(
                [(starts[0], starts[-1] + self.pillar_depth) for starts, _ in self.pillar_sections]
            )
        self.stations = np.linspace(0, self.length, math.ceil(self.length / 0.20) + 1)
        self.center = np.column_stack(
            [np.interp(self.stations * distance[-1] / self.length, distance, axis) for axis in points.T]
        )
        self.spacing = float(np.ptp(self.center, axis=0).max() + width + 8)
        start, end = (-1.0, self.length + 1.0) if self.level == RaceLevel.LEVEL1 else (0.0, self.length)
        # Reuse end cross-sections for watertight joints between neighboring lane panels.
        self._panel_breaks = np.linspace(start, end, math.ceil((end - start) / 1.0) + 1)
        if self.level == RaceLevel.LEVEL3:
            # Keep the original mud panels on the left. The right hairpin lies between
            # the anchors at (14, 0) and (14, 4.15) in the course layout above.
            right = np.interp(t[[3, 8]], samples, distance)
            midpoints = (self._panel_breaks[:-1] + self._panel_breaks[1:]) / 2
            bounds = np.array([[0.80 * self.length, 0.94 * self.length], right])
            self.surface_bends = self._panel_breaks[np.searchsorted(midpoints, bounds)]
            self.raised_sections = {
                name: self._panel_breaks[np.searchsorted(midpoints, self.length * np.asarray(fractions))]
                for name, fractions in RAISED_TERRAIN_FRACTIONS.items()
            }

    def frame(self, s):
        if self.level == RaceLevel.LEVEL1:
            return np.array([s, 0.0]), np.array([0.0, 1.0])

        def point(at):
            return np.array([np.interp(at % self.length, self.stations, axis) for axis in self.center.T])

        tangent = point(s + 0.08) - point(s - 0.08)
        return point(s), np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)

    def with_lane_width(self, width: float) -> RaceTrack:
        """Change lane geometry without changing the centerline or race distance."""
        if not math.isfinite(width) or width <= 0:
            raise ValueError("Lane width must be finite and positive")
        if self.level == RaceLevel.LEVEL2 and self.oval_radius <= width / 2 + 0.25:
            raise ValueError("Oval inner radius is too small for the randomized lane width")
        track = copy(self)
        track.width = width
        track.spacing += width - self.width
        track.__dict__.pop("pieces", None)
        return track

    def with_swapped_small_pillar_layouts(self) -> RaceTrack:
        """Swap the two small groves' row patterns while keeping their locations and bounds."""
        track = copy(self)
        main, (first_starts, first_rows), (second_starts, second_rows) = self.pillar_sections
        track.pillar_sections = [main, (first_starts, second_rows), (second_starts, first_rows)]
        track.__dict__.pop("pieces", None)
        return track

    def with_terrain_height_scales(self, scales) -> RaceTrack:
        track = copy(self)
        track.terrain_height_scales = dict(zip(RAISED_TERRAIN_FRACTIONS, scales, strict=True))
        track.__dict__.pop("pieces", None)
        return track

    def with_stair_count(self, count: int) -> RaceTrack:
        if count not in STAIR_COUNTS:
            raise ValueError(f"Stair count must be one of {STAIR_COUNTS}")
        track = copy(self)
        track.stair_count = int(count)
        track.__dict__.pop("pieces", None)
        return track

    def fence_footprint(self):
        """Flat strip bounded by the outer faces of the fence posts."""
        frames = [self.frame(s) for s in self._panel_breaks]
        points, normals = np.stack(frames).transpose(1, 0, 2)
        offsets = (self.width / 2 + FENCE_OUTSIDE_OFFSET_M + 1e-4) * normals
        edges = np.stack((points - offsets, points + offsets), axis=1).reshape(-1, 2)
        vertices = np.column_stack((edges, np.zeros(len(edges))))
        panel = np.arange(0, len(edges) - 2, 2)[:, None, None]
        faces = panel + np.array([[0, 1, 2], [1, 3, 2]])
        return vertices, faces.reshape(-1, 3)

    def with_pillar_shape(self, shape: PillarShape) -> RaceTrack:
        """Use one cross-section for every pillar in this track prototype."""
        track = copy(self)
        track.pillar_shape = PillarShape(shape)
        track.__dict__.pop("pieces", None)
        return track

    def _pillar(self, name: str, station: float, lateral: float, size: float) -> Piece:
        if self.pillar_shape == PillarShape.SQUARE:
            half = size / 2
            return self.strip(
                name, station - half, station + half, lateral - half, lateral + half, 1.14, "obstacle", bottom=0.04
            )

        sides, angle = {
            PillarShape.CIRCLE: (16, 0.0),
            PillarShape.TRIANGLE: (3, 0.0),
            PillarShape.HEXAGON: (6, np.pi / 2),
        }[self.pillar_shape]
        angles = np.arange(sides) * (2 * np.pi / sides) + angle
        x, y = np.cos(angles), np.sin(angles)
        scale = size / np.ptp(y)
        longitudinal = (x - (x.min() + x.max()) / 2) * scale
        cross_track = lateral + y * scale
        points, normals = np.stack([self.frame(s) for s in station + longitudinal]).transpose(1, 0, 2)
        xy = points + cross_track[:, None] * normals
        vertices = np.vstack((np.column_stack((xy, np.full(sides, 1.14))), np.column_stack((xy, np.full(sides, 0.04)))))
        return Piece(name, vertices, "obstacle")

    def strip(self, name, a, b, lo, hi, top, material, bottom=0.0, collision=True):
        pa, na = self.frame(a)
        pb, nb = self.frame(b)
        xy = np.array([pa + lo * na, pb + lo * nb, pb + hi * nb, pa + hi * na])
        za, zb = np.broadcast_to(top, (2,))
        return Piece(
            name,
            np.vstack([np.column_stack([xy, [za, zb, zb, za]]), np.column_stack([xy, np.full(4, bottom)])]),
            material,
            collision,
        )

    @cached_property
    def pieces(self):
        pieces = []
        half = self.width / 2
        complex_track = self.level == RaceLevel.LEVEL3

        def add(prefix, a, b, lo, hi, top, material, **kwargs):
            if prefix in self.terrain_height_scales:
                top = self.surface_height + (np.asarray(top) - self.surface_height) * self.terrain_height_scales[prefix]
            pieces.append(self.strip(f"{prefix}_{len(pieces)}", a, b, lo, hi, top, material, **kwargs))

        for panel, (a, b) in enumerate(zip(self._panel_breaks[:-1], self._panel_breaks[1:], strict=True)):
            material = "road"
            terrain = None
            if complex_track:
                midpoint = (a + b) / 2
                for (entry, exit), bend_material in zip(self.surface_bends, BEND_MATERIALS, strict=True):
                    if entry <= midpoint < exit:
                        material = bend_material
                        break
                terrain = next((name for name, (lo, hi) in self.raised_sections.items() if lo <= midpoint < hi), None)
            add("Surface", a, b, -half, half, self.surface_height, material, bottom=0.005)
            if terrain in ("Hill", "Wave"):
                slope = terrain == "Hill"
                low, high = RAISED_TERRAIN_FRACTIONS[terrain]
                edges = np.linspace(a, b, 7)

                def height(s, low=low, high=high, slope=slope):
                    u = np.clip((s / self.length - low) / (high - low), 0, 1)
                    return 0.042 + (0.300 * min(1, 3 * u, 3 * (1 - u)) if slope else 0.175 * np.sin(3 * np.pi * u) ** 2)

                for left_s, right_s in zip(edges[:-1], edges[1:], strict=False):
                    add(
                        terrain,
                        left_s,
                        right_s,
                        -half,
                        half,
                        (height(left_s), height(right_s)),
                        "obstacle",
                        bottom=0.04,
                    )
            if terrain in ("Rough", "Box"):
                rough = terrain == "Rough"
                xs = np.linspace(a, b, 7 if rough else 4)
                ys = np.linspace(-half, half, 14 if rough else 7)
                for row, (left_s, right_s) in enumerate(zip(xs[:-1], xs[1:], strict=True)):
                    for col, (y, z) in enumerate(zip(ys[:-1], ys[1:], strict=True)):
                        index = panel * (len(xs) - 1) + row + 2 * col
                        if rough:
                            relief = (0.125, 0.375, 0.625, 1.0)
                            heights = tuple(self.surface_height + 0.150 * relief[i % 4] for i in (index, index + 1))
                        else:
                            heights = self.surface_height + 0.200 * (0.125, 0.5, 1.0)[index % 3]
                        add(terrain, left_s, right_s, y, z, heights, "obstacle", bottom=0.04)
            for side in (-1, 1):
                y = side * (half + FENCE_OUTSIDE_OFFSET_M - 0.065)
                for z in (0.32, 0.67):
                    add("Fence", a, b, y - 0.055, y + 0.055, z + 0.11, "fence", bottom=z)
                add("Fence", a, min(a + 0.10, b), y - 0.065, y + 0.065, 0.91, "fence")
                edge = side * (half - 0.07)
                add(
                    "Edge",
                    a,
                    b,
                    edge - 0.06,
                    edge + 0.06,
                    0.043,
                    "white" if material != "mud" or len(pieces) % 2 else "road",
                    bottom=0.041,
                    collision=False,
                )
        if complex_track:
            self._add_stairs(add)
            for starts, rows in self.pillar_sections:
                for s, offsets in zip(starts, rows, strict=True):
                    size = min(0.20 if len(offsets) == 3 else self.pillar_depth, self.width * 0.16)
                    center = s + self.pillar_depth / 2
                    count = len(offsets)
                    inside_width = self.width - 2 * min(FENCE_INNER_OVERHANG_M, self.width * 0.05)
                    min_gap = min(0.50, inside_width / (count + 2))
                    size = min(size, (inside_width - (count + 1) * min_gap) / count)
                    gap = (inside_width - count * size) / (count + 1)
                    outside_offset = (gap + size) * (count - 1) / 2
                    for side in offsets:
                        pieces.append(self._pillar(f"Pillar_{len(pieces)}", center, side * outside_offset, size))
        finish = self.length if self.level == RaceLevel.LEVEL1 else 0.0
        for i in range(2):
            for j in range(10):
                add(
                    "Stripe",
                    finish + i * 0.12,
                    finish + (i + 1) * 0.12,
                    -half + j * self.width / 10,
                    -half + (j + 1) * self.width / 10,
                    0.046,
                    "white" if (i + j) % 2 else "black",
                    bottom=0.044,
                    collision=False,
                )
        if self.level == RaceLevel.LEVEL1:
            add("Start", -0.10, 0.0, -half, half, 0.046, "white", bottom=0.044, collision=False)
        return pieces

    def _add_stairs(self, add):
        entry, exit = self.raised_sections["Stair"]
        approach = (exit - entry) / 3
        # Newton's articulation batches require the same number of collision shapes
        # in every world. All variants use the union of possible riser locations.
        breaks = [self._panel_breaks[(self._panel_breaks >= entry) & (self._panel_breaks <= exit)]]
        for count in STAIR_COUNTS:
            breaks.extend((np.linspace(entry, entry + approach, count), np.linspace(exit - approach, exit, count)))
        edges = np.unique(np.round(np.concatenate(breaks), decimals=10))
        midpoints = (edges[:-1] + edges[1:]) / 2
        distance = np.minimum(midpoints - entry, exit - midpoints)
        levels = np.minimum(1 + np.floor(distance * (self.stair_count - 1) / approach), self.stair_count)
        half = self.width / 2
        for start, end, level in zip(edges[:-1], edges[1:], levels, strict=True):
            height = self.surface_height + STAIR_PLATFORM_HEIGHT_M * level / self.stair_count
            add("Stair", start, end, -half, half, height, "obstacle", bottom=self.surface_height)

    def _usd_cache_key(self, swap_bend_materials: bool, prioritize_friction: bool) -> str:
        recipe = (self.level.value, self.length, self.width, swap_bend_materials, prioritize_friction)
        digest = hashlib.sha256(_asset_builder_digest())
        digest.update(repr(recipe).encode())
        digest.update(self.center.tobytes())
        digest.update(self._panel_breaks.tobytes())
        if self.level == RaceLevel.LEVEL3:
            variants = (
                self.pillar_shape.value,
                self.stair_count,
                tuple(sorted(self.terrain_height_scales.items())),
                tuple(rows for _, rows in self.pillar_sections),
            )
            digest.update(repr(variants).encode())
            digest.update(self.surface_bends.tobytes())
            for section in self.raised_sections.values():
                digest.update(section.tobytes())
            for starts, _ in self.pillar_sections:
                digest.update(starts.tobytes())
        return digest.hexdigest()[:24]

    def usd_path(self, *, swap_bend_materials: bool = False, prioritize_friction: bool = False):
        directory = Path(tempfile.gettempdir()) / "miislab_race_tracks"
        path = directory / f"recipe-{self._usd_cache_key(swap_bend_materials, prioritize_friction)}.usda"
        if path.is_file():
            return str(path)
        return self._build_usd(path, swap_bend_materials, prioritize_friction)

    def _build_usd(self, path: Path, swap_bend_materials: bool, prioritize_friction: bool):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/RaceTrack")
        stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        materials = {}
        for name, color in COLORS.items():
            mat = UsdShade.Material.Define(stage, f"/RaceTrack/Looks/{name}")
            shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shader"))

            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            phys = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            for attr in (phys.CreateStaticFrictionAttr(), phys.CreateDynamicFrictionAttr()):
                attr.Set(BEND_FRICTION.get(name, 1.0))
            materials[name] = mat

        def make_mesh(name, vertices, indices, material):
            mesh = UsdGeom.Mesh.Define(stage, f"/RaceTrack/{name}")
            mesh.CreatePointsAttr(vertices.astype(np.float32))
            mesh.CreateFaceVertexCountsAttr([3] * len(indices))
            mesh.CreateFaceVertexIndicesAttr(indices.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDisplayColorAttr([COLORS[material]])
            binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
            binding.Bind(materials[material])
            return mesh, binding

        visuals = {name: [] for name in materials}
        for part in self.pieces:
            material = track_material(part.material, swap_bend_materials)
            visuals[material].append(part)
            if part.collision:
                mesh, binding = make_mesh(part.name, part.vertices, part.faces, material)
                mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
                binding.Bind(materials[material], materialPurpose="physics")
                if prioritize_friction or material in BEND_MATERIALS:
                    # Both layouts retain the same priority at each collider. MuJoCo takes
                    # friction from the higher-priority geom when a foot touches the road.
                    mesh.GetPrim().CreateAttribute("mjc:priority", Sdf.ValueTypeNames.Int).Set(1)
        for material, parts in visuals.items():
            if parts:
                vertices, indices = combine_piece_meshes(parts)
                make_mesh("Visual_" + material, vertices, indices, material)
        content = stage.GetRootLayer().ExportToString().encode()
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            source = Path(out.name)
            try:
                out.write(content)
                out.close()
                os.replace(source, path)
            finally:
                source.unlink(missing_ok=True)
        return str(path)
