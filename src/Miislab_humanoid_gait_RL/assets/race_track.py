"""Metric race centerlines and their shared USD, collision and scanning geometry."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull


class RaceLevel(StrEnum):
    LEVEL1 = "LEVEL1"
    LEVEL2 = "LEVEL2"
    LEVEL3 = "LEVEL3"
    LEVEL4 = "LEVEL4"


MIXED_LEVELS = (RaceLevel.LEVEL3, RaceLevel.LEVEL4)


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
)

# LEVEL4 reproduces stage3.3_huang LEVEL3 (9b87cb1), including the solid collision fences.
LEVEL4_COLORS = dict(COLORS, dirt=(0.18, 0.09, 0.04))
BEND_FRICTION = {"mud": 0.5, "dirt": 1.5}
RAISED_TERRAIN_FRACTIONS = {
    "Hill": (0.08, 0.13),
    "Wave": (0.16, 0.22),
    "Rough": (0.56, 0.59),
    "Stair": (0.62, 0.66),
    "Box": (0.68, 0.71),
}
STAIR_PLATFORM_HEIGHT_M = 0.4455
STAIR_COUNT = 4


@dataclass(frozen=True)
class Piece:
    name: str
    vertices: np.ndarray
    material: str
    collision: bool = True
    visible: bool = True
    convex_top: bool = False

    @cached_property
    def faces(self) -> np.ndarray:
        # On a bend, the two ends of a sloping top can fan out. Match the physics convex hull.
        if not self.convex_top or self.vertices[0, 2] == self.vertices[1, 2]:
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


class RaceTrack:
    surface_height = 0.04
    pillar_depth = 0.32
    pillar_row_spacing = 1.275
    pillar_rows = ((-1, 1), (0,), (-1, 0, 1), (-1, 1), (0,))

    def __init__(self, level=RaceLevel.LEVEL1, width: float | None = None, sprint_length=10.0, oval_length=50.0):
        self.level = RaceLevel(level)
        if width is None:
            width = 3.5 if self.level == RaceLevel.LEVEL4 else 2.5
        self.width = width
        self.timeout = {RaceLevel.LEVEL1: 10, RaceLevel.LEVEL2: 25, RaceLevel.LEVEL3: 40, RaceLevel.LEVEL4: 140}[self.level]
        if not all(math.isfinite(v) and v > 0 for v in (width, sprint_length, oval_length)):
            raise ValueError("Track dimensions must be finite and positive")
        if self.level == RaceLevel.LEVEL1:
            points = np.array([[0.0, 0.0], [sprint_length, 0.0]])
        elif self.level == RaceLevel.LEVEL2:
            radius = oval_length / (4 + 2 * np.pi)
            if radius <= width / 2 + 0.25:
                raise ValueError("Oval inner radius is too small for the lane width")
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
                * (2.5 if self.level == RaceLevel.LEVEL4 else width)
            )
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(anchors, axis=0), axis=1))]
            samples = np.linspace(0, t[-1], 3001)
            points = CubicSpline(t, anchors, axis=0, bc_type="periodic")(samples)
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        self.length = float(oval_length if self.level == RaceLevel.LEVEL2 else distance[-1])
        if self.level == RaceLevel.LEVEL4:
            # Smooth in arc length so widening the lane does not fold the inside fence on tight bends.
            stations = np.linspace(0, self.length, math.ceil(self.length / 0.20) + 1)
            center = np.column_stack([np.interp(stations[:-1], distance, axis) for axis in points.T])
            center = gaussian_filter1d(center, sigma=1.2 / stations[1], axis=0, mode="wrap")
            points = np.vstack((center, center[0])) - center[0]
            smoothed_distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            scale = self.length / smoothed_distance[-1]
            smoothed_distance *= scale
            points *= scale
            right_bend = np.interp(np.interp(t[[3, 8]], samples, distance), stations, smoothed_distance)
            distance = smoothed_distance
        self.stations = np.linspace(0, self.length, math.ceil(self.length / 0.20) + 1)
        self.center = np.column_stack(
            [np.interp(self.stations * distance[-1] / self.length, distance, axis) for axis in points.T]
        )
        self.spacing = float(np.ptp(self.center, axis=0).max() + width + 8)
        start, end = (-1.0, self.length + 1.0) if self.level == RaceLevel.LEVEL1 else (0.0, self.length)
        self._panel_breaks = np.linspace(start, end, math.ceil((end - start) / 1.0) + 1)
        if self.level == RaceLevel.LEVEL4:
            midpoints = (self._panel_breaks[:-1] + self._panel_breaks[1:]) / 2.0
            self.raised_sections = {
                name: self._panel_breaks[np.searchsorted(midpoints, self.length * np.asarray(fractions))]
                for name, fractions in RAISED_TERRAIN_FRACTIONS.items()
            }
            bends = np.stack((self.length * np.array([0.80, 0.94]), right_bend))
            self.surface_bends = self._panel_breaks[np.searchsorted(midpoints, bends)]
            row_centers = self.pillar_row_spacing * (np.arange(len(self.pillar_rows)) - (len(self.pillar_rows) - 1) / 2)
            half_length = row_centers[-1] + self.pillar_depth / 2
            center = min(0.296809 * self.length, self.surface_bends[1, 0] - 1.0 - half_length)
            self.pillar_starts = center + row_centers - self.pillar_depth / 2
            self.pillar_bounds = (self.pillar_starts[0], self.pillar_starts[-1] + self.pillar_depth)

    def frame(self, s):
        if self.level == RaceLevel.LEVEL1:
            return np.array([s, 0.0]), np.array([0.0, 1.0])

        def point(at):
            return np.array([np.interp(at % self.length, self.stations, axis) for axis in self.center.T])

        tangent = point(s + 0.08) - point(s - 0.08)
        return point(s), np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)

    def strip(self, name, a, b, lo, hi, top, material, bottom=0.0, collision=True, visible=True):
        pa, na = self.frame(a)
        pb, nb = self.frame(b)
        xy = np.array([pa + lo * na, pb + lo * nb, pb + hi * nb, pa + hi * na])
        za, zb = np.broadcast_to(top, (2,))
        return Piece(
            name,
            np.vstack([np.column_stack([xy, [za, zb, zb, za]]), np.column_stack([xy, np.full(4, bottom)])]),
            material,
            collision,
            visible,
            self.level == RaceLevel.LEVEL4,
        )

    @cached_property
    def pieces(self):
        pieces = []
        half = self.width / 2

        def add(prefix, *args, **kwargs):
            pieces.append(self.strip(f"{prefix}_{len(pieces)}", *args, **kwargs))

        if self.level == RaceLevel.LEVEL4:
            self._add_level4(add, pieces)
        else:
            self._add_original_course(add, pieces)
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

    def _add_original_course(self, add, pieces):
        half = self.width / 2
        complex_track = self.level == RaceLevel.LEVEL3
        breaks = self._panel_breaks
        rng = np.random.default_rng(42)
        for a, b in zip(breaks[:-1], breaks[1:], strict=False):
            f = (a + b) / (2 * self.length)

            def region(low, high, fraction=f):
                return complex_track and low <= fraction < high

            mud = region(0.80, 0.94)
            add("Surface", a, b, -half, half, 0.04, "mud" if mud else "road", bottom=0.005)
            if region(0.08, 0.13) or region(0.16, 0.22):
                slope = f < 0.15
                low, high = (0.08, 0.13) if slope else (0.16, 0.22)
                edges = np.linspace(a, b, 7)

                def height(s, low=low, high=high, slope=slope):
                    u = np.clip((s / self.length - low) / (high - low), 0, 1)
                    return 0.042 + (0.24 * min(1, 3 * u, 3 * (1 - u)) if slope else 0.14 * np.sin(3 * np.pi * u) ** 2)

                for left_s, right_s in zip(edges[:-1], edges[1:], strict=False):
                    add(
                        "Hill" if slope else "Wave",
                        left_s,
                        right_s,
                        -half,
                        half,
                        (height(left_s), height(right_s)),
                        "obstacle",
                        bottom=0.04,
                    )
            if region(0.56, 0.59) or region(0.68, 0.71):
                rough = f < 0.62
                xs = np.linspace(a, b, 7 if rough else 4)
                ys = np.linspace(-half, half, 14 if rough else 7)
                for left_s, right_s in zip(xs[:-1], xs[1:], strict=False):
                    for y, z in zip(ys[:-1], ys[1:], strict=False):
                        heights = rng.uniform(0.055, 0.16, 2) if rough else rng.choice([0.06, 0.12, 0.20])
                        add("Rough" if rough else "Box", left_s, right_s, y, z, heights, "obstacle", bottom=0.04)
            if region(0.62, 0.66):
                steps = np.linspace(a, b, 4)
                for left_s, right_s in zip(steps[:-1], steps[1:], strict=False):
                    u = np.clip(((left_s + right_s) / (2 * self.length) - 0.62) / 0.04, 0, 1)
                    add(
                        "Stair",
                        left_s,
                        right_s,
                        -half,
                        half,
                        0.045 + 0.065 * min(4, int(min(u, 1 - u) * 12)),
                        "obstacle",
                        bottom=0.04,
                    )
            for side in (-1, 1):
                y = side * (half + 0.06)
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
                    "white" if not mud or len(pieces) % 2 else "road",
                    bottom=0.041,
                    collision=False,
                )
        if complex_track:
            for row, offsets in enumerate(((-0.55, 0.55), (0,), (-0.55, 0.55))):
                for y in offsets:
                    s = 0.28 * self.length + row * 0.95
                    y *= half
                    add("Pillar", s, s + 0.32, y - 0.16, y + 0.16, 1.14, "obstacle", bottom=0.04)

    def _add_level4(self, add, pieces):
        half = self.width / 2
        for panel, (a, b) in enumerate(zip(self._panel_breaks[:-1], self._panel_breaks[1:], strict=True)):
            midpoint = (a + b) / 2
            material = next(
                (name for (lo, hi), name in zip(self.surface_bends, BEND_FRICTION, strict=True) if lo <= midpoint < hi),
                "road",
            )
            terrain = next((name for name, (lo, hi) in self.raised_sections.items() if lo <= midpoint < hi), None)
            add("Surface", a, b, -half, half, self.surface_height, material, bottom=0.005)
            if terrain in ("Hill", "Wave"):
                slope = terrain == "Hill"
                low, high = self.raised_sections[terrain]
                edges = np.linspace(a, b, 7)

                def height(s, low=low, high=high, slope=slope):
                    u = np.clip((s - low) / (high - low), 0, 1)
                    return 0.042 + (0.300 * min(1, 3 * u, 3 * (1 - u)) if slope else 0.175 * np.sin(3 * np.pi * u) ** 2)

                for left_s, right_s in zip(edges[:-1], edges[1:], strict=False):
                    add(
                        "Hill" if slope else "Wave",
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
                        add(terrain, left_s, right_s, y, z, heights, "obstacle", bottom=self.surface_height)
            for side in (-1, 1):
                y = side * (half + 0.06)
                add("Fence", a, b, y - 0.065, y + 0.065, 0.91, "fence", visible=False)
                for z in (0.32, 0.67):
                    add("FenceRail", a, b, y - 0.055, y + 0.055, z + 0.11, "fence", bottom=z, collision=False)
                add("FencePost", a, min(a + 0.10, b), y - 0.065, y + 0.065, 0.91, "fence", collision=False)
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
        self._add_stairs(add)
        half_pillar = self.pillar_depth / 2
        for station, row in zip(self.pillar_starts, self.pillar_rows, strict=True):
            inside_width = self.width - 0.01
            gap = (inside_width - len(row) * self.pillar_depth) / (len(row) + 1)
            offset = (gap + self.pillar_depth) * (len(row) - 1) / 2
            for lateral in np.asarray(row) * offset:
                add(
                    "Pillar",
                    station,
                    station + self.pillar_depth,
                    lateral - half_pillar,
                    lateral + half_pillar,
                    1.14,
                    "obstacle",
                    bottom=self.surface_height,
                )

    def _add_stairs(self, add):
        entry, exit = self.raised_sections["Stair"]
        approach = (exit - entry) / 3
        breaks = [
            self._panel_breaks[(self._panel_breaks >= entry) & (self._panel_breaks <= exit)],
            np.linspace(entry, entry + approach, STAIR_COUNT),
            np.linspace(exit - approach, exit, STAIR_COUNT),
        ]
        edges = np.unique(np.round(np.concatenate(breaks), decimals=10))
        midpoints = (edges[:-1] + edges[1:]) / 2
        distance = np.minimum(midpoints - entry, exit - midpoints)
        levels = np.minimum(1 + np.floor(distance * (STAIR_COUNT - 1) / approach), STAIR_COUNT)
        half = self.width / 2
        for start, end, level in zip(edges[:-1], edges[1:], levels, strict=True):
            height = self.surface_height + STAIR_PLATFORM_HEIGHT_M * level / STAIR_COUNT
            add("Stair", start, end, -half, half, height, "obstacle", bottom=self.surface_height)

    def usd_path(self):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/RaceTrack")
        stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        materials = {}
        colors = LEVEL4_COLORS if self.level == RaceLevel.LEVEL4 else COLORS
        friction = BEND_FRICTION if self.level == RaceLevel.LEVEL4 else {"mud": 0.24}
        for name, color in colors.items():
            mat = UsdShade.Material.Define(stage, f"/RaceTrack/Looks/{name}")
            shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shader"))

            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            phys = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            for attr in (phys.CreateStaticFrictionAttr(), phys.CreateDynamicFrictionAttr()):
                attr.Set(friction.get(name, 1.0))
            materials[name] = mat

        def make_mesh(name, vertices, indices, material):
            mesh = UsdGeom.Mesh.Define(stage, f"/RaceTrack/{name}")
            mesh.CreatePointsAttr(vertices.astype(np.float32))
            mesh.CreateFaceVertexCountsAttr([3] * len(indices))
            mesh.CreateFaceVertexIndicesAttr(indices.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDisplayColorAttr([colors[material]])
            binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
            binding.Bind(materials[material])
            return mesh, binding

        for part in self.pieces:
            if part.collision:
                mesh, binding = make_mesh(part.name, part.vertices, part.faces, part.material)
                mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
                binding.Bind(materials[part.material], materialPurpose="physics")
                if part.material in friction:
                    # MuJoCo chooses the greater friction when geom priorities are equal.
                    mesh.GetPrim().CreateAttribute("mjc:priority", Sdf.ValueTypeNames.Int).Set(1)
        for material in materials:
            visible = [part for part in self.pieces if part.visible and part.material == material]
            if visible:
                vertices, faces = combine_piece_meshes(visible)
                make_mesh("Visual_" + material, vertices, faces, material)
        content = stage.GetRootLayer().ExportToString().encode()
        cache = Path(tempfile.gettempdir()) / "miislab_race_tracks"
        cache.mkdir(exist_ok=True)
        path = cache / (hashlib.sha256(content).hexdigest()[:24] + ".usda")
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
                out.write(content)
            os.replace(out.name, path)
        return str(path)
