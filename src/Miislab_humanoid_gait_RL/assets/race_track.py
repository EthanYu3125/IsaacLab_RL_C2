"""Metric race centerlines and their shared USD, collision and scanning geometry."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline


class RaceLevel(StrEnum):
    LEVEL1 = "LEVEL1"
    LEVEL2 = "LEVEL2"
    LEVEL3 = "LEVEL3"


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

TERRAIN_SECTIONS = ("Hill", "Wave", "Rough", "Stair", "Box")
TERRAIN_HEIGHT_SCALES = tuple(step / 100 for step in range(80, 121, 5))


def sample_terrain_profiles(weights: np.ndarray, count: int) -> np.ndarray:
    """Sample distinct clone profiles in rounds using the simulation's seeded NumPy RNG."""
    profiles = np.flatnonzero(weights > 0)
    if count <= len(profiles):
        return np.random.choice(profiles, count, replace=False)
    rounds, remainder = divmod(count, len(profiles))
    return np.concatenate(
        [np.random.permutation(profiles) for _ in range(rounds)]
        + [np.random.choice(profiles, remainder, replace=False)]
    )


@dataclass(frozen=True)
class Piece:
    name: str
    vertices: np.ndarray
    material: str
    collision: bool = True


class RaceTrack:
    surface_height = 0.04
    pillar_depth = 0.32

    def __init__(self, level=RaceLevel.LEVEL1, width=2.5, sprint_length=10.0, oval_length=50.0):
        self.level = RaceLevel(level)
        self.width = width
        self.timeout = {RaceLevel.LEVEL1: 15, RaceLevel.LEVEL2: 50, RaceLevel.LEVEL3: 140}[self.level]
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
            points = CubicSpline(t, anchors, axis=0, bc_type="periodic")(np.linspace(0, t[-1], 3001))
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        self.length = float(oval_length if self.level == RaceLevel.LEVEL2 else distance[-1])
        if self.level == RaceLevel.LEVEL3:
            self.pillar_starts = 0.28 * self.length + 0.95 * np.arange(3)
            self.pillar_offsets = ((-0.55, 0.55), (0.0,), (-0.55, 0.55))
            # Previous three-pillar layout:
            # self.pillar_starts = 0.28 * self.length + 0.95 * np.arange(1, 3)
            # self.pillar_offsets = ((0.0,), (-0.55, 0.55))
            # Previous single-pillar layout:
            # self.pillar_starts = (0.28 * self.length + 0.95,)
            # self.pillar_offsets = ((0.0,),)
        self.stations = np.linspace(0, self.length, math.ceil(self.length / 0.20) + 1)
        self.center = np.column_stack(
            [np.interp(self.stations * distance[-1] / self.length, distance, axis) for axis in points.T]
        )
        self.spacing = float(np.ptp(self.center, axis=0).max() + width + 8)

    def frame(self, s):
        if self.level == RaceLevel.LEVEL1:
            return np.array([s, 0.0]), np.array([0.0, 1.0])

        def point(at):
            return np.array([np.interp(at % self.length, self.stations, axis) for axis in self.center.T])

        tangent = point(s + 0.08) - point(s - 0.08)
        return point(s), np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)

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
        start, end = (-1.0, self.length + 1.0) if self.level == RaceLevel.LEVEL1 else (0.0, self.length)

        def add(prefix, *args, **kwargs):
            pieces.append(self.strip(f"{prefix}_{len(pieces)}", *args, **kwargs))

        # Reuse end cross-sections for watertight joints between neighboring lane panels.
        breaks = np.linspace(start, end, math.ceil((end - start) / 1.0) + 1)
        rng = np.random.default_rng(42)
        for a, b in zip(breaks[:-1], breaks[1:], strict=False):
            f = (a + b) / (2 * self.length)

            def region(low, high, fraction=f):
                return complex_track and low <= fraction < high

            mud = region(0.80, 0.94)
            add("Surface", a, b, -half, half, self.surface_height, "mud" if mud else "road", bottom=0.005)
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
            for s, offsets in zip(self.pillar_starts, self.pillar_offsets, strict=True):
                for y in offsets:
                    y *= half
                    add("Pillar", s, s + self.pillar_depth, y - 0.16, y + 0.16, 1.14, "obstacle", bottom=0.04)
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

    @cached_property
    def terrain_partition(self) -> tuple[list[Piece], dict[str, list[Piece]]]:
        """Separate fixed track pieces from the sections with variable relief."""
        fixed = []
        sections = {name: [] for name in TERRAIN_SECTIONS}
        for part in self.pieces:
            sections.get(part.name.split("_", 1)[0], fixed).append(part)
        return fixed, {name: parts for name, parts in sections.items() if parts}

    def scaled_section(self, name: str, scale: float) -> list[Piece]:
        """Scale relief above the track surface without changing the horizontal geometry."""
        pieces = []
        for part in self.terrain_partition[1][name]:
            vertices = part.vertices.copy()
            vertices[:, 2] = self.surface_height + (vertices[:, 2] - self.surface_height) * scale
            pieces.append(replace(part, vertices=vertices))
        return pieces

    def usd_path(self, pieces: list[Piece] | None = None):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        if pieces is None:
            pieces = self.pieces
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
                attr.Set(0.24 if name == "mud" else 1.0)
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

        for part in pieces:
            if part.collision:
                mesh, binding = make_mesh(part.name, part.vertices, np.asarray(FACES), part.material)
                mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
                binding.Bind(materials[part.material], materialPurpose="physics")
                if part.material == "mud":
                    # MuJoCo chooses the greater friction when geom priorities are equal.
                    mesh.GetPrim().CreateAttribute("mjc:priority", Sdf.ValueTypeNames.Int).Set(1)
        for material in materials:
            vertices = [part.vertices for part in pieces if part.material == material]
            if vertices:
                indices = np.asarray(FACES)[None, :, :] + 8 * np.arange(len(vertices))[:, None, None]
                make_mesh("Visual_" + material, np.concatenate(vertices), indices.reshape(-1, 3), material)
        content = stage.GetRootLayer().ExportToString().encode()
        cache = Path(tempfile.gettempdir()) / "miislab_race_tracks"
        cache.mkdir(exist_ok=True)
        path = cache / (hashlib.sha256(content).hexdigest()[:24] + ".usda")
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
                out.write(content)
            os.replace(out.name, path)
        return str(path)
