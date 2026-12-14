"""Generate and validate the all-pillar Level 3 track prototypes."""

from copy import copy

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from .race_track import ALL_PILLAR_SIZE_M, FENCE_INNER_OVERHANG_M, RaceTrack

ALL_PILLAR_TIMEOUT_S = 360
PASSAGE_RADIUS_M = 0.25
BASE_ROW_SPACING_M = 0.95
BASE_COLUMN_SPACING_M = 0.34
SPACING_VARIATION = 0.10
SECTION_END_MARGIN_M = 0.30


def _sample_row(count: int, corridor_center: float, inner_half_width: float, rng: np.random.Generator):
    """Keep a passage while allowing different left/right counts and unequal spacing."""
    half_pillar = ALL_PILLAR_SIZE_M / 2
    outer_center = inner_half_width - half_pillar - 0.055
    passage = PASSAGE_RADIUS_M + half_pillar + 0.055
    limits = ((-outer_center, corridor_center - passage), (corridor_center + passage, outer_center))
    max_spacing = BASE_COLUMN_SPACING_M * (1 + SPACING_VARIATION)
    splits = [
        left
        for left in range(count + 1)
        if all(
            size == 0 or high - low >= (size - 1) * max_spacing
            for (low, high), size in zip(limits, (left, count - left), strict=True)
        )
    ]
    if not splits:
        raise ValueError(f"No room for a row of {count} pillars at corridor offset {corridor_center:.2f} m")
    left = int(rng.choice(splits))
    centers = []
    for (low, high), size in zip(limits, (left, count - left), strict=True):
        if size:
            gaps = BASE_COLUMN_SPACING_M * rng.uniform(1 - SPACING_VARIATION, 1 + SPACING_VARIATION, size - 1)
            offsets = np.r_[0.0, np.cumsum(gaps)]
            centers.extend(rng.uniform(low, high - offsets[-1]) + offsets)
    return tuple(centers)


def _sample_course(track: RaceTrack, rng: np.random.Generator, corridor_offset):
    bounds = np.vstack([*track.raised_sections.values(), track.surface_bends, track.pillar_section_bounds])
    bounds = bounds[bounds[:, 0].argsort()]
    cuts = np.r_[0.5, (bounds[:-1, 1] + bounds[1:, 0]) / 2, track.length - 0.5]
    sections, new_bounds = [], []
    inner_half_width = track.width / 2 - FENCE_INNER_OVERHANG_M
    for (start, end), left, right in zip(bounds, cuts[:-1], cuts[1:], strict=True):
        count = int(rng.integers(3, 6))
        span = max(end - start, 2 * SECTION_END_MARGIN_M + (count - 1) * BASE_ROW_SPACING_M * (1 + SPACING_VARIATION))
        if span > right - left:
            raise ValueError(f"Section at {start:.2f} m has insufficient space for {count} rows")
        section_start = float(np.clip((start + end - span) / 2, left, right - span))
        nominal = (span - 2 * SECTION_END_MARGIN_M) / ((count - 1) * (1 + SPACING_VARIATION))
        gaps = nominal * rng.uniform(1 - SPACING_VARIATION, 1 + SPACING_VARIATION, count - 1)
        offsets = np.r_[0.0, np.cumsum(gaps)]
        stations = section_start + (span - offsets[-1]) / 2 + offsets
        rows = tuple(_sample_row(int(rng.integers(1, 4)), corridor_offset(s), inner_half_width, rng) for s in stations)
        sections.append((stations, rows))
        new_bounds.append((section_start, section_start + span))
    return sections, np.asarray(new_bounds)


def _has_clear_passage(track: RaceTrack, corridor_offset) -> bool:
    """Certify a continuous polygonal path against the actual collider footprints."""
    stations = np.linspace(0.0, track.length, int(np.ceil(track.length / 0.035)) + 1)
    centers, normals = np.stack([track.frame(s) for s in stations]).transpose(1, 0, 2)
    path = centers + corridor_offset(stations)[:, None] * normals
    # Every point on a segment is within half its length of a tested endpoint.
    clearance = PASSAGE_RADIUS_M + 0.5 * np.linalg.norm(np.diff(path, axis=0), axis=1).max()
    tree = cKDTree(path)
    for piece in track.pieces:
        if not piece.name.startswith(("Fence_", "Pillar_")):
            continue
        footprint = piece.vertices[: len(piece.vertices) // 2, :2].astype(np.float32).astype(np.float64)
        center = footprint.mean(axis=0)
        reach = np.linalg.norm(footprint - center, axis=1).max() + clearance
        nearby = tree.query_ball_point(center, reach)
        if not nearby:
            continue
        footprint = footprint[ConvexHull(footprint).vertices]
        edges = np.roll(footprint, -1, axis=0) - footprint
        delta = path[nearby, None] - footprint
        cross = edges[:, 0] * delta[..., 1] - edges[:, 1] * delta[..., 0]
        if (cross >= 0).all(axis=1).any():
            return False
        fraction = np.clip((delta * edges).sum(axis=2) / (edges * edges).sum(axis=1), 0.0, 1.0)
        distance = np.linalg.norm(delta - fraction[..., None] * edges, axis=2)
        if distance.min() < clearance:
            return False
    return True


def make_all_pillar_track(track: RaceTrack, seed: int) -> RaceTrack:
    """Build a seeded prototype and reject layouts without a G1-sized passage."""
    rng = np.random.default_rng(seed)
    variant = copy(track)
    variant.all_pillars = True
    variant.timeout = ALL_PILLAR_TIMEOUT_S
    variant.raised_sections = {}
    variant.surface_bends = np.empty((0, 2))
    failure = "the 0.50 m passage intersects a collider"
    for _ in range(32):
        bias = rng.uniform(-0.12, 0.12)
        amplitude = rng.uniform(0.06, 0.18)
        phase = rng.uniform(0, 2 * np.pi)

        def corridor_offset(station, bias=bias, amplitude=amplitude, phase=phase):
            return bias + amplitude * np.sin((4 * np.pi / track.length) * station + phase)

        try:
            variant.pillar_sections, variant.pillar_section_bounds = _sample_course(track, rng, corridor_offset)
        except ValueError as exc:
            failure = str(exc)
            continue
        variant.__dict__.pop("pieces", None)
        if _has_clear_passage(variant, corridor_offset):
            return variant
        failure = "the 0.50 m passage intersects a collider"
    raise ValueError(f"Could not generate a {track.width:.2f} m all-pillar track (seed {seed}): {failure}")
