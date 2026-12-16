"""Sample collision-aware lateral reference paths through the Level 3 pillar rows."""

import numpy as np
import torch

from Miislab_humanoid_gait_RL.assets.race_track import FENCE_INNER_OVERHANG_M, RaceTrack

PILLAR_GUIDANCE_CLEARANCE_M = 0.23
PILLAR_GUIDANCE_TRANSITION_M = 1.5


def _clockwise_section_path(track: RaceTrack, width: float, starts, rows):
    """Build the left route in travel coordinates; its reflection is the right route."""
    wall = width / 2 - FENCE_INNER_OVERHANG_M
    stations = [track.length - starts[-1] - track.pillar_depth - PILLAR_GUIDANCE_TRANSITION_M]
    offsets = [0.0]
    safe = True
    for row_start, row in zip(starts[::-1], rows[::-1], strict=True):
        size, centers = track.pillar_row_geometry(width, row)
        half = size / 2
        # Keep at least the specified clearance on both sides, and stay on this side of the centerline.
        lower = np.maximum(np.r_[-wall, centers + half] + PILLAR_GUIDANCE_CLEARANCE_M, 0.0)
        upper = np.r_[centers - half, wall] - PILLAR_GUIDANCE_CLEARANCE_M
        open_gaps = lower <= upper
        if open_gaps.any():
            # Use the same lateral target in every row, moving only as far as the gap requires.
            target = half + PILLAR_GUIDANCE_CLEARANCE_M
            candidates = np.clip(target, lower[open_gaps], upper[open_gaps])
            offset = candidates[np.abs(candidates - target).argmin()]
        else:
            safe = False
            offset = 0.0
        # Reserve the nominal longitudinal depth of the row, including narrow-track variants.
        stations.extend((track.length - row_start - track.pillar_depth, track.length - row_start))
        offsets.extend((offset, offset))
    stations.append(stations[-1] + PILLAR_GUIDANCE_TRANSITION_M)
    offsets.append(0.0)
    return stations, offsets, safe


class PillarRouteGuidance:
    """Store routes per lane width and sample one side per section on environment reset."""

    def __init__(self, track: RaceTrack, lane_widths, device: torch.device | str):
        widths, width_ids = np.unique(lane_widths, return_inverse=True)
        section_count = len(track.pillar_sections)
        knot_count = 2 * max(len(rows) for _, rows in track.pillar_sections) + 2
        stations = np.empty((len(widths), section_count, knot_count), dtype=np.float32)
        offsets = np.zeros_like(stations)
        safe = np.empty((len(widths), section_count), dtype=bool)
        for width_id, width in enumerate(widths):
            for section_id, (starts, rows) in enumerate(track.pillar_sections):
                path_stations, path_offsets, safe[width_id, section_id] = _clockwise_section_path(
                    track, width, starts, rows
                )
                stations[width_id, section_id].fill(path_stations[-1])
                stations[width_id, section_id, : len(path_stations)] = path_stations
                offsets[width_id, section_id, : len(path_offsets)] = path_offsets
        self._stations = torch.as_tensor(stations, device=device)
        self._offsets = torch.as_tensor(offsets, device=device)
        self._safe = torch.as_tensor(safe, device=device)
        self._width_ids = torch.as_tensor(width_ids, device=device)
        self.route_choices = torch.zeros((len(width_ids), section_count), dtype=torch.long, device=device)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.route_choices[env_ids] = torch.randint(
            2, (len(env_ids), self.route_choices.shape[1]), device=self.route_choices.device
        )

    def sample(self, station: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return path offset, lateral slope and whether guidance covers this station."""
        start = self._stations[self._width_ids, :, 0]
        end = self._stations[self._width_ids, :, -1]
        within = (station[:, None] >= start) & (station[:, None] <= end) & self._safe[self._width_ids]
        section = within.int().argmax(dim=1)
        active = within.any(dim=1)
        stations = self._stations[self._width_ids, section]
        offsets = self._offsets[self._width_ids, section]
        left = ((station[:, None] >= stations).sum(dim=1, keepdim=True) - 1).clamp(0, stations.shape[1] - 2)
        right = left + 1
        start = stations.gather(1, left).squeeze(1)
        span = (stations.gather(1, right).squeeze(1) - start).clamp_min(1e-6)
        t = ((station - start) / span).clamp(0.0, 1.0)
        offset = offsets.gather(1, left).squeeze(1)
        delta = offsets.gather(1, right).squeeze(1) - offset
        side = 1 - 2 * self.route_choices.gather(1, section[:, None]).squeeze(1)
        lateral = offset + delta * t.square() * (3.0 - 2.0 * t)
        slope = delta * 6.0 * t * (1.0 - t) / span
        return (lateral * side).masked_fill(~active, 0.0), (slope * side).masked_fill(~active, 0.0), active
