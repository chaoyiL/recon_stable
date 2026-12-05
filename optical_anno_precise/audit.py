"""Screen video illumination using geometrically matched non-contact material."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from calibrate.utils.norm_pipeline import contact_core_boundary_px
from optical_anno.background import _normal_grid
from optical_anno.brightness import (
    _LUMA,
    _MIN_CELLS,
    _MIN_NORMAL_DOT,
    _MIN_POINTS,
    _MIN_POINTS_PER_CELL,
    _STEP_WINDOW,
    _STRIDE,
    _assess_session,
)
from utils.sphere_geometry import sphere_silhouette_uv
from utils.surface_projection import project_points
from utils.surface_sampling import sample_linear_rgb_to_surface, sample_mask_to_surface


@dataclass(frozen=True)
class LightSample:
    xyz: np.ndarray
    normals: np.ndarray
    rgb: np.ndarray
    outside: np.ndarray
    cells: np.ndarray


def sample_light(record: dict) -> LightSample:
    """Sample the same fixed material nodes as the existing light audit."""
    frame = record['frame']
    grid = frame.systems.lightfield
    normals, normal_valid = _normal_grid(frame)
    image = frame.linear_rgb
    photo = frame.surface_mask & ~frame.marker_image_mask & np.all(image < 1, axis=-1)
    rgb = sample_linear_rgb_to_surface(image, grid.uv, photo)
    outside = ~record['contact_exclusion_image_mask']
    valid = rgb.valid & normal_valid & sample_mask_to_surface(outside, grid.uv)
    step = np.s_[::_STRIDE, ::_STRIDE]
    st = np.clip(np.nan_to_num(grid.st[step]), 0, 1)
    # The original review uses a 4 × 4 partition of the common material chart.
    cells = np.minimum(np.floor(st * 4).astype(np.int32), 3).reshape(-1, 2)
    return LightSample(
        grid.xyz[step].astype(np.float32).reshape(-1, 3), normals[step].reshape(-1, 3),
        rgb.values[step].reshape(-1, 3), valid[step].ravel(), cells[:, 0] * 4 + cells[:, 1],
    )


def _matched_pairs(samples: list[LightSample]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = len(samples)
    distances = np.full((size, size, 4), np.nan, np.float32)
    counts = np.zeros((size, size), np.int32)
    regions = np.zeros((size, size), np.uint8)
    for i, j in combinations(range(size), 2):
        first, second = samples[i], samples[j]
        mask = first.outside & second.outside
        if np.count_nonzero(mask) < _MIN_POINTS:
            continue
        mask &= ((np.sum((first.xyz - second.xyz) ** 2, axis=1) <= 1.0)
                 & (np.sum(first.normals * second.normals, axis=1) >= _MIN_NORMAL_DOT))
        count = np.count_nonzero(mask)
        if count < _MIN_POINTS:
            continue
        coverage = np.count_nonzero(np.bincount(first.cells[mask], minlength=16) >= _MIN_POINTS_PER_CELL)
        if coverage < _MIN_CELLS:
            continue
        a, b = first.rgb[mask], second.rgb[mask]
        a = np.column_stack((a @ _LUMA, a))
        b = np.column_stack((b @ _LUMA, b))
        baseline = np.median((a + b) / 2, axis=0)
        delta = np.divide(100 * np.median(b - a, axis=0), baseline,
                          out=np.full(4, np.nan, np.float32), where=baseline > 1e-8)
        distances[j, i] = delta
        distances[i, j] = -delta
        counts[i, j] = counts[j, i] = count
        regions[i, j] = regions[j, i] = coverage
    return distances, counts, regions


def audit_light(samples: dict[str, LightSample], exclusion_margin_px: int) -> dict[str, dict]:
    """Apply the prior temporal brightness audit to luminance and linear RGB."""
    keys = list(samples)
    if not keys:
        return {}
    distances, counts, regions = _matched_pairs(list(samples.values()))
    results = {key: {} for key in keys}
    for channel, label in enumerate(('luminance', 'red', 'green', 'blue')):
        peers = {
            key: [
                dict(image=keys[j], matching_points=int(counts[i, j]), material_regions=int(regions[i, j]),
                     relative_difference_pct=float(distances[i, j, channel]))
                for j in np.flatnonzero(np.isfinite(distances[i, :, channel]))
            ]
            for i, key in enumerate(keys)
        }
        assessed = _assess_session(keys, peers, exclusion_margin_px)
        for key, row in assessed.items():
            peer_rows = row.pop('peers')
            # Keep the strongest signed comparisons for review, with the full peer count in the summary.
            row['evidence'] = sorted(peer_rows, key=lambda a: (
                -abs(a['relative_difference_pct']), -a['material_regions'], -a['matching_points'],
            ))[:_STEP_WINDOW]
            results[key][label] = row
    for row in results.values():
        outcomes = {value['outcome'] for value in row.values()}
        row['outcome'] = ('suspect' if 'suspect' in outcomes
                          else 'supported' if 'supported' in outcomes else 'insufficient')
    return results


def write_preview(record: dict, path: Path, *, core_fraction: float | None = None) -> None:
    """Overlay the measured ball, geometric contact boundary, and rigid-conforming core."""
    frame = record['frame']
    image = cv2.imread(str(frame.source_image), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f'读取审核原图失败：{frame.source_image}')
    silhouette = sphere_silhouette_uv(record['sphere_center_xyz'], record['sphere_radius_mm'], frame.camera)
    cv2.polylines(image, [np.rint(silhouette).astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA)
    outline = record['contact_outline']
    if len(outline):
        cv2.polylines(image, [np.rint(outline).astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA)
    core_depth = record.get('core_normalization_depth_mm')
    if (core_fraction is not None and core_fraction < 1.0
            and record.get('contact_status') == 'contact' and core_depth is not None):
        anchor_uv, visible = project_points(
            np.asarray(record['nearest_surface_point_xyz'], np.float64)[None], frame.camera,
        )
        if visible[0]:
            signed_distance = float(record['center_signed_distance_mm'])
            side = 1 if record.get('sphere_side') == 'positive_normal' else -1
            center_side = side if signed_distance >= 0 else -side
            try:
                core_outline = contact_core_boundary_px(
                    frame, anchor_uv[0], float(core_depth), float(record['sphere_radius_mm']),
                    center_side, core_fraction,
                )
            except ValueError:
                core_outline = np.empty((0, 2), np.float64)
            if len(core_outline):
                cv2.polylines(image, [np.rint(core_outline).astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), image):
        raise OSError(f'写入审核图失败：{path}')
