"""Eight-ray RGB2Normal scoring on a calibrated sphere imprint."""

from dataclasses import dataclass

import numpy as np


RAY_NAMES = ('E', 'SE', 'S', 'SW', 'W', 'NW', 'N', 'NE')


@dataclass(frozen=True)
class RayFit:
    direction: str
    selected_points: int
    tilt_bins: int
    tilt_span_degrees: float | None = None
    r_squared: float | None = None
    rgb_per_degree: float | None = None


def score_rays(
    uv: np.ndarray, center_px: np.ndarray, tilt_degrees: np.ndarray, delta_rgb: np.ndarray,
    *, tilt_edges: np.ndarray, half_width_px: float, minimum_bins: int,
) -> list[RayFit]:
    """Fit tilt to PC1 per half-ray, giving each occupied inclination bin equal weight.

    Inputs select the same valid points. UV is N×2 in original camera pixels,
    tilt is N in degrees around the contact-center base normal, and color is N×3
    signed linear RGB. Angle bin medians reduce local grid density differences.
    """
    offsets = np.asarray(uv, np.float64) - center_px
    tilt = np.asarray(tilt_degrees, np.float64)
    colors = np.asarray(delta_rgb, np.float64)
    if offsets.shape != (len(tilt), 2) or colors.shape != (len(tilt), 3) or tilt.ndim != 1:
        raise ValueError('Expected aligned UV, tilt and RGB rows')
    if not (np.isfinite(offsets).all() and np.isfinite(tilt).all() and np.isfinite(colors).all()):
        raise ValueError('Ray scoring requires finite samples')
    bins = np.searchsorted(tilt_edges, tilt, side='right') - 1
    bins[tilt == tilt_edges[-1]] = len(tilt_edges) - 2
    in_range = (bins >= 0) & (bins < len(tilt_edges) - 1)
    results = []
    for index, name in enumerate(RAY_NAMES):
        angle = index * np.pi / 4
        along = offsets @ np.array([np.cos(angle), np.sin(angle)])
        across = offsets @ np.array([-np.sin(angle), np.cos(angle)])
        selected = in_range & (along > 0) & (np.abs(across) <= half_width_px)
        used = np.unique(bins[selected])
        count = int(selected.sum())
        if len(used) < minimum_bins:
            results.append(RayFit(name, count, len(used)))
            continue

        bin_masks = [selected & (bins == value) for value in used]
        ray_tilt = np.array([np.median(tilt[mask]) for mask in bin_masks])
        ray_color = np.stack([np.median(colors[mask], axis=0) for mask in bin_masks])
        centered = ray_color - ray_color.mean(axis=0)
        _, singular, directions = np.linalg.svd(centered, full_matrices=False)
        span = float(np.ptp(ray_tilt))
        if singular[0] <= 1e-12 or span <= 1e-12:
            results.append(RayFit(name, count, len(used), span))
            continue

        projection = centered @ directions[0]
        angle_offset = ray_tilt - ray_tilt.mean()
        covariance = float(projection @ angle_offset)
        tilt_ss = float(angle_offset @ angle_offset)
        # R² and response magnitude are invariant to the sign chosen by PCA.
        score = float(np.clip(covariance ** 2 / (singular[0] ** 2 * tilt_ss), 0, 1))
        results.append(RayFit(name, count, len(used), span, score, abs(covariance) / tilt_ss))
    return results
