"""Estimate a contact center from local signed RGB band ridges."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from optical_anno.evidence import ContactEvidence


_ANGLE_COUNT = 120
_ANGLES = np.arange(_ANGLE_COUNT, dtype=np.float64) * (2 * np.pi / _ANGLE_COUNT)
_DIRECTIONS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


@dataclass(frozen=True)
class ColorBandCenter:
    """A circle fitted to RGB band peaks, in original image pixel coordinates.

    ``radius_px`` is the color-band ridge radius, which can extend beyond the
    contact boundary. ``fit_residual_px`` is the RMS radial residual of the
    accepted peaks. ``angular_coverage`` is the fraction of 24 angular sectors
    occupied by accepted peaks. ``channel_counts`` counts accepted peak samples
    in red, green and blue order.
    """

    center_px: tuple[float, float]
    radius_px: float
    fit_residual_px: float
    angular_coverage: float
    channel_counts: tuple[int, int, int]


def _local_image(evidence: ContactEvidence, center: np.ndarray,
                 radius_limit: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth only valid samples and return their local coordinate offset."""
    difference = np.asarray(evidence._difference)
    mask = np.asarray(evidence._mask)
    if difference.ndim != 3 or difference.shape[2] != 3 or mask.shape != difference.shape[:2]:
        raise ValueError('Contact evidence requires an H x W x 3 residual and an H x W mask')

    height, width = mask.shape
    if radius_limit > np.hypot(height, width):
        raise ValueError('max_radius_px must fit within the image scale')
    reach = 2.8 * radius_limit + 5
    left = max(0, int(np.floor(center[0] - reach)))
    right = min(width, int(np.ceil(center[0] + reach)) + 1)
    top = max(0, int(np.floor(center[1] - reach)))
    bottom = min(height, int(np.ceil(center[1] + reach)) + 1)
    if left >= right or top >= bottom:
        return np.empty((0, 0, 3), np.float32), np.empty((0, 0), np.float32), np.array([left, top])

    crop = difference[top:bottom, left:right].astype(np.float32, copy=False)
    valid = (mask[top:bottom, left:right] > 0.99) & np.isfinite(crop).all(axis=2)
    weight = valid.astype(np.float32)
    sigma = max(0.7, min(1.5, 0.05 * radius_limit))
    support = cv2.GaussianBlur(weight, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    smooth = cv2.GaussianBlur(np.where(valid[..., None], crop, 0), (0, 0), sigma,
                              borderType=cv2.BORDER_CONSTANT)
    smooth /= np.maximum(support[..., None], 1e-6)
    # Do not let interpolation through an invalid marker, saturated or border
    # area create an artificial radial maximum.
    support = np.where(valid, support, 0).astype(np.float32)
    return smooth, support, np.array([left, top], dtype=np.float64)


def _ridge_points(image: np.ndarray, support: np.ndarray, origin: np.ndarray,
                  radius_limit: float) -> tuple[np.ndarray, np.ndarray]:
    """Collect the strongest prominent positive peak per ray and channel."""
    step = max(0.4, radius_limit / 120)
    radii = np.arange(max(2.0, 0.15 * radius_limit), 1.9 * radius_limit + step, step)
    coordinates = origin[None, None, :] + _DIRECTIONS[:, None, :] * radii[None, :, None]
    x = coordinates[..., 0].astype(np.float32)
    y = coordinates[..., 1].astype(np.float32)
    values = cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    valid = cv2.remap(support, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) >= 0.98

    points, channels = [], []
    for direction in range(_ANGLE_COUNT):
        for channel in range(3):
            profile = values[direction, :, channel]
            peaks, _ = find_peaks(profile, prominence=0.003)
            peaks = peaks[(profile[peaks] >= 0.01) & valid[direction, peaks]]
            if not len(peaks):
                continue
            peak = peaks[np.argmax(profile[peaks])]
            points.append(coordinates[direction, peak])
            channels.append(channel)
    return np.asarray(points, dtype=np.float64).reshape(-1, 2), np.asarray(channels, dtype=np.int32)


def _fit_circle(points: np.ndarray, center: np.ndarray,
                radius_limit: float) -> np.ndarray | None:
    if len(points) < 18:
        return None
    displacement = 0.75 * radius_limit
    lower = np.array([*(center - displacement), 0.3 * radius_limit])
    upper = np.array([*(center + displacement), 1.55 * radius_limit])
    initial_radius = np.clip(np.median(np.linalg.norm(points - center, axis=1)),
                             lower[2] + 1e-4, upper[2] - 1e-4)
    result = least_squares(lambda fit: np.linalg.norm(points - fit[:2], axis=1) - fit[2],
                           [*center, initial_radius], bounds=(lower, upper),
                           loss='soft_l1', f_scale=max(1.0, 0.06 * radius_limit),
                           max_nfev=60)
    if (not result.success or np.linalg.norm(result.x[:2] - center) >= displacement
            or result.x[2] <= lower[2] + 0.01 * radius_limit
            or result.x[2] >= upper[2] - 0.01 * radius_limit):
        return None
    return result.x


def _summarize(image: np.ndarray, points: np.ndarray, channels: np.ndarray,
               fit: np.ndarray) -> ColorBandCenter | None:
    residuals = np.linalg.norm(points - fit[:2], axis=1) - fit[2]
    inliers = np.abs(residuals) <= max(2.0, 0.12 * fit[2])
    total_counts = np.bincount(channels, minlength=3)
    points = points[inliers]
    channels = channels[inliers]
    residuals = residuals[inliers]
    if len(points) < 18 or inliers.mean() < 0.4:
        return None
    counts = np.bincount(channels, minlength=3)
    if np.count_nonzero((counts >= 6) & (counts >= 0.5 * total_counts)) < 2:
        return None

    angles = np.mod(np.arctan2(points[:, 1] - fit[1], points[:, 0] - fit[0]), 2 * np.pi)
    sectors = np.unique(np.floor(angles * (24 / (2 * np.pi))).astype(int))
    coverage = len(sectors) / 24
    sorted_angles = np.sort(angles)
    max_gap = np.diff(np.r_[sorted_angles, sorted_angles[0] + 2 * np.pi]).max()
    directions = (points - fit[:2]) / np.linalg.norm(points - fit[:2], axis=1)[:, None]
    singular = np.linalg.svd(directions, compute_uv=False)
    if coverage < 0.42 or max_gap > np.pi or singular[1] / singular[0] < 0.35:
        return None

    x, y = points[:, 0].astype(np.float32), points[:, 1].astype(np.float32)
    colors = cv2.remap(image, x[:, None], y[:, None], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT)[:, 0, :]
    colors /= np.maximum(np.linalg.norm(colors, axis=1, keepdims=True), 1e-6)
    color_spread = np.sqrt(np.mean(np.sum((colors - colors.mean(axis=0)) ** 2, axis=1)))
    if color_spread < 0.12:
        return None

    return ColorBandCenter(
        center_px=(float(fit[0]), float(fit[1])),
        radius_px=float(fit[2]),
        fit_residual_px=float(np.sqrt(np.mean(residuals ** 2))),
        angular_coverage=float(coverage),
        channel_counts=tuple(int(count) for count in counts),
    )


def find_color_band_center(evidence: ContactEvidence, center_px: tuple[float, float],
                           max_radius_px: float) -> ColorBandCenter | None:
    """Estimate a local multicolor ring center from prepared contact evidence.

    ``center_px`` is an initial (x, y) image-pixel location and
    ``max_radius_px`` is the projected physical sphere-radius scale in pixels.
    Color ridges may lie up to 1.55 times that scale from their center. The
    fitted center remains within 0.75 times the scale of the initial location.
    The evidence mask must exclude pixels that should not contribute, including
    any saturated regions. Return ``None`` when a supported multicolor circle
    cannot be established.
    """
    center = np.asarray(center_px, dtype=np.float64)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('center_px must contain two finite coordinates')
    if not np.isfinite(max_radius_px) or max_radius_px < 4:
        raise ValueError('max_radius_px must be finite and at least 4 pixels')

    image, support, offset = _local_image(evidence, center, float(max_radius_px))
    if not image.size:
        return None
    local_center = center - offset
    origin = local_center
    fit = None
    for _ in range(2):
        points, channels = _ridge_points(image, support, origin, float(max_radius_px))
        fit = _fit_circle(points, local_center, float(max_radius_px))
        if fit is None:
            return None
        origin = fit[:2]
    result = _summarize(image, points, channels, fit)
    if result is None:
        return None
    return ColorBandCenter(
        center_px=(result.center_px[0] + float(offset[0]), result.center_px[1] + float(offset[1])),
        radius_px=result.radius_px,
        fit_residual_px=result.fit_residual_px,
        angular_coverage=result.angular_coverage,
        channel_counts=result.channel_counts,
    )
