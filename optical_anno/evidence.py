"""Photometric evidence for projected sphere-contact boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from calibrate.utils.norm_pipeline import CalibrationSettings, FrameCalibrationData
from optical_anno.background import ContactBackground, mask_overlap, prepare_contact_image
from utils.image_io import validate_linear_rgb


_BAD_SCORE = -np.inf
_ANGLES = np.arange(64, dtype=np.float32) * (2 * np.pi / 64)
_DIRECTIONS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def _sample(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    return cv2.remap(image, points[..., 0], points[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _radial_scores(difference: np.ndarray, mask: np.ndarray,
                   centers: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Score the change in signed radial RGB gradient at each boundary."""
    samples, valid = [], []
    for fraction in (0.5, 0.75, 1.0, 1.25):
        points = centers[:, None, :] + fraction * vectors
        samples.append(_sample(difference, points))
        valid.append(_sample(mask, points) > 0.99)
    direction = (samples[0] - np.roll(samples[0], 32, axis=1)) * 0.5
    curvature = 2 * samples[2] - samples[1] - samples[3]
    values = np.sum(curvature * direction, axis=-1)
    good = valid[0] & np.roll(valid[0], 32, axis=1) & valid[1] & valid[2] & valid[3]
    count = good.sum(axis=1)
    ordered = np.sort(np.where(good, values, np.inf), axis=1)
    ranks = np.arange(values.shape[1])[None, :]
    trim = count // 10
    use = (ranks >= trim[:, None]) & (ranks < (count - trim)[:, None])
    total = np.where(use, ordered, 0).sum(axis=1)
    result = total / np.maximum(count - 2 * trim, 1)
    return np.where(count >= 0.6 * values.shape[1], result * (count / values.shape[1]), _BAD_SCORE)


def _boundary_vectors(center: np.ndarray, boundary: np.ndarray) -> np.ndarray | None:
    """Intersect each image-space ray with the supplied polygon edges."""
    polygon = boundary.astype(np.float32).reshape(-1, 1, 2)
    if cv2.pointPolygonTest(polygon, tuple(center.astype(float)), False) < 0:
        return None
    start = boundary - center
    edge = np.roll(start, -1, axis=0) - start
    directions = _DIRECTIONS[:, None, :]
    denominator = directions[..., 0] * edge[None, :, 1] - directions[..., 1] * edge[None, :, 0]
    safe = np.where(np.abs(denominator) > 1e-8, denominator, 1.0)
    radius = (start[:, 0] * edge[:, 1] - start[:, 1] * edge[:, 0])[None, :] / safe
    along = (start[None, :, 0] * directions[..., 1] - start[None, :, 1] * directions[..., 0]) / safe
    hit = (np.abs(denominator) > 1e-8) & (radius > 0) & (along >= 0) & (along <= 1)
    radius = np.min(np.where(hit, radius, np.inf), axis=1)
    if not np.all(np.isfinite(radius)):
        return None
    return radius[:, None] * _DIRECTIONS


@dataclass(frozen=True)
class ContactEvidence:
    """A coarse seed, dominant color component centroid, and projected contour score.

    Centers and the radius hint use original image pixels.
    """

    seed_px: tuple[float, float]
    radius_hint_px: float
    component_center_px: tuple[float, float]
    diagnostics: dict
    _difference: np.ndarray = field(repr=False)
    _mask: np.ndarray = field(repr=False)
    _center_sigma_px: float | None = field(default=None, repr=False)
    alternate_seed_px: tuple[float, float] | None = None

    def weakest_color_response(self, center_px: tuple[float, float], radius_px: float) -> float:
        """Measure the weaker directional RGB response on a circle around a candidate."""
        points = np.asarray(center_px)[None, None, :] + radius_px * _DIRECTIONS[None]
        colors = _sample(self._difference, points)[0]
        valid = _sample(self._mask, points)[0] > 0.99
        half = len(_DIRECTIONS) // 2
        paired = valid & np.roll(valid, half)
        if paired.sum() < 0.6 * len(_DIRECTIONS):
            return 0.0

        # A bright lobe can score well in one direction while supplying little
        # information perpendicular to it. Opposite differences cancel offsets.
        odd = 0.5 * (colors - np.roll(colors, half, axis=0))
        response = np.linalg.lstsq(_DIRECTIONS[paired], odd[paired], rcond=None)[0]
        return float(np.linalg.svd(response, compute_uv=False)[-1])

    def score_boundary(self, center_px: np.ndarray, boundary_px: np.ndarray, *, use_center_prior: bool = True) -> float:
        center = np.asarray(center_px, dtype=np.float64)
        boundary = np.asarray(boundary_px, dtype=np.float64)
        if (center.shape != (2,) or boundary.ndim != 2 or boundary.shape[1] != 2
                or len(boundary) < 3 or not np.all(np.isfinite(center))
                or not np.all(np.isfinite(boundary))):
            return _BAD_SCORE
        vectors = _boundary_vectors(center, boundary)
        if vectors is None:
            return _BAD_SCORE
        score = float(_radial_scores(self._difference, self._mask, center[None, :], vectors[None, :, :])[0])
        if not score > 0:
            return _BAD_SCORE
        if use_center_prior and self._center_sigma_px is not None:
            displacement = (center - self.seed_px) / self._center_sigma_px
            score *= float(np.exp(-0.5 * np.dot(displacement, displacement)))
        return score


def _contact_evidence(image: np.ndarray, background: ContactBackground,
                      maximum_seed_radius_px: float) -> ContactEvidence:
    """Prepare a photometric seed and score from a pressed linear-RGB frame.

    Coordinates and radius are in original image pixels. The score samples the
    supplied polygon along image rays and measures the change in signed color
    gradients across its boundary. It is maximized by the physical solver.
    """
    image = validate_linear_rgb(image)
    if image.shape != background.linear_rgb.shape:
        raise ValueError('Image shape differs from the batch background')
    try:
        current, region, markers = prepare_contact_image(image, background.scale)
    except (RuntimeError, cv2.error) as error:
        raise ValueError('Rubber region unavailable') from error
    overlap = mask_overlap(region, background.region_mask)
    border = max(2, round(5 * background.scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * border + 1, 2 * border + 1))
    mask = background.interior_mask & cv2.erode(region.astype(np.uint8), kernel).astype(bool)
    if not mask.any():
        raise ValueError('Rubber interior unavailable')
    difference = current - background.linear_rgb
    difference -= np.median(difference[mask], axis=0)
    energy = np.sqrt(np.mean(difference ** 2, axis=2))
    mask_float = mask.astype(np.float32)
    sigma = max(0.8, 4 * background.scale)
    support = cv2.GaussianBlur(mask_float, (0, 0), sigma)
    energy = cv2.GaussianBlur(energy * mask_float, (0, 0), sigma) / np.maximum(support, 1e-6)
    values = energy[mask]
    median = float(np.median(values))
    noise = float(1.4826 * np.median(np.abs(values - median)))
    peak = float(np.percentile(values, 99.5))
    threshold = max(0.012, median + 3 * noise, median + 0.3 * (peak - median))
    if peak <= threshold:
        raise ValueError('Weak contact signal')
    active = ((energy > threshold) & mask).astype(np.uint8)
    radius = max(1, round(5 * background.scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    active = cv2.morphologyEx(active, cv2.MORPH_CLOSE, kernel)
    active &= mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(active, connectivity=8)
    minimum_area = max(25 * background.scale ** 2, 0.001 * np.count_nonzero(mask))
    candidates = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if minimum_area <= area <= 0.3 * np.count_nonzero(mask):
            selected = labels == label
            mass = float(np.maximum(energy[selected] - threshold, 0).sum())
            candidates.append((mass, area, label))
    if not candidates:
        raise ValueError('No compact contact signal')
    candidates.sort(reverse=True)
    _, area, label = candidates[0]
    selected = labels == label
    ys, xs = np.nonzero(selected)
    weights = np.maximum(energy[selected] - threshold, 0)
    center = np.array([np.average(xs, weights=weights), np.average(ys, weights=weights)])
    extent = np.sqrt(area / np.pi)
    offsets = np.linspace(-1.0, 1.0, 17) * max(extent, maximum_seed_radius_px)
    minimum = min(max(2.0, 0.35 * extent), 0.5 * maximum_seed_radius_px)
    radii = np.linspace(minimum, maximum_seed_radius_px, 10)
    xx, yy = np.meshgrid(center[0] + offsets, center[1] + offsets)
    seed_centers = np.repeat(np.column_stack((xx.ravel(), yy.ravel())), len(radii), axis=0)
    radii = np.tile(radii, xx.size)
    vectors = radii[:, None, None] * _DIRECTIONS[None, :, :]
    scores = _opposing_scores(difference, mask_float, seed_centers, vectors)
    best = int(np.argmax(scores))
    if scores[best] <= 0:
        raise ValueError('Weak signed boundary signal')
    return ContactEvidence(
        tuple(float(value) for value in seed_centers[best]), float(radii[best]),
        tuple(map(float, center)),
        dict(region_overlap=overlap, detected_markers=markers, threshold=threshold,
             boundary_score=float(scores[best]), component_area_px=area,
             second_component_ratio=(candidates[1][0] / candidates[0][0] if len(candidates) > 1 else 0.0)),
        difference, mask_float,
    )


def _opposing_scores(difference: np.ndarray, mask: np.ndarray,
                     centers: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Measure whether the RGB transitions on opposite sides support one center."""
    samples, valid = [], []
    for fraction in (0.60, 0.82, 1.25, 1.40):
        points = centers[:, None, :] + fraction * vectors
        samples.append(_sample(difference, points))
        valid.append(_sample(mask, points) > 0.99)
    support = np.logical_and.reduce(valid)
    pairs = support & np.roll(support, len(_DIRECTIONS) // 2, axis=1)
    count = pairs.sum(axis=1)
    inner = 0.5 * (samples[0] + samples[1])
    outer = 0.5 * (samples[2] + samples[3])
    contrast = inner - outer
    opposite = 0.5 * (contrast - np.roll(contrast, len(_DIRECTIONS) // 2, axis=1))
    # For opposing surface tilts the first angular harmonic captures the
    # common direction of the RGB changes, independently in each channel.
    normalizer = 2.0 / np.maximum(count, 1)
    tilt = np.einsum('nac,ad->ncd', opposite * pairs[..., None], _DIRECTIONS) * normalizer[:, None, None]
    boundary_change = 2 * samples[1] - samples[0] - samples[2]
    change = np.einsum('nac,ad->ncd', boundary_change * pairs[..., None], _DIRECTIONS) * normalizer[:, None, None]
    explained = 0.5 * np.sum(tilt ** 2, axis=(1, 2))
    energy = np.sum(opposite ** 2 * pairs[..., None], axis=(1, 2)) / np.maximum(count, 1)
    coherence = np.minimum(explained / np.maximum(energy, 1e-10), 1.0)
    aligned = 0.5 * np.sum(tilt * change, axis=(1, 2))
    coverage = count / len(_DIRECTIONS)
    return np.where(coverage >= 0.75, aligned * coherence * coverage, -np.inf)


def _radius_limit_px(frame: FrameCalibrationData, sphere_radius_mm: float) -> float:
    """Set the scale of coarse circle hypotheses from the current projection."""
    grid = frame.systems.lightfield
    scales = []
    for axis in (0, 1):
        valid = np.moveaxis(grid.valid_mask, axis, 0)
        distance_mm = np.linalg.norm(np.diff(grid.xyz, axis=axis), axis=-1)
        distance_px = np.linalg.norm(np.diff(grid.uv, axis=axis), axis=-1)
        usable = (np.moveaxis(valid[:-1] & valid[1:], 0, axis)
                  & (distance_mm > 1e-8) & (distance_px > 0)
                  & np.isfinite(distance_px) & np.isfinite(distance_mm))
        scales.append(distance_px[usable] / distance_mm[usable])
    pixels_per_mm = np.concatenate(scales)
    if not pixels_per_mm.size:
        raise ValueError('Cannot estimate the projected ball scale')
    return float(sphere_radius_mm * np.percentile(pixels_per_mm, 95))


def _border_alternate(evidence: ContactEvidence) -> tuple[float, float] | None:
    """Keep a second seed when the border clips the dominant color response."""
    center = np.asarray(evidence.component_center_px)
    shift = center - evidence.seed_px
    if np.linalg.norm(shift) <= 0.5 * evidence.radius_hint_px:
        return None

    origin, extent, angle = cv2.minAreaRect(cv2.findNonZero(evidence._mask.astype(np.uint8)))
    cosine, sine = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    axes = np.array([[cosine, sine], [-sine, cosine]])
    from_middle = axes @ (center - origin)
    nearest = np.argmin(0.5 * np.asarray(extent) - np.abs(from_middle))
    outward_shift = (shift @ axes[nearest]) * np.sign(from_middle[nearest])
    if outward_shift <= 0.5 * evidence.radius_hint_px:
        # A shift along the border can follow a bright side lobe of the same contact.
        return None

    vectors = evidence.radius_hint_px * _DIRECTIONS[None]
    score = _opposing_scores(evidence._difference, evidence._mask, center[None], vectors)[0]
    return evidence.component_center_px if not np.isfinite(score) else None


def sphere_evidence(frame: FrameCalibrationData, background: ContactBackground,
                    settings: CalibrationSettings) -> ContactEvidence:
    limit_px = _radius_limit_px(frame, settings.sphere_radius_mm)
    evidence = _contact_evidence(frame.linear_rgb, background, limit_px)
    # The opposing responses locate the center even when their extent includes
    # shading beyond contact. Radius and depth follow the sharper boundary
    # transition, with center movement limited by the localization scale.
    center_sigma_px = 0.2 * limit_px
    diagnostics = dict(evidence.diagnostics, seed_score='opposing_rgb',
                       maximum_seed_radius_px=limit_px, center_sigma_px=center_sigma_px)
    return replace(evidence, diagnostics=diagnostics,
                   _center_sigma_px=center_sigma_px, alternate_seed_px=_border_alternate(evidence))
