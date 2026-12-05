"""Cross detection, candidate visualization, and conservative grid acquisition."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import sys

import cv2
import numpy as np

try:
    from . import _marker_native
except ImportError:  # Direct execution from this directory.
    import _marker_native

try:
    from utils.color_difference import bgr8_to_linear_rgb
    from utils.image_io import (
        linear_rgb_to_bgr8, linear_rgb_to_tracking_bgr8, load_linear_image,
        validate_linear_rgb,
    )
except ModuleNotFoundError:  # Direct script execution puts this directory first.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from utils.color_difference import bgr8_to_linear_rgb
    from utils.image_io import (
        linear_rgb_to_bgr8, linear_rgb_to_tracking_bgr8, load_linear_image,
        validate_linear_rgb,
    )

LOCAL_BLOCK_SIZE = 15
LOCAL_THRESHOLD_C = 15
MIN_PEAK_CONTRAST = 60
MIN_AREA = 3
MAX_AREA = 300
MIN_WIDTH = 2
MAX_WIDTH = 30
MIN_HEIGHT = 2
MAX_HEIGHT = 30


def _has_four_cross_arms(points, center):
    """Require four supported arms for a recovered fragmented cross."""
    dx, dy = (points - center).T
    for angle in range(0, 90, 15):
        theta = np.deg2rad(angle)
        along = dx * np.cos(theta) + dy * np.sin(theta)
        across = -dx * np.sin(theta) + dy * np.cos(theta)
        # Four 45-degree sectors represent a pair of perpendicular strokes.
        limit = np.tan(np.pi / 8)
        arms = (
            np.count_nonzero((along >= 2) & (np.abs(across) <= limit * along)),
            np.count_nonzero((along <= -2) & (np.abs(across) <= -limit * along)),
            np.count_nonzero((across >= 2) & (np.abs(along) <= limit * across)),
            np.count_nonzero((across <= -2) & (np.abs(along) <= -limit * across)),
        )
        if min(arms) >= 3:
            return True
    return False


def _has_cross_indents(component):
    """Require two concave notches, tolerating a missing arm and rotation."""
    contours, _ = cv2.findContours(component.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours or len(contours[0]) < 4:
        return False
    hull = cv2.convexHull(contours[0], returnPoints=False)
    if hull is None or len(hull) < 3:
        return False
    try:
        defects = cv2.convexityDefects(contours[0], hull)
    except cv2.error:
        return False  # Self-intersecting contours do not define reliable notches.
    # OpenCV stores notch depth in fixed-point pixels with 8 fractional bits.
    return defects is not None and np.count_nonzero(defects.reshape(-1, 4)[:, 3] >= 256) >= 2


def _component_candidates(binary, contrast, roi_rect, *, feature_cache=None):
    x, y, w, h = map(int, roi_rect)
    crop = binary[y:y+h, x:x+w].copy()
    # Foreground pixels bound the number of labels, including provisional labels.
    # Keep one additional label for background; otherwise OpenCV needs CV_32S.
    use_u16 = cv2.countNonZero(crop) < np.iinfo(np.uint16).max
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        crop, connectivity=8, ltype=cv2.CV_16U if use_u16 else cv2.CV_32S)
    left, top, width, height, area = stats.T
    keep = ((area >= MIN_AREA) & (area <= MAX_AREA)
            & (width >= MIN_WIDTH) & (width <= MAX_WIDTH)
            & (height >= MIN_HEIGHT) & (height <= MAX_HEIGHT)
            & (left > 0) & (top > 0) & (left + width < w) & (top + height < h))
    keep[0] = False
    candidates = np.flatnonzero(keep)
    widths, heights, areas = width[candidates], height[candidates], area[candidates]
    ratios = widths / heights
    fill = areas / (widths * heights)
    candidates = candidates[(ratios >= 0.15) & (ratios <= 6.0) & (fill <= 0.8)]
    native = None
    if (contrast.ndim == 2 and contrast.shape == binary.shape
            and x >= 0 and y >= 0 and x + w <= binary.shape[1] and y + h <= binary.shape[0]):
        native = _marker_native.component_stats(labels, stats, contrast, x, y, candidates)
    centers, debug, components = [], [], []
    for index, label in enumerate(candidates):
        left, top, width, height, area = map(int, stats[label])
        if native is None:
            component = labels[top:top+height, left:left+width] == label
        else:
            masks, points, sums, mask_offsets, point_offsets = native
            begin = mask_offsets[index]
            component = masks[begin:begin + width*height].view(bool).reshape(height, width)
        # A component fully inside the ROI has the same pixels and contrast in
        # every ROI containing it; the per-ROI border and size checks still run.
        key = (x+left, y+top, width, height, component.tobytes())
        if feature_cache is not None and key in feature_cache:
            feature = feature_cache[key]
        else:
            if native is None:
                patch = contrast[y+top:y+top+height, x+left:x+left+width]
                peak = float(patch[component].max())
            else:
                peak = float(sums[index, 0])
            if peak < MIN_PEAK_CONTRAST or not _has_cross_indents(component):
                feature = None
            else:
                if native is None:
                    yy, xx = np.nonzero(component)
                    weights = patch[component].astype(float)
                    cx = x + left + float(np.average(xx, weights=weights))
                    cy = y + top + float(np.average(yy, weights=weights))
                    component_points = np.column_stack((xx+x+left, yy+y+top))
                else:
                    _, total, sumx, sumy = map(int, sums[index])
                    cx = x + left + float(sumx / total)
                    cy = y + top + float(sumy / total)
                    begin = point_offsets[index]
                    component_points = points[begin:begin + area]
                info = dict(area=area, width=width, height=height, peak_contrast=peak,
                            center=(cx, cy), bbox=(x+left, y+top, width, height))
                feature = cx, cy, component_points, info
            if feature_cache is not None:
                feature_cache[key] = feature
        if feature is None:
            continue
        cx, cy, component_points, info = feature
        centers.append([cx, cy])
        components.append(component_points)
        debug.append(info)
    if len(debug) >= 8:
        sizes = np.asarray([(item["width"], item["height"]) for item in debug], dtype=float)
        min_size = np.maximum((MIN_WIDTH, MIN_HEIGHT), 0.5 * np.median(sizes, axis=0))
        keep = np.all(sizes >= min_size, axis=1)
        centers = np.asarray(centers, dtype=float)[keep].tolist()
        debug = [item for item, accepted in zip(debug, keep) if accepted]
        components = [item for item, accepted in zip(components, keep) if accepted]
    return np.asarray(centers, dtype=float).reshape(-1, 2), crop, debug, components


def _fragmented_cross(component, binary, contrast):
    """Recover only short gaps between four supported arms of a dark cross."""
    points = component[binary[component[:, 1], component[:, 0]] != 0]
    if len(points) < MIN_AREA:
        return None
    lo, hi = points.min(axis=0), points.max(axis=0)
    width, height = (hi - lo + 1).tolist()
    if not 0.5 <= width / height <= 2:
        return None
    mask = np.zeros((height, width), np.uint8)
    mask[points[:, 1]-lo[1], points[:, 0]-lo[0]] = 1
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 3 or np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= 2) < 2:
        return None
    weights = contrast[points[:, 1], points[:, 0]].astype(float)
    if weights.sum() == 0:
        return None
    center = np.average(points, axis=0, weights=weights)
    if not _has_four_cross_arms(points, center):
        return None
    info = dict(area=len(points), width=width, height=height,
                peak_contrast=float(weights.max()), center=tuple(center),
                bbox=(int(lo[0]), int(lo[1]), width, height))
    return center, info, points


class _ComponentAnalysis:
    """Keep whole-image filters and ROI-specific component results for one channel."""

    def __init__(self, gray):
        self.gray = gray
        self.binary = None
        self.contrast = None
        self.closed = None
        self.regions = {}
        self.features = {}

    def prepare(self):
        """Compute whole-frame filters once; ROI-specific work remains separate."""
        if self.binary is not None:
            return
        gray = self.gray
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
            LOCAL_BLOCK_SIZE, LOCAL_THRESHOLD_C,
        )
        contrast = cv2.morphologyEx(
            gray, cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        )
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        self.binary, self.contrast, self.closed = binary, contrast, closed

    def analyze(self, roi_rect):
        x, y, w, h = map(int, roi_rect)
        roi = (x, y, w, h)
        gray = self.gray
        if x < 0 or y < 0 or w < 3 or h < 3 or x + w > gray.shape[1] or y + h > gray.shape[0]:
            raise ValueError("ROI must be a positive rectangle inside the image")
        if roi in self.regions:
            return self.regions[roi]
        self.prepare()
        binary, contrast = self.binary, self.contrast
        centers, crop, debug, components = _component_candidates(
            binary, contrast, roi, feature_cache=self.features)

        # Connected components and size filtering remain ROI-specific. Closing
        # proposes connections; returned marker pixels use the original binary.
        _, _, _, proposals = _component_candidates(
            self.closed, contrast, roi, feature_cache=self.features)
        accepted_pixels = np.zeros(gray.shape, np.bool_)
        for component in components:
            accepted_pixels[component[:, 1], component[:, 0]] = True
        for component in proposals:
            if accepted_pixels[component[:, 1], component[:, 0]].any():
                continue
            recovered = _fragmented_cross(component, binary, contrast)
            if recovered is None:
                continue
            center, info, points = recovered
            if len(centers) and np.any(np.linalg.norm(centers-center, axis=1)
                                       < max(3., .5 * min(info["width"], info["height"]))):
                continue
            centers = np.vstack((centers, center))
            debug.append(info)
            components.append(points)
            accepted_pixels[points[:, 1], points[:, 0]] = True
        result = centers, crop, debug, components
        self.regions[roi] = result
        return result


def prepare_marker_channel(gray, *, full_frame=False):
    """Preprocess an immutable H x W uint8 channel independently of a frame cache.

    ``full_frame=True`` also detects components for the whole image. The result
    may be merged into its frame cache after the worker finishes.
    """
    prepared = _ComponentAnalysis(gray)
    prepared.prepare()
    if full_frame:
        height, width = gray.shape
        prepared.analyze((0, 0, width, height))
    return prepared


class MarkerFrameCache:
    """Reusable marker preprocessing for one immutable H x W BGR8 frame.

    Create a fresh instance for each image. The BGR array and arrays returned by
    its channel properties must remain unchanged while the cache is in use.
    """

    def __init__(self, tracking_bgr):
        self.tracking_bgr = tracking_bgr
        self.gray = cv2.cvtColor(tracking_bgr, cv2.COLOR_BGR2GRAY)
        self._gray_components = _ComponentAnalysis(self.gray)
        self._strongest_channel = None
        self._strongest_components = None

    @classmethod
    def from_linear_rgb(cls, frame_linear_rgb):
        return cls(linear_rgb_to_tracking_bgr8(frame_linear_rgb))

    @property
    def strongest_channel(self):
        if self._strongest_channel is None:
            if self.tracking_bgr.dtype == np.uint8 and self.tracking_bgr.shape[2] == 3:
                blue, green, red = cv2.split(self.tracking_bgr)
                self._strongest_channel = cv2.max(cv2.max(blue, green), red)
            else:
                self._strongest_channel = self.tracking_bgr.max(axis=2)
            self._strongest_components = _ComponentAnalysis(self._strongest_channel)
        return self._strongest_channel

    def merge_preprocessed(self, prepared):
        """Merge completed work for this cache's gray or strongest channel.

        Call after the worker has finished and while this cache is otherwise idle.
        The channel passed to ``prepare_marker_channel`` must be the same object
        as ``gray`` or ``strongest_channel`` on this cache.
        """
        if not isinstance(prepared, _ComponentAnalysis) or prepared.binary is None:
            raise ValueError("prepared must be a completed marker channel")
        if prepared.gray is self.gray:
            target = self._gray_components
        elif prepared.gray is self._strongest_channel and self._strongest_channel is not None:
            target = self._strongest_components
        else:
            raise ValueError("prepared channel must belong to this frame cache")
        if target is prepared:
            return
        if target.binary is None:
            target.binary, target.contrast, target.closed = (
                prepared.binary, prepared.contrast, prepared.closed)
        for key, feature in prepared.features.items():
            target.features.setdefault(key, feature)
        for key, result in prepared.regions.items():
            target.regions.setdefault(key, result)

    def _components_for(self, gray):
        if gray is self.gray:
            return self._gray_components
        if gray is self._strongest_channel:
            return self._strongest_components
        return _ComponentAnalysis(gray)


def _resolve_frame_cache(frame_linear_rgb, tracking_bgr, frame_cache):
    if frame_cache is None:
        if tracking_bgr is None:
            tracking_bgr = linear_rgb_to_tracking_bgr8(frame_linear_rgb)
        return MarkerFrameCache(tracking_bgr)
    if tracking_bgr is not None and tracking_bgr is not frame_cache.tracking_bgr:
        raise ValueError("tracking_bgr must be the frame cache's tracking image")
    return frame_cache


def _analyze_components(gray, roi_rect, *, component_cache=None):
    """Find crosses, retaining original foreground pixels across small gaps."""
    if component_cache is None:
        component_cache = _ComponentAnalysis(gray)
    return component_cache.analyze(roi_rect)


def _detect_components(gray, roi_rect, *, component_cache=None):
    return _analyze_components(gray, roi_rect, component_cache=component_cache)[:3]


@dataclass(frozen=True)
class InnerRegion:
    roi: tuple[int, int, int, int]
    contour: np.ndarray
    mask: np.ndarray
    marker_mask: np.ndarray


def _marker_edge_margin(diagnostics):
    """Return one typical marker dimension as a frame-edge safety margin."""
    if len(diagnostics) < 8:
        return None
    sizes = np.asarray(
        [(item["width"], item["height"]) for item in diagnostics], dtype=float
    )
    return int(np.ceil(np.median(sizes, axis=0).max()))


def filter_centers_by_mask(centers, diagnostics, allowed_mask):
    """Keep candidates whose centers lie inside an allowed image mask."""
    centers = np.asarray(centers, dtype=float).reshape(-1, 2)
    mask = np.asarray(allowed_mask, dtype=bool)
    if len(diagnostics) != len(centers):
        raise ValueError("Candidate diagnostics must match candidate centers")
    pixels = np.rint(centers).astype(int)
    inside = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 0] < mask.shape[1])
        & (pixels[:, 1] < mask.shape[0])
    )
    keep = np.zeros(len(centers), dtype=bool)
    indices = np.flatnonzero(inside)
    keep[indices] = mask[pixels[indices, 1], pixels[indices, 0]]
    return centers[keep], [item for item, accepted in zip(diagnostics, keep) if accepted]


@lru_cache(maxsize=None)
def _marker_inset_kernel(margin):
    yy, xx = np.ogrid[-margin:margin+1, -margin:margin+1]
    return ((xx * xx + yy * yy) <= margin * margin).astype(np.uint8)


def _marker_search_mask(frame_mask, diagnostics, *, mask_cache=None):
    """Keep marker centers one typical marker width inside the frame."""
    margin = _marker_edge_margin(diagnostics)
    if margin is None:
        return None
    key = (margin, frame_mask.tobytes()) if mask_cache is not None else None
    if mask_cache is not None and key in mask_cache:
        return mask_cache[key]
    mask = np.asarray(frame_mask, dtype=np.uint8)
    x, y, width, height = cv2.boundingRect(mask)
    result = np.zeros(mask.shape, dtype=bool)
    if width and height:
        # A zero-pixel halo retains the nearest excluded pixel around the inset.
        x0, y0 = max(x - 1, 0), max(y - 1, 0)
        x1 = min(x + width + 1, mask.shape[1])
        y1 = min(y + height + 1, mask.shape[0])
        crop = mask[y0:y1, x0:x1]
        # A disk erosion excludes exactly the pixels whose Euclidean distance
        # to a zero pixel is at most the integer margin. OpenCV ignores pixels
        # beyond the image for both operations. On 12 real 640x480 frames,
        # erosion was faster through radius 12; at 15 it was slower.
        if 0 <= margin <= 12:
            result[y0:y1, x0:x1] = cv2.erode(crop, _marker_inset_kernel(margin)) != 0
        else:
            distance = cv2.distanceTransform(crop, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            result[y0:y1, x0:x1] = distance > margin
    if mask_cache is not None:
        mask_cache[key] = result
    return result


def _matching_frame_mask_full(gray, threshold, seed, bounds):
    """Return a closed dark-frame hole matching the seed, if one exists."""
    binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    seed_area = int(seed.sum())
    x, y, w, h = bounds
    dx, dy = max(8, 0.1 * w), max(8, 0.1 * h)
    matches = []
    for index, candidate in enumerate(contours):
        if hierarchy[0, index, 3] < 0:
            continue
        area = cv2.contourArea(candidate)
        if not 0.96 * seed_area <= area <= 1.35 * seed_area:
            continue
        cx, cy, cw, ch = cv2.boundingRect(candidate)
        if (cx < x - dx or cy < y - dy
                or cx + cw > x + w + dx or cy + ch > y + h + dy):
            continue
        mask = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(mask, [candidate], -1, 1, cv2.FILLED)
        overlap = np.count_nonzero(seed & mask)
        # Reject a frame break that leaks into the bright surroundings.
        if overlap >= 0.98 * seed_area:
            matches.append((overlap / int(mask.sum()), mask))
    return max(matches, key=lambda item: item[0])[1] if matches else None


def _matching_frame_mask(gray, threshold, seed, bounds):
    """Find a matching frame inside the bounds allowed by its geometric test."""
    x, y, w, h = bounds
    dx, dy = max(8, 0.1 * w), max(8, 0.1 * h)
    # Closing expands the dependency by two kernel radii; contours need one
    # additional exterior pixel. At image edges, keep the original boundary.
    halo = 2 * (5 // 2) + 1
    x0 = max(0, math.floor(x - dx) - halo)
    y0 = max(0, math.floor(y - dy) - halo)
    x1 = min(gray.shape[1], math.ceil(x + w + dx) + halo)
    y1 = min(gray.shape[0], math.ceil(y + h + dy) + halo)
    binary = cv2.threshold(gray[y0:y1, x0:x1], threshold, 255, cv2.THRESH_BINARY_INV)[1]
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, hierarchy = cv2.findContours(
        closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE, offset=(x0, y0))
    if hierarchy is None:
        return None
    seed_area = int(seed.sum())
    seed_crop = seed[y0:y1, x0:x1]
    matches = []
    for index, candidate in enumerate(contours):
        if hierarchy[0, index, 3] < 0:
            continue
        area = cv2.contourArea(candidate)
        if not 0.96 * seed_area <= area <= 1.35 * seed_area:
            continue
        cx, cy, cw, ch = cv2.boundingRect(candidate)
        if (cx < x - dx or cy < y - dy
                or cx + cw > x + w + dx or cy + ch > y + h + dy):
            continue
        mask = np.zeros(closed.shape, np.uint8)
        cv2.drawContours(mask, [candidate], -1, 1, cv2.FILLED, offset=(-x0, -y0))
        overlap = np.count_nonzero(seed_crop & mask)
        if overlap >= 0.98 * seed_area:
            matches.append((overlap / int(mask.sum()), mask))
    if not matches:
        return None
    best = max(item[0] for item in matches)
    if sum(score == best for score, _ in matches) > 1:
        return _matching_frame_mask_full(gray, threshold, seed, bounds)
    result = np.zeros(gray.shape, np.uint8)
    result[y0:y1, x0:x1] = max(matches, key=lambda item: item[0])[1]
    return result


def _refine_inner_contour_full(gray, contour):
    """Trace the dark frame around a candidate without filling real concavities.

    The candidate may exclude dark paper connected to the frame in an Otsu
    threshold. Estimate the frame and paper levels near that candidate and
    search for a lower threshold that still forms a closed, matching frame.
    """
    seed = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(seed, [contour], -1, 1, cv2.FILLED)
    near = np.ones((7, 7), np.uint8)
    far = np.ones((21, 21), np.uint8)
    outside = (cv2.dilate(seed, near) != 0) & (seed == 0)
    inside = (cv2.erode(seed, near) != 0) & (cv2.erode(seed, far) == 0)
    if outside.any() and inside.any():
        frame_level = float(np.median(gray[outside]))
        paper_level = float(np.percentile(gray[inside], 10))
        if paper_level - frame_level >= 8:
            for fraction in (0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.95):
                threshold = frame_level + fraction * (paper_level - frame_level)
                match = _matching_frame_mask(gray, threshold, seed, cv2.boundingRect(contour))
                if match is not None:
                    seed = match
                    break

    # OpenCV's hole contour includes the adjacent foreground pixel. Removing
    # that pixel keeps the returned interior on the paper side of the frame.
    seed = cv2.erode(seed, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
    return contour, mask.astype(bool)


def _padded_bounds(shape, rect, pad):
    x, y, width, height = rect
    return (max(0, x - pad), max(0, y - pad),
            min(shape[1], x + width + pad), min(shape[0], y + height + pad))


def _histogram_quantile(gray, include, quantile):
    histogram = cv2.calcHist([gray], [0], include, [256], [0, 256]).reshape(-1)
    cumulative = np.cumsum(histogram, dtype=np.int64)
    count = int(cumulative[-1])
    rank = (count - 1) * quantile
    lower = math.floor(rank)
    weight = rank - lower
    a = int(np.searchsorted(cumulative, lower + 1))
    b = int(np.searchsorted(cumulative, min(lower + 2, count)))
    difference = b - a
    # NumPy's percentile interpolation selects the closer endpoint to avoid
    # rounding error; use the same operation order for identical thresholds.
    if weight >= 0.5:
        return float(b - difference * (1 - weight))
    return float(a + difference * weight)


def _refine_inner_contour(gray, contour):
    """Refine the frame contour using exact local uint8 histograms."""
    # calcHist uses float32 bins, which represent integer counts exactly up to 2**24.
    if gray.dtype != np.uint8 or gray.size > 2**24:
        return _refine_inner_contour_full(gray, contour)
    bounds = cv2.boundingRect(contour)
    x0, y0, x1, y1 = _padded_bounds(gray.shape, bounds, 3)
    seed = np.zeros((y1-y0, x1-x0), np.uint8)
    cv2.drawContours(seed, [contour], -1, 1, cv2.FILLED, offset=(-x0, -y0))
    near = np.ones((7, 7), np.uint8)
    far = np.ones((21, 21), np.uint8)
    outside = ((cv2.dilate(seed, near) != 0) & (seed == 0)).astype(np.uint8)
    inside = ((cv2.erode(seed, near) != 0) & (cv2.erode(seed, far) == 0)).astype(np.uint8)
    if outside.any() and inside.any():
        crop = gray[y0:y1, x0:x1]
        frame_level = _histogram_quantile(crop, outside, 0.5)
        paper_level = _histogram_quantile(crop, inside, 0.1)
        if paper_level - frame_level >= 8:
            full_seed = np.zeros(gray.shape, np.uint8)
            full_seed[y0:y1, x0:x1] = seed
            for fraction in (0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.95):
                threshold = frame_level + fraction * (paper_level - frame_level)
                match = _matching_frame_mask(gray, threshold, full_seed, bounds)
                if match is not None:
                    mx, my, mw, mh = cv2.boundingRect(match)
                    x0, y0, x1, y1 = _padded_bounds(gray.shape, (mx, my, mw, mh), 1)
                    seed = match[y0:y1, x0:x1]
                    break
    seed = cv2.erode(seed, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                   offset=(x0, y0))
    contour = max(contours, key=cv2.contourArea)
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
    return contour, mask.astype(bool)


def find_inner_region(gray, *, component_cache=None):
    """Find the framed paper interior and an inset marker search region.

    Thresholding and closing locate the frame only; marker localization uses
    the original grayscale image. A darker threshold recovers shaded paper
    while preserving the shape of a closed black frame.
    """
    if component_cache is None:
        component_cache = _ComponentAnalysis(gray)
    local = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 7
    )
    global_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    candidates = {}
    mask_cache = {}
    for binary in (local, global_mask):
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, hierarchy = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        for idx, contour in enumerate(contours):
            parent = hierarchy[0, idx, 3]
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            rect = (x, y, w, h)
            if parent < 0 or not 1000 < area < 0.8 * gray.size or min(w, h) < 35:
                continue
            if cv2.contourArea(contours[parent]) > 8 * area:
                continue
            if rect not in candidates:
                _, _, diagnostics, _ = _analyze_components(
                    gray, rect, component_cache=component_cache)
                refined_contour, mask = _refine_inner_contour(gray, contour)
                marker_mask = _marker_search_mask(mask, diagnostics, mask_cache=mask_cache)
                if marker_mask is None:
                    continue
                search_roi = cv2.boundingRect(marker_mask.astype(np.uint8))
                if search_roi[2] < 3 or search_roi[3] < 3:
                    continue
                centers, _, local_diagnostics = _detect_components(
                    gray, search_roi, component_cache=component_cache)
                centers, local_diagnostics = filter_centers_by_mask(
                    centers, local_diagnostics, marker_mask
                )
                if len(centers) >= 8:
                    candidates[rect] = (
                        (len(centers), -area), search_roi, refined_contour, mask, marker_mask
                    )
    if not candidates:
        raise RuntimeError(
            "Paper border not found; show the complete marked region for initialization"
        )
    _, roi, contour, mask, marker_mask = max(
        candidates.values(), key=lambda value: value[0]
    )
    return InnerRegion(roi, contour, mask, marker_mask)


def find_tracking_region(tracking_bgr, *, frame_cache=None):
    """Find the framed region in luminance or the strongest color channel."""
    frame_cache = _resolve_frame_cache(None, tracking_bgr, frame_cache)
    gray = frame_cache.gray
    try:
        return gray, find_inner_region(gray, component_cache=frame_cache._components_for(gray))
    except RuntimeError:
        strongest_channel = frame_cache.strongest_channel
        return strongest_channel, find_inner_region(
            strongest_channel, component_cache=frame_cache._components_for(strongest_channel))


def find_inner_roi(gray):
    """Compatibility wrapper returning the marker search rectangle."""
    return find_inner_region(gray).roi


def marker_reference_sizes(frame_linear_rgb, marker_pixels, *, tracking_bgr=None, frame_cache=None):
    frame_linear_rgb = validate_linear_rgb(frame_linear_rgb)
    frame_cache = _resolve_frame_cache(frame_linear_rgb, tracking_bgr, frame_cache)
    gray = frame_cache.gray
    h, w = gray.shape
    centers, _, diagnostics, _ = _analyze_components(
        gray, (0, 0, w, h), component_cache=frame_cache._components_for(gray))
    result = np.full((len(marker_pixels), 2), 8., np.float64)
    for i, pixel in enumerate(marker_pixels):
        if len(centers) and np.isfinite(pixel).all():
            k = np.argmin(np.linalg.norm(centers-pixel, axis=1))
            if np.linalg.norm(centers[k]-pixel) < 3:
                result[i] = diagnostics[k]['width'], diagnostics[k]['height']
    return result


def project_marker_pixels(points_xyz, camera_matrix, dist_coeffs) -> np.ndarray:
    """Project N x 3 camera-frame marker points (mm) to N x 2 distorted pixels.

    Non-finite points and points with Z <= 0 map to NaN.
    """
    points = np.asarray(points_xyz, np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('Marker 3D points must have shape (N, 3)')
    projected = np.full((len(points), 2), np.nan, np.float64)
    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
    if valid.any():
        projected[valid] = cv2.projectPoints(
            points[valid], np.zeros(3), np.zeros(3),
            np.asarray(camera_matrix, np.float64),
            np.asarray(dist_coeffs, np.float64),
        )[0].reshape(-1, 2)
    return projected


def _match_unique_components(pixels, slot_indices, match_radii, centers, components):
    """Match detected marker slots to unambiguous nearest cross components."""
    matched = {}
    if not len(slot_indices) or not len(centers):
        return matched
    finite = np.isfinite(pixels).all(axis=1)
    costs = np.linalg.norm(pixels[:, None] - centers[None], axis=-1)
    nearby = finite[:, None] & (costs <= match_radii[:, None])
    nearest_slot = np.argmin(np.where(finite[:, None], costs, np.inf), axis=0)
    for i in slot_indices:
        candidates = np.flatnonzero(nearby[i])
        if not len(candidates):
            continue
        best = candidates[int(np.argmin(costs[i, candidates]))]
        # Accept unique in-radius matches, or sub-2px exact-center matches owned by slot i.
        if nearest_slot[best] == i and (len(candidates) == 1 or costs[i, best] <= 2.0):
            matched[int(i)] = components[best]
    return matched


def build_marker_image_mask(frame_linear_rgb, marker_pixels, marker_valid,
                            reference_marker_sizes, *, dilation_px=1,
                            tracking_bgr=None, fallback_pixels=None, frame_cache=None):
    """Build an H x W bool mask covering all printed PVC marker ink.

    Valid detected markers match their exact cross component across grayscale
    and strongest-channel detections within the tight reference-size radius.
    Undetected or invalid markers use ``fallback_pixels`` (typically projected
    from the fitted PVC surface) when provided and finite, falling back to a
    tight reference-size disc so missing markers are masked without oversized
    pitch-scaled holes.
    """
    frame_linear_rgb = validate_linear_rgb(frame_linear_rgb)
    frame_cache = _resolve_frame_cache(frame_linear_rgb, tracking_bgr, frame_cache)
    return build_marker_image_mask_from_cache(
        frame_cache, marker_pixels, marker_valid, reference_marker_sizes,
        dilation_px=dilation_px, fallback_pixels=fallback_pixels)


def build_marker_image_mask_from_cache(frame_cache, marker_pixels, marker_valid,
                                       reference_marker_sizes, *, dilation_px=1,
                                       fallback_pixels=None):
    """Mask marker ink using an existing cache for the current BGR frame."""
    gray = frame_cache.gray
    h, w = gray.shape
    pixels = np.asarray(marker_pixels, np.float64)
    valid = np.asarray(marker_valid, bool)
    sizes = np.asarray(reference_marker_sizes, np.float64)
    if pixels.shape != (len(valid), 2) or sizes.shape != pixels.shape:
        raise ValueError('Marker slots and reference sizes must match')
    obs_finite = np.isfinite(pixels).all(1)
    resolved = pixels.copy()
    surface_fallback = np.zeros(len(valid), bool)
    if fallback_pixels is not None:
        fallback = np.asarray(fallback_pixels, np.float64)
        if fallback.shape != pixels.shape:
            raise ValueError('Fallback marker pixels must match marker_pixels shape')
        fallback_finite = np.isfinite(fallback).all(1)
        use_fallback = (~valid | ~obs_finite) & fallback_finite
        resolved[use_fallback] = fallback[use_fallback]
        surface_fallback = use_fallback
    finite = np.isfinite(resolved).all(1)
    points = resolved[finite]
    pitch = 0.
    if len(points) > 1:
        distances = np.linalg.norm(points[:, None]-points[None], axis=2)
        np.fill_diagonal(distances, np.inf)
        pitch = float(np.median(distances.min(1)))
    size_radii = np.linalg.norm(sizes, axis=1)/2+2
    # Keep component association tight to the cross size so foreshortened neighbors stay disjoint.
    match_radii = size_radii
    # Surface projections are sub-pixel accurate; unprojected tracker drift gets a bounded pad.
    drift_radii = np.minimum(np.maximum(size_radii, np.ceil(.35*pitch)), size_radii+4)
    circle_radii = np.where(valid | surface_fallback, size_radii, drift_radii)

    valid_slots = np.flatnonzero(valid & obs_finite)
    centers, _, _, components = _analyze_components(
        gray, (0, 0, w, h), component_cache=frame_cache._components_for(gray))
    matched = _match_unique_components(resolved, valid_slots, match_radii, centers, components)
    remaining = [i for i in valid_slots if int(i) not in matched]
    if remaining:
        strongest = frame_cache.strongest_channel
        max_centers, _, _, max_components = _analyze_components(
            strongest, (0, 0, w, h), component_cache=frame_cache._components_for(strongest))
        matched.update(_match_unique_components(resolved, remaining, match_radii, max_centers, max_components))

    mask = np.zeros((h, w), np.uint8)
    for i in np.flatnonzero(finite):
        component = matched.get(int(i))
        if component is not None:
            mask[component[:, 1], component[:, 0]] = 1
        else:
            radius = int(np.ceil(circle_radii[i]))
            cx, cy = np.rint(resolved[i])
            if -radius <= cx < w + radius and -radius <= cy < h + radius:
                cv2.circle(mask, (int(cx), int(cy)), radius, 1, -1)
    if dilation_px:
        mask = cv2.dilate(mask, np.ones((2*dilation_px+1, 2*dilation_px+1), np.uint8))
    return mask.astype(bool)


def detect_cross_centers(gray, roi_rect, *, frame_cache=None):
    """Return observed centres, binary ROI and component diagnostics."""
    component_cache = frame_cache._components_for(gray) if frame_cache is not None else None
    centers, crop, diagnostics = _detect_components(gray, roi_rect, component_cache=component_cache)
    if frame_cache is None:
        return centers, crop, diagnostics
    # Public callers can modify the result without corrupting subsequent cache hits.
    return centers.copy(), crop.copy(), [item.copy() for item in diagnostics]


def annotate_cross_candidates(frame, roi_rect, diagnostics, message=""):
    """Draw every raw detector candidate before grid selection or numbering."""
    if frame.ndim == 2:
        canvas = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 3:
        canvas = frame.copy()
    else:
        raise ValueError("frame must be a grayscale or BGR image")

    if roi_rect is not None:
        x, y, w, h = map(int, roi_rect)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 170, 0), 2, cv2.LINE_AA)
    for index, item in enumerate(diagnostics):
        cx, cy = np.rint(item["center"]).astype(int)
        left, top, width, height = map(int, item["bbox"])
        cv2.rectangle(
            canvas,
            (left, top),
            (left + width, top + height),
            (0, 210, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.drawMarker(
            canvas,
            (cx, cy),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            9,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            str(index),
            (cx + 5, cy - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (20, 80, 230),
            1,
            cv2.LINE_AA,
        )

    count = len(diagnostics)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 50), (245, 245, 245), -1)
    cv2.putText(
        canvas,
        f"raw cross candidates: {count}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    detail = message or "blue: ROI | yellow: component | red: weighted center"
    cv2.putText(
        canvas,
        detail[:92],
        (10, 41),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (30, 30, 190) if message else (70, 70, 70),
        1,
        cv2.LINE_AA,
    )
    return canvas


def inspect_cross_candidates(frame_linear_rgb, message=""):
    """Detect from BT.709 tracking values and draw over direct linear display values."""
    frame_linear_rgb = validate_linear_rgb(frame_linear_rgb)
    if frame_linear_rgb.size == 0:
        raise ValueError("empty input image")
    tracking_bgr = linear_rgb_to_tracking_bgr8(frame_linear_rgb)
    gray = cv2.cvtColor(tracking_bgr, cv2.COLOR_BGR2GRAY)
    try:
        region = find_inner_region(gray)
        roi = region.roi
        centers, binary, diagnostics = detect_cross_centers(gray, roi)
        centers, diagnostics = filter_centers_by_mask(
            centers, diagnostics, region.marker_mask
        )
        error = ""
    except (ValueError, RuntimeError, cv2.error) as exc:
        roi = None
        centers = np.empty((0, 2), dtype=float)
        binary = np.empty((0, 0), dtype=np.uint8)
        diagnostics = []
        error = str(exc)
    display_bgr = linear_rgb_to_bgr8(frame_linear_rgb)
    overlay = annotate_cross_candidates(display_bgr, roi, diagnostics, message or error)
    return overlay, binary, centers, diagnostics, roi, error


def sort_grid_points(centers, rows, cols, row_direction="auto"):
    """Assign a complete grid without assuming that the paper is upright.

    Tests both PCA axes using row separation and cell orientation. Auto uses
    positive image x/y as the direction of increasing template rows; identical
    crosses cannot resolve a physical 180-degree rotation. No points are invented.
    """
    centers = np.asarray(centers, dtype=float)
    if centers.shape != (rows * cols, 2) or not np.isfinite(centers).all():
        raise RuntimeError(
            f"检测到 {len(centers)} 个 mark，模板要求 {rows*cols} 个；请查看候选点图"
        )
    if len(np.unique(centers, axis=0)) != len(centers):
        raise RuntimeError("检测点存在重复坐标")
    directions = {
        "down": np.array([0.0, 1.0]),
        "up": np.array([0.0, -1.0]),
        "right": np.array([1.0, 0.0]),
        "left": np.array([-1.0, 0.0]),
    }
    if row_direction != "auto" and row_direction not in directions:
        raise ValueError("row_direction must be auto/down/up/right/left")
    _, _, axes = np.linalg.svd(centers - centers.mean(0), full_matrices=False)
    candidates = []
    for vertical in axes:
        vertical = vertical.copy()
        if row_direction == "auto":
            vertical *= 1 if vertical[np.argmax(np.abs(vertical))] >= 0 else -1
        else:
            alignment = vertical @ directions[row_direction]
            if abs(alignment) < np.cos(np.pi / 4):
                continue
            vertical *= 1 if alignment >= 0 else -1
        horizontal = np.array([vertical[1], -vertical[0]])
        order = np.argsort(centers @ vertical).reshape(rows, cols)
        groups = centers[order] @ vertical
        pitches = np.diff(groups.mean(axis=1))
        if len(pitches) and (
            np.min(pitches) <= 0 or np.max(np.ptp(groups, axis=1) / np.median(pitches)) > 0.65
        ):
            continue
        for r in range(rows):
            order[r] = order[r, np.argsort(centers[order[r]] @ horizontal)]
        grid = centers[order]
        column_edges = np.diff(grid, axis=1)
        row_edges = np.diff(grid, axis=0)
        if rows > 1 and cols > 1:
            # Both triangles of each cell must retain a consistent orientation.
            cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
            if np.any(cross(column_edges[:-1], row_edges[:, :-1]) <= 0) or np.any(
                cross(column_edges[1:], row_edges[:, 1:]) <= 0
            ):
                continue
        # Compare dispersion of each row across the candidate row axis.
        score = float(np.mean(np.ptp(groups, axis=1)) / (np.median(pitches) if len(pitches) else 1))
        candidates.append((score, order.ravel()))
    if not candidates:
        raise RuntimeError(
            "网格编号不可靠：请检查漏检、误检并重新拍摄清晰网格；强折叠不可直接按位置编号"
        )
    _, order = min(candidates, key=lambda item: item[0])
    return np.column_stack((np.arange(len(centers)), centers[order]))


def _print_detection(centers, diagnostics, roi, error):
    summary = f"candidates={len(centers)} roi={roi}"
    if diagnostics:
        areas = [item["area"] for item in diagnostics]
        contrasts = [item["peak_contrast"] for item in diagnostics]
        summary += (
            f" area={min(areas)}..{max(areas)}"
            f" peak_contrast={min(contrasts):.0f}..{max(contrasts):.0f}"
        )
    if error:
        summary += f" error={error}"
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Display raw cross candidates before the 48-point grid check."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Analyze one image")
    source.add_argument("--video", help="Video file or camera index")
    parser.add_argument("--width", type=int, default=640, help="Camera capture width")
    parser.add_argument("--height", type=int, default=480, help="Camera capture height")
    args = parser.parse_args()
    if args.width < 1 or args.height < 1:
        parser.error("--width and --height must be positive")

    if args.image is not None:
        try:
            frame = load_linear_image(args.image)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        overlay, binary, centers, diagnostics, roi, error = inspect_cross_candidates(frame)
        _print_detection(centers, diagnostics, roi, error)
        cv2.imshow("Raw cross candidates | Esc/Q: exit", overlay)
        if binary.size:
            cv2.imshow("Marker threshold inside ROI", binary)
        try:
            cv2.waitKey(0)
        finally:
            cv2.destroyAllWindows()
        return

    source_value = int(args.video) if args.video.isdigit() else args.video
    print(f"Opening video source {args.video}...", flush=True)
    capture = cv2.VideoCapture(source_value)
    if not capture.isOpened():
        parser.error(f"Cannot open video or camera: {args.video}")
    if isinstance(source_value, int):
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    backend = capture.getBackendName()
    print(f"Opened with {backend}; waiting for frames...", flush=True)
    frame_number = 0
    try:
        while True:
            ok, encoded_bgr = capture.read()
            if not ok:
                print(
                    "No frame received" if frame_number == 0 else "Video input ended",
                    flush=True,
                )
                break
            frame_number += 1
            frame_linear_rgb = bgr8_to_linear_rgb(encoded_bgr)
            overlay, binary, centers, diagnostics, roi, error = inspect_cross_candidates(
                frame_linear_rgb)
            if frame_number == 1 or frame_number % 30 == 0:
                _print_detection(centers, diagnostics, roi, error)
            cv2.imshow("Raw cross candidates | Esc/Q: exit", overlay)
            if binary.size:
                cv2.imshow("Marker threshold inside ROI", binary)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q"), ord("Q")):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
