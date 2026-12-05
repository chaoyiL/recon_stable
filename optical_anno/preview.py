"""Generate PNG overlays for reviewing contact annotations."""

from pathlib import Path

import cv2
import numpy as np

from utils.region_annotations import RegionAnnotation, region_boundary_points, region_masks


REVIEW_COLORS = ((40, 220, 255), (85, 255, 85))  # BGR: visual, automatic.
MAXIMUM_COLOR = (0, 160, 255)
COMPARISON_COLOR = (255, 200, 60)
CORE_RING_COLOR = (255, 255, 255)
OVERVIEW_PAGE_SIZE = 24


def draw_dashed_polyline(
    image: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    *,
    thickness: int = 2,
    halo_thickness: int | None = None,
    dash_segments: int = 2,
    gap_segments: int = 2,
) -> None:
    """Draw a closed dashed contour with a dark halo for legibility on colored backgrounds."""
    contour = np.rint(np.asarray(points, np.float64)).astype(np.int32)
    if contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 2:
        return
    step = max(1, dash_segments + gap_segments)
    halo = halo_thickness if halo_thickness is not None else thickness + 2
    closed = np.vstack((contour, contour[:1]))
    for start in range(0, len(contour), step):
        segment = closed[start:min(start + dash_segments + 1, len(closed))]
        if len(segment) < 2:
            continue
        if halo > thickness:
            cv2.polylines(image, [segment], False, (20, 20, 20), halo, cv2.LINE_AA)
        cv2.polylines(image, [segment], False, color, thickness, cv2.LINE_AA)


def contact_overlay(
    image: np.ndarray, annotations: list[tuple[str, RegionAnnotation | None, tuple[int, int, int]]]
) -> np.ndarray:
    """Draw contact footprints on a BGR8 preview at original pixel coordinates."""
    preview = image.copy()
    for index, (label, region, color) in enumerate(annotations):
        text = label
        if region is None:
            text += '  NO PROPOSAL'
        else:
            points = np.rint(region_boundary_points(region)).astype(np.int32)
            center = tuple(np.rint(region.center_px).astype(int))
            cv2.polylines(preview, [points], True, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.polylines(preview, [points], True, color, 1, cv2.LINE_AA)
            cv2.drawMarker(preview, center, color, cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
        cv2.putText(preview, text, (10, 24 + 21 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, color, 1, cv2.LINE_AA)
    return preview


def save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f'写入 PNG 失败：{path}')


def contact_sheet(
    images: list[tuple[str, np.ndarray]],
    *,
    crop_xyxy: tuple[int, int, int, int] | None = None,
    columns: int = 4,
) -> np.ndarray:
    """Make a labeled grid of equally sized previews, optionally cropped to the rubber."""
    tiles = []
    for name, image in images:
        if crop_xyxy is not None:
            x0, y0, x1, y1 = crop_xyxy
            image = image[y0:y1, x0:x1]
        scale = min(1., 360 / image.shape[1])
        thumb = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        tile = cv2.copyMakeBorder(thumb, 23, 5, 4, 4, cv2.BORDER_CONSTANT)
        cv2.putText(tile, name, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .47,
                    (230, 230, 230), 1, cv2.LINE_AA)
        tiles.append(tile)
    tiles.extend([np.zeros_like(tiles[0])] * ((-len(tiles)) % columns))
    return np.vstack([
        np.hstack(tiles[start:start + columns]) for start in range(0, len(tiles), columns)
    ])


def annotation_metrics(manual: RegionAnnotation, automatic: RegionAnnotation) -> dict:
    """Compare image-space proposals with a separate visual review."""
    width, height = manual.image_size
    masks = [region_masks(region, (height, width), outer_margin_px=0)['contact']
             for region in (manual, automatic)]
    return {
        'center_distance_px': float(np.linalg.norm(np.subtract(manual.center_px, automatic.center_px))),
        'iou': float(np.count_nonzero(masks[0] & masks[1]) / np.count_nonzero(masks[0] | masks[1])),
        'auto_to_visual_area_ratio': float(np.count_nonzero(masks[1]) / np.count_nonzero(masks[0])),
    }


def write_overviews(
    directory: Path, previews: list[tuple[str, Path]], crop: tuple[int, int, int, int]
) -> None:
    for start in range(0, len(previews), OVERVIEW_PAGE_SIZE):
        page = previews[start:start + OVERVIEW_PAGE_SIZE]
        panels = [(name, cv2.imread(str(path))) for name, path in page]
        name = 'overview.png' if len(previews) <= OVERVIEW_PAGE_SIZE else f'overview_{start // OVERVIEW_PAGE_SIZE + 1:03d}.png'
        save_png(directory / name, contact_sheet(panels, crop_xyxy=crop))


def solver_overlay(
    image: np.ndarray,
    region: RegionAnnotation | None,
    limit: dict | None,
    comparison: RegionAnnotation | None = None,
    *,
    core_boundary_px: np.ndarray | None = None,
    core_radius_fraction: float | None = None,
) -> np.ndarray:
    """Draw the orange maximum footprint, the outer contact contour, and optional inner training core."""
    preview = image.copy()
    if limit is not None and limit['maximum_boundary_px'] is not None:
        points = np.rint(limit['maximum_boundary_px']).astype(np.int32)
        cv2.polylines(preview, [points], True, (0, 0, 0), 7, cv2.LINE_AA)
        cv2.polylines(preview, [points], True, MAXIMUM_COLOR, 5, cv2.LINE_AA)
    annotations: list[tuple[str, RegionAnnotation | None, tuple[int, int, int]]] = []
    if comparison is not None:
        annotations.append(('COMPARISON DRAFT', comparison, COMPARISON_COLOR))
    if core_boundary_px is not None and region is not None:
        preview = contact_overlay(preview, annotations)
        outer_pts = region_boundary_points(region)
        draw_dashed_polyline(preview, outer_pts, REVIEW_COLORS[1], thickness=2, halo_thickness=4)
        core_pts = np.rint(np.asarray(core_boundary_px, np.float64)).astype(np.int32)
        cv2.polylines(preview, [core_pts], True, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.polylines(preview, [core_pts], True, REVIEW_COLORS[1], 2, cv2.LINE_AA)
        center = tuple(np.rint(region.center_px).astype(int))
        cv2.drawMarker(preview, center, REVIEW_COLORS[1], cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
        alpha_text = f'{core_radius_fraction:g}' if core_radius_fraction is not None else 'core'
        outer_label = f'OUTER RIDGE (dashed)  h={region.indentation_depth_mm:.2f} mm'
        core_label = f'TRAINING CORE (solid, u<={alpha_text})'
        base_line = len(annotations)
        cv2.putText(preview, outer_label, (10, 24 + 21 * base_line), cv2.FONT_HERSHEY_SIMPLEX,
                    .52, REVIEW_COLORS[1], 1, cv2.LINE_AA)
        cv2.putText(preview, core_label, (10, 24 + 21 * (base_line + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    .52, CORE_RING_COLOR, 1, cv2.LINE_AA)
        text_lines = base_line + 2
    else:
        label = 'SPHERE SOLVER' if region is None else f'CONTACT  h={region.indentation_depth_mm:.2f} mm'
        annotations.append((label, region, REVIEW_COLORS[1]))
        preview = contact_overlay(preview, annotations)
        text_lines = len(annotations)
    if limit is not None:
        maximum_label = 'MAX FOOTPRINT' if limit['maximum_boundary_px'] is not None else 'MAX OUTLINE UNAVAILABLE'
        text = f"{maximum_label}  ball D={limit['sphere_diameter_mm']:g} mm  h={limit['maximum_depth_mm']:g} mm"
        cv2.putText(preview, text, (10, 24 + 21 * text_lines), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, MAXIMUM_COLOR, 1, cv2.LINE_AA)
    return preview
