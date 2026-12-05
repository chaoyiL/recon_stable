"""Generate image and independent color evidence for annotation review."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from calibrate.utils.norm_pipeline import (
    CalibrationSettings,
    FrameCalibrationData,
    contact_core_boundary_px,
    contact_normalized_radius_grid,
    sphere_contact_for_annotation,
)
from optical_anno.background import (
    MINIMUM_REVIEW_DONORS,
    MaterialBackground,
    fit_material_background,
    split_review_donors,
)
from optical_anno.dataset import capture_sessions, load_initial_frame
from optical_anno.evidence import sphere_evidence
from optical_anno.parallel import frame_results
from optical_anno.preview import draw_dashed_polyline, save_png
from optical_anno.review import (
    _color_band_evidence,
    _find_band,
)
from utils.image_io import linear_rgb_to_tracking_bgr8, load_linear_image
from utils.region_annotations import RegionAnnotation, region_boundary_points, region_masks
from utils.surface_sampling import sample_linear_rgb_to_surface, sample_mask_to_surface


_REFERENCE_COLOR = (95, 245, 110)
_AUTOMATIC_COLOR = (100, 180, 255)
_BAND_COLORS = ((255, 235, 70), (240, 100, 255))
_ALTERNATE_COLOR = (255, 235, 70)
_ERRORS = (OSError, ValueError, RuntimeError, KeyError, cv2.error)


def _label_summary(region: RegionAnnotation | None) -> dict | None:
    if region is None:
        return None
    return dict(center_px=list(map(float, region.center_px)),
                indentation_depth_mm=region.indentation_depth_mm,
                semi_axes_px=list(map(float, region.semi_axes_px)), status=region.status,
                shape=region.shape, semantics=region.semantics)


def _groups(entries: list[dict], groups: Mapping[str, str] | None) -> tuple[list[list[int]], list[int]]:
    """Split known presets by the existing capture-time session rule."""
    positions = {entry['key']: position for position, entry in enumerate(entries)}
    known = [entry for entry in entries if groups is None or entry['key'] in groups]
    sessions, unknown_time = capture_sessions(known, groups)
    unknown = [positions[entry['key']] for entry in unknown_time]
    unknown.extend(positions[entry['key']] for entry in entries if groups is not None and entry['key'] not in groups)
    return [[positions[entry['key']] for entry in session] for session in sessions], unknown


def _usable_donor(entry: dict, region: RegionAnnotation | None, settings: CalibrationSettings,
                  anchor: FrameCalibrationData) -> FrameCalibrationData:
    if region is None or entry.get('status') != 'prepared':
        raise ValueError('供体需要已准备的几何和接触标注')
    frame = load_initial_frame(entry, settings, anchor)
    region_masks(region, frame.linear_rgb.shape, outer_margin_px=0)
    source = load_linear_image(entry['source_image'])
    if not np.array_equal(source, frame.linear_rgb):
        raise ValueError('供体源图与几何缓存不一致')
    return frame


def _backgrounds(indices: list[int], entries: list[dict], settings: CalibrationSettings,
                 anchor: FrameCalibrationData, automatic: Mapping[str, RegionAnnotation],
                 reference: Mapping[str, RegionAnnotation]) -> tuple[list[MaterialBackground], dict, list[str]]:
    masked = {}
    for index in indices:
        key = entries[index]['key']
        prior = reference.get(key)
        region = prior if prior is not None and prior.status in ('draft', 'accepted') else automatic.get(key)
        if region is not None and entries[index].get('status') == 'prepared':
            masked[index] = region
    available = list(masked)
    selected = split_review_donors(available)
    frames = {}
    errors = []
    def load(index: int) -> None:
        try:
            frames[index] = _usable_donor(entries[index], masked[index], settings, anchor)
        except _ERRORS as error:
            errors.append(f"供体 {entries[index]['key']} 不可用：{error}")

    for index in selected[0] + selected[1]:
        load(index)
    for fold, selection in enumerate(selected):
        for index in available[fold::2]:
            if sum(member in frames for member in selection) >= MINIMUM_REVIEW_DONORS:
                break
            if index not in selection:
                selection.append(index)
                load(index)
    models = []
    for selection in selected:
        members = [index for index in selection if index in frames]
        if len(members) < MINIMUM_REVIEW_DONORS:
            errors.append(f'独立底色供体不足：{len(members)} 张')
            continue
        try:
            models.append(fit_material_background([frames[index] for index in members],
                                                  exclude_regions={entries[index]['key']: masked[index]
                                                                   for index in members}))
        except _ERRORS as error:
            errors.append(f'独立底色建立失败：{error}')
    if len(models) != 2:
        models = []
    return models, frames, errors


def _score(evidence, region: RegionAnnotation | None) -> dict | None:
    if region is None:
        return None
    boundary = region_boundary_points(region)
    radius = float(np.sqrt(np.prod(region.semi_axes_px)))
    score = evidence.score_boundary(np.asarray(region.center_px), boundary, use_center_prior=False)
    return dict(boundary_score=float(score) if np.isfinite(score) else None,
                weakest_response=float(evidence.weakest_color_response(region.center_px, radius)))


def radial_residual_peak_u(
    u_grid: np.ndarray,
    residual_rgb: np.ndarray,
    residual_valid: np.ndarray,
    *,
    u_min: float = 0.15,
    u_max: float = 1.55,
    bin_width: float = 0.05,
    min_bin_samples: int = 10,
) -> float | None:
    """Return the normalized radius bin center u = r_perp / a_geom where |ΔRGB| median peaks."""
    u = np.asarray(u_grid, np.float64)
    rgb = np.asarray(residual_rgb, np.float64)
    valid = np.asarray(residual_valid, bool) & np.isfinite(u) & np.all(np.isfinite(rgb), axis=-1)
    if not valid.any():
        return None
    u_valid = u[valid]
    mag = np.linalg.norm(rgb[valid], axis=-1)
    edges = np.arange(u_min, u_max + 1e-9, bin_width)
    best_u: float | None = None
    best_val = -1.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (u_valid >= low) & (u_valid < high)
        if int(in_bin.sum()) < min_bin_samples:
            continue
        val = float(np.median(mag[in_bin]))
        if val > best_val:
            best_val = val
            best_u = float(0.5 * (low + high))
    return best_u


def _core_context(
    frame: FrameCalibrationData,
    settings: CalibrationSettings,
    region: RegionAnnotation | None,
) -> tuple[np.ndarray, float, np.ndarray | None, int] | None:
    if (region is None or region.status == 'skip' or region.shape != 'sphere_contact'
            or region.indentation_depth_mm is None or settings.sphere_radius_mm is None):
        return None
    try:
        contact = sphere_contact_for_annotation(frame, region, settings)
        u_grid, a_geom_mm = contact_normalized_radius_grid(
            frame, contact.center_parameters, settings.sphere_radius_mm, region.indentation_depth_mm,
        )
        alpha = settings.contact_core_radius_fraction
        core_boundary = (
            contact_core_boundary_px(
                frame, region.center_px, region.indentation_depth_mm,
                settings.sphere_radius_mm, settings.side, alpha,
            )
            if alpha < 1.0 else None
        )
        grid = frame.systems.observation
        source_valid = frame.surface_mask & ~frame.marker_image_mask & np.all(frame.linear_rgb < 1, axis=-1)
        photo = sample_mask_to_surface(source_valid, grid.uv) & grid.valid_mask
        core_count = int(np.count_nonzero(photo & np.isfinite(u_grid) & (u_grid <= alpha)))
    except _ERRORS:
        return None
    return u_grid, a_geom_mm, core_boundary, core_count


def _core_boundary_only(
    frame: FrameCalibrationData,
    settings: CalibrationSettings,
    region: RegionAnnotation | None,
) -> np.ndarray | None:
    if (region is None or region.status == 'skip' or region.shape != 'sphere_contact'
            or region.indentation_depth_mm is None or settings.sphere_radius_mm is None
            or settings.contact_core_radius_fraction >= 1.0):
        return None
    try:
        return contact_core_boundary_px(
            frame, region.center_px, region.indentation_depth_mm,
            settings.sphere_radius_mm, settings.side, settings.contact_core_radius_fraction,
        )
    except _ERRORS:
        return None


def _fold(frame: FrameCalibrationData, model: MaterialBackground, settings: CalibrationSettings,
          automatic: RegionAnnotation | None, reference: RegionAnnotation | None,
          *, u_grid: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
    background = model.for_frame(frame)
    evidence = sphere_evidence(frame, background, settings)
    clean = _color_band_evidence(frame, background, evidence)
    center = (reference or automatic).center_px if reference is not None or automatic is not None else evidence.seed_px
    band = _find_band(clean, center, evidence.diagnostics['maximum_seed_radius_px'])
    x, y = np.rint(center).astype(int)
    counts = background.donor_support_count
    support = int(counts[y, x]) if 0 <= y < counts.shape[0] and 0 <= x < counts.shape[1] else 0
    fold_peak_u = None
    if u_grid is not None:
        sampled = sample_linear_rgb_to_surface(clean._difference, frame.systems.observation.uv, clean._mask)
        fold_peak_u = radial_residual_peak_u(
            u_grid, sampled.values, sampled.valid & frame.systems.observation.valid_mask,
        )
    residual = np.clip(128 + 675 * clean._difference, 0, 255).astype(np.uint8)
    residual[~clean._mask] = (65, 69, 74)
    details = dict(donor_count=background.training_frames,
                   donor_keys=[key for key in model.image_keys if key != frame.image_key],
                   donor_support_at_reference=support, color_band=asdict(band) if band else None,
                   reference_score=_score(evidence, reference), automatic_score=_score(evidence, automatic),
                   valid_fraction=float(np.mean(clean._mask)), peak_u=fold_peak_u,
                   seed_px=list(map(float, evidence.seed_px)),
                   component_center_px=list(map(float, evidence.component_center_px)))
    return details, cv2.cvtColor(residual, cv2.COLOR_RGB2BGR)


def _crop(image: np.ndarray, regions: list[RegionAnnotation], bands: list[dict]) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    points = []
    for region in regions:
        try:
            points.append(region_boundary_points(region))
        except ValueError:
            points.append(np.asarray(region.center_px)[None])
    points.extend(np.asarray(fold['color_band']['center_px'])[None]
                  for fold in bands if fold.get('color_band') is not None)
    if not points:
        return 0, 0, width, height
    points = np.concatenate(points)
    low = np.floor(points.min(axis=0) - 25).astype(int)
    high = np.ceil(points.max(axis=0) + 26).astype(int)
    center = (low + high) // 2
    low = np.minimum(low, center - 60)
    high = np.maximum(high, center + 60)
    low = np.clip(low, 0, (width - 1, height - 1))
    high = np.clip(high, low + 1, (width, height))
    return int(low[0]), int(low[1]), int(high[0]), int(high[1])


def _outline(
    image: np.ndarray,
    region: RegionAnnotation,
    color: tuple[int, int, int],
    *,
    core_boundary_px: np.ndarray | None = None,
    thickness: int = 2,
) -> None:
    try:
        outer = region_boundary_points(region)
        center = tuple(np.rint(region.center_px).astype(int))
        halo = thickness + 2
        if core_boundary_px is not None:
            draw_dashed_polyline(image, outer, color, thickness=1, halo_thickness=3)
            core_pts = np.rint(np.asarray(core_boundary_px, np.float64)).astype(np.int32)
            cv2.polylines(image, [core_pts], True, (20, 20, 20), halo, cv2.LINE_AA)
            cv2.polylines(image, [core_pts], True, color, thickness, cv2.LINE_AA)
        else:
            points = np.rint(outer).astype(np.int32)
            cv2.polylines(image, [points], True, (20, 20, 20), halo, cv2.LINE_AA)
            cv2.polylines(image, [points], True, color, thickness, cv2.LINE_AA)
        cv2.drawMarker(image, center, color, cv2.MARKER_CROSS, 11, max(1, thickness), cv2.LINE_AA)
    except ValueError:
        pass


def _compare_centers(frame: FrameCalibrationData, settings: CalibrationSettings,
                     reference: RegionAnnotation | None, folds: list[dict]) -> tuple[dict | None, RegionAnnotation | None]:
    if reference is None or len(folds) != 2:
        return None, None
    bands = [fold.get('color_band') for fold in folds]
    if any(band is None for band in bands):
        return None, None
    centers = np.asarray([band['center_px'] for band in bands])
    center = centers.mean(axis=0)
    gap = float(np.linalg.norm(centers[0] - centers[1]))
    shift = float(np.linalg.norm(center - reference.center_px))
    if gap > 4:
        return dict(donor_gap_px=gap), None
    if shift < 8:
        return None, None

    summary = dict(center_px=center.tolist(), shift_px=shift, donor_gap_px=gap,
                   trial_depth_mm=reference.indentation_depth_mm)
    alternative = replace(reference, center_px=tuple(center))
    try:
        boundary = sphere_contact_for_annotation(frame, alternative, settings).boundary_px
        alternative = replace(alternative, contour_px=boundary.tolist(),
                              semi_axes_px=tuple(np.ptp(boundary, axis=0) / 2))
    except _ERRORS as error:
        return dict(summary, projection_error=str(error)), None
    return summary, alternative


def _preview(path: Path, image: np.ndarray, reference: RegionAnnotation | None,
             automatic: RegionAnnotation | None, folds: list[dict], residuals: list[np.ndarray],
             alternative: RegionAnnotation | None = None, *,
             core_boundaries: Mapping[str, np.ndarray | None] | None = None,
             core_radius_fraction: float | None = None) -> None:
    cores = core_boundaries or {}
    labels = [region for region in (reference, automatic, alternative) if region is not None]
    x0, y0, x1, y1 = _crop(image, labels, folds)
    overlay = image.copy()
    if reference is not None:
        _outline(overlay, reference, _REFERENCE_COLOR, core_boundary_px=cores.get('reference'))
    if automatic is not None:
        _outline(overlay, automatic, _AUTOMATIC_COLOR, core_boundary_px=cores.get('automatic'))
    baseline = reference if (reference is not None and reference.status != 'skip') else automatic
    baseline_key = 'reference' if baseline is reference else 'automatic'
    baseline_color = _REFERENCE_COLOR if baseline is reference else _AUTOMATIC_COLOR
    if alternative is None:
        for index, fold in enumerate(folds):
            band = fold.get('color_band')
            if band is not None:
                point = tuple(np.rint(band['center_px']).astype(int))
                cv2.drawMarker(overlay, point, _BAND_COLORS[index], cv2.MARKER_CROSS, 13, 2, cv2.LINE_AA)
        for residual in residuals:
            if baseline is not None:
                _outline(residual, baseline, baseline_color, core_boundary_px=cores.get(baseline_key), thickness=1)
    else:
        _outline(overlay, alternative, _ALTERNATE_COLOR, core_boundary_px=cores.get('alternative'))
        for residual in residuals:
            if baseline is not None:
                _outline(residual, baseline, baseline_color, core_boundary_px=cores.get(baseline_key), thickness=1)
            _outline(residual, alternative, _ALTERNATE_COLOR, core_boundary_px=cores.get('alternative'), thickness=1)
    images = [image, overlay, *residuals]
    while len(images) < 4:
        images.append(np.full_like(image, 55))
    titles = ('OBSERVED', 'REFERENCE / AUTO', 'RESIDUAL A', 'RESIDUAL B')
    tiles = []
    for title, item in zip(titles, images, strict=True):
        tile = item[y0:y1, x0:x1]
        tile = cv2.copyMakeBorder(tile, 24, 4, 4, 4, cv2.BORDER_CONSTANT, value=(28, 29, 33))
        cv2.putText(tile, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .42,
                    (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(tile)
    combined = np.hstack(tiles)
    has_core = core_radius_fraction is not None and core_radius_fraction < 1.0
    footer = 42 if has_core else 25
    combined = cv2.copyMakeBorder(combined, 0, footer, 0, 0, cv2.BORDER_CONSTANT, value=(28, 29, 33))
    legend = ('Green: reference   Orange: automatic   Cyan: RGB candidate, same depth' if alternative else
              'Green: reference   Orange: automatic   Cyan/Magenta: RGB band centers')
    cv2.putText(combined, legend,
                (8, combined.shape[0] - (25 if has_core else 8)), cv2.FONT_HERSHEY_SIMPLEX,
                .38, (235, 235, 235), 1, cv2.LINE_AA)
    if has_core:
        core_legend = f'Dashed: outer ridge (1.0a)   Solid: training core ({core_radius_fraction:g}a)'
        cv2.putText(combined, core_legend,
                    (8, combined.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    .38, (235, 235, 235), 1, cv2.LINE_AA)
    save_png(path, combined)


def _review_card(settings, anchor, models, donor_errors, output, job):
    entry, prior, candidate, group, prepared = job
    key = entry['key']
    errors = list(donor_errors)
    frame = None
    source = None
    try:
        source = load_linear_image(entry['source_image'])
    except _ERRORS as error:
        errors.append(f'源图不可用：{error}')
    try:
        if entry.get('status') != 'prepared':
            raise ValueError('清单未包含已准备的几何')
        frame = prepared or load_initial_frame(entry, settings, anchor)
    except _ERRORS as error:
        errors.append(f'几何不可用：{error}')
    source_matches = None if source is None or frame is None else bool(np.array_equal(source, frame.linear_rgb))
    if source_matches is False:
        errors.append('源图与几何缓存不一致')
    image = source if source is not None else frame.linear_rgb if frame is not None else None
    if image is None:
        image_bgr = np.full((180, 240, 3), 55, np.uint8)
        cv2.putText(image_bgr, 'IMAGE UNAVAILABLE', (12, 95), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (225, 225, 225), 1, cv2.LINE_AA)
    else:
        image_bgr = linear_rgb_to_tracking_bgr8(image)
    active = prior if (prior is not None and prior.status != 'skip') else candidate
    core_ctx = _core_context(frame, settings, active) if (frame is not None and source_matches) else None
    u_grid = core_ctx[0] if core_ctx is not None else None
    details, residuals = [], []
    if frame is not None and source_matches and len(models) == 2:
        for model in models:
            try:
                fold, residual = _fold(frame, model, settings, candidate, prior, u_grid=u_grid)
                details.append(fold)
                residuals.append(residual)
            except _ERRORS as error:
                errors.append(f'独立色差不可用：{error}')
                details.append(dict(error=str(error), color_band=None))
                residuals.append(np.full_like(image_bgr, 55))
    supported = (len(details) == 2 and all(fold.get('donor_support_at_reference', 0) >= 4
                                            for fold in details))
    if len(details) == 2 and not supported:
        errors.append('目标球心附近的同期底色支持不足')
    comparison, alternative = None, None
    if frame is not None and source_matches and supported:
        comparison, alternative = _compare_centers(frame, settings, prior or candidate, details)
    core_boundaries: dict[str, np.ndarray | None] = {}
    if frame is not None and source_matches:
        if core_ctx is not None and active is prior:
            core_boundaries['reference'] = core_ctx[2]
            core_boundaries['automatic'] = _core_boundary_only(frame, settings, candidate)
        elif core_ctx is not None and active is candidate:
            core_boundaries['automatic'] = core_ctx[2]
            core_boundaries['reference'] = _core_boundary_only(frame, settings, prior)
        else:
            core_boundaries['reference'] = _core_boundary_only(frame, settings, prior)
            core_boundaries['automatic'] = _core_boundary_only(frame, settings, candidate)
        if alternative is not None:
            core_boundaries['alternative'] = _core_boundary_only(frame, settings, alternative)
    core_diagnostics = None
    if core_ctx is not None and active is not None and settings.sphere_radius_mm:
        _, a_geom_mm, _, core_count = core_ctx
        fold_peaks = [float(fold['peak_u']) for fold in details if fold.get('peak_u') is not None]
        core_diagnostics = dict(
            contact_core_radius_fraction=settings.contact_core_radius_fraction,
            a_geom_mm=round(a_geom_mm, 4),
            depth_to_radius_ratio=round(float(active.indentation_depth_mm / settings.sphere_radius_mm), 4),
            core_sample_count=core_count,
            peak_u=round(float(np.mean(fold_peaks)), 4) if fold_peaks else None,
            fold_peak_u=[round(val, 4) for val in fold_peaks],
        )
    prefix = f"{int(entry['index']):06d}_{Path(key).stem}"
    image_file = Path('frames') / f'{prefix}.png'
    full_file = Path('full') / f'{prefix}.png'
    _preview(output / image_file, image_bgr, prior if image is not None else None,
             candidate if image is not None else None, details, residuals, alternative,
             core_boundaries=core_boundaries, core_radius_fraction=settings.contact_core_radius_fraction)
    save_png(output / full_file, image_bgr)
    return key, dict(
        status='ready' if source_matches and supported else 'unavailable',
        image_file=image_file.as_posix(), full_image_file=full_file.as_posix(),
        source_image=entry.get('source_image'), source_matches_cache=source_matches,
        cached_source_image=str(frame.source_image) if frame is not None else None,
        preset_group=group,
        reference=_label_summary(prior), automatic=_label_summary(candidate),
        donor_folds=details, center_comparison=comparison, core_diagnostics=core_diagnostics,
        errors=errors,
    )


def build_review_evidence(
    entries: list[dict], settings: CalibrationSettings, anchor: FrameCalibrationData,
    automatic: Mapping[str, RegionAnnotation], reference: Mapping[str, RegionAnnotation],
    groups: Mapping[str, str] | None, output: Path, *, workers: int = 1,
) -> dict[str, dict]:
    """Create per-image review cards and two within-session color comparisons.

    Keys in ``automatic``, ``reference`` and optional ``groups`` are the image
    keys from ``entries``. When preset groups are supplied, an omitted key has
    no donor background. Geometry and source consistency are reported for each
    image. Returned image paths are relative to ``output``.
    """
    if len({entry['key'] for entry in entries}) != len(entries):
        raise ValueError('复核清单中的图像名称必须唯一')
    if len({entry['index'] for entry in entries}) != len(entries):
        raise ValueError('复核清单中的图像序号必须唯一')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sessions, unknown = _groups(entries, groups)
    all_sessions = [(session, True) for session in sessions] + [([index], False) for index in unknown]
    result = {}
    for indices, has_group in all_sessions:
        models, frames, donor_errors = (_backgrounds(indices, entries, settings, anchor, automatic, reference)
                                        if has_group else ([], {}, ['图像光场预设或采集时段未知，缺少独立底色']))
        jobs = []
        for index in indices:
            entry = entries[index]
            key = entry['key']
            jobs.append((entry, reference.get(key), automatic.get(key), groups.get(key) if groups else None,
                         frames.pop(index, None) if workers == 1 else None))
        frames.clear()
        for key, card in frame_results(_review_card, (settings, anchor, models, donor_errors, output), jobs, workers):
            result[key] = card
            if len(result) % 20 == 0:
                print(f'逐图复核材料 {len(result)}/{len(entries)}', flush=True)
    return result
