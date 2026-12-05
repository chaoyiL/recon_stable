"""用球面实时求交器批量标注压入区，并生成原图叠加预览。"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from calibrate.utils.norm_pipeline import (
    CalibrationSettings,
    FrameCalibrationData,
    initial_calibration_surface,
    load_frame_calibration_data,
)
from optical_anno.background import (
    MAX_BACKGROUND_FRAMES,
    MaterialBackground,
    fit_material_background,
)
from optical_anno.dataset import prepared_frame_path
from optical_anno.evidence import ContactEvidence, sphere_evidence
from optical_anno.fit import FrameFit, fit_contact
from optical_anno.parallel import frame_results
from optical_anno.preview import annotation_metrics, save_png, solver_overlay, write_overviews
from optical_anno.review import review_centers
from optical_anno.storage import write_json
from utils.image_io import linear_rgb_to_tracking_bgr8, load_linear_image
from utils.region_annotations import RegionAnnotation, load_regions, save_regions


def _fit_contact_evidence(
    frame: FrameCalibrationData, anchor: FrameCalibrationData, settings: CalibrationSettings,
    evidence: ContactEvidence,
) -> FrameFit:
    region, diagnostics = fit_contact(
        frame, anchor, settings, evidence.seed_px, evidence.score_boundary,
        radius_hint_px=evidence.radius_hint_px,
    )
    if region is None or evidence.alternate_seed_px is None:
        return region, diagnostics

    alternate = replace(evidence, seed_px=evidence.alternate_seed_px)
    recovery = dict(seed_px=list(alternate.seed_px), accepted=False)
    try:
        candidate, candidate_diagnostics = fit_contact(
            frame, anchor, settings, alternate.seed_px, alternate.score_boundary,
            radius_hint_px=evidence.radius_hint_px,
        )
    except (ValueError, RuntimeError, cv2.error) as error:
        recovery['detail'] = str(error)
        candidate = None
    if candidate is not None:
        recovery.update(_compare_border_candidates(evidence, region, candidate))
        center_shift = np.linalg.norm(np.subtract(region.center_px, candidate.center_px))
        depth_shift = abs(region.indentation_depth_mm - candidate.indentation_depth_mm)
        if center_shift >= 8 or depth_shift >= 1:
            recovery.pop('accepted')
            recovery.update(deferred=True,
                            original_center_px=list(region.center_px),
                            original_depth_mm=region.indentation_depth_mm,
                            candidate_center_px=list(candidate.center_px),
                            candidate_depth_mm=candidate.indentation_depth_mm)
            diagnostics.update(status='review', reason='border_candidates_disagree')
            region = replace(region, status='skip')
        elif recovery['accepted']:
            recovery['original_center_px'] = list(region.center_px)
            region, diagnostics = candidate, candidate_diagnostics
    # The report's top-level seed_px is the original coarse localization.
    diagnostics['border_recovery'] = recovery
    return region, diagnostics


def _compare_border_candidates(evidence: ContactEvidence, baseline: RegionAnnotation,
                               candidate: RegionAnnotation) -> dict:
    # Compare both projected contours with the seed priors removed. Inspect the
    # directional response at the same radius to reject single bright lobes.
    baseline_score, candidate_score = (
        evidence.score_boundary(np.asarray(region.center_px), np.asarray(region.contour_px), use_center_prior=False)
        for region in (baseline, candidate)
    )
    radius = float(np.sqrt(min(np.prod(baseline.semi_axes_px), np.prod(candidate.semi_axes_px))))
    baseline_response, candidate_response = (
        evidence.weakest_color_response(region.center_px, radius) for region in (baseline, candidate)
    )
    accepted = candidate_score > 1.25 * baseline_score and 0 < baseline_response < candidate_response
    return dict(accepted=accepted,
                baseline_score=baseline_score if np.isfinite(baseline_score) else None,
                candidate_score=candidate_score if np.isfinite(candidate_score) else None,
                baseline_weakest_color_response=baseline_response, candidate_weakest_color_response=candidate_response)


def fit_frame(
    entry: dict, image: np.ndarray, background: MaterialBackground,
    anchor: FrameCalibrationData, settings: CalibrationSettings,
    *, prepared: FrameCalibrationData | None = None,
) -> FrameFit:
    if entry['status'] != 'prepared':
        return None, {'status': 'abstain', 'reason': 'geometry_unavailable',
                      'detail': entry.get('message', entry.get('reason', ''))}
    try:
        if prepared is None:
            path = prepared_frame_path(settings.work_dir, entry['index'])
            prepared = load_frame_calibration_data(path, settings)
        if (prepared.image_key != entry['key'] or prepared.image_index != entry['index']
                or prepared.chart.chart_id != anchor.chart.chart_id
                or not np.array_equal(prepared.linear_rgb, image)):
            raise ValueError('图像或几何缓存与清单不一致，请重新准备几何')
        frame = initial_calibration_surface(prepared, anchor)
        evidence = sphere_evidence(frame, background.for_frame(frame), settings)
        region, diagnostics = _fit_contact_evidence(frame, anchor, settings, evidence)
        diagnostics.update(matched_markers=int(prepared.tracking['valid'].sum()),
                           seed_px=list(evidence.seed_px), radius_hint_px=float(evidence.radius_hint_px),
                           photometric_evidence=evidence.diagnostics)
        return region, diagnostics
    except (ValueError, RuntimeError, OSError, cv2.error) as error:
        return None, {'status': 'abstain', 'reason': 'fit_unavailable', 'detail': str(error)}


def _fit_job(background, anchor, settings, job):
    entry, path, prepared = job
    result = fit_frame(entry, load_linear_image(path), background, anchor, settings, prepared=prepared)
    return result, background.overview_crop


def annotate_batch(
    output: Path, settings: CalibrationSettings, manifest: dict, comparison_file: Path | None,
    *, workers: int = 1,
) -> list[RegionAnnotation]:
    root = Path(manifest['image_root'])
    entries = manifest['images']
    paths = [root / row['key'] for row in entries]
    if not paths:
        raise ValueError('几何清单中需要压入图')
    anchor = load_frame_calibration_data(settings.work_dir / 'reference_surface.npz', settings)
    if anchor.chart.chart_id != manifest['coordinate_chart_id']:
        raise ValueError('几何锚点与清单使用了不同的材料坐标')
    candidates = [entry for entry in entries if entry['status'] == 'prepared']
    if not candidates:
        raise ValueError('底色估计需要已准备的曲面几何')
    positions = np.linspace(0, len(candidates) - 1, min(len(candidates), MAX_BACKGROUND_FRAMES), dtype=int)
    background_frames: dict[int, FrameCalibrationData] = {}
    for position in positions:
        entry = candidates[position]
        path = prepared_frame_path(settings.work_dir, entry['index'])
        prepared = load_frame_calibration_data(path, settings)
        if prepared.image_key != entry['key'] or prepared.image_index != entry['index']:
            raise ValueError('底色样本的几何缓存与清单不一致，请重新准备几何')
        background_frames[entry['index']] = initial_calibration_surface(prepared, anchor)
    background = fit_material_background(list(background_frames.values()))
    fitted = []
    jobs = [(entry, path, background_frames.pop(entry['index'], None) if workers == 1 else None)
            for entry, path in zip(entries, paths, strict=True)]
    background_frames.clear()
    overview_crop = background.overview_crop
    for result, (left, top, right, bottom) in frame_results(_fit_job, (background, anchor, settings), jobs, workers):
        fitted.append(result)
        x0, y0, x1, y1 = overview_crop
        overview_crop = min(x0, left), min(y0, top), max(x1, right), max(y1, bottom)
        if len(fitted) % 20 == 0:
            print(f'初次球面拟合 {len(fitted)}/{len(entries)}', flush=True)
    fitted = review_centers(settings, manifest, anchor, fitted, workers=workers)

    comparison = {} if comparison_file is None else load_regions(comparison_file, image_root=root)
    regions, rows = [], []
    previews, comparisons = [], []
    for entry, path, (region, diagnostics) in zip(entries, paths, fitted, strict=True):
        index, key = entry['index'], entry['key']
        row = dict(index=index, image=key, diagnostics=diagnostics)
        title = f'{index:02d} {path.stem.removeprefix("capture_")}'
        if region is not None:
            regions.append(region)
            row.update(center_px=region.center_px, indentation_depth_mm=region.indentation_depth_mm,
                       annotation_status=region.status)
            title += f'  h={region.indentation_depth_mm:.2f} mm'
            if region.status == 'skip':
                title += '  REVIEW'
        else:
            title += '  REVIEW'
        filename = f'{index:02d}_{path.stem}.png'
        image_bgr = linear_rgb_to_tracking_bgr8(load_linear_image(path))
        limit = diagnostics.get('footprint_limit')
        preview_path = output / 'frames' / filename
        save_png(preview_path, solver_overlay(image_bgr, region, limit))
        previews.append((title, preview_path))
        earlier = comparison.get(key)
        if earlier is not None:
            comparison_path = output / 'comparison' / 'frames' / filename
            save_png(comparison_path, solver_overlay(image_bgr, region, limit, comparison=earlier))
            comparisons.append((title, comparison_path))
            if region is not None:
                metrics = annotation_metrics(earlier, region)
                metrics['output_to_comparison_area_ratio'] = metrics.pop('auto_to_visual_area_ratio')
                row['comparison'] = metrics
        rows.append(row)
        outcome = ' | '.join(diagnostics[key] for key in ('status', 'reason', 'detail') if diagnostics.get(key))
        print(f'{index:02d} {path.stem} {outcome}', flush=True)

    save_regions(output / 'regions.yaml', regions, image_root=root)
    write_overviews(output, previews, overview_crop)
    if comparisons:
        write_overviews(output / 'comparison', comparisons, overview_crop)
    report = dict(
        generation='generation_03', geometry_dir=str(settings.work_dir),
        background_method='material_geometry_leave_one_out',
        marker_matching=manifest.get('marker_matching', 'reference_tracking'),
        coordinate_chart_id=anchor.chart.chart_id, images=len(entries),
        prepared_geometry=sum(entry['status'] == 'prepared' for entry in entries),
        automatic_drafts=sum(region.status == 'draft' for region in regions),
        review_pending=sum(region.status == 'skip' for region in regions),
        abstained=len(entries) - len(regions),
        sphere_radius_mm=settings.sphere_radius_mm,
        sphere_diameter_mm=2 * settings.sphere_radius_mm, maximum_depth_mm=settings.sphere_radius_mm,
        sphere_side=settings.sphere_side, background_images=list(background.image_keys),
        per_image=rows,
    )
    report['center_review_counts'] = dict(Counter(
        row['diagnostics'].get('center_review', {}).get('outcome', 'first_pass_abstained') for row in rows
    ))
    write_json(output / 'report.json', report)
    return regions
