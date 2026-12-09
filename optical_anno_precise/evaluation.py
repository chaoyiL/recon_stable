"""Optical validation with point-cloud sphere localization and Hertz-core scoring.

Records use the final-geometry contract from ``optical_learning.samples``.
Sphere positions and XYZ arrays are camera-frame millimetres. RGB values are
linear, and all masks refer to the current frame's observation grid.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import scipy

from calibrate.utils.norm_pipeline import CalibrationSettings, contact_normalized_radius_grid
from experiments.indentation_analysis.geometry import fit_sphere
from experiments.indentation_analysis.tracking import Parameters, Patch, extract_patch, track
from experiments.video_evaluation import MeasurementSeries, VideoTiming, evaluate_video_timing
from optical_learning.background import require_contact_offset
from optical_learning.model import OpticalPair
from optical_learning.samples import prepare_calibration_frame, validate_calibration_frames
from optical_learning.validation import (
    background_false_slope_metrics,
    background_metrics,
    normal_errors,
    normal_metrics,
)
from reconstruction.local_recon import load_local_reconstruction_settings, reconstruct_from_input
from utils.color_difference import CAMERA_RGB_TRANSFER_FUNCTION, RGB_RESIDUAL_ALIGNMENT_KEY, residual_alignment
from utils.config import get_curvature_smoothing_half_width_mm, load_config
from utils.normal_models import predict_normal_model
from utils.surface_coordinates import COORDINATE_KIND, FRAME_CONVENTION
from utils.surface_curvature import compute_surface_curvature
from utils.surface_domain import DOMAIN_KIND
from .blind_core import pack_blind_core_inputs, score_blind_core
from .configuration import calibration_config_sha256


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                                    default=_json_default) + '\n', encoding='utf-8')
    temporary.replace(path)


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def _hash_file(digest, path: Path) -> None:
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    _hash_file(digest, path)
    return digest.hexdigest()


def _hash_array(digest, name: str, values) -> None:
    array = np.ascontiguousarray(values)
    if array.dtype.hasobject:
        raise ValueError(f'{name}: 输入数组必须使用数值或布尔类型')
    digest.update(json.dumps([name, array.shape, array.dtype.str]).encode('utf-8'))
    digest.update(memoryview(array).cast('B'))


def _run_fingerprint(model_path: Path, config_path: Path, pair: OpticalPair,
                     settings: CalibrationSettings, *, threshold_mm: float,
                     min_region_points: int, radial_tolerance_mm: float,
                     save_reconstruction: bool) -> str:
    """Fingerprint model, settings, dependencies and implementation for safe reuse."""
    digest = hashlib.sha256()
    parameters = dict(
        model_path=str(model_path), config_path=str(config_path), settings=asdict(settings),
        threshold_mm=threshold_mm, min_region_points=min_region_points,
        radial_tolerance_mm=radial_tolerance_mm, save_reconstruction=save_reconstruction,
        calibration_config_sha256=calibration_config_sha256(config_path),
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__,
    )
    digest.update(json.dumps(parameters, sort_keys=True, default=_json_default).encode('utf-8'))
    background = (model_path.parent / pair.lut.metadata['background_model']).resolve()
    for path in (model_path, background, settings.reference_image):
        _hash_file(digest, Path(path))
    root = Path(__file__).resolve().parents[1]
    _hash_file(digest, root / 'experiments/video_evaluation.py')
    for directory in ('calibrate', 'experiments/indentation_analysis', 'optical_learning',
                      'optical_anno_precise', 'reconstruction', 'utils'):
        for path in sorted((root / directory).rglob('*.py')):
            digest.update(str(path.relative_to(root)).encode('utf-8'))
            _hash_file(digest, path)
    return digest.hexdigest()


def _frame_fingerprint(record: dict) -> str:
    """Hash exactly the image, geometry, masks and labels used by evaluation."""
    frame = record['frame']
    grid = frame.systems.observation
    digest = hashlib.sha256()
    metadata = dict(image_key=frame.image_key, source_image=str(frame.source_image),
                    capture_frame_id=record.get('capture_frame_id'),
                    capture_elapsed_s=record.get('capture_elapsed_s'), point_id=record.get('point_id'),
                    chart_id=frame.chart.chart_id, chart_domain_kind=frame.chart.domain_kind,
                    grid_chart_id=grid.chart_id, grid_coordinate_kind=grid.coordinate_kind,
                    geometry_stage=frame.geometry_stage,
                    contact_offset_mm=frame.contact_offset_mm, camera_image_shape=frame.camera.image_shape,
                    sphere_radius_mm=record['sphere_radius_mm'],
                    indentation_depth_mm=record['indentation_depth_mm'],
                    core_normalization_depth_mm=record.get('core_normalization_depth_mm'))
    digest.update(json.dumps(metadata, sort_keys=True, default=_json_default).encode('utf-8'))
    _hash_file(digest, Path(frame.source_image))
    arrays = dict(
        linear_rgb=frame.linear_rgb, surface_mask=frame.surface_mask,
        marker_image_mask=frame.marker_image_mask, template_xy_mm=frame.template_xy_mm,
        coefficients=frame.coefficients, camera_matrix=frame.camera.matrix,
        camera_distortion=frame.camera.distortion, xyz=grid.xyz, uv=grid.uv,
        coordinates=grid.coordinates, st=grid.st, grid_valid=grid.valid_mask,
    )
    for name in ('observed_color_grid', 'geometry_valid_mask', 'photometric_valid_mask',
                 'sample_valid_mask', 'slope_grid', 'curvature_grid_per_mm', 'curvature_valid_mask',
                 'reference_normals', 'tangent_frames', 'contact_mask', 'sphere_center_xyz',
                 'contact_center_parameters'):
        arrays[name] = record[name]
    parameters = np.asarray(record['contact_center_parameters'], np.float64).reshape(1, 2)
    arrays['contact_origin'] = frame.surface.evaluate(parameters)
    da, db = frame.surface.first_derivatives(parameters)
    arrays['contact_derivative_a'], arrays['contact_derivative_b'] = da, db
    for name, value in arrays.items():
        _hash_array(digest, name, value)
    return digest.hexdigest()


def _save_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _contact_core_mask(record: dict, core_fraction: float) -> tuple[np.ndarray, float]:
    """Return the rigid-conforming contact core mask (u <= core_fraction) and a_geom."""
    core_depth = record.get('core_normalization_depth_mm', record.get('indentation_depth_mm'))
    if core_depth is None:
        raise ValueError('接触核心区评估需要有效的压入深度 core_normalization_depth_mm')
    u_grid, a_geom = contact_normalized_radius_grid(
        record['frame'], record['contact_center_parameters'],
        float(record['sphere_radius_mm']), float(core_depth),
    )
    if core_fraction >= 1.0:
        return np.ones(u_grid.shape, dtype=bool), a_geom
    return np.isfinite(u_grid) & (u_grid <= core_fraction), a_geom


def _radial_metrics(points: np.ndarray, center: np.ndarray, radius_mm: float, tolerance_mm: float) -> dict:
    residual = np.linalg.norm(np.asarray(points, np.float64) - center, axis=1) - radius_mm
    if not len(residual) or not np.isfinite(residual).all():
        raise ValueError('固定球心径向评价需要有限的接触核心点')
    absolute = np.abs(residual)
    return dict(sample_count=int(len(residual)), rms_mm=float(np.sqrt(np.mean(residual ** 2))),
                mean_signed_mm=float(np.mean(residual)), mae_mm=float(np.mean(absolute)),
                median_abs_mm=float(np.median(absolute)), p95_abs_mm=float(np.percentile(absolute, 95)),
                within_tolerance_fraction=float(np.mean(absolute <= tolerance_mm)))


def _fit_core(points: np.ndarray, radius_mm: float, side_normal: np.ndarray) -> dict:
    """Fit all valid labeled core points (camera XYZ in mm) on the configured physical side."""
    row = dict(status='not_converged', error=None, candidate_count=len(points), fit_point_count=0,
               radial_rmse_mm=None, center_xyz_mm=None, center_error_mm=None)
    try:
        sphere = fit_sphere(points, radius_mm, side_normal=side_normal)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        row['error'] = str(exc)
    else:
        row.update(status='converged', fit_point_count=len(points), fit_in_core_fraction=1.0,
                   center_xyz_mm=sphere.center_xyz_mm.tolist(), radial_rmse_mm=sphere.radial_rms_mm,
                   jacobian_condition=sphere.jacobian_condition)
    return row


def _extract_candidates(result, params: Parameters) -> tuple[dict, dict]:
    """Extract a tracking patch using only the reconstructed cloud and normals."""
    grids = {name: getattr(result, name) for name in (
        'xyz_out', 'displacement', 'valid_mask', 'photometric_valid_mask',
        'reference_normals', 'observed_normals',
    )}
    row = dict(status='contact_detection_failed', error=None,
               candidate_count=0, fit_point_count=0, radial_rmse_mm=None,
               center_xyz_mm=None, center_error_mm=None)
    try:
        patch = extract_patch(grids, params)
    except ValueError as exc:
        row['error'] = str(exc)
        patch = None
    arrays = dict(tracker_present=np.asarray(patch is not None))
    if patch is None:
        return row, arrays

    rc = tuple(patch.rc.T)
    row.update(status='pending', candidate_count=len(patch.xyz), detected_geometric_count=len(patch.geometric_rc))
    arrays.update(
        candidate_rc=patch.rc.astype(np.int32), candidate_xyz=patch.xyz,
        candidate_displacement_mm=result.displacement[rc],
        candidate_baseline_normals=result.reference_normals[rc],
        candidate_selected=np.zeros(len(patch.rc), dtype=bool),
        tracker_baseline=patch.baseline, tracker_axial_normal=patch.axial_normal,
        tracker_side_normal=patch.side_normal, tracker_initial_center=patch.initial_center,
        tracker_geometric_rc=patch.geometric_rc.astype(np.int32),
    )
    return row, arrays


def _load_patch(arrays) -> Patch | None:
    if not bool(arrays['tracker_present']):
        return None
    return Patch(arrays['candidate_xyz'], arrays['tracker_baseline'], arrays['tracker_axial_normal'],
                 arrays['tracker_side_normal'], arrays['tracker_initial_center'], arrays['candidate_rc'],
                 arrays['tracker_geometric_rc'])


def _track_rows(rows: list[dict], caps_dir: Path, params: Parameters):
    """Track timed runs and fit untimed records independently."""
    patches = []
    for index, row in enumerate(rows):
        if row['status'] != 'ok':
            patches.append(None)
            continue
        with np.load(caps_dir / f'{index:06d}.npz', allow_pickle=False) as arrays:
            patches.append(_load_patch(arrays))

    results = [None] * len(rows)
    timed = []
    for index, row in enumerate(rows):
        frame_id, elapsed = row.get('capture_frame_id'), row.get('capture_elapsed_s')
        if frame_id is None and elapsed is None:
            results[index] = track([patches[index]], [0], [0.], params)[0]
        else:
            if (isinstance(frame_id, (bool, np.bool_)) or not isinstance(frame_id, (int, np.integer))
                    or isinstance(elapsed, (bool, np.bool_)) or not isinstance(elapsed, (int, float, np.number))
                    or not np.isfinite(elapsed)):
                raise ValueError('每个视频帧必须同时提供整数采集帧号和有限采集时间')
            timed.append(index)
    if timed:
        ids = np.asarray([rows[i]['capture_frame_id'] for i in timed])
        times = np.asarray([rows[i]['capture_elapsed_s'] for i in timed], dtype=float)
        if np.any(ids[1:] <= ids[:-1]) or np.any(times[1:] <= times[:-1]):
            raise ValueError('采集帧号与采集时间必须严格递增')
        # An untimed record is a boundary even if the surrounding IDs happen
        # to be consecutive.
        for indices in np.split(np.asarray(timed), np.flatnonzero(np.diff(timed) != 1) + 1):
            estimates = track([patches[i] for i in indices],
                              [rows[i]['capture_frame_id'] for i in indices],
                              [rows[i]['capture_elapsed_s'] for i in indices], params)
            for index, estimate in zip(indices, estimates, strict=True):
                results[index] = estimate
    return results


def _apply_fit(row: dict, arrays: dict, estimate, truth: np.ndarray | None) -> None:
    """Keep the blind center fixed while scoring its predicted and labeled cores."""
    fit = row['sphere_fit']
    for key in ('fit_core_intersection_count', 'fit_core_iou', 'fit_in_core_fraction',
                'jacobian_condition', 'region_center_xyz_mm', 'footprint_point_count',
                'footprint_rmse_mm', 'other_points_rmse_mm', 'predicted_core'):
        fit.pop(key, None)
    fit.update(evaluation_point_count=0, fit_points_rmse_mm=None, reference_core_rmse_mm=None)
    arrays['predicted_core_rc'] = np.empty((0, 2), dtype=np.int32)
    if not bool(arrays['tracker_present']):
        fit.update(status='contact_detection_failed', fit_point_count=0,
                   radial_rmse_mm=None, center_xyz_mm=None, center_error_mm=None)
        return
    selected = np.zeros(len(arrays['candidate_rc']), dtype=bool)
    if estimate is None:
        fit.update(status='not_converged', error='时序区域或当前帧球冠拟合失败', fit_point_count=0,
                   radial_rmse_mm=None, center_xyz_mm=None, center_error_mm=None)
    else:
        candidates = arrays['candidate_rc']
        width = int(candidates[:, 1].max()) + 1
        candidate_indices = candidates[:, 0].astype(np.int64) * width + candidates[:, 1]
        fit_indices = estimate.selected_rc[:, 0].astype(np.int64) * width + estimate.selected_rc[:, 1]
        selected = np.isin(candidate_indices, fit_indices)
        if int(selected.sum()) != len(estimate.selected_rc):
            raise ValueError('追踪选点与候选点不一致')
        count = int(selected.sum())
        sphere = estimate.fit
        score, core_rc = score_blind_core(arrays, sphere.center_xyz_mm, row['sphere_radius_mm'],
                                          row['contact_core_radius_fraction'])
        arrays['predicted_core_rc'] = core_rc
        fit.update(status='converged', error=None, fit_point_count=count,
                   fit_points_rmse_mm=sphere.radial_rms_mm, radial_rmse_mm=score['radial_rmse_mm'],
                   predicted_core=score, evaluation_point_count=score['evaluation_point_count'],
                   center_xyz_mm=sphere.center_xyz_mm.tolist(),
                   center_error_mm=None if truth is None else float(np.linalg.norm(sphere.center_xyz_mm - truth)),
                   jacobian_condition=sphere.jacobian_condition,
                   region_center_xyz_mm=estimate.region_center.tolist(),
                   footprint_point_count=estimate.footprint_n,
                   footprint_rmse_mm=estimate.footprint_rmse_mm,
                   other_points_rmse_mm=estimate.other_points_rmse_mm)
        if 'candidate_core' in arrays:
            intersection = int(arrays['candidate_core'][selected].sum())
            union = count + row['core_annotated_count'] - intersection
            fit.update(fit_core_intersection_count=intersection, fit_core_iou=intersection / union,
                       fit_in_core_fraction=intersection / count)
        if len(arrays['radial_xyz']):
            residual = np.linalg.norm(arrays['radial_xyz'].astype(float) - sphere.center_xyz_mm, axis=1)
            fit['reference_core_rmse_mm'] = float(np.sqrt(np.mean((residual - row['sphere_radius_mm'])**2)))
    arrays['candidate_selected'] = selected


def _model_input(record: dict, calibration, residual: np.ndarray, valid: np.ndarray) -> dict:
    frame = record['frame']
    grid = frame.systems.observation
    values = dict(
        xyz=grid.xyz, valid_mask=grid.valid_mask, geometry_valid_mask=record['geometry_valid_mask'],
        geometry_stage=frame.geometry_stage, st=grid.st, color_residual_grid=residual,
        photometric_valid_mask=valid, coordinate_kind=COORDINATE_KIND,
        coordinate_chart_id=frame.chart.chart_id, domain_kind=DOMAIN_KIND,
        frame_convention=FRAME_CONVENTION, residual_domain='material_grid', color_space='linear_rgb',
        rgb_transfer_function=CAMERA_RGB_TRANSFER_FUNCTION, contact_offset_mm=frame.contact_offset_mm,
        **{RGB_RESIDUAL_ALIGNMENT_KEY: residual_alignment(calibration.metadata)},
    )
    if 'background_sha256' in calibration.metadata:
        values['background_sha256'] = calibration.metadata['background_sha256']
    return values


def _reference_metrics(record: dict, pair: OpticalPair, settings: CalibrationSettings, half_width: float,
                       residual: np.ndarray, result, radius: float, radial_tolerance_mm: float,
                       arrays: dict) -> dict:
    """Score the frozen annotation after reconstructing the cloud and extracting its tracking patch."""
    frame = record['frame']
    grid = frame.systems.observation
    center = np.asarray(record['sphere_center_xyz'], np.float64)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('真实球心须为有限的相机坐标')
    samples = prepare_calibration_frame(record, settings, half_width)
    bg_mask = samples.validation_background_valid
    background = background_metrics([(frame.image_key, -residual[bg_mask])])
    background_prediction = predict_normal_model(
        residual, pair.lut, samples.normal_valid & bg_mask, st=grid.st,
        curvature_per_mm=record['curvature_grid_per_mm'],
        curvature_valid_mask=record['curvature_valid_mask'],
    )
    bg_slope_mask = samples.normal_valid & bg_mask
    background['false_slope'] = (background_false_slope_metrics(background_prediction.slopes[bg_slope_mask])
                                 if bg_slope_mask.any() else None)

    core_fraction = settings.contact_core_radius_fraction
    core_mask, a_geom = _contact_core_mask(record, core_fraction)
    contact = samples.contact_valid & core_mask
    normals = None
    if contact.any():
        pred = predict_normal_model(residual, pair.lut, contact, st=grid.st,
                                    curvature_per_mm=record['curvature_grid_per_mm'],
                                    curvature_valid_mask=record['curvature_valid_mask'])
        out_of_range = np.any((residual < pair.lut.color_min) | (residual > pair.lut.color_max), axis=-1)
        err = normal_errors(frame.image_key, pred.slopes[contact], record['slope_grid'][contact],
                            record['reference_normals'][contact], record['tangent_frames'][contact],
                            out_of_range[contact], pred.supported_mask[contact])
        normals = normal_metrics([err], settings)

    labeled = np.asarray(record['contact_mask'], bool)
    labeled_core = labeled & core_mask
    radial_mask = labeled_core & result.valid_mask & result.photometric_valid_mask
    radial_mask &= np.isfinite(result.xyz_out).all(axis=-1) & np.isfinite(grid.xyz).all(axis=-1)
    core_xyz = result.xyz_out[radial_mask]
    reference = dict(annotated_count=int(labeled.sum()), core_annotated_count=int(labeled_core.sum()),
                     a_geom_mm=a_geom, background=background, normals=normals)
    if len(core_xyz):
        side_normal = settings.side * np.mean(result.reference_normals[radial_mask], axis=0, dtype=np.float64)
        reference.update(radial=_radial_metrics(core_xyz, center, radius, radial_tolerance_mm),
                         baseline_radial=_radial_metrics(grid.xyz[radial_mask], center, radius, radial_tolerance_mm),
                         reference_core_fit=_fit_core(core_xyz, radius, side_normal))
        arrays['fit_side_normal'] = side_normal
    arrays.update(radial_rc=np.argwhere(radial_mask).astype(np.int32), radial_xyz=core_xyz,
                  radial_baseline_xyz=grid.xyz[radial_mask], sphere_center_xyz_mm=center)
    if bool(arrays['tracker_present']):
        rc = tuple(arrays['candidate_rc'].T)
        arrays.update(candidate_annotated=labeled[rc], candidate_core=labeled_core[rc])
    return reference


def _evaluate_frame(record: dict, pair: OpticalPair, settings: CalibrationSettings, local_settings,
                    half_width: float, params: Parameters, *,
                    radial_tolerance_mm: float) -> tuple[dict, dict, object]:
    frame = record['frame']
    grid = frame.systems.observation
    smooth = compute_surface_curvature(grid.xyz, grid.valid_mask, grid.coordinates, frame.template_xy_mm,
                                       smoothing_half_width_mm=half_width)
    features = np.concatenate((grid.st, smooth.values), axis=-1).astype(np.float32)
    rgb = np.asarray(record['observed_color_grid'], np.float32)
    valid = (np.asarray(record['photometric_valid_mask'], bool) & grid.valid_mask & smooth.valid
             & np.isfinite(features).all(axis=-1) & np.isfinite(rgb).all(axis=-1)
             & np.all((grid.st >= 0) & (grid.st <= 1), axis=-1))
    residual = pair.residual(features, rgb, valid)
    result = reconstruct_from_input(_model_input(record, pair.lut, residual, valid), pair.lut, local_settings)
    result = replace(result, overall_curvature=smooth, st=grid.st, coordinate_chart_id=frame.chart.chart_id)
    sphere_fit, arrays = _extract_candidates(result, params)
    arrays.update(pack_blind_core_inputs(frame, result))
    radius = params.radius_mm
    arrays.update(sphere_radius_mm=np.asarray(radius), radial_xyz=np.empty((0, 3), dtype=np.float64),
                  radial_rc=np.empty((0, 2), dtype=np.int32))
    label_center = np.asarray(record['sphere_center_xyz']).tolist()
    row = dict(image_key=frame.image_key, image_path=str(frame.source_image),
               point_id=record.get('point_id'), capture_frame_id=record.get('capture_frame_id'),
               capture_elapsed_s=record.get('capture_elapsed_s'), sphere_center_xyz_mm=label_center,
               label_sphere_center_xyz_mm=label_center, sphere_radius_mm=radius,
               contact_core_radius_fraction=settings.contact_core_radius_fraction, sphere_fit=sphere_fit,
               background=None, normals=None, radial=None, baseline_radial=None, reference_core_fit=None,
               solver=dict(istop=int(result.solver_istop), iterations=int(result.solver_iterations),
                           residual_norm=float(result.solver_residual_norm)))
    try:
        row.update(_reference_metrics(record, pair, settings, half_width, residual, result, radius,
                                      radial_tolerance_mm, arrays))
    except ValueError as exc:
        row['reference_evaluation_error'] = str(exc)
    return row, arrays, result


def _frame_summary(rows: list[dict], section: str, metric: str) -> dict:
    selected = [row[section] for row in rows if row.get(section) is not None
                and row[section].get(metric) is not None]
    if not selected:
        return dict(frame_count=0, per_frame_mean=None, per_frame_std=None)
    values = np.asarray([item[metric] for item in selected], np.float64)
    return dict(frame_count=len(values), per_frame_mean=float(values.mean()),
                per_frame_std=float(values.std(ddof=1)) if len(values) > 1 else None)


def _weighted_rms(rows: list[dict], section: str, metric: str) -> float | None:
    selected = [row[section] for row in rows if row.get(section) is not None
                and row[section].get(metric) is not None]
    count = sum(item['sample_count'] for item in selected)
    if not count:
        return None
    return float(np.sqrt(sum(item['sample_count'] * item[metric] ** 2 for item in selected) / count))


def _weighted_mean(rows: list[dict], section: str, metric: str) -> float | None:
    selected = [row[section] for row in rows if row.get(section) is not None
                and row[section].get(metric) is not None]
    count = sum(item['sample_count'] for item in selected)
    if not count:
        return None
    return float(sum(item['sample_count'] * item[metric] for item in selected) / count)


def _summary(rows: list[dict], *, model_path: Path, config_path: Path, half_width: float,
             tracking: Parameters, radial_tolerance_mm: float, core_fraction: float,
             model_core_fraction: float | None = None) -> dict:
    ok = [row for row in rows if row['status'] == 'ok']
    fits = [row['sphere_fit'] for row in ok if row['sphere_fit']['status'] == 'converged']
    fit_values = np.asarray([fit['radial_rmse_mm'] for fit in fits if fit['radial_rmse_mm'] is not None], np.float64)
    center_errors = np.asarray([fit['center_error_mm'] for fit in fits if fit['center_error_mm'] is not None],
                               np.float64)
    center_offsets = [np.asarray(row['sphere_fit']['center_xyz_mm']) - row['evaluation_sphere_center_xyz_mm']
                      for row in ok if row['sphere_fit']['status'] == 'converged'
                      and row.get('evaluation_sphere_center_xyz_mm') is not None]
    radial = _frame_summary(ok, 'radial', 'rms_mm')
    radial['all_points_rms_mm'] = _weighted_rms(ok, 'radial', 'rms_mm')
    radial['per_frame_mean_signed_mm'] = _frame_summary(ok, 'radial', 'mean_signed_mm')['per_frame_mean']
    radial['per_frame_within_tolerance_mean'] = _frame_summary(ok, 'radial', 'within_tolerance_fraction')['per_frame_mean']
    background = _frame_summary(ok, 'background', 'rgb_rmse')
    background['all_points_rgb_rmse'] = _weighted_rms(ok, 'background', 'rgb_rmse')
    normals = _frame_summary(ok, 'normals', 'rms_degrees')
    normals['all_points_rms_degrees'] = _weighted_rms(ok, 'normals', 'rms_degrees')
    normals['out_of_range_fraction'] = _weighted_mean(ok, 'normals', 'out_of_range_fraction')
    normals['unsupported_fraction'] = _weighted_mean(ok, 'normals', 'unsupported_fraction')
    return dict(
        model_path=str(model_path), config_path=str(config_path),
        method=dict(
            contact_core_radius_fraction=core_fraction,
            model_contact_core_radius_fraction=model_core_fraction,
            fixed_sphere=(
                f'valid rigid-conforming contact core points (u <= {core_fraction:g}): '
                'norm(reconstructed XYZ - measured center) - radius'
            ),
            radial_tolerance_mm=radial_tolerance_mm,
            background='linear RGB predicted minus observed outside sphere silhouette exclusion',
            normals=(
                f'valid points inside rigid-conforming contact core (u <= {core_fraction:g}), '
                'including unsupported predictions'
            ),
            background_curvature_smoothing_half_width_mm=half_width,
            sphere_fit=('blind temporal contact selection and fixed-radius fit to current-frame points; '
                        'radial RMSE scored at that center on all valid points in its predicted contact core'),
            reference_core_fit='diagnostic fit using all valid points in the measured-sphere core',
            tracking=asdict(tracking),
            label_truth='frozen measured sphere used for annotation and optical metrics',
            evaluation_truth='measurement paired at configured video time offset when video timing is supplied',
        ),
        frame_count=len(rows), evaluated_frame_count=len(ok), failed_frame_count=len(rows)-len(ok),
        fixed_sphere_radial=radial,
        baseline_radial=_frame_summary(ok, 'baseline_radial', 'rms_mm'),
        background_rgb=background, normal_errors=normals,
        free_center_sphere_fit=dict(
            converged_frame_count=len(fits),
            paired_converged_frame_count=len(center_errors),
            fit_point_count=sum(fit['fit_point_count'] for fit in fits),
            shape_scored_frame_count=len(fit_values),
            evaluation_point_count=sum(fit['evaluation_point_count'] for fit in fits),
            radial_rmse_per_frame_mean_mm=float(fit_values.mean()) if len(fit_values) else None,
            radial_rmse_per_frame_std_mm=float(fit_values.std(ddof=1)) if len(fit_values) > 1 else None,
            center_error_mean_mm=float(center_errors.mean()) if len(center_errors) else None,
            center_error_std_mm=float(center_errors.std(ddof=1)) if len(center_errors) > 1 else None,
            center_error_rms_mm=float(np.sqrt(np.mean(center_errors ** 2))) if len(center_errors) else None,
            center_bias_xyz_mm=np.mean(center_offsets, axis=0).tolist() if center_offsets else None,
            center_error_std_xyz_mm=np.std(center_offsets, axis=0, ddof=1).tolist() if len(center_offsets) > 1 else None,
        ),
        blind_sphere_on_reference_core=_frame_summary(ok, 'sphere_fit', 'reference_core_rmse_mm'),
        resumed_frame_count=sum(bool(row.get('resumed')) for row in rows),
        per_frame_file='per_frame.csv', frame_details_dir='frames', candidate_points_dir='caps',
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = ('image_key', 'point_id', 'capture_frame_id', 'capture_elapsed_s',
              'status', 'error', 'elapsed_seconds', 'resumed', 'truth_paired',
              'evaluation_truth_x_mm', 'evaluation_truth_y_mm', 'evaluation_truth_z_mm', 'radial_rms_mm',
              'baseline_radial_rms_mm', 'background_rgb_rmse', 'normal_rms_degrees',
              'sphere_fit_status', 'sphere_fit_rmse_mm',
              'sphere_center_error_mm', 'sphere_fit_count', 'sphere_score_count', 'solver_istop', 'solver_iterations')
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            radial, baseline = row.get('radial') or {}, row.get('baseline_radial') or {}
            background, normals = row.get('background') or {}, row.get('normals') or {}
            fit, solver = row.get('sphere_fit') or {}, row.get('solver') or {}
            truth = row.get('evaluation_sphere_center_xyz_mm') or [None, None, None]
            writer.writerow(dict(
                image_key=row.get('image_key'), point_id=row.get('point_id'), status=row['status'],
                capture_frame_id=row.get('capture_frame_id'), capture_elapsed_s=row.get('capture_elapsed_s'),
                error=row.get('error'), elapsed_seconds=row['elapsed_seconds'], resumed=row.get('resumed', False),
                truth_paired=row.get('truth_paired'), evaluation_truth_x_mm=truth[0],
                evaluation_truth_y_mm=truth[1], evaluation_truth_z_mm=truth[2],
                radial_rms_mm=radial.get('rms_mm'),
                baseline_radial_rms_mm=baseline.get('rms_mm'), background_rgb_rmse=background.get('rgb_rmse'),
                normal_rms_degrees=normals.get('rms_degrees'),
                sphere_fit_status=fit.get('status'), sphere_fit_rmse_mm=fit.get('radial_rmse_mm'),
                sphere_center_error_mm=fit.get('center_error_mm'), sphere_fit_count=fit.get('fit_point_count'),
                sphere_score_count=fit.get('evaluation_point_count'),
                solver_istop=solver.get('istop'), solver_iterations=solver.get('iterations'),
            ))
    temporary.replace(path)


def evaluate(records: Iterable[dict], settings: CalibrationSettings, model_path: str | Path,
             output: str | Path, config_path: str | Path, *, save_reconstruction: bool = False,
             threshold_mm: float = .2, min_region_points: int = 100,
             radial_tolerance_mm: float = .25, resume: bool = False, workers: int = 1,
             measurements: MeasurementSeries | None = None,
             video_timing: VideoTiming | None = None) -> dict:
    """Localize the sphere from reconstruction only and score its predicted Hertz core.

    The detection threshold and minimum region size follow the existing
    ``sphere_batch_rmse`` protocol; 0.25 mm is the existing fixed-sphere
    comparison tolerance. Detection parameters govern blind tracking.
    Compact candidate-cap and fixed-sphere points are always saved per frame;
    complete reconstruction grids are optional. Failures are retained per
    frame, so other accepted frames can still be evaluated. ``resume=True``
    reuses successful frames only after checking the run, frame inputs and
    output files against their recorded SHA-256 fingerprints. At most
    ``workers`` frames are in flight. Once all frames are reconstructed,
    candidate regions are tracked together, including on resumed runs.
    For timestamped videos, pass the raw measurement series. The offset and
    scan grid come from config unless explicitly supplied in video_timing.
    The record's original sphere supplies validation labels. Time matching
    and the delay scan score the independently estimated point-cloud centers.
    """
    if not isinstance(settings, CalibrationSettings):
        raise TypeError('settings must be CalibrationSettings')
    settings.require_sphere()
    if video_timing is not None and measurements is None:
        raise ValueError('视频时间评价需要原始测量时间序列')
    if ((measurements is not None and not isinstance(measurements, MeasurementSeries))
            or (video_timing is not None and not isinstance(video_timing, VideoTiming))):
        raise TypeError('Expected MeasurementSeries and VideoTiming')
    if not isinstance(save_reconstruction, bool) or not isinstance(resume, bool):
        raise ValueError('save_reconstruction and resume must be boolean')
    if isinstance(workers, (bool, np.bool_)) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError('workers must be a positive integer')
    workers = int(workers)
    for name, value in (('threshold_mm', threshold_mm), ('radial_tolerance_mm', radial_tolerance_mm)):
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be a positive finite number')
    if isinstance(min_region_points, bool) or not isinstance(min_region_points, int) or min_region_points < 4:
        raise ValueError('min_region_points must be an integer >= 4')
    tracking_params = Parameters(radius_mm=float(settings.sphere_radius_mm),
                                 contact_threshold_mm=float(threshold_mm), min_points=min_region_points)
    model_path = Path(model_path).expanduser().resolve()
    config_path = Path(config_path).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if model_path.name != 'normal_lut.npz':
        raise ValueError('The paired model path must name normal_lut.npz')
    frames_dir = output / 'frames'
    caps_dir = output / 'caps'
    reconstruction_dir = output / 'reconstruction'
    manifest_path = output / 'manifest.json'
    occupied = (manifest_path.exists() or (output / 'summary.json').exists() or (output / 'per_frame.csv').exists()
                or any(path.is_dir() and any(path.iterdir())
                       for path in (frames_dir, caps_dir, reconstruction_dir)))
    if occupied and not resume:
        raise ValueError(f'评估输出目录已有结果，请使用新目录或指定 resume=True: {output}')
    if occupied and not manifest_path.is_file():
        raise ValueError('已有结果缺少指纹清单，请使用新目录重新评估')
    config = load_config(config_path)
    if measurements is not None and video_timing is None:
        video_timing = VideoTiming.from_config(config)
    half_width = get_curvature_smoothing_half_width_mm(config)
    pair = OpticalPair.load(model_path.parent)
    require_contact_offset(pair.lut.metadata.get('contact_offset_mm'), settings.contact_offset_mm,
                           'Normal model contact_offset_mm')
    if pair.background.curvature_smoothing_half_width_mm != half_width:
        raise ValueError('Background model and config use different curvature smoothing')
    model_reference = pair.lut.metadata.get('reference_image')
    if (model_reference is None or settings.reference_image is None
            or Path(model_reference).expanduser().resolve() != settings.reference_image.expanduser().resolve()):
        raise ValueError('评估与模型必须使用同一参考图')
    fingerprint = _run_fingerprint(model_path, config_path, pair, settings, threshold_mm=threshold_mm,
                                   min_region_points=min_region_points, radial_tolerance_mm=radial_tolerance_mm,
                                   save_reconstruction=save_reconstruction)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('run_fingerprint') != fingerprint or not isinstance(manifest.get('frames'), dict):
            raise ValueError('模型、配置、代码或运行选项发生变化，请使用新目录重新评估')
    else:
        manifest = dict(format_version=1, run_fingerprint=fingerprint, frames={})
    frames_dir.mkdir(parents=True, exist_ok=True)
    caps_dir.mkdir(parents=True, exist_ok=True)
    if save_reconstruction:
        reconstruction_dir.mkdir(parents=True, exist_ok=True)
    _write_json(manifest_path, manifest)
    local_settings = load_local_reconstruction_settings(
        config_path, input_override=str(model_path), calibration_override=str(model_path),
        output_override=str(output / 'unused.npz'))
    rows: list[dict] = []
    reference = None
    seen_keys: set[str] = set()
    visited: set[str] = set()

    def enqueue(index: int, record: dict, executor: ThreadPoolExecutor) -> dict:
        nonlocal reference
        if record.get('capture_elapsed_s') is not None and measurements is None:
            raise ValueError('视频评价需要传入原始 WinRDS 测量序列以完成时间配对与延迟扫描')
        start = perf_counter()
        frame = record['frame']
        stem = f'{index:06d}'
        visited.add(stem)
        if reference is None and frame.chart.chart_id != pair.lut.metadata.get('coordinate_chart_id'):
            raise ValueError('评估几何和模型的冻结材料坐标 chart 不一致')
        item = dict(index=index, stem=stem, image_key=frame.image_key, image_path=str(frame.source_image),
                    point_id=record.get('point_id'), capture_frame_id=record.get('capture_frame_id'),
                    capture_elapsed_s=record.get('capture_elapsed_s'), started=start, future=None, row=None,
                    input_fingerprint=None)
        input_fingerprint = None
        mismatch = None
        try:
            if frame.image_key in seen_keys:
                raise ValueError(f'{frame.image_key}: duplicate image key')
            seen_keys.add(frame.image_key)
            if reference is None:
                reference = {'frame': frame}
            else:
                validate_calibration_frames([reference, record])
            if not np.isclose(record['sphere_radius_mm'], settings.sphere_radius_mm, rtol=0, atol=1e-9):
                raise ValueError(f'{frame.image_key}: 测量球半径与评估配置不一致')
            input_fingerprint = _frame_fingerprint(record)
            detail_file = frames_dir / f'{stem}.json'
            old = None
            if resume and stem in manifest['frames'] and detail_file.exists():
                if _file_sha256(detail_file) != manifest['frames'][stem]:
                    mismatch = f'{stem}: 已保存的逐帧结果内容发生变化'
                else:
                    old = json.loads(detail_file.read_text(encoding='utf-8'))
                    old_input = old.get('input_fingerprint')
                    if old_input != input_fingerprint and (old_input is not None or old.get('status') == 'ok'):
                        mismatch = f'{stem}: 图像、球心、几何或其他逐帧输入发生变化'
            if mismatch is not None:
                raise ValueError(mismatch)
            reusable = old is not None and old.get('status') == 'ok'
            if reusable:
                artifacts = [(caps_dir / f'{stem}.npz', old.get('cap_sha256'))]
                if save_reconstruction:
                    artifacts.append((reconstruction_dir / f'{stem}.npz', old.get('reconstruction_sha256')))
                for artifact, expected in artifacts:
                    if not artifact.is_file():
                        reusable = False
                    elif expected is None or _file_sha256(artifact) != expected:
                        mismatch = f'{artifact}: 已保存的评估产物内容发生变化'
                        raise ValueError(mismatch)
            if reusable:
                item['row'] = old
                item['row']['resumed'] = True
                if item['row']['sphere_fit']['status'] != 'contact_detection_failed':
                    item['row']['sphere_fit']['status'] = 'pending'
                if item['row'].get('reference_core_fit'):
                    item['row']['reference_core_fit']['center_error_mm'] = None
                item['row'].pop('evaluation_sphere_center_xyz_mm', None)
                item['row'].pop('truth_paired', None)
            else:
                # Invalidate the previous commit before replacing its files;
                # interruption at any later write leaves it eligible for retry.
                if stem in manifest['frames']:
                    del manifest['frames'][stem]
                    _write_json(manifest_path, manifest)
                item['future'] = executor.submit(
                    _evaluate_frame,
                    record, pair, settings, local_settings, half_width, tracking_params,
                    radial_tolerance_mm=radial_tolerance_mm)
        except Exception as exc:
            if mismatch is not None:
                raise
            item['row'] = dict(image_key=item['image_key'], image_path=item['image_path'],
                               point_id=item['point_id'], capture_frame_id=item['capture_frame_id'],
                               capture_elapsed_s=item['capture_elapsed_s'], status='failed', resumed=False,
                               error=f'{type(exc).__name__}: {exc}')
        item['input_fingerprint'] = input_fingerprint
        return item

    def commit(item: dict) -> dict:
        stem = item['stem']
        row = item['row']
        if item['future'] is not None:
            try:
                row, arrays, result = item['future'].result()
                cap_file = caps_dir / f'{stem}.npz'
                _save_npz(cap_file, **arrays)
                reconstruction_file = reconstruction_dir / f'{stem}.npz'
                if save_reconstruction:
                    result.save(reconstruction_file)
                row.update(status='ok', cap_file=f'caps/{stem}.npz', cap_sha256=_file_sha256(cap_file),
                           reconstruction_file=f'reconstruction/{stem}.npz' if save_reconstruction else None,
                           reconstruction_sha256=_file_sha256(reconstruction_file) if save_reconstruction else None,
                           resumed=False)
            except Exception as exc:
                row = dict(image_key=item['image_key'], image_path=item['image_path'],
                           point_id=item['point_id'], capture_frame_id=item['capture_frame_id'],
                           capture_elapsed_s=item['capture_elapsed_s'], status='failed', resumed=False,
                           error=f'{type(exc).__name__}: {exc}')
        row['input_fingerprint'] = item['input_fingerprint']
        if not row['resumed']:
            row['elapsed_seconds'] = float(perf_counter() - item['started'])
        rows.append(row)
        if not row['resumed']:
            if stem in manifest['frames']:
                del manifest['frames'][stem]
                _write_json(manifest_path, manifest)
            detail_file = frames_dir / f'{stem}.json'
            _write_json(detail_file, row)
            manifest['frames'][stem] = _file_sha256(detail_file)
            _write_json(manifest_path, manifest)
        summary = _summary(rows, model_path=model_path, config_path=config_path, half_width=half_width,
                           tracking=tracking_params, radial_tolerance_mm=radial_tolerance_mm,
                           core_fraction=settings.contact_core_radius_fraction,
                           model_core_fraction=pair.lut.metadata.get('contact_core_radius_fraction'))
        summary['workers'] = workers
        _write_json(output / 'summary.json', summary)
        _write_csv(output / 'per_frame.csv', rows)
        action = 'reused' if row['resumed'] else row['status']
        print(f"[{item['index'] + 1}] {item['image_key']}: {action} {row['elapsed_seconds']:.2f} s", flush=True)
        return summary

    pending = deque()
    summary = None
    with ThreadPoolExecutor(max_workers=workers) as executor:
        try:
            for index, record in enumerate(records):
                pending.append(enqueue(index, record, executor))
                if len(pending) >= workers:
                    summary = commit(pending.popleft())
        except Exception:
            while pending:
                commit(pending.popleft())
            raise
        while pending:
            summary = commit(pending.popleft())
    if not rows:
        raise ValueError('No accepted evaluation records')
    if set(manifest['frames']) - visited:
        raise ValueError('续跑帧数少于已有逐帧结果，请使用完整且顺序一致的帧列表')

    estimates = _track_rows(rows, caps_dir, tracking_params)
    if measurements is not None:
        if any(row.get('capture_frame_id') is None or row.get('capture_elapsed_s') is None for row in rows):
            raise ValueError('视频时间评价需要每帧的采集帧号和采集时间')
        ids = np.asarray([row['capture_frame_id'] for row in rows])
        times = np.asarray([row['capture_elapsed_s'] for row in rows], dtype=float)
        truth, paired = measurements.pair(times, video_timing.offset_ms)
    else:
        truth = np.full((len(rows), 3), np.nan)
        paired = np.zeros(len(rows), dtype=bool)
        for index, row in enumerate(rows):
            if row['status'] == 'ok':
                truth[index] = row['sphere_center_xyz_mm']
                paired[index] = True

    fitted_centers = np.full((len(rows), 3), np.nan)
    for index, (row, estimate, has_truth) in enumerate(zip(rows, estimates, paired, strict=True)):
        stem = f'{index:06d}'
        center = truth[index] if has_truth else None
        row['truth_paired'] = bool(has_truth)
        row['evaluation_sphere_center_xyz_mm'] = center.tolist() if has_truth else None
        # A missing manifest entry marks a retry if the process stops while
        # replacing either the selected-point artifact or its detail file.
        manifest['frames'].pop(stem, None)
        _write_json(manifest_path, manifest)
        if row['status'] == 'ok':
            cap_file = caps_dir / f'{stem}.npz'
            with np.load(cap_file, allow_pickle=False) as stored:
                arrays = {key: stored[key] for key in stored.files}
            _apply_fit(row, arrays, estimate, center)
            if estimate is not None:
                fitted_centers[index] = estimate.fit.center_xyz_mm
            reference_fit = row.get('reference_core_fit')
            if reference_fit and reference_fit['status'] == 'converged':
                reference_fit['center_error_mm'] = (float(np.linalg.norm(reference_fit['center_xyz_mm'] - center))
                                                    if has_truth else None)
            _save_npz(cap_file, **arrays)
            row['cap_sha256'] = _file_sha256(cap_file)
        detail_file = frames_dir / f'{stem}.json'
        _write_json(detail_file, row)
        manifest['frames'][stem] = _file_sha256(detail_file)
        _write_json(manifest_path, manifest)

    summary = _summary(rows, model_path=model_path, config_path=config_path, half_width=half_width,
                       tracking=tracking_params, radial_tolerance_mm=radial_tolerance_mm,
                       core_fraction=settings.contact_core_radius_fraction,
                       model_core_fraction=pair.lut.metadata.get('contact_core_radius_fraction'))
    summary['workers'] = workers
    if measurements is not None:
        summary['video_timing'] = evaluate_video_timing(output, ids, times, fitted_centers, measurements, video_timing)
        summary['video_timing']['center_source'] = 'sphere_fit: blind point-cloud tracking and per-frame sphere fit'
        digest = hashlib.sha256()
        _hash_array(digest, 'measurement_times_s', measurements.times_s)
        _hash_array(digest, 'measurement_xyz_mm', measurements.xyz_mm)
        summary['video_timing']['measurement_series_sha256'] = digest.hexdigest()
        _write_json(output / 'video_timing.json', summary['video_timing'])
    _write_json(output / 'summary.json', summary)
    _write_csv(output / 'per_frame.csv', rows)
    return summary
