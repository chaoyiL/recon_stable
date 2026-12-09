"""Train the selected per-frame background and MLP8 pair."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from calibrate.utils.norm_pipeline import CalibrationSettings, contact_normalized_radius_grid
from calibrate.utils.train_normal_mlp import train_normal_mlp
from optical_learning.background import (
    FOURIER_FREQUENCIES,
    WIDTHS,
    BackgroundMLP,
    TrainingOptions,
    fit_background,
)
from optical_learning.samples import prepare_calibration_frame, validate_calibration_frames
from optical_learning.validation import (
    background_false_slope_metrics,
    background_metrics,
    normal_errors,
    normal_metrics,
    split_calibration_images,
)
from utils.color_difference import (
    CAMERA_RGB_TRANSFER_FUNCTION,
    RAW_RESIDUAL_ALIGNMENT,
    RGB_RESIDUAL_ALIGNMENT_KEY,
)
from utils.normal_models import predict_normal_model
from utils.surface_coordinates import COORDINATE_KIND, FRAME_CONVENTION
from utils.surface_domain import DOMAIN_KIND


GENERATION = 'generation_04'
BACKGROUND_OPTIONS = TrainingOptions(epochs=12)


@dataclass(frozen=True)
class FrameSamples:
    key: str
    features: np.ndarray
    rgb: np.ndarray
    normal_valid_mask: np.ndarray
    background_mask: np.ndarray
    contact_mask: np.ndarray
    slopes: np.ndarray
    curvature: np.ndarray
    normals: np.ndarray
    tangent_frames: np.ndarray
    unsmoothed_curvature: np.ndarray | None = None
    contact_u: np.ndarray | None = None
    validation_background_mask: np.ndarray | None = None


def _prepare_frames(records: Iterable[dict], settings, half_width: float) -> tuple[list[FrameSamples], str]:
    frames = []
    reference = None
    for record in records:
        if reference is None:
            reference = {'frame': record['frame']}
        else:
            validate_calibration_frames([reference, record])
        frame = prepare_calibration_frame(record, settings, half_width)
        background, contact = frame.background_valid, frame.contact_valid
        included = frame.normal_valid | background
        rgb = record['observed_color_grid']
        pure_bend = record.get('sample_kind') == 'pure_bend'
        curv = None if pure_bend else np.asarray(record['curvature_grid_per_mm'], np.float32)
        contact_u = None
        if contact.any():
            core_depth = record.get('core_normalization_depth_mm', record.get('indentation_depth_mm'))
            radius = record.get('sphere_radius_mm', settings.sphere_radius_mm)
            if (radius is not None and 'contact_center_parameters' in record
                    and core_depth is not None):
                u_grid, _ = contact_normalized_radius_grid(
                    record['frame'], record['contact_center_parameters'],
                    radius, core_depth,
                )
                contact_u = u_grid[contact]
        elif pure_bend or ('contact_center_parameters' in record
                           and record.get('sphere_radius_mm', settings.sphere_radius_mm) is not None):
            contact_u = np.empty(0, np.float32)
        if pure_bend:
            slopes = np.empty((0, 2), np.float32)
            contact_curvature = np.empty((0, 3), np.float32)
            normals = np.empty((0, 3), np.float32)
            tangent_frames = np.empty((0, 3, 2), np.float32)
            unsmoothed_curvature = None
        else:
            slopes = record['slope_grid'][contact]
            contact_curvature = curv[contact]
            normals = record['reference_normals'][contact]
            tangent_frames = record['tangent_frames'][contact]
            unsmoothed_curvature = curv[included]
        frames.append(FrameSamples(
            record['frame'].image_key, frame.features[included], rgb[included],
            frame.normal_valid[included], background[included], contact[included], slopes,
            contact_curvature, normals, tangent_frames, unsmoothed_curvature, contact_u,
            validation_background_mask=frame.validation_background_valid[included],
        ))
    if reference is None:
        raise ValueError('Training requires at least one frame')
    return frames, reference['frame'].chart.chart_id


def fit_background_samples(features: np.ndarray, colors: np.ndarray, half_width: float) -> BackgroundMLP:
    """Fit on per-frame RGB observations, with equal weight per valid sample."""
    return fit_background(
        features, colors, np.ones(len(colors), np.uint8), BACKGROUND_OPTIONS,
        curvature_smoothing_half_width_mm=half_width,
    )


def _fit_background(frames: list[FrameSamples], half_width: float) -> BackgroundMLP:
    # Allocate the concatenated training arrays once, keeping only one frame's
    # selected copy at a time for large video calibrations.
    count = sum(np.count_nonzero(frame.background_mask) for frame in frames)
    features = np.empty((count, 5), np.float32)
    colors = np.empty((count, 3), np.float32)
    start = 0
    for frame in frames:
        end = start + np.count_nonzero(frame.background_mask)
        features[start:end] = frame.features[frame.background_mask]
        colors[start:end] = frame.rgb[frame.background_mask]
        start = end
    return fit_background_samples(features, colors, half_width)


def _collect_normal_samples(
    frames: list[FrameSamples],
    model: BackgroundMLP,
    half_width: float,
    *,
    collect_background: bool = False,
    background_zero_slope_ratio: float = 0.0,
    contact_core_radius_fraction: float = 1.0,
    seed: int = 42,
    background_eval_per_frame: int = 0,
) -> tuple[dict, list[tuple[str, np.ndarray]], dict | None]:
    if isinstance(background_zero_slope_ratio, bool) or not np.isfinite(background_zero_slope_ratio) \
            or background_zero_slope_ratio < 0:
        raise ValueError('background_zero_slope_ratio must be finite and nonnegative')
    if isinstance(contact_core_radius_fraction, bool) or not np.isfinite(contact_core_radius_fraction) \
            or not 0 < contact_core_radius_fraction <= 1:
        raise ValueError('contact_core_radius_fraction must be in (0, 1]')
    rng = np.random.default_rng(seed)
    fields = {name: [] for name in ('colors', 'slopes', 'groups', 'st', 'curvature', 'normals', 'frames')}
    u_values: list[np.ndarray] = []
    has_u = bool(frames) and all(frame.contact_u is not None for frame in frames)
    errors = []
    bg_eval_colors, bg_eval_st, bg_eval_curv = [], [], []
    for index, frame in enumerate(frames):
        prediction = model.predict(frame.features, curvature_smoothing_half_width_mm=half_width)
        residual = np.asarray(frame.rgb - prediction, np.float32)
        validation_background = frame.validation_background_mask
        if validation_background is None:
            validation_background = frame.background_mask
        if collect_background:
            errors.append((frame.key, -residual[validation_background]))
        contact_indices = np.flatnonzero(frame.contact_mask)
        frame_slopes = np.asarray(frame.slopes, np.float32)
        frame_curv = np.asarray(frame.curvature, np.float32)
        frame_normals = np.asarray(frame.normals, np.float32)
        frame_tangent = np.asarray(frame.tangent_frames, np.float32)
        frame_u = None if frame.contact_u is None else np.asarray(frame.contact_u, np.float32)
        if contact_core_radius_fraction < 1.0:
            if frame_u is None:
                raise ValueError(f'{frame.key}: contact_core_radius_fraction < 1 requires contact_u')
            keep = np.isfinite(frame_u) & (frame_u <= contact_core_radius_fraction)
            contact_indices = contact_indices[keep]
            frame_slopes = frame_slopes[keep]
            frame_curv = frame_curv[keep]
            frame_normals = frame_normals[keep]
            frame_tangent = frame_tangent[keep]
            frame_u = frame_u[keep]
        n_contact = len(contact_indices)
        fields['colors'].append(residual[contact_indices])
        fields['slopes'].append(frame_slopes)
        fields['groups'].append(np.full(n_contact, index, np.int32))
        fields['st'].append(frame.features[contact_indices, :2])
        fields['curvature'].append(frame_curv)
        fields['normals'].append(frame_normals)
        fields['frames'].append(frame_tangent)
        if has_u:
            u_values.append(frame_u)

        if background_eval_per_frame > 0:
            bg_pool = np.flatnonzero(validation_background & frame.normal_valid_mask)
            if len(bg_pool):
                if frame.unsmoothed_curvature is None:
                    raise ValueError(f'{frame.key}: background validation requires unsmoothed_curvature')
                pick = rng.choice(bg_pool, size=min(background_eval_per_frame, len(bg_pool)), replace=False)
                bg_eval_colors.append(residual[pick])
                bg_eval_st.append(frame.features[pick, :2])
                bg_eval_curv.append(frame.unsmoothed_curvature[pick])
        if background_zero_slope_ratio > 0 and n_contact > 0:
            bg_pool = np.flatnonzero(frame.background_mask & frame.normal_valid_mask)
            if len(bg_pool):
                if frame.unsmoothed_curvature is None:
                    raise ValueError(f'{frame.key}: background zero-slope sampling requires unsmoothed_curvature')
                n_bg = min(len(bg_pool), max(1, int(round(background_zero_slope_ratio * n_contact))))
                chosen = rng.choice(bg_pool, size=n_bg, replace=False)
                fields['colors'].append(residual[chosen])
                fields['slopes'].append(np.zeros((n_bg, 2), np.float32))
                fields['groups'].append(np.full(n_bg, index, np.int32))
                fields['st'].append(frame.features[chosen, :2])
                fields['curvature'].append(frame.unsmoothed_curvature[chosen])
                fields['normals'].append(np.tile(np.array([0., 0., 1.], np.float32), (n_bg, 1)))
                fields['frames'].append(np.tile(np.array([[1., 0.], [0., 1.], [0., 0.]], np.float32), (n_bg, 1, 1)))
                if has_u:
                    u_values.append(np.full(n_bg, np.nan, np.float32))

    samples = {name: np.concatenate(values) for name, values in fields.items()}
    if not len(samples['colors']):
        raise ValueError('No valid contact samples available for normal model')
    if has_u:
        samples['u'] = np.concatenate(u_values)
    bg_eval = None
    if bg_eval_colors:
        bg_eval = dict(
            colors=np.concatenate(bg_eval_colors),
            st=np.concatenate(bg_eval_st),
            curvature=np.concatenate(bg_eval_curv),
        )
    return samples, errors, bg_eval


def _normal_samples(
    frames: list[FrameSamples],
    model: BackgroundMLP,
    half_width: float,
    *,
    collect_background: bool = False,
    background_zero_slope_ratio: float = 0.0,
    contact_core_radius_fraction: float = 1.0,
    seed: int = 42,
) -> tuple[dict, list[tuple[str, np.ndarray]]]:
    samples, errors, _ = _collect_normal_samples(
        frames, model, half_width,
        collect_background=collect_background,
        background_zero_slope_ratio=background_zero_slope_ratio,
        contact_core_radius_fraction=contact_core_radius_fraction,
        seed=seed,
    )
    return samples, errors


def _fit_normal(samples: dict, settings, *, select_epoch: bool = True):
    return train_normal_mlp(
        samples['colors'], samples['slopes'], samples['groups'], method='mlp8',
        st=samples['st'], curvature_per_mm=samples['curvature'],
        curvature_valid_mask=np.ones(len(samples['colors']), bool), options=settings.mlp_options,
        select_epoch=select_epoch,
    )


def _normal_validation(
    samples: dict, frames: list[FrameSamples], model, settings: CalibrationSettings,
    *, bg_eval: dict | None = None,
) -> dict:
    core_fraction = settings.contact_core_radius_fraction
    if core_fraction < 1.0:
        if 'u' not in samples:
            raise ValueError('contact_core_radius_fraction < 1 requires u in validation samples')
        keep = np.isfinite(samples['u']) & (samples['u'] <= core_fraction)
        samples = {key: value[keep] for key, value in samples.items()}
    prediction = predict_normal_model(
        samples['colors'], model, st=samples['st'], curvature_per_mm=samples['curvature'],
        curvature_valid_mask=np.ones(len(samples['colors']), bool),
    )
    out_of_range = np.any((samples['colors'] < model.color_min) | (samples['colors'] > model.color_max), axis=1)
    errors = []
    for index, frame in enumerate(frames):
        selected = samples['groups'] == index
        if not np.any(selected):
            continue
        errors.append(normal_errors(
            frame.key, prediction.slopes[selected], samples['slopes'][selected],
            samples['normals'][selected], samples['frames'][selected], out_of_range[selected],
            prediction.supported_mask[selected],
        ))
    if not errors:
        raise ValueError('Whole-image validation requires at least one held-out contact frame')
    result = normal_metrics(errors, settings)
    result['contact_core_radius_fraction'] = core_fraction
    if bg_eval is not None:
        bg_pred = predict_normal_model(
            bg_eval['colors'], model, st=bg_eval['st'], curvature_per_mm=bg_eval['curvature'],
            curvature_valid_mask=np.ones(len(bg_eval['colors']), bool),
        )
        result['background_false_slope'] = background_false_slope_metrics(bg_pred.slopes)
    return result


def _holdout_metrics(training: list[FrameSamples], validation: list[FrameSamples],
                     settings: CalibrationSettings, half_width: float, seed: int,
                     sphere_center_source: str) -> tuple[dict, dict]:
    bg_zero_ratio = float(getattr(settings, 'background_zero_slope_ratio', 0.0))
    core_fraction = settings.contact_core_radius_fraction
    print(f'整图划分为 {len(training)} 帧拟合、{len(validation)} 帧留出。开始拟合背景 MLP。', flush=True)
    background = _fit_background(training, half_width)
    validation_samples, background_errors, val_bg_eval = _collect_normal_samples(
        validation, background, half_width,
        collect_background=True, contact_core_radius_fraction=core_fraction,
        seed=seed, background_eval_per_frame=2000,
    )
    background_validation = background_metrics(background_errors)
    del background_errors
    defect = settings.background_validation_defect
    background_validation['sampling'] = dict(
        ground_truth='same_frame_linear_rgb',
        contact_exclusion_margin_px=settings.background_contact_exclusion_margin_px,
        deep_contact_depth_mm=settings.deep_contact_depth_mm,
        deep_contact_exclusion_margin_px=settings.deep_background_contact_exclusion_margin_px,
        contact_footprint='projected_sphere_silhouette',
        contact_exclusion_distance='euclidean_image_pixels',
        sphere_center_source=sphere_center_source,
        right_edge_defect=asdict(defect) if defect is not None else None,
    )
    for frame, row in zip(validation, background_validation['images'], strict=True):
        row['defect_excluded_samples'] = int(np.count_nonzero(frame.background_mask)) - row['samples']
    background_validation['defect_excluded_samples'] = sum(
        row['defect_excluded_samples'] for row in background_validation['images']
    )
    print(f"背景留出线性 RGB RMSE {background_validation['rgb_rmse']:.6f}。"
          f"开始拟合 MLP8 LUT（核心半径占比 {core_fraction:g}，背景零斜率比例 {bg_zero_ratio:g}）。", flush=True)
    training_samples, _ = _normal_samples(
        training, background, half_width,
        background_zero_slope_ratio=bg_zero_ratio,
        contact_core_radius_fraction=core_fraction, seed=seed,
    )
    candidate = _fit_normal(training_samples, settings)
    normal_validation = _normal_validation(
        validation_samples, validation, candidate, settings, bg_eval=val_bg_eval,
    )
    return background_validation, normal_validation


def _write_holdout_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    normal_validation = report['normal']
    core_fraction = normal_validation.get('contact_core_radius_fraction', report.get('contact_core_radius_fraction', 1.0))
    bg_slope_msg = ''
    if 'background_false_slope' in normal_validation:
        bs = normal_validation['background_false_slope']
        bg_slope_msg = f"，留出背景假斜率 RMS {bs['angle_rms_degrees']:.2f}°（P95 {bs['angle_p95_degrees']:.2f}°）"
    images = normal_validation['images']
    print(f"留出核心区(u≤{core_fraction:g})法向角 RMS {normal_validation['rms_degrees']:.2f}°{bg_slope_msg}，"
          f"逐图通过 {sum(row['passed'] for row in images)}/{len(images)} 帧。报告 {path}", flush=True)


def train_contact_models(
    records: Iterable[dict],
    settings: CalibrationSettings,
    lut_directory: str | Path,
    *,
    background_directory: str | Path,
    curvature_smoothing_half_width_mm: float = 0.0,
    annotation_source: dict | None = None,
    use_internal_validation: bool = True,
    sphere_center_source: str = 'annotated_contact_geometry',
) -> dict:
    """Train background RGB and MLP8 slopes from accepted final-geometry records.

    Each record supplies current-frame RGB, calibrated sphere geometry, slope
    labels and unsmoothed local curvature on the observation grid. Background RGB
    uses points outside the Euclidean image-space guard around the projected
    sphere and curvature smoothed by the specified half-width in mm. MLP8 receives
    raw signed linear RGB residuals, material st, and unsmoothed k11/k12/k22 in
    mm^-1. The contact core and background zero-slope samples follow settings.

    With internal validation, an image holdout scores a separate model pair and
    an inner development split selects the MLP8 epoch. With independent data for
    evaluation, set ``use_internal_validation=False`` to train the exported pair
    once on all supplied records, using the configured MLP8 epoch count.
    """
    if not np.isfinite(curvature_smoothing_half_width_mm) or curvature_smoothing_half_width_mm < 0:
        raise ValueError('Curvature smoothing half-width must be finite and nonnegative')
    half_width = float(curvature_smoothing_half_width_mm)
    bg_zero_ratio = float(getattr(settings, 'background_zero_slope_ratio', 0.0))
    core_fraction = settings.contact_core_radius_fraction
    seed = int((settings.mlp_options or {}).get('seed', 42))
    frames, chart_id = _prepare_frames(records, settings, half_width)
    keys = [frame.key for frame in frames]
    if not use_internal_validation and len(set(keys)) != len(keys):
        raise ValueError('Training requires unique image keys')
    lut_output = Path(lut_directory).expanduser().resolve()
    background_output = Path(background_directory).expanduser().resolve()
    lut_output.mkdir(parents=True, exist_ok=True)
    training = frames
    background_validation = normal_validation = None
    training_report = dict(
        format_version=1, generation=GENERATION, status='training_only', coordinate_chart_id=chart_id,
        training_images=keys, validation_images=[],
        background_only_images=[frame.key for frame in frames if not frame.contact_mask.any()],
        lut_images=[frame.key for frame in frames if frame.contact_mask.any()],
        validation_split='independent_dataset',
        contact_exclusion_margin_px=settings.background_contact_exclusion_margin_px,
        deep_contact_depth_mm=settings.deep_contact_depth_mm,
        deep_contact_exclusion_margin_px=settings.deep_background_contact_exclusion_margin_px,
        lut_max_indentation_depth_mm=settings.lut_max_indentation_depth_mm,
        background_max_indentation_depth_mm=settings.background_max_indentation_depth_mm,
        background_zero_slope_ratio=bg_zero_ratio,
        contact_core_radius_fraction=core_fraction,
        curvature_smoothing_half_width_mm=half_width,
        **{RGB_RESIDUAL_ALIGNMENT_KEY: RAW_RESIDUAL_ALIGNMENT},
    )
    if annotation_source is not None:
        training_report['annotation_source'] = annotation_source
    if use_internal_validation:
        training_indices, validation_indices = split_calibration_images(keys, settings.validation_fraction)
        training = [frames[i] for i in training_indices]
        validation = [frames[i] for i in validation_indices]
        if (not any(frame.contact_mask.any() for frame in training)
                or not any(frame.contact_mask.any() for frame in validation)):
            raise ValueError('Whole-image split requires contact frames in both training and validation')
        background_validation, normal_validation = _holdout_metrics(
            training, validation, settings, half_width, seed, sphere_center_source,
        )
        training_report.update(
            status='passed' if normal_validation['passed'] else 'failed',
            training_images=[frame.key for frame in training],
            validation_images=[frame.key for frame in validation], validation_split='whole_image',
            validation_core_radius_fraction=core_fraction,
            background=background_validation, normal=normal_validation,
        )
        _write_holdout_report(lut_output / 'validation.json', training_report)

    print(f'开始全量拟合 {len(frames)} 帧。', flush=True)
    final_background = _fit_background(frames, half_width)
    samples, _ = _normal_samples(
        frames, final_background, half_width,
        background_zero_slope_ratio=bg_zero_ratio,
        contact_core_radius_fraction=core_fraction, seed=seed,
    )
    final_normal = _fit_normal(samples, settings, select_epoch=use_internal_validation)

    background_output.mkdir(parents=True, exist_ok=True)
    background_file = background_output / 'background_mlp.npz'
    normal_file = lut_output / 'normal_lut.npz'
    report = dict(
        training_report, final_fit='all_images',
        background=dict(model_file=str(background_file),
                        feature_order=['s', 't', 'k11_per_mm', 'k12_per_mm', 'k22_per_mm'],
                        widths=list(WIDTHS), fourier_frequencies=list(FOURIER_FREQUENCIES),
                        options=asdict(BACKGROUND_OPTIONS),
                        training_samples=sum(int(np.count_nonzero(frame.background_mask)) for frame in training),
                        all_samples=sum(int(np.count_nonzero(frame.background_mask)) for frame in frames),
                        validation=background_validation),
        normal=dict(model_file=str(normal_file), method='mlp8',
                    curvature='unsmoothed_local_tangent_frame',
                    background_zero_slope_ratio=bg_zero_ratio,
                    contact_core_radius_fraction=core_fraction,
                    all_samples=len(samples['colors']), validation=normal_validation),
    )
    final_epoch = final_normal.training_info['best_epoch']
    if use_internal_validation:
        report['normal']['best_epoch'] = final_epoch
    else:
        report['background']['sphere_center_source'] = sphere_center_source
        report['normal'].update(epochs=final_epoch, epoch_selection=final_normal.training_info['epoch_selection'])
    metadata = dict(
        method='mlp8', training_generation=GENERATION, validation_status=report['status'],
        coordinate_kind=COORDINATE_KIND,
        coordinate_chart_id=chart_id, coordinate_chart_file='reference_coordinates.npz',
        domain_kind=DOMAIN_KIND, frame_convention=FRAME_CONVENTION,
        residual_domain='material_grid', color_space='linear_rgb',
        rgb_transfer_function=CAMERA_RGB_TRANSFER_FUNCTION, contact_offset_mm=settings.contact_offset_mm,
        reference_image=str(settings.reference_image) if settings.reference_image is not None else None,
        background_model=os.path.relpath(background_file, lut_output),
        background_curvature_smoothing_half_width_mm=half_width,
        normal_curvature_smoothing_half_width_mm=0.0,
        background_zero_slope_ratio=bg_zero_ratio,
        contact_core_radius_fraction=core_fraction,
        **{RGB_RESIDUAL_ALIGNMENT_KEY: RAW_RESIDUAL_ALIGNMENT},
    )
    final_background.save(background_file, chart_id, contact_offset_mm=settings.contact_offset_mm)
    digest = hashlib.sha256()
    with background_file.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    metadata['background_sha256'] = digest.hexdigest()
    replace(final_normal, metadata=metadata).save(normal_file)
    (lut_output / 'training.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report
