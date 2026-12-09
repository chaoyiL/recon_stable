"""Evaluate BackgroundMLP prediction accuracy outside visible 6 mm indentations.

Protocol:
  - Reuses the 24-frame 6 mm sphere session, marker surface fitting, 7 mm
    contact-surface offset, and smoothed background curvature (2.0 mm half-width).
  - Projects the measured sphere and expands its silhouette by the configured
    training margin. The right-edge defect is masked in its annotated row band.
  - Uses same-frame linear RGB as ground truth, with all four image neighbors
    required to pass the edge, indentation, marker, and saturation masks.
  - Reports RGB accuracy and spatial error using the same-frame measurements.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from calibrate.utils.norm_pipeline import parse_settings
from experiments.normal_validation.run import (
    DEFAULT_MODEL,
    DEFAULT_REFERENCE,
    DEFAULT_SESSION,
    DEFAULT_TRANSFORM,
    _cjk_font,
    _transform_point,
)
from experiments.trajectory.runner import read_samples
from optical_learning.background import BackgroundMLP, require_contact_offset
from optical_learning.model import OpticalPair
from optical_learning.validation import background_false_slope_metrics
from reconstruction.get_surface import build_reconstruction_provider
from reconstruction.pipeline import (
    DEFAULT_CONFIG_PATH,
    _fit_current_frame,
    _fit_frame,
    load_sampling_grid,
    sample_material_map,
)
from reconstruction.surface_reconstruction.markers import (
    build_marker_image_mask,
    marker_reference_sizes,
)
from reconstruction.surface_reconstruction.surface import BicubicSurfaceAdapter
from utils.color_difference import signed_difference_preview
from utils.config import (
    get_curvature_smoothing_half_width_mm,
    load_config,
    load_contact_surface_offset_mm,
)
from utils.image_io import linear_rgb_to_tracking_bgr8, load_linear_image
from utils.normal_models import load_normal_model, predict_normal_model
from utils.reconstruction_interface import load_material_coordinate_specs
from utils.region_annotations import RightEdgeDefect
from utils.sphere_geometry import Sphere, sphere_projection_distance_px
from utils.surface_curvature import compute_surface_curvature
from utils.surface_domain import extend_surface
from utils.surface_geometry import (
    OffsetSurface,
    compute_surface_geometry,
)
from utils.surface_projection import CameraModel
from utils.surface_sampling import (
    rasterize_surface_grid,
    sample_linear_rgb_to_surface,
    sample_mask_to_surface,
)


DEFAULT_OUTPUT = Path('assets/reconstruction/background_validation/20261201_guard40_local_defect')
# Original image rows on the 640×480 six-millimeter sphere session.
DEFAULT_DEFECT_ROWS = (201, 246)
DEFAULT_DEFECT_INSET_PX = 18


def _linear_to_bt709_255(rgb: np.ndarray) -> np.ndarray:
    """Encode [0, 1] linear RGB to [0, 255] BT.709 camera display scale."""
    values = np.clip(np.asarray(rgb, np.float64), 0.0, 1.0)
    encoded = np.where(
        values < 0.018,
        4.5 * values,
        1.099 * np.power(values, 0.45) - 0.099,
    )
    return 255.0 * encoded


def _rgb_error_summary(pred: np.ndarray, obs: np.ndarray) -> dict:
    """Summarize pred - obs linear RGB errors (N x 3) and BT.709 8-bit scale."""
    if len(pred) == 0:
        return dict(sample_count=0, rgb_rmse=None)
    p = np.asarray(pred, np.float64)
    o = np.asarray(obs, np.float64)
    diff = p - o
    abs_diff = np.abs(diff)
    sq = diff ** 2
    per_pt_l2 = np.linalg.norm(diff, axis=-1)
    obs_rms = float(np.sqrt(np.mean(o ** 2)))
    rgb_rmse = float(np.sqrt(np.mean(sq)))

    diff_255 = _linear_to_bt709_255(p) - _linear_to_bt709_255(o)
    rmse_255 = float(np.sqrt(np.mean(diff_255 ** 2)))
    mae_255 = float(np.mean(np.abs(diff_255)))
    psnr_linear = float(-20.0 * np.log10(rgb_rmse)) if rgb_rmse > 0 else float('inf')
    psnr_bt709 = float(20.0 * np.log10(255.0 / rmse_255)) if rmse_255 > 0 else float('inf')

    return dict(
        sample_count=int(len(diff)),
        rgb_rmse=rgb_rmse,
        rgb_mae=float(np.mean(abs_diff)),
        rgb_abs_median=float(np.median(abs_diff)),
        rgb_abs_p95=float(np.percentile(abs_diff, 95)),
        rgb_abs_p99=float(np.percentile(abs_diff, 99)),
        l2_mean=float(np.mean(per_pt_l2)),
        l2_median=float(np.median(per_pt_l2)),
        l2_p95=float(np.percentile(per_pt_l2, 95)),
        relative_rmse_pct=float(100.0 * rgb_rmse / obs_rms) if obs_rms > 0 else None,
        channel_rmse=np.sqrt(np.mean(sq, axis=0)).tolist(),
        channel_mae=np.mean(abs_diff, axis=0).tolist(),
        channel_bias_pred_minus_obs=np.mean(diff, axis=0).tolist(),
        channel_abs_p95=np.percentile(abs_diff, 95, axis=0).tolist(),
        bt709_8bit_rmse=rmse_255,
        bt709_8bit_mae=mae_255,
        bt709_8bit_channel_rmse=np.sqrt(np.mean(diff_255 ** 2, axis=0)).tolist(),
        psnr_linear_db=psnr_linear,
        psnr_bt709_db=psnr_bt709,
    )


def _prepare_session_frames(
    session: Path,
    transform_path: Path,
    config_path: Path,
    model_path: Path,
    reference_path: Path,
    *,
    background_model: Path | None = None,
) -> tuple[list[dict], dict]:
    """Fit each frame once and cache the background prediction and RGB samples."""
    transform_data = json.loads(transform_path.read_text(encoding='utf-8'))
    t_m2c = np.asarray(transform_data['T_measurement_to_camera'], np.float64)

    samples = read_samples(session)
    config = load_config(config_path)
    settings = parse_settings(config_path)
    calibration = load_normal_model(model_path)
    bg_smooth = get_curvature_smoothing_half_width_mm(config)
    offset_mm = load_contact_surface_offset_mm(config_path)
    if background_model is None:
        background_path = model_path.parent / calibration.metadata['background_model']
        background = OpticalPair.from_lut(model_path.parent, calibration).background
    else:
        background_path = background_model
        paired_path = (model_path.parent / calibration.metadata['background_model']).resolve()
        if background_path.resolve() == paired_path:
            background = OpticalPair.from_lut(model_path.parent, calibration).background
        else:
            background = BackgroundMLP.load(background_path)
            if background.chart_id != calibration.metadata['coordinate_chart_id']:
                raise ValueError('Background model and material grid use different material charts')
            require_contact_offset(background.contact_offset_mm, offset_mm, 'Background contact_offset_mm')
    require_contact_offset(calibration.metadata.get('contact_offset_mm'), offset_mm,
                           'Normal model contact_offset_mm')
    if background.curvature_smoothing_half_width_mm != bg_smooth:
        raise ValueError('Background model and configuration use different curvature smoothing half-widths')

    reference = load_linear_image(reference_path)
    provider = build_reconstruction_provider(config_path)
    session_obj = provider.session
    ref_fit = _fit_frame(session_obj, reference, '参考图')
    camera = CameraModel(session_obj.camera, session_obj.distortion, reference.shape[:2])
    spec = load_material_coordinate_specs(config_path).observation
    grid = load_sampling_grid(
        model_path.parent / 'lut_material_grid.npz',
        calibration, camera, (spec.rows, spec.columns),
        template_xy_mm=session_obj.xy, contact_offset_mm=offset_mm,
    )
    template_lo, template_hi = session_obj.xy.min(axis=0), session_obj.xy.max(axis=0)
    extrapolated_grid = np.any((grid.parameters < template_lo) | (grid.parameters > template_hi), axis=-1)
    outer10_grid = np.any((grid.st < 0.1) | (grid.st > 0.9), axis=-1)

    ref_bgr = linear_rgb_to_tracking_bgr8(reference)
    sizes = marker_reference_sizes(reference, ref_fit['tracking']['pixels'], tracking_bgr=ref_bgr)

    frames: list[dict] = []
    for sample in samples:
        img_path = session / sample.image_name
        img = load_linear_image(img_path)
        fit = _fit_current_frame(session_obj, img, ref_fit)
        ext = extend_surface(BicubicSurfaceAdapter(session_obj.model, fit['coefficients']), grid.parameter_bounds)
        surf7 = OffsetSurface(ext, offset_mm)
        cur_mask = fit['inner_region'].mask
        map7 = sample_material_map(surf7, camera, grid, cur_mask)

        cur_bgr = linear_rgb_to_tracking_bgr8(img)
        marker_mask = build_marker_image_mask(
            img, fit['tracking']['pixels'], fit.get('marker_fit_valid', fit['tracking']['valid']),
            sizes, tracking_bgr=cur_bgr, fallback_pixels=fit.get('projected_marker_pixels'),
        )
        photo_source = cur_mask & ~marker_mask & np.all(img < 1, axis=-1)
        sampled = sample_linear_rgb_to_surface(img, map7.uv, photo_source)

        bg_curv = compute_surface_curvature(
            map7.xyz, map7.valid_mask, map7.coordinates, session_obj.xy, smoothing_half_width_mm=bg_smooth,
        )
        context = np.concatenate((map7.st, bg_curv.values), axis=-1)
        valid_bg = (
            map7.valid_mask & bg_curv.valid & np.isfinite(context).all(axis=-1)
            & np.all((map7.st >= 0) & (map7.st <= 1), axis=-1)
        )
        valid_photo = valid_bg & sampled.valid

        bg_grid = np.zeros_like(sampled.values, dtype=np.float32)
        bg_grid[valid_bg] = background.predict(
            context[valid_bg].astype(np.float32), curvature_smoothing_half_width_mm=bg_smooth,
        )
        c_gt = _transform_point(t_m2c, sample.truth_mm)

        frame = dict(
            point_id=sample.point_id,
            image_path=img_path,
            image_name=sample.image_name,
            image_shape=img.shape[:2],
            markers=int(fit['tracking']['valid'].sum()),
            reprojection_rms_px=float(fit['info']['reprojection_rms_px']),
            c_gt=c_gt,
            obs_grid=sampled.values.astype(np.float32),
            bg_grid=bg_grid.astype(np.float32),
            uv_grid=map7.uv.astype(np.float32),
            valid_photo=valid_photo,
            inner_mask=cur_mask,
        )
        if background_model is None:
            geom7 = compute_surface_geometry(map7.xyz, map7.valid_mask)
            valid_normal = valid_photo & geom7['valid']
            residual = np.zeros_like(sampled.values, dtype=np.float32)
            residual[valid_photo] = sampled.values[valid_photo] - bg_grid[valid_photo]
            tensor = geom7['curvature_tensor']
            curv_local = np.stack(
                (tensor[..., 0, 0], tensor[..., 0, 1], tensor[..., 1, 1]), axis=-1,
            ).astype(np.float32)
            pred = predict_normal_model(
                residual, calibration, valid_normal, st=map7.st,
                curvature_per_mm=curv_local, curvature_valid_mask=geom7['valid'],
            )
            frame.update(
                valid_slope_bg=valid_normal & pred.supported_mask,
                slopes_grid=pred.slopes.astype(np.float32),
            )
        frames.append(frame)

    meta = dict(
        camera=camera,
        grid=grid,
        extrapolated_grid=extrapolated_grid,
        outer10_grid=outer10_grid,
        config_margin_px=settings.background_contact_exclusion_margin_px,
        validation_defect=settings.background_validation_defect,
        bg_smooth_mm=bg_smooth,
        offset_mm=offset_mm,
        background_model=background_path,
    )
    return frames, meta


def _contour_from_mask(mask: np.ndarray) -> list[np.ndarray]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c.reshape(-1, 2) for c in contours if len(c) >= 3]


def _load_reference_benchmarks(model_path: Path) -> dict:
    """Load training holdout and historical independent-video background RMSE for context."""
    benchmarks: dict = {}
    training_json = model_path.parent / 'training.json'
    if training_json.is_file():
        data = json.loads(training_json.read_text(encoding='utf-8'))
        bg_val = data.get('background', {}).get('validation', {})
        bg_slope = data.get('normal', {}).get('validation', {}).get('background_false_slope', {})
        benchmarks['training_holdout_126f'] = dict(
            source=str(training_json),
            contact_exclusion_margin_px=data.get('contact_exclusion_margin_px'),
            sample_count=bg_val.get('sample_count'),
            rgb_rmse=bg_val.get('rgb_rmse'),
            channel_rmse=bg_val.get('channel_rmse'),
            background_false_slope_rms_deg=bg_slope.get('angle_rms_degrees'),
        )
    indep_json = Path('optical_learning/assets/validation/20261125_162151_214566/validation.json')
    if indep_json.is_file():
        data = json.loads(indep_json.read_text(encoding='utf-8'))
        bg_val = data.get('background', {})
        benchmarks['independent_video_69f_8mm'] = dict(
            source=str(indep_json),
            contact_exclusion_margin_px=data.get('contact_exclusion_margin_px'),
            sample_count=bg_val.get('sample_count'),
            rgb_rmse=bg_val.get('rgb_rmse'),
            channel_rmse=bg_val.get('channel_rmse'),
        )
    return benchmarks


def _evaluate_margin_tier(
    obs: np.ndarray,
    pred: np.ndarray,
    valid_photo: np.ndarray,
    outside_mask: np.ndarray,
    valid_slope_bg: np.ndarray | None,
    slopes: np.ndarray | None,
    meta: dict,
    frame_ids: list[int],
) -> dict:
    """Compute comprehensive accuracy, region, static/dynamic, and false-slope metrics for one margin."""
    mask = valid_photo & outside_mask
    overall = _rgb_error_summary(pred[mask], obs[mask])

    extrap = meta['extrapolated_grid']
    outer10 = meta['outer10_grid']
    s_arr = meta['grid'].st[..., 0]
    t_arr = meta['grid'].st[..., 1]

    regions = {
        'all_valid': overall,
        'inside_markers': _rgb_error_summary(pred[mask & ~extrap[None]], obs[mask & ~extrap[None]]),
        'extrapolated_border': _rgb_error_summary(pred[mask & extrap[None]], obs[mask & extrap[None]]),
        'inner_st_10_90': _rgb_error_summary(pred[mask & ~outer10[None]], obs[mask & ~outer10[None]]),
        'outer_10pct_st': _rgb_error_summary(pred[mask & outer10[None]], obs[mask & outer10[None]]),
        'left_edge_t_lt_005': _rgb_error_summary(pred[mask & (t_arr < 0.05)[None]], obs[mask & (t_arr < 0.05)[None]]),
        'right_edge_t_gt_095': _rgb_error_summary(pred[mask & (t_arr > 0.95)[None]], obs[mask & (t_arr > 0.95)[None]]),
        'bottom_edge_s_lt_005': _rgb_error_summary(pred[mask & (s_arr < 0.05)[None]], obs[mask & (s_arr < 0.05)[None]]),
        'top_edge_s_gt_095': _rgb_error_summary(pred[mask & (s_arr > 0.95)[None]], obs[mask & (s_arr > 0.95)[None]]),
    }

    # Per-frame RMSE summary
    frame_rmses = []
    frame_rmses_in = []
    for idx in range(len(frame_ids)):
        mf = mask[idx]
        mfi = mf & ~extrap
        frame_rmses.append(float(np.sqrt(np.mean((pred[idx][mf] - obs[idx][mf]).astype(np.float64) ** 2))))
        frame_rmses_in.append(float(np.sqrt(np.mean((pred[idx][mfi] - obs[idx][mfi]).astype(np.float64) ** 2))))
    overall['frame_count'] = len(frame_ids)
    overall['per_frame_rmse_mean'] = float(np.mean(frame_rmses))
    overall['per_frame_rmse_std'] = float(np.std(frame_rmses, ddof=1))
    overall['per_frame_rmse_min'] = float(np.min(frame_rmses))
    overall['per_frame_rmse_max'] = float(np.max(frame_rmses))
    overall['inside_markers_per_frame_rmse_mean'] = float(np.mean(frame_rmses_in))
    overall['inside_markers_per_frame_rmse_std'] = float(np.std(frame_rmses_in, ddof=1))

    # Static spatial error vs frame-varying dynamic error decomposition
    counts = mask.sum(axis=0)
    has_any = counts >= 1
    has_multi = counts >= 2
    obs_mean = np.sum(obs.astype(np.float64) * mask[..., None], axis=0) / np.maximum(counts[..., None], 1)
    pred_mean = np.sum(pred.astype(np.float64) * mask[..., None], axis=0) / np.maximum(counts[..., None], 1)
    static_diff = (pred_mean - obs_mean)[has_any]
    static_diff_in = (pred_mean - obs_mean)[has_any & ~extrap]

    m_multi = mask & has_multi[None]
    obs_dyn = (obs.astype(np.float64) - obs_mean[None])[m_multi]
    pred_dyn = (pred.astype(np.float64) - pred_mean[None])[m_multi]
    err_dyn = pred_dyn - obs_dyn
    obs_dyn_rms = float(np.sqrt(np.mean(obs_dyn ** 2)))
    pred_dyn_rms = float(np.sqrt(np.mean(pred_dyn ** 2)))
    err_dyn_rms = float(np.sqrt(np.mean(err_dyn ** 2)))
    dyn_var_explained = float(1.0 - (err_dyn_rms ** 2) / (obs_dyn_rms ** 2)) if obs_dyn_rms > 0 else None

    m_multi_in = m_multi & ~extrap[None]
    obs_dyn_in = (obs.astype(np.float64) - obs_mean[None])[m_multi_in]
    pred_dyn_in = (pred.astype(np.float64) - pred_mean[None])[m_multi_in]
    err_dyn_in = pred_dyn_in - obs_dyn_in
    obs_dyn_in_rms = float(np.sqrt(np.mean(obs_dyn_in ** 2)))
    pred_dyn_in_rms = float(np.sqrt(np.mean(pred_dyn_in ** 2)))
    err_dyn_in_rms = float(np.sqrt(np.mean(err_dyn_in ** 2)))
    dyn_var_explained_in = float(1.0 - (err_dyn_in_rms ** 2) / (obs_dyn_in_rms ** 2)) if obs_dyn_in_rms > 0 else None

    decomposition = dict(
        covered_grid_points=int(has_any.sum()),
        multi_frame_grid_points=int(has_multi.sum()),
        static_spatial_rmse=float(np.sqrt(np.mean(static_diff ** 2))),
        static_spatial_channel_rmse=np.sqrt(np.mean(static_diff ** 2, axis=0)).tolist(),
        static_spatial_inside_markers_rmse=float(np.sqrt(np.mean(static_diff_in ** 2))),
        dynamic_obs_variation_rms=obs_dyn_rms,
        dynamic_pred_variation_rms=pred_dyn_rms,
        dynamic_residual_rms=err_dyn_rms,
        dynamic_variance_explained=dyn_var_explained,
        inside_markers_dynamic_obs_variation_rms=obs_dyn_in_rms,
        inside_markers_dynamic_pred_variation_rms=pred_dyn_in_rms,
        inside_markers_dynamic_residual_rms=err_dyn_in_rms,
        inside_markers_dynamic_variance_explained=dyn_var_explained_in,
    )

    result = dict(
        overall=overall,
        regions=regions,
        temporal_decomposition=decomposition,
    )
    if valid_slope_bg is not None and slopes is not None:
        slope_mask = valid_slope_bg & outside_mask
        slope_mask_in = slope_mask & ~extrap[None]
        result['downstream_false_slope'] = dict(
            all_valid=background_false_slope_metrics(slopes[slope_mask]),
            inside_markers=background_false_slope_metrics(slopes[slope_mask_in]),
        )
    return result


def _plot_exclusion_overlays(
    frames: list[dict],
    distance_images: list[np.ndarray],
    defect_masks: list[np.ndarray],
    per_frame_rows: list[dict],
    margin_px: int,
    output: Path,
) -> None:
    """Show the geometric background selection on each original image."""
    fp_title = _cjk_font(12.2, 'bold')
    fp_sub = _cjk_font(8.2)
    fig = Figure(figsize=(14.5, 11), dpi=150, layout='constrained')
    FigureCanvasAgg(fig)
    fig.suptitle(
        f'24 帧背景选区 · 青线圈出右缘卷边 · 黄线为实测球投影 · 白线为外扩 {margin_px} px',
        fontproperties=fp_title,
    )
    # Elastomer crop across all 24 frames (black frame lies comfortably within u=[90,550], v=[95,315])
    x0, x1, y0, y1 = 88, 552, 92, 318
    for idx, (frame, dist, defect, row) in enumerate(
        zip(frames, distance_images, defect_masks, per_frame_rows, strict=True),
    ):
        ax = fig.add_subplot(6, 4, idx + 1)
        img_rgb = _display_rgb(frame['image_path'])
        guard = dist <= margin_px
        excluded = ~(frame['inner_mask'] & ~defect & ~guard)
        img_rgb[excluded] = (img_rgb[excluded] * 0.72).astype(np.uint8)
        ax.imshow(img_rgb[y0:y1, x0:x1], extent=[x0, x1, y1, y0])

        for cnt in _contour_from_mask(defect):
            ax.plot(cnt[:, 0], cnt[:, 1], '-', color='#00f5d4', lw=0.9)
        for cnt in _contour_from_mask(dist == 0):
            ax.plot(cnt[:, 0], cnt[:, 1], '--', color='#ffd43b', lw=0.9)
        for cnt in _contour_from_mask(guard):
            ax.plot(cnt[:, 0], cnt[:, 1], '-', color='white', lw=1.25, alpha=0.92)

        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_title(
            f"#{frame['point_id']}  N={row['sample_count']:,}  RMSE={row['rgb_rmse']:.4f}",
            fontproperties=fp_sub,
            pad=2.5,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(output, dpi=150)


def _display_rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(linear_rgb_to_tracking_bgr8(load_linear_image(path)), cv2.COLOR_BGR2RGB)


def _plot_error_analysis(rows: list[dict], overall: dict, output: Path) -> None:
    fig = Figure(figsize=(10.5, 3.8), dpi=150, layout='constrained')
    FigureCanvasAgg(fig)
    frame_ax, channel_ax = fig.subplots(1, 2, gridspec_kw={'width_ratios': (2, 1)})
    pids = [row['point_id'] for row in rows]
    frame_ax.plot(pids, [row['rgb_rmse'] for row in rows], 'o-', color='#1f77b4', markersize=4)
    frame_ax.axhline(overall['rgb_rmse'], color='#666666', linestyle='--', linewidth=1)
    frame_ax.set_xticks(pids[::2])
    frame_ax.set_xlabel('帧编号', fontproperties=_cjk_font(10))
    frame_ax.set_ylabel('线性 RGB RMSE', fontproperties=_cjk_font(10))
    frame_ax.set_title('逐帧误差', fontproperties=_cjk_font(11))
    bars = channel_ax.bar(('R', 'G', 'B'), overall['channel_rmse'], color=('#c44e52', '#55a868', '#4c72b0'))
    channel_ax.bar_label(bars, fmt='%.4f', padding=3)
    channel_ax.set_ylim(0, 1.18 * max(overall['channel_rmse']))
    channel_ax.set_title('逐通道误差', fontproperties=_cjk_font(11))
    fig.savefig(output)


def _plot_spatial_error_maps(
    obs: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    frames: list[dict],
    dist_imgs: list[np.ndarray],
    per_frame_rows: list[dict],
    meta: dict,
    margin_px: int,
    output: Path,
) -> None:
    """Plot 24-frame aggregated sensor-space maps and 3 representative frame residual images."""
    fp_title = _cjk_font(12.2, 'bold')
    fp_sub = _cjk_font(9.5, 'bold')
    fp_lbl = _cjk_font(8.5)

    counts = mask.sum(axis=0)
    has = counts >= 1
    obs_mean = np.sum(obs.astype(np.float64) * mask[..., None], axis=0) / np.maximum(counts[..., None], 1)
    pred_mean = np.sum(pred.astype(np.float64) * mask[..., None], axis=0) / np.maximum(counts[..., None], 1)
    sq_mean = np.sum(
        np.mean((pred.astype(np.float64) - obs.astype(np.float64)) ** 2, axis=-1) * mask,
        axis=0,
    ) / np.maximum(counts, 1)
    rmse_map = np.where(has, np.sqrt(sq_mean), np.nan)
    bias_rgb = (pred_mean - obs_mean).astype(np.float32)

    # Orient grid to match image layout: horizontal = t (0..1, 400 cols), vertical = s (1 top .. 0 bottom, 143 rows)
    def to_sensor_view(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 2:
            return arr.T[::-1, :]
        return np.transpose(arr, (1, 0, 2))[::-1, :, :]

    obs_view = to_sensor_view(_linear_to_bt709_255(obs_mean) / 255.0)
    pred_view = to_sensor_view(_linear_to_bt709_255(pred_mean) / 255.0)
    has_view = to_sensor_view(has)
    obs_view = np.where(has_view[..., None], obs_view, 0.0)
    pred_view = np.where(has_view[..., None], pred_view, 0.0)

    # Signed difference preview (amplified x5 around neutral gray 0.5)
    bias_view = np.where(has_view[..., None], np.clip(0.5 + 5.0 * to_sensor_view(bias_rgb), 0.0, 1.0), 0.12)
    rmse_view = to_sensor_view(rmse_map)
    extrap_view = to_sensor_view(meta['extrapolated_grid'])
    marker_contours = _contour_from_mask(~extrap_view)

    fig = Figure(figsize=(16.5, 9.2), dpi=155, layout='constrained')
    FigureCanvasAgg(fig)
    fig.suptitle(
        f'材料域空间误差分布（24 帧外扩 {margin_px} px）与代表帧实测-预测残差图',
        fontproperties=fp_title,
    )
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.25])

    # Row 0-1 left/mid/right: aggregated sensor-space maps
    ax_obs = fig.add_subplot(gs[0, 0])
    ax_obs.imshow(obs_view, extent=[0, 1, 0, 1], aspect='auto')
    ax_obs.set_title('(a) 24 帧远场实测背景均值 (BT.709)', fontproperties=fp_sub)
    ax_obs.set_ylabel('材料坐标 s (底→顶)', fontproperties=fp_lbl)
    ax_obs.set_xticks([])

    ax_pred = fig.add_subplot(gs[0, 1])
    ax_pred.imshow(pred_view, extent=[0, 1, 0, 1], aspect='auto')
    ax_pred.set_title('(b) 24 帧背景光场模型预测均值 (BT.709)', fontproperties=fp_sub)
    ax_pred.set_xticks([])
    ax_pred.set_yticks([])

    ax_bias = fig.add_subplot(gs[0, 2])
    ax_bias.imshow(bias_view, extent=[0, 1, 0, 1], aspect='auto')
    ax_bias.set_title('(c) 平均有符号残差 Pred - Obs (×5, 中性灰=0)', fontproperties=fp_sub)
    ax_bias.set_xticks([])
    ax_bias.set_yticks([])

    # Row 1: full-width RMSE map + marginal t/s error profiles
    ax_rm = fig.add_subplot(gs[1, :2])
    im = ax_rm.imshow(rmse_view, extent=[0, 1, 0, 1], aspect='auto', cmap='magma', vmin=0.0, vmax=0.06)
    h_v, w_v = extrap_view.shape
    for cnt in marker_contours:
        ax_rm.plot(cnt[:, 0] / max(w_v - 1, 1), 1.0 - cnt[:, 1] / max(h_v - 1, 1), '--', color='#00f5d4', lw=1.4)
    ax_rm.set_title('(d) 逐材料点跨帧背景 RMSE（青虚线为 Marker 拟合域边界）', fontproperties=fp_sub)
    ax_rm.set_xlabel('材料坐标 t (左→右)', fontproperties=fp_lbl)
    ax_rm.set_ylabel('材料坐标 s (底→顶)', fontproperties=fp_lbl)
    cbar = fig.colorbar(im, ax=ax_rm, fraction=0.028, pad=0.015)
    cbar.set_label('线性 RGB RMSE (上限截断 0.06)', fontproperties=fp_lbl)

    # Row 1 right: marginal RMSE along t (left->right)
    ax_mt = fig.add_subplot(gs[1, 2])
    t_vals = meta['grid'].st[:, 0, 1]
    row_sq = np.sum(np.mean((pred.astype(np.float64) - obs.astype(np.float64)) ** 2, axis=-1) * mask, axis=(0, 2))
    row_cnt = mask.sum(axis=(0, 2))
    row_rmse = np.where(row_cnt > 0, np.sqrt(row_sq / np.maximum(row_cnt, 1)), np.nan)
    row_in_sq = np.sum(
        np.mean((pred.astype(np.float64) - obs.astype(np.float64)) ** 2, axis=-1) * (mask & ~meta['extrapolated_grid'][None]),
        axis=(0, 2),
    )
    row_in_cnt = (mask & ~meta['extrapolated_grid'][None]).sum(axis=(0, 2))
    row_in_rmse = np.where(row_in_cnt > 0, np.sqrt(row_in_sq / np.maximum(row_in_cnt, 1)), np.nan)
    ax_mt.plot(t_vals, row_rmse, color='#1f77b4', lw=1.6, label='全宽度 (含上下边带)')
    ax_mt.plot(t_vals, row_in_rmse, color='#2ca02c', lw=1.6, label='Marker 域内')
    ax_mt.set_xlim(0.0, 1.0)
    ax_mt.set_ylim(0.0, 0.075)
    ax_mt.set_xlabel('材料坐标 t (0 左端 → 1 右端缺陷侧)', fontproperties=fp_lbl)
    ax_mt.set_ylabel('线性 RGB RMSE', fontproperties=fp_lbl)
    ax_mt.set_title('(e) 沿长轴 t 的背景误差剖面', fontproperties=fp_sub)
    ax_mt.grid(True, alpha=0.3)
    ax_mt.legend(prop=_cjk_font(8.0), loc='upper left')

    # Row 2: frames at the minimum, median, and maximum background RMSE.
    order = np.argsort([r['rgb_rmse'] for r in per_frame_rows])
    rep_indices = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]
    rep_tags = ('最低误差帧', '中位误差帧', '最高误差帧')
    x0, x1, y0, y1 = 88, 552, 92, 318
    for col_i, (f_idx, tag) in enumerate(zip(rep_indices, rep_tags)):
        ax = fig.add_subplot(gs[2, col_i])
        frame = frames[f_idx]
        row = per_frame_rows[f_idx]
        res_grid = (obs[f_idx] - pred[f_idx]).astype(np.float32)
        ras = rasterize_surface_grid(res_grid, frame['uv_grid'], mask[f_idx], frame['image_shape'])
        preview_bgr = signed_difference_preview(ras.values, ras.valid, gain=5.0)
        preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(preview_rgb[y0:y1, x0:x1], extent=[x0, x1, y1, y0])

        dist = dist_imgs[f_idx]
        for cnt in _contour_from_mask(dist == 0):
            ax.plot(cnt[:, 0], cnt[:, 1], '--', color='#ffd43b', lw=1.3)
        for cnt in _contour_from_mask(dist <= margin_px):
            ax.plot(cnt[:, 0], cnt[:, 1], '-', color='white', lw=1.35)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_title(
            f"({chr(ord('f') + col_i)}) {tag} #{frame['point_id']}：Obs-Pred (×5) | "
            f"RMSE={row['rgb_rmse']:.4f}",
            fontproperties=fp_sub,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.savefig(output, dpi=155)


def _write_analysis_text(report: dict, output: Path) -> None:
    inputs = report['inputs']
    overall = report['overall']
    regions = report['regions']
    defect = report['defect_impact']
    low, high = inputs['right_edge_defect_rows']
    channels = ' / '.join(f'{value:.6f}' for value in overall['channel_rmse'])
    biases = ' / '.join(f'{value:+.6f}' for value in overall['channel_bias_pred_minus_obs'])
    lines = [
        '6 mm 压球数据背景光场精度',
        '',
        f"背景模型为 {inputs['background_model']}",
        f"数据为 {inputs['session']} 的 {inputs['frame_count']} 帧",
        f"按实测球心投影整球，在原图以欧氏距离外扩 {inputs['contact_exclusion_margin_px']} px。",
        f"仅在原图 y={low}–{high - 1} px，从逐帧检测到的黑框内侧右缘向内排除 "
        f"{inputs['right_edge_defect_inset_px']} px。",
        '背景真值来自各帧 JPEG，按项目 BT.709 约定解码至线性 RGB。',
        '每个材料网格点的四个双线性邻点都须位于背景区域，并避开 marker 和饱和像素。',
        '',
        f"汇总样本数 {overall['sample_count']:,} 个材料点帧，线性 RGB RMSE {overall['rgb_rmse']:.6f}，"
        f"MAE {overall['rgb_mae']:.6f}，绝对误差 P95 {overall['rgb_abs_p95']:.6f}。",
        f"R / G / B 的 RMSE 为 {channels}，平均有符号误差（预测减实测）为 {biases}。",
        f"逐帧 RMSE 的均值和标准差为 {overall['per_frame_rmse_mean']:.6f} ± "
        f"{overall['per_frame_rmse_std']:.6f}，范围 {overall['per_frame_rmse_min']:.6f}–"
        f"{overall['per_frame_rmse_max']:.6f}。",
        f"显示域 BT.709 8-bit RMSE 为 {overall['bt709_8bit_rmse']:.2f} 个灰阶。",
        f"Marker 拟合域内 RMSE {regions['inside_markers']['rgb_rmse']:.6f}，"
        f"外推域 RMSE {regions['extrapolated_border']['rgb_rmse']:.6f}。",
        '',
        f"同样的压入排除区下，局部遮罩去掉 {defect['removed']['sample_count']:,} 个样本。"
        f"含该处的全选区 RMSE 为 {defect['including_defect']['rgb_rmse']:.6f}。",
    ]
    (output / 'analysis.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(
    session: Path,
    transform_path: Path,
    config_path: Path,
    model_path: Path,
    reference_path: Path,
    output: Path,
    *,
    background_model: Path | None = None,
    radius_mm: float = 3.0,
    defect_rows: tuple[int, int] | None = None,
    defect_inset_px: int | None = None,
) -> dict:
    if not np.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError('Sphere radius must be positive')

    frames, meta = _prepare_session_frames(
        session, transform_path, config_path, model_path, reference_path, background_model=background_model,
    )
    camera: CameraModel = meta['camera']
    margin_px = meta['config_margin_px']
    configured_defect = meta['validation_defect'] or RightEdgeDefect(DEFAULT_DEFECT_ROWS, DEFAULT_DEFECT_INSET_PX)
    defect = RightEdgeDefect(
        configured_defect.rows if defect_rows is None else defect_rows,
        configured_defect.inset_px if defect_inset_px is None else defect_inset_px,
    )

    distance_images = [
        sphere_projection_distance_px(Sphere(frame['c_gt'], radius_mm), camera) for frame in frames
    ]
    defect_masks = [defect.mask(frame['inner_mask']) for frame in frames]
    outside_contact = np.stack([
        sample_mask_to_surface(dist > margin_px, frame['uv_grid'])
        for frame, dist in zip(frames, distance_images, strict=True)
    ])
    outside_defect = np.stack([
        sample_mask_to_surface(~defect, frame['uv_grid'])
        for frame, defect in zip(frames, defect_masks, strict=True)
    ])

    obs = np.stack([frame['obs_grid'] for frame in frames])
    pred = np.stack([frame['bg_grid'] for frame in frames])
    base_valid_photo = np.stack([frame['valid_photo'] for frame in frames])
    valid_photo = base_valid_photo & outside_defect
    if background_model is None:
        valid_slope = np.stack([frame['valid_slope_bg'] for frame in frames]) & outside_defect
        slopes = np.stack([frame['slopes_grid'] for frame in frames])
    else:
        valid_slope = slopes = None
    mask = valid_photo & outside_contact
    with_defect = base_valid_photo & outside_contact
    removed = with_defect & ~outside_defect
    frame_ids = [frame['point_id'] for frame in frames]
    for point_id, eligible in zip(frame_ids, mask, strict=True):
        if not eligible.any():
            raise ValueError(f'Frame {point_id} has no eligible background samples')

    report = _evaluate_margin_tier(
        obs, pred, valid_photo, outside_contact, valid_slope, slopes, meta, frame_ids,
    )
    report['inputs'] = dict(
        session=str(session), transform=str(transform_path), config=str(config_path),
        background_model=os.path.normpath(meta['background_model']),
        reference_image=str(reference_path), sphere_radius_mm=radius_mm,
        frame_count=len(frames), contact_offset_mm=meta['offset_mm'],
        curvature_smoothing_half_width_mm=meta['bg_smooth_mm'],
        contact_exclusion_margin_px=margin_px,
        exclusion_footprint='projected_sphere_silhouette',
        exclusion_distance='euclidean_image_pixels',
        sphere_center_source='measured',
        ground_truth='same_frame_bt709_decoded_linear_rgb',
        right_edge_defect_rows=list(defect.rows), right_edge_defect_inset_px=defect.inset_px,
        row_interval='zero_based_half_open',
    )
    if background_model is None:
        report['inputs']['calibration_model'] = str(model_path)
        report['reference_benchmarks'] = _load_reference_benchmarks(model_path)
    else:
        report['inputs']['material_grid_calibration_model'] = str(model_path)
        report['inputs']['evaluation_mode'] = 'background_only'
    report['defect_impact'] = dict(
        removed=_rgb_error_summary(pred[removed], obs[removed]),
        including_defect=_rgb_error_summary(pred[with_defect], obs[with_defect]),
    )
    rows = []
    for frame, pred_frame, obs_frame, selected, excluded in zip(frames, pred, obs, mask, removed, strict=True):
        result = _rgb_error_summary(pred_frame[selected], obs_frame[selected])
        rows.append(dict(
            point_id=frame['point_id'], image=frame['image_name'], markers=frame['markers'],
            reprojection_rms_px=round(frame['reprojection_rms_px'], 4),
            sample_count=result['sample_count'], defect_removed_sample_count=int(excluded.sum()),
            rgb_rmse=result['rgb_rmse'], rgb_mae=result['rgb_mae'], rgb_abs_p95=result['rgb_abs_p95'],
            r_rmse=result['channel_rmse'][0], g_rmse=result['channel_rmse'][1], b_rmse=result['channel_rmse'][2],
            bt709_8bit_rmse=result['bt709_8bit_rmse'],
        ))

    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    with (output / 'frames.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    _write_analysis_text(report, output)
    _plot_exclusion_overlays(
        frames, distance_images, defect_masks, rows, margin_px, output / 'background_exclusion_overlay_24frames.png',
    )
    _plot_error_analysis(rows, report['overall'], output / 'background_error_analysis.png')
    _plot_spatial_error_maps(
        obs, pred, mask, frames, distance_images, rows, meta, margin_px, output / 'spatial_error_maps.png',
    )
    print(f"背景光场评估完成，外扩 {margin_px} px，线性 RGB RMSE {report['overall']['rgb_rmse']:.6f}，结果位于 {output}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description='24 帧 6 mm 压球数据背景光场模型预测精度评估')
    parser.add_argument('--session', type=Path, default=DEFAULT_SESSION)
    parser.add_argument('--transform', type=Path, default=DEFAULT_TRANSFORM)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument('--calibration', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--background-model', type=Path,
                        help='独立背景模型；--calibration 提供匹配的材料坐标网格')
    parser.add_argument('--reference-image', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--radius-mm', type=float, default=3.0)
    parser.add_argument('--defect-rows', type=int, nargs=2,
                        metavar=('FIRST', 'STOP'), help='右缘缺陷原图行区间，0 起始、右端开区间')
    parser.add_argument('--defect-inset-px', type=int,
                        help='指定行区间内从黑框内侧右缘向内排除的像素数')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(
        args.session, args.transform, args.config, args.calibration,
        args.reference_image, args.output,
        background_model=args.background_model,
        radius_mm=args.radius_mm,
        defect_rows=tuple(args.defect_rows) if args.defect_rows is not None else None,
        defect_inset_px=args.defect_inset_px,
    )


if __name__ == '__main__':
    main()
