"""Evaluate LUT normal accuracy on 6 mm ground-truth spheres inside the rigid-conforming contact core.

Evaluation protocol aligned with ``optical_anno_precise``:
  - Uses the hand-eye measured sphere center ``c_gt = T_measurement_to_camera @ truth_mm``
    and rigid radius ``R = 3.0 mm`` directly on the current-frame contact baseline surface
    (``OffsetSurface(ext, offset_mm)``).
  - Selects valid observation-grid points inside the rigid-conforming contact core
    (``||xyz - c_gt|| < R`` and analytic tangent-plane normalized radius
    ``u = r_perp / a_geom <= contact_core_radius_fraction``) with valid camera-ray
    intersection and ``n_gt · n0 > 0.1``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties

from calibrate.utils.norm_pipeline import DEFAULT_CONTACT_CORE_RADIUS_FRACTION
from experiments.trajectory.runner import read_samples
from optical_learning.background import require_contact_offset
from optical_learning.model import OpticalPair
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
from utils.config import (
    get_curvature_smoothing_half_width_mm,
    load_config,
    load_contact_surface_offset_mm,
)
from utils.image_io import linear_rgb_to_tracking_bgr8, load_linear_image
from utils.normal_models import load_normal_model, predict_normal_model
from utils.reconstruction_interface import load_material_coordinate_specs
from utils.sphere_geometry import Sphere, intersect_sphere_rays, sphere_normals, sphere_silhouette_uv
from utils.surface_curvature import compute_surface_curvature
from utils.surface_domain import extend_surface
from utils.surface_geometry import (
    OffsetSurface,
    compute_surface_geometry,
    local_slopes_to_normals,
    normals_to_local_slopes,
)
from utils.surface_projection import CameraModel, project_points, unproject_rays
from utils.surface_sampling import sample_linear_rgb_to_surface


DEFAULT_SESSION = Path('assets/cali_norm_videos/法向实验')
DEFAULT_TRANSFORM = DEFAULT_CONFIG_PATH.parent / 'assets' / 'camera_measurement_transform.json'
DEFAULT_MODEL = Path('assets/optical_anno_precise/models/lut/normal_lut.npz')
DEFAULT_REFERENCE = Path('assets/reference_flat.npz')
DEFAULT_OUTPUT = Path('assets/reconstruction/normal_validation/optical_anno_precise')
BOTTOM_EDGE_Y_THRESHOLD_MM = 4.5
MINIMUM_NORMAL_DOT = 0.1
TILT_BANDS = ((0.0, 15.0), (15.0, 30.0), (30.0, 45.0), (45.0, 60.0), (60.0, 75.0))


def _transform_point(matrix: np.ndarray, point: np.ndarray) -> np.ndarray:
    return (matrix[:3, :3] @ point) + matrix[:3, 3]


def _cjk_font(size: float = 10.0, weight: str = 'normal') -> FontProperties:
    font_path = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font_path.exists():
        return FontProperties(fname=str(font_path), size=size, weight=weight)
    return FontProperties(size=size, weight=weight)


def _resolve_core_fraction(config: dict, override: float | None) -> float:
    raw = config.get('normal_calibration', {}).get('contact_core_radius_fraction', DEFAULT_CONTACT_CORE_RADIUS_FRACTION)
    value = raw if override is None else override
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or not 0 < float(value) <= 1.0:
        raise ValueError('contact_core_radius_fraction 必须在 (0, 1] 内')
    return float(value)


def _tangent_circle_uv(
    center_xyz: np.ndarray,
    signed_dist: float,
    normal: np.ndarray,
    radius_mm: float,
    camera: CameraModel,
    *,
    samples: int = 96,
) -> np.ndarray:
    """Project a circle of ``radius_mm`` on the local tangent plane into image pixels."""
    if radius_mm <= 0.0:
        return np.empty((0, 2), dtype=np.float64)
    n0 = normal / np.linalg.norm(normal)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n0[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n0, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n0, e1)
    theta = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=True)
    origin = center_xyz - signed_dist * n0
    pts = origin[None, :] + radius_mm * (np.cos(theta)[:, None] * e1[None, :] + np.sin(theta)[:, None] * e2[None, :])
    uv, ok = project_points(pts, camera)
    return uv[ok]


def _prepare_frame_caches(
    session: Path,
    transform_path: Path,
    config_path: Path,
    model_path: Path,
    reference_path: Path,
    radius_mm: float,
    core_fraction: float,
) -> tuple[list[dict], CameraModel]:
    transform_data = json.loads(transform_path.read_text(encoding='utf-8'))
    t_m2c = np.asarray(transform_data['T_measurement_to_camera'], np.float64)

    samples = read_samples(session)
    config = load_config(config_path)
    calibration = load_normal_model(model_path)
    pair = OpticalPair.from_lut(model_path.parent, calibration)
    bg_smooth = get_curvature_smoothing_half_width_mm(config)
    offset_mm = load_contact_surface_offset_mm(config_path)
    require_contact_offset(pair.contact_offset_mm, offset_mm, 'Normal model contact_offset_mm')
    if pair.background.curvature_smoothing_half_width_mm != bg_smooth:
        raise ValueError('Background model and configuration use different curvature smoothing half-widths')

    reference = load_linear_image(reference_path)
    provider = build_reconstruction_provider(config_path)
    s = provider.session
    ref_fit = _fit_frame(s, reference, '参考图')
    camera = CameraModel(s.camera, s.distortion, reference.shape[:2])
    spec = load_material_coordinate_specs(config_path).observation
    grid = load_sampling_grid(
        model_path.parent / 'lut_material_grid.npz',
        calibration, camera, (spec.rows, spec.columns),
        template_xy_mm=s.xy, contact_offset_mm=offset_mm,
    )
    template_lo, template_hi = s.xy.min(axis=0), s.xy.max(axis=0)
    extrapolated_grid = np.any((grid.parameters < template_lo) | (grid.parameters > template_hi), axis=-1)

    ref_bgr = linear_rgb_to_tracking_bgr8(reference)
    sizes = marker_reference_sizes(reference, ref_fit['tracking']['pixels'], tracking_bgr=ref_bgr)

    caches: list[dict] = []
    for sample in samples:
        img_path = session / sample.image_name
        img = load_linear_image(img_path)
        fit = _fit_current_frame(s, img, ref_fit)
        ext = extend_surface(BicubicSurfaceAdapter(s.model, fit['coefficients']), grid.parameter_bounds)
        surf = OffsetSurface(ext, offset_mm)
        cur_mask = fit['inner_region'].mask
        mapped = sample_material_map(surf, camera, grid, cur_mask)

        cur_bgr = linear_rgb_to_tracking_bgr8(img)
        marker_mask = build_marker_image_mask(
            img, fit['tracking']['pixels'], fit.get('marker_fit_valid', fit['tracking']['valid']),
            sizes, tracking_bgr=cur_bgr, fallback_pixels=fit.get('projected_marker_pixels'),
        )
        photo_source = cur_mask & ~marker_mask & np.all(img < 1, axis=-1)
        sampled = sample_linear_rgb_to_surface(img, mapped.uv, photo_source)

        bg_curv = compute_surface_curvature(
            mapped.xyz, mapped.valid_mask, mapped.coordinates, s.xy, smoothing_half_width_mm=bg_smooth,
        )
        geom = compute_surface_geometry(mapped.xyz, mapped.valid_mask)
        context = np.concatenate((mapped.st, bg_curv.values), axis=-1)
        valid_bg = mapped.valid_mask & bg_curv.valid & np.isfinite(context).all(axis=-1)
        valid = valid_bg & sampled.valid & geom['valid']

        bg_grid = np.zeros_like(sampled.values, dtype=np.float32)
        bg_grid[valid_bg] = pair.background.predict(
            context[valid_bg].astype(np.float32), curvature_smoothing_half_width_mm=bg_smooth,
        )
        residual = np.zeros_like(sampled.values, dtype=np.float32)
        residual[valid] = sampled.values[valid] - bg_grid[valid]

        tensor = geom['curvature_tensor']
        curv_local = np.stack((tensor[..., 0, 0], tensor[..., 0, 1], tensor[..., 1, 1]), axis=-1).astype(np.float32)
        pred = predict_normal_model(
            residual, calibration, valid, st=mapped.st,
            curvature_per_mm=curv_local, curvature_valid_mask=geom['valid'],
        )
        n_pred, n_pred_valid = local_slopes_to_normals(pred.slopes, geom['normal'], geom['frame'])
        valid_pred = valid & pred.supported_mask & n_pred_valid

        c_gt = _transform_point(t_m2c, sample.truth_mm)
        in_sphere = valid_pred & (np.linalg.norm(mapped.xyz - c_gt, axis=-1) < radius_mm)
        i_nearest = int(np.argmin(np.linalg.norm(mapped.xyz[valid] - c_gt, axis=-1)))
        n_nearest = geom['normal'][valid][i_nearest]
        signed_dist = float(np.dot(c_gt - mapped.xyz[valid][i_nearest], n_nearest))
        core_depth = float(radius_mm - abs(signed_dist))
        if core_depth > 0.0:
            a_geom = float(np.sqrt(core_depth * (2.0 * radius_mm - core_depth)))
            delta = mapped.xyz - c_gt
            proj = np.einsum('...i,i->...', delta, n_nearest)
            perp_sq = np.maximum(np.sum(delta * delta, axis=-1) - proj * proj, 0.0)
            u_grid = np.sqrt(perp_sq) / a_geom
            in_core = in_sphere if core_fraction >= 1.0 else (in_sphere & np.isfinite(u_grid) & (u_grid <= core_fraction))
        else:
            a_geom = 0.0
            in_core = np.zeros_like(in_sphere, dtype=bool)

        uv_in = mapped.uv[in_core]
        rays, ray_ok = unproject_rays(uv_in, camera)
        caches.append(dict(
            point_id=sample.point_id,
            image_path=img_path,
            image_name=sample.image_name,
            markers=int(fit['tracking']['valid'].sum()),
            reprojection_rms_px=float(fit['info']['reprojection_rms_px']),
            c_gt=c_gt,
            n_nearest=n_nearest,
            signed_distance_mm=signed_dist,
            indentation_depth_mm=float(radius_mm - signed_dist),
            a_geom_mm=a_geom,
            core_radius_fraction=core_fraction,
            is_bottom_edge=bool(c_gt[1] > BOTTOM_EDGE_Y_THRESHOLD_MM),
            uv=uv_in[ray_ok],
            rays=rays[ray_ok],
            extrapolated=extrapolated_grid[in_core][ray_ok],
            n_pred=n_pred[in_core][ray_ok],
            slopes_pred=pred.slopes[in_core][ray_ok],
            n0=geom['normal'][in_core][ray_ok],
            frame=geom['frame'][in_core][ray_ok],
            radius_mm=radius_mm,
        ))
    return caches, camera


def _evaluate_frame_points(item: dict) -> dict:
    if len(item['rays']) == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=bool)
        return dict(
            valid=empty_b, extrapolated=empty_b, uv=np.empty((0, 2), dtype=np.float64),
            ang_err=empty_f, tilt_gt=empty_f, tilt_pred=empty_f, dphi=empty_f,
        )
    sphere = Sphere(item['c_gt'], item['radius_mm'])
    _, pts, rv = intersect_sphere_rays(np.zeros(3), item['rays'], sphere)
    n_gt = -sphere_normals(pts[:, 0, :], sphere)
    gt_slopes, gt_finite = normals_to_local_slopes(n_gt, item['n0'], item['frame'])
    cos_tilt = np.clip(np.sum(n_gt * item['n0'], axis=-1), -1.0, 1.0)
    tilt_gt = np.degrees(np.arccos(cos_tilt))
    cos_pred = np.clip(np.sum(item['n_pred'] * item['n0'], axis=-1), -1.0, 1.0)
    tilt_pred = np.degrees(np.arccos(cos_pred))
    ang_err = np.degrees(np.arccos(np.clip(np.sum(item['n_pred'] * n_gt, axis=-1), -1.0, 1.0)))

    phi_gt = np.arctan2(gt_slopes[:, 1], gt_slopes[:, 0])
    phi_pred = np.arctan2(item['slopes_pred'][:, 1], item['slopes_pred'][:, 0])
    dphi = np.abs(np.degrees(np.arctan2(np.sin(phi_pred - phi_gt), np.cos(phi_pred - phi_gt))))

    valid = rv[:, 0] & gt_finite & (cos_tilt > MINIMUM_NORMAL_DOT)
    return dict(
        valid=valid,
        extrapolated=item['extrapolated'],
        uv=item['uv'],
        ang_err=ang_err,
        tilt_gt=tilt_gt,
        tilt_pred=tilt_pred,
        dphi=dphi,
    )


def _angle_summary(angles: np.ndarray) -> dict:
    if len(angles) == 0:
        return dict(count=0, rms_deg=None, mean_deg=None, std_deg=None, median_deg=None, p95_deg=None)
    return dict(
        count=int(len(angles)),
        rms_deg=float(np.sqrt(np.mean(angles ** 2))),
        mean_deg=float(np.mean(angles)),
        std_deg=float(np.std(angles)),
        median_deg=float(np.median(angles)),
        p95_deg=float(np.percentile(angles, 95)),
    )


def _group_diagnostics(evals: list[dict], masks: list[np.ndarray]) -> dict:
    ang = np.concatenate([ev['ang_err'][m] for ev, m in zip(evals, masks, strict=True)])
    tb = np.concatenate([ev['tilt_pred'][m] - ev['tilt_gt'][m] for ev, m in zip(evals, masks, strict=True)])
    az = np.concatenate([
        ev['dphi'][m & (ev['tilt_gt'] >= 15.0)]
        for ev, m in zip(evals, masks, strict=True)
    ])
    frame_rms = [
        float(np.sqrt(np.mean(ev['ang_err'][m] ** 2)))
        for ev, m in zip(evals, masks, strict=True) if m.any()
    ]
    out = _angle_summary(ang)
    out['frame_count'] = len(frame_rms)
    out['per_frame_rms_mean_deg'] = float(np.mean(frame_rms)) if frame_rms else None
    out['per_frame_rms_std_deg'] = float(np.std(frame_rms, ddof=1)) if len(frame_rms) > 1 else None
    out['tilt_bias_median_deg'] = float(np.median(tb)) if len(tb) else None
    out['azimuth_median_deg'] = float(np.median(az)) if len(az) else None
    out['azimuth_p95_deg'] = float(np.percentile(az, 95)) if len(az) else None
    return out


def _tilt_bands_summary(evals: list[dict]) -> dict:
    bands = {}
    for lo, hi in TILT_BANDS:
        ang_list, bias_list = [], []
        for ev in evals:
            mb = ev['valid'] & (ev['tilt_gt'] >= lo) & (ev['tilt_gt'] < hi)
            ang_list.append(ev['ang_err'][mb])
            bias_list.append(ev['tilt_pred'][mb] - ev['tilt_gt'][mb])
        ang = np.concatenate(ang_list)
        bias = np.concatenate(bias_list)
        row = _angle_summary(ang)
        row['tilt_bias_median_deg'] = float(np.median(bias)) if len(bias) else None
        bands[f'{int(lo)}-{int(hi)}deg'] = row
    return bands


def _summarize(caches: list[dict], core_fraction: float) -> tuple[dict, list[dict]]:
    evals = [_evaluate_frame_points(item) for item in caches]
    is_int = [not item['is_bottom_edge'] for item in caches]
    is_bot = [item['is_bottom_edge'] for item in caches]

    all_masks = [ev['valid'] for ev in evals]
    groups = {
        'contact_core_all': _group_diagnostics(evals, all_masks),
        'contact_core_interior': _group_diagnostics(
            evals, [m if k else np.zeros_like(m) for m, k in zip(all_masks, is_int)],
        ),
        'contact_core_bottom_edge': _group_diagnostics(
            evals, [m if k else np.zeros_like(m) for m, k in zip(all_masks, is_bot)],
        ),
        'inside_markers': _group_diagnostics(evals, [ev['valid'] & (~ev['extrapolated']) for ev in evals]),
        'extrapolated_border': _group_diagnostics(evals, [ev['valid'] & ev['extrapolated'] for ev in evals]),
        'all_tilt_30': _group_diagnostics(evals, [ev['valid'] & (ev['tilt_gt'] <= 30.0) for ev in evals]),
        'all_tilt_40': _group_diagnostics(evals, [ev['valid'] & (ev['tilt_gt'] <= 40.0) for ev in evals]),
        'all_tilt_45': _group_diagnostics(evals, [ev['valid'] & (ev['tilt_gt'] <= 45.0) for ev in evals]),
        'all_tilt_60': _group_diagnostics(evals, [ev['valid'] & (ev['tilt_gt'] <= 60.0) for ev in evals]),
    }

    per_frame_rows = []
    for item, ev, mask in zip(caches, evals, all_masks, strict=True):
        m45 = ev['valid'] & (ev['tilt_gt'] <= 45.0)
        maz = mask & (ev['tilt_gt'] >= 15.0)
        per_frame_rows.append(dict(
            point_id=item['point_id'],
            count=int(mask.sum()),
            rms=float(np.sqrt(np.mean(ev['ang_err'][mask] ** 2))) if mask.any() else None,
            mean=float(np.mean(ev['ang_err'][mask])) if mask.any() else None,
            std=float(np.std(ev['ang_err'][mask])) if mask.any() else None,
            med=float(np.median(ev['ang_err'][mask])) if mask.any() else None,
            p95=float(np.percentile(ev['ang_err'][mask], 95)) if mask.any() else None,
            rms_45=float(np.sqrt(np.mean(ev['ang_err'][m45] ** 2))) if m45.any() else None,
            az_med=float(np.median(ev['dphi'][maz])) if maz.any() else None,
            eval=ev,
        ))

    summary = dict(
        evaluation_domain='pressed_sphere_contact_core',
        contact_core_radius_fraction=core_fraction,
        groups=groups,
        tilt_bands_all=_tilt_bands_summary(evals),
    )
    return summary, per_frame_rows


def _plot_projection_overlays(
    caches: list[dict],
    camera: CameraModel,
    per_frame_rows: list[dict],
    core_fraction: float,
    output: Path,
) -> None:
    cols = 6
    rows_n = max(1, int(np.ceil(len(caches) / cols)))
    fig = Figure(figsize=(18, 3.0 * rows_n), dpi=140, layout='constrained')
    FigureCanvasAgg(fig)
    fig.suptitle(
        f'Rigid-conforming contact core evaluation overlay (u <= {core_fraction:g}): '
        'white dotted = R=3 mm silhouette, lime dashed = u = alpha core ring, cyan = evaluated points',
        fontsize=11.5,
    )
    for idx, (item, row) in enumerate(zip(caches, per_frame_rows, strict=True)):
        ax = fig.add_subplot(rows_n, cols, idx + 1)
        img = cv2.cvtColor(cv2.imread(str(item['image_path'])), cv2.COLOR_BGR2RGB)
        c_gt = item['c_gt']
        uv_apex = project_points((c_gt - item['radius_mm'] * item['n_nearest'])[None], camera)[0][0]
        sil = sphere_silhouette_uv(c_gt, item['radius_mm'], camera)
        core_ring = _tangent_circle_uv(
            c_gt, item['signed_distance_mm'], item['n_nearest'],
            core_fraction * item['a_geom_mm'], camera,
        )

        cx, cy = int(round(uv_apex[0])), int(round(uv_apex[1]))
        hw = 48
        x0, x1 = max(0, cx - hw), min(img.shape[1], cx + hw)
        y0, y1 = max(0, cy - hw), min(img.shape[0], cy + hw)
        ax.imshow(img[y0:y1, x0:x1], extent=[x0, x1, y1, y0])
        ev = row['eval']
        if ev['valid'].any():
            uv_v = ev['uv'][ev['valid']]
            ax.scatter(uv_v[:, 0], uv_v[:, 1], s=1.2, c='#00f5d4', alpha=0.45, linewidths=0)
        ax.plot(sil[:, 0], sil[:, 1], ':', color='white', lw=1.0, alpha=0.85)
        if len(core_ring):
            ax.plot(core_ring[:, 0], core_ring[:, 1], '--', color='#7CFC00', lw=1.0, alpha=0.9)
        ax.plot(uv_apex[0], uv_apex[1], '+', color='yellow', ms=5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        rms_txt = f'{row["rms"]:.1f}°' if row['rms'] is not None else 'n/a'
        ax.set_title(f'#{item["point_id"]} N={row["count"]} RMS={rms_txt}', fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(output, dpi=140)


def _plot_normal_error_analysis(
    caches: list[dict], summary: dict, per_frame_rows: list[dict], output: Path,
) -> None:
    core_fraction = summary['contact_core_radius_fraction']
    fig = Figure(figsize=(15, 11), dpi=150, layout='constrained')
    FigureCanvasAgg(fig)
    fig.suptitle(
        f'LUT Normal Error Evaluation (6 mm Ground-Truth Sphere, Rigid-Conforming Core u <= {core_fraction:g})',
        fontsize=12.5,
    )
    grid = fig.add_gridspec(2, 2)

    ax1 = fig.add_subplot(grid[0, 0])
    xs = [c['c_gt'][0] for c, r in zip(caches, per_frame_rows) if r['rms'] is not None]
    ys = [r['rms'] for r in per_frame_rows if r['rms'] is not None]
    pids = [c['point_id'] for c, r in zip(caches, per_frame_rows) if r['rms'] is not None]
    ax1.scatter(xs, ys, s=52, color='#1f77b4', marker='o', label=f'Per-frame RMS (u <= {core_fraction:g})')
    for x, y, pid in zip(xs, ys, pids):
        ax1.annotate(f'#{pid}', (x, y), textcoords='offset points', xytext=(4, 3), fontsize=7.5, alpha=0.85)
    g_all = summary['groups']['contact_core_all']
    ax1.axhline(g_all['rms_deg'], color='#d62728', ls='--', lw=1.3,
                label=f"Overall RMS = {g_all['rms_deg']:.2f}° (frame mean = {g_all['per_frame_rms_mean_deg']:.2f}° ± {g_all['per_frame_rms_std_deg']:.2f}°)")
    ax1.set(xlabel='Sphere camera X (mm)', ylabel='Normal angle RMS (deg)',
            title=f'(a) Per-frame normal RMS vs lateral position X (u <= {core_fraction:g})',
            ylim=(max(0.0, min(ys) - 1.2), max(ys) + 2.8))
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.2, loc='upper center')

    ax2 = fig.add_subplot(grid[0, 1])
    band_labels = [f'{int(lo)}-{int(hi)}°' for lo, hi in TILT_BANDS]
    band_keys = [f'{int(lo)}-{int(hi)}deg' for lo, hi in TILT_BANDS]
    xp = np.arange(len(band_labels))
    w = 0.34
    rms_b = [summary['tilt_bands_all'][k]['rms_deg'] or 0.0 for k in band_keys]
    med_b = [summary['tilt_bands_all'][k]['median_deg'] or 0.0 for k in band_keys]
    b1 = ax2.bar(xp - w / 2, rms_b, width=w, color='#1f77b4', alpha=0.88, label='RMS (deg)')
    b2 = ax2.bar(xp + w / 2, med_b, width=w, color='#2ca02c', alpha=0.88, label='Median (deg)')
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f'{h:.1f}°',
                     ha='center', va='bottom', fontsize=7.5)
    ax2.set_xticks(xp, band_labels)
    ax2.set(xlabel='Ground-truth sphere normal tilt band', ylabel='Normal angle error (deg)',
            title=f'(b) Error across 15° tilt bands (u <= {core_fraction:g})')
    ax2.set_ylim(0, max(rms_b) + 3.0)
    ax2.grid(True, axis='y', alpha=0.3)
    ax2.legend(fontsize=8.5)

    ax3 = fig.add_subplot(grid[1, 0])
    edges = np.arange(0.0, 72.0, 5.0)
    t_gt = np.concatenate([r['eval']['tilt_gt'][r['eval']['valid']] for r in per_frame_rows])
    t_pr = np.concatenate([r['eval']['tilt_pred'][r['eval']['valid']] for r in per_frame_rows])
    xs_c, meds, q25, q75 = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (t_gt >= lo) & (t_gt < hi)
        if m.sum() >= 30:
            xs_c.append(0.5 * (lo + hi))
            meds.append(float(np.median(t_pr[m])))
            q25.append(float(np.percentile(t_pr[m], 25)))
            q75.append(float(np.percentile(t_pr[m], 75)))
    ax3.plot(xs_c, meds, 'o-', color='#1f77b4', lw=1.8, ms=4.5, label='All frames (median)')
    ax3.fill_between(xs_c, q25, q75, color='#1f77b4', alpha=0.18, label='P25–P75 band')
    ax3.plot([0, 70], [0, 70], 'k--', lw=1.0, label='Ideal y = x')
    ax3.set(xlabel='Ground-truth tilt θ_gt (deg)', ylabel='LUT predicted tilt θ_pred (deg)',
            title=f'(c) Tilt response curve (u <= {core_fraction:g})', xlim=(0, 70), ylim=(0, 70))
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8.3)

    ax4 = fig.add_subplot(grid[1, 1])
    group_specs = [
        ('contact_core_all', f'Core\nu<={core_fraction:g}'),
        ('inside_markers', 'Inside\nmarkers'),
        ('all_tilt_30', 'tilt <= 30°'),
        ('all_tilt_40', 'tilt <= 40°'),
        ('all_tilt_45', 'tilt <= 45°'),
        ('all_tilt_60', 'tilt <= 60°'),
    ]
    xg = np.arange(len(group_specs))
    rms_vals = [summary['groups'][k]['rms_deg'] or 0.0 for k, _ in group_specs]
    med_vals = [summary['groups'][k]['median_deg'] or 0.0 for k, _ in group_specs]
    b1 = ax4.bar(xg - w / 2, rms_vals, width=w, color='#1f77b4', alpha=0.88, label='RMS (deg)')
    b2 = ax4.bar(xg + w / 2, med_vals, width=w, color='#2ca02c', alpha=0.88, label='Median (deg)')
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f'{h:.2f}°',
                     ha='center', va='bottom', fontsize=7.5)
    ax4.set_xticks(xg, [lbl for _, lbl in group_specs], fontsize=8.3)
    ax4.set(ylabel='Normal angle error (deg)',
            title=f'(d) Summary: contact core (u <= {core_fraction:g}), marker interior, and tilt caps')
    ax4.set_ylim(0, max(rms_vals) + 2.5)
    ax4.grid(True, axis='y', alpha=0.3)
    ax4.legend(fontsize=8.5)
    fig.savefig(output, dpi=150)


def _write_analysis_text(report: dict, output: Path) -> None:
    summary = report['normal_errors']
    core_fraction = summary['contact_core_radius_fraction']
    gr = summary['groups']
    g_all = gr['contact_core_all']
    g_in = gr['inside_markers']
    g_ex = gr['extrapolated_border']
    lines = [
        f'6 mm 压球真值（刚性贴合核心区 u ≤ {core_fraction:g}）LUT 法向量精度评估报告',
        '',
        f"数据目录: {report['inputs']['session']}",
        f"法向模型: {report['inputs']['model']}",
        f"参考图像: {report['inputs']['reference_image']}",
        f"样本帧数: {report['inputs']['frame_count']} 帧",
        (f"接触面偏移: {report['inputs']['contact_offset_mm']} mm，球半径: {report['inputs']['sphere_radius_mm']} mm，"
         f"刚性核心区占比: {core_fraction:g}"),
        '',
        f'一、刚性贴合核心区主评测结果（||xyz - c_gt|| < R 且 u ≤ {core_fraction:g}，手眼解析真值）',
        (f"  刚性核心区     | N={g_all['count']:5d} | 总体 RMS={g_all['rms_deg']:.2f}°"
         f" | 逐像素 Mean±Std={g_all['mean_deg']:.2f}°±{g_all['std_deg']:.2f}°"
         f" | Med={g_all['median_deg']:.2f}° P95={g_all['p95_deg']:.2f}°"
         f" | 逐帧 RMS={g_all['per_frame_rms_mean_deg']:.2f}°±{g_all['per_frame_rms_std_deg']:.2f}°"),
        (f"  Marker 内域    | N={g_in['count']:5d} | 总体 RMS={g_in['rms_deg']:.2f}°"
         f" | Med={g_in['median_deg']:.2f}° P95={g_in['p95_deg']:.2f}°"),
        (f"  外推边缘域     | N={g_ex['count']:5d} | 总体 RMS={g_ex['rms_deg']:.2f}°"
         f" | Med={g_ex['median_deg']:.2f}° P95={g_ex['p95_deg']:.2f}°")
        if g_ex['count'] else '  外推边缘域     | N=    0',
        '',
        f'二、刚性贴合核心区（u ≤ {core_fraction:g}）内按倾角上限汇总',
    ]
    for cap in (30, 40, 45, 60):
        ga = gr[f'all_tilt_{cap}']
        if ga['count']:
            lines.append(
                f"  tilt ≤ {cap:2d}° | N={ga['count']:5d} | 总体 RMS={ga['rms_deg']:5.2f}°"
                f" | Mean±Std={ga['mean_deg']:5.2f}°±{ga['std_deg']:4.2f}° | Med={ga['median_deg']:5.2f}° P95={ga['p95_deg']:5.2f}°"
                f" | 逐帧 RMS={ga['per_frame_rms_mean_deg']:5.2f}°±{ga['per_frame_rms_std_deg']:4.2f}°"
            )
    (output / 'analysis.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(
    session: Path,
    transform_path: Path,
    config_path: Path,
    model_path: Path,
    reference_path: Path,
    output: Path,
    *,
    radius_mm: float = 3.0,
    core_fraction: float | None = None,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    offset_mm = load_contact_surface_offset_mm(config_path)
    resolved_core = _resolve_core_fraction(config, core_fraction)
    caches, camera = _prepare_frame_caches(
        session, transform_path, config_path, model_path, reference_path, radius_mm, resolved_core,
    )
    summary, per_frame_rows = _summarize(caches, resolved_core)

    csv_rows = []
    for item, row in zip(caches, per_frame_rows, strict=True):
        csv_rows.append(dict(
            point_id=item['point_id'],
            image=item['image_name'],
            markers=item['markers'],
            reprojection_rms_px=round(item['reprojection_rms_px'], 4),
            c_gt_x_mm=round(float(item['c_gt'][0]), 4),
            c_gt_y_mm=round(float(item['c_gt'][1]), 4),
            c_gt_z_mm=round(float(item['c_gt'][2]), 4),
            signed_distance_mm=round(item['signed_distance_mm'], 4),
            indentation_depth_mm=round(item['indentation_depth_mm'], 4),
            a_geom_mm=round(item['a_geom_mm'], 4),
            core_radius_fraction=resolved_core,
            count=row['count'],
            rms_deg=None if row['rms'] is None else round(row['rms'], 3),
            mean_deg=None if row['mean'] is None else round(row['mean'], 3),
            std_deg=None if row['std'] is None else round(row['std'], 3),
            med_deg=None if row['med'] is None else round(row['med'], 3),
            p95_deg=None if row['p95'] is None else round(row['p95'], 3),
            rms_45_deg=None if row['rms_45'] is None else round(row['rms_45'], 3),
        ))

    with (output / 'frames.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    _plot_projection_overlays(caches, camera, per_frame_rows, resolved_core, output / 'projection_overlay_24frames.png')
    _plot_normal_error_analysis(caches, summary, per_frame_rows, output / 'normal_error_analysis.png')

    report = dict(
        inputs=dict(
            session=str(session),
            transform=str(transform_path),
            config=str(config_path),
            model=str(model_path),
            reference_image=str(reference_path),
            contact_offset_mm=offset_mm,
            sphere_radius_mm=radius_mm,
            contact_core_radius_fraction=resolved_core,
            frame_count=len(caches),
        ),
        normal_errors=summary,
    )
    (output / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    _write_analysis_text(report, output)
    g_all = summary['groups']['contact_core_all']
    print(f"刚性核心区(u≤{resolved_core:g})法向评估完成（RMS {g_all['rms_deg']:.2f}°，N={g_all['count']}），结果位于 {output}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description='6 mm 标定球刚性贴合核心区 LUT 法向量精度评估')
    parser.add_argument('--session', type=Path, default=DEFAULT_SESSION)
    parser.add_argument('--transform', type=Path, default=DEFAULT_TRANSFORM)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument('--calibration', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--reference-image', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--radius-mm', type=float, default=3.0)
    parser.add_argument('--core-fraction', type=float, default=None,
                        help='刚性核心区半径比 u<=alpha（默认读取 config.yaml）')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.session, args.transform, args.config, args.calibration,
        args.reference_image, args.output, radius_mm=args.radius_mm,
        core_fraction=args.core_fraction)


if __name__ == '__main__':
    main()
