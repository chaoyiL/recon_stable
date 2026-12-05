"""Photometric review of contact presence at measured sphere projections."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import csv
from pathlib import Path

import cv2
import numpy as np

from optical_anno.background import prepare_contact_image
from optical_anno.brightness import _MIN_PEERS, _MIN_POINTS, _MIN_POINTS_PER_CELL, _STEP_WINDOW, _STRIDE
from optical_anno.storage import file_sha256, write_json
from utils.image_io import load_linear_image
from utils.sphere_geometry import Sphere, sphere_silhouette_uv
from utils.surface_projection import CameraModel, project_points


@dataclass(frozen=True)
class _Image:
    smooth: np.ndarray
    small: np.ndarray
    valid: np.ndarray


def _rows(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def _controls(rows: list[dict], radius_mm: float) -> list[dict]:
    """Use the largest positive sphere clearance from each contiguous run."""
    runs, run = [], []
    for row in sorted(rows, key=lambda value: int(value['frame_id'])):
        eligible = (row['geometry'] == 'no_contact' and row['position_source'] != 'endpoint'
                    and row.get('center_signed_distance_mm')
                    and float(row['center_signed_distance_mm']) > radius_mm)
        contiguous = not run or int(row['frame_id']) == int(run[-1]['frame_id']) + 1
        if run and (not eligible or not contiguous):
            runs.append(run)
            run = []
        if eligible:
            run.append(row)
    if run:
        runs.append(run)
    controls = []
    for group in runs:
        best = max(group, key=lambda row: float(row['center_signed_distance_mm']))
        controls.append(dict(best, control_run_start=int(group[0]['frame_id']),
                             control_run_end=int(group[-1]['frame_id'])))
    return controls


def _load_image(path: Path, image_shape: tuple[int, int]) -> _Image:
    image = load_linear_image(path)
    if image.shape[:2] != image_shape:
        raise ValueError(f'{path} 的图像尺寸与相机不一致')
    smooth, region, _ = prepare_contact_image(image, scale=1.0)
    valid = region & np.all(image < 1, axis=-1)
    height, width = image_shape
    shape = (max(1, round(width / _STRIDE)), max(1, round(height / _STRIDE)))
    small = cv2.resize(smooth, shape, interpolation=cv2.INTER_AREA)
    # All source pixels in a reduced cell must be valid.
    coverage = cv2.resize(valid.astype(np.float32), shape, interpolation=cv2.INTER_AREA)
    return _Image(smooth, small, coverage >= 1.0)


def _footprint(center: np.ndarray, signed_distance: float, radius_mm: float,
               camera: CameraModel, shape: tuple[int, int], margin: int):
    sphere = Sphere(center, radius_mm)
    if sphere.center[2] <= sphere.radius_mm:
        raise ValueError('球体须位于相机前方')
    silhouette = sphere_silhouette_uv(sphere.center, sphere.radius_mm, camera)
    if not np.isfinite(silhouette).all():
        raise ValueError('球体投影无效')
    image_mask = np.zeros(camera.image_shape, np.uint8)
    cv2.fillPoly(image_mask, [np.rint(silhouette).astype(np.int32)], 1)
    if not image_mask.any():
        raise ValueError('球体投影超出图像')
    if not np.isfinite(signed_distance) or abs(signed_distance) >= radius_mm:
        raise ValueError('接触帧的球心到基准面距离与半径不一致')
    projected_center, _ = project_points(center[None], camera)
    # The tangent-plane section has radius sqrt(R²-d²). Its projected center
    # and foreshortening may differ from this review window on a curved surface.
    fraction = float(np.sqrt((radius_mm - abs(signed_distance))
                             * (radius_mm + abs(signed_distance))) / radius_mm)
    window = projected_center[0] + fraction * (silhouette - projected_center[0])
    local_image = np.zeros(camera.image_shape, np.uint8)
    cv2.fillPoly(local_image, [np.rint(window).astype(np.int32)], 1)
    if margin:
        distance = cv2.distanceTransform(1 - image_mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        context = distance > margin
    else:
        context = ~image_mask.astype(bool)
    h, w = shape
    footprint = cv2.resize(local_image, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    context = cv2.resize(context.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return silhouette, window, fraction, footprint, context


def _candidate(target: _Image, reference: _Image, context: np.ndarray):
    valid = target.valid & reference.valid & context
    count = int(valid.sum())
    if count < _MIN_POINTS:
        return None
    delta = target.small[valid] - reference.small[valid]
    offset = np.median(delta, axis=0)
    residual = delta - offset
    score = float(np.sqrt(np.mean(residual * residual)))
    return score, offset, count


def _evidence(target: _Image, candidates: list[dict], footprint: np.ndarray):
    valid = target.valid & footprint
    for candidate in candidates:
        valid &= candidate['data'].valid
    points = int(valid.sum())
    if not points:
        return None, np.empty(0), valid
    colors = np.stack([candidate['data'].small[valid] + candidate['offset'] for candidate in candidates])
    measured = target.small[valid]
    median = np.median(colors, axis=0)
    score = float(np.sqrt(np.mean((measured - median) ** 2)))
    controls = []
    for i, current in enumerate(colors):
        others = np.concatenate((colors[:i], colors[i + 1:]), axis=0)
        baseline = np.median(others, axis=0)
        controls.append(float(np.sqrt(np.mean((current - baseline) ** 2))))
    return score, np.asarray(controls), valid


def _preview(path: Path, target_path: Path, reference_path: Path, silhouette: np.ndarray,
             window: np.ndarray, target: _Image, candidates: list[dict], valid: np.ndarray,
             score: float | None, noise: np.ndarray):
    target_bgr = cv2.imread(str(target_path), cv2.IMREAD_COLOR)
    reference_bgr = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
    if target_bgr is None or reference_bgr is None:
        raise ValueError('接触预览的原图读取失败')
    height, width = target_bgr.shape[:2]
    points = np.rint(silhouette).astype(np.int32)
    x, y, w, h = cv2.boundingRect(points)
    # One projected sphere radius provides context around the footprint.
    pad_x, pad_y = w // 2, h // 2
    left, top = max(x - pad_x, 0), max(y - pad_y, 0)
    right, bottom = min(x + w + pad_x, width), min(y + h + pad_y, height)
    if left >= right or top >= bottom:
        raise ValueError('球投影预览区域为空')
    contour = points.reshape(-1, 1, 2)
    window_contour = np.rint(window).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(target_bgr, [contour], True, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.polylines(reference_bgr, [contour], True, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.polylines(target_bgr, [window_contour], True, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.polylines(reference_bgr, [window_contour], True, (255, 255, 0), 1, cv2.LINE_AA)

    backgrounds = np.stack([item['data'].small + item['offset'] for item in candidates])
    residual = target.small - np.median(backgrounds, axis=0)
    energy = np.sqrt(np.mean(residual * residual, axis=-1))
    # Color scale is set by the measured sample/no-contact noise, and recorded.
    control_scale = float(np.max(noise)) if len(noise) else candidates[0]['context_rms_linear_rgb']
    scale = float(max(score or 0, control_scale, np.finfo(np.float32).eps))
    image = cv2.applyColorMap(np.rint(np.clip(energy / scale, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[~valid] = 0
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)
    cv2.polylines(image, [contour], True, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.polylines(image, [window_contour], True, (255, 255, 0), 1, cv2.LINE_AA)
    panels = [item[top:bottom, left:right] for item in (target_bgr, reference_bgr, image)]
    if not cv2.imwrite(str(path), np.concatenate(panels, axis=1)):
        raise OSError(f'写入接触审核图失败：{path}')
    return scale


def check_presence(directory: Path, camera: CameraModel, *, radius_mm: float,
                   exclusion_margin_px: int) -> dict:
    """Write review evidence for each fixed measured-sphere projection.

    ``directory`` contains geometry.csv, alignment.csv and images/. Candidate
    controls are chosen from the largest positive sphere clearance within each
    contiguous geometrical no-contact interval. On marker-inpainted linear RGB,
    each contact frame is compared in an approximate tangent-section window at
    its unmodified projected sphere center with temporally nearby controls
    ranked by non-contact context similarity.
    Existing light-audit sampling constants and exclusion margin are reused.
    The sample RMS is compared with leave-one-out RMS among its matched
    controls; exceeding their maximum yields ``supported``, otherwise
    ``suspect``. Controls from adjacent frames are correlated, so outcomes are
    review suggestions, not independent hypothesis-test probabilities.

    The report records references, time gaps, context mismatches, local RMS,
    individual control RMS values, and paths to original/reference/difference
    crop panels. Geometry or reference support failures are ``insufficient``.
    """
    directory = Path(directory).expanduser().resolve()
    radius = float(radius_mm)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('球半径必须是有限正数，单位 mm')
    if isinstance(exclusion_margin_px, bool) or not isinstance(exclusion_margin_px, int) or exclusion_margin_px < 0:
        raise ValueError('排除距离须为非负整数像素')
    margin = exclusion_margin_px
    geometry_path, alignment_path = directory / 'geometry.csv', directory / 'alignment.csv'
    geometry, alignment = _rows(geometry_path), _rows(alignment_path)
    positions = {row['image']: row for row in alignment}
    if (len(positions) != len(alignment) or len({row['image'] for row in geometry}) != len(geometry)
            or len({int(row['frame_id']) for row in geometry}) != len(geometry)
            or set(positions) != {row['image'] for row in geometry}):
        raise ValueError('几何记录与球心对齐记录的图片清单不一致')
    for row in geometry:
        aligned = positions[row['image']]
        if (int(row['frame_id']) != int(aligned['frame_id'])
                or float(row['elapsed_s']) != float(aligned['elapsed_s'])
                or row['position_source'] != aligned['position_source']):
            raise ValueError(f"{row['image']} 的几何记录与时间对齐记录不一致")
    controls = _controls(geometry, radius)
    times = np.asarray([float(row['elapsed_s']) for row in controls], np.float64)
    if not np.isfinite(times).all():
        raise ValueError('未压入对照的时间戳无效')
    output = directory / 'contact_audit.json'
    previews = directory / 'contact_previews'
    if output.exists():
        raise FileExistsError(f'接触审核结果已存在：{output}')
    previews.mkdir(parents=True, exist_ok=True)

    @lru_cache(maxsize=2 * _STEP_WINDOW)
    def reference(key: str):
        return _load_image(directory / 'images' / key, camera.image_shape)

    rows = []
    for index, row in enumerate(geometry, 1):
        key, state = row['image'], row['geometry']
        item = dict(image=key, frame_id=int(row['frame_id']), geometry=state)
        if state != 'contact':
            signed = row.get('center_signed_distance_mm')
            if state == 'no_contact' and signed and float(signed) < -radius:
                reason = '球心越过基准面并远离，需结合原图检查是否深压'
            else:
                reason = '几何状态为 ' + state
            item.update(outcome='insufficient', reason=reason)
            rows.append(item)
            continue
        try:
            current = _load_image(directory / 'images' / key, camera.image_shape)
            position = positions[key]
            center = np.asarray([float(position[f'camera_{axis}_mm']) for axis in 'xyz'])
            signed_distance = float(row['center_signed_distance_mm'])
            silhouette, window, fraction, footprint, context = _footprint(
                center, signed_distance, radius, camera, current.small.shape[:2], margin)
            center_px, _ = project_points(center[None], camera)
            item['sphere_center_camera_mm'] = center.tolist()
            item['sphere_center_px'] = center_px[0].tolist()
            item['sphere_radius_mm'] = radius
            item['window_radius_fraction'] = fraction
            elapsed = float(row['elapsed_s'])
            nearest = np.argsort(np.abs(times - elapsed), kind='stable')[:2 * _STEP_WINDOW]
            candidates = []
            for i in nearest:
                control = controls[i]
                try:
                    data = reference(control['image'])
                    result = _candidate(current, data, context)
                except (ValueError, RuntimeError, cv2.error, OSError):
                    continue
                if result is not None:
                    score, offset, count = result
                    candidates.append(dict(image=control['image'], time_gap_s=float(times[i] - elapsed),
                                           context_rms_linear_rgb=score, offset=offset,
                                           context_points=count,
                                           center_signed_distance_mm=float(control['center_signed_distance_mm']),
                                           control_run_start=control['control_run_start'],
                                           control_run_end=control['control_run_end'], data=data))
            candidates.sort(key=lambda candidate: candidate['context_rms_linear_rgb'])
            candidates = candidates[:_STEP_WINDOW]
            if len(candidates) < _MIN_PEERS:
                raise ValueError('可比未压入对照少于光场审核的最少参照数')
            score, noise, local = _evidence(current, candidates, footprint)
            enough = int(local.sum()) >= _MIN_POINTS_PER_CELL
            control_max = float(np.max(noise)) if len(noise) else None
            outcome = ('insufficient' if not enough else 'supported' if score > control_max else 'suspect')
            reason = ('等效切面窗口中的有效点少于光场审核单分区最少点数，需查看原图' if not enough
                      else '等效切面窗口内的色差超过对照间的最大差异' if score > control_max
                      else '等效切面窗口内的色差落在对照间差异范围内，需查看原图')
            item.update(
                outcome=outcome, reason=reason,
                local_rms_linear_rgb=score,
                control_rms_linear_rgb=noise.tolist(),
                control_median_rms_linear_rgb=float(np.median(noise)) if len(noise) else None,
                control_max_rms_linear_rgb=control_max,
                local_points=int(local.sum()),
                references=[dict(image=candidate['image'], time_gap_s=candidate['time_gap_s'],
                                 context_rms_linear_rgb=candidate['context_rms_linear_rgb'],
                                 context_points=candidate['context_points'],
                                 center_signed_distance_mm=candidate['center_signed_distance_mm'],
                                 control_run_start=candidate['control_run_start'],
                                 control_run_end=candidate['control_run_end'],
                                 rgb_offset_linear=candidate['offset'].tolist()) for candidate in candidates],
            )
            image_path = previews / key
            scale = _preview(image_path, directory / 'images' / key,
                             directory / 'images' / candidates[0]['image'], silhouette,
                             window, current, candidates, local, score, noise)
            item['preview'] = str(image_path.relative_to(directory))
            item['preview_panels'] = ['original', 'closest_reference', 'difference_from_median_reference']
            item['preview_difference_full_scale_linear_rgb'] = scale
        except (ValueError, RuntimeError, cv2.error, OSError) as exc:
            item.update(outcome='insufficient', reason=str(exc))
        rows.append(item)
        if index == 1 or index % _STEP_WINDOW == 0 or index == len(geometry):
            print(f'接触可见性审核 {index}/{len(geometry)}', flush=True)
    suspects = [item for item in rows if item['outcome'] == 'suspect']
    suspects.sort(key=lambda item: item['local_rms_linear_rgb'] - item['control_median_rms_linear_rgb'])
    report = dict(
        geometry_sha256=file_sha256(geometry_path), alignment_sha256=file_sha256(alignment_path),
        method='fixed_sphere_tangent_section_window_matched_no_contact_frames',
        notes=['球心、半径和投影固定；比较用于审核可见压入，结论需要结合原图复核。',
               '青色线为按球心到整体曲面的距离估算的切面审核窗口，可能偏离实际交线。',
               '每段未压入区间使用球心正向间隙最大的帧，再按投影外背景相似度排序；对照可能含回弹或其他形变，需查看原图。',
               '噪声范围描述所选对照之间的差异，不代表独立统计检验。',
               '预览从左到右分别为原图、最相近对照、相对对照中位图的差异。'],
        sphere_radius_mm=radius, background_exclusion_margin_px=margin, controls_available=len(controls),
        outcome_counts=dict(Counter(row['outcome'] for row in rows)),
        suspect_review_order=[item['image'] for item in suspects], frames=rows,
    )
    write_json(output, report)
    return report
