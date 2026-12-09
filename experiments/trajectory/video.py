"""Reconstruct or reuse trajectory frames and estimate sphere centers over time."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np

from experiments.indentation_analysis.tracking import Parameters, extract_patch, track
from experiments.video_evaluation import MeasurementSeries, VideoTiming, evaluate_video_timing

from .provenance import MANIFEST_NAME, manifest_inputs, verify_manifest, write_manifest


@dataclass(frozen=True)
class Frame:
    """One frame in capture order; times use the acquisition elapsed clock, seconds."""

    frame_id: int
    elapsed_s: float
    image: str
    video_time_s: float | None = None
    image_delay_ms: float | None = None


def read_frames(session: Path) -> tuple[list[Frame], bool]:
    """Read raw video frame timestamps or a triggered-image collection."""
    frame_table = session / 'frames.csv'
    if not frame_table.is_file():
        if (session / 'alignment.csv').is_file():
            raise ValueError(f'{session} 是预配对帧目录；请传入含原始 frames.csv 和 points.csv 的采集目录')
        return _triggered_frames(session / 'points.csv'), False

    with frame_table.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'frame_id', 'elapsed_s', 'video_time_s'} <= set(reader.fieldnames or ()):
            raise ValueError(f'{frame_table} 缺少 frame_id、elapsed_s 或 video_time_s')
        rows = list(reader)
    frames = [Frame(int(row['frame_id']), float(row['elapsed_s']), 'camera.avi',
                    float(row['video_time_s'])) for row in rows]
    ids = np.asarray([frame.frame_id for frame in frames])
    elapsed = np.asarray([frame.elapsed_s for frame in frames])
    video_times = np.asarray([frame.video_time_s for frame in frames])
    if (not frames or not np.array_equal(ids, np.arange(1, len(frames) + 1))
            or not np.isfinite(elapsed).all() or elapsed[0] < 0 or np.any(np.diff(elapsed) <= 0)
            or not np.isfinite(video_times).all() or video_times[0] != 0
            or np.any(np.diff(video_times) <= 0)):
        raise ValueError(f'{frame_table} 应按录像顺序从 1 编号，采集及视频时间须严格递增')
    return frames, True


def _triggered_frames(path: Path) -> list[Frame]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'point_id', 'elapsed_s', 'image_delay_ms', 'image_path', 'image_status'}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f'{path} 缺少图像采集时间或路径列')
        rows = list(reader)
    frames = []
    for row in rows:
        if row['image_status'] != 'saved':
            continue
        point_id = int(row['point_id'])
        image = PureWindowsPath(row['image_path'])
        if image.drive or image.root or len(image.parts) != 2 or image.parts[0] != 'images':
            raise ValueError(f'点 {point_id} 的图像路径无效')
        elapsed, delay = float(row['elapsed_s']), float(row['image_delay_ms'])
        if not np.isfinite([elapsed, delay]).all():
            raise ValueError(f'点 {point_id} 的图像采集时间无效')
        frames.append(Frame(point_id, elapsed + delay / 1000., image.as_posix(), image_delay_ms=delay))
    frames.sort(key=lambda frame: frame.frame_id)
    if (not frames or len({frame.image for frame in frames}) != len(frames)
            or any(frame.frame_id < 1 for frame in frames)
            or np.any(np.diff([frame.frame_id for frame in frames]) <= 0)
            or np.any(np.diff([frame.elapsed_s for frame in frames]) <= 0)):
        raise ValueError('已保存图像的编号、路径和采集时间必须唯一且递增')
    return frames


def _video_images(path: Path, frames: list[Frame]):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f'无法打开视频 {path}')
        fps = capture.get(cv2.CAP_PROP_FPS)
        times = [frame.video_time_s for frame in frames]
        if not np.isfinite(fps) or fps <= 0 or not np.allclose(times, np.arange(len(frames)) / fps):
            raise ValueError(f'{path} 的帧率与 frames.csv 中的视频时间不一致')
        for frame in frames:
            ok, image = capture.read()
            if not ok:
                raise ValueError(f'{path} 在第 {frame.frame_id} 帧提前结束')
            yield image
        if capture.read()[0]:
            raise ValueError(f'{path} 的帧数超过 frames.csv')
    finally:
        capture.release()


def _cloud_path(directory: Path, frame: Frame, numbered_only: bool) -> Path:
    numbered = directory / f'frame_{frame.frame_id:06d}.npz'
    if numbered_only or numbered.is_file():
        return numbered
    return directory / f'{Path(frame.image).stem}.npz'


def _record(frame: Frame) -> dict:
    return dict(frame_id=frame.frame_id, point_id=frame.frame_id, image=frame.image, elapsed_s=frame.elapsed_s,
                video_time_s=frame.video_time_s, image_delay_ms=frame.image_delay_ms,
                status='reconstruction_failed', selection_method='', detail='', center_mm=None, region_center_mm=None,
                cap_rmse_mm=None, fit_points=None, region_points=None, candidate_points=None,
                footprint_n=None, footprint_rmse_mm=None,
                other_points_rmse_mm=None, solver_iterations=None, solver_istop=None)


def _fields(result) -> dict:
    names = ('xyz_out', 'displacement', 'valid_mask', 'photometric_valid_mask',
             'reference_normals', 'observed_normals')
    return {name: getattr(result, name) for name in names}


def _load_patch(path: Path, params: Parameters, row: dict):
    with np.load(path, allow_pickle=False) as arrays:
        row['status'] = 'contact_failed'
        patch = extract_patch(arrays, params)
        for name in ('solver_iterations', 'solver_istop'):
            if name in arrays:
                row[name] = int(arrays[name])
        return patch


def _patches(session: Path, frames: list[Frame], video: bool, config: Path,
             model: Path | None, reference: Path | None, grid: Path | None, output: Path,
             reconstruction_dir: Path | None, save_reconstructions: bool, params: Parameters,
             allow_legacy_reconstruction_cache: bool):
    records, patches = [], []
    resolved_inputs = {}
    provenance = None
    if reconstruction_dir is not None:
        if not reconstruction_dir.is_dir():
            raise NotADirectoryError(reconstruction_dir)
        if (reconstruction_dir / MANIFEST_NAME).is_file():
            from reconstruction.pipeline import _resolve_image_inputs

            first_image = session / ('camera.avi' if video else frames[0].image)
            resolved = _resolve_image_inputs(
                first_image, config, calibration_file=str(model) if model is not None else None,
                reference_image=str(reference) if reference is not None else None,
                material_grid_file=str(grid) if grid is not None else None)
            verify_manifest(reconstruction_dir, manifest_inputs(session, config, frames, video, resolved))
            resolved_inputs = dict(model=str(resolved.settings.calibration_file),
                                   reference_image=str(resolved.reference_path),
                                   material_grid_file=str(resolved.grid_path))
            provenance = dict(status='verified', manifest=str(reconstruction_dir / MANIFEST_NAME))
        elif allow_legacy_reconstruction_cache:
            provenance = dict(status='unverified_legacy', manifest=None)
        else:
            raise ValueError(f'历史点云缺少来源清单: {reconstruction_dir}；'
                             '请显式指定 --allow-legacy-reconstruction-cache')
        reconstructor = None
        images = (None for _ in frames)
    else:
        from reconstruction.accelerated import GPUReconstructionSession

        first_image = session / ('camera.avi' if video else frames[0].image)
        reconstructor = GPUReconstructionSession.from_files(
            first_image, config, calibration_file=str(model) if model is not None else None,
            reference_image=str(reference) if reference is not None else None,
            material_grid_file=str(grid) if grid is not None else None)
        resolved_grid = getattr(reconstructor.inputs, 'grid_path', None)
        resolved_inputs = dict(model=str(reconstructor.inputs.settings.calibration_file),
                               reference_image=str(reconstructor.inputs.reference_path),
                               material_grid_file=str(resolved_grid) if resolved_grid is not None else None)
        if save_reconstructions:
            try:
                source_inputs = manifest_inputs(session, config, frames, video, reconstructor.inputs)
            except Exception:
                reconstructor.close()
                raise
        images = _video_images(session / 'camera.avi', frames) if video else (None for _ in frames)
    cloud_output = output / 'reconstruction'
    if save_reconstructions:
        cloud_output.mkdir()
    try:
        for frame, image in zip(frames, images, strict=True):
            row, patch = _record(frame), None
            try:
                if reconstruction_dir is not None:
                    numbered_only = video or provenance['status'] == 'verified'
                    patch = _load_patch(_cloud_path(reconstruction_dir, frame, numbered_only), params, row)
                else:
                    result = (reconstructor.reconstruct_bgr(image) if video
                              else reconstructor.reconstruct(session / frame.image))
                    row.update(status='contact_failed', solver_iterations=int(result.solver_iterations),
                               solver_istop=int(result.solver_istop))
                    if save_reconstructions:
                        result.save(cloud_output / f'frame_{frame.frame_id:06d}.npz')
                    patch = extract_patch(_fields(result), params)
                row.update(status='contact_failed' if patch is None else 'pending',
                           detail='未找到足够的接触有效点' if patch is None else '')
                if patch is not None:
                    row.update(candidate_points=len(patch.rc),
                               region_points=len(patch.geometric_rc) if patch.geometric_rc is not None else None)
            except (ValueError, KeyError, RuntimeError, np.linalg.LinAlgError, OSError) as exc:
                row['detail'] = str(exc)
            records.append(row)
            patches.append(patch)
            print(f'{frame.frame_id:06d} {row["status"]} {row["detail"]}', flush=True)
    finally:
        if reconstructor is not None:
            reconstructor.close()
        close = getattr(images, 'close', None)
        if close is not None:
            close()
    if save_reconstructions:
        if manifest_inputs(session, config, frames, video, reconstructor.inputs) != source_inputs:
            raise ValueError('重建过程中输入或采集帧发生变化，点云来源无法确认')
        write_manifest(cloud_output, source_inputs)
        provenance = dict(status='recorded', manifest=str(cloud_output / MANIFEST_NAME))
    elif provenance is not None and provenance['status'] == 'verified':
        verify_manifest(reconstruction_dir, manifest_inputs(session, config, frames, video, resolved))
    return patches, records, resolved_inputs, provenance


def _write_frames(path: Path, records: list[dict], truth: np.ndarray, paired: np.ndarray,
                  aligned: np.ndarray, errors: np.ndarray) -> None:
    rows = []
    for i, record in enumerate(records):
        row = {key: value for key, value in record.items() if key not in ('center_mm', 'region_center_mm')}
        row['time_paired'] = bool(paired[i])
        for name, vector in (('truth', truth[i]), ('camera', record['center_mm']),
                             ('region_center', record['region_center_mm']),
                             ('aligned', aligned[i]), ('error', errors[i])):
            values = [None] * 3 if vector is None else vector
            row.update({f'{name}_{axis}_mm': float(value) if value is not None and np.isfinite(value) else None
                        for axis, value in zip('xyz', values, strict=True)})
        row['error_3d_mm'] = float(np.linalg.norm(errors[i])) if np.isfinite(errors[i]).all() else None
        rows.append(row)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(session: Path, config: Path, model: Path | None, reference: Path | None,
        diameter_mm: float, output: Path, *, reconstruction_dir: Path | None = None,
        save_reconstructions: bool = False, contact_threshold_mm: float | None = None,
        material_grid_file: Path | None = None, allow_legacy_reconstruction_cache: bool = False) -> dict:
    """Estimate one trajectory and evaluate measurements at corrected capture times."""
    from utils.config import load_config
    from .report import plot_errors, plot_trajectory, rigid_transform, stats

    if not np.isfinite(diameter_mm) or diameter_mm <= 0:
        raise ValueError('球直径必须为有限正数，单位 mm')
    if reconstruction_dir is not None and save_reconstructions:
        raise ValueError('复用点云时无需同时保存重建点云')
    frames, is_video = read_frames(session)
    timing = VideoTiming.from_config(load_config(config))
    measurements = MeasurementSeries.from_csv(session / 'points.csv')
    overrides = {} if contact_threshold_mm is None else {'contact_threshold_mm': contact_threshold_mm}
    params = Parameters(radius_mm=diameter_mm / 2., **overrides)
    if reconstruction_dir is None:
        for path in (model, reference, material_grid_file):
            if path is not None and not path.is_file():
                raise FileNotFoundError(path)
    elif not reconstruction_dir.is_dir():
        raise NotADirectoryError(reconstruction_dir)
    output.mkdir(parents=True, exist_ok=False)
    print(f'输出目录 {output}', flush=True)
    patches, records, resolved_inputs, provenance = _patches(
        session, frames, is_video, config, model, reference, material_grid_file, output,
        reconstruction_dir, save_reconstructions, params, allow_legacy_reconstruction_cache)
    ids = np.asarray([frame.frame_id for frame in frames])
    times = np.asarray([frame.elapsed_s for frame in frames])
    estimates = track(patches, ids, times, params)
    for row, patch, estimate in zip(records, patches, estimates, strict=True):
        if estimate is None:
            if patch is not None:
                row.update(status='tracking_failed', detail='球心跟踪或当前帧定半径拟合失败')
            continue
        row.update(status='fitted', selection_method='temporal_footprint',
                   center_mm=estimate.fit.center_xyz_mm.tolist(),
                   region_center_mm=estimate.region_center.tolist(), cap_rmse_mm=float(estimate.fit.radial_rms_mm),
                   fit_points=len(estimate.selected_rc), footprint_n=estimate.footprint_n,
                   footprint_rmse_mm=estimate.footprint_rmse_mm,
                   other_points_rmse_mm=estimate.other_points_rmse_mm)
    np.savez_compressed(output / 'selection.npz', **{
        f'frame_{frame.frame_id:06d}': estimate.selected_rc
        for frame, estimate in zip(frames, estimates, strict=True) if estimate is not None})
    centers = np.array([row['center_mm'] if row['center_mm'] is not None else [np.nan] * 3
                        for row in records], dtype=float)
    truth, paired = measurements.pair(times, timing.offset_ms)
    valid = paired & np.isfinite(centers).all(axis=1)
    aligned, errors = np.full_like(centers, np.nan), np.full_like(centers, np.nan)
    registration = None
    if valid.sum() >= 3:
        try:
            rotation, translation = rigid_transform(centers[valid], truth[valid])
        except (ValueError, np.linalg.LinAlgError):
            pass
        else:
            aligned[valid] = centers[valid] @ rotation.T + translation
            errors[valid] = aligned[valid] - truth[valid]
            registration = dict(convention='truth_mm = R @ camera_mm + t_mm',
                                rotation=rotation.tolist(), translation_mm=translation.tolist(),
                                determinant=float(np.linalg.det(rotation)))
    _write_frames(output / 'frames.csv', records, truth, paired, aligned, errors)
    evaluation = evaluate_video_timing(output, ids, times, centers, measurements, timing, register=True)
    inputs = dict(session_directory=str(session), config=str(config),
                  model=resolved_inputs.get('model', str(model) if model else None),
                  reference_image=resolved_inputs.get('reference_image', str(reference) if reference else None),
                  material_grid_file=resolved_inputs.get('material_grid_file',
                                                         str(material_grid_file) if material_grid_file else None),
                  sphere_diameter_mm=diameter_mm,
                  reconstruction_directory=str(reconstruction_dir) if reconstruction_dir else None,
                  contact_threshold_mm=params.contact_threshold_mm,
                  alignment_method='capture_elapsed_interpolation',
                  capture_time_source='frames.csv elapsed_s' if is_video else 'point elapsed_s + image_delay_ms')
    fitted = np.isfinite(centers).all(axis=1)
    distance = np.linalg.norm(errors[valid], axis=1)
    cap = np.asarray([row['cap_rmse_mm'] if row['cap_rmse_mm'] is not None else np.nan for row in records])
    adjacent = (valid[1:] & valid[:-1] & (np.diff(ids) == 1) if registration is not None
                else np.zeros(len(frames) - 1, dtype=bool))
    reconstructed_length = float(np.linalg.norm(np.diff(aligned, axis=0)[adjacent], axis=1).sum())
    truth_length = float(np.linalg.norm(np.diff(truth, axis=0)[adjacent], axis=1).sum())
    failed_ids = ids[~fitted].tolist()
    summary = dict(inputs=inputs, reconstruction_provenance=provenance, tracker=asdict(params), input_frames=len(frames),
                   fitted_frames=int(fitted.sum()), paired_centers=int(valid.sum()),
                   failed_frame_ids=failed_ids, failed_point_ids=failed_ids,
                   unpaired_frame_ids=ids[~paired].tolist(), registration=registration,
                   position_error_mm=stats(distance) if registration is not None else None,
                   axis_rmse_mm=(dict(zip('XYZ', np.sqrt(np.mean(errors[valid]**2, axis=0)).tolist(), strict=True))
                                 if registration is not None else None),
                   error_dispersion=(dict(distance_3d_std_mm=float(distance.std(ddof=1)),
                                          axis_signed_std_mm=dict(zip('XYZ', errors[valid].std(axis=0, ddof=1).tolist())))
                                     if registration is not None else None),
                   sphere_cap_radial_rmse_mm=stats(cap[fitted]) if fitted.any() else None,
                   matched_path_length_mm=dict(segments=int(adjacent.sum()), reconstruction=reconstructed_length,
                                               ground_truth=truth_length, difference_percent=(
                                                   100 * (reconstructed_length / truth_length - 1)
                                                   if truth_length else None)),
                   video_timing=evaluation)
    (output / 'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                         encoding='utf-8')
    score = evaluation['configured']
    lines = [f'采集 {len(frames)} 帧，球心拟合成功 {fitted.sum()} 帧。',
             f'按图像采集时间加 {timing.offset_ms:g} ms 查询 WinRDS，{valid.sum()} 个球心可配对。']
    if registration is not None:
        lines.append(f"刚体配准后三维位置 RMSE 为 {score['position_rmse_mm']:.4f} mm。")
    if score['n_pairs'] and score['step_rmse_mm'] is not None:
        lines.append(f"连续 {score['n_pairs']} 对的三维位移 RMSE 为 {score['step_rmse_mm']:.4f} mm，"
                     f"其中 {score['flagged']} 对超过 {timing.jump_threshold_mm:.4f} mm。")
    (output / 'analysis.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if registration is not None:
        available_truth = np.flatnonzero(paired)
        plot_trajectory(output / 'trajectory_aligned.png', ids[available_truth], truth[available_truth],
                        aligned[available_truth], np.zeros(len(available_truth), dtype=bool))
        plot_errors(output / 'errors.png', ids, errors, cap,
                    id_label='Video frame ID' if is_video else 'Capture point ID')
    return summary
