"""Replay and diagnose sphere-cap depth scans of a trajectory run."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from experiments.indentation_analysis.analysis import Reconstruction, analyze_contacts, find_contacts
from experiments.indentation_analysis.depth_fitting import (
    DepthSample,
    DepthScanOptions,
    check_depth_windows,
    select_fallback_sample,
)
from experiments.indentation_analysis.runner import select_largest_contact
from reconstruction.get_surface import build_reconstruction_provider
from reconstruction.pipeline import reconstruct_image
from utils.surface_projection import CameraModel

from .runner import Sample, read_samples, reconstruction_for_cap


@dataclass(frozen=True)
class FrameDiagnostic:
    point_id: int
    photo_rgb8: np.ndarray
    reconstruction: Reconstruction
    region: np.ndarray
    candidates: np.ndarray
    depth_levels: list[DepthSample]
    checks: list[dict]
    minimum_rmse: DepthSample
    selected: DepthSample
    converged: bool
    closest_window_end: DepthSample | None
    summary: dict


def diagnose_frame(sample: Sample, inputs: dict, options: DepthScanOptions) -> FrameDiagnostic:
    image = Path(inputs['session_directory']) / sample.image_name
    result, _ = reconstruct_image(image, inputs['config'], calibration_file=inputs['model'],
                                  reference_image=inputs['reference_image'])
    reconstruction = reconstruction_for_cap(result)
    regions = find_contacts(reconstruction, count=None, threshold_mm=inputs['contact_threshold_mm'],
                            min_region_points=options.min_fit_points)
    main, excluded = select_largest_contact(regions, reconstruction.photometric_valid)
    contact, = analyze_contacts(reconstruction, main, (inputs['sphere_diameter_mm'] / 2,),
                                scan_options=options)
    levels = contact.depth_samples
    checks = check_depth_windows(levels, options=options)
    fitted = [level for level in levels if level.fit is not None]
    if not fitted:
        raise ValueError(f'点 {sample.point_id} 无有效球冠拟合，重放诊断信息：{contact.error}')
    best = min(fitted, key=lambda level: level.fit.radial_rms_mm)
    fallback_sample, fallback_method = select_fallback_sample(levels, options)
    converged = contact.fit is not None
    selected = levels[-1] if converged else (fallback_sample or best)
    selection_method = 'depth_convergence' if converged else fallback_method
    region = contact.contact.region_mask
    candidates = region & reconstruction.photometric_valid
    rows = []
    for level, check in zip(levels, checks, strict=True):
        fit = level.fit
        ratio = (check.center_drift_mm / check.center_drift_tol_mm
                 if check.center_drift_tol_mm is not None and check.center_drift_mm is not None
                 else None)
        rows.append(dict(
            point_id=sample.point_id, depth_mm=level.depth_mm,
            min_indentation_mm=level.minimum_indentation_mm, sample_count=level.sample_count,
            fit_error=level.error, radial_rmse_mm=fit.radial_rms_mm if fit else None,
            center_x_mm=fit.center_xyz_mm[0] if fit else None,
            center_y_mm=fit.center_xyz_mm[1] if fit else None,
            center_z_mm=fit.center_xyz_mm[2] if fit else None,
            jacobian_condition=fit.jacobian_condition if fit else None,
            **asdict(check), window_ratio=ratio,
            minimum_rmse_fit=level is best, selected_fit=level is selected, window_passed=check.converged,
        ))
    windows = [row for row in rows if row['window_ratio'] is not None]
    closest = min(windows, key=lambda row: row['window_ratio'], default=None)
    end = None if closest is None else next(level for level in levels if level.depth_mm == closest['depth_mm'])
    reset_counts = Counter(check.reset_reason for check in checks)
    errors = Counter(level.error for level, check in zip(levels, checks, strict=True)
                     if check.reset_reason == 'fit_failed')
    center = best.fit.center_xyz_mm
    summary = dict(
        point_id=sample.point_id, region_points=int(region.sum()), excluded_regions=len(excluded),
        candidate_points=int(candidates.sum()), scanned_depths=len(levels), successful_fits=len(fitted),
        insufficient_points=reset_counts['insufficient_points'], fit_failed=reset_counts['fit_failed'],
        fit_errors=' | '.join(f'{count} × {error}' for error, count in errors.items()),
        repeated_point_sets=reset_counts['points_not_added'], irregular_steps=reset_counts['irregular_depth_step'],
        max_consecutive_levels=max(check.consecutive_levels for check in checks),
        full_windows=len(windows), above_tolerance_windows=sum(row['window_ratio'] > 1 for row in windows),
        closest_start_mm=None if end is None else end.depth_mm - options.stable_steps * options.step_mm,
        closest_end_mm=None if end is None else end.depth_mm,
        closest_drift_mm=None if closest is None else closest['center_drift_mm'],
        closest_tolerance_mm=None if closest is None else closest['center_drift_tol_mm'],
        closest_ratio=None if closest is None else closest['window_ratio'],
        minimum_rmse_mm=best.fit.radial_rms_mm, minimum_rmse_depth_mm=best.depth_mm,
        minimum_rmse_points=best.sample_count, minimum_rmse_jacobian_condition=best.fit.jacobian_condition,
        min_rmse_center_to_window_mm=None if end is None else float(np.linalg.norm(center - end.fit.center_xyz_mm)),
        selection_method=selection_method, selected_depth_mm=selected.depth_mm,
        selected_rmse_mm=selected.fit.radial_rms_mm, selected_points=selected.sample_count,
    )
    # The encoded image serves as a visual reference for the material-grid overlay.
    photo = cv2.cvtColor(cv2.imread(str(image), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return FrameDiagnostic(sample.point_id, photo, reconstruction, region, candidates,
                           levels, rows, best, selected, converged, end, summary)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(run_directory: Path, output: Path, *, converged: bool = False, point_ids: set[int] | None = None) -> None:
    metrics = json.loads((run_directory / 'metrics.json').read_text(encoding='utf-8'))
    inputs = metrics['inputs']
    options = DepthScanOptions(**inputs['depth_scan'])
    allowed_methods = {'depth_convergence'} if converged else {'minimum_center_drift', 'minimum_scan_rmse'}
    method_label = 'depth_convergence' if converged else 'minimum_center_drift / minimum_scan_rmse'
    with (run_directory / 'frames.csv').open(encoding='utf-8', newline='') as stream:
        previous = {int(row['point_id']): row for row in csv.DictReader(stream)
                    if row['selection_method'] in allowed_methods}
    if point_ids is not None:
        if not point_ids <= previous.keys():
            raise ValueError(f'这些点的选取方式超出 {method_label}：{sorted(point_ids - previous.keys())}')
        previous = {point_id: previous[point_id] for point_id in point_ids}
    samples = [sample for sample in read_samples(Path(inputs['session_directory'])) if sample.point_id in previous]
    if not samples or {sample.point_id for sample in samples} != previous.keys():
        raise ValueError(f'轨迹结果需要包含可回放的 {method_label} 帧')
    session = build_reconstruction_provider(inputs['config']).session
    camera = CameraModel(session.camera, session.distortion, session.expected_size[::-1])
    output.mkdir(parents=True, exist_ok=False)
    from .diagnostic_plots import plot_frame, plot_overview

    frames = []
    for sample in samples:
        frame = diagnose_frame(sample, inputs, options)
        if frame.converged != converged:
            raise ValueError(f'点 {sample.point_id} 的收敛状态与原实验不一致')
        selected = frame.selected
        previous_frame = previous[sample.point_id]
        np.testing.assert_allclose(
            [selected.depth_mm, selected.fit.radial_rms_mm, selected.sample_count, *selected.fit.center_xyz_mm],
            [float(previous_frame[key]) for key in ('scan_depth_mm', 'cap_rmse_mm', 'fit_points',
                                                    'camera_x_mm', 'camera_y_mm', 'camera_z_mm')],
            rtol=1e-6, atol=1e-8, err_msg=f'点 {sample.point_id} 的选球结果与原实验不一致',
        )
        frames.append(frame)
        plot_frame(output / f'frame_{frame.point_id:03d}.png', frame, camera, options)
        write_csv(output / 'summary.csv', [item.summary for item in frames])
        write_csv(output / 'depth_windows.csv', [row for item in frames for row in item.checks])
        print(f'#{sample.point_id:02d}  完整窗口 {frame.summary["full_windows"]}  '
              f'最接近阈值的比值 {frame.summary["closest_ratio"]}', flush=True)

    plot_overview(output / 'overview.png', frames, options)


def main() -> None:
    parser = argparse.ArgumentParser(description='画出轨迹实验中球冠深度扫描的逐帧诊断图')
    parser.add_argument('run_directory', type=Path, help='含 metrics.json 与 frames.csv 的轨迹结果目录')
    parser.add_argument('--converged', action='store_true', help='绘制已收敛的帧，默认绘制回退帧')
    parser.add_argument('--points', type=int, nargs='+', help='只重放指定编号的帧')
    parser.add_argument('--output', type=Path, help='默认在结果目录下创建 convergence 或 nonconvergence')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    directory = 'convergence' if args.converged else 'nonconvergence'
    run(args.run_directory.resolve(), args.output or args.run_directory / directory, converged=args.converged,
        point_ids=set(args.points) if args.points else None)


if __name__ == '__main__':
    main()
