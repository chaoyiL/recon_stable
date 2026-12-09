"""Reconstruct and register a WinRDS sphere-center trajectory in millimetres."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PureWindowsPath
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from experiments.indentation_analysis.analysis import Reconstruction, analyze_contacts, find_contacts
from experiments.indentation_analysis.depth_fitting import (
    DepthScanOptions,
    select_fallback_sample,
)
from experiments.indentation_analysis.runner import select_largest_contact
from reconstruction.local_recon import LocalReconstructionResult
from reconstruction.pipeline import DEFAULT_CONFIG_PATH, reconstruct_image


OUTPUT_ROOT = DEFAULT_CONFIG_PATH.parent / 'assets' / 'reconstruction' / 'traj'
CAP_THRESHOLD_MM = 0.2


@dataclass(frozen=True)
class Sample:
    point_id: int
    image_name: str
    elapsed_s: float
    image_delay_ms: float
    truth_mm: np.ndarray


def read_samples(session: Path) -> list[Sample]:
    """Match each WinRDS trigger to the relative image path listed in points.csv."""
    samples = []
    with (session / 'points.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            point_id = int(row['point_id'])
            image = PureWindowsPath(row['image_path'])
            if (row['image_status'] != 'saved' or image.drive or image.root
                    or len(image.parts) != 2 or image.parts[0] != 'images'):
                raise ValueError(f'点 {point_id} 的图像配对记录无效')
            image_name = image.as_posix()
            if not (session / image_name).is_file():
                raise FileNotFoundError(session / image_name)
            coords = np.array([float(row[f'{axis}_mm']) for axis in 'xyz'])
            elapsed_s, delay_ms = float(row['elapsed_s']), float(row['image_delay_ms'])
            if not np.isfinite([*coords, elapsed_s, delay_ms]).all():
                raise ValueError(f'点 {point_id} 的真值或时间戳无效')
            samples.append(Sample(point_id, image_name, elapsed_s, delay_ms, coords))
    samples.sort(key=lambda sample: sample.point_id)
    if (len(samples) < 3 or len({sample.point_id for sample in samples}) != len(samples)
            or len({sample.image_name for sample in samples}) != len(samples)
            or np.any(np.diff([sample.elapsed_s for sample in samples]) <= 0)):
        raise ValueError('至少需要三个按采集时间排序、编号和图像路径唯一的配对记录')
    return samples


def reconstruction_for_cap(result: LocalReconstructionResult) -> Reconstruction:
    """Convert an in-memory result to the indentation analysis data contract."""
    return Reconstruction(
        result.xyz_out.astype(np.float64), result.displacement.astype(np.float64),
        np.subtract(result.xyz_out, result.displacement_vectors, dtype=np.float64),
        result.valid_mask, result.photometric_valid_mask & result.valid_mask,
    )


def frame_record() -> dict:
    return dict(
        status='reconstruction_failed', selection_method='', detail='', center_mm=None, cap_rmse_mm=None,
        fit_points=None, candidate_points=None, region_points=None, scan_depth_mm=None, jacobian_condition=None,
        center_baseline_distance_mm=None, warnings='', excluded_regions=None,
        deepest_displacement_mm=None, solver_iterations=None, solver_istop=None,
    )


def reconstruct_frame(image: Path, config: Path, model: Path, reference: Path) -> tuple[Reconstruction | None, dict]:
    """Reconstruct one image and retain the solver fields shared by every fit."""
    record = frame_record()
    try:
        result, _ = reconstruct_image(image, config, calibration_file=str(model), reference_image=str(reference))
        record.update(status='contact_failed', solver_iterations=int(result.solver_iterations),
                      solver_istop=int(result.solver_istop),
                      deepest_displacement_mm=float(result.displacement[result.valid_mask].min()))
        return reconstruction_for_cap(result), record
    except (ValueError, RuntimeError, np.linalg.LinAlgError, OSError) as error:
        record['detail'] = str(error)
        return None, record


def fit_cap(reconstruction: Reconstruction, record: dict, radius_mm: float, options: DepthScanOptions,
            *, threshold_mm: float, strict_convergence: bool) -> dict:
    """Scan the largest region first and retry failed fits from the deepest region."""
    record = record.copy()
    try:
        contacts = find_contacts(reconstruction, count=None, threshold_mm=threshold_mm,
                                 min_region_points=options.min_fit_points)
        largest, excluded = select_largest_contact(contacts, reconstruction.photometric_valid)
        record.update(status='cap_fit_failed', excluded_regions=len(excluded))
        primary, = analyze_contacts(reconstruction, largest, (radius_mm,), scan_options=options)
        contact = primary
        fallback, fallback_method = None, ''
        if primary.fit is None:
            photo = reconstruction.photometric_valid

            def deepest(region):
                return float(np.min(reconstruction.displacement[region.region_mask & photo], initial=0.))

            for region in sorted(contacts, key=deepest):
                if region.region_mask is primary.contact.region_mask:
                    candidate = primary
                else:
                    candidate, = analyze_contacts(reconstruction, [region], (radius_mm,), scan_options=options)
                if candidate.fit is not None:
                    contact = candidate
                    break
                if not strict_convergence:
                    fallback, fallback_method = select_fallback_sample(candidate.depth_samples, options)
                    if fallback is not None:
                        contact = candidate
                        break
        selection = contact.selection
        record.update(region_points=int(contact.contact.region_mask.sum()),
                      candidate_points=selection['candidate_count'], detail=contact.error or '')
        fit = contact.fit
        if fit is not None:
            record.update(selection_method='depth_convergence', fit_points=contact.sample_count,
                          scan_depth_mm=selection['converged_depth_mm'], warnings=', '.join(contact.warnings),
                          center_baseline_distance_mm=selection['center_baseline_signed_distance_mm'])
        elif fallback is not None:
            fit = fallback.fit
            record.update(selection_method=fallback_method, fit_points=fallback.sample_count,
                          scan_depth_mm=fallback.depth_mm)
        if fit is not None:
            record.update(status='fitted', center_mm=fit.center_xyz_mm.tolist(),
                          cap_rmse_mm=fit.radial_rms_mm, jacobian_condition=fit.jacobian_condition)
    except (ValueError, RuntimeError, np.linalg.LinAlgError, OSError) as error:
        record['detail'] = str(error)
    return record


def fit_frame(image: Path, config: Path, model: Path, reference: Path,
              radius_mm: float, options: DepthScanOptions, *, strict_convergence: bool,
              threshold_mm: float = CAP_THRESHOLD_MM) -> dict:
    """Run the production pipeline, then fit the first center-stable sphere cap."""
    reconstruction, record = reconstruct_frame(image, config, model, reference)
    if reconstruction is None:
        return record
    return fit_cap(reconstruction, record, radius_mm, options, threshold_mm=threshold_mm,
                   strict_convergence=strict_convergence)


def save_frame_table(path: Path, samples: list[Sample], records: list[dict]) -> None:
    """Save available frame results during the run, then add registration residuals."""
    rows = []
    for sample, record in zip(samples[:len(records)], records, strict=True):
        row = dict(point_id=sample.point_id, image=sample.image_name, elapsed_s=sample.elapsed_s,
                   image_delay_ms=sample.image_delay_ms, status=record['status'])
        for name, vector in (('truth', sample.truth_mm), ('camera', record['center_mm']),
                             ('aligned', record.get('aligned_mm')), ('error', record.get('error_xyz_mm'))):
            row.update({f'{name}_{axis}_mm': value for axis, value in
                        zip('xyz', (None, None, None) if vector is None else vector, strict=True)})
        row.update({key: value for key, value in record.items() if key not in
                    {'status', 'center_mm', 'aligned_mm', 'error_xyz_mm'}})
        rows.append(row)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(session: Path, config: Path, model: Path | None, reference: Path | None,
        diameter_mm: float, output: Path, *, reconstruction_dir: Path | None = None,
        save_reconstructions: bool = False, contact_threshold_mm: float | None = None,
        material_grid_file: Path | None = None, allow_legacy_reconstruction_cache: bool = False) -> dict:
    """Reconstruct or reuse trajectory frames, track contacts, and evaluate timing."""
    from .video import run as run_trajectory

    return run_trajectory(session, config, model, reference, diameter_mm, output,
                          reconstruction_dir=reconstruction_dir, save_reconstructions=save_reconstructions,
                          contact_threshold_mm=contact_threshold_mm,
                          material_grid_file=material_grid_file,
                          allow_legacy_reconstruction_cache=allow_legacy_reconstruction_cache)


def main() -> None:
    parser = argparse.ArgumentParser(description='跟踪压球球心并评估与 WinRDS 的时间校正轨迹误差')
    parser.add_argument('session', type=Path, help='含 camera.avi、frames.csv、points.csv 的视频目录，或含 images/、points.csv 的逐图采集目录')
    parser.add_argument('--calibration', type=Path, help='法向模型，默认使用配置')
    parser.add_argument('--reference-image', type=Path, help='模型配对的参考图，默认使用配置')
    parser.add_argument('--material-grid', type=Path, help='模型配对的材料网格，默认随模型或配置选择')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument('--diameter-mm', type=float, default=6.)
    parser.add_argument('--reconstruction-dir', type=Path,
                        help='复用已有 frame_000001.npz 等局部重建点云')
    parser.add_argument('--save-reconstructions', action='store_true', help='保存各帧局部重建点云供复用')
    parser.add_argument('--allow-legacy-reconstruction-cache', action='store_true',
                        help='允许复用缺少来源清单的历史点云')
    parser.add_argument('--contact-threshold-mm', '--threshold-mm', dest='contact_threshold_mm', type=float,
                        help='接触位移阈值，默认使用追踪器验证参数')
    parser.add_argument('--output', type=Path, help='默认 assets/reconstruction/traj/<北京时间>')
    args = parser.parse_args()
    output = args.output or OUTPUT_ROOT / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    cv2.setNumThreads(1)
    run(args.session.resolve(), args.config.resolve(),
        args.calibration.resolve() if args.calibration else None,
        args.reference_image.resolve() if args.reference_image else None,
        args.diameter_mm, output.resolve(),
        reconstruction_dir=args.reconstruction_dir.resolve() if args.reconstruction_dir else None,
        save_reconstructions=args.save_reconstructions, contact_threshold_mm=args.contact_threshold_mm,
        material_grid_file=args.material_grid.resolve() if args.material_grid else None,
        allow_legacy_reconstruction_cache=args.allow_legacy_reconstruction_cache)


if __name__ == '__main__':
    main()
