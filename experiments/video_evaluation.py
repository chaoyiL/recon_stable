"""Time pairing and displacement-error evaluation of timestamped sphere-center videos."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from numbers import Real
from pathlib import Path
from typing import Mapping

import numpy as np

from experiments.trajectory.report import rigid_transform


@dataclass(frozen=True)
class VideoTiming:
    """Signed WinRDS query offset and diagnostic scan grid, in milliseconds."""
    offset_ms: float = -20.
    scan_min_ms: float = -100.
    scan_max_ms: float = 100.
    scan_step_ms: float = 1.
    jump_threshold_mm: float = 0.5098676981143181

    def __post_init__(self):
        if any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v)
               for v in asdict(self).values()):
            raise ValueError('video_evaluation 设置须为有限数值')
        if self.scan_max_ms < self.scan_min_ms or self.scan_step_ms <= 0 or self.jump_threshold_mm <= 0:
            raise ValueError('请检查 video_evaluation 的扫描范围、正步长及正跳变阈值')

    @classmethod
    def from_config(cls, config: Mapping) -> VideoTiming:
        values = config.get('video_evaluation', {})
        if not isinstance(values, Mapping):
            raise ValueError('video_evaluation 须为配置字典')
        return cls(values.get('measurement_time_offset_ms', cls.offset_ms),
                   values.get('scan_min_ms', cls.scan_min_ms), values.get('scan_max_ms', cls.scan_max_ms),
                   values.get('scan_step_ms', cls.scan_step_ms), values.get('jump_threshold_mm', cls.jump_threshold_mm))

    def offsets(self) -> np.ndarray:
        offsets = np.arange(self.scan_min_ms, self.scan_max_ms, self.scan_step_ms, dtype=float)
        return np.append(offsets[offsets < self.scan_max_ms], self.scan_max_ms)


@dataclass(frozen=True)
class MeasurementSeries:
    """WinRDS acquisition times (seconds) and positions (N × 3, mm) in the evaluation space."""
    times_s: np.ndarray
    xyz_mm: np.ndarray

    def __post_init__(self):
        times = np.asarray(self.times_s, dtype=float)
        xyz = np.asarray(self.xyz_mm, dtype=float)
        if (times.ndim != 1 or len(times) < 2 or xyz.shape != (len(times), 3)
                or not np.isfinite(xyz).all() or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
            raise ValueError('时间配对需要至少两个时间严格递增的有限 XYZ 测量点')
        object.__setattr__(self, 'times_s', times)
        object.__setattr__(self, 'xyz_mm', xyz)

    @classmethod
    def from_csv(cls, path: str | Path, transform_path: str | Path | None = None) -> MeasurementSeries:
        with Path(path).open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not {'elapsed_s','x_mm','y_mm','z_mm'}.issubset(reader.fieldnames or ()):
                raise ValueError(f'{path} 缺少原始测量时间或 XYZ 坐标')
            rows = list(reader)
        frames = {r.get('coordinate_frame') for r in rows}
        if len(frames) > 1:
            raise ValueError(f'{path} 包含多个测量坐标系')
        times = np.array([float(r['elapsed_s']) for r in rows])
        xyz = np.array([[float(r[k]) for k in ('x_mm','y_mm','z_mm')] for r in rows]).reshape(-1, 3)
        if transform_path is not None:
            transform = json.loads(Path(transform_path).read_text(encoding='utf-8'))
            matrix = np.asarray(transform['T_measurement_to_camera'], dtype=float)
            if (transform['length_unit'] != 'mm' or matrix.shape != (4, 4)
                    or not np.array_equal(matrix[3], [0, 0, 0, 1])
                    or not np.allclose(matrix[:3,:3].T @ matrix[:3,:3], np.eye(3))
                    or not np.isclose(np.linalg.det(matrix[:3,:3]), 1.)
                    or frames != {transform['sources']['measurement_frame']}):
                raise ValueError(f'{path} 的坐标系或毫米单位与手眼刚体变换不匹配')
            xyz = xyz @ matrix[:3,:3].T + matrix[:3,3]
        return cls(times, xyz)

    def pair(self, frame_times_s, offset_ms: float) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate at image time + offset. Out-of-range positions are NaN; never clamp."""
        query = np.asarray(frame_times_s, dtype=float) + offset_ms / 1000.
        if query.ndim != 1 or not np.isfinite(query).all():
            raise ValueError('图像查询时间须为一维有限秒数')
        paired = (query >= self.times_s[0]) & (query <= self.times_s[-1])
        xyz = np.column_stack([np.interp(query, self.times_s, axis, left=np.nan, right=np.nan)
                               for axis in self.xyz_mm.T])
        return xyz, paired


def _score(ids, centers, truth, mask, offset_ms, threshold, register):
    ids, camera, truth = ids[mask], centers[mask], truth[mask]
    adjacent = np.diff(ids) == 1
    result = dict(offset_ms=float(offset_ms), n_frames=len(ids), n_pairs=int(adjacent.sum()), status='ok',
                  position_rmse_mm=None, step_rmse_mm=None, max_step_error_mm=None, flagged=None)
    if not len(ids):
        result['status'] = 'no_paired_centers'
        return result, {}
    if register:
        try:
            rotation, translation = rigid_transform(camera, truth)
        except (ValueError, np.linalg.LinAlgError):
            result['status'] = 'insufficient_registration_geometry'
            return result, {}
        camera = camera @ rotation.T + translation
    error = camera - truth
    result['position_rmse_mm'] = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
    lengths = np.linalg.norm(np.diff(error, axis=0)[adjacent], axis=1)
    if len(lengths):
        result.update(step_rmse_mm=float(np.mean(lengths**2)**.5), max_step_error_mm=float(lengths.max()),
                      flagged=int((lengths > threshold).sum()))
    else:
        result['flagged'] = 0
    return result, dict(zip(map(int, ids[:-1][adjacent]), map(float, lengths)))


def _write_csv(path, columns, rows):
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def evaluate_video_timing(output: Path, frame_ids, frame_times_s, centers_xyz_mm,
                          measurements: MeasurementSeries, timing: VideoTiming, *, register=False) -> dict:
    """Score the configured offset on all bracketed fitted frames and scan fixed common frame IDs.

    Times are the original image capture times. Missing per-frame fits are NaN rows.
    With register=True a unit-scale rigid transform is fitted afresh on each scoring cohort.
    Only consecutive *capture IDs* contribute a displacement vector.
    """
    ids = np.asarray(frame_ids)
    times = np.asarray(frame_times_s, dtype=float)
    centers = np.asarray(centers_xyz_mm, dtype=float)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or times.shape != ids.shape
            or centers.shape != (len(ids), 3) or not np.isfinite(times).all()
            or np.any(ids[1:] <= ids[:-1]) or np.any(np.diff(times) <= 0)):
        raise ValueError('视频评估需要严格递增的采集帧号、时间和逐帧 N×3 球心')
    fitted = np.isfinite(centers).all(axis=1)
    zero_truth, zero_bracketed = measurements.pair(times, 0)
    shifted_truth, shifted_bracketed = measurements.pair(times, timing.offset_ms)
    common = fitted & zero_bracketed & shifted_bracketed
    offsets = timing.offsets()
    _, first = measurements.pair(times, offsets[0])
    _, last = measurements.pair(times, offsets[-1])
    scan_frames = fitted & first & last

    def score(truth, mask, offset):
        return _score(ids, centers, truth, mask, offset, timing.jump_threshold_mm, register)

    configured, configured_steps = score(shifted_truth, fitted & shifted_bracketed, timing.offset_ms)
    baseline, zero_steps = score(zero_truth, common, 0)
    comparison, common_steps = score(shifted_truth, common, timing.offset_ms)
    scan = []
    for offset in offsets:
        truth, _ = measurements.pair(times, offset)
        metrics, _ = score(truth, scan_frames, offset)
        scan.append(metrics)

    def best(metric):
        available = [row for row in scan if row[metric] is not None]
        if not available:
            return None
        # A flat curve also occurs for static captures. Pick the offset nearest zero on exact ties.
        return min(available, key=lambda row: (row[metric], abs(row['offset_ms'])))['offset_ms']

    threshold = timing.jump_threshold_mm
    resolved = [i for i in common_steps if zero_steps.get(i, 0) > threshold >= common_steps[i]]
    added = [i for i in zero_steps if common_steps.get(i, 0) > threshold >= zero_steps[i]]
    rows = (dict(from_id=i, to_id=i+1, step_error_mm=e, flagged=e>threshold,
                 common_zero_error_mm=zero_steps.get(i), common_configured_error_mm=common_steps.get(i))
            for i,e in configured_steps.items())
    report = dict(measurement_time_offset_ms=timing.offset_ms,
                  time_convention='WinRDS query time = image elapsed_s + measurement_time_offset_ms / 1000',
                  registration='unit_scale_rigid' if register else 'fixed_camera_frame', jump_threshold_mm=threshold,
                  input_frame_count=len(ids), fitted_frame_count=int(fitted.sum()),
                  outside_measurement_frame_ids=ids[~shifted_bracketed].tolist(),
                  fitted_outside_measurement_frame_ids=ids[fitted & ~shifted_bracketed].tolist(),
                  configured=configured,
                  common_comparison=dict(zero=baseline, configured=comparison,
                                         resolved_pairs=[[i,i+1] for i in resolved],
                                         newly_flagged_pairs=[[i,i+1] for i in added]),
                  scan=dict(min_ms=timing.scan_min_ms, max_ms=timing.scan_max_ms, step_ms=timing.scan_step_ms,
                            n_offsets=len(scan), n_frames=int(scan_frames.sum()),
                            n_pairs=int(np.sum(np.diff(ids[scan_frames])==1)),
                            best_position_offset_ms=best('position_rmse_mm'), best_step_offset_ms=best('step_rmse_mm')))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output/'time_offset_scan.csv', scan[0].keys(), scan)
    _write_csv(output/'video_steps.csv', ('from_id','to_id','step_error_mm','flagged','common_zero_error_mm',
                                         'common_configured_error_mm'), rows)
    path = output/'video_timing.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)
    return report
