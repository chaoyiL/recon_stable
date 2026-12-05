"""Align decoded video frames to timestamped WinRDS sphere-center samples."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class AlignedFrame:
    frame_id: int
    timestamp_utc: str
    elapsed_s: float
    video_time_s: float
    point_id_before: int
    point_id_after: int
    point_time_before_s: float
    point_time_after_s: float
    position_source: str
    measurement_x_mm: float
    measurement_y_mm: float
    measurement_z_mm: float
    camera_x_mm: float
    camera_y_mm: float
    camera_z_mm: float

    @property
    def key(self) -> str:
        return f'frame_{self.frame_id:06d}.png'

    @property
    def center_camera_mm(self) -> np.ndarray:
        return np.array([self.camera_x_mm, self.camera_y_mm, self.camera_z_mm])


def _read_csv(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f'{path} 缺少列 {fields}')
        rows = list(reader)
    if not rows:
        raise ValueError(f'{path} 缺少采集记录')
    return rows


def _timeline(rows: list[dict], id_column: str, source: Path) -> tuple[np.ndarray, np.ndarray]:
    ids = np.array([int(row[id_column]) for row in rows])
    times = np.array([float(row['elapsed_s']) for row in rows])
    utc = [datetime.fromisoformat(row['timestamp_utc']) for row in rows]
    if (ids[0] < 1 or np.any(np.diff(ids) <= 0) or not np.isfinite(times).all()
            or times[0] < 0 or np.any(np.diff(times) <= 0)
            or any(t.utcoffset() is None for t in utc)
            or any(b <= a for a, b in zip(utc, utc[1:]))):
        raise ValueError(f'{source} 的 ID 和采集时间必须严格递增，并使用带时区的时间戳')
    return ids, times


def align_frames(session: Path, transform_path: Path) -> list[AlignedFrame]:
    """Interpolate ball centers at capture time in mm, retaining endpoint provenance."""
    frame_csv, point_csv = session / 'frames.csv', session / 'points.csv'
    frames = _read_csv(frame_csv, ('frame_id', 'elapsed_s', 'timestamp_utc', 'video_time_s'))
    xyz_columns = ('x_mm', 'y_mm', 'z_mm')
    points = _read_csv(point_csv, ('point_id', 'elapsed_s', 'timestamp_utc', 'coordinate_frame', *xyz_columns))
    frame_ids, frame_times = _timeline(frames, 'frame_id', frame_csv)
    point_ids, point_times = _timeline(points, 'point_id', point_csv)
    video_times = np.array([float(row['video_time_s']) for row in frames])
    if (not np.array_equal(frame_ids, np.arange(1, len(frames) + 1))
            or not np.isfinite(video_times).all() or video_times[0] != 0
            or np.any(np.diff(video_times) <= 0)):
        raise ValueError(f'{frame_csv} 必须按录像顺序从 1 编号，且视频时间从 0 开始递增')
    transform = json.loads(transform_path.read_text(encoding='utf-8'))
    matrix = np.asarray(transform['T_measurement_to_camera'], dtype=np.float64)
    coordinate_frame = transform['sources']['measurement_frame']
    if transform.get('length_unit') != 'mm' or {row['coordinate_frame'] for row in points} != {coordinate_frame}:
        raise ValueError(f'{point_csv} 的坐标系或单位与 {transform_path} 不一致')
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3] @ matrix[:3, :3].T, np.eye(3))
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)):
        raise ValueError(f'{transform_path} 缺少有效的刚体变换 T_measurement_to_camera')
    coords = np.array([[float(row[key]) for key in xyz_columns] for row in points])
    if len(coords) < 2 or not np.isfinite(coords).all():
        raise ValueError(f'{point_csv} 需要至少两个有限测量点')
    interpolated = np.column_stack([np.interp(frame_times, point_times, axis) for axis in coords.T])
    camera = interpolated @ matrix[:3, :3].T + matrix[:3, 3]
    if np.any(camera[:, 2] <= 0):
        raise ValueError(f'{session} 的球心经手眼变换后位于相机后方')

    aligned = []
    for index, (row, t, pt_m, pt_c) in enumerate(zip(frames, frame_times, interpolated, camera)):
        left = np.searchsorted(point_times, t, side='right') - 1
        right = np.searchsorted(point_times, t, side='left')
        source = 'endpoint' if left < 0 or right == len(points) else ('sample' if left == right else 'interpolated')
        left, right = max(0, left), min(right, len(points) - 1)
        aligned.append(AlignedFrame(
            int(frame_ids[index]), row['timestamp_utc'], float(t), float(video_times[index]),
            int(point_ids[left]), int(point_ids[right]), float(point_times[left]), float(point_times[right]),
            source, *map(float, pt_m), *map(float, pt_c),
        ))
    return aligned


def export_frames(video: Path, frames: list[AlignedFrame], directory: Path) -> None:
    """Write the decoded AVI in index order as lossless, camera-encoded PNG."""
    directory.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f'无法打开视频 {video}')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0 or not np.allclose(
            [frame.video_time_s for frame in frames], np.arange(len(frames)) / fps,
        ):
            raise ValueError(f'{video} 的帧率与 frames.csv 中的视频时间不一致')
        for frame in frames:
            success, bgr = capture.read()
            if not success:
                raise ValueError(f'{video} 在第 {frame.frame_id} 帧提前结束')
            path = directory / frame.key
            if not cv2.imwrite(str(path), bgr):
                raise OSError(f'写入图像失败：{path}')
        if capture.read()[0]:
            raise ValueError(f'{video} 的帧数超过 frames.csv')
    finally:
        capture.release()


def save_alignment(path: Path, frames: list[AlignedFrame]) -> None:
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['image', *asdict(frames[0])])
        writer.writeheader()
        writer.writerows({'image': frame.key, **asdict(frame)} for frame in frames)
    temporary.replace(path)
