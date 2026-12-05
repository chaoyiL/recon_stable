"""Discover and match capture files, sessions and prepared geometry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timedelta
import glob
import math
from pathlib import Path
import re

from calibrate.draw_contact_area import DEFAULT_GEOMETRY_IMAGE
from calibrate.utils.norm_pipeline import (
    CalibrationSettings,
    FrameCalibrationData,
    initial_calibration_surface,
    load_frame_calibration_data,
    load_manifest,
    parse_settings,
    run_prepare,
)
from optical_anno.storage import read_json
from utils.image_io import IMAGE_SUFFIXES


CONFIG = Path(__file__).resolve().parents[1] / 'config.yaml'
_SESSION_GAP = timedelta(minutes=30)


def prepared_frame_path(geometry: Path, index: int) -> Path:
    return geometry / 'prepared' / f'{index:06d}.npz'


def find_images(patterns: list[str]) -> list[Path]:
    """Resolve file, direct directory, or glob inputs in stable order."""
    suffixes = IMAGE_SUFFIXES | {'.npz'}
    paths = set()
    for pattern in patterns:
        source = Path(pattern).expanduser()
        matched = (source,) if source.exists() else (Path(name) for name in glob.iglob(str(source), recursive=True))
        for path in matched:
            candidates = path.iterdir() if path.is_dir() else (path,)
            paths.update(file.resolve() for file in candidates
                         if file.is_file() and file.suffix.lower() in suffixes)
    if not paths:
        raise ValueError('请提供压入图路径、目录或 glob')
    return sorted(paths)


def capture_images(root: Path) -> dict[str, Path]:
    sources = {}
    for path in sorted(root.rglob('*.npz')):
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError(f'{path} 指向原图目录外')
        sources[path.relative_to(root).as_posix()] = path
    if not sources:
        raise ValueError(f'{root} 中没有 NPZ 原图')
    return sources


def capture_time(key: str) -> datetime | None:
    stem = Path(key).stem
    if not stem.startswith('capture_'):
        return None
    try:
        return datetime.strptime(stem, 'capture_%Y%m%d_%H%M%S_%f')
    except ValueError:
        return None


def _video_capture_times(directory: Path) -> dict[str, datetime]:
    """Anchor capture.py frame offsets to the timestamp in the directory name."""
    start = capture_time(directory.name)
    if start is None:
        name, _, suffix = directory.name.rpartition('_')
        if len(suffix) >= 2 and suffix.isdecimal():
            start = capture_time(name)
    manifest_path = directory / 'manifest.json'
    if start is None or not manifest_path.is_file():
        return {}
    try:
        manifest = read_json(manifest_path)
    except (OSError, ValueError) as error:
        raise ValueError(f'录像清单读取失败 {manifest_path}: {error}') from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get('frames'), list):
        raise ValueError(f'录像清单缺少 frames 列表: {manifest_path}')
    times = {}
    for frame in manifest['frames']:
        if not isinstance(frame, dict):
            raise ValueError(f'录像清单包含无效帧记录: {manifest_path}')
        index, filename, seconds = frame.get('index'), frame.get('file'), frame.get('timestamp_s')
        if (type(index) is not int or index < 0 or filename != f'frame_{index:06d}.npz'
                or type(seconds) not in (int, float) or seconds < 0
                or (isinstance(seconds, float) and not math.isfinite(seconds))
                or filename in times):
            raise ValueError(f'录像清单包含无效或重复的帧记录: {manifest_path}')
        try:
            times[filename] = start + timedelta(seconds=seconds)
        except OverflowError as error:
            raise ValueError(f'录像清单包含超出范围的时间: {manifest_path}') from error
    return times


def capture_sessions(entries: list[dict], groups: Mapping[str, str] | None) -> tuple[list[list[dict]], list[dict]]:
    """Group timed captures by preset and gap, returning undated rows separately.

    Video entries use ``source_image`` to find the original capture directory
    and its manifest. Invalid video manifests raise ``ValueError``.
    """
    sortable: dict[str, list[tuple[datetime, dict]]] = {}
    video_times: dict[Path, dict[str, datetime]] = {}
    unknown = []
    for entry in entries:
        key = entry['key']
        if groups is not None and (key not in groups or not isinstance(groups[key], str) or not groups[key]):
            raise ValueError(f'{key} 缺少有效的光场预设分组')
        captured = capture_time(key)
        source = entry.get('source_image')
        if captured is None and isinstance(source, (str, Path)):
            source = Path(source)
            if re.fullmatch(r'frame_\d{6,}\.npz', source.name):
                if source.parent not in video_times:
                    video_times[source.parent] = _video_capture_times(source.parent)
                captured = video_times[source.parent].get(source.name)
        if captured is None:
            unknown.append(entry)
            continue
        group = groups[key] if groups is not None else 'default'
        sortable.setdefault(group, []).append((captured, entry))
    sessions = []
    for timed in sortable.values():
        timed.sort(key=lambda pair: pair[0])
        current: list[dict] = []
        previous = None
        for captured, entry in timed:
            if previous is not None and captured - previous > _SESSION_GAP:
                sessions.append(current)
                current = []
            current.append(entry)
            previous = captured
        if current:
            sessions.append(current)
    return sessions, unknown


def geometry_settings(
    config: Path,
    output: Path,
    *,
    geometry_dir: Path | None,
    geometry_image: Path | None,
    images: list[str] | None,
) -> tuple[CalibrationSettings, dict]:
    paths = None if images is None else [str(path) for path in find_images(images)]
    settings = parse_settings(config, dict(images=paths, reference_image=geometry_image or DEFAULT_GEOMETRY_IMAGE))
    settings.require_sphere()
    settings = replace(
        settings,
        work_dir=geometry_dir if geometry_dir is not None else output / 'geometry',
        annotations_file=output / 'regions.yaml',
        single_frame_markers=True,
    )
    manifest = run_prepare(config, settings) if geometry_dir is None else load_manifest(settings)
    return settings, manifest


def review_settings(config: Path, geometry: Path) -> CalibrationSettings:
    settings = replace(parse_settings(config), work_dir=geometry, method='mlp8', export_output=False)
    settings.require_sphere()
    return settings


def match_geometry(geometry: Path, sources: dict[str, Path]) -> tuple[dict, dict[str, dict | None]]:
    """Read the manifest and match each input key by its resolved source path."""
    manifest = read_json(geometry / 'manifest.json')
    entries = {Path(row['source_image']).resolve(): row for row in manifest['images']}
    if len(entries) != len(manifest['images']) or len({row['index'] for row in entries.values()}) != len(entries):
        raise ValueError('几何清单包含重复源图或索引')
    root = Path(manifest['image_root']).resolve()
    for path, row in entries.items():
        if path != (root / row['key']).resolve():
            raise ValueError(f"几何清单的文件名与源路径不一致 {row['key']}")
    return manifest, {key: entries.get(path.resolve()) for key, path in sources.items()}


def load_initial_frame(entry: dict, settings: CalibrationSettings, anchor: FrameCalibrationData) -> FrameCalibrationData:
    cached = load_frame_calibration_data(prepared_frame_path(settings.work_dir, entry['index']), settings)
    if (cached.image_key != entry['key'] or cached.image_index != entry['index']
            or cached.chart.chart_id != anchor.chart.chart_id):
        raise ValueError('复核图像与几何缓存的清单不一致')
    return initial_calibration_surface(cached, anchor)
