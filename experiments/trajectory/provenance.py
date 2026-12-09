"""Bind cached trajectory clouds to their reconstruction inputs and capture frames."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from utils.config import load_config


MANIFEST_NAME = 'manifest.json'


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _file(path: Path) -> dict:
    path = Path(path).expanduser().resolve()
    return dict(path=str(path), sha256=_sha256(path))


def _capture_file(path: Path) -> dict:
    path = path.resolve()
    return _file(path) if path.is_file() else dict(path=str(path), sha256=None)


def manifest_inputs(session: Path, config: Path, frames: list, is_video: bool, resolved) -> dict:
    """Describe the actual model pair, effective config and ordered capture frames."""
    session, config = session.resolve(), config.resolve()
    model = Path(resolved.settings.calibration_file).resolve()
    background = model.parent / resolved.calibration.metadata['background_model']
    settings = load_config(config)
    marker_path = Path(settings['get_surface']['overall_reconstruction']['config_file']).expanduser()
    marker_path = (config.parent / marker_path).resolve()
    marker = json.loads(marker_path.read_text(encoding='utf-8-sig'))
    effective_config = json.dumps(settings, sort_keys=True, ensure_ascii=False,
                                  separators=(',', ':'), allow_nan=False).encode('utf-8')
    frame_table = session / 'frames.csv'
    media = ([_capture_file(session / 'camera.avi')] if is_video else
             [_capture_file(session / frame.image) for frame in frames])
    return dict(
        config=dict(**_file(config), effective_sha256=hashlib.sha256(effective_config).hexdigest()),
        model=_file(model), grid=_file(resolved.grid_path), background=_file(background),
        reference=_file(resolved.reference_path), marker_config=_file(marker_path),
        camera=_file(marker_path.parent / marker['camera_file']),
        template=_file(marker_path.parent / marker['template_file']),
        session=dict(directory=str(session), points=_file(session / 'points.csv'),
                     frame_table=_file(frame_table) if is_video else None,
                     frames=[asdict(frame) for frame in frames], media=media),
    )


def write_manifest(directory: Path, inputs: dict) -> None:
    clouds = {path.name: _sha256(path) for path in sorted(directory.glob('frame_*.npz'))}
    manifest = dict(format_version=1, inputs=inputs, clouds=clouds)
    path = directory / MANIFEST_NAME
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n',
                    encoding='utf-8')


def verify_manifest(directory: Path, inputs: dict) -> None:
    """Reject changed inputs, changed cloud bytes and incomplete manifests."""
    path = directory / MANIFEST_NAME
    try:
        manifest = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'点云来源清单无法读取: {path}') from exc
    if not isinstance(manifest, dict) or manifest.get('format_version') != 1 or manifest.get('inputs') != inputs:
        raise ValueError(f'点云来源清单与当前重建输入或采集帧不一致: {path}')
    clouds = manifest.get('clouds')
    if not isinstance(clouds, dict):
        raise ValueError(f'点云来源清单缺少点云校验信息: {path}')
    actual = {cloud.name: _sha256(cloud) for cloud in sorted(directory.glob('frame_*.npz'))}
    if actual != clouds:
        raise ValueError(f'点云内容与来源清单不一致: {path}')
