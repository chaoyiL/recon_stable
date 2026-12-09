"""Publish and load calibration artifacts for a single contact-surface offset."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import yaml

from optical_anno.storage import file_sha256
from optical_learning.background import BackgroundMLP, contact_offset_value, require_contact_offset
from optical_learning.model import OpticalPair
from reconstruction.get_surface import build_reconstruction_provider
from reconstruction.pipeline import load_sampling_grid
from utils.config import get_curvature_smoothing_half_width_mm, load_config, load_contact_surface_offset_mm
from utils.reconstruction_interface import parse_material_coordinate_specs
from utils.surface_coordinates import load_arclength_chart
from utils.surface_projection import CameraModel


MANIFEST = 'bundle_manifest.json'
LUT_DIRECTORY = Path('models/lut')
BACKGROUND_FILE = Path('models/background/background_mlp.npz')


@dataclass(frozen=True)
class ThicknessBundle:
    directory: Path
    config: Path
    reference: Path
    model: Path
    grid: Path
    background: Path
    contact_offset_mm: float
    chart_id: str
    model_sha256: str
    background_sha256: str
    background_parameters_sha256: str
    fingerprint: str


def _resolve_path(path: str | Path, directory: Path) -> Path:
    return (directory / Path(path).expanduser()).resolve()


def _relative(path: Path, directory: Path) -> str:
    return os.path.relpath(path, directory)


def write_bundle_config(
    base_config: str | Path, bundle_dir: str | Path, *, offset_mm: float, reference_image: str | Path,
) -> Path:
    """Write the resolved config with paths still addressing the original inputs."""
    base = Path(base_config).expanduser().resolve()
    directory = Path(bundle_dir).expanduser().resolve()
    target = directory / 'config.yaml'
    config = load_config(base)
    reference = Path(reference_image).expanduser().resolve()

    def rebase(section: dict, keys: tuple[str, ...]) -> None:
        for key in keys:
            if section.get(key) is not None:
                section[key] = _relative(_resolve_path(section[key], base.parent), directory)

    rebase(config.get('calibration', {}), ('images_dir', 'output', 'camera_params_output'))
    rebase(config['get_surface']['overall_reconstruction'], ('config_file',))
    normal = config.setdefault('normal_calibration', {})
    rebase(normal, ('lut_dir', 'work_dir', 'annotations_file', 'input_file'))
    if 'images' in normal:
        patterns = normal['images']
        patterns = [patterns] if isinstance(patterns, str) else patterns
        normal['images'] = [_relative(_resolve_path(pattern, base.parent), directory) for pattern in patterns]
    normal.update(method='mlp8', reference_image=_relative(reference, directory))
    local = config.get('local_reconstruction', {})
    rebase(local, ('input_file', 'output', 'calibration_file'))
    reconstruction = config.setdefault('reconstruction', {})
    rebase(reconstruction, ('output_dir',))
    reconstruction.update(reference_image=_relative(reference, directory),
                          calibration_file=(LUT_DIRECTORY / 'normal_lut.npz').as_posix())
    reconstruction.pop('material_grid_file', None)  # The frozen grid travels beside the model.
    config.setdefault('contact_surface', {})['offset_mm'] = contact_offset_value(offset_mm, 'Bundle offset')
    directory.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8') as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
    return target


def background_parameters_sha256(background: BackgroundMLP) -> str:
    """Fingerprint the network and normalization arrays independently of artifact metadata."""
    digest = hashlib.sha256()
    for array in (background.curvature_mean, background.curvature_scale,
                  *(value for layer in background.layers for value in layer)):
        digest.update(np.ascontiguousarray(array, dtype='<f4').tobytes())
    return digest.hexdigest()


def _bundle_contents(directory: Path) -> tuple[dict, dict[str, Path]]:
    config_path = directory / 'config.yaml'
    config = load_config(config_path)
    offset = load_contact_surface_offset_mm(config_path)
    lut_dir = directory / LUT_DIRECTORY
    model = lut_dir / 'normal_lut.npz'
    grid_path = lut_dir / 'lut_material_grid.npz'
    chart_path = lut_dir / 'reference_coordinates.npz'
    reconstruction = config['reconstruction']
    if _resolve_path(reconstruction['calibration_file'], directory) != model.resolve():
        raise ValueError('Bundle configuration must select its own normal LUT')
    reference = _resolve_path(reconstruction['reference_image'], directory)
    pair = OpticalPair.load(lut_dir).require_bound_background()
    require_contact_offset(pair.contact_offset_mm, offset, 'Bundle LUT contact_offset_mm')
    if pair.background.curvature_smoothing_half_width_mm != get_curvature_smoothing_half_width_mm(config):
        raise ValueError('Background smoothing differs from bundle configuration')
    if Path(pair.lut.metadata['reference_image']).expanduser().resolve() != reference:
        raise ValueError('Bundle configuration and LUT select different reference images')
    background = (lut_dir / pair.lut.metadata['background_model']).resolve()
    if background != (directory / BACKGROUND_FILE).resolve() or not background.is_relative_to(directory):
        raise ValueError('Bundle must contain its paired background model')

    session = build_reconstruction_provider(config_path).session
    camera = CameraModel(session.camera, session.distortion, session.expected_size[::-1])
    observation = parse_material_coordinate_specs(config['material_coordinates']).observation
    with np.load(grid_path, allow_pickle=False) as data:
        if 'st_table' in data:
            raise ValueError('Bundle must contain a frozen material grid declaring its thickness')
    grid = load_sampling_grid(grid_path, pair.lut, camera, (observation.rows, observation.columns),
                              template_xy_mm=session.xy, contact_offset_mm=offset)
    chart = load_arclength_chart(chart_path)
    if chart.chart_id != grid.chart_id or chart.parameter_bounds != grid.parameter_bounds:
        raise ValueError('Bundle reference chart and frozen grid differ')

    marker_config = _resolve_path(config['get_surface']['overall_reconstruction']['config_file'], directory)
    marker = json.loads(marker_config.read_text(encoding='utf-8'))
    paths = dict(config=config_path, reference=reference, model=model, background=background,
                 grid=grid_path, chart=chart_path, training=lut_dir / 'training.json',
                 marker_config=marker_config,
                 camera=_resolve_path(marker['camera_file'], marker_config.parent),
                 template=_resolve_path(marker['template_file'], marker_config.parent))
    anchor = directory / 'reference/reference_surface.npz'
    if anchor.is_file():
        with np.load(anchor, allow_pickle=False) as data:
            require_contact_offset(data['contact_offset_mm'], offset, 'Reference surface contact_offset_mm')
            if str(data['coordinate_chart_id']) != chart.chart_id:
                raise ValueError('Bundle reference surface and frozen grid use different charts')
        paths['reference_surface'] = anchor
    for key, relative in (('training_inputs', 'training_inputs.json'), ('migration', 'migration.json')):
        path = directory / relative
        if path.is_file():
            paths[key] = path
    files = {key: {'path': _relative(path, directory), 'sha256': file_sha256(path)}
             for key, path in paths.items()}
    return dict(format_version=1, contact_offset_mm=offset, chart_id=chart.chart_id,
                background_parameters_sha256=background_parameters_sha256(pair.background), files=files), paths


def write_thickness_bundle(bundle_dir: str | Path) -> Path:
    """Publish the manifest after the completed artifacts pass loading checks."""
    directory = Path(bundle_dir).expanduser().resolve()
    manifest = directory / MANIFEST
    contents, _ = _bundle_contents(directory)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory,
                                         prefix='.bundle-', delete=False) as stream:
            tmp_path = Path(stream.name)
            json.dump(contents, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
        # A completed bundle is immutable to callers and the publish step is atomic.
        os.link(tmp_path, manifest)
    finally:
        if tmp_path is not None:
            tmp_path.unlink()
    return manifest


def load_thickness_bundle(
    bundle_dir: str | Path, expected_offset_mm: float | None = None,
) -> ThicknessBundle:
    directory = Path(bundle_dir).expanduser().resolve()
    contents = (directory / MANIFEST).read_bytes()
    declared = json.loads(contents)
    actual, paths = _bundle_contents(directory)
    if declared != actual:
        raise ValueError(f'Bundle manifest differs from the current assets: {directory}')
    offset = actual['contact_offset_mm']
    if expected_offset_mm is not None:
        require_contact_offset(offset, expected_offset_mm, 'Bundle contact_offset_mm')
    files = actual['files']
    return ThicknessBundle(directory, paths['config'], paths['reference'], paths['model'], paths['grid'],
                           paths['background'], offset, actual['chart_id'], files['model']['sha256'],
                           files['background']['sha256'], actual['background_parameters_sha256'],
                           hashlib.sha256(contents).hexdigest())


def migrate_legacy_bundle(
    source: str | Path, output: str | Path, *, base_config: str | Path, evidence: dict[str, str],
) -> Path:
    """Publish a new bundle from an unchanged archive checked against expected digests."""
    source = Path(source).expanduser().resolve()
    directory = Path(output).expanduser().resolve()
    pair = OpticalPair.load(source)
    if pair.background.contact_offset_mm is not None:
        raise ValueError('Use the original legacy LUT and background for migration')
    paths = dict(model=source / 'normal_lut.npz', background=source / pair.lut.metadata['background_model'],
                 grid=source / 'lut_material_grid.npz', chart=source / 'reference_coordinates.npz',
                 training=source / 'training.json')
    actual = {key: file_sha256(path) for key, path in paths.items()}
    if actual != evidence or actual['background'] != pair.background_sha256:
        raise ValueError('The source calibration differs from its verified archive digests')
    if json.loads(paths['training'].read_text(encoding='utf-8'))['coordinate_chart_id'] != pair.background.chart_id:
        raise ValueError('Training report and optical models declare different charts')

    directory.mkdir(parents=True, exist_ok=False)
    write_bundle_config(base_config, directory, offset_mm=pair.contact_offset_mm,
                        reference_image=pair.lut.metadata['reference_image'])
    lut_dir = directory / LUT_DIRECTORY
    lut_dir.mkdir(parents=True)
    background = directory / BACKGROUND_FILE
    background.parent.mkdir(parents=True)
    pair.background.save(background, pair.background.chart_id, contact_offset_mm=pair.contact_offset_mm)
    pair.lut.save(lut_dir / paths['model'].name, background_model=_relative(background, lut_dir),
                  background_sha256=file_sha256(background))
    for key in ('grid', 'chart', 'training'):
        shutil.copyfile(paths[key], lut_dir / paths[key].name)
    (directory / 'migration.json').write_text(json.dumps({'source': str(source), 'sha256': evidence},
                                                          indent=2) + '\n', encoding='utf-8')
    return write_thickness_bundle(directory)


def main() -> None:
    parser = argparse.ArgumentParser(description='从经过摘要核对的旧标定归档生成逐厚度标定包')
    parser.add_argument('source', type=Path, help='包含 normal_lut.npz 和冻结网格的目录')
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', type=Path, required=True, help='原相机、模板与重建配置')
    parser.add_argument('--evidence', type=Path, required=True,
                        help='旧件预期 SHA-256 JSON，键为 model、background、grid、chart、training')
    args = parser.parse_args()
    print(migrate_legacy_bundle(args.source, args.output, base_config=args.config,
                                evidence=json.loads(args.evidence.read_text(encoding='utf-8'))))


if __name__ == '__main__':
    main()
