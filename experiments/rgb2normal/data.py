"""Load annotated sphere contacts on their common material grid."""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from calibrate.utils.norm_pipeline import (
    FrameCalibrationError,
    load_frame_calibration_data,
    load_manifest,
    parse_settings,
)
from optical_learning.calibration import load_contact_record
from optical_learning.samples import prepare_calibration_frame, validate_calibration_frames
from utils.config import get_curvature_smoothing_half_width_mm, load_config
from utils.region_annotations import load_regions


@dataclass(frozen=True)
class CalibrationFrame:
    """One annotated image, with fields sampled on the full material grid.

    ``center_px`` and ``uv`` use distorted image (u, v) pixels. ``center_st``
    uses dimensionless material coordinates. RGB is linear RGB;
    reference normals are camera-frame unit normals. ``tilt_degrees`` compares
    each sphere normal with the fixed undeformed normal at the contact center.
    The two boolean masks select background and sphere-contact observations.
    """

    image_key: str
    annotation_status: str
    source_image: Path
    center_px: tuple[float, float]
    center_st: tuple[float, float]
    indentation_depth_mm: float
    rgb: np.ndarray
    reference_normals: np.ndarray
    background_valid: np.ndarray
    contact_valid: np.ndarray
    uv: np.ndarray
    tilt_degrees: np.ndarray


@dataclass(frozen=True)
class CalibrationBatch:
    """Validated frames, input provenance and per-image preparation outcomes."""

    frames: list[CalibrationFrame]
    geometry_dir: Path
    annotations: Path
    image_root: Path
    manifest_image_root: Path
    manifest_path: Path
    reference_image: Path
    chart_id: str
    sphere_radius_mm: float
    excluded: list[dict]
    failed: list[dict]


def _manifest_entries(manifest: dict) -> list[dict]:
    if not isinstance(manifest, dict) or not isinstance(manifest.get('images'), list):
        raise ValueError('Geometry manifest must contain an image list')
    entries = manifest['images']
    keys, indices = set(), set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('Geometry manifest image entries must be objects')
        key, index = entry.get('key'), entry.get('index')
        if (not isinstance(key, str) or not key or Path(key).is_absolute()
                or '..' in Path(key).parts or Path(key).as_posix() != key):
            raise ValueError(f'Geometry manifest image key must be a relative path: {key!r}')
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f'{key}: invalid geometry manifest index')
        if key in keys or index in indices:
            raise ValueError(f'{key}: duplicate image key or index in geometry manifest')
        if entry.get('status') not in {'prepared', 'skip'}:
            raise ValueError(f'{key}: invalid geometry manifest status')
        if not isinstance(entry.get('source_image'), str):
            raise ValueError(f'{key}: geometry manifest needs source_image')
        keys.add(key)
        indices.add(index)
    return sorted(entries, key=lambda entry: entry['key'])


def _regions_for_roots(path: Path, manifest_root: Path, image_root: Path, keys: set[str]) -> dict:
    """Match annotations authored against either the original or relocated root."""
    regions = {key: region for key, region in load_regions(path, image_root=manifest_root).items()
               if key in keys}
    if image_root != manifest_root:
        relocated = load_regions(path, image_root=image_root)
        for key in keys & relocated.keys():
            if key in regions:
                raise ValueError(f'{key}: annotations refer to both original and relocated roots')
            regions[key] = relocated[key]
    return regions


def _check_annotation_report(path: Path, settings, chart_id: str) -> None:
    report_path = path.parent / 'report.json'
    if not report_path.is_file():
        return
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if not isinstance(report, dict):
        raise ValueError(f'{report_path}: annotation report must be an object')
    for name, expected in (('sphere_radius_mm', settings.sphere_radius_mm),
                           ('sphere_side', settings.sphere_side),
                           ('coordinate_chart_id', chart_id)):
        if name in report and report[name] != expected:
            raise ValueError(f'{report_path}: {name} differs from the geometry or configuration')


def _tilt_degrees(record: dict, center_px: tuple[float, float]) -> np.ndarray:
    """Angle to the fixed reference normal nearest the contact center."""
    grid = record['frame'].systems.observation
    reference = np.asarray(record['reference_normals'], dtype=np.float64)
    normal_length = np.linalg.norm(reference, axis=-1)
    center_valid = (grid.valid_mask & np.asarray(record['curvature_valid_mask'], bool)
                    & np.isfinite(grid.uv).all(axis=-1)
                    & np.isfinite(reference).all(axis=-1) & (normal_length > 0))
    if not center_valid.any():
        raise ValueError(f"{record['frame'].image_key}: contact center has no valid reference normal")
    distance2 = np.sum((grid.uv - np.asarray(center_px)) ** 2, axis=-1)
    center_index = np.unravel_index(np.argmin(np.where(center_valid, distance2, np.inf)), center_valid.shape)
    pole = reference[center_index] / normal_length[center_index]
    sphere_normals = np.asarray(record['normal_gt_grid'], dtype=np.float64)
    lengths = np.linalg.norm(sphere_normals, axis=-1)
    valid = np.isfinite(sphere_normals).all(axis=-1) & np.isfinite(lengths) & (lengths > 0)
    cosine = np.full(lengths.shape, np.nan)
    cosine[valid] = np.einsum('ij,j->i', sphere_normals[valid], pole) / lengths[valid]
    return np.degrees(np.arccos(np.clip(cosine, -1, 1))).astype(np.float32)


def _frame_from_record(entry: dict, annotation, record: dict, samples, source: Path) -> CalibrationFrame:
    frame = record['frame']
    grid = frame.systems.observation
    center_st, center_valid = frame.chart.to_st(np.asarray(record['contact_center_parameters']))
    if not center_valid or not np.isfinite(center_st).all():
        raise ValueError(f"{entry['key']}: contact center falls outside the material chart")
    tilt = _tilt_degrees(record, tuple(annotation.center_px))
    if not np.isfinite(tilt[samples.contact_valid]).all():
        raise ValueError(f"{entry['key']}: sphere labels contain invalid contact angles")
    return CalibrationFrame(
        image_key=entry['key'], annotation_status=annotation.status,
        source_image=source,
        center_px=tuple(map(float, annotation.center_px)),
        center_st=tuple(map(float, center_st)),
        indentation_depth_mm=float(annotation.indentation_depth_mm),
        rgb=np.asarray(record['observed_color_grid']),
        reference_normals=np.asarray(record['reference_normals']),
        background_valid=samples.background_valid, contact_valid=samples.contact_valid,
        uv=np.asarray(grid.uv),
        tilt_degrees=tilt,
    )


def load_batch(
    config: Path, geometry_dir: Path, annotations: Path, image_root: Path | None = None,
) -> CalibrationBatch:
    """Replay explicit sphere labels and verify their raw images against geometry.

    The manifest's logical image keys identify annotations and prepared caches.
    Supplying ``image_root`` remaps those keys to a relocated raw-image directory;
    annotations may refer to either the manifest root or that relocated root.
    All returned frames share one material chart and grid. Excluded and failed
    images are recorded separately, while invalid batch-wide inputs raise.
    """
    config = Path(config).expanduser().resolve()
    work = Path(geometry_dir).expanduser().resolve()
    labels = Path(annotations).expanduser().resolve()
    if not labels.is_file():
        raise FileNotFoundError(f'Annotation file does not exist: {labels}')
    settings = replace(parse_settings(config), work_dir=work, annotations_file=labels)
    settings.require_sphere()
    half_width = get_curvature_smoothing_half_width_mm(load_config(config))
    manifest = load_manifest(settings)
    entries = _manifest_entries(manifest)
    manifest_root = Path(manifest['image_root']).expanduser().resolve()
    source_root = Path(image_root).expanduser().resolve() if image_root is not None else manifest_root
    if not source_root.is_dir():
        raise NotADirectoryError(f'Image root is not a directory: {source_root}')
    anchor = load_frame_calibration_data(work / 'reference_surface.npz', settings)
    chart_id = manifest['coordinate_chart_id']
    if anchor.chart.chart_id != chart_id:
        raise ValueError('Geometry anchor and manifest use different material charts')
    _check_annotation_report(labels, settings, chart_id)
    regions = _regions_for_roots(labels, manifest_root, source_root, {entry['key'] for entry in entries})

    frames, excluded, failed = [], [], []
    first_record = None
    for entry in entries:
        key = entry['key']
        annotation = regions.get(key)
        if entry['status'] != 'prepared':
            excluded.append(dict(image_key=key, reason=entry.get('reason') or 'geometry_skipped',
                                 message=entry.get('message', '')))
            continue
        if annotation is None:
            excluded.append(dict(image_key=key, reason='annotation_missing'))
            continue
        if annotation.status == 'skip':
            excluded.append(dict(image_key=key, reason='annotation_skipped'))
            continue
        if annotation.shape != 'sphere_contact' or annotation.semantics != 'contact_boundary':
            excluded.append(dict(image_key=key, reason='annotation_not_sphere_contact'))
            continue
        source = (source_root / key).resolve() if image_root is not None else Path(entry['source_image']).expanduser().resolve()
        try:
            record = load_contact_record(dict(entry, source_image=str(source)), annotation, settings, anchor,
                                         verify_source=True)
            samples = prepare_calibration_frame(record, settings, half_width)
            result = _frame_from_record(entry, annotation, record, samples, source)
        except FrameCalibrationError as error:
            if error.code == 'coordinate_chart_invalid':
                raise
            failed.append(dict(image_key=key, reason=error.code, message=str(error)))
            continue
        except (OSError, ValueError, RuntimeError) as error:
            failed.append(dict(image_key=key, reason=type(error).__name__, message=str(error)))
            continue
        if first_record is None:
            first_record = record
        else:
            validate_calibration_frames([first_record, record])
        frames.append(result)

    if not frames:
        raise ValueError(f'No usable annotated calibration frames in {labels}; '
                         f'{len(excluded)} excluded, {len(failed)} failed')
    return CalibrationBatch(
        frames=frames, geometry_dir=work, annotations=labels,
        image_root=source_root, manifest_image_root=manifest_root, manifest_path=work / 'manifest.json',
        reference_image=anchor.source_image, chart_id=chart_id, sphere_radius_mm=float(settings.sphere_radius_mm),
        excluded=excluded, failed=failed,
    )
