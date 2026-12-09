"""Train the existing paired optical models with measured sphere geometry."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np

from calibrate.utils.norm_pipeline import CalibrationSettings, FrameCalibrationData, _save_npz
from optical_learning.paired_training import train_contact_models
from optical_learning.samples import validate_calibration_frames
from utils.calibration_store import CalibrationRun, stage_reference_chart
from utils.surface_coordinates import build_material_sampling_grid, load_arclength_chart


def _stage_reference(anchor: FrameCalibrationData, settings: CalibrationSettings, run: CalibrationRun) -> None:
    """Store the anchor's chart and observation grid beside the LUT."""
    if not np.isclose(anchor.contact_offset_mm, settings.contact_offset_mm, rtol=0, atol=1e-9):
        raise ValueError('参考曲面的接触面偏移与训练配置不一致')
    chart = load_arclength_chart(anchor.chart_file)
    if chart.chart_id != anchor.chart.chart_id:
        raise ValueError('参考坐标文件与参考曲面的坐标标识不一致')

    observation = anchor.systems.observation
    values = build_material_sampling_grid(
        anchor.surface, anchor.chart, observation.xyz.shape[:2], anchor.template_xy_mm, anchor.camera,
    )
    if (observation.chart_id != anchor.chart.chart_id
            or not np.allclose(values['st'], observation.st, rtol=0, atol=1e-7)
            or not np.allclose(values['material_coordinates'], observation.coordinates, rtol=0, atol=1e-7)):
        raise ValueError('参考曲面的观测网格与冻结材料坐标不一致')

    stage_reference_chart(run, anchor.chart_file)
    values.update(reference_image=np.asarray(str(anchor.source_image)),
                  coordinate_chart_file=np.asarray(run.chart_file.name),
                  contact_offset_mm=np.asarray(settings.contact_offset_mm, np.float64))
    _save_npz(run.grid_file, **values)


def _checked_records(
    records: Iterable[dict], anchor: FrameCalibrationData, settings: CalibrationSettings, counts: dict[str, int],
) -> Iterator[dict]:
    """Validate records on the saved grid and route frames by depth policy.

    Air frames (``no_contact`` on the positive-normal side) and deep contact
    frames exceeding ``settings.lut_max_indentation_depth_mm`` contribute only
    to background fitting, while frames reaching ``beyond_surface`` or
    ``settings.background_max_indentation_depth_mm`` are excluded from both
    models.
    """
    for record in records:
        validate_calibration_frames([{'frame': anchor}, record])
        status = training_role(record, settings)
        counts[status] += 1
        if status not in ('beyond_surface', 'geometry_conflict'):
            yield dict(record, include_for_lut=status == 'background_and_lut')


def training_role(record: dict, settings: CalibrationSettings) -> str:
    """Classify target geometry against the session's declared contact state."""
    if record.get('sample_kind') == 'pure_bend':
        if record.get('declared_contact') != 'pure_bend' or record.get('include_for_lut', False):
            raise ValueError(f"{record['frame'].image_key}: 纯弯曲帧须明确标记且仅用于背景")
        return 'background_only_pure_bend'
    status = record['contact_status']
    if status not in ('contact', 'no_contact'):
        raise ValueError(f'无效的接触状态：{status!r}')
    radius = record['sphere_radius_mm']
    if isinstance(radius, bool) or not np.isfinite(radius) or radius <= 0:
        raise ValueError(f"{record['frame'].image_key}: 测量球半径必须是有限正数")
    declared = record.get('declared_contact')
    if declared is not None and declared not in ('contact', 'no_contact'):
        raise ValueError(f"{record['frame'].image_key}: 声明的接触状态无效")
    if declared is not None and declared != status:
        return 'geometry_conflict'
    if status == 'no_contact':
        return 'beyond_surface' if record['center_signed_distance_mm'] < 0 else 'background_only_no_contact'
    depth = float(record['indentation_depth_mm'])
    if not np.isfinite(depth) or depth < 0:
        raise ValueError(f"{record['frame'].image_key}: 压入深度无效")
    bg_max = settings.background_max_indentation_depth_mm
    if bg_max is not None and depth >= bg_max:
        return 'beyond_surface'
    lut_max = settings.lut_max_indentation_depth_mm
    if lut_max is not None and depth > lut_max:
        return 'background_only_deep'
    return 'background_and_lut' if record.get('include_for_lut', True) else 'background_only_reviewed'


def train(
    records: Iterable[dict],
    settings: CalibrationSettings,
    anchor: FrameCalibrationData,
    output: str | Path,
    half_width: float,
    *,
    annotation_source: dict | None = None,
    use_internal_validation: bool = False,
) -> dict:
    """Fit and save Background and MLP8 using measured, reviewed frame records.

    All records must use the anchor's material chart and observation grid.
    Verified air frames and deep contact frames above
    ``settings.lut_max_indentation_depth_mm`` feed ``BackgroundMLP`` only,
    ``beyond_surface`` frames are excluded from both models, and remaining
    contact frames supervise both ``BackgroundMLP`` and ``MLP8``.
    ``half_width`` is the background curvature smoothing half-width in mm.
    The default fits both models on all routed frames and reserves evaluation
    for the independent video. The report, models, chart and grid are kept
    under ``output``.
    """
    output = Path(output).expanduser().resolve()
    lut_dir, background_dir = output / 'lut', output / 'background'
    if lut_dir.exists() or background_dir.exists():
        raise FileExistsError(f'训练输出目录已存在：{output}')
    settings = replace(settings, method='mlp8', reference_image=anchor.source_image)
    settings.require_sphere()
    lut_dir.mkdir(parents=True, exist_ok=False)
    background_dir.mkdir(parents=True, exist_ok=False)
    run = CalibrationRun(lut_dir, 'mlp8')
    _stage_reference(anchor, settings, run)
    counts = dict(background_and_lut=0, background_only_no_contact=0,
                  background_only_deep=0, background_only_reviewed=0,
                  background_only_pure_bend=0, beyond_surface=0, geometry_conflict=0)
    source = dict(annotation_source or {}, training_role_counts=counts)
    return train_contact_models(
        _checked_records(records, anchor, settings, counts), settings, lut_dir,
        background_directory=background_dir, curvature_smoothing_half_width_mm=half_width,
        annotation_source=source, use_internal_validation=use_internal_validation,
        sphere_center_source='measured_sphere_center',
    )
