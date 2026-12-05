"""Prepare paired calibration records and save the current training bundle."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from calibrate.utils.norm_pipeline import (
    CalibrationSettings,
    FrameCalibrationData,
    _coordinate_metadata,
    _reference_sampling_grid_values,
    _save_npz,
    finalize_observed_image,
    load_frame_calibration_data,
)
from optical_learning.paired_training import GENERATION, train_contact_models
from utils.calibration_store import create_run, stage_reference_chart
from utils.image_io import load_linear_image
from utils.region_annotations import RegionAnnotation


def load_contact_record(
    entry: dict, annotation: RegionAnnotation, settings: CalibrationSettings, anchor: FrameCalibrationData,
    *, verify_source: bool = False,
) -> dict:
    path = settings.work_dir / 'prepared' / f"{entry['index']:06d}.npz"
    frame = load_frame_calibration_data(path, settings)
    key = entry['key']
    if frame.image_key != key or frame.image_index != entry['index']:
        raise ValueError(f'{key} 的几何缓存与清单不一致，请重新准备几何')
    if verify_source and not np.array_equal(frame.linear_rgb, load_linear_image(entry['source_image'])):
        raise ValueError(f'{key} 的图像与几何缓存不一致，请重新生成标注和几何')
    return finalize_observed_image(frame, anchor, annotation, settings)


def train_model_bundle(
    records: Iterable[dict], settings: CalibrationSettings, anchor: FrameCalibrationData,
    *, lut_workspace: Path, background_workspace: Path, curvature_smoothing_half_width_mm: float,
    annotation_source: dict | None = None,
) -> dict:
    """Fit the current-generation models and stage their shared chart and sampling grid."""
    run = create_run(lut_workspace, 'mlp8')
    stage_reference_chart(run, anchor.chart_file)
    metadata = _coordinate_metadata(anchor, run.model_file)
    metadata['reference_image'] = str(anchor.source_image)
    _save_npz(run.grid_file, **_reference_sampling_grid_values(settings, metadata, output_dir=run.directory))
    return train_contact_models(
        records, settings, run.directory,
        background_directory=background_workspace / run.directory.name,
        curvature_smoothing_half_width_mm=curvature_smoothing_half_width_mm,
        annotation_source=annotation_source,
    )
