"""Material-grid context and validity masks shared by optical models."""

from dataclasses import dataclass

import numpy as np

from calibrate.utils.norm_pipeline import CalibrationSettings, resolve_background_exclusion_margin_px
from utils.sphere_geometry import Sphere, sphere_projection_distance_px
from utils.surface_coordinates import COORDINATE_KIND
from utils.surface_curvature import compute_surface_curvature
from utils.surface_domain import DOMAIN_KIND
from utils.surface_sampling import sample_mask_to_surface


def validate_calibration_frames(records: list[dict]) -> None:
    """Require a common material chart and st grid across all records."""
    first = records[0]['frame']
    reference_st = first.systems.observation.st
    for record in records[1:]:
        frame = record['frame']
        st = frame.systems.observation.st
        if (frame.chart.chart_id != first.chart.chart_id
                or not np.array_equal(frame.template_xy_mm, first.template_xy_mm)
                or np.shape(st) != np.shape(reference_st)
                or not np.allclose(st, reference_st, rtol=0, atol=1e-7)):
            raise ValueError(f'{frame.image_key}: calibration frames must share one material chart and grid')


@dataclass
class CalibrationFrameSamples:
    record: dict
    features: np.ndarray
    normal_valid: np.ndarray
    background_valid: np.ndarray
    contact_valid: np.ndarray
    validation_background_valid: np.ndarray


def prepare_calibration_frame(record: dict, settings: CalibrationSettings, half_width: float) -> CalibrationFrameSamples:
    """Use the current-frame geometry and calibration masks on the material grid."""
    frame = record['frame']
    grid = frame.systems.observation
    shape = grid.xyz.shape[:2]
    if frame.geometry_stage != 'final' or record.get('preview_errors'):
        raise ValueError(f'{frame.image_key}: training requires accepted final geometry')
    if (frame.chart.chart_id != grid.chart_id or frame.chart.domain_kind != DOMAIN_KIND
            or grid.coordinate_kind != COORDINATE_KIND):
        raise ValueError(f'{frame.image_key}: invalid observation coordinate chart')
    if not np.isclose(frame.contact_offset_mm, settings.contact_offset_mm, rtol=0, atol=1e-9):
        raise ValueError(f'{frame.image_key}: contact surface offset differs from settings')

    pure_bend = record.get('sample_kind') == 'pure_bend'
    expected_shapes = dict(observed_color_grid=(*shape, 3), photometric_valid_mask=shape)
    if not pure_bend:
        expected_shapes.update(
            slope_grid=(*shape, 2), sample_valid_mask=shape,
            curvature_grid_per_mm=(*shape, 3), curvature_valid_mask=shape,
            reference_normals=(*shape, 3), tangent_frames=(*shape, 3, 2),
        )
    for name, expected in expected_shapes.items():
        if np.shape(record[name]) != expected:
            raise ValueError(f'{frame.image_key}: {name} must have shape {expected}')
    if np.shape(grid.st) != (*shape, 2):
        raise ValueError(f'{frame.image_key}: observation st does not match the grid')

    if pure_bend:
        if record.get('include_for_lut', False):
            raise ValueError(f'{frame.image_key}: pure-bend frames are background-only')
        margin_px = None
    elif 'background_exclusion_margin_px' in record:
        margin_px = record['background_exclusion_margin_px']
    else:
        margin_px = resolve_background_exclusion_margin_px(
            settings, record.get('indentation_depth_mm'),
            contact_status=record.get('contact_status'),
            center_signed_distance_mm=record.get('center_signed_distance_mm'),
        )
    if margin_px is None:
        outside = np.ones(shape, dtype=bool)
    elif ('contact_exclusion_image_mask' in record
          and record.get('background_exclusion_margin_px') == margin_px):
        outside = sample_mask_to_surface(~np.asarray(record['contact_exclusion_image_mask'], bool), grid.uv)
    else:
        sphere = Sphere(record['sphere_center_xyz'], record['sphere_radius_mm'])
        distance_px = sphere_projection_distance_px(sphere, frame.camera)
        outside = sample_mask_to_surface(distance_px > margin_px, grid.uv)

    curvature = compute_surface_curvature(
        grid.xyz, grid.valid_mask, grid.coordinates, frame.template_xy_mm,
        smoothing_half_width_mm=half_width,
    )
    features = np.concatenate((grid.st, curvature.values), axis=-1).astype(np.float32)
    photo = np.asarray(record['photometric_valid_mask'], bool)
    common = (photo & grid.valid_mask & curvature.valid & np.isfinite(features).all(axis=-1)
              & np.isfinite(record['observed_color_grid']).all(axis=-1)
              & np.all((grid.st >= 0) & (grid.st <= 1), axis=-1))
    normal_valid = (np.zeros(shape, dtype=bool) if pure_bend else
                    common & np.asarray(record['curvature_valid_mask'], bool)
                    & np.isfinite(record['curvature_grid_per_mm']).all(axis=-1))
    background_valid = common & outside
    defect = settings.background_validation_defect
    validation_background_valid = background_valid
    if defect is not None:
        validation_background_valid = background_valid & sample_mask_to_surface(~defect.mask(frame.surface_mask), grid.uv)
    include_for_lut = bool(record.get('include_for_lut', not pure_bend))
    if include_for_lut:
        contact_valid = (normal_valid & np.asarray(record['sample_valid_mask'], bool)
                         & np.isfinite(record['slope_grid']).all(axis=-1)
                         & np.isfinite(record['reference_normals']).all(axis=-1)
                         & np.isfinite(record['tangent_frames']).all(axis=(-1, -2)))
        if not background_valid.any() or not contact_valid.any():
            raise ValueError(f'{frame.image_key}: background and contact each need valid observations')
    else:
        contact_valid = np.zeros(shape, dtype=bool)
        if not background_valid.any():
            raise ValueError(f'{frame.image_key}: background-only frame needs valid background observations')
    return CalibrationFrameSamples(record, features, normal_valid, background_valid, contact_valid,
                                   validation_background_valid)
