"""Shared frame preparation and dataset utilities for optical-train and optical_anno."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from pathlib import Path
import csv
import glob
import json
import math
import os
import cv2
import numpy as np
from utils.config import load_config, load_contact_surface_offset_mm
from utils.calibration_store import lut_directory, validate_method
from utils.image_io import load_linear_image, linear_rgb_to_tracking_bgr8, validate_linear_rgb
from utils.surface_coordinates import (ArcLengthChart, COORDINATE_KIND, FRAME_CONVENTION, load_arclength_chart,
                                       save_arclength_chart, build_material_sampling_grid)
from utils.surface_geometry import (OffsetSurface, ParametricSurface, compute_surface_geometry,
                                    normals_to_local_slopes)
from utils.surface_domain import DOMAIN_KIND, extend_surface
from utils.surface_projection import CameraModel, project_points, unproject_rays
from utils.surface_sampling import (sample_mask_to_surface,
                                    sample_linear_rgb_to_surface)
from utils.sphere_geometry import (intersect_sphere_rays, select_sphere_cap,
                                   sphere_normals)
from utils.sphere_contact import SphereSurfaceContact
from utils.color_difference import (CAMERA_RGB_TRANSFER_FUNCTION, RAW_RESIDUAL_ALIGNMENT,
                                    require_camera_rgb_transfer,
                                    signed_color_difference)
from utils.region_annotations import RightEdgeDefect, dilate_contact_mask, region_masks
from utils.reconstruction_interface import (load_material_coordinate_specs, MaterialCoordinateMap,
                                            MaterialCoordinateSystems)
from reconstruction.surface_reconstruction.surface import SurfaceModel, BicubicSurfaceAdapter
from reconstruction.surface_reconstruction.run_reconstruction import SurfaceReconstructionProvider, SurfaceReconstructionSession
from reconstruction.surface_reconstruction.tracking import match_still_markers
from reconstruction.surface_reconstruction.markers import (InnerRegion, find_tracking_region,
    marker_reference_sizes, build_marker_image_mask, project_marker_pixels)


DEFAULT_BACKGROUND_CONTACT_EXCLUSION_MARGIN_PX = 20
DEFAULT_BACKGROUND_ZERO_SLOPE_RATIO = 0.25
DEFAULT_CONTACT_CORE_RADIUS_FRACTION = 0.65


class FrameCalibrationError(ValueError):
    def __init__(self, code, message, metrics=None, *, preview=None):
        self.code = code
        self.metrics = metrics or {}
        self.preview = preview
        super().__init__(f'{code}: {message}')
        self.display_message = str(self)


def _path(value, base, name):
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError(f'normal_calibration.{name} must be an explicit path')
    value = Path(value).expanduser()
    return (base/value).resolve() if not value.is_absolute() else value.resolve()


@dataclass(frozen=True)
class CalibrationSettings:
    work_dir: Path
    input_file: Path
    output: Path
    annotations_file: Path
    contact_offset_mm: float
    images: tuple[str, ...] = ()
    reference_image: Path | None = None
    image_root: Path | None = None
    sphere_radius_mm: float | None = None
    sphere_side: str | None = None
    boundary_model: str | None = None
    background_max_abs: float = .01
    background_min_fraction: float = .1
    validation_fraction: float = .2
    validation_rms_degrees: float = 5.
    maximum_out_of_range_fraction: float = .05
    maximum_unsupported_fraction: float = .05
    method: str = 'mlp8'
    lut_dir: Path | None = None
    mlp_options: dict = field(default_factory=dict)
    background_contact_exclusion_margin_px: int = DEFAULT_BACKGROUND_CONTACT_EXCLUSION_MARGIN_PX
    deep_contact_depth_mm: float | None = None
    deep_background_contact_exclusion_margin_px: int | None = None
    lut_max_indentation_depth_mm: float | None = None
    background_max_indentation_depth_mm: float | None = None
    background_zero_slope_ratio: float = DEFAULT_BACKGROUND_ZERO_SLOPE_RATIO
    contact_core_radius_fraction: float = DEFAULT_CONTACT_CORE_RADIUS_FRACTION
    single_frame_markers: bool = False
    background_validation_defect: RightEdgeDefect | None = None

    def __post_init__(self):
        validate_method(self.method)
        margin = self.background_contact_exclusion_margin_px
        if isinstance(margin, bool) or not isinstance(margin, int) or margin < 0:
            raise ValueError('normal_calibration.background_contact_exclusion_margin_px 必须是非负整数')
        deep_depth = self.deep_contact_depth_mm
        deep_margin = self.deep_background_contact_exclusion_margin_px
        if (deep_depth is None) != (deep_margin is None):
            raise ValueError(
                'normal_calibration.deep_contact_depth_mm 与 deep_background_contact_exclusion_margin_px 必须同时配置'
            )
        if deep_depth is not None:
            if isinstance(deep_depth, bool) or not isinstance(deep_depth, (int, float, np.number)) \
                    or not np.isfinite(float(deep_depth)) or float(deep_depth) <= 0:
                raise ValueError('normal_calibration.deep_contact_depth_mm 必须是有限正数')
            if isinstance(deep_margin, bool) or not isinstance(deep_margin, int) or deep_margin < margin:
                raise ValueError(
                    'normal_calibration.deep_background_contact_exclusion_margin_px 必须是不小于基础保护圈的整数'
                )
            object.__setattr__(self, 'deep_contact_depth_mm', float(deep_depth))
        for field_name in ('lut_max_indentation_depth_mm', 'background_max_indentation_depth_mm'):
            limit = getattr(self, field_name)
            if limit is not None:
                if isinstance(limit, bool) or not isinstance(limit, (int, float, np.number)) \
                        or not np.isfinite(float(limit)) or float(limit) <= 0:
                    raise ValueError(f'normal_calibration.{field_name} 必须是有限正数')
                object.__setattr__(self, field_name, float(limit))
        if (self.lut_max_indentation_depth_mm is not None
                and self.background_max_indentation_depth_mm is not None
                and self.background_max_indentation_depth_mm < self.lut_max_indentation_depth_mm):
            raise ValueError(
                'normal_calibration.background_max_indentation_depth_mm 须大于等于 lut_max_indentation_depth_mm'
            )
        bg_ratio = self.background_zero_slope_ratio
        if isinstance(bg_ratio, bool) or not isinstance(bg_ratio, (int, float, np.number)) \
                or not np.isfinite(float(bg_ratio)) or float(bg_ratio) < 0:
            raise ValueError('normal_calibration.background_zero_slope_ratio 必须是非负有限实数')
        object.__setattr__(self, 'background_zero_slope_ratio', float(bg_ratio))
        core_fraction = self.contact_core_radius_fraction
        if isinstance(core_fraction, bool) or not isinstance(core_fraction, (int, float, np.number)) \
                or not np.isfinite(float(core_fraction)) or not 0 < float(core_fraction) <= 1:
            raise ValueError('normal_calibration.contact_core_radius_fraction 必须在 (0, 1] 内')
        object.__setattr__(self, 'contact_core_radius_fraction', float(core_fraction))
        if not isinstance(self.mlp_options, dict):
            raise ValueError('normal_calibration.mlp must be a mapping')
        if not np.isfinite(self.contact_offset_mm):
            raise ValueError('contact_surface.offset_mm must be finite')
        if not np.isfinite(self.validation_rms_degrees) or self.validation_rms_degrees <= 0:
            raise ValueError('Invalid validation RMS threshold')
        if (not 0 < self.validation_fraction < 1 or not 0 <= self.background_max_abs
                or not np.isfinite(self.background_max_abs) or not 0 < self.background_min_fraction <= 1
                or not 0 <= self.maximum_out_of_range_fraction <= 1
                or not 0 <= self.maximum_unsupported_fraction <= 1):
            raise ValueError('Invalid calibration checks')

    def require_sphere(self):
        if self.sphere_radius_mm is None or not np.isfinite(self.sphere_radius_mm) or self.sphere_radius_mm <= 0:
            raise ValueError('sphere_radius_mm must specify the real positive radius in mm')
        if self.sphere_side not in {'positive_normal', 'negative_normal'}:
            raise ValueError('sphere_side must be positive_normal or negative_normal')
        if self.boundary_model != 'zero_boundary_displacement':
            raise ValueError('Only explicit zero_boundary_displacement is supported')

    @property
    def side(self):
        self.require_sphere()
        return 1 if self.sphere_side == 'positive_normal' else -1


def resolve_background_exclusion_margin_px(
    settings: CalibrationSettings,
    indentation_depth_mm: float | None,
    *,
    contact_status: str | None = None,
    center_signed_distance_mm: float | None = None,
) -> int | None:
    """Resolve the image-space sphere exclusion margin for one calibration frame.

    Returns ``None`` for verified air frames (no contact on the positive-normal side)
    so the full valid surface participates in background fitting. Deep presses above
    ``settings.deep_contact_depth_mm`` widen the guard ring to
    ``settings.deep_background_contact_exclusion_margin_px``.
    """
    if contact_status == 'no_contact':
        if center_signed_distance_mm is not None and center_signed_distance_mm >= 0:
            return None
        if center_signed_distance_mm is not None and center_signed_distance_mm < 0 \
                and settings.deep_background_contact_exclusion_margin_px is not None:
            return settings.deep_background_contact_exclusion_margin_px
        if indentation_depth_mm is not None and indentation_depth_mm <= 0:
            return None
    if (settings.deep_contact_depth_mm is not None
            and settings.deep_background_contact_exclusion_margin_px is not None
            and indentation_depth_mm is not None
            and np.isfinite(indentation_depth_mm)
            and float(indentation_depth_mm) > settings.deep_contact_depth_mm):
        return settings.deep_background_contact_exclusion_margin_px
    return settings.background_contact_exclusion_margin_px


def parse_settings(config_path, overrides=None):
    config_path = Path(config_path).expanduser().resolve()
    config = load_config(config_path)
    raw = dict(config.get('normal_calibration', {}))
    raw.update({key: value for key, value in (overrides or {}).items() if value is not None})
    base = config_path.parent
    work = _path(raw.get('work_dir', 'assets/normal_calibration'), base, 'work_dir')
    images = raw.get('images', [])
    if isinstance(images, str):
        images = [images]
    patterns = tuple(str(_path(pattern, base, 'images')) for pattern in images)
    reference = raw.get('reference_image')
    checks = raw.get('checks') or {}
    defect = checks.get('background_right_edge_defect')
    if defect is not None and (not isinstance(defect, dict) or set(defect) != {'rows', 'inset_px'}):
        raise ValueError('normal_calibration.checks.background_right_edge_defect 需要 rows 和 inset_px')
    return CalibrationSettings(work_dir=work,
        input_file=_path(raw.get('input_file') or work/'normal_samples.npz', base, 'input_file'),
        output=_path(raw.get('output') or work/'normal_lut.npz', base, 'output'),
        annotations_file=_path(raw.get('annotations_file') or work/'manual_regions.yaml', base, 'annotations_file'),
        contact_offset_mm=load_contact_surface_offset_mm(config_path),
        images=patterns, reference_image=_path(reference, base, 'reference_image') if reference else None,
        sphere_radius_mm=raw.get('sphere_radius_mm'), sphere_side=raw.get('sphere_side'),
        boundary_model=raw.get('boundary_model'),
        method=validate_method(raw.get('method', 'mlp8')),
        lut_dir=lut_directory(config_path, dict(config, normal_calibration=raw)),
        mlp_options=raw.get('mlp') or {},
        background_contact_exclusion_margin_px=raw.get('background_contact_exclusion_margin_px',
                                                       DEFAULT_BACKGROUND_CONTACT_EXCLUSION_MARGIN_PX),
        deep_contact_depth_mm=raw.get('deep_contact_depth_mm'),
        deep_background_contact_exclusion_margin_px=raw.get('deep_background_contact_exclusion_margin_px'),
        lut_max_indentation_depth_mm=raw.get('lut_max_indentation_depth_mm'),
        background_max_indentation_depth_mm=raw.get('background_max_indentation_depth_mm'),
        background_zero_slope_ratio=raw.get('background_zero_slope_ratio',
                                            DEFAULT_BACKGROUND_ZERO_SLOPE_RATIO),
        contact_core_radius_fraction=raw.get('contact_core_radius_fraction',
                                             DEFAULT_CONTACT_CORE_RADIUS_FRACTION),
        background_validation_defect=RightEdgeDefect(**defect) if defect is not None else None,
        **{key: float(checks[key]) for key in ('background_max_abs', 'background_min_fraction',
           'validation_fraction', 'validation_rms_degrees', 'maximum_out_of_range_fraction',
           'maximum_unsupported_fraction') if key in checks})


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=_json_value), encoding='utf-8')
    temporary.replace(path)


def _save_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {key: np.asarray(value) for key, value in values.items()}
    if any(value.dtype.hasobject for value in values.values()):
        raise ValueError('Object arrays are forbidden in calibration caches')
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)
    return path


@dataclass
class FrameCalibrationData:
    image_key: str
    image_index: int
    source_image: Path
    linear_rgb: np.ndarray
    surface_mask: np.ndarray
    tracking: dict
    template_xy_mm: np.ndarray
    reference_marker_sizes: np.ndarray
    marker_image_mask: np.ndarray
    coefficients: np.ndarray
    surface: ParametricSurface
    contact_offset_mm: float
    camera: CameraModel
    chart: ArcLengthChart
    chart_file: Path
    systems: MaterialCoordinateSystems
    geometry_stage: str
    fit_info: dict
    solver_options: dict
    marker_fit_valid: np.ndarray | None = None


def _provider_from_frame(frame):
    """Rehydrate only cached calibration arrays; do not reopen configuration or images."""
    session = SurfaceReconstructionSession.__new__(SurfaceReconstructionSession)
    session.model = SurfaceModel(frame.template_xy_mm, frame.camera.matrix, frame.camera.distortion, frame.solver_options)
    session.xy = frame.template_xy_mm
    session.ids = np.arange(len(session.xy))
    session.camera, session.distortion = frame.camera.matrix, frame.camera.distortion
    session.expected_size = frame.camera.image_shape[::-1]
    session.row_direction = 'auto'
    session.shape_failed_frames = session.lost_frames = session.segment = 0
    session.tracker = None
    provider = SurfaceReconstructionProvider.__new__(SurfaceReconstructionProvider)
    provider.session = session
    provider.contact_offset_mm = frame.contact_offset_mm
    provider.coordinate_chart = frame.chart
    provider.coordinate_chart_file = frame.chart_file
    provider._device_basis = {}
    provider.last_frame_result = dict(tracking=frame.tracking,
        inner_region=InnerRegion((0, 0, *session.expected_size), np.empty((0, 1, 2), int),
                                 frame.surface_mask, frame.surface_mask),
        coefficients=frame.coefficients, info=frame.fit_info)
    return provider


def _specs(frame):
    from utils.reconstruction_interface import CoordinateGridSpec, MaterialCoordinateSpecs
    return MaterialCoordinateSpecs(**{name: CoordinateGridSpec(*getattr(frame.systems, name).xyz.shape[:2])
                                     for name in ('geometry', 'lightfield', 'observation')})


def _save_frame(path, frame):
    from reconstruction.get_surface import save_material_coordinates
    provider = _provider_from_frame(frame)
    if frame.marker_fit_valid is not None:
        provider.last_frame_result['marker_fit_valid'] = frame.marker_fit_valid
    save_material_coordinates(path, frame.systems, frame.surface_mask, frame.linear_rgb, provider,
        surface_coefficients=frame.coefficients, geometry_stage=frame.geometry_stage,
        metadata=dict(image_key=frame.image_key, image_index=frame.image_index, source_image=str(frame.source_image)))
    with np.load(path, allow_pickle=False) as data:
        values = {key: data[key] for key in data.files}
    grid = frame.systems.observation
    geometry = compute_surface_geometry(grid.xyz, grid.valid_mask)
    values.update(principal_curvatures_per_mm=geometry['principal_curvatures'].astype(np.float32),
                  curvature_grid_per_mm=_curvature_components(geometry), curvature_valid_mask=geometry['valid'])
    values.update(reference_marker_sizes=np.asarray(frame.reference_marker_sizes, np.float64),
                  marker_image_mask=np.asarray(frame.marker_image_mask, bool),
                  solver_options=np.asarray(json.dumps(frame.solver_options)),
                  format_version=np.asarray(5, np.int32),
                  contact_offset_mm=np.asarray(frame.contact_offset_mm, np.float64))
    return _save_npz(path, **values)


def _curvature_components(geometry):
    """Return the symmetric curvature tensor in the same tangent basis as p/q, in 1/mm."""
    tensor = np.asarray(geometry['curvature_tensor'])
    return np.stack((tensor[..., 0, 0], tensor[..., 0, 1], tensor[..., 1, 1]), axis=-1).astype(np.float32)


def _require_contact_offset(actual, expected, artifact_name):
    try:
        actual = float(actual)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{artifact_name} has no valid contact_offset_mm; rerun prepare and calibration') from exc
    if not np.isfinite(actual) or not np.isclose(actual, expected, atol=1e-9, rtol=0):
        raise ValueError(
            f'{artifact_name} contact_offset_mm={actual!r} differs from configured '
            f'{expected!r}; rerun prepare and calibration')


def _frame_surface(model, coefficients, contact_offset_mm, parameter_bounds):
    marker_surface = BicubicSurfaceAdapter(model, coefficients)
    return OffsetSurface(extend_surface(marker_surface, parameter_bounds), contact_offset_mm)


def load_frame_calibration_data(path: str | Path, settings: CalibrationSettings) -> FrameCalibrationData:
    """Replay frozen geometry, refreshing frame and marker masks from cached RGB."""
    path = Path(path).resolve()
    try:
        with np.load(path, allow_pickle=False) as data:
            version = int(data['format_version'])
            if version == 5:
                if str(data['color_space']) != 'linear_rgb':
                    raise ValueError('Geometry cache requires linear RGB')
                require_camera_rgb_transfer({'rgb_transfer_function': str(data['rgb_transfer_function'])}, '几何缓存')
                linear_rgb = validate_linear_rgb(data['observed_linear_rgb'])
            else:
                raise ValueError('Geometry cache predates black-frame domain; rerun prepare')
            if 'contact_offset_mm' not in data:
                raise ValueError('Geometry cache has no contact_offset_mm; rerun prepare')
            contact_offset_mm = float(data['contact_offset_mm'])
            _require_contact_offset(contact_offset_mm, settings.contact_offset_mm, 'Geometry cache')
            if 'domain_kind' not in data:
                raise ValueError('Geometry cache lacks black-frame domain; rerun prepare')
            chart_file = (path.parent/str(data['coordinate_chart_file'])).resolve()
            chart = load_arclength_chart(chart_file)
            if (str(data['coordinate_chart_id']) != chart.chart_id
                    or str(data['coordinate_kind']) != COORDINATE_KIND
                    or str(data['frame_convention']) != FRAME_CONVENTION
                    or str(data['domain_kind']) != DOMAIN_KIND or chart.domain_kind != DOMAIN_KIND):
                raise ValueError('Coordinate chart or black-frame domain mismatch; rerun prepare')
            camera = CameraModel(data['camera_matrix'], data['dist_coeffs'], tuple(data['image_shape']))
            template = np.asarray(data['template_xy_mm'], np.float64)
            options = json.loads(str(data['solver_options']))
            model = SurfaceModel(template, camera.matrix, camera.distortion, options)
            coefficients = np.asarray(data['surface_coefficients'], np.float64)
            surface = _frame_surface(model, coefficients, contact_offset_mm, chart.parameter_bounds)
            try:
                _, region = find_tracking_region(linear_rgb_to_tracking_bgr8(linear_rgb))
            except (RuntimeError, cv2.error) as exc:
                raise FrameCalibrationError('region_not_found', str(exc)) from exc
            maps = {}
            for name in ('geometry', 'lightfield', 'observation'):
                mask_key = ('geometry_grid_valid_mask' if name == 'geometry' and 'geometry_grid_valid_mask' in data
                            else f'{name}_valid_mask')
                maps[name] = MaterialCoordinateMap(data[f'{name}_xyz'], data[f'{name}_uv'],
                    data[f'{name}_coordinates'], data[mask_key], data[f'{name}_st'], COORDINATE_KIND, chart.chart_id)
                expected_st, coordinate_valid = chart.to_st(maps[name].coordinates)
                if not coordinate_valid.all() or not np.allclose(expected_st, maps[name].st, atol=1e-6, rtol=0):
                    raise ValueError('Cached st/material coordinates differ from reference chart')
                # An old segmentation may have removed dark gel connected to
                # the frame. Rebuild validity instead of intersecting that mask;
                # the XYZ, UV and frozen material identities remain unchanged.
                _, projected = project_points(maps[name].xyz, camera)
                maps[name] = replace(maps[name], valid_mask=(coordinate_valid & projected
                    & sample_mask_to_surface(region.mask, maps[name].uv)))
            projected_markers = (
                project_marker_pixels(model.B @ coefficients, camera.matrix, camera.distortion)
                if len(template) == len(data['marker_pixels']) else None
            )
            marker_mask = build_marker_image_mask(linear_rgb, data['marker_pixels'],
                                                 data['marker_valid'], data['reference_marker_sizes'],
                                                 fallback_pixels=projected_markers)
            return FrameCalibrationData(str(data['image_key']), int(data['image_index']),
                Path(str(data['source_image'])), linear_rgb, region.mask,
                dict(pixels=data['marker_pixels'], valid=data['marker_valid'], confidence=data['marker_confidence']),
                template, data['reference_marker_sizes'], marker_mask, coefficients, surface, contact_offset_mm,
                camera, chart, chart_file, MaterialCoordinateSystems(**maps), str(data['geometry_stage']),
                json.loads(str(data['fit_info'])), options,
                data['marker_fit_valid'] if 'marker_fit_valid' in data else None)
    except FrameCalibrationError:
        raise
    except (KeyError, ValueError) as exc:
        raise FrameCalibrationError('coordinate_chart_invalid', str(exc)) from exc


def _frame_from_provider(provider, systems, image, source, key, index, sizes, coefficients, stage):
    result = provider.last_frame_result
    session = provider.session
    contact_offset_mm = float(provider.contact_offset_mm)
    projected_markers = result.get('projected_marker_pixels')
    if projected_markers is None and len(session.xy) == len(result['tracking']['pixels']):
        projected_markers = project_marker_pixels(
            session.model.B @ coefficients, session.camera, session.distortion)
    marker_valid = result.get('marker_fit_valid', result['tracking']['valid'])
    return FrameCalibrationData(key, index, Path(source), image, result['inner_region'].mask,
        result['tracking'], session.xy.copy(), sizes,
        build_marker_image_mask(image, result['tracking']['pixels'], marker_valid, sizes,
                                fallback_pixels=projected_markers),
        coefficients.copy(), _frame_surface(session.model, coefficients, contact_offset_mm,
                                            provider.coordinate_chart.parameter_bounds), contact_offset_mm,
        CameraModel(session.camera, session.distortion, image.shape[:2]), provider.coordinate_chart,
        provider.coordinate_chart_file, systems, stage, dict(result['info']), dict(session.model.options),
        result.get('marker_fit_valid'))


def prepare_reference(config_path: str | Path, settings: CalibrationSettings) -> FrameCalibrationData:
    from reconstruction.get_surface import build_reconstruction_provider
    if settings.reference_image is None:
        raise ValueError('reference_image must name the fixed background for this batch')
    image = load_linear_image(settings.reference_image)
    provider = build_reconstruction_provider(config_path, contact_surface=True)
    _require_contact_offset(provider.contact_offset_mm, settings.contact_offset_mm, 'Reconstruction provider')
    try:
        systems = provider.reconstruct(image, load_material_coordinate_specs(config_path))
    except (ValueError, RuntimeError) as exc:
        result = provider.last_frame_result
        code = result['info']['status'] if result and result['info']['status'] in {'region_not_found', 'tracking_failed'} else 'geometry_rejected'
        if result and result.get('coefficients') is not None and result['info']['status'] != 'ambiguous':
            code = 'coordinate_chart_invalid'
        raise FrameCalibrationError(code, str(exc)) from exc
    provider.coordinate_chart_file = (settings.work_dir/'reference_coordinates.npz').resolve()
    save_arclength_chart(provider.coordinate_chart_file, provider.coordinate_chart)
    sizes = marker_reference_sizes(image, provider.last_frame_result['tracking']['pixels'])
    frame = _frame_from_provider(provider, systems, image, settings.reference_image, '__reference__', -1,
                                 sizes, provider.last_frame_result['coefficients'], 'final')
    _save_frame(settings.work_dir/'reference_surface.npz', frame)
    return frame


def prepare_image(config_path, settings: CalibrationSettings, reference: FrameCalibrationData, image_path) -> FrameCalibrationData:
    from reconstruction.get_surface import build_reconstruction_provider
    source = Path(image_path).resolve()
    try:
        image = load_linear_image(source)
    except (OSError, ValueError) as exc:
        raise FrameCalibrationError('tracking_failed', f'Cannot read {source}: {exc}') from exc
    _require_contact_offset(reference.contact_offset_mm, settings.contact_offset_mm, 'Reference cache')
    provider = build_reconstruction_provider(config_path, contact_surface=True)
    _require_contact_offset(provider.contact_offset_mm, settings.contact_offset_mm, 'Reconstruction provider')
    if (not np.array_equal(provider.session.xy, reference.template_xy_mm)
            or not np.array_equal(provider.session.camera, reference.camera.matrix)
            or not np.array_equal(provider.session.distortion, reference.camera.distortion)):
        raise FrameCalibrationError('coordinate_chart_invalid', 'Camera or physical template changed since reference preparation')
    provider.bind_coordinate_chart(reference.chart)
    provider.coordinate_chart_file = reference.chart_file
    if settings.single_frame_markers:
        tracking_bgr = linear_rgb_to_tracking_bgr8(image)
        try:
            _, region = find_tracking_region(tracking_bgr)
        except (ValueError, RuntimeError, cv2.error) as exc:
            raise FrameCalibrationError('region_not_found', str(exc)) from exc
        try:
            tracking = match_still_markers(
                image, reference.tracking['pixels'], provider.session.ids,
                tracking_bgr=tracking_bgr, template_xy=provider.session.xy,
                row_direction=provider.session.row_direction, region=region,
                reference_surface_mask=reference.surface_mask,
            )
        except (ValueError, RuntimeError, cv2.error) as exc:
            raise FrameCalibrationError('tracking_failed', str(exc)) from exc
        result = dict(tracking=tracking, inner_region=region)
        provider.last_frame_result = result
    else:
        seed = provider.track_frame(reference.linear_rgb)
        if seed['error'] or not np.allclose(seed['tracking']['pixels'], reference.tracking['pixels'], atol=1e-5):
            raise FrameCalibrationError('tracking_failed', 'Reference marker identity changed; rerun prepare')
        result = provider.track_frame(image)
        if result['error']:
            raise FrameCalibrationError(result['info']['status'], result['error'])
    try:
        systems = provider.fit_tracked_frame(load_material_coordinate_specs(config_path),
            result['inner_region'].mask, prior_coefficients=reference.coefficients)
    except (ValueError, RuntimeError) as exc:
        info = (provider.last_frame_result or {}).get('info', {})
        if info.get('status') == 'insufficient_observations':
            tracking = result['tracking']
            matched = int(tracking['valid'].sum())
            candidates = tracking.get('candidate_count')
            detail = f' {candidates} cross candidates detected.' if candidates is not None else ''
            needed = provider.session.model.minimum_observations
            raise FrameCalibrationError('tracking_failed', f'Matched {matched} marker IDs, need {needed}.{detail}') from exc
        raise FrameCalibrationError('geometry_rejected', str(exc)) from exc
    root = settings.image_root or source.parent
    key = Path(os.path.relpath(source, root)).as_posix()
    return _frame_from_provider(provider, systems, image, source, key, -1, reference.reference_marker_sizes,
                                 provider.last_frame_result['coefficients'], 'initial')


def _coordinate_metadata(frame, output_path):
    if frame.chart.domain_kind != DOMAIN_KIND:
        raise FrameCalibrationError('coordinate_chart_invalid', 'Black-frame domain required; rerun prepare')
    return dict(coordinate_kind=COORDINATE_KIND, coordinate_chart_id=frame.chart.chart_id,
                domain_kind=frame.chart.domain_kind,
                coordinate_chart_file=os.path.relpath(frame.chart_file, Path(output_path).resolve().parent),
                frame_convention=FRAME_CONVENTION, residual_domain='material_grid', color_space='linear_rgb',
                rgb_transfer_function=CAMERA_RGB_TRANSFER_FUNCTION,
                contact_offset_mm=frame.contact_offset_mm)


def _observed_frame_colors(frame):
    grid = frame.systems.observation
    source = frame.surface_mask & ~frame.marker_image_mask & np.all(frame.linear_rgb < 1, axis=-1)
    observed = sample_linear_rgb_to_surface(frame.linear_rgb, grid.uv, source)
    geometry_valid = grid.valid_mask.copy()
    return dict(observed_color_grid=observed.values.astype(np.float32),
                geometry_valid_mask=geometry_valid,
                photometric_valid_mask=geometry_valid & observed.valid)


def compute_frame_colors(final_frame, reference, settings):
    current, ref = final_frame.systems.observation, reference.systems.observation
    if (current.chart_id != ref.chart_id or current.coordinate_kind != COORDINATE_KIND
            or not np.array_equal(current.coordinates, ref.coordinates) or not np.allclose(current.st, ref.st, atol=1e-7, rtol=0)):
        raise FrameCalibrationError('coordinate_chart_invalid', 'Reference/current material identities differ')
    observed = _observed_frame_colors(final_frame)
    source_ref = reference.surface_mask & ~reference.marker_image_mask & np.all(reference.linear_rgb < 1, axis=-1)
    background = sample_linear_rgb_to_surface(reference.linear_rgb, ref.uv, source_ref)
    photo = observed['photometric_valid_mask'] & ref.valid_mask & background.valid
    delta, photo = signed_color_difference(observed['observed_color_grid'], background.values, photo)
    return dict(reference_color_grid=background.values.astype(np.float32),
                observed_color_grid=observed['observed_color_grid'], color_residual_grid=delta,
                rgb_residual_alignment=RAW_RESIDUAL_ALIGNMENT,
                geometry_valid_mask=observed['geometry_valid_mask'], photometric_valid_mask=photo)


def sphere_contact_for_annotation(frame, annotation, settings):
    """Construct the prescribed ball; center_px is the surface anchor projection."""
    if annotation.shape != 'sphere_contact' or annotation.indentation_depth_mm is None:
        raise FrameCalibrationError('annotation_missing',
            'Contact position and indentation depth are required; rerun annotate --edit')
    try:
        contact = SphereSurfaceContact(frame.surface, frame.camera, frame.systems.geometry).compute(
            annotation.center_px, annotation.indentation_depth_mm, settings.sphere_radius_mm, settings.side)
    except ValueError as exc:
        raise FrameCalibrationError('sphere_contact_failed', str(exc)) from exc
    return contact


def contact_core_depth_mm(depth_mm: float, radius_mm: float, core_fraction: float) -> float:
    """Return the sphere indentation depth whose intersection radius equals core_fraction * a_geom."""
    depth, radius, alpha = float(depth_mm), float(radius_mm), float(core_fraction)
    if (not np.isfinite([depth, radius, alpha]).all()
            or depth <= 0 or radius <= 0 or depth > radius or not 0 < alpha <= 1):
        raise ValueError('Require finite 0 < depth_mm <= radius_mm and 0 < core_fraction <= 1')
    a_core_sq = (alpha * alpha) * depth * (2.0 * radius - depth)
    return float(a_core_sq / (radius + math.sqrt(max(radius * radius - a_core_sq, 0.0))))


def contact_normalized_radius_grid(
    frame: FrameCalibrationData,
    center_parameters: np.ndarray,
    radius_mm: float,
    depth_mm: float,
) -> tuple[np.ndarray, float]:
    """Compute tangent-plane normalized contact radius u = r_perp / a_geom on the observation grid."""
    depth, radius = float(depth_mm), float(radius_mm)
    if not np.isfinite([depth, radius]).all() or depth <= 0 or radius <= 0 or depth > radius:
        raise ValueError('Require finite 0 < depth_mm <= radius_mm')
    ab = np.asarray(center_parameters, np.float64).reshape(1, 2)
    if not np.isfinite(ab).all():
        raise ValueError('center_parameters must be finite (a, b)')
    origin = np.asarray(frame.surface.evaluate(ab), np.float64)[0]
    da, db = frame.surface.first_derivatives(ab)
    cross = np.cross(np.asarray(da, np.float64)[0], np.asarray(db, np.float64)[0])
    norm = float(np.linalg.norm(cross))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError('Contact center surface normal is degenerate')
    n0 = cross / norm
    a_geom = math.sqrt(depth * (2.0 * radius - depth))
    delta = np.asarray(frame.systems.observation.xyz, np.float64) - origin
    proj = np.einsum('...i,i->...', delta, n0)
    perp_sq = np.maximum(np.sum(delta * delta, axis=-1) - proj * proj, 0.0)
    return (np.sqrt(perp_sq) / a_geom).astype(np.float32), float(a_geom)


def contact_core_boundary_px(
    frame: FrameCalibrationData,
    center_px,
    depth_mm: float,
    radius_mm: float,
    side: int,
    core_fraction: float,
    *,
    solver: SphereSurfaceContact | None = None,
) -> np.ndarray:
    """Project the inner elastic contact core boundary (core_fraction * a_geom) into image pixels."""
    h_core = contact_core_depth_mm(depth_mm, radius_mm, core_fraction)
    active_solver = solver if solver is not None else SphereSurfaceContact(
        frame.surface, frame.camera, frame.systems.geometry)
    return active_solver.compute(center_px, h_core, radius_mm, side).boundary_px


def _contact_annotation(annotation, contact):
    return replace(annotation, shape='sphere_contact', contour_px=contact.boundary_px.tolist())


def _refit_frame(prepared, reference, provider, *, stage='initial'):
    try:
        systems = provider.fit_tracked_frame(_specs(prepared), prepared.surface_mask,
                                             prior_coefficients=reference.coefficients)
    except (ValueError, RuntimeError) as exc:
        raise FrameCalibrationError('geometry_rejected', str(exc)) from exc
    result = provider.last_frame_result
    return replace(prepared, coefficients=result['coefficients'],
        surface=_frame_surface(provider.session.model, result['coefficients'], prepared.contact_offset_mm,
                               prepared.chart.parameter_bounds),
        systems=systems, geometry_stage=stage, fit_info=result['info'],
        marker_fit_valid=result['marker_fit_valid'])


def initial_calibration_surface(frame, reference):
    """Upgrade reference-only previews to an actual fit of the current observations."""
    if frame.geometry_stage == 'preview_reference':
        return _refit_frame(frame, reference, _provider_from_frame(frame))
    return frame


def make_sphere_labels(frame, annotation, sphere, settings, *, center_frame=None,
                       center_sigma_mm=None, geometry=None):
    if center_frame is None:
        contact = sphere_contact_for_annotation(frame, annotation, settings)
        center_frame, center_sigma_mm = contact.center_frame, contact.center_sigma_mm
        geometry = compute_surface_geometry(frame.systems.observation.xyz, frame.systems.observation.valid_mask)
    a, _, _, n0 = center_frame
    center_rays, center_ray_valid = unproject_rays(np.asarray(annotation.center_px)[None], frame.camera)
    _, candidates, root_valid = intersect_sphere_rays(np.zeros(3), center_rays, sphere)
    center_normals = -settings.side*sphere_normals(candidates[0], sphere)
    eligible = root_valid[0] & center_ray_valid[0] & ((center_normals @ n0) > .1)
    filtered = np.where(eligible[:, None], candidates[0], np.nan)
    try:
        root_sign = select_sphere_cap(filtered, a, n0, settings.side, center_sigma_mm)
    except ValueError as exc:
        raise FrameCalibrationError('sphere_branch_ambiguous', str(exc)) from exc
    root_index = 0 if root_sign == -1 else 1
    grid = frame.systems.observation
    rays, ray_valid = unproject_rays(grid.uv, frame.camera)
    _, points, roots_valid = intersect_sphere_rays(np.zeros(3), rays, sphere)
    normals = -settings.side*sphere_normals(points[..., root_index, :], sphere)
    slopes, finite = normals_to_local_slopes(normals, geometry['normal'], geometry['frame'])
    masks = region_masks(annotation, frame.linear_rgb.shape, outer_margin_px=0)
    contact = sample_mask_to_surface(masks['contact'], grid.uv)
    valid = (ray_valid & roots_valid[..., root_index] & finite & geometry['valid']
             & ((normals @ n0) > .1) & contact)
    return dict(slope_grid=slopes.astype(np.float32), normal_gt_grid=normals.astype(np.float32),
                sphere_label_valid=valid, contact_mask=contact,
                sphere_center_xyz=sphere.center, sphere_radius_mm=sphere.radius_mm,
                sphere_root_sign=root_sign, sphere_side=settings.sphere_side,
                boundary_model=settings.boundary_model)


def _finalize_contact_geometry(prepared, reference, annotation, settings):
    settings.require_sphere()
    if annotation is None or annotation.semantics != 'contact_boundary':
        raise FrameCalibrationError('annotation_missing', 'An explicit contact_boundary annotation is required')
    _require_contact_offset(prepared.contact_offset_mm, settings.contact_offset_mm, 'Prepared frame')
    _require_contact_offset(reference.contact_offset_mm, settings.contact_offset_mm, 'Reference frame')
    if prepared.chart.chart_id != reference.chart.chart_id or not np.array_equal(prepared.template_xy_mm, reference.template_xy_mm):
        raise FrameCalibrationError('coordinate_chart_invalid', 'Prepared/reference chart or template mismatch')
    if (not np.array_equal(prepared.camera.matrix, reference.camera.matrix)
            or not np.array_equal(prepared.camera.distortion, reference.camera.distortion)):
        raise FrameCalibrationError('coordinate_chart_invalid', 'Prepared/reference camera mismatch')
    # Markers are printed on the inextensible PVC backing layer, so local silicone
    # indentation keeps all valid PVC markers on the global isometric surface.
    prepared = initial_calibration_surface(prepared, reference)
    try:
        contact = sphere_contact_for_annotation(prepared, annotation, settings)
    except FrameCalibrationError:
        raise
    except ValueError as exc:
        raise FrameCalibrationError('sphere_contact_failed', str(exc)) from exc
    final = replace(prepared, geometry_stage='final')
    region = _contact_annotation(annotation, contact)
    masks = region_masks(region, final.linear_rgb.shape, outer_margin_px=0)
    return final, contact, region, masks


def _geometry_record(final, contact, annotation, colors, metrics):
    geometry = compute_surface_geometry(final.systems.observation.xyz, final.systems.observation.valid_mask)
    record = dict(frame=final, **colors, metrics=metrics,
                  contact_boundary_px=contact.boundary_px,
                  contact_center_parameters=contact.center_parameters,
                  indentation_depth_mm=annotation.indentation_depth_mm,
                  principal_curvatures_per_mm=geometry['principal_curvatures'].astype(np.float32),
                  curvature_grid_per_mm=_curvature_components(geometry),
                  curvature_valid_mask=geometry['valid'])
    return record, geometry


def _fit_metrics(frame):
    return dict(sample_count=0, reprojection_rms_px=frame.fit_info.get('reprojection_rms_px'),
                metric_max_error=frame.fit_info.get('metric_max_error'),
                marker_fit_count=int(frame.marker_fit_valid.sum()))


def _add_sphere_labels(record, contact, annotation, settings, geometry):
    final = record['frame']
    metrics = record['metrics']
    residual_mm = np.linalg.norm(contact.boundary_xyz-contact.sphere.center, axis=1)-contact.sphere.radius_mm
    metrics.update(boundary_valid_count=len(contact.boundary_px), boundary_max_missing=0,
                   sphere_boundary_rms=float(np.sqrt(np.mean(residual_mm**2)) / contact.center_sigma_mm),
                   indentation_depth_mm=annotation.indentation_depth_mm)
    labels = make_sphere_labels(final, annotation, contact.sphere, settings,
                                center_frame=contact.center_frame,
                                center_sigma_mm=contact.center_sigma_mm, geometry=geometry)
    valid = (record['geometry_valid_mask'] & record['photometric_valid_mask']
             & labels['contact_mask'] & labels['sphere_label_valid'])
    metrics['sample_count'] = int(valid.sum())
    record.update(**labels, sample_valid_mask=valid,
                  reference_normals=geometry['normal'].astype(np.float32),
                  tangent_frames=geometry['frame'].astype(np.float32))
    if not valid.any():
        raise FrameCalibrationError('no_valid_samples', 'No paired colors and sphere slopes')


def _raise_preview_errors(record, errors):
    if errors:
        error = errors[0]
        error.preview = dict(record, preview_errors=[str(item) for item in errors])
        error.display_message = '\n'.join(str(item) for item in errors)
        raise error


def finalize_image(prepared: FrameCalibrationData, reference: FrameCalibrationData, annotation,
                   settings: CalibrationSettings, *, diagnostic_preview=False) -> dict:
    """Return accepted calibration; optional diagnostics are attached to raised errors only."""
    final, contact, annotation, masks = _finalize_contact_geometry(prepared, reference, annotation, settings)
    colors = compute_frame_colors(final, reference, settings)
    margin = settings.background_contact_exclusion_margin_px
    background_exclusion = dilate_contact_mask(masks['contact'], margin)
    outside = sample_mask_to_surface(~background_exclusion, final.systems.observation.uv)
    background_valid = colors['photometric_valid_mask'] & outside
    denominator = np.count_nonzero(colors['photometric_valid_mask'])
    fraction = float(background_valid.sum()/max(denominator, 1))
    # Preserve the existing frame acceptance criterion on unaligned color differences.
    raw_background = (colors['observed_color_grid'][background_valid]
                      - colors['reference_color_grid'][background_valid])
    median = (float(np.median(np.max(np.abs(raw_background), axis=-1)))
              if background_valid.any() else None)
    metrics = dict(background_fraction=fraction, background_median_max_abs=median,
                   background_contact_exclusion_margin_px=margin, **_fit_metrics(final))
    record, geometry = _geometry_record(final, contact, annotation, colors, metrics)
    record['reference_image'] = str(reference.source_image)
    errors = []
    if median is None or fraction < settings.background_min_fraction or median > settings.background_max_abs:
        error = FrameCalibrationError('background_mismatch',
            f'fraction={fraction:.5g} (min={settings.background_min_fraction:.5g}), '
            f'median={median} (max={settings.background_max_abs:.5g})',
            dict(background_fraction=fraction, background_median_max_abs=median))
        if not diagnostic_preview:
            raise error
        errors.append(error)
    try:
        _add_sphere_labels(record, contact, annotation, settings, geometry)
    except FrameCalibrationError as error:
        if not diagnostic_preview:
            raise
        errors.append(error)
    _raise_preview_errors(record, errors)
    return record


def finalize_observed_image(prepared: FrameCalibrationData, anchor: FrameCalibrationData, annotation,
                            settings: CalibrationSettings, *, diagnostic_preview=False) -> dict:
    """Fit the prescribed contact and sample current linear RGB on its material grid.

    The anchor supplies the surface-fit prior and chart identity. Photometric
    validity uses current-frame surface, marker and saturation masks. Returned
    sphere normals, slopes, curvature and masks have observation-grid shape.
    """
    final, contact, annotation, _ = _finalize_contact_geometry(prepared, anchor, annotation, settings)
    colors = _observed_frame_colors(final)
    record, geometry = _geometry_record(final, contact, annotation, colors, _fit_metrics(final))
    try:
        _add_sphere_labels(record, contact, annotation, settings, geometry)
    except FrameCalibrationError as error:
        if not diagnostic_preview:
            raise
        _raise_preview_errors(record, [error])
    return record


def _write_final_record(record, reference, settings):
    frame = record['frame']
    if frame.geometry_stage != 'final' or record.get('preview_errors'):
        raise FrameCalibrationError('geometry_rejected', 'Rejected previews cannot supply training samples')
    stem = f'{frame.image_index:06d}'
    _save_frame(settings.work_dir/'overall'/f'{stem}.npz', frame)
    grid = frame.systems.observation
    path = settings.work_dir/'frames'/f'{stem}.npz'
    values = {key: value for key, value in record.items() if key not in {'frame', 'metrics'}}
    values.update(format_version=1, xyz=grid.xyz, uv=grid.uv, st=grid.st.astype(np.float32),
                  material_coordinates=grid.coordinates, geometry_stage='final',
                  image_key=frame.image_key, image_index=frame.image_index,
                  reference_image=str(reference.source_image), fit_info=json.dumps(record['metrics']),
                  **_coordinate_metadata(frame, path))
    _save_npz(path, **values)


def _reference_sampling_grid_values(settings, metadata, *, output_dir=None):
    reference = load_frame_calibration_data(settings.work_dir/'reference_surface.npz', settings)
    expected = dict(coordinate_kind=COORDINATE_KIND, coordinate_chart_id=reference.chart.chart_id,
                    domain_kind=DOMAIN_KIND,
                    frame_convention=FRAME_CONVENTION, residual_domain='material_grid', color_space='linear_rgb',
                    contact_offset_mm=settings.contact_offset_mm)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f'LUT/reference {key} mismatch; regenerate samples from this reference')
    if Path(metadata['reference_image']).resolve() != reference.source_image.resolve():
        raise ValueError('LUT/reference image mismatch; regenerate samples from this reference')
    shape = reference.systems.observation.xyz.shape[:2]
    values = build_material_sampling_grid(reference.surface, reference.chart, shape,
                                          reference.template_xy_mm, reference.camera)
    chart_directory = settings.work_dir if output_dir is None else Path(output_dir)
    chart_path = reference.chart_file if output_dir is None else chart_directory/'reference_coordinates.npz'
    values.update(reference_image=np.asarray(str(reference.source_image)),
                  coordinate_chart_file=np.asarray(os.path.relpath(chart_path, chart_directory)),
                  contact_offset_mm=np.asarray(settings.contact_offset_mm, np.float64))
    return values


def load_manifest(settings):
    return json.loads((settings.work_dir/'manifest.json').read_text(encoding='utf-8'))


def _write_report(settings, reports):
    path = settings.work_dir/'verification'/'report.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ['image_key', 'stage', 'status', 'reason', 'message', 'sample_count', 'marker_fit_count',
               'reprojection_rms_px', 'metric_max_error', 'background_contact_exclusion_margin_px',
               'background_fraction', 'background_median_max_abs',
               'boundary_valid_count', 'boundary_max_missing', 'sphere_boundary_rms', 'indentation_depth_mm']
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(reports)
    temporary.replace(path)


def run_prepare(config_path, settings):
    work_dir = settings.work_dir.resolve()
    output_files = {settings.input_file.resolve(), settings.output.resolve(),
                    settings.output.with_name(settings.output.stem+'_train.npz').resolve()}
    paths = {Path(path).resolve() for pattern in settings.images
             for path in glob.iglob(pattern, recursive=True) if Path(path).is_file()}
    # Exclude calibration outputs even when an image pattern matches them.
    lut_dir = settings.lut_dir.resolve() if settings.lut_dir is not None else None
    paths = sorted(str(path) for path in paths if not path.is_relative_to(work_dir)
                   and (lut_dir is None or not path.is_relative_to(lut_dir)) and path not in output_files)
    if not paths:
        raise ValueError('No calibration images matched images/--images')
    root = Path(os.path.commonpath([str(Path(path).parent) for path in paths]))
    settings = replace(settings, image_root=root)
    reference = prepare_reference(config_path, settings)
    manifest = dict(version=1, image_root=str(root), reference_image=str(reference.source_image),
                    coordinate_chart_id=reference.chart.chart_id, images=[])
    if settings.single_frame_markers:
        manifest['marker_matching'] = 'single_frame'
    reports = []
    for index, source in enumerate(paths):
        key = Path(os.path.relpath(source, root)).as_posix()
        row = dict(index=index, key=key, source_image=source, reference_image=str(reference.source_image))
        try:
            frame = prepare_image(config_path, settings, reference, source)
            frame.image_index = index
            _save_frame(settings.work_dir/'prepared'/f'{index:06d}.npz', frame)
            row.update(status='prepared', reason='')
        except FrameCalibrationError as exc:
            row.update(status='skip', reason=exc.code, message=str(exc))
        manifest['images'].append(row)
        reports.append(dict(image_key=key, stage='prepare', **{k: v for k, v in row.items() if k not in {'index', 'key'}}))
        outcome = ' | '.join(row[field] for field in ('status', 'message') if row.get(field))
        print(f'prepare {index+1}/{len(paths)} {key}: {outcome}', flush=True)
    _save_json(settings.work_dir/'manifest.json', manifest)
    _write_report(settings, reports)
    return manifest
