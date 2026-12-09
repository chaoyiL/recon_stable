"""Marker-surface geometry and fixed, measured sphere labels for each image."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from scipy.optimize import least_squares

from calibrate.utils.norm_pipeline import (
    FrameCalibrationData,
    _frame_from_provider,
    _observed_frame_colors,
    load_frame_calibration_data,
    parse_settings,
    prepare_image,
    prepare_reference,
    resolve_background_exclusion_margin_px,
)
from utils.sphere_contact import SphereSurfaceContact
from utils.sphere_geometry import (
    Sphere,
    intersect_sphere_rays,
    select_sphere_cap,
    sphere_normals,
    sphere_projection_distance_px,
    sphere_silhouette_uv,
)
from utils.surface_geometry import compute_surface_geometry, normals_to_local_slopes
from utils.surface_projection import project_points, unproject_rays
from utils.surface_sampling import sample_mask_to_surface


# This is the normal-facing criterion used by the existing sphere labels and
# normals_to_local_slopes; it excludes numerically unstable grazing slopes.
_MINIMUM_NORMAL_DOT = 0.1


def _closest_point(frame: FrameCalibrationData, center: np.ndarray):
    """Find the closest point on the fixed current-frame contact surface."""
    grid = frame.systems.observation
    visible = grid.valid_mask & np.isfinite(grid.xyz).all(axis=-1)
    if not visible.any():
        raise ValueError('整体曲面没有可见的材料网格')
    xyz = np.asarray(grid.xyz[visible], np.float64)
    parameters = grid.coordinates[visible]
    seed = parameters[np.argmin(np.sum((xyz - center) ** 2, axis=-1))]
    bounds = np.asarray(frame.surface.parameter_bounds, np.float64)
    lower, upper = bounds[[0, 2]], bounds[[1, 3]]

    def residual(ab):
        return frame.surface.evaluate(ab[None])[0] - center

    def jacobian(ab):
        da, db = frame.surface.first_derivatives(ab[None])
        return np.stack((da[0], db[0]), axis=-1)

    # The tolerance matches the existing sphere/surface intersection refinement.
    fit = least_squares(residual, seed, jac=jacobian, bounds=(lower, upper),
                        ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError('球心到整体曲面的最近点求解失败')
    point = frame.surface.evaluate(fit.x[None])[0]
    derivative = jacobian(fit.x)
    normal = np.cross(derivative[:, 0], derivative[:, 1])
    norm = np.linalg.norm(normal)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('球心最近点处的整体曲面法向无效')
    return fit.x, point, normal / norm, bool(np.any(fit.active_mask))


def _fixed_boundary(frame: FrameCalibrationData, sphere: Sphere, contact):
    """Refine a validated intersection contour against the measured center.

    SphereSurfaceContact checks visibility and the topology of a nearby sphere
    constructed from the anchor. Its ordered directions seed this solve; all
    final roots use the unmodified measurement-frame sphere in camera mm.
    """
    surface = frame.surface
    origin = np.asarray(contact.center_parameters, np.float64)
    direction = np.asarray(contact.boundary_parameters, np.float64) - origin
    bounds = np.asarray(surface.parameter_bounds, np.float64)
    lower, upper = bounds[[0, 2]], bounds[[1, 3]]
    with np.errstate(divide='ignore', invalid='ignore'):
        limits = np.where(direction > 0, (upper - origin) / direction,
                          np.where(direction < 0, (lower - origin) / direction, np.inf))
    right = np.min(limits, axis=1)
    if not np.isfinite(right).all() or np.any(right <= 0):
        raise ValueError('球面交线的曲面参数方向无效')

    def evaluate(distance):
        ab = np.clip(origin + distance[:, None] * direction, lower, upper)
        xyz = np.asarray(surface.evaluate(ab), np.float64)
        return ab, xyz, np.sum((xyz - sphere.center) ** 2, axis=-1) - sphere.radius_mm ** 2

    left = np.zeros_like(right)
    _, _, start = evaluate(left)
    _, _, end = evaluate(right)
    if np.any(start >= 0) or np.any(end < 0):
        raise ValueError('固定球心的交线被材料域边界截断')
    # Bisection reaches the resolution of the float64 parameter mantissa.
    for _ in range(np.finfo(np.float64).nmant + 1):
        middle = (left + right) / 2
        _, _, value = evaluate(middle)
        inside = value < 0
        left = np.where(inside, middle, left)
        right = np.where(inside, right, middle)
    ab, xyz, _ = evaluate((left + right) / 2)
    uv, visible = project_points(xyz, frame.camera)
    if not (visible & sample_mask_to_surface(frame.surface_mask, uv)).all():
        raise ValueError('固定球心的交线超出可见胶面')
    return ab, xyz, uv


def _exclusion_mask(frame: FrameCalibrationData, sphere: Sphere, margin_px: int) -> np.ndarray:
    try:
        distance = sphere_projection_distance_px(sphere, frame.camera)
    except ValueError:
        if sphere.center[2] <= sphere.radius_mm:
            raise
        # A silhouette just outside the image can still be within the margin.
        # Rasterize in a padded image before measuring the Euclidean distance.
        height, width = frame.camera.image_shape
        footprint = np.zeros((height + 2 * margin_px, width + 2 * margin_px), np.uint8)
        outline = sphere_silhouette_uv(sphere.center, sphere.radius_mm, frame.camera)
        shifted = np.rint(outline + margin_px).astype(np.int32)
        cv2.fillPoly(footprint, [shifted], 1)
        if not footprint.any():
            return np.zeros((height, width), dtype=bool)
        distance = cv2.distanceTransform(1 - footprint, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return distance[margin_px:margin_px + height, margin_px:margin_px + width] <= margin_px
    return distance <= margin_px


def _sphere_geometry(frame: FrameCalibrationData, sphere: Sphere, side: int) -> dict:
    """Generate surface-grid labels and a visible contour for a fixed sphere."""
    grid = frame.systems.observation
    shape = grid.valid_mask.shape
    geometry = compute_surface_geometry(grid.xyz, grid.valid_mask)
    parameters, anchor, normal, at_boundary = _closest_point(frame, sphere.center)
    distance = float(np.linalg.norm(sphere.center - anchor))
    signed_distance = float(side * np.dot(sphere.center - anchor, normal))
    contact_mask = grid.valid_mask & (np.linalg.norm(grid.xyz - sphere.center, axis=-1) < sphere.radius_mm)
    tensor = geometry['curvature_tensor']
    record = dict(
        sphere_center_xyz=sphere.center.copy(), sphere_radius_mm=sphere.radius_mm,
        sphere_side='positive_normal' if side == 1 else 'negative_normal',
        contact_center_parameters=parameters,
        nearest_surface_point_xyz=anchor,
        nearest_surface_normal=normal,
        center_surface_distance_mm=distance,
        center_signed_distance_mm=signed_distance,
        closest_point_on_domain_boundary=at_boundary,
        contact_mask=contact_mask,
        contact_outline=np.empty((0, 2), np.float64),
        contact_boundary_xyz=np.empty((0, 3), np.float64),
        contact_boundary_parameters=np.empty((0, 2), np.float64),
        indentation_depth_mm=None,
        core_normalization_depth_mm=None,
        sphere_root_sign=None,
        sphere_points_grid=np.zeros((*shape, 3), np.float32),
        normal_gt_grid=np.zeros((*shape, 3), np.float32),
        slope_grid=np.zeros((*shape, 2), np.float32),
        sphere_label_valid=np.zeros(shape, bool),
        reference_normals=geometry['normal'].astype(np.float32),
        tangent_frames=geometry['frame'].astype(np.float32),
        curvature_grid_per_mm=np.stack((tensor[..., 0, 0], tensor[..., 0, 1], tensor[..., 1, 1]),
                                       axis=-1).astype(np.float32),
        curvature_valid_mask=geometry['valid'],
        principal_curvatures_per_mm=geometry['principal_curvatures'].astype(np.float32),
    )
    if distance >= sphere.radius_mm:
        record['contact_status'] = 'no_contact'
        return record
    if at_boundary:
        raise ValueError('球体与材料域边缘相交，接触范围被截断')

    depth = sphere.radius_mm - signed_distance
    # The intersection only depends on the center's distance from the local
    # tangent plane. Its side may differ from the physical contacting side
    # when the measured ball is pressed beyond its equator.
    core_depth = sphere.radius_mm - abs(signed_distance)
    center_side = side if signed_distance >= 0 else -side
    pixel, visible = project_points(anchor[None], frame.camera)
    if not visible[0] or not sample_mask_to_surface(frame.surface_mask, pixel)[0]:
        raise ValueError('球心最近点超出可见胶面')
    solver = SphereSurfaceContact(frame.surface, frame.camera, frame.systems.geometry)
    contact = solver.compute(pixel[0], core_depth, sphere.radius_mm, center_side)
    # The helper's inverse-projection uncertainty gives the scale at which its
    # auxiliary anchor can be identified. The final sphere remains measured.
    if np.linalg.norm(contact.sphere.center - sphere.center) > contact.center_sigma_mm:
        raise ValueError('整体曲面最近点与可见投影的球心几何不一致')
    boundary_ab, boundary_xyz, boundary_uv = _fixed_boundary(frame, sphere, contact)

    center_ray, center_valid = unproject_rays(pixel, frame.camera)
    _, candidates, root_valid = intersect_sphere_rays(np.zeros(3), center_ray, sphere)
    candidate_normals = -side * sphere_normals(candidates[0], sphere)
    eligible = (root_valid[0] & center_valid[0]
                & ((candidate_normals @ normal) > _MINIMUM_NORMAL_DOT))
    filtered = np.where(eligible[:, None], candidates[0], np.nan)
    sign = select_sphere_cap(filtered, anchor, normal, side, contact.center_sigma_mm)
    root_index = 0 if sign == -1 else 1
    rays, ray_valid = unproject_rays(grid.uv, frame.camera)
    _, candidates, root_valid = intersect_sphere_rays(np.zeros(3), rays, sphere)
    points = candidates[..., root_index, :]
    normals = -side * sphere_normals(points, sphere)
    slopes, slope_valid = normals_to_local_slopes(normals, geometry['normal'], geometry['frame'])
    label_valid = (contact_mask & geometry['valid'] & ray_valid & root_valid[..., root_index]
                   & slope_valid & ((normals @ normal) > _MINIMUM_NORMAL_DOT))
    record.update(
        contact_status='contact', indentation_depth_mm=float(depth),
        core_normalization_depth_mm=float(core_depth),
        contact_outline=boundary_uv, contact_boundary_xyz=boundary_xyz,
        contact_boundary_parameters=boundary_ab, sphere_root_sign=sign,
        sphere_points_grid=np.where(label_valid[..., None], points, 0).astype(np.float32),
        normal_gt_grid=np.where(label_valid[..., None], normals, 0).astype(np.float32),
        slope_grid=slopes.astype(np.float32), sphere_label_valid=label_valid,
        center_projection_sigma_mm=float(contact.center_sigma_mm),
    )
    return record


class PreciseGeometryBuilder:
    """Prepare paired-model records from camera-frame sphere centers.

    ``reference_path`` is the fixed linear-RGB image for this batch. The first
    instance writes a frozen chart and reference to ``work_dir``. To reuse that
    chart in another process, pass the serialized ``reference_surface.npz`` as
    ``anchor_path``. The caller supplies centers already synchronized with the
    image, in camera coordinates and millimetres. A builder serializes calls to
    ``build`` because its shared material chart has mutable interpolation caches.
    """

    def __init__(self, config_path: str | Path, reference_path: str | Path,
                 work_dir: str | Path, *, radius_mm: float = 3.0,
                 anchor_path: str | Path | None = None):
        self.config_path = Path(config_path).expanduser().resolve()
        reference = Path(reference_path).expanduser().resolve()
        work = Path(work_dir).expanduser().resolve()
        radius = float(radius_mm)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('球半径必须是有限正数，单位 mm')
        self.settings = replace(parse_settings(self.config_path), work_dir=work,
                                reference_image=reference, sphere_radius_mm=radius,
                                single_frame_markers=True, method='mlp8')
        self.settings.require_sphere()
        work.mkdir(parents=True, exist_ok=True)
        if anchor_path is None:
            self.anchor_path = work / 'reference_surface.npz'
            if self.anchor_path.exists() or (work / 'reference_coordinates.npz').exists():
                raise FileExistsError('参考曲面或材料坐标已存在，请通过 anchor_path 显式复用')
            self.anchor = prepare_reference(self.config_path, self.settings)
        else:
            self.anchor_path = Path(anchor_path).expanduser().resolve()
            self.anchor = load_frame_calibration_data(self.anchor_path, self.settings)
            if self.anchor.source_image.resolve() != reference:
                raise ValueError('序列化参考曲面使用了不同的参考图')
        self._lock = Lock()

    def build(self, key: str, center_camera_mm: np.ndarray, image_path: str | Path) -> dict:
        """Return one reusable frame record; ``contact_status`` may be no_contact.

        ``key`` identifies the image in training and reports; ``image_path``
        names its linear-RGB input. All grid masks and labels describe the same
        observation grid. ``contact_exclusion_image_mask`` is an image-space
        sphere silhouette dilated by the configured Euclidean margin.
        """
        if not isinstance(key, str) or not key:
            raise ValueError('图像 key 必须是非空字符串')
        sphere = Sphere(center_camera_mm, self.settings.sphere_radius_mm)
        with self._lock:
            frame = prepare_image(self.config_path, self.settings, self.anchor, image_path)
            frame = replace(frame, image_key=key, geometry_stage='final')
            colors = _observed_frame_colors(frame)
            record = _sphere_geometry(frame, sphere, self.settings.side)
            record.update(frame=frame, **colors)
            record['sample_valid_mask'] = record['sphere_label_valid'] & colors['photometric_valid_mask']
            margin_px = resolve_background_exclusion_margin_px(
                self.settings, record['indentation_depth_mm'],
                contact_status=record['contact_status'],
                center_signed_distance_mm=record['center_signed_distance_mm'],
            )
            record['background_exclusion_margin_px'] = margin_px
            if margin_px is None:
                record['contact_exclusion_image_mask'] = np.zeros(frame.camera.image_shape, dtype=bool)
            else:
                record['contact_exclusion_image_mask'] = _exclusion_mask(frame, sphere, margin_px)
            record['metrics'] = dict(
                sample_count=int(record['sample_valid_mask'].sum()),
                contact_grid_count=int(record['contact_mask'].sum()),
                matched_markers=int(frame.tracking['valid'].sum()),
                reprojection_rms_px=frame.fit_info.get('reprojection_rms_px'),
                marker_fit_count=int(frame.marker_fit_valid.sum()) if frame.marker_fit_valid is not None
                    else int(frame.tracking['valid'].sum()),
            )
            return record

    def pure_bend_sequence(self) -> 'PureBendSequence':
        """Start chronological marker tracking for a verified no-contact video."""
        return PureBendSequence(self)


class PureBendSequence:
    """Track every video frame and sample selected frames on the target chart."""

    def __init__(self, builder: PreciseGeometryBuilder):
        from reconstruction.get_surface import build_reconstruction_provider
        from utils.reconstruction_interface import load_material_coordinate_specs

        self.builder = builder
        self.provider = build_reconstruction_provider(builder.config_path, contact_surface=True)
        self.provider.bind_coordinate_chart(builder.anchor.chart)
        self.provider.coordinate_chart_file = builder.anchor.chart_file
        self.specs = load_material_coordinate_specs(builder.config_path)
        self.segment = None

    def _initialize(self, image: np.ndarray) -> dict:
        from reconstruction.surface_reconstruction.markers import find_tracking_region
        from reconstruction.surface_reconstruction.tracking import MarkerTracker, TrackingSeed, match_still_markers
        from utils.image_io import linear_rgb_to_tracking_bgr8

        anchor, session = self.builder.anchor, self.provider.session
        bgr = linear_rgb_to_tracking_bgr8(image)
        gray, region = find_tracking_region(bgr)
        tracking = match_still_markers(
            image, anchor.tracking['pixels'], session.ids, tracking_bgr=bgr, template_xy=session.xy,
            row_direction=session.row_direction, region=region, reference_surface_mask=anchor.surface_mask,
        )
        result = session.fit_observations(tracking, prior_coefficients=anchor.coefficients)
        if result['error'] or result['coefficients'] is None or result['info']['status'] == 'ambiguous':
            raise ValueError(f'纯弯曲首帧 marker 身份或曲面拟合失败：{result["error"]}')
        valid = np.asarray(result['marker_fit_valid'], bool)
        pixels = np.where(valid[:, None], tracking['pixels'], result['projected_marker_pixels'])
        session.tracker = MarkerTracker(TrackingSeed(session.ids.copy(), pixels, gray))
        session.tracker.valid = valid.copy()
        session.segment += 1
        self.segment = session.segment
        result.update(inner_region=region, segment=self.segment)
        return result

    def advance(self, key: str, image_path: str | Path, *, selected: bool) -> dict | None:
        """Advance even over unselected images, retaining marker identities in time."""
        from utils.image_io import load_linear_image

        image_path = Path(image_path).resolve()
        image = load_linear_image(image_path)
        result = (self._initialize(image) if self.segment is None else self.provider.session.process(image))
        self.provider.last_frame_result = result
        if result['error'] or result['coefficients'] is None or result['info']['status'] == 'ambiguous':
            raise ValueError(f'{key}: 纯弯曲 marker 跟踪失败：{result["error"]}')
        if result['segment'] != self.segment:
            raise ValueError(f'{key}: marker 跟踪中断后身份发生变化')
        if not selected:
            return None
        systems = self.provider.sample_coefficients(result['coefficients'], self.specs)
        frame = _frame_from_provider(
            self.provider, systems, image, image_path, key, -1,
            self.builder.anchor.reference_marker_sizes, result['coefficients'], 'final',
        )
        return dict(frame=frame, sample_kind='pure_bend', declared_contact='pure_bend',
                    include_for_lut=False, **_observed_frame_colors(frame))
