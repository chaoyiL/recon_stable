"""Score current-frame sphere cores using only a blind fitted sphere center.

All XYZ positions and radii are camera-frame millimetres. Grid indices and
masks describe the current observation grid; the underlying surface is the
same continuous contact-offset surface used for precise annotation.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Mapping

import numpy as np

from calibrate.utils.norm_pipeline import _frame_surface, contact_normalized_radius_grid
from reconstruction.surface_reconstruction.surface import SurfaceModel
from utils.surface_projection import CameraModel, project_points
from utils.surface_sampling import sample_mask_to_surface
from .geometry import _closest_point


def pack_blind_core_inputs(frame, result) -> dict[str, np.ndarray]:
    """Pack the current surface and reconstruction for a later blind score.

    Surface coefficients and native template coordinates reproduce the bicubic
    marker patch, its tangent extension, and contact offset. The visible image
    mask identifies the actual material domain, which can be nonrectangular.
    Reconstruction and baseline grids must share the observation-grid indices.
    Values are numerical arrays suitable for an NPZ with ``allow_pickle=False``.
    """
    grid = frame.systems.observation
    return {
        'blind_template_xy_mm': np.asarray(frame.template_xy_mm, np.float64),
        'blind_surface_coefficients': np.asarray(frame.coefficients, np.float64),
        'blind_surface_bounds': np.asarray(frame.surface.parameter_bounds, np.float64),
        'blind_contact_offset_mm': np.asarray(frame.contact_offset_mm, np.float64),
        'blind_camera_matrix': np.asarray(frame.camera.matrix, np.float64),
        'blind_camera_distortion': np.asarray(frame.camera.distortion, np.float64),
        'blind_surface_mask': np.asarray(frame.surface_mask, bool),
        'blind_surface_xyz': np.asarray(grid.xyz),
        'blind_surface_parameters': np.asarray(grid.coordinates, np.float64),
        'blind_surface_valid': np.asarray(grid.valid_mask, bool),
        'blind_reconstruction_xyz': np.asarray(result.xyz_out),
        'blind_reconstruction_valid': np.asarray(result.valid_mask, bool),
        'blind_photometric_valid': np.asarray(result.photometric_valid_mask, bool),
    }


def _restore_frame(arrays: Mapping[str, np.ndarray]):
    """Rehydrate exactly the geometry needed by the shared projection code."""
    image_mask = np.asarray(arrays['blind_surface_mask'], bool)
    if image_mask.ndim != 2 or min(image_mask.shape) < 2:
        raise ValueError('胶面可见掩码必须是至少 2x2 的图像')
    camera = CameraModel(arrays['blind_camera_matrix'], arrays['blind_camera_distortion'], image_mask.shape)
    model = SurfaceModel(arrays['blind_template_xy_mm'], camera.matrix, camera.distortion)
    surface = _frame_surface(model, arrays['blind_surface_coefficients'],
                             float(arrays['blind_contact_offset_mm']), arrays['blind_surface_bounds'])
    xyz = np.asarray(arrays['blind_surface_xyz'])
    coordinates = np.asarray(arrays['blind_surface_parameters'], np.float64)
    valid = np.asarray(arrays['blind_surface_valid'], bool)
    if (xyz.ndim != 3 or xyz.shape[-1] != 3 or coordinates.shape != (*xyz.shape[:2], 2)
            or valid.shape != xyz.shape[:2]):
        raise ValueError('整体曲面坐标和有效掩码尺寸不一致')
    valid = valid & np.isfinite(xyz).all(axis=-1) & np.isfinite(coordinates).all(axis=-1)
    grid = SimpleNamespace(xyz=xyz, coordinates=coordinates, valid_mask=valid)
    return SimpleNamespace(surface=surface, camera=camera, surface_mask=image_mask,
                           systems=SimpleNamespace(observation=grid))


def score_blind_core(
    arrays: Mapping[str, np.ndarray],
    center_xyz_mm: np.ndarray,
    radius_mm: float,
    core_fraction: float,
) -> tuple[dict, np.ndarray]:
    """Score all valid reconstructed points in the blind sphere's geometric core.

    The center is the final fitted camera-frame sphere center, independent of
    any reference label or tracker point selection. The baseline surface grid
    determines the sphere-interior and tangent-plane core masks; reconstructed
    XYZ supplies radial residuals. The core is intersected with both geometry
    and photometric validity. A partial core at the domain edge is scored when
    its nearest surface point is visible and usable points remain.

    Return metrics and selected (row, column) indices as an int32 Nx2 array.
    ``status`` is ``ok``, ``out_of_domain``, ``no_contact``,
    ``no_valid_points`` or ``geometry_failed``. Failed scores carry null RMSE
    and zero selected points, without changing the caller's fitted center.
    """
    center = np.asarray(center_xyz_mm, np.float64)
    radius, fraction = float(radius_mm), float(core_fraction)
    if (center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius)
            or radius <= 0 or not np.isfinite(fraction) or not 0 < fraction <= 1):
        raise ValueError('球心须为有限的相机坐标，半径须为正数，核心比例须在 (0, 1]')
    frame = _restore_frame(arrays)
    grid = frame.systems.observation
    reconstruction = np.asarray(arrays['blind_reconstruction_xyz'], np.float64)
    reconstruction_valid = np.asarray(arrays['blind_reconstruction_valid'], bool)
    photo_valid = np.asarray(arrays['blind_photometric_valid'], bool)
    if (reconstruction.shape != grid.xyz.shape or reconstruction_valid.shape != grid.valid_mask.shape
            or photo_valid.shape != grid.valid_mask.shape):
        raise ValueError('重建点和有效掩码必须与整体曲面网格对应')

    row = dict(status='geometry_failed', error=None, radial_rmse_mm=None,
               evaluation_point_count=0, a_geom_mm=None, core_radius_mm=None,
               nearest_surface_point_xyz_mm=None, nearest_surface_normal=None,
               contact_center_parameters=None, center_surface_distance_mm=None,
               core_normalization_depth_mm=None)
    empty = np.empty((0, 2), np.int32)
    try:
        parameters, anchor, normal, at_boundary = _closest_point(frame, center)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        row['error'] = str(exc)
        return row, empty

    distance = float(np.linalg.norm(center - anchor))
    row.update(nearest_surface_point_xyz_mm=anchor.tolist(), nearest_surface_normal=normal.tolist(),
               contact_center_parameters=parameters.tolist(), center_surface_distance_mm=distance)
    pixel, projected = project_points(anchor[None], frame.camera)
    visible = projected[0] and sample_mask_to_surface(frame.surface_mask, pixel)[0]
    if at_boundary or not visible:
        row['status'] = 'out_of_domain'
        return row, empty
    if distance >= radius:
        row['status'] = 'no_contact'
        return row, empty

    # The actual center can cross the tangent plane for a deep indentation.
    # The geometric intersection radius depends on the absolute distance.
    depth = radius - abs(float(np.dot(center - anchor, normal)))
    u_grid, a_geom = contact_normalized_radius_grid(frame, parameters, radius, depth)
    row.update(a_geom_mm=a_geom, core_radius_mm=fraction * a_geom,
               core_normalization_depth_mm=depth)
    baseline = np.asarray(grid.xyz, np.float64)
    mask = (grid.valid_mask & reconstruction_valid & photo_valid
            & np.isfinite(reconstruction).all(axis=-1)
            & (np.linalg.norm(baseline - center, axis=-1) < radius))
    # The existing annotation treats fraction 1 as the entire sphere contact.
    if fraction < 1:
        mask &= np.isfinite(u_grid) & (u_grid <= fraction)
    selected = np.argwhere(mask).astype(np.int32)
    if not len(selected):
        row['status'] = 'no_valid_points'
        return row, selected
    residual = np.linalg.norm(reconstruction[mask] - center, axis=1) - radius
    row.update(status='ok', evaluation_point_count=len(selected),
               radial_rmse_mm=float(np.sqrt(np.mean(residual * residual))))
    return row, selected
