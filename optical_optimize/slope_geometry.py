"""Freeze no-contact material geometry and place a nominal perimeter LED strip."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from calibrate.utils.norm_pipeline import load_frame_calibration_data, parse_settings, prepare_reference
from hardware.led_protocol import LedLayout
from utils.image_io import load_linear_image
from utils.surface_geometry import compute_surface_geometry
from utils.surface_sampling import sample_mask_to_surface


@dataclass(frozen=True)
class SurfaceSamples:
    """Flattened material points and tangent bases in camera coordinates."""

    xyz_mm: np.ndarray
    normals: np.ndarray
    tangent_frames: np.ndarray
    areas_mm2: np.ndarray
    uv: np.ndarray
    indices: np.ndarray
    grid_shape: tuple[int, int]
    camera_from_mount: np.ndarray
    camera_origin_mm: np.ndarray
    image_shape: tuple[int, int]
    marker_pixels: np.ndarray


def load_surface(config: Path, reference: Path, work: Path) -> SurfaceSamples:
    """Create a frozen geometry cache or replay the same captured reference."""
    settings = replace(parse_settings(config), reference_image=reference.resolve(), work_dir=work)
    path = work / 'reference_surface.npz'
    if path.exists():
        frame = load_frame_calibration_data(path, settings)
        if (frame.source_image.resolve() != settings.reference_image
                or not np.array_equal(frame.linear_rgb, load_linear_image(reference))):
            raise ValueError('Geometry cache refers to a different no-contact reference')
    else:
        frame = prepare_reference(config, settings)

    grid = frame.systems.lightfield
    geometry = compute_surface_geometry(grid.xyz, grid.valid_mask)
    visible = sample_mask_to_surface(frame.surface_mask & ~frame.marker_image_mask, grid.uv)
    valid = geometry['valid'] & visible
    if not valid.any():
        raise ValueError('The reference surface has no usable material points')

    # Fixture x follows the template long direction. Fixture y follows the
    # opposite short direction, as in the prior perimeter mount coordinates.
    center_st = (frame.template_xy_mm.min(axis=0) + frame.template_xy_mm.max(axis=0)) / 2
    origin = frame.surface.evaluate(center_st)
    short, long = frame.surface.first_derivatives(center_st)
    axis_x = long / np.linalg.norm(long)
    axis_y = -short + (short @ axis_x) * axis_x
    axis_y /= np.linalg.norm(axis_y)
    axis_z = np.cross(axis_x, axis_y)
    mount = np.column_stack((axis_x, axis_y, axis_z))
    if axis_z @ origin <= 0 or not np.isfinite(mount).all():
        raise ValueError('The fixture axes do not agree with the camera-facing optical normal convention')
    return SurfaceSamples(
        xyz_mm=grid.xyz[valid], normals=geometry['normal'][valid], tangent_frames=geometry['frame'][valid],
        areas_mm2=geometry['area'][valid], uv=grid.uv[valid], indices=np.flatnonzero(valid), grid_shape=valid.shape,
        camera_from_mount=mount, camera_origin_mm=origin, image_shape=frame.linear_rgb.shape[:2],
        marker_pixels=frame.tracking['pixels'][frame.tracking['valid']],
    )


def nominal_light_positions(
    surface: SurfaceSamples, layout: LedLayout, *, height_mm: float, length_mm: float,
    width_mm: float, pitch_mm: float, center_clearance_mm: float,
) -> np.ndarray:
    """Place nominal LED centers in camera mm, in the current strip order."""
    dimensions = (height_mm, length_mm, width_mm, pitch_mm, center_clearance_mm)
    if not np.isfinite(dimensions).all() or min(dimensions) <= 0:
        raise ValueError('Mount dimensions must be finite positive millimetres')

    def along(count: int) -> np.ndarray:
        return (np.arange(count) - (count - 1) / 2) * pitch_mm

    across_x = length_mm / 2 + center_clearance_mm
    across_y = width_mm / 2 + center_clearance_mm
    planar = np.concatenate((
        np.column_stack((along(layout.top), np.full(layout.top, -across_y))),
        np.column_stack((np.full(layout.right, across_x), along(layout.right))),
        np.column_stack((-along(layout.bottom), np.full(layout.bottom, across_y))),
        np.column_stack((np.full(layout.left, -across_x), -along(layout.left))),
    ))
    xyz = np.column_stack((planar, np.full(len(planar), -height_mm)))
    return xyz @ surface.camera_from_mount.T + surface.camera_origin_mm
