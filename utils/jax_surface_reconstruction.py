"""JAX evaluation, projection, and image sampling on a frozen material grid.

Native material coordinates and bicubic template coordinates are in mm.
Coefficients produce camera-coordinate XYZ in mm; UV is in original-image
pixels, with OpenCV's distortion convention. All returned masks share the
material-grid shape. Image masks use True for the named region.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class MaterialBasis(NamedTuple):
    """Bicubic value and tangent bases, with shape ``(..., 16)`` each."""

    values: np.ndarray
    da: np.ndarray
    db: np.ndarray


def prepare_material_basis(parameters: np.ndarray, template_xy: np.ndarray) -> MaterialBasis:
    """Prepare the tangent-extended bicubic basis once for a fixed grid.

    ``parameters`` has shape ``(..., 2)`` and holds native material
    coordinates in mm; ``template_xy`` has shape ``(N, 2)``. The template's
    mean and half-range define the same normalized monomials and ordering as
    ``SurfaceModel.basis``. Tangent extension includes the mixed derivative
    term at corners. The result is a JAX pytree and may be placed on a device.
    """
    parameters = np.asarray(parameters, dtype=np.float64)
    template = np.asarray(template_xy, dtype=np.float64)
    if parameters.ndim < 2 or parameters.shape[-1] != 2 or not np.isfinite(parameters).all():
        raise ValueError('parameters must be finite and have shape (..., 2)')
    if template.ndim != 2 or template.shape[1] != 2 or not len(template) or not np.isfinite(template).all():
        raise ValueError('template_xy must be a nonempty finite N×2 array')
    center = template.mean(axis=0)
    lower, upper = template.min(axis=0), template.max(axis=0)
    half = (upper - lower) / 2
    if np.any(half <= 0):
        raise ValueError('template_xy must span both physical dimensions')
    clipped = np.clip(parameters, lower, upper)
    delta = parameters - clipped
    a, b = np.moveaxis((clipped - center) / half, -1, 0)
    a_power = np.stack((np.ones_like(a), a, a**2, a**3), axis=-1)
    b_power = np.stack((np.ones_like(b), b, b**2, b**3), axis=-1)
    a_derivative = np.stack((np.zeros_like(a), np.ones_like(a), 2*a, 3*a**2), axis=-1) / half[0]
    b_derivative = np.stack((np.zeros_like(b), np.ones_like(b), 2*b, 3*b**2), axis=-1) / half[1]

    def product(left, right):
        return (left[..., :, None] * right[..., None, :]).reshape(*parameters.shape[:-1], 16)

    value = product(a_power, b_power)
    da = product(a_derivative, b_power)
    db = product(a_power, b_derivative)
    dab = product(a_derivative, b_derivative)
    delta_a, delta_b = delta[..., :1], delta[..., 1:]
    return MaterialBasis(
        value + delta_a*da + delta_b*db + delta_a*delta_b*dab,
        da + delta_b*dab,
        db + delta_a*dab,
    )


def _project_points(xyz, camera_matrix, distortion, image_shape):
    """Project camera XYZ using OpenCV's 4/5/8/12/14 coefficient model."""
    if camera_matrix.shape != (3, 3):
        raise ValueError('camera_matrix must be 3×3')
    distortion = jnp.ravel(distortion)
    count = distortion.shape[0]
    if count not in (0, 4, 5, 8, 12, 14):
        raise ValueError('distortion must contain 0, 4, 5, 8, 12, or 14 coefficients')
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tx, ty = jnp.pad(
        distortion, (0, 14-count)
    )
    finite = jnp.all(jnp.isfinite(xyz), axis=-1)
    safe = jnp.where(finite[..., None], xyz, jnp.array([0, 0, 1], xyz.dtype))
    z = jnp.where(safe[..., 2] != 0, safe[..., 2], 1)
    x, y = safe[..., 0] / z, safe[..., 1] / z
    xy = x*y
    r2 = x*x + y*y
    r4, r6 = r2*r2, r2*r2*r2
    radial = (1 + k1*r2 + k2*r4 + k3*r6) / (1 + k4*r2 + k5*r4 + k6*r6)
    xd = x*radial + 2*p1*xy + p2*(r2 + 2*x*x) + s1*r2 + s2*r4
    yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*xy + s3*r2 + s4*r4

    # OpenCV's tilted-sensor matrix: project the rotated sensor onto its plane.
    cx, sx, cy, sy = jnp.cos(tx), jnp.sin(tx), jnp.cos(ty), jnp.sin(ty)
    rot_x = jnp.array([[1, 0, 0], [0, cx, sx], [0, -sx, cx]])
    rot_y = jnp.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
    rotation = rot_y @ rot_x
    project_z = jnp.array([[rotation[2, 2], 0, -rotation[0, 2]],
                           [0, rotation[2, 2], -rotation[1, 2]], [0, 0, 1]])
    tilt = project_z @ rotation
    homogeneous = jnp.stack((xd, yd, jnp.ones_like(xd)), axis=-1) @ tilt.T
    tilted_z = jnp.where(homogeneous[..., 2] != 0, homogeneous[..., 2], 1)
    u = camera_matrix[0, 0] * homogeneous[..., 0] / tilted_z + camera_matrix[0, 2]
    v = camera_matrix[1, 1] * homogeneous[..., 1] / tilted_z + camera_matrix[1, 2]
    raw_uv = jnp.stack((u, v), axis=-1)
    height, width = image_shape
    valid = (finite & jnp.all(jnp.isfinite(raw_uv), axis=-1) & (xyz[..., 2] > 0)
             & (raw_uv[..., 0] >= 0) & (raw_uv[..., 0] < width)
             & (raw_uv[..., 1] >= 0) & (raw_uv[..., 1] < height))
    return raw_uv, valid


def _bilinear_sample(field, uv, source_valid):
    """Sample a 2D field using four finite, valid neighbours and an open upper edge."""
    height, width = field.shape[:2]
    finite = jnp.all(jnp.isfinite(uv), axis=-1)
    safe = jnp.where(finite[..., None], uv, 0)
    valid = (finite & (safe[..., 0] >= 0) & (safe[..., 0] < width-1)
             & (safe[..., 1] >= 0) & (safe[..., 1] < height-1))
    safe = jnp.clip(safe, jnp.array([0, 0]), jnp.array([width-1, height-1]))
    lower = jnp.minimum(jnp.floor(safe).astype(jnp.int32), jnp.array([width-2, height-2]))
    x, y = lower[..., 0], lower[..., 1]
    fx = (safe[..., 0] - x).astype(field.dtype)
    fy = (safe[..., 1] - y).astype(field.dtype)
    a, b, c, d = field[y, x], field[y, x+1], field[y+1, x], field[y+1, x+1]
    valid &= source_valid[y, x] & source_valid[y, x+1] & source_valid[y+1, x] & source_valid[y+1, x+1]
    valid &= (jnp.all(jnp.isfinite(a), axis=-1) & jnp.all(jnp.isfinite(b), axis=-1)
              & jnp.all(jnp.isfinite(c), axis=-1) & jnp.all(jnp.isfinite(d), axis=-1))
    fx, fy = fx[..., None], fy[..., None]
    value = (1-fy)*((1-fx)*a + fx*b) + fy*((1-fx)*c + fx*d)
    return jnp.where(valid[..., None], value, 0), valid


@partial(jax.jit, static_argnames=('image_shape', 'sample_stored_uv'))
def sample_material_geometry_jax(
    coefficients, basis: MaterialBasis, offset_mm, camera_matrix, distortion, surface_mask, *,
    image_shape, sample_stored_uv=False,
):
    """Evaluate XYZ in mm and projected UV on a prepared H×W material grid."""
    coefficients = jnp.asarray(coefficients)
    basis = jax.tree.map(jnp.asarray, basis)
    camera_matrix, distortion = jnp.asarray(camera_matrix), jnp.asarray(distortion)
    if coefficients.shape != (16, 3):
        raise ValueError('coefficients must be 16×3')
    if (basis.values.ndim != 3 or basis.values.shape[-1] != 16
            or basis.da.shape != basis.values.shape or basis.db.shape != basis.values.shape):
        raise ValueError('basis arrays must share shape H×W×16')
    values = jnp.stack(basis, axis=-2) @ coefficients
    points, da, db = values[..., 0, :], values[..., 1, :], values[..., 2, :]
    cross = jnp.cross(da, db)
    cross_norm = jnp.linalg.norm(cross, axis=-1)
    tangent_scale = jnp.linalg.norm(da, axis=-1) * jnp.linalg.norm(db, axis=-1)
    normal_valid = (jnp.isfinite(cross_norm) & jnp.isfinite(tangent_scale) & (tangent_scale > 0)
                    & (cross_norm > 1e-12*tangent_scale))
    normal = cross / jnp.where(normal_valid, cross_norm, 1)[..., None]
    offset = jnp.asarray(offset_mm, dtype=points.dtype)
    offset_points = points + offset*normal
    xyz = jnp.where(offset == 0, points, jnp.where(normal_valid[..., None], offset_points, jnp.nan))
    uv, geometry_valid = _project_points(xyz, camera_matrix, distortion, image_shape)
    stored_uv = uv.astype(jnp.float32)
    if surface_mask is not None:
        surface_mask = jnp.asarray(surface_mask, bool)
        if surface_mask.shape != image_shape or min(image_shape) < 2:
            raise ValueError('surface mask must match an image of at least 2×2')
        surface = surface_mask[..., None].astype(jnp.float32)
        # Overall export tests visibility before quantizing UV. The optical
        # path samples both visibility and color on its float32 material map.
        _, inside_surface = _bilinear_sample(surface, stored_uv if sample_stored_uv else uv, surface_mask)
        geometry_valid &= inside_surface
    return xyz, stored_uv, geometry_valid, normal_valid


def sample_material_frame_jax(
    coefficients, basis: MaterialBasis, offset_mm, camera_matrix, distortion,
    surface_mask, linear_rgb, marker_mask,
):
    """Sample XYZ, UV and linear RGB on a prepared H×W material grid.

    The photometric mask additionally excludes markers and saturated or
    non-finite RGB. The normal-valid mask exposes degenerate tangents.
    """
    surface_mask, marker_mask = jnp.asarray(surface_mask, bool), jnp.asarray(marker_mask, bool)
    linear_rgb = jnp.asarray(linear_rgb, jnp.float32)
    if (linear_rgb.ndim != 3 or linear_rgb.shape[-1] != 3
            or min(linear_rgb.shape[:2]) < 2 or surface_mask.shape != linear_rgb.shape[:2]
            or marker_mask.shape != linear_rgb.shape[:2]):
        raise ValueError('image and image masks must have matching shapes of at least 2×2')
    xyz, uv, geometry_valid, normal_valid = sample_material_geometry_jax(
        coefficients, basis, offset_mm, camera_matrix, distortion, surface_mask,
        image_shape=linear_rgb.shape[:2], sample_stored_uv=True)
    source_valid = (surface_mask & ~marker_mask & jnp.all(jnp.isfinite(linear_rgb), axis=-1)
                    & jnp.all(linear_rgb < 1, axis=-1))
    sampled, sampled_valid = _bilinear_sample(linear_rgb, uv, source_valid)
    photo_valid = geometry_valid & sampled_valid
    sampled = jnp.where(photo_valid[..., None], sampled, 0)
    return xyz, uv, geometry_valid, sampled, photo_valid, normal_valid


def surface_grid_curve_lengths_jax(xyz, valid_mask):
    """Return representative 3D grid width and height in mm.

    Each curve uses the mean supported 3D edge length, scaled to its full
    number of edges; the median across measurable curves is returned. A
    family without measurable curves returns NaN for host-side validation.
    """
    points, valid = jnp.asarray(xyz), jnp.asarray(valid_mask, bool)
    if points.ndim != 3 or points.shape[-1] != 3 or valid.shape != points.shape[:2]:
        raise ValueError('xyz and valid_mask must share an H×W grid')
    valid &= jnp.all(jnp.isfinite(points), axis=-1)
    points = jnp.where(valid[..., None], points, 0)
    lengths = []
    for axis in (0, 1):
        distances = jnp.linalg.norm(jnp.diff(points, axis=axis), axis=-1)
        supported = (valid[:-1] & valid[1:] if axis == 0
                     else valid[:, :-1] & valid[:, 1:])
        counts = supported.sum(axis=axis)
        totals = jnp.where(supported, distances, 0).sum(axis=axis)
        curves = totals / jnp.maximum(counts, 1) * (valid.shape[axis]-1)
        lengths.append(jnp.nanmedian(jnp.where(curves > 1e-12, curves, jnp.nan)))
    return lengths[1], lengths[0]
