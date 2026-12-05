"""Camera-ray sphere intersections, projected footprints, and cap selection."""
from dataclasses import dataclass

import cv2
import numpy as np

from utils.surface_projection import CameraModel, project_points


@dataclass(frozen=True)
class Sphere:
    center: np.ndarray
    radius_mm: float

    def __post_init__(self):
        center = np.array(self.center, np.float64, copy=True)
        if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(self.radius_mm) or self.radius_mm <= 0:
            raise ValueError('A sphere requires a finite center and positive radius')
        object.__setattr__(self, 'center', center)
        object.__setattr__(self, 'radius_mm', float(self.radius_mm))


def sphere_silhouette_uv(
    center: np.ndarray, radius_mm: float, camera: CameraModel, count: int = 128,
) -> np.ndarray:
    """Project the camera-origin tangent circle of a sphere into image (u, v) pixels."""
    distance = float(np.linalg.norm(center))
    axis = center / distance
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    plane_dist = distance - radius_mm**2 / distance
    tangent_radius = radius_mm * np.sqrt(max(1.0 - (radius_mm / distance)**2, 0.0))
    theta = np.linspace(0.0, 2.0 * np.pi, count)
    points = plane_dist * axis + tangent_radius * (
        np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2
    )
    return project_points(points, camera)[0]


def sphere_projection_distance_px(sphere: Sphere, camera: CameraModel) -> np.ndarray:
    """Return the H×W Euclidean distance to the filled sphere silhouette, in original image pixels."""
    if sphere.center[2] <= sphere.radius_mm:
        raise ValueError('Sphere must be in front of the camera')
    silhouette = sphere_silhouette_uv(sphere.center, sphere.radius_mm, camera)
    footprint = np.zeros(camera.image_shape, np.uint8)
    cv2.fillPoly(footprint, [np.rint(silhouette).astype(np.int32)], 1)
    if not footprint.any():
        raise ValueError('Sphere silhouette does not intersect the image')
    return cv2.distanceTransform(1 - footprint, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def intersect_sphere_rays(ray_origins, ray_directions, sphere):
    directions = np.asarray(ray_directions, np.float64)
    origins = np.broadcast_to(np.asarray(ray_origins, np.float64), directions.shape)
    norm = np.linalg.norm(directions, axis=-1)
    unit = directions/np.maximum(norm[..., None], 1e-30)
    oc = origins-sphere.center
    b = -np.sum(unit*oc, axis=-1)
    discriminant = b*b-(np.sum(oc*oc, axis=-1)-sphere.radius_mm**2)
    valid = (np.isfinite(directions).all(axis=-1) & np.isfinite(origins).all(axis=-1)
             & (norm > 1e-12) & (discriminant >= -1e-9))
    root = np.sqrt(np.maximum(discriminant, 0))
    distances = np.stack((b-root, b+root), axis=-1)
    points = origins[..., None, :]+distances[..., :, None]*unit[..., None, :]
    valid = valid[..., None] & (distances > 0) & np.isfinite(points).all(axis=-1)
    return distances, points, valid


def sphere_normals(points: np.ndarray, sphere: Sphere) -> np.ndarray:
    return (np.asarray(points, np.float64)-sphere.center)/sphere.radius_mm


def select_sphere_cap(candidate_points, reference_point, reference_normal,
                      side, position_tolerance_mm):
    """Return -1 (minus root) or +1 (plus root); reject tied branches."""
    if side not in (-1, 1) or not np.isfinite(position_tolerance_mm) or position_tolerance_mm <= 0:
        raise ValueError('Invalid sphere cap side or position tolerance')
    points = np.asarray(candidate_points, np.float64)
    if points.shape != (2, 3):
        raise ValueError('Sphere cap needs candidates in minus/plus order')
    a, n0 = np.asarray(reference_point), np.asarray(reference_normal)
    # The caller masks invalid roots and normals facing away from the local patch.
    # Position and branch uniqueness are independent of the sphere representation.
    delta = points-a
    valid = np.isfinite(points).all(axis=-1) & (side*(delta @ n0) <= position_tolerance_mm)
    ids = np.flatnonzero(valid)
    if not len(ids):
        raise ValueError('No sphere cap on the requested normal side')
    distance = np.linalg.norm(delta, axis=-1)
    order = ids[np.argsort(distance[ids])]
    if len(order) > 1 and distance[order[1]]-distance[order[0]] <= position_tolerance_mm:
        raise ValueError('Sphere cap branch is ambiguous')
    return -1 if order[0] == 0 else 1
