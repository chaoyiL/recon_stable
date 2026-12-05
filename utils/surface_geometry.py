"""Shared material-grid frames and local normal/slope conversions."""
from __future__ import annotations
from typing import Protocol
import cv2
import numpy as np


class ParametricSurface(Protocol):
    parameter_bounds: tuple[float, float, float, float]

    def evaluate(self, parameters: np.ndarray) -> np.ndarray: ...
    def first_derivatives(self, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


class OffsetSurface:
    """A normal offset of a parametric surface, with distance in millimeters.

    Positive distances follow ``dX/da × dX/db``. Surfaces may optionally
    provide ``second_derivatives(parameters)`` returning ``(X_aa, X_ab,
    X_bb)``; otherwise normal derivatives are estimated inside the parameter
    bounds with finite differences.
    """

    def __init__(self, surface: ParametricSurface, distance_mm: float):
        distance = np.asarray(distance_mm, np.float64)
        if distance.shape != () or not np.isfinite(distance):
            raise ValueError('distance_mm must be a finite scalar')
        bounds = np.asarray(surface.parameter_bounds, np.float64)
        if (bounds.shape != (4,) or not np.isfinite(bounds).all()
                or bounds[1] <= bounds[0] or bounds[3] <= bounds[2]):
            raise ValueError('Surface parameter_bounds must contain two finite intervals')
        spans = bounds[[1, 3]] - bounds[[0, 2]]
        if not np.isfinite(spans).all():
            raise ValueError('Surface parameter spans must be finite')
        self.surface = surface
        self.distance_mm = float(distance)
        self._parameter_bounds = tuple(float(value) for value in bounds)
        self.integration_breakpoints = getattr(surface, 'integration_breakpoints', ((), ()))

    @property
    def parameter_bounds(self) -> tuple[float, float, float, float]:
        return self._parameter_bounds

    def evaluate(self, parameters: np.ndarray) -> np.ndarray:
        if self.distance_mm == 0:
            return self.surface.evaluate(parameters)
        shape, flat = self._prepare_parameters(parameters)
        points = self._surface_values(self.surface.evaluate(flat), len(flat), 'evaluate')
        _, _, normals, _ = self._normal_state(flat)
        return (points + self.distance_mm * normals).reshape(*shape, 3)

    def first_derivatives(self, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.distance_mm == 0:
            return self.surface.first_derivatives(parameters)
        shape, flat = self._prepare_parameters(parameters)
        da, db, normals, cross_norm = self._normal_state(flat)
        second_method = getattr(self.surface, 'second_derivatives', None)
        if callable(second_method):
            try:
                second = second_method(flat)
            except NotImplementedError:
                second = None
            if second is not None:
                normal_da, normal_db = self._analytic_normal_derivatives(
                    second, da, db, normals, cross_norm, len(flat))
            else:
                normal_da, normal_db = self._finite_difference_normal_derivatives(
                    flat, normals)
        else:
            normal_da, normal_db = self._finite_difference_normal_derivatives(flat, normals)
        offset_da = da + self.distance_mm * normal_da
        offset_db = db + self.distance_mm * normal_db
        return offset_da.reshape(*shape, 3), offset_db.reshape(*shape, 3)

    def _prepare_parameters(self, parameters: np.ndarray) -> tuple[tuple[int, ...], np.ndarray]:
        values = np.asarray(parameters, np.float64)
        if values.shape[-1:] != (2,) or not np.isfinite(values).all():
            raise ValueError('parameters must be finite and end in two coordinates')
        shape = values.shape[:-1]
        flat = values.reshape(-1, 2)
        amin, amax, bmin, bmax = self.parameter_bounds
        if (np.any(flat[:, 0] < amin) or np.any(flat[:, 0] > amax)
                or np.any(flat[:, 1] < bmin) or np.any(flat[:, 1] > bmax)):
            raise ValueError('parameters lie outside surface parameter_bounds')
        return shape, flat

    @staticmethod
    def _surface_values(values: np.ndarray, count: int, name: str) -> np.ndarray:
        values = np.asarray(values, np.float64)
        if values.shape != (count, 3) or not np.isfinite(values).all():
            raise ValueError(f'Surface {name} must return finite Nx3 coordinates')
        return values

    def _normal_state(self, parameters: np.ndarray):
        try:
            derivatives = self.surface.first_derivatives(parameters)
        except (TypeError, ValueError) as exc:
            raise ValueError('Surface first_derivatives failed') from exc
        if not isinstance(derivatives, (tuple, list)) or len(derivatives) != 2:
            raise ValueError('Surface first_derivatives must return (X_a, X_b)')
        da = self._surface_values(derivatives[0], len(parameters), 'first_derivatives')
        db = self._surface_values(derivatives[1], len(parameters), 'first_derivatives')
        cross = np.cross(da, db)
        cross_norm = np.linalg.norm(cross, axis=-1)
        tangent_scale = np.linalg.norm(da, axis=-1) * np.linalg.norm(db, axis=-1)
        regular = (np.isfinite(cross_norm) & np.isfinite(tangent_scale)
                   & (tangent_scale > 0)
                   & (cross_norm > 1e-12 * tangent_scale))
        if not regular.all():
            raise ValueError('Surface normal is undefined at degenerate parameters')
        normals = cross / cross_norm[:, None]
        return da, db, normals, cross_norm

    @staticmethod
    def _analytic_normal_derivatives(second, da, db, normals, cross_norm, count):
        if not isinstance(second, (tuple, list)) or len(second) != 3:
            raise ValueError('Surface second_derivatives must return (X_aa, X_ab, X_bb)')
        xaa, xab, xbb = (
            OffsetSurface._surface_values(value, count, 'second_derivatives')
            for value in second
        )
        cross_a = np.cross(xaa, db) + np.cross(da, xab)
        cross_b = np.cross(xab, db) + np.cross(da, xbb)
        normal_a = (cross_a - normals * np.sum(normals * cross_a, axis=-1, keepdims=True))
        normal_b = (cross_b - normals * np.sum(normals * cross_b, axis=-1, keepdims=True))
        return normal_a / cross_norm[:, None], normal_b / cross_norm[:, None]

    def _finite_difference_normal_derivatives(self, parameters, normals):
        lower = np.array([self.parameter_bounds[0], self.parameter_bounds[2]])
        upper = np.array([self.parameter_bounds[1], self.parameter_bounds[3]])
        spans = upper - lower
        # The cube-root step balances cancellation and truncation for a
        # centered first derivative in float64.
        for axis in (0, 1):
            step = np.cbrt(np.finfo(np.float64).eps) * spans[axis]
            left = parameters[:, axis] - lower[axis]
            right = upper[axis] - parameters[:, axis]
            central = (left >= 2 * step) & (right >= 2 * step)
            forward = ~central & (right >= left)
            backward = ~central & ~forward
            derivative = np.empty_like(normals)

            for mask, direction in ((central, 0), (forward, 1), (backward, -1)):
                ids = np.flatnonzero(mask)
                if not len(ids):
                    continue
                first = parameters[ids].copy()
                second = parameters[ids].copy()
                if direction == 0:
                    first[:, axis] += step
                    second[:, axis] -= step
                    n_first = self._normals_at(first)
                    n_second = self._normals_at(second)
                    derivative[ids] = (n_first - n_second) / (2 * step)
                elif direction > 0:
                    first[:, axis] += step
                    second[:, axis] += 2 * step
                    n_first = self._normals_at(first)
                    n_second = self._normals_at(second)
                    derivative[ids] = (-3 * normals[ids] + 4 * n_first - n_second) / (2 * step)
                else:
                    first[:, axis] -= step
                    second[:, axis] -= 2 * step
                    n_first = self._normals_at(first)
                    n_second = self._normals_at(second)
                    derivative[ids] = (3 * normals[ids] - 4 * n_first + n_second) / (2 * step)
            if axis == 0:
                normal_da = derivative
            else:
                normal_db = derivative
        return normal_da, normal_db

    def _normals_at(self, parameters):
        return self._normal_state(parameters)[2]


def surface_grid_curve_lengths(xyz: np.ndarray, valid_mask: np.ndarray) -> tuple[float, float]:
    """Return representative (width, height) in mm along grid columns and rows.

    Sum 3D edge lengths on each coordinate curve, estimating missing segments
    from that curve's mean visible step. Medians summarize the curve families;
    they do not imply that a curved patch has an isometric planar unfolding.
    """
    xyz = np.asarray(xyz, np.float64)
    valid = np.asarray(valid_mask, bool)
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or valid.shape != xyz.shape[:2]:
        raise ValueError('XYZ and validity must describe the same surface grid')
    valid = valid & np.isfinite(xyz).all(axis=-1)
    points = np.where(valid[..., None], xyz, 0)
    lengths = []
    for axis in (0, 1):
        distances = np.linalg.norm(np.diff(points, axis=axis), axis=-1)
        supported = (valid[:-1] & valid[1:] if axis == 0
                     else valid[:, :-1] & valid[:, 1:])
        counts = supported.sum(axis=axis)
        totals = np.where(supported, distances, 0).sum(axis=axis)
        curves = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
        curves *= valid.shape[axis]-1
        measurable = curves > 1e-12
        if not measurable.any():
            raise ValueError('Surface grid has no measurable coordinate curves')
        lengths.append(float(np.median(curves[measurable])))
    return lengths[1], lengths[0]


def compute_surface_geometry(
    xyz: np.ndarray,valid_mask: np.ndarray,
) -> dict[str,np.ndarray]:
    points=np.asarray(xyz,np.float64)
    valid=np.asarray(valid_mask,dtype=np.bool_)&np.all(np.isfinite(points),axis=-1)
    if points.ndim!=3 or points.shape[-1]!=3 or min(points.shape[:2])<3:
        raise ValueError("xyz 必须是至少 3x3 的规则曲面点阵")
    kernel=np.ones((3,3),np.uint8)
    interior=cv2.erode(
        valid.astype(np.uint8),kernel,iterations=1,
        borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    xu=np.zeros_like(points); xv=np.zeros_like(points)
    xuu=np.zeros_like(points); xvv=np.zeros_like(points); xuv=np.zeros_like(points)
    xu[1:-1,1:-1]=(points[1:-1,2:]-points[1:-1,:-2])/2
    xv[1:-1,1:-1]=(points[2:,1:-1]-points[:-2,1:-1])/2
    xuu[1:-1,1:-1]=(points[1:-1,2:]-2*points[1:-1,1:-1]
                     +points[1:-1,:-2])
    xvv[1:-1,1:-1]=(points[2:,1:-1]-2*points[1:-1,1:-1]
                     +points[:-2,1:-1])
    xuv[1:-1,1:-1]=(points[2:,2:]-points[2:,:-2]
                     -points[:-2,2:]+points[:-2,:-2])/4
    xu_norm=np.linalg.norm(xu,axis=-1)
    cross=np.cross(xu,xv); cross_norm=np.linalg.norm(cross,axis=-1)
    nonsingular=interior&(xu_norm>1e-9)&(cross_norm>1e-12)
    e1=xu/np.maximum(xu_norm[...,None],1e-12)
    normal=cross/np.maximum(cross_norm[...,None],1e-12)
    e2=np.cross(normal,e1)
    reverse=np.sum(e2*xv,axis=-1)<0
    e2=np.where(reverse[...,None],-e2,e2)
    normal=np.where(reverse[...,None],-normal,normal)
    g=np.empty((*points.shape[:2],2,2),np.float64)
    g[...,0,0]=np.sum(xu*xu,axis=-1)
    g[...,0,1]=g[...,1,0]=np.sum(xu*xv,axis=-1)
    g[...,1,1]=np.sum(xv*xv,axis=-1)
    det=g[...,0,0]*g[...,1,1]-g[...,0,1]**2
    nonsingular &= det>1e-14
    g_inverse=np.zeros_like(g)
    safe=np.maximum(det,1e-14)
    g_inverse[...,0,0]=g[...,1,1]/safe
    g_inverse[...,1,1]=g[...,0,0]/safe
    g_inverse[...,0,1]=g_inverse[...,1,0]=-g[...,0,1]/safe
    second=np.empty_like(g)
    second[...,0,0]=np.sum(normal*xuu,axis=-1)
    second[...,0,1]=second[...,1,0]=np.sum(normal*xuv,axis=-1)
    second[...,1,1]=np.sum(normal*xvv,axis=-1)
    jacobian=np.stack([xu,xv],axis=-1)
    frame=np.stack([e1,e2],axis=-1)
    # K = E^T J G^-1
    k_matrix=np.einsum(
        "...ca,...cb,...bd->...ad",frame,jacobian,g_inverse,optimize=True)
    # Express the second fundamental form in the orthonormal tangent frame.
    # Eigenvalues are signed principal curvatures in inverse millimetres.
    curvature = k_matrix @ second @ np.swapaxes(k_matrix, -1, -2)
    nonsingular &= np.isfinite(curvature).all(axis=(-1, -2))
    curvature = np.where(nonsingular[..., None, None], curvature, 0)
    principal_curvatures = np.linalg.eigvalsh(curvature)
    return {
        "valid":nonsingular,"interior":interior,"boundary":valid&~interior,
        "normal":normal,"frame":frame,"jacobian":jacobian,"metric":g,
        "metric_inverse":g_inverse,"second":second,"k":k_matrix,
        "area":np.sqrt(np.maximum(det,0)),
        "curvature_tensor":curvature,
        "principal_curvatures":principal_curvatures,
    }



def normals_to_local_slopes(normals, reference_normals, tangent_frames, minimum_dot=0.1):
    normals = np.asarray(normals, np.float64)
    reference = np.asarray(reference_normals, np.float64)
    frames = np.asarray(tangent_frames, np.float64)
    dot = np.sum(normals * reference, axis=-1)
    valid = (np.isfinite(normals).all(axis=-1) & np.isfinite(reference).all(axis=-1)
             & np.isfinite(frames).all(axis=(-1, -2)) & (dot > minimum_dot))
    slopes = -np.einsum("...ca,...c->...a", frames, normals) / np.maximum(dot[..., None], 1e-15)
    valid &= np.isfinite(slopes).all(axis=-1)
    return np.where(valid[..., None], slopes, 0), valid


def local_slopes_to_normals(slopes, reference_normals, tangent_frames):
    slopes = np.asarray(slopes, np.float64)
    normals = np.asarray(reference_normals, np.float64) - np.einsum(
        "...ca,...a->...c", np.asarray(tangent_frames, np.float64), slopes)
    lengths = np.linalg.norm(normals, axis=-1)
    valid = np.isfinite(normals).all(axis=-1) & (lengths > 1e-12)
    return np.where(valid[..., None], normals / np.maximum(lengths[..., None], 1e-15), 0), valid


def estimate_grid_spacing_mm(xyz: np.ndarray, valid_mask: np.ndarray) -> tuple[float, float]:
    """Return median 3D arc step sizes (row_step_mm, col_step_mm) on a surface grid."""
    points = np.asarray(xyz, np.float64)
    valid = np.asarray(valid_mask, np.bool_)
    if points.ndim != 3 or points.shape[-1] != 3 or valid.shape != points.shape[:2]:
        raise ValueError("xyz 必须为 HxWx3，valid_mask 必须为 HxW")
    finite = valid & np.isfinite(points).all(axis=-1)
    row_edges = finite[1:, :] & finite[:-1, :]
    col_edges = finite[:, 1:] & finite[:, :-1]
    if not row_edges.any() or not col_edges.any():
        raise ValueError("有效曲面网格缺少相邻节点，无法估计物理步长")
    row_steps = np.linalg.norm(points[1:, :] - points[:-1, :], axis=-1)[row_edges]
    col_steps = np.linalg.norm(points[:, 1:] - points[:, :-1], axis=-1)[col_edges]
    row_step = float(np.median(row_steps))
    col_step = float(np.median(col_steps))
    if not (np.isfinite(row_step) and np.isfinite(col_step) and row_step > 0 and col_step > 0):
        raise ValueError("曲面网格物理步长必须为正有限数")
    return row_step, col_step


def physical_disk_kernel(radius_mm: float, grid_spacing_mm: tuple[float, float]) -> np.ndarray:
    """Return a boolean elliptical structuring element for a physical circle of radius_mm."""
    radius = float(radius_mm)
    row_step, col_step = float(grid_spacing_mm[0]), float(grid_spacing_mm[1])
    if (not np.isfinite(radius) or radius < 0
            or not np.isfinite(row_step) or not np.isfinite(col_step)
            or row_step <= 0 or col_step <= 0):
        raise ValueError("radius_mm 必须非负有限，grid_spacing_mm 必须为正有限二元组")
    ry = int(np.floor((radius + 1e-12) / row_step))
    rx = int(np.floor((radius + 1e-12) / col_step))
    dy, dx = np.ogrid[-ry:ry + 1, -rx:rx + 1]
    return ((dy * row_step) ** 2 + (dx * col_step) ** 2) <= (radius ** 2 + 1e-12)
