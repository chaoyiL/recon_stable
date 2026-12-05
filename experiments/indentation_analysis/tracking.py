"""Offline contact-region tracking with a per-frame fixed-radius sphere fit.

Reconstruction grids use camera-frame XYZ in millimetres. Masks and ``rc``
indices refer to the current frame's observation grid. Temporal smoothing is
used only to select points; each reported sphere is fitted to its own frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
import warnings

import numpy as np
from scipy import sparse
from scipy.ndimage import label
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from .geometry import SphereFit, fit_sphere


@dataclass(frozen=True)
class Parameters:
    # Values from temp/ball_tracking_final/results/summary.json, validated on
    # the three trajectories and the separate optical validation sequence.
    radius_mm: float = 3.0
    contact_threshold_mm: float = 0.2
    footprint_radius_fraction: float = 0.65
    min_points: int = 100
    radial_scale_mm: float = 0.10173512456440656
    motion_weight: float = 0.025
    refinements: int = 6

    def __post_init__(self) -> None:
        for name in ('radius_mm', 'contact_threshold_mm', 'footprint_radius_fraction', 'radial_scale_mm'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number')
        if (isinstance(self.motion_weight, (bool, np.bool_)) or not isinstance(self.motion_weight, Real)
                or not np.isfinite(self.motion_weight) or self.motion_weight < 0):
            raise ValueError('motion_weight must be a finite nonnegative number')
        for name, minimum in (('min_points', 4), ('refinements', 1)):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')


@dataclass(frozen=True)
class Patch:
    """Valid points of the detected region in the camera coordinate system, in mm."""
    xyz: np.ndarray
    baseline: np.ndarray
    axial_normal: np.ndarray
    side_normal: np.ndarray
    initial_center: np.ndarray
    rc: np.ndarray
    geometric_rc: np.ndarray | None = None


@dataclass(frozen=True)
class Estimate:
    fit: SphereFit
    region_center: np.ndarray
    selected_rc: np.ndarray
    footprint_n: int
    footprint_rmse_mm: float
    other_points_rmse_mm: float | None


def extract_patch(arrays, params: Parameters) -> Patch | None:
    """Detect the deepest eligible component and extract its optical points.

    ``arrays`` maps ``displacement``, ``valid_mask``,
    ``photometric_valid_mask`` to H×W grids, and ``xyz_out``,
    ``reference_normals``, ``observed_normals`` to H×W×3 grids. Return None
    when no component contains at least ``min_points`` photometrically valid
    points. The returned geometric indices also include optically invalid
    points in the chosen connected component.
    """
    displacement = arrays['displacement']
    geometric = arrays['valid_mask']
    optical = arrays['photometric_valid_mask'] & geometric
    labels, count = label(geometric & (displacement < -params.contact_threshold_mm),
                          structure=np.ones((3, 3), dtype=bool))
    if not count:
        return None
    sizes = np.bincount(labels[optical], minlength=count + 1)
    sizes[0] = 0
    usable = optical & (sizes[labels] >= params.min_points)
    if not usable.any():
        return None
    deepest = np.argmin(np.where(usable, displacement, np.inf))
    mask = usable & (labels == labels.flat[deepest])
    xyz = arrays['xyz_out'][mask]
    normals = arrays['reference_normals'][mask]
    observed = arrays['observed_normals'][mask]
    depths = displacement[mask]
    if not all(np.isfinite(value).all() for value in (xyz, normals, observed, depths)):
        raise ValueError('Non-finite data in the detected contact')
    k = params.min_points
    deep = np.argpartition(depths, min(k, len(depths) - 1))[:k]
    initial = np.mean(xyz[deep] + params.radius_mm * observed[deep], axis=0)
    if not np.isfinite(initial).all():
        raise ValueError('Non-finite optical normals in the detected contact')
    axial = normals[np.argmin(depths)].astype(float)
    axial_length = np.linalg.norm(axial)
    if not np.isfinite(axial_length) or axial_length <= 0:
        raise ValueError('Invalid reference normal in the detected contact')
    axial /= axial_length
    return Patch(xyz, xyz - depths[:, None] * normals, axial, normals.mean(axis=0),
                 initial, np.argwhere(mask), np.argwhere(labels == labels.flat[deepest]))


def footprint(patch: Patch, center: np.ndarray, params: Parameters) -> np.ndarray:
    delta = patch.baseline - center
    distance2 = np.sum(delta * delta, axis=1) - (delta @ patch.axial_normal) ** 2
    indices = np.flatnonzero(distance2 < (params.radius_mm * params.footprint_radius_fraction) ** 2)
    if len(indices) < params.min_points:
        indices = np.argpartition(distance2, params.min_points - 1)[:params.min_points]
    return indices


def region_track(patches: list[Patch], times_s: np.ndarray, params: Parameters) -> np.ndarray:
    """Fit the region path in a contiguous contact interval. No measured truth is an input.

    The radial data term is the mean Cauchy loss on each current footprint.
    The adjacent-center penalty is scaled by median_dt / dt. The footprint is
    rebuilt between Gauss-Newton updates. These centers only determine point selection.
    """
    centers = np.array([patch.initial_center for patch in patches], dtype=float)
    n = len(centers)
    if n > 1:
        dt = np.diff(times_s)
        weights = params.motion_weight * np.median(dt) / dt
        diagonal = np.r_[weights, 0.] + np.r_[0., weights]
        motion = sparse.diags([-weights, diagonal, -weights], [-1, 0, 1], shape=(n, n))
        motion = sparse.kron(motion, sparse.eye(3), format='csr')
    else:
        motion = sparse.csr_matrix((3, 3))

    for _ in range(params.refinements):
        blocks = np.empty((n, 3, 3))
        gradient = np.empty((n, 3))
        for i, patch in enumerate(patches):
            pts = patch.xyz[footprint(patch, centers[i], params)]
            diff = centers[i] - pts
            length = np.linalg.norm(diff, axis=1)
            jac = diff / np.maximum(length[:, None], np.finfo(float).eps)
            residual = length - params.radius_mm
            weights = 1. / (len(pts) * (1. + (residual / params.radial_scale_mm) ** 2))
            weighted_jac = jac.T * weights
            blocks[i] = weighted_jac @ jac
            gradient[i] = weighted_jac @ residual
        hessian = sparse.bsr_matrix((blocks, np.arange(n), np.arange(n + 1)),
                                    shape=(3*n, 3*n)).tocsr()
        right = -gradient.ravel() - motion @ centers.ravel()
        with warnings.catch_warnings():
            warnings.simplefilter('error', MatrixRankWarning)
            step = spsolve(hessian + motion, right).reshape(n, 3)
        if not np.isfinite(step).all():
            raise ValueError('Degenerate region estimate')
        centers += step
    return centers


def fit_current_frame(patch: Patch, region_center: np.ndarray, params: Parameters) -> Estimate:
    candidates = footprint(patch, region_center, params)
    pts = patch.xyz[candidates].astype(float)
    residual = np.abs(np.linalg.norm(pts - region_center, axis=1) - params.radius_mm)
    selected = np.argsort(residual, kind='stable')[:params.min_points]
    # The temporal center is deliberately not an input/initial guess to fit_sphere.
    fit = fit_sphere(pts[selected], params.radius_mm, side_normal=patch.side_normal)
    radial = np.linalg.norm(pts - fit.center_xyz_mm, axis=1) - params.radius_mm
    other = np.ones(len(pts), dtype=bool)
    other[selected] = False
    return Estimate(fit, region_center.copy(), patch.rc[candidates[selected]], len(pts),
                    float(np.mean(radial**2)**.5),
                    float(np.mean(radial[other]**2)**.5) if other.any() else None)


def track(patches: list[Patch | None], frame_ids, times_s,
          params: Parameters = Parameters()) -> list[Estimate | None]:
    """Track each contiguous run; missing contacts and frame IDs break runs.

    ``frame_ids`` and ``times_s`` must be strictly increasing and correspond
    one-to-one to ``patches``. A missing contact or an unsolvable region or
    fit produces None for the affected frame(s). The result order matches the
    input, and each finite estimate comes from the current frame's points.
    """
    ids = np.asarray(frame_ids)
    times = np.asarray(times_s, dtype=float)
    if (ids.shape != (len(patches),) or (len(ids) and ids.dtype.kind not in 'iu') or times.shape != ids.shape
            or not np.isfinite(times).all()
            or np.any(ids[1:] <= ids[:-1]) or np.any(np.diff(times) <= 0)):
        raise ValueError('Expected one strictly increasing frame ID and capture time per patch')
    good = np.array([i for i, patch in enumerate(patches) if patch is not None], dtype=int)
    results = [None] * len(patches)
    for indices in np.split(good, np.flatnonzero(np.diff(ids[good]) != 1) + 1):
        if not len(indices):
            continue
        chunk = [patches[i] for i in indices]
        try:
            centers = region_track(chunk, times[indices], params)
        except (ValueError, RuntimeError, np.linalg.LinAlgError, MatrixRankWarning):
            continue
        for i, patch, center in zip(indices, chunk, centers, strict=True):
            try:
                results[i] = fit_current_frame(patch, center, params)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                # The current cloud cannot resolve a unique finite fixed-radius sphere.
                results[i] = None
    return results
