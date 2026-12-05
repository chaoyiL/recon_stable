"""Shade a displacement grid on its material axes for display."""

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


# The real-frame and synthetic-mask comparison found four steps reached the
# surrounding marker artifacts, with two steps of smoothing preserving the depression.
_MARKER_PADDING_STEPS = 4
_SMOOTHING_STEPS = 2


def _fill_marker_regions(height, valid, repair, spacing_mm):
    # Keep the reconstructed values when a disconnected region has no anchor.
    anchored = ndimage.binary_propagation(valid & ~repair, mask=valid)
    missing = (repair & anchored).ravel()
    if not missing.any():
        return height

    indices = np.arange(valid.size).reshape(valid.shape)
    vertical = valid[:-1] & valid[1:]
    horizontal = valid[:, :-1] & valid[:, 1:]
    start = np.concatenate((indices[:-1][vertical], indices[:, :-1][horizontal]))
    end = np.concatenate((indices[1:][vertical], indices[:, 1:][horizontal]))
    dy, dx = spacing_mm
    weights = np.repeat(((dx / dy) ** 2, 1.), (vertical.sum(), horizontal.sum()))
    adjacency = sparse.coo_matrix(
        (np.tile(weights, 2), (np.r_[start, end], np.r_[end, start])),
        shape=(valid.size, valid.size))
    laplacian = sparse.csgraph.laplacian(adjacency).tocsr()
    unknown = laplacian[:, missing]
    filled = np.where(missing, 0., height.ravel())
    # Minimize squared curvature in and around the hole with its neighbours fixed.
    filled[missing] = spsolve((unknown.T @ unknown).tocsc(), -(unknown.T @ (laplacian @ filled)))
    return filled.reshape(height.shape)


def _masked_derivative(height, valid, step_mm, axis):
    values = np.moveaxis(height, axis, 0)
    support = np.moveaxis(valid, axis, 0)
    edges = support[:-1] & support[1:]
    differences = np.where(edges, np.diff(values, axis=0) / step_mm, 0.)
    derivative = np.zeros_like(values)
    derivative[:-1] = differences
    derivative[1:] += differences
    derivative[1:-1] *= np.where(edges[:-1] & edges[1:], 0.5, 1.)
    return np.moveaxis(derivative, 0, axis)


def shaded_relief(
    displacement: np.ndarray,
    valid: np.ndarray,
    spacing_mm: tuple[float, float],
    *,
    inferred_mask: np.ndarray | None = None,
    boundary_mask: np.ndarray | None = None,
) -> np.ma.MaskedArray:
    """Return masked grayscale lighting on an H×W displacement grid in mm.

    ``spacing_mm`` gives row and column steps. Inferred points and their
    surrounding band are repaired on this display grid. Fixed boundary points
    anchor the repair. Only invalid geometry is transparent.
    """
    height = np.where(valid, np.asarray(displacement, dtype=np.float64), 0.)
    step = min(spacing_mm)
    if inferred_mask is not None:
        occluded = valid & inferred_mask
        if boundary_mask is not None:
            occluded &= ~boundary_mask
        if occluded.any():
            distance = ndimage.distance_transform_edt(~occluded, sampling=spacing_mm)
            repair = valid & (distance <= _MARKER_PADDING_STEPS * step)
            if boundary_mask is not None:
                repair &= ~boundary_mask
            height = _fill_marker_regions(height, valid, repair, spacing_mm)

    # Normalize at the true outline so exterior cells don't darken its slope.
    sigma = tuple(_SMOOTHING_STEPS * step / spacing for spacing in spacing_mm)
    smooth = ndimage.gaussian_filter(height, sigma, mode='constant')
    weight = ndimage.gaussian_filter(valid.astype(np.float64), sigma, mode='constant')
    np.divide(smooth, weight, out=smooth, where=weight > 0)

    dy = _masked_derivative(smooth, valid, spacing_mm[0], axis=0)
    dx = _masked_derivative(smooth, valid, spacing_mm[1], axis=1)
    # A light 45 degrees above the upper left and one-quarter ambient light.
    diffuse = (0.5 * (dx + dy) + np.sqrt(0.5)) / np.sqrt(1 + dx ** 2 + dy ** 2)
    shade = 0.25 + 0.75 * np.clip(diffuse, 0., 1.)
    return np.ma.array(shade, mask=~valid)
