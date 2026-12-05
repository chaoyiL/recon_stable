"""Device-side curvature smoothing and optical inference on the material grid."""

from functools import partial

import jax
import jax.numpy as jnp

from optical_learning.background import logits
from utils.color_protection import signed_color_protection_factors
from utils.jax_local_reconstruction import (
    lookup_slopes_jax, prepare_local_geometry_jax, solve_local_surface_jax,
)
from utils.normal_mapping import NormalCalibration
from utils.normal_mlp import MLPCalibration


def normal_model_parameters(calibration):
    """Return the model kind and the arrays used for device-side slope inference."""
    if isinstance(calibration, NormalCalibration):
        return 'table', (calibration.slopes, calibration.variances,
                         calibration.color_min, calibration.color_max, calibration.sigma_ref2)
    if isinstance(calibration, MLPCalibration):
        return calibration.method, (calibration.weights, calibration.biases,
                                    calibration.feature_mean, calibration.feature_scale)
    raise TypeError('Expected a normal LUT or MLP calibration')


def _seam_geometry(xyz, valid, native, support, bounds):
    lower, upper = bounds
    seam = jnp.zeros_like(support)
    spacing = []
    for axis in (0, 1):
        ab = jnp.moveaxis(native, axis, 0)
        mask = jnp.moveaxis(support, axis, 0)
        geometry = jnp.moveaxis(valid, axis, 0)
        step = jnp.moveaxis(jnp.linalg.norm(jnp.diff(xyz, axis=axis), axis=-1), axis, 0)
        measurable = (step > 0) & jnp.isfinite(step)
        local = measurable & mask[:-1] & mask[1:]
        usable = jnp.where(jnp.any(local), local, measurable & geometry[:-1] & geometry[1:])
        spacing.append(jnp.nanmedian(jnp.where(usable, step, jnp.nan)))
        crosses = ((ab[:-1] < lower) != (ab[1:] < lower)) | ((ab[:-1] > upper) != (ab[1:] > upper))
        pairs = mask[:-1] & mask[1:] & jnp.any(crosses, axis=-1)
        endpoints = jnp.pad(pairs, ((0, 1), (0, 0))) | jnp.pad(pairs, ((1, 0), (0, 0)))
        seam |= jnp.moveaxis(endpoints, 0, axis)
    return seam, spacing


def _seam_distance_squared(seam, row_spacing, column_spacing):
    # Scan along the longer axis to leave the shorter one for the quadratic minimum.
    transpose = seam.shape[1] > seam.shape[0]
    if transpose:
        seam = seam.T
        row_spacing, column_spacing = column_spacing, row_spacing
    rows, columns = seam.shape
    row = jnp.arange(rows)[:, None]
    prior = jax.lax.associative_scan(jnp.maximum, jnp.where(seam, row, -rows))
    after = jax.lax.associative_scan(jnp.minimum, jnp.where(seam, row, 2 * rows), reverse=True)
    nearest = jnp.minimum(jnp.where(prior >= 0, row - prior, jnp.inf),
                          jnp.where(after < rows, after - row, jnp.inf))
    vertical_sq = (nearest * row_spacing) ** 2
    column = jnp.arange(columns)
    horizontal_sq = ((column[:, None] - column[None, :]) * column_spacing) ** 2
    distance_sq = jnp.min(vertical_sq[:, None, :] + horizontal_sq[None, :, :], axis=-1)
    return distance_sq.T if transpose else distance_sq


def _gaussian_axis(values, sigma, axis):
    count = values.shape[axis]
    offsets = jnp.arange(count, dtype=values.dtype)
    # SciPy's default truncate is 4. Gaussian normalization cancels in
    # numerator / support, and offsets outside the input cannot contribute.
    weights = jnp.where(offsets <= jnp.floor(4 * sigma + 0.5),
                        jnp.exp(-0.5 * (offsets / sigma) ** 2), 0)
    kernel = jnp.concatenate((weights, jnp.zeros(1, weights.dtype), weights[:0:-1]))
    fft_shape = [1] * values.ndim
    fft_shape[axis] = count + 1
    spectrum = jnp.fft.rfft(kernel).reshape(fft_shape)
    filtered = jnp.fft.irfft(jnp.fft.rfft(values, n=2 * count, axis=axis) * spectrum,
                           n=2 * count, axis=axis)
    return jax.lax.slice_in_dim(filtered, 0, count, axis=axis)


def smooth_surface_curvature_jax(curvature, support, xyz, valid, native, bounds, half_width_mm):
    """Apply the same physical seam band and normalized Gaussian as the CPU path."""
    if half_width_mm == 0:
        return curvature
    seam, (row_spacing, column_spacing) = _seam_geometry(xyz, valid, native, support, bounds)

    def smooth(_):
        distance_sq = _seam_distance_squared(seam, row_spacing, column_spacing)
        band = support & (distance_sq < half_width_mm ** 2)
        weight = 0.5 * (1 + jnp.cos(jnp.pi * jnp.sqrt(jnp.where(band, distance_sq, 0)) / half_width_mm))
        fields = jnp.concatenate((curvature, support[..., None]), axis=-1).astype(xyz.dtype)
        fields = _gaussian_axis(fields, half_width_mm / (4 * row_spacing), 0)
        fields = _gaussian_axis(fields, half_width_mm / (4 * column_spacing), 1)
        averaged = fields[..., :3] / jnp.where(band, fields[..., 3], 1)[..., None]
        update = (weight[..., None] * (averaged - curvature)).astype(curvature.dtype)
        return curvature + jnp.where(band[..., None], update, 0)

    usable = jnp.any(seam) & jnp.isfinite(row_spacing) & jnp.isfinite(column_spacing)
    return jax.lax.cond(usable, smooth, lambda _: curvature, operand=None)


def curvature_components_jax(geometry):
    """Return k11, k12, and k22 in mm⁻¹ from the prepared tangent geometry."""
    tensor = geometry['curvature_tensor']
    return jnp.stack((tensor[..., 0, 0], tensor[..., 0, 1], tensor[..., 1, 1]), axis=-1).astype(jnp.float32)


@partial(jax.jit, static_argnames=('half_width_mm',))
def surface_curvature_jax(points, valid, native, bounds, *, half_width_mm):
    if min(valid.shape) < 3:
        return jnp.zeros((*valid.shape, 3), jnp.float32), jnp.zeros_like(valid)
    geometry = prepare_local_geometry_jax(points, valid)
    support = geometry['valid']
    curvature = smooth_surface_curvature_jax(
        curvature_components_jax(geometry), support, points, valid, native, bounds, half_width_mm)
    return curvature, support


def background_residual_jax(rgb, encoded_st, curvature, weights):
    """Predict Background from fixed Fourier coordinates and smoothed curvature."""
    layers, mean, scale = weights
    features = jnp.concatenate((encoded_st, (curvature - mean) / scale), axis=-1)
    return rgb - jax.nn.sigmoid(logits(layers, features))


def _predict_mlp(colors, st, curvature, support, method, parameters):
    weights, biases, mean, scale = parameters
    features = [colors]
    valid = jnp.ones(colors.shape[:2], dtype=bool)
    if method in ('mlp5', 'mlp8'):
        features.append(st.astype(colors.dtype))
        valid &= jnp.all((st >= 0) & (st <= 1), axis=-1)
    if method in ('mlp6', 'mlp8'):
        features.append(curvature)
        valid &= support & jnp.isfinite(curvature).all(axis=-1)
    normalized = (jnp.concatenate(features, axis=-1) - mean) / scale
    zero = normalized.at[..., :3].set(-mean[:3] / scale[:3])

    def evaluate(values):
        for weight, bias in zip(weights[:-1], biases[:-1], strict=True):
            values = jnp.tanh(values @ weight + bias)
        return values @ weights[-1] + biases[-1]

    slopes = evaluate(normalized) - evaluate(zero)
    valid &= jnp.isfinite(normalized).all(axis=-1) & jnp.isfinite(slopes).all(axis=-1)
    return slopes, valid


def slope_evidence_jax(colors, photo, st, curvature, support, method, parameters, radii,
                       trusted=None, trusted_confidence=1.):
    """Evaluate the normal model and apply zero-color and trusted no-contact priors."""
    photo = photo & jnp.isfinite(colors).all(axis=-1)
    if method == 'table':
        slopes, _, confidence = lookup_slopes_jax(jnp.where(photo[..., None], colors, 0), *parameters, photo)
        model_valid = photo
    else:
        slopes, model_valid = _predict_mlp(colors, st, curvature, support, method, parameters)
        model_valid &= photo
        confidence = None
    attenuation, zero_slope = signed_color_protection_factors(colors, *radii, array_module=jnp)
    prior = photo & zero_slope
    if trusted is not None:
        trusted = photo & trusted
        prior |= trusted
    slopes = jnp.where((model_valid & ~prior)[..., None], slopes * attenuation[..., None], 0)
    if confidence is not None:
        confidence = jnp.where(photo & zero_slope, 1., confidence)
        if trusted is not None:
            confidence = jnp.where(trusted, jnp.maximum(confidence, trusted_confidence), confidence)
    return slopes, confidence, model_valid, prior, model_valid | prior, photo


@partial(jax.jit, static_argnames=('method', 'radii', 'linear_solver', 'max_iterations'))
def reconstruct_residual_grid_jax(points, valid, colors, photo, st, trusted, parameters, *,
                                  method, radii, trusted_confidence, no_contact_lambda, screened_lambda,
                                  atol, btol, max_iterations, linear_solver):
    """Reconstruct a prepared H×W material grid on the input arrays' device."""
    geometry = prepare_local_geometry_jax(points, valid)
    curvature = curvature_components_jax(geometry)
    slopes, confidence, model_valid, prior, equations, photo = slope_evidence_jax(
        colors, photo, st, curvature, geometry['valid'], method, parameters, radii, trusted, trusted_confidence)
    output = solve_local_surface_jax(
        points, valid, geometry, slopes, equations, trusted,
        displacement_zero_lambda_per_mm2=no_contact_lambda, screened_poisson_lambda_per_mm2=screened_lambda,
        lsmr_atol=atol, lsmr_btol=btol, lsmr_max_iterations=max_iterations, linear_solver=linear_solver)
    output.update(confidence=confidence, model_valid_mask=model_valid, prior_valid_mask=prior,
                  equation_valid_mask=equations, photometric_valid_mask=photo, trusted_no_contact_mask=trusted)
    return output
