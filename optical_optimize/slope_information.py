"""Local slope information from measured, per-channel power perturbations.

All geometry is in one Cartesian coordinate system. Positions are in mm, the
reference geometric normal is ``n0``, and each orthonormal tangent frame has
columns ``e1, e2``. The optical normal at zero slope is ``-n0``. RGB values,
perturbation responses and noise covariance must use the same observation and
color processing, with noise measured on individual online observations.
"""

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class SlopeJacobian:
    jacobian: NDArray[np.float64]  # (N, 3, 2), RGB per dimensionless slope
    cosines: NDArray[np.float64]  # (N, L), optical normal dot point-to-light unit vector
    valid_mask: NDArray[np.bool_]  # (N,), every contributing branch is usable
    geometry_valid_mask: NDArray[np.bool_]  # (N,), point normal and tangent frame valid
    branch_invalid_mask: NDArray[np.bool_]  # (N, L), uncertain or invalid active branch
    inactive_response_norm: NDArray[np.float64]  # (N, L), RGB norm for inactive channels
    inactive_mismatch_mask: NDArray[np.bool_]  # (N, L), exceeds supplied tolerance


@dataclass(frozen=True)
class ResponseRepeatability:
    mean: NDArray[np.float64]  # (N, L, 3)
    block_covariance: NDArray[np.float64]  # (N, L, 3, 3), covariance of one block
    standard_error_norm: NDArray[np.float64]  # (N, L), RGB norm of mean's uncertainty
    relative_block_spread: NDArray[np.float64]  # (N, L), relative to mean RGB norm
    signal_to_noise: NDArray[np.float64]  # (N, L), mean RGB norm / standard error norm


@dataclass(frozen=True)
class InformationScore:
    information: NDArray[np.float64]  # (N, 2, 2)
    minimum_eigenvalue: NDArray[np.float64]  # (N,), includes zero for rank loss
    maximum_eigenvalue: NDArray[np.float64]  # (N,)
    covariance_condition: NDArray[np.float64]  # (N,)
    valid_mask: NDArray[np.bool_]  # (N,), within reference area and scored
    full_rank_mask: NDArray[np.bool_]  # (N,), numerically full-rank information
    covariance_valid_mask: NDArray[np.bool_]  # (N,), SPD and numerically usable
    metrics: dict


def power_response(
    plus: ArrayLike,
    minus: ArrayLike,
    epsilon_plus: ArrayLike,
    epsilon_minus: ArrayLike,
) -> NDArray[np.float64]:
    """Return measured ``dc/dε`` of shape (N, L, 3).

    ``plus`` and ``minus`` are means of repeated observations for N matching
    material points and L independently controlled channels. The signed
    fractional optical power changes have shape (L,) or (N, L), and their
    difference must be positive. PWM fractions are an optical power proxy only
    when supported by a separate calibration or an explicitly stated assumption.
    Baseline drift correction, when needed, precedes this function.
    """
    plus = np.asarray(plus, dtype=np.float64)
    minus = np.asarray(minus, dtype=np.float64)
    if plus.ndim != 3 or plus.shape[-1] != 3 or minus.shape != plus.shape:
        raise ValueError("plus and minus must have the same shape (N, L, 3)")
    if not plus.shape[0] or not plus.shape[1]:
        raise ValueError("at least one material point and one channel are required")
    try:
        delta = np.broadcast_to(
            np.asarray(epsilon_plus, dtype=np.float64)
            - np.asarray(epsilon_minus, dtype=np.float64), plus.shape[:2]
        )
    except ValueError as exc:
        raise ValueError("power changes must broadcast to (N, L)") from exc
    if not np.all(np.isfinite(delta)) or np.any(delta <= 0):
        raise ValueError("epsilon_plus - epsilon_minus must be finite and positive")
    return (plus - minus) / delta[..., None]


def response_repeatability(block_responses: ArrayLike) -> ResponseRepeatability:
    """Summarize independently repeated power derivatives of shape (B, N, L, 3).

    Responses are calculated from complete, drift-corrected measurement blocks.
    Their sample covariance describes a single block, and its trace divided by
    B gives the squared RGB norm of the mean's standard error. Relative spread
    is undefined for zero signal; signal-to-noise is undefined for zero measured
    spread. These diagnostics assume independent blocks and do not remove noise
    bias from Fisher scores.
    """
    responses = np.asarray(block_responses, dtype=np.float64)
    if (responses.ndim != 4 or responses.shape[-1] != 3 or responses.shape[0] < 2
            or not responses.shape[1] or not responses.shape[2]):
        raise ValueError("block_responses must have shape (B, N, L, 3), B >= 2")
    mean = responses.mean(axis=0)
    centered = responses - mean
    covariance = np.einsum("bnlc,bnld->nlcd", centered, centered) / (len(responses) - 1)
    spread = np.sqrt(np.trace(covariance, axis1=-2, axis2=-1))
    error = spread / np.sqrt(len(responses))
    magnitude = np.linalg.norm(mean, axis=-1)
    relative_spread = np.divide(
        spread, magnitude, out=np.full_like(spread, np.nan), where=magnitude > 0
    )
    signal_to_noise = np.divide(
        magnitude, error, out=np.full_like(error, np.nan), where=error > 0
    )
    return ResponseRepeatability(mean, covariance, error, relative_spread, signal_to_noise)


def slope_jacobian(
    points_mm: ArrayLike,
    normals: ArrayLike,
    tangent_frames: ArrayLike,
    light_positions_mm: ArrayLike,
    power_derivatives: ArrayLike,
    active_mask: ArrayLike,
    uncertain_mask: ArrayLike,
    min_mu: float,
    *,
    inactive_response_tolerance: ArrayLike | None = None,
) -> SlopeJacobian:
    """Predict RGB derivatives with respect to two local slopes.

    Points and geometric normals are (N, 3), tangent frames are (N, 3, 2),
    channel positions are (L, 3), and measured fractional-power derivatives
    are (N, L, 3). Channels at one physical lamp may share a position.
    Geometry gives ``ω = (light - point) / distance`` and ``μ = -n0 · ω``;
    the returned Jacobian is ``sum_j g_j (ω_j.T @ E) / μ_j``. The sum assumes
    fixed position, visibility and light path and local Lambertian response.

    ``active_mask`` and ``uncertain_mask`` have shape (N, L). An inactive branch
    asserts a stable zero contribution; use uncertain for visibility or geometry
    boundaries. Active branches require μ > ``min_mu``; choose this positive
    threshold from geometric uncertainty. If supplied, the nonnegative inactive
    response tolerance is an RGB-vector norm broadcastable to (N, L); exceeding
    it makes the point invalid. Set it using measured response uncertainty.
    Invalid points produce NaN Jacobians and remain visible in the masks.
    """
    points = np.asarray(points_mm, dtype=np.float64)
    normal = np.asarray(normals, dtype=np.float64)
    frame = np.asarray(tangent_frames, dtype=np.float64)
    lights = np.asarray(light_positions_mm, dtype=np.float64)
    response = np.asarray(power_derivatives, dtype=np.float64)
    active = np.asarray(active_mask, dtype=bool)
    uncertain = np.asarray(uncertain_mask, dtype=bool)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("points_mm must have shape (N, 3), N > 0")
    n_points = len(points)
    if lights.ndim != 2 or lights.shape[1] != 3 or not len(lights):
        raise ValueError("light_positions_mm must have shape (L, 3), L > 0")
    shape = (n_points, len(lights))
    if normal.shape != (n_points, 3) or frame.shape != (n_points, 3, 2):
        raise ValueError("normals and tangent_frames must have shapes (N, 3) and (N, 3, 2)")
    if response.shape != (*shape, 3) or active.shape != shape or uncertain.shape != shape:
        raise ValueError("power_derivatives, active_mask and uncertain_mask must match (N, L)")
    if not np.isfinite(min_mu) or not 0 < min_mu < 1:
        raise ValueError("min_mu must be finite and in (0, 1)")

    gram = np.einsum("nca,ncb->nab", frame, frame)
    normal_projection = np.einsum("nc,nca->na", normal, frame)
    geometry_valid = (
        np.isfinite(points).all(axis=1)
        & np.isfinite(normal).all(axis=1)
        & np.isfinite(frame).all(axis=(1, 2))
        & (np.abs(np.linalg.norm(normal, axis=1) - 1) <= 1e-5)
        & np.all(np.abs(gram - np.eye(2)) <= 1e-5, axis=(1, 2))
        & np.all(np.abs(normal_projection) <= 1e-5, axis=1)
    )
    direction = lights[None, :, :] - points[:, None, :]
    distance = np.linalg.norm(direction, axis=-1)
    light_valid = np.isfinite(direction).all(axis=-1) & np.isfinite(distance) & (distance > 0)
    omega = np.divide(
        direction, distance[..., None], out=np.zeros_like(direction), where=light_valid[..., None]
    )
    mu = -np.einsum("nc,nlc->nl", normal, omega)
    mu = np.where(light_valid & geometry_valid[:, None], mu, np.nan)
    response_valid = np.isfinite(response).all(axis=-1)
    branch_invalid = uncertain | (active & (~light_valid | ~response_valid | ~(mu > min_mu)))

    inactive_norm = np.where(~active, np.linalg.norm(response, axis=-1), np.nan)
    inactive_mismatch = np.zeros(shape, dtype=bool)
    if inactive_response_tolerance is not None:
        try:
            tolerance = np.broadcast_to(np.asarray(inactive_response_tolerance, dtype=np.float64), shape)
        except ValueError as exc:
            raise ValueError("inactive_response_tolerance must broadcast to (N, L)") from exc
        if not np.all(np.isfinite(tolerance)) or np.any(tolerance < 0):
            raise ValueError("inactive_response_tolerance must be finite and nonnegative")
        inactive_mismatch = ~active & (~response_valid | (inactive_norm > tolerance))
        branch_invalid |= inactive_mismatch

    valid = geometry_valid & ~branch_invalid.any(axis=1)
    tangential = np.einsum("nlc,nca->nla", omega, frame)
    coefficients = np.divide(
        tangential, mu[..., None], out=np.zeros_like(tangential),
        where=(active & ~branch_invalid)[..., None],
    )
    contributions = np.where((active & response_valid)[..., None], response, 0.)
    jacobian = np.einsum("nlc,nla->nca", contributions, coefficients)
    jacobian[~valid] = np.nan
    return SlopeJacobian(
        jacobian, mu, valid, geometry_valid, branch_invalid, inactive_norm, inactive_mismatch
    )


def single_frame_covariance(frames: ArrayLike) -> NDArray[np.float64]:
    """Estimate per-point RGB covariance from frames with shape (K, N, 3).

    Each frame must represent the same material points and the same averaging or
    filtering as one online observation. The unbiased temporal covariance uses
    K-1, independent of any averaging used to estimate the power derivatives.
    A point with a nonfinite observation has a NaN covariance.
    """
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim != 3 or frames.shape[-1] != 3 or frames.shape[0] < 2 or not frames.shape[1]:
        raise ValueError("frames must have shape (K, N, 3), K >= 2 and N > 0")
    centered = frames - frames.mean(axis=0)
    return np.einsum("knc,knd->ncd", centered, centered) / (len(frames) - 1)


def difference_noise_covariance(
    current: ArrayLike, reference: ArrayLike, reference_frames: int
) -> NDArray[np.float64]:
    """Covariance of a current observation minus an independent reference mean.

    ``current`` and ``reference`` are single-observation covariance matrices
    ending in (3, 3). The reference consists of ``reference_frames`` independent
    frames. Shared and temporally correlated noise requires a separate model.
    """
    if isinstance(reference_frames, (bool, np.bool_)) or not isinstance(reference_frames, (int, np.integer)):
        raise ValueError("reference_frames must be a positive integer")
    if reference_frames < 1:
        raise ValueError("reference_frames must be a positive integer")
    current = np.asarray(current, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if current.shape[-2:] != (3, 3) or reference.shape[-2:] != (3, 3):
        raise ValueError("covariance matrices must end in (3, 3)")
    try:
        return current + reference / reference_frames
    except ValueError as exc:
        raise ValueError("current and reference covariance shapes must broadcast") from exc


def _weighted_percentile(values: NDArray, areas: NDArray, fraction: float) -> float:
    order = np.argsort(values)
    sorted_values = values[order]
    cumulative = np.cumsum(areas[order])
    index = np.searchsorted(cumulative, fraction * cumulative[-1], side="left")
    return float(sorted_values[min(index, len(sorted_values) - 1)])


def score_information(
    jacobian: ArrayLike,
    covariance: ArrayLike,
    areas_mm2: ArrayLike,
    valid_mask: ArrayLike,
    *,
    invalid_reasons: Mapping[str, ArrayLike] | None = None,
    covariance_rtol: float = 1e-12,
    information_rtol: float = 1e-12,
) -> InformationScore:
    """Calculate per-point Fisher information and reference-area diagnostics.

    ``jacobian`` is (N, 3, 2), ``covariance`` is (N, 3, 3) or (3, 3), and
    ``areas_mm2`` and ``valid_mask`` are (N,). Zero area lies outside the fixed
    reference domain. The covariance is the actual online observation covariance;
    use ``difference_noise_covariance`` when the reference is an independent
    frame mean. Covariances must be symmetric positive definite, with eigenvalue
    ratio above ``covariance_rtol``; no unmeasured noise floor is added.

    ``invalid_reasons`` maps labels such as saturation or weak response to masks
    of shape (N,) where True excludes the point. Reasons may overlap. Information
    eigenvalues include zero for singular responses. Percentiles and R_A use the
    scored area, and all exclusion and numerical-rank fractions use the fixed
    reference area. R_A is infinite for a numerically singular scored point.
    The inverse-CDF percentile returns the first value reaching the target area.
    """
    derivative = np.asarray(jacobian, dtype=np.float64)
    areas = np.asarray(areas_mm2, dtype=np.float64)
    selected = np.asarray(valid_mask, dtype=bool)
    if derivative.ndim != 3 or derivative.shape[1:] != (3, 2) or not len(derivative):
        raise ValueError("jacobian must have shape (N, 3, 2), N > 0")
    n_points = len(derivative)
    if areas.shape != (n_points,) or selected.shape != (n_points,):
        raise ValueError("areas_mm2 and valid_mask must have shape (N,)")
    if not np.all(np.isfinite(areas)) or np.any(areas < 0) or not areas.sum() > 0:
        raise ValueError("areas_mm2 must be finite, nonnegative and have a positive sum")
    if not (np.isfinite(covariance_rtol) and 0 <= covariance_rtol < 1):
        raise ValueError("covariance_rtol must be in [0, 1)")
    if not (np.isfinite(information_rtol) and 0 <= information_rtol < 1):
        raise ValueError("information_rtol must be in [0, 1)")
    try:
        noise = np.broadcast_to(np.asarray(covariance, dtype=np.float64), (n_points, 3, 3))
    except ValueError as exc:
        raise ValueError("covariance must have shape (3, 3) or (N, 3, 3)") from exc

    reference = areas > 0
    area_total = float(areas.sum())
    reason_fractions = {}
    for name, reason in (invalid_reasons or {}).items():
        reason = np.asarray(reason, dtype=bool)
        if reason.shape != (n_points,):
            raise ValueError(f"invalid reason {name!r} must have shape (N,)")
        reason_fractions[name] = float(areas[reason].sum() / area_total)
        selected = selected & ~reason

    covariance_valid = np.isfinite(noise).all(axis=(1, 2))
    # Compare symmetry relative to the covariance's own scale, including small
    # linear-RGB variances; an absolute tolerance could hide a malformed matrix.
    scale = np.max(np.abs(noise), axis=(1, 2))
    asymmetry = np.max(np.abs(noise - noise.transpose(0, 2, 1)), axis=(1, 2))
    covariance_valid &= asymmetry <= 1e-10 * scale
    indices = np.flatnonzero(covariance_valid)
    condition = np.full(n_points, np.nan)
    if len(indices):
        eigenvalues = np.linalg.eigvalsh(noise[indices])
        positive = eigenvalues[:, 0] > 0
        condition[indices[positive]] = eigenvalues[positive, -1] / eigenvalues[positive, 0]
        singular = (eigenvalues[:, 0] == 0) & (eigenvalues[:, -1] >= 0)
        condition[indices[singular]] = np.inf
        good = (eigenvalues[:, 0] > 0) & (eigenvalues[:, 0] > covariance_rtol * eigenvalues[:, -1])
        covariance_valid[indices[~good]] = False

    valid = reference & selected & covariance_valid & np.isfinite(derivative).all(axis=(1, 2))
    info = np.full((n_points, 2, 2), np.nan)
    minimum = np.full(n_points, np.nan)
    maximum = np.full(n_points, np.nan)
    full_rank = np.zeros(n_points, dtype=bool)
    indices = np.flatnonzero(valid)
    if len(indices):
        solved = np.linalg.solve(noise[indices], derivative[indices])
        matrices = np.einsum("nci,ncj->nij", derivative[indices], solved)
        matrices = (matrices + matrices.transpose(0, 2, 1)) / 2
        info[indices] = matrices
        eigenvalues = np.linalg.eigvalsh(matrices)
        minimum[indices] = np.maximum(eigenvalues[:, 0], 0)
        maximum[indices] = np.maximum(eigenvalues[:, 1], 0)
        full_rank[indices] = (maximum[indices] > 0) & (
            minimum[indices] > information_rtol * maximum[indices]
        )

    valid_area = float(areas[valid].sum())
    singular = valid & ~full_rank
    metrics = {
        "reference_area_mm2": area_total,
        "scored_area_fraction": valid_area / area_total,
        "unscored_area_fraction": 1 - valid_area / area_total,
        "covariance_invalid_area_fraction": float(areas[reference & ~covariance_valid].sum() / area_total),
        "singular_area_fraction": float(areas[singular].sum() / area_total),
        "full_rank_area_fraction": float(areas[full_rank].sum() / area_total),
        "invalid_reason_area_fraction": reason_fractions,
        "minimum_information": None,
        "information_p05": None,
        "information_p50": None,
        "information_p95": None,
        "rms_angle_bound_rad_scored": None,
        "covariance_rtol": covariance_rtol,
        "information_rtol": information_rtol,
    }
    if valid_area > 0:
        scores, weights = minimum[valid], areas[valid]
        metrics.update({
            "minimum_information": float(scores.min()),
            "information_p05": _weighted_percentile(scores, weights, .05),
            "information_p50": _weighted_percentile(scores, weights, .5),
            "information_p95": _weighted_percentile(scores, weights, .95),
        })
        if np.any(singular):
            metrics["rms_angle_bound_rad_scored"] = float("inf")
        else:
            trace_inverse = 1 / minimum[valid] + 1 / maximum[valid]
            metrics["rms_angle_bound_rad_scored"] = float(
                np.sqrt(np.sum(areas[valid] * trace_inverse) / valid_area)
            )
    return InformationScore(info, minimum, maximum, condition, valid, full_rank, covariance_valid, metrics)
