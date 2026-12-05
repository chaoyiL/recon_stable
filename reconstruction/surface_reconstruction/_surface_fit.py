"""Fast interior trust-region steps for the surface's robust least-squares fit."""

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, lapack, norm
from scipy.optimize import OptimizeResult


_EPS = np.finfo(float).eps
_ROUNDING_BOUND = np.sqrt(_EPS)


def _near_boundary(value: float, boundary: float) -> bool:
    return abs(value - boundary) <= _ROUNDING_BOUND * max(abs(value), abs(boundary))


def _soft_l1_cost(residual: np.ndarray, scale: float) -> float:
    rho = 2 * ((1 + (residual / scale) ** 2) ** 0.5 - 1)
    rho *= scale ** 2
    return 0.5 * np.sum(rho)


def _soft_l1_system(residual: np.ndarray, jacobian: np.ndarray, scale: float):
    t = 1 + (residual / scale) ** 2
    rho1 = t ** -0.5
    rho2 = -0.5 * t ** -1.5 / scale ** 2
    weight = rho1 + 2 * rho2 * residual ** 2
    weight[weight < _EPS] = _EPS
    weight **= 0.5
    return jacobian * weight[:, None], residual * (rho1 / weight)


def try_fit_interior(evaluate, x0, *, f_scale, max_nfev, ftol, xtol, gtol):
    """Try full Gauss–Newton steps for the unbounded soft-L1 trust-region fit.

    Return None if a damped step, rejection, or an unreliable normal equation
    requires SciPy's general solver to restart from x0.
    """
    x = x0.copy()
    if not np.isfinite(x).all():
        return None
    residual = evaluate(x)
    if not np.isfinite(residual).all():
        return None
    cost = _soft_l1_cost(residual, f_scale)
    if not np.isfinite(cost):
        return None
    radius = norm(x)
    if not np.isfinite(radius):
        return None
    if radius == 0:
        radius = 1.0
    nfev = 1
    status = None
    while True:
        jacobian, weighted_residual = _soft_l1_system(residual, evaluate(x, True), f_scale)
        if not np.isfinite(jacobian).all() or not np.isfinite(weighted_residual).all():
            return None
        gradient = jacobian.T @ weighted_residual
        if not np.isfinite(gradient).all():
            return None
        gradient_norm = norm(gradient, np.inf)
        if _near_boundary(gradient_norm, gtol):
            return None
        if gradient_norm < gtol:
            status = 1
        if status is not None or nfev == max_nfev:
            return OptimizeResult(x=x, cost=cost, nfev=nfev, status=status or 0,
                                  success=status is not None)

        normal_matrix = jacobian.T @ jacobian
        if not np.isfinite(normal_matrix).all():
            return None
        try:
            factor, lower = cho_factor(normal_matrix, lower=True, check_finite=False)
            rcond, info = lapack.dpocon(factor, norm(normal_matrix, 1), uplo='L')
            # Limit estimated roundoff amplification in the normal equations.
            if info != 0 or rcond <= _ROUNDING_BOUND:
                return None
            step = -cho_solve((factor, lower), gradient, check_finite=False)
        except LinAlgError:
            return None
        if not np.isfinite(step).all():
            return None
        step_norm = norm(step)
        # SciPy expands the radius only when a step exceeds 0.95 of it.
        if not np.isfinite(step_norm) or step_norm >= 0.95 * radius:
            return None
        jacobian_step = jacobian @ step
        predicted = -(0.5 * np.dot(jacobian_step, jacobian_step) + np.dot(step, gradient))
        if not np.isfinite(predicted) or predicted <= 0:
            return None
        next_x = x + step
        next_residual = evaluate(next_x)
        nfev += 1
        if not np.isfinite(next_residual).all():
            return None
        next_cost = _soft_l1_cost(next_residual, f_scale)
        reduction = cost - next_cost
        ratio = reduction / predicted
        # A nonpositive reduction requires SciPy to retry a smaller step.
        if not np.isfinite(ratio) or reduction <= 0 or _near_boundary(ratio, 0.25):
            return None
        ftol_boundary = ftol * cost
        xtol_boundary = xtol * (xtol + norm(x))
        if _near_boundary(reduction, ftol_boundary) or _near_boundary(step_norm, xtol_boundary):
            return None
        ftol_reached = reduction < ftol_boundary and ratio > 0.25
        xtol_reached = step_norm < xtol_boundary
        x, residual, cost = next_x, next_residual, next_cost
        if ftol_reached or xtol_reached:
            status = 4 if ftol_reached and xtol_reached else 2 if ftol_reached else 3
        elif ratio < 0.25:
            # This is SciPy TRF's radius update for a poorly predicted accepted step.
            radius = 0.25 * step_norm
