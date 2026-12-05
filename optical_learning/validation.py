"""Whole-image optical calibration splits and validation metrics."""

from dataclasses import dataclass
import math

import numpy as np

from calibrate.utils.norm_pipeline import CalibrationSettings
from utils.surface_geometry import local_slopes_to_normals


def split_calibration_images(keys: list[str], fraction: float) -> tuple[list[int], list[int]]:
    """Match the seeded optical-train split and keep at least two fitting images."""
    if len(keys) < 3 or len(set(keys)) != len(keys):
        raise ValueError('Whole-image validation requires at least three unique image keys')
    indices = np.argsort(keys)
    np.random.default_rng(42).shuffle(indices)
    count = min(len(keys) - 2, max(1, math.ceil(fraction * len(keys))))
    return indices[count:].tolist(), indices[:count].tolist()


def background_metrics(errors: list[tuple[str, np.ndarray]]) -> dict:
    """Summarize predicted minus observed linear RGB on all held-out background points."""
    images = []
    for key, error in errors:
        values = np.asarray(error, np.float64)
        if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
            raise ValueError(f'{key}: background validation requires finite (N, 3) RGB errors')
        images.append(dict(image_key=key, samples=len(values),
                           rgb_rmse=float(np.sqrt(np.mean(values ** 2))),
                           rgb_mae=float(np.mean(np.abs(values)))))
    combined = np.concatenate([error for _, error in errors], dtype=np.float64)
    channel_mse = np.mean(combined ** 2, axis=0)
    absolute = np.abs(combined)
    frame_rmse = np.array([row['rgb_rmse'] for row in images])
    return dict(
        sample_count=len(combined), rgb_rmse=float(np.sqrt(channel_mse.mean())),
        rgb_mae=float(np.mean(absolute)), rgb_abs_p95=float(np.percentile(absolute, 95, overwrite_input=True)),
        channel_rmse=np.sqrt(channel_mse).tolist(),
        channel_bias_pred_minus_obs=combined.mean(axis=0).tolist(),
        per_frame_rmse_mean=float(frame_rmse.mean()),
        per_frame_rmse_std=float(frame_rmse.std(ddof=1)) if len(frame_rmse) > 1 else None,
        images=images,
    )


@dataclass(frozen=True)
class NormalErrors:
    image_key: str
    angles: np.ndarray
    out_of_range: np.ndarray
    unsupported: np.ndarray


def normal_errors(
    image_key: str, slopes: np.ndarray, target_slopes: np.ndarray, reference_normals: np.ndarray,
    tangent_frames: np.ndarray, out_of_range: np.ndarray, supported: np.ndarray,
) -> NormalErrors:
    """Compare slopes as normals in their shared local tangent frames."""
    predicted, predicted_valid = local_slopes_to_normals(slopes, reference_normals, tangent_frames)
    actual, actual_valid = local_slopes_to_normals(target_slopes, reference_normals, tangent_frames)
    if not (predicted_valid & actual_valid).all():
        raise ValueError(f'{image_key}: validation contains invalid local normals')
    angles = np.degrees(np.arccos(np.clip(np.sum(predicted * actual, axis=-1), -1, 1)))
    return NormalErrors(image_key, angles, out_of_range, ~supported)


def _angle_metrics(angles: np.ndarray, out_of_range: np.ndarray, unsupported: np.ndarray) -> dict:
    return dict(
        sample_count=len(angles), rms_degrees=float(np.sqrt(np.mean(angles ** 2))),
        median_degrees=float(np.median(angles)), p95_degrees=float(np.percentile(angles, 95)),
        out_of_range_fraction=float(np.mean(out_of_range)), unsupported_fraction=float(np.mean(unsupported)),
    )


def background_false_slope_metrics(slopes: np.ndarray) -> dict:
    """Summarize predicted false-slope magnitude and tilt angle on held-out background points."""
    values = np.asarray(slopes, np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError('Background false-slope evaluation requires finite (N, 2) slopes')
    magnitude = np.linalg.norm(values, axis=-1)
    angles = np.degrees(np.arctan(magnitude))
    return dict(
        sample_count=int(len(magnitude)),
        slope_rms=float(np.sqrt(np.mean(magnitude ** 2))),
        slope_median=float(np.median(magnitude)),
        slope_p95=float(np.percentile(magnitude, 95)),
        angle_rms_degrees=float(np.sqrt(np.mean(angles ** 2))),
        angle_median_degrees=float(np.median(angles)),
        angle_p95_degrees=float(np.percentile(angles, 95)),
    )


def normal_metrics(errors: list[NormalErrors], settings: CalibrationSettings) -> dict:
    """Measure every held-out contact point and apply the configured gates per image."""
    thresholds = dict(rms_degrees=settings.validation_rms_degrees,
                      maximum_out_of_range_fraction=settings.maximum_out_of_range_fraction,
                      maximum_unsupported_fraction=settings.maximum_unsupported_fraction)
    images = []
    for error in errors:
        row = _angle_metrics(error.angles, error.out_of_range, error.unsupported)
        row['image_key'] = error.image_key
        row['passed'] = (row['rms_degrees'] <= thresholds['rms_degrees']
                         and row['out_of_range_fraction'] <= thresholds['maximum_out_of_range_fraction']
                         and row['unsupported_fraction'] <= thresholds['maximum_unsupported_fraction'])
        images.append(row)
    combined = _angle_metrics(np.concatenate([error.angles for error in errors]),
                              np.concatenate([error.out_of_range for error in errors]),
                              np.concatenate([error.unsupported for error in errors]))
    return dict(**combined, passed=all(row['passed'] for row in images), thresholds=thresholds,
                all_held_out_points_evaluated=True, images=images)
