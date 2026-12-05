"""使用 7x5 带 5 个大定位圆的黑底白圆点标定板完成单目相机一键标定与独立验证。

坐标系与单位约定：
- 标定板坐标系：+X 沿 7 列方向向右，+Y 沿 5 行方向向下，Z = 0，单位 mm。
- 相机坐标系（OpenCV / IMAGE）：+X 向右，+Y 向下，+Z 向前，单位 mm。
- 默认流程：采集 20 张标定板图像（15 张参与内参拟合与异常帧剔除，5 张固定内参做 PnP 重投影与物理圆心距独立验证），
  完成后原子覆盖 YAML 报告和整体重建读取的 camera_params.npz。
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, replace
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import yaml

from calibrate.utils.coded_circle_board import (
    DEFAULT_BOARD_COLS,
    DEFAULT_BOARD_ROWS,
    DEFAULT_SPACING_MM,
    CodedCircleBoardConfig,
    LatestFrameGrabber,
    detect_coded_circle_board,
    draw_coded_board_overlay,
    make_coded_board_object_points,
    refine_circle_centers_fullres,
)
from utils.camera import open_camera
from utils.config import CameraConfig, ConfigError, load_config_sections, parse_camera_config
from utils.image_io import IMAGE_SUFFIXES, linear_rgb_to_tracking_bgr8, load_linear_image

MIN_CALIBRATION_VIEWS = 3
MAD_TO_SIGMA = 1.4826
DEFAULT_CALIBRATION_SAMPLES = 15
DEFAULT_VALIDATION_SAMPLES = 5
DEFAULT_SPLIT_SEED = 42
DEFAULT_MIN_REJECT_ERROR_PX = 0.35
DEFAULT_CALIBRATION_EXPOSURE = "auto"
DEFAULT_MANUAL_EXPOSURE = 400.0
EXPOSURE_PRESETS: tuple[float, ...] = (
    20.0,
    50.0,
    100.0,
    150.0,
    200.0,
    300.0,
    350.0,
    400.0,
    500.0,
    700.0,
    1000.0,
)
DEFAULT_IMAGES_DIR = "assets/mono_calib_images"
DEFAULT_YAML_OUTPUT = "assets/camera_calibration.yaml"
DEFAULT_CAMERA_PARAMS_OUTPUT = "reconstruction/surface_reconstruction/data/camera_params.npz"


@dataclass(frozen=True)
class CalibrationConfig:
    """单目标定板规格、采样划分、曝光、剔除策略与输出路径配置。"""

    board: CodedCircleBoardConfig
    calibration_samples: int
    validation_samples: int
    split_seed: int
    max_view_error_px: float | None
    outlier_sigma: float | None
    outlier_max_rounds: int
    fix_k3: bool
    rational_model: bool
    images_dir: Path
    output: Path
    camera_params_output: Path
    exposure: str | float = DEFAULT_CALIBRATION_EXPOSURE

    @property
    def total_samples(self) -> int:
        return self.calibration_samples + self.validation_samples

    @property
    def uses_auto_exposure(self) -> bool:
        return self.exposure == "auto"

    @property
    def rejects_outliers(self) -> bool:
        has_absolute = self.max_view_error_px is not None
        has_relative = self.outlier_sigma is not None and self.outlier_sigma > 0
        return self.outlier_max_rounds > 0 and (has_absolute or has_relative)


@dataclass(frozen=True)
class CalibrationFit:
    """单目相机内参标定（含异常帧剔除）结果。"""

    image_size: tuple[int, int]
    camera_matrix: np.ndarray
    distortion: np.ndarray
    calibration_rms: float
    reprojection_rms: float
    per_view_errors: tuple[float, ...]
    kept_indices: tuple[int, ...]
    rejected_indices: tuple[int, ...]
    rejected_errors_px: tuple[float, ...]
    outlier_rounds: int
    initial_calibration_count: int
    initial_calibration_rms: float
    initial_reprojection_rms: float
    outlier_threshold_px: float | None
    fix_k3: bool
    rational_model: bool


@dataclass(frozen=True)
class ValidationMetrics:
    """固定标定内参在独立留出验证集上的 PnP 重投影与物理尺度校验结果。"""

    view_indices: tuple[int, ...]
    per_view_reprojection_errors_px: tuple[float, ...]
    reprojection_rms_px: float
    max_point_error_px: float
    mean_spacing_x_mm: float
    mean_spacing_y_mm: float
    spacing_rmse_mm: float
    rvecs: tuple[np.ndarray, ...]
    tvecs: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class MonoCalibrationResult:
    """完整单目标定与留出验证结果。"""

    fit: CalibrationFit
    validation: ValidationMetrics | None
    total_samples: int
    split_seed: int
    calibration_view_indices: tuple[int, ...]
    validation_view_indices: tuple[int, ...]
    image_files: tuple[str, ...]


def _resolve_config_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else base_dir / path


def parse_exposure_setting(
    value: Any,
    *,
    field_name: str = "calibration.exposure",
) -> str | float:
    """解析标定专用曝光配置：支持 'auto' 或有限正数。"""
    if isinstance(value, str):
        text = value.strip()
        if text.lower() == "auto":
            return "auto"
        try:
            numeric = float(text)
        except ValueError as error:
            raise ConfigError(
                f"{field_name} 必须是 'auto' 或有限正数，收到 {value!r}"
            ) from error
        if not math.isfinite(numeric) or numeric <= 0:
            raise ConfigError(f"{field_name} 必须是 'auto' 或有限正数")
        return numeric
    if (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0
    ):
        return float(value)
    raise ConfigError(f"{field_name} 必须是 'auto' 或有限正数")


def _step_manual_exposure(current: float, direction: int) -> float:
    """沿硬件友好档位阶梯增减手动曝光值。"""
    if direction > 0:
        for preset in EXPOSURE_PRESETS:
            if preset > current + 1e-6:
                return preset
        return EXPOSURE_PRESETS[-1]
    for preset in reversed(EXPOSURE_PRESETS):
        if preset < current - 1e-6:
            return preset
    return EXPOSURE_PRESETS[0]


def parse_calibration_config(
    section: Mapping[str, Any],
    config_path: Path,
) -> CalibrationConfig:
    """解析 config.yaml 中的 calibration 配置段并校验所有约束。"""
    known = {
        "board_cols",
        "board_rows",
        "spacing_mm",
        "calibration_samples",
        "validation_samples",
        "split_seed",
        "max_view_error_px",
        "outlier_sigma",
        "outlier_max_rounds",
        "fix_k3",
        "rational_model",
        "exposure",
        "images_dir",
        "output",
        "camera_params_output",
    }
    unknown = set(section) - known
    if unknown:
        raise ConfigError(f"calibration 包含未知字段: {sorted(unknown)}")

    board_cols = section.get("board_cols", DEFAULT_BOARD_COLS)
    board_rows = section.get("board_rows", DEFAULT_BOARD_ROWS)
    spacing_mm = section.get("spacing_mm", DEFAULT_SPACING_MM)
    calibration_samples = section.get("calibration_samples", DEFAULT_CALIBRATION_SAMPLES)
    validation_samples = section.get("validation_samples", DEFAULT_VALIDATION_SAMPLES)
    split_seed = section.get("split_seed", DEFAULT_SPLIT_SEED)
    max_view_error_px = section.get("max_view_error_px", 1.0)
    outlier_sigma = section.get("outlier_sigma", 2.5)
    outlier_max_rounds = section.get("outlier_max_rounds", 5)
    fix_k3 = section.get("fix_k3", True)
    rational_model = section.get("rational_model", False)
    exposure = parse_exposure_setting(
        section.get("exposure", DEFAULT_CALIBRATION_EXPOSURE)
    )
    images_dir = section.get("images_dir", DEFAULT_IMAGES_DIR)
    output = section.get("output", DEFAULT_YAML_OUTPUT)
    camera_params_output = section.get(
        "camera_params_output", DEFAULT_CAMERA_PARAMS_OUTPUT
    )

    for name, value in (
        ("board_cols", board_cols),
        ("board_rows", board_rows),
        ("calibration_samples", calibration_samples),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConfigError(f"calibration.{name} 必须是正整数")
    if calibration_samples < MIN_CALIBRATION_VIEWS:
        raise ConfigError(
            f"calibration.calibration_samples 必须至少为 {MIN_CALIBRATION_VIEWS}"
        )
    for name, value in (
        ("validation_samples", validation_samples),
        ("split_seed", split_seed),
        ("outlier_max_rounds", outlier_max_rounds),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ConfigError(f"calibration.{name} 必须是非负整数")
    if (
        not isinstance(spacing_mm, Real)
        or isinstance(spacing_mm, bool)
        or not math.isfinite(float(spacing_mm))
        or float(spacing_mm) <= 0
    ):
        raise ConfigError("calibration.spacing_mm 必须是有限正数")

    try:
        board = CodedCircleBoardConfig(
            cols=board_cols,
            rows=board_rows,
            spacing_mm=float(spacing_mm),
        )
    except ValueError as error:
        raise ConfigError(str(error)) from error

    if max_view_error_px is not None:
        if (
            not isinstance(max_view_error_px, Real)
            or isinstance(max_view_error_px, bool)
            or not math.isfinite(float(max_view_error_px))
            or float(max_view_error_px) <= 0
        ):
            raise ConfigError("calibration.max_view_error_px 必须是有限正数或 null")
        max_view_error_px = float(max_view_error_px)

    if outlier_sigma is not None:
        if (
            not isinstance(outlier_sigma, Real)
            or isinstance(outlier_sigma, bool)
            or not math.isfinite(float(outlier_sigma))
            or float(outlier_sigma) < 0
        ):
            raise ConfigError("calibration.outlier_sigma 必须是有限非负数或 null")
        outlier_sigma = float(outlier_sigma)
        if outlier_sigma == 0:
            outlier_sigma = None

    for name, value in (("fix_k3", fix_k3), ("rational_model", rational_model)):
        if not isinstance(value, bool):
            raise ConfigError(f"calibration.{name} 必须是布尔值")

    for name, value in (
        ("images_dir", images_dir),
        ("output", output),
        ("camera_params_output", camera_params_output),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"calibration.{name} 必须是非空字符串")

    base_dir = config_path.parent
    return CalibrationConfig(
        board=board,
        calibration_samples=calibration_samples,
        validation_samples=validation_samples,
        split_seed=split_seed,
        max_view_error_px=max_view_error_px,
        outlier_sigma=outlier_sigma,
        outlier_max_rounds=outlier_max_rounds,
        fix_k3=fix_k3,
        rational_model=rational_model,
        images_dir=_resolve_config_path(images_dir, base_dir),
        output=_resolve_config_path(output, base_dir),
        camera_params_output=_resolve_config_path(camera_params_output, base_dir),
        exposure=exposure,
    )


def calculate_reprojection_errors(
    object_points: Sequence[np.ndarray],
    image_points: Sequence[np.ndarray],
    rotation_vectors: Sequence[np.ndarray],
    translation_vectors: Sequence[np.ndarray],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> tuple[list[float], float]:
    """计算每张图和全部圆心的 RMS 重投影误差（像素）。"""
    per_view: list[float] = []
    total_squared_error = 0.0
    total_points = 0

    for object_set, image_set, rotation, translation in zip(
        object_points,
        image_points,
        rotation_vectors,
        translation_vectors,
    ):
        projected, _ = cv2.projectPoints(
            object_set,
            rotation,
            translation,
            camera_matrix,
            distortion,
        )
        squared_error = float(
            cv2.norm(
                image_set.reshape(-1, 2),
                projected.reshape(-1, 2),
                cv2.NORM_L2SQR,
            )
        )
        point_count = len(object_set)
        per_view.append(float(np.sqrt(squared_error / point_count)))
        total_squared_error += squared_error
        total_points += point_count

    overall = float(np.sqrt(total_squared_error / total_points))
    return per_view, overall


def compute_outlier_threshold(
    errors: Sequence[float],
    max_error_px: float | None,
    outlier_sigma: float | None,
) -> float:
    """计算本轮剔除阈值：绝对上限与 median + σ×1.4826×MAD 中的较严者。"""
    threshold = math.inf
    if max_error_px is not None:
        threshold = float(max_error_px)
    if (
        outlier_sigma is not None
        and outlier_sigma > 0
        and len(errors) >= MIN_CALIBRATION_VIEWS
    ):
        values = np.asarray(errors, dtype=np.float64)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        if mad > 0:
            statistical = median + float(outlier_sigma) * MAD_TO_SIGMA * mad
            threshold = min(threshold, statistical)
    return threshold


def select_inlier_indices(
    errors: Sequence[float],
    *,
    max_error_px: float | None,
    outlier_sigma: float | None,
    min_keep: int = MIN_CALIBRATION_VIEWS,
) -> tuple[list[int], list[int], float]:
    """按阈值划分保留/剔除下标；剔除后至少保留 min_keep 帧。"""
    count = len(errors)
    if count == 0:
        return [], [], math.inf
    min_keep = min(count, max(MIN_CALIBRATION_VIEWS, min_keep))
    threshold = compute_outlier_threshold(errors, max_error_px, outlier_sigma)
    if not math.isfinite(threshold):
        return list(range(count)), [], threshold

    outliers = [index for index, error in enumerate(errors) if error > threshold]
    if not outliers:
        return list(range(count)), [], threshold

    inliers = [index for index in range(count) if index not in set(outliers)]
    if len(inliers) >= min_keep:
        return inliers, outliers, threshold

    ranked = sorted(range(count), key=lambda index: (errors[index], index))
    kept = ranked[:min_keep]
    kept_set = set(kept)
    rejected = [
        index
        for index in ranked[min_keep:]
        if errors[index] > threshold and index not in kept_set
    ]
    return sorted(kept), rejected, threshold


def split_calibration_validation_indices(
    total_count: int,
    calibration_samples: int,
    validation_samples: int,
    *,
    seed: int = DEFAULT_SPLIT_SEED,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """按固定随机种子将总样本划分为标定集与独立验证集，返回升序全局下标。"""
    if validation_samples == 0:
        if total_count < MIN_CALIBRATION_VIEWS:
            raise ValueError(
                f"至少需要 {MIN_CALIBRATION_VIEWS} 张有效图像，当前为 {total_count}"
            )
        return tuple(range(total_count)), ()

    min_required = MIN_CALIBRATION_VIEWS + 1
    if total_count < min_required:
        raise ValueError(
            f"启用验证集时至少需要 {min_required} 张有效图像，当前为 {total_count}"
        )

    target_total = calibration_samples + validation_samples
    if total_count >= target_total:
        val_count = validation_samples
    else:
        proportional = int(round(total_count * validation_samples / target_total))
        val_count = max(
            1,
            min(validation_samples, total_count - MIN_CALIBRATION_VIEWS, proportional),
        )

    perm = np.random.default_rng(seed).permutation(total_count)
    val_indices = tuple(sorted(int(i) for i in perm[:val_count]))
    calib_indices = tuple(sorted(int(i) for i in perm[val_count:]))
    return calib_indices, val_indices


def _camera_calibration_flags(*, fix_k3: bool, rational_model: bool) -> int:
    if rational_model:
        return cv2.CALIB_RATIONAL_MODEL
    if fix_k3:
        # 边缘采样稀疏时固定 k3=0，防止高阶 r^6 项在图像四角发散
        return cv2.CALIB_FIX_K3
    return 0


def calibrate_mono_with_outlier_rejection(
    object_points: Sequence[np.ndarray],
    image_points: Sequence[np.ndarray],
    image_size: tuple[int, int],
    *,
    calibration_indices: Sequence[int] | None = None,
    max_view_error_px: float | None = 1.0,
    outlier_sigma: float | None = 2.5,
    min_reject_error_px: float = DEFAULT_MIN_REJECT_ERROR_PX,
    outlier_max_rounds: int = 5,
    fix_k3: bool = True,
    rational_model: bool = False,
) -> CalibrationFit:
    """在标定集上执行单目内参拟合与迭代异常帧剔除。"""
    if len(object_points) != len(image_points):
        raise ValueError("object_points 与 image_points 数量必须一致")

    active = (
        list(range(len(image_points)))
        if calibration_indices is None
        else [int(i) for i in calibration_indices]
    )
    initial_count = len(active)
    if initial_count < MIN_CALIBRATION_VIEWS:
        raise ValueError(
            f"标定集至少需要 {MIN_CALIBRATION_VIEWS} 张图像，当前为 {initial_count}"
        )

    cam_flags = _camera_calibration_flags(
        fix_k3=fix_k3, rational_model=rational_model
    )
    rejects_outliers = outlier_max_rounds > 0 and (
        max_view_error_px is not None
        or (outlier_sigma is not None and outlier_sigma > 0)
    )
    reject_floor = (
        min(min_reject_error_px, max_view_error_px)
        if max_view_error_px is not None
        else min_reject_error_px
    )

    rejected_indices: list[int] = []
    rejected_errors: list[float] = []
    last_threshold: float | None = None
    rounds = 0
    camera_matrix: np.ndarray | None = None
    distortion: np.ndarray | None = None
    calibration_rms = 0.0
    per_view_errors: list[float] = []
    reprojection_rms = 0.0
    initial_calibration_rms = 0.0
    initial_reprojection_rms = 0.0

    while True:
        cur_obj = [object_points[i] for i in active]
        cur_img = [image_points[i] for i in active]
        rms, camera_matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
            cur_obj,
            cur_img,
            image_size,
            None,
            None,
            flags=cam_flags,
        )
        calibration_rms = float(rms)
        per_view_errors, reprojection_rms = calculate_reprojection_errors(
            cur_obj,
            cur_img,
            rvecs,
            tvecs,
            camera_matrix,
            distortion,
        )
        if rounds == 0:
            initial_calibration_rms = calibration_rms
            initial_reprojection_rms = reprojection_rms
        if not rejects_outliers or rounds >= outlier_max_rounds:
            break

        kept_local, rejected_local, threshold = select_inlier_indices(
            per_view_errors,
            max_error_px=max_view_error_px,
            outlier_sigma=outlier_sigma,
            min_keep=max(MIN_CALIBRATION_VIEWS, 6),
        )
        last_threshold = threshold if math.isfinite(threshold) else None
        # 高精度优质帧低于 reject_floor 时一律保留，避免 MAD 过小导致误删
        rejected_local = [
            i for i in rejected_local if per_view_errors[i] > reject_floor
        ]
        if not rejected_local:
            break

        rejected_set = set(rejected_local)
        kept_local = [i for i in range(len(active)) if i not in rejected_set]
        rounds += 1
        for local_idx in rejected_local:
            rejected_indices.append(active[local_idx])
            rejected_errors.append(per_view_errors[local_idx])
        active = [active[local_idx] for local_idx in kept_local]

    assert camera_matrix is not None and distortion is not None
    return CalibrationFit(
        image_size=image_size,
        camera_matrix=np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3),
        distortion=np.asarray(distortion, dtype=np.float64).reshape(-1),
        calibration_rms=calibration_rms,
        reprojection_rms=reprojection_rms,
        per_view_errors=tuple(per_view_errors),
        kept_indices=tuple(active),
        rejected_indices=tuple(rejected_indices),
        rejected_errors_px=tuple(rejected_errors),
        outlier_rounds=rounds,
        initial_calibration_count=initial_count,
        initial_calibration_rms=initial_calibration_rms,
        initial_reprojection_rms=initial_reprojection_rms,
        outlier_threshold_px=last_threshold,
        fix_k3=fix_k3,
        rational_model=rational_model,
    )


def evaluate_validation_views(
    object_points: Sequence[np.ndarray],
    image_points: Sequence[np.ndarray],
    validation_indices: Sequence[int],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    board: CodedCircleBoardConfig,
) -> ValidationMetrics:
    """固定内参在独立验证图上求解 PnP 位姿，统计重投影误差与射线交平面物理圆心距。"""
    if not validation_indices:
        raise ValueError("validation_indices 必须包含至少一张验证图")

    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)

    per_view_rms: list[float] = []
    rvecs: list[np.ndarray] = []
    tvecs: list[np.ndarray] = []
    dx_list: list[np.ndarray] = []
    dy_list: list[np.ndarray] = []
    total_sq_error = 0.0
    total_points = 0
    max_point_error = 0.0

    for idx in validation_indices:
        obj = np.ascontiguousarray(object_points[idx], dtype=np.float64).reshape(-1, 3)
        img = np.ascontiguousarray(image_points[idx], dtype=np.float64).reshape(-1, 2)
        ok, rvec, tvec = cv2.solvePnP(
            obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP
        )
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(
                obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE
            )
        if not ok:
            raise RuntimeError(f"验证图 #{idx + 1} PnP 位姿求解失败")

        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        diff = projected.reshape(-1, 2) - img
        sq_errs = np.sum(diff**2, axis=1)
        pt_errs = np.sqrt(sq_errs)

        per_view_rms.append(float(np.sqrt(np.mean(sq_errs))))
        max_point_error = max(max_point_error, float(np.max(pt_errs)))
        total_sq_error += float(np.sum(sq_errs))
        total_points += len(obj)
        rvecs.append(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        tvecs.append(np.asarray(tvec, dtype=np.float64).reshape(3, 1))

        # 将验证图去畸变射线与估计标定板平面求交，检验 25 mm 物理圆心距还原一致性
        R, _ = cv2.Rodrigues(rvec)
        normal = R[:, 2]
        translation = tvec.reshape(3)
        undist = cv2.undistortPoints(
            img.reshape(-1, 1, 2), K, dist
        ).reshape(-1, 2)
        rays = np.column_stack((undist, np.ones(len(undist), dtype=np.float64)))
        denom = rays @ normal
        if np.all(np.abs(denom) > 1e-6):
            lam = float(normal @ translation) / denom
            if np.all(lam > 0.0):
                xyz = (rays * lam[:, None]).reshape(board.rows, board.cols, 3)
                dx_list.append(np.linalg.norm(np.diff(xyz, axis=1), axis=2).ravel())
                dy_list.append(np.linalg.norm(np.diff(xyz, axis=0), axis=2).ravel())

    overall_rms = float(np.sqrt(total_sq_error / total_points))
    if dx_list and dy_list:
        all_dx = np.concatenate(dx_list)
        all_dy = np.concatenate(dy_list)
        all_spacings = np.concatenate((all_dx, all_dy))
        mean_dx = float(np.mean(all_dx))
        mean_dy = float(np.mean(all_dy))
        spacing_rmse = float(
            np.sqrt(np.mean((all_spacings - float(board.spacing_mm)) ** 2))
        )
    else:
        mean_dx = mean_dy = spacing_rmse = math.nan

    return ValidationMetrics(
        view_indices=tuple(int(i) for i in validation_indices),
        per_view_reprojection_errors_px=tuple(per_view_rms),
        reprojection_rms_px=overall_rms,
        max_point_error_px=max_point_error,
        mean_spacing_x_mm=mean_dx,
        mean_spacing_y_mm=mean_dy,
        spacing_rmse_mm=spacing_rmse,
        rvecs=tuple(rvecs),
        tvecs=tuple(tvecs),
    )


def run_mono_calibration_and_validation(
    object_points: Sequence[np.ndarray],
    image_points: Sequence[np.ndarray],
    image_size: tuple[int, int],
    config: CalibrationConfig,
    *,
    image_files: Sequence[str] = (),
) -> MonoCalibrationResult:
    """按配置划分 15 张标定 + 5 张验证，执行内参拟合与独立验证。"""
    total_count = len(image_points)
    calib_indices, val_indices = split_calibration_validation_indices(
        total_count,
        config.calibration_samples,
        config.validation_samples,
        seed=config.split_seed,
    )
    fit = calibrate_mono_with_outlier_rejection(
        object_points,
        image_points,
        image_size,
        calibration_indices=calib_indices,
        max_view_error_px=config.max_view_error_px,
        outlier_sigma=config.outlier_sigma,
        outlier_max_rounds=config.outlier_max_rounds,
        fix_k3=config.fix_k3,
        rational_model=config.rational_model,
    )
    validation = (
        evaluate_validation_views(
            object_points,
            image_points,
            val_indices,
            fit.camera_matrix,
            fit.distortion,
            config.board,
        )
        if val_indices
        else None
    )
    return MonoCalibrationResult(
        fit=fit,
        validation=validation,
        total_samples=total_count,
        split_seed=config.split_seed,
        calibration_view_indices=calib_indices,
        validation_view_indices=val_indices,
        image_files=tuple(image_files),
    )


def save_camera_params_npz(
    npz_path: Path,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> Path:
    """原子覆盖整体重建读取的 camera_params.npz（camera_matrix 3x3、dist_coeffs 1D float64）。"""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=npz_path.parent,
            prefix=f".{npz_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            np.savez(stream, camera_matrix=K, dist_coeffs=dist)
        os.replace(temporary_path, npz_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return npz_path


def save_calibration(
    yaml_path: Path,
    npz_path: Path,
    board: CodedCircleBoardConfig,
    result: MonoCalibrationResult,
) -> tuple[Path, Path]:
    """原子覆盖单目标定 YAML 报告与 camera_params.npz。"""
    fit = result.fit
    validation = result.validation
    data: dict[str, Any] = {
        "coordinate_system": "IMAGE (+X right, +Y down, +Z forward, monocular camera optical center)",
        "units": "mm",
        "image_width": fit.image_size[0],
        "image_height": fit.image_size[1],
        "board": {
            "type": "coded_symmetric_circles",
            "cols": board.cols,
            "rows": board.rows,
            "spacing_mm": float(board.spacing_mm),
            "large_dots": [list(rc) for rc in sorted(board.large_dots)],
        },
        "distortion_model": {
            "fix_k3": fit.fix_k3,
            "rational_model": fit.rational_model,
        },
        "split": {
            "total_samples": result.total_samples,
            "calibration_sample_count": len(result.calibration_view_indices),
            "validation_sample_count": len(result.validation_view_indices),
            "split_seed": result.split_seed,
            "calibration_view_indices": list(result.calibration_view_indices),
            "validation_view_indices": list(result.validation_view_indices),
            "image_files": list(result.image_files),
        },
        "sample_count": len(fit.kept_indices),
        "initial_sample_count": fit.initial_calibration_count,
        "rejected_sample_count": len(fit.rejected_indices),
        "kept_view_indices": list(fit.kept_indices),
        "rejected_view_indices": list(fit.rejected_indices),
        "rejected_view_errors_px": list(fit.rejected_errors_px),
        "outlier_rounds": fit.outlier_rounds,
        "outlier_threshold_px": fit.outlier_threshold_px,
        "initial_calibration_rms": fit.initial_calibration_rms,
        "initial_reprojection_rms_px": fit.initial_reprojection_rms,
        "calibration_rms": fit.calibration_rms,
        "reprojection_rms_px": fit.reprojection_rms,
        "per_view_errors_px": list(fit.per_view_errors),
        "validation": (
            {
                "sample_count": len(validation.view_indices),
                "view_indices": list(validation.view_indices),
                "reprojection_rms_px": validation.reprojection_rms_px,
                "max_point_error_px": validation.max_point_error_px,
                "per_view_errors_px": list(validation.per_view_reprojection_errors_px),
                "backprojected_spacing_x_mm": validation.mean_spacing_x_mm,
                "backprojected_spacing_y_mm": validation.mean_spacing_y_mm,
                "spacing_rmse_mm": validation.spacing_rmse_mm,
            }
            if validation is not None
            else None
        ),
        "camera_matrix": fit.camera_matrix.tolist(),
        "distortion_coefficients": fit.distortion.reshape(-1).tolist(),
    }

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    K = np.asarray(fit.camera_matrix, dtype=np.float64).reshape(3, 3)
    dist = np.asarray(fit.distortion, dtype=np.float64).reshape(-1)
    tmp_yaml: Path | None = None
    tmp_npz: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=yaml_path.parent,
            prefix=f".{yaml_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as yaml_stream:
            tmp_yaml = Path(yaml_stream.name)
            yaml.safe_dump(data, yaml_stream, allow_unicode=True, sort_keys=False)

        with tempfile.NamedTemporaryFile(
            dir=npz_path.parent,
            prefix=f".{npz_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as npz_stream:
            tmp_npz = Path(npz_stream.name)
            np.savez(npz_stream, camera_matrix=K, dist_coeffs=dist)

        os.replace(tmp_yaml, yaml_path)
        tmp_yaml = None
        os.replace(tmp_npz, npz_path)
        tmp_npz = None
    finally:
        if tmp_yaml is not None:
            tmp_yaml.unlink(missing_ok=True)
        if tmp_npz is not None:
            tmp_npz.unlink(missing_ok=True)

    _check_surface_config_resolution(npz_path, fit.image_size)
    return yaml_path, npz_path


def _check_surface_config_resolution(
    npz_path: Path,
    image_size: tuple[int, int],
) -> None:
    """检查相邻的 surface_reconstruction/config.json 分辨率声明并在不一致时提示。"""
    surface_config = npz_path.parent.parent / "config.json"
    if not surface_config.is_file():
        return
    try:
        payload = json.loads(surface_config.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return
    configured = payload.get("image_size")
    if isinstance(configured, list) and len(configured) == 2:
        if (int(configured[0]), int(configured[1])) != image_size:
            print(
                f"提示: {surface_config} 中的 image_size={configured} "
                f"与本次标定分辨率 {list(image_size)} 存在差异，请按需同步。",
                file=sys.stderr,
            )


def _print_result_summary(
    result: MonoCalibrationResult,
    board: CodedCircleBoardConfig,
    yaml_path: Path,
    npz_path: Path,
) -> None:
    fit = result.fit
    val = result.validation
    print("\n================ 单目标定完成 ================")
    print(
        f"总计图像: {result.total_samples} 张 "
        f"（标定集 {len(result.calibration_view_indices)} 张 / "
        f"验证集 {len(result.validation_view_indices)} 张，seed={result.split_seed}）"
    )
    print(
        f"标定集统计: 初始 {fit.initial_calibration_count} 张，"
        f"保留 {len(fit.kept_indices)} 张，剔除 {len(fit.rejected_indices)} 张"
    )
    if fit.rejected_indices:
        rejected_desc = ", ".join(
            f"#{idx + 1} ({err:.4f} px)"
            for idx, err in zip(fit.rejected_indices, fit.rejected_errors_px)
        )
        print(f"剔除异常帧: {rejected_desc}")
    print(f"标定集 OpenCV RMS:  {fit.calibration_rms:.4f} px")
    print(f"标定集重投影 RMS:   {fit.reprojection_rms:.4f} px")
    calib_per_view = ", ".join(
        f"#{idx + 1}:{err:.3f}"
        for idx, err in zip(fit.kept_indices, fit.per_view_errors)
    )
    print(f"标定集逐图误差(px): {calib_per_view}")

    if val is not None:
        print(
            f"验证集重投影 RMS:   {val.reprojection_rms_px:.4f} px "
            f"(单点最大 {val.max_point_error_px:.4f} px)"
        )
        val_per_view = ", ".join(
            f"#{idx + 1}:{err:.3f}"
            for idx, err in zip(
                val.view_indices, val.per_view_reprojection_errors_px
            )
        )
        print(f"验证集逐图误差(px): {val_per_view}")
        print(
            f"验证集物理圆心距校验 (真值 {board.spacing_mm:g} mm): "
            f"dx={val.mean_spacing_x_mm:.3f} mm, "
            f"dy={val.mean_spacing_y_mm:.3f} mm, "
            f"RMSE={val.spacing_rmse_mm:.3f} mm"
        )

    K = fit.camera_matrix
    print(
        f"相机内参 ({fit.image_size[0]}x{fit.image_size[1]}): "
        f"fx={K[0, 0]:.6f}, fy={K[1, 1]:.6f}, "
        f"cx={K[0, 2]:.6f}, cy={K[1, 2]:.6f}"
    )
    print(f"畸变系数: {[round(float(v), 6) for v in fit.distortion.reshape(-1)]}")
    print(f"YAML 已覆盖保存: {yaml_path}")
    print(f"NPZ  已覆盖保存: {npz_path}")
    print("==============================================")


def _build_capture_preview(
    frame_bgr: np.ndarray,
    found: bool,
    corners: np.ndarray | None,
    board: CodedCircleBoardConfig,
    captured_count: int,
    config: CalibrationConfig,
    exposure_label: str,
    mean_luma: float,
    status_msg: str,
    min_display_width: int = 960,
    max_display_width: int = 1280,
) -> np.ndarray:
    """绘制单目实时预览画布与顶部状态栏（含当前曝光模式、亮度与操作提示）。"""
    width = frame_bgr.shape[1]
    if width < min_display_width:
        scale = min_display_width / width
    elif width > max_display_width:
        scale = max_display_width / width
    else:
        scale = 1.0
    if scale != 1.0:
        canvas = cv2.resize(
            frame_bgr, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR
        )
    else:
        canvas = frame_bgr.copy()

    draw_coded_board_overlay(canvas, found, corners, board, "BOARD", scale)

    banner_h = 88
    banner = np.zeros((banner_h, canvas.shape[1], 3), dtype=np.uint8)
    line1 = (
        f"Samples: {captured_count}/{config.total_samples} "
        f"({config.calibration_samples}+{config.validation_samples})   "
        f"Exp: {exposure_label} (Luma {mean_luma:.0f})   "
        f"{'READY (press P or SPACE)' if found else 'Align 7x5 board'}"
    )
    line2 = (
        "P/SPACE: capture  |  D: undo  |  A: auto/man exp  |  +/-: exp  |  "
        "ENTER: calib  |  Q: quit"
    )
    cv2.putText(
        banner,
        line1,
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 235, 0) if found else (0, 200, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        line2,
        (14, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    if status_msg:
        cv2.putText(
            banner,
            status_msg,
            (14, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (120, 235, 255),
            1,
            cv2.LINE_AA,
        )
    return np.vstack((banner, canvas))


def _show_verification_preview(
    frames_bgr: Sequence[np.ndarray],
    object_points: Sequence[np.ndarray],
    image_points: Sequence[np.ndarray],
    result: MonoCalibrationResult,
    max_display_width: int = 1440,
) -> None:
    """并排显示验证集原图重投影偏差（绿检测/红重投影）与去畸变直线网格效果。"""
    fit = result.fit
    val = result.validation
    if val is not None and val.view_indices:
        indices = list(val.view_indices)
        errors = list(val.per_view_reprojection_errors_px)
        rvecs = list(val.rvecs)
        tvecs = list(val.tvecs)
        tag = "VAL"
    else:
        indices = [fit.kept_indices[-1]]
        errors = [fit.per_view_errors[-1]]
        rvecs = []
        tvecs = []
        tag = "CAL"

    pos = 0
    window = "Mono Calibration Verification"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            global_idx = indices[pos]
            raw = frames_bgr[global_idx].copy()
            obs = image_points[global_idx].reshape(-1, 2)
            for u, v in obs:
                cv2.circle(raw, (int(round(u)), int(round(v))), 4, (0, 220, 0), 1, cv2.LINE_AA)
            if rvecs:
                proj, _ = cv2.projectPoints(
                    object_points[global_idx],
                    rvecs[pos],
                    tvecs[pos],
                    fit.camera_matrix,
                    fit.distortion,
                )
                for u, v in proj.reshape(-1, 2):
                    cv2.drawMarker(
                        raw,
                        (int(round(u)), int(round(v))),
                        (0, 0, 255),
                        cv2.MARKER_CROSS,
                        7,
                        1,
                        cv2.LINE_AA,
                    )

            undist = cv2.undistort(
                frames_bgr[global_idx], fit.camera_matrix, fit.distortion
            )
            h, w = undist.shape[:2]
            step = max(32, min(h, w) // 10)
            for y in range(step, h, step):
                cv2.line(undist, (0, y), (w - 1, y), (0, 255, 0), 1)
            for x in range(step, w, step):
                cv2.line(undist, (x, 0), (x, h - 1), (0, 255, 0), 1)

            sbs = np.hstack((raw, undist))
            scale = min(1.0, max_display_width / sbs.shape[1])
            if scale < 1.0:
                sbs = cv2.resize(
                    sbs, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )

            banner = np.zeros((58, sbs.shape[1], 3), dtype=np.uint8)
            header = (
                f"{tag} {pos + 1}/{len(indices)} (#{global_idx + 1})   "
                f"Reproj RMS: {errors[pos]:.4f} px   "
                f"Left: Raw (Green=Detected, Red=Reproj) | Right: Undistorted"
            )
            hint = "N/Right: next view   P/Left: prev view   Q/ESC/ENTER/SPACE: close"
            cv2.putText(
                banner, header, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA
            )
            cv2.putText(
                banner, hint, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA
            )
            cv2.imshow(window, np.vstack((banner, sbs)))

            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), ord("Q"), 27, 10, 13, ord(" ")):
                break
            if key in (ord("n"), ord("N"), 83, ord("d"), ord("D")):
                pos = (pos + 1) % len(indices)
            elif key in (ord("p"), ord("P"), 81, ord("a"), ord("A")):
                pos = (pos - 1) % len(indices)
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass


def _load_bgr_image(path: Path) -> np.ndarray:
    """统一读取 PNG/JPG 或仓库线性 RGB NPZ，返回用于标定板检测的 BGR8 图像。"""
    if path.suffix.lower() == ".npz":
        return linear_rgb_to_tracking_bgr8(load_linear_image(path))
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图像: {path}")
    return image


def _apply_config_overrides(
    config: CalibrationConfig,
    camera: CameraConfig,
    *,
    output: Path | None = None,
    camera_params_output: Path | None = None,
    images_dir: Path | None = None,
    calibration_samples: int | None = None,
    validation_samples: int | None = None,
    split_seed: int | None = None,
    cols: int | None = None,
    rows: int | None = None,
    spacing_mm: float | None = None,
    max_view_error_px: float | None = None,
    outlier_sigma: float | None = None,
    fix_k3: bool | None = None,
    rational_model: bool | None = None,
    device: int | None = None,
    width: int | None = None,
    height: int | None = None,
    exposure: str | float | None = None,
) -> tuple[CalibrationConfig, CameraConfig]:
    """应用命令行显式覆盖参数。"""
    board = CodedCircleBoardConfig(
        cols=config.board.cols if cols is None else cols,
        rows=config.board.rows if rows is None else rows,
        spacing_mm=config.board.spacing_mm if spacing_mm is None else float(spacing_mm),
    )
    resolved_max_err = (
        config.max_view_error_px
        if max_view_error_px is None
        else float(max_view_error_px)
    )
    if resolved_max_err is not None and (
        not math.isfinite(resolved_max_err) or resolved_max_err <= 0
    ):
        raise ConfigError("max_view_error_px 必须是有限正数")

    resolved_sigma = (
        config.outlier_sigma if outlier_sigma is None else float(outlier_sigma)
    )
    if resolved_sigma is not None:
        if not math.isfinite(resolved_sigma) or resolved_sigma < 0:
            raise ConfigError("outlier_sigma 必须是有限非负数")
        if resolved_sigma == 0:
            resolved_sigma = None

    resolved_exposure = (
        config.exposure
        if exposure is None
        else parse_exposure_setting(exposure, field_name="exposure")
    )

    updated_config = replace(
        config,
        board=board,
        calibration_samples=(
            config.calibration_samples
            if calibration_samples is None
            else calibration_samples
        ),
        validation_samples=(
            config.validation_samples
            if validation_samples is None
            else validation_samples
        ),
        split_seed=config.split_seed if split_seed is None else split_seed,
        max_view_error_px=resolved_max_err,
        outlier_sigma=resolved_sigma,
        fix_k3=config.fix_k3 if fix_k3 is None else fix_k3,
        rational_model=(
            config.rational_model if rational_model is None else rational_model
        ),
        images_dir=(
            config.images_dir
            if images_dir is None
            else images_dir.expanduser().resolve()
        ),
        output=(
            config.output if output is None else output.expanduser().resolve()
        ),
        camera_params_output=(
            config.camera_params_output
            if camera_params_output is None
            else camera_params_output.expanduser().resolve()
        ),
        exposure=resolved_exposure,
    )
    if updated_config.calibration_samples < MIN_CALIBRATION_VIEWS:
        raise ConfigError(
            f"calibration_samples 必须至少为 {MIN_CALIBRATION_VIEWS}"
        )
    if updated_config.validation_samples < 0:
        raise ConfigError("validation_samples 必须是非负整数")
    if updated_config.split_seed < 0:
        raise ConfigError("split_seed 必须是非负整数")

    updated_camera = replace(
        camera,
        device=camera.device if device is None else device,
        width=camera.width if width is None else width,
        height=camera.height if height is None else height,
    )
    return updated_config, updated_camera


def calibrate_from_image_dir(
    images_dir: str | Path,
    config_path: str | Path,
    *,
    output: Path | None = None,
    camera_params_output: Path | None = None,
    calibration_samples: int | None = None,
    validation_samples: int | None = None,
    split_seed: int | None = None,
    cols: int | None = None,
    rows: int | None = None,
    spacing_mm: float | None = None,
    max_view_error_px: float | None = None,
    outlier_sigma: float | None = None,
    fix_k3: bool | None = None,
    rational_model: bool | None = None,
    show_verify: bool = False,
) -> MonoCalibrationResult:
    """从指定图像目录离线检测 7x5 标定板，完成 15 标定 + 5 验证并覆盖输出结果。"""
    resolved_config_path = Path(config_path).expanduser().resolve()
    camera_section, calibration_section = load_config_sections(
        resolved_config_path,
        "camera",
        "calibration",
    )
    camera = parse_camera_config(camera_section)
    calibration_config = parse_calibration_config(
        calibration_section, resolved_config_path
    )
    calibration_config, _ = _apply_config_overrides(
        calibration_config,
        camera,
        output=output,
        camera_params_output=camera_params_output,
        calibration_samples=calibration_samples,
        validation_samples=validation_samples,
        split_seed=split_seed,
        cols=cols,
        rows=rows,
        spacing_mm=spacing_mm,
        max_view_error_px=max_view_error_px,
        outlier_sigma=outlier_sigma,
        fix_k3=fix_k3,
        rational_model=rational_model,
    )

    source_dir = Path(images_dir).expanduser().resolve()
    supported_suffixes = IMAGE_SUFFIXES | {".npz"}
    image_paths = sorted(
        p
        for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in supported_suffixes
    )
    if not image_paths:
        raise FileNotFoundError(f"目录下缺少可用标定图像: {source_dir}")

    board = calibration_config.board
    obj_template = make_coded_board_object_points(board)
    obj_pts: list[np.ndarray] = []
    img_pts: list[np.ndarray] = []
    frames_bgr: list[np.ndarray] = []
    used_files: list[str] = []
    image_size: tuple[int, int] | None = None

    for img_path in image_paths:
        frame_bgr = _load_bgr_image(img_path)
        size = (frame_bgr.shape[1], frame_bgr.shape[0])
        if image_size is None:
            image_size = size
        elif size != image_size:
            raise ValueError(
                f"图像分辨率不一致: {img_path.name} 为 {size}，期望 {image_size}"
            )
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        ok, corners = detect_coded_circle_board(gray, board, fast=False)
        if ok and corners is not None:
            obj_pts.append(obj_template.copy())
            img_pts.append(corners)
            frames_bgr.append(frame_bgr)
            used_files.append(img_path.name)
            print(f"[离线检测] {img_path.name}: OK")
        else:
            print(f"[离线检测] {img_path.name}: 跳过")

    if image_size is None or not obj_pts:
        raise RuntimeError(f"目录 {source_dir} 中缺少可识别的标定板图像")

    result = run_mono_calibration_and_validation(
        obj_pts,
        img_pts,
        image_size,
        calibration_config,
        image_files=used_files,
    )
    yaml_path, npz_path = save_calibration(
        calibration_config.output,
        calibration_config.camera_params_output,
        board,
        result,
    )
    _print_result_summary(result, board, yaml_path, npz_path)
    if show_verify:
        _show_verification_preview(frames_bgr, obj_pts, img_pts, result)
    return result


def run_camera_calibration(
    config_path: str | Path,
    *,
    output: Path | None = None,
    camera_params_output: Path | None = None,
    images_dir: Path | None = None,
    calibration_samples: int | None = None,
    validation_samples: int | None = None,
    split_seed: int | None = None,
    device: int | None = None,
    width: int | None = None,
    height: int | None = None,
    exposure: str | float | None = None,
    cols: int | None = None,
    rows: int | None = None,
    spacing_mm: float | None = None,
    max_view_error_px: float | None = None,
    outlier_sigma: float | None = None,
    fix_k3: bool | None = None,
    rational_model: bool | None = None,
    show_verify: bool = True,
) -> MonoCalibrationResult | None:
    """打开单目实时预览，按 P/空格 采集满 20 张后自动完成 15 标定 + 5 验证并覆盖保存。"""
    resolved_config_path = Path(config_path).expanduser().resolve()
    try:
        camera_section, calibration_section = load_config_sections(
            resolved_config_path,
            "camera",
            "calibration",
        )
        camera = parse_camera_config(camera_section)
        calibration_config = parse_calibration_config(
            calibration_section, resolved_config_path
        )
        calibration_config, camera = _apply_config_overrides(
            calibration_config,
            camera,
            output=output,
            camera_params_output=camera_params_output,
            images_dir=images_dir,
            calibration_samples=calibration_samples,
            validation_samples=validation_samples,
            split_seed=split_seed,
            cols=cols,
            rows=rows,
            spacing_mm=spacing_mm,
            max_view_error_px=max_view_error_px,
            outlier_sigma=outlier_sigma,
            fix_k3=fix_k3,
            rational_model=rational_model,
            device=device,
            width=width,
            height=height,
            exposure=exposure,
        )
    except ConfigError as error:
        print(f"配置错误: {error}", file=sys.stderr)
        sys.exit(2)

    use_auto_exposure = calibration_config.uses_auto_exposure
    manual_exposure = (
        DEFAULT_MANUAL_EXPOSURE
        if use_auto_exposure
        else float(calibration_config.exposure)
    )
    try:
        cap = open_camera(
            camera.device,
            manual_exposure,
            camera.white_balance_temperature,
            camera.width,
            camera.height,
            fourcc=camera.fourcc,
            backlight_compensation=camera.backlight_compensation,
            auto_exposure=use_auto_exposure,
        )
    except RuntimeError as error:
        print(error, file=sys.stderr)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(10 if use_auto_exposure else 5):
        cap.read()

    grabber = LatestFrameGrabber(cap)
    board = calibration_config.board
    save_dir = calibration_config.images_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    # 清理上一轮单目标定图像，保持目录文件与本次标定样本一一对应
    for old_file in save_dir.glob("img_*.png"):
        old_file.unlink()

    obj_template = make_coded_board_object_points(board)
    obj_pts: list[np.ndarray] = []
    img_pts: list[np.ndarray] = []
    frames_bgr: list[np.ndarray] = []
    saved_files: list[Path] = []
    image_size: tuple[int, int] | None = None
    status_msg = ""
    last_seq = -1
    current_frame: np.ndarray | None = None
    found = False
    preview_corners: np.ndarray | None = None
    min_early_views = (
        MIN_CALIBRATION_VIEWS + 1
        if calibration_config.validation_samples > 0
        else MIN_CALIBRATION_VIEWS
    )

    exp_desc = "自动曝光 (V4L2=3)" if use_auto_exposure else f"手动曝光 ({manual_exposure:g})"
    print(
        f"已打开单目相机 /dev/video{camera.device}，曝光: {exp_desc}，标定板: "
        f"{board.cols}x{board.rows} 黑底白圆点（带 5 个大定位圆，圆心距 {board.spacing_mm:g} mm）"
    )
    print(
        f"目标采集 {calibration_config.total_samples} 张"
        f"（{calibration_config.calibration_samples} 张标定 + "
        f"{calibration_config.validation_samples} 张独立验证），拍满自动标定并覆盖结果。"
    )
    print(f"输出路径: {calibration_config.output} 与 {calibration_config.camera_params_output}")
    print(
        "按键: P 或 空格 拍摄 | A 切换自动/手动曝光 | +/- 增减曝光 | "
        "Enter 提前标定 | D 撤销 | Q/Esc 退出"
    )

    window = "Mono Camera Calibration"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    trigger_calibrate = False

    try:
        while True:
            seq, new_frame = grabber.read_latest(last_seq)
            if new_frame is not None:
                last_seq = seq
                current_frame = new_frame
                current_size = (current_frame.shape[1], current_frame.shape[0])
                if image_size is None:
                    image_size = current_size
                elif current_size != image_size:
                    print("相机分辨率在采集过程中发生变化，终止标定", file=sys.stderr)
                    break

                gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
                found, preview_corners = detect_coded_circle_board(
                    gray, board, fast=True
                )
                exp_label = (
                    "AUTO" if use_auto_exposure else f"MAN {manual_exposure:g}"
                )
                preview = _build_capture_preview(
                    current_frame,
                    found,
                    preview_corners,
                    board,
                    len(obj_pts),
                    calibration_config,
                    exp_label,
                    float(np.mean(gray)),
                    status_msg,
                )
                cv2.imshow(window, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("已退出标定。")
                return None

            if key in (ord("a"), ord("A")):
                use_auto_exposure = not use_auto_exposure
                grabber.set_exposure(
                    auto=use_auto_exposure,
                    value=None if use_auto_exposure else manual_exposure,
                )
                status_msg = (
                    "Exposure: AUTO"
                    if use_auto_exposure
                    else f"Exposure: MANUAL {manual_exposure:g}"
                )
                print(
                    "已切换为自动曝光"
                    if use_auto_exposure
                    else f"已切换为手动曝光: {manual_exposure:g}"
                )
                continue

            if key in (ord("+"), ord("="), ord("]")):
                use_auto_exposure = False
                manual_exposure = _step_manual_exposure(manual_exposure, +1)
                grabber.set_exposure(auto=False, value=manual_exposure)
                status_msg = f"Exposure: MANUAL {manual_exposure:g}"
                print(f"手动曝光调亮至: {manual_exposure:g}")
                continue

            if key in (ord("-"), ord("_"), ord("[")):
                use_auto_exposure = False
                manual_exposure = _step_manual_exposure(manual_exposure, -1)
                grabber.set_exposure(auto=False, value=manual_exposure)
                status_msg = f"Exposure: MANUAL {manual_exposure:g}"
                print(f"手动曝光调暗至: {manual_exposure:g}")
                continue

            if key in (ord("d"), ord("D"), 8):
                if obj_pts:
                    obj_pts.pop()
                    img_pts.pop()
                    frames_bgr.pop()
                    removed_file = saved_files.pop()
                    removed_file.unlink(missing_ok=True)
                    status_msg = f"Undid last shot ({len(obj_pts)}/{calibration_config.total_samples})"
                    print(
                        f"已撤销上一张，当前剩余 "
                        f"{len(obj_pts)}/{calibration_config.total_samples} 张"
                    )
                continue

            if key in (ord("p"), ord("P"), ord(" ")):
                if current_frame is None:
                    continue
                shot_bgr = current_frame.copy()
                shot_gray = cv2.cvtColor(shot_bgr, cv2.COLOR_BGR2GRAY)

                if found and preview_corners is not None:
                    ok_full, corners_full = refine_circle_centers_fullres(
                        shot_gray, preview_corners, board
                    )
                else:
                    ok_full, corners_full = detect_coded_circle_board(
                        shot_gray, board, fast=False
                    )

                if not (ok_full and corners_full is not None):
                    status_msg = "Capture failed, hold board steady"
                    print("全分辨率识别失败，请拿稳标定板重试")
                    continue

                shot_idx = len(obj_pts)
                shot_path = save_dir / f"img_{shot_idx:02d}.png"
                cv2.imwrite(str(shot_path), shot_bgr)

                obj_pts.append(obj_template.copy())
                img_pts.append(corners_full)
                frames_bgr.append(shot_bgr)
                saved_files.append(shot_path)
                status_msg = (
                    f"Captured {len(obj_pts)}/{calibration_config.total_samples}"
                )
                print(
                    f"已拍摄第 {len(obj_pts)}/{calibration_config.total_samples} 张 -> "
                    f"{shot_path.name}"
                )

                if len(obj_pts) >= calibration_config.total_samples:
                    print(
                        f"已拍满 {calibration_config.total_samples} 张，"
                        "自动开始标定与验证..."
                    )
                    trigger_calibrate = True
                    break
                continue

            if key in (10, 13, ord("c"), ord("C")):
                if len(obj_pts) < min_early_views:
                    status_msg = f"Need >= {min_early_views} shots (now {len(obj_pts)})"
                    print(
                        f"当前仅 {len(obj_pts)} 张，至少需拍摄 {min_early_views} 张才可标定"
                    )
                    continue
                print(f"提前结束采集，共拍摄 {len(obj_pts)} 张，开始标定与验证...")
                trigger_calibrate = True
                break
    finally:
        grabber.stop()
        cap.release()
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass

    if not trigger_calibrate or image_size is None:
        return None

    result = run_mono_calibration_and_validation(
        obj_pts,
        img_pts,
        image_size,
        calibration_config,
        image_files=[p.name for p in saved_files],
    )
    yaml_path, npz_path = save_calibration(
        calibration_config.output,
        calibration_config.camera_params_output,
        board,
        result,
    )
    _print_result_summary(result, board, yaml_path, npz_path)

    if show_verify and frames_bgr:
        _show_verification_preview(frames_bgr, obj_pts, img_pts, result)
    return result
