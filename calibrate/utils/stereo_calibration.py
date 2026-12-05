"""双目相机标定（7x5 带 5 个大定位圆的黑底白圆点标定板）。

坐标系与单位约定：
- 标定板坐标系：+X 沿 7 列方向向右，+Y 沿 5 行方向向下，Z = 0，单位 mm。
- 大定位圆规范位置（0-indexed，row x col）：(0,2), (0,3), (2,0), (2,6), (4,3)，
  用于消除对称圆阵的 180° 旋转与镜像歧义，保证左右目与跨帧点编号严格一致。
- 相机坐标系（OpenCV / IMAGE）：+X 向右，+Y 向下，+Z 向前，单位 mm。
- 标定输入：未校正的左右原始图（ZED Mini V4L2 并排帧默认 4416x1242 -> 左右各 2208x1242）。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from calibrate.utils.camera_calibration import (
    MIN_CALIBRATION_VIEWS,
    calculate_reprojection_errors,
    select_inlier_indices,
)
from calibrate.utils.coded_circle_board import (
    CANONICAL_LARGE_DOTS,
    DEFAULT_BOARD_COLS,
    DEFAULT_BOARD_ROWS,
    DEFAULT_LARGE_DIAMETER_RATIO,
    DEFAULT_SPACING_MM,
    CodedCircleBoardConfig as StereoBoardConfig,
    LatestFrameGrabber,
    detect_coded_circle_board,
    draw_coded_board_overlay,
    make_coded_board_object_points as make_stereo_object_points,
    refine_circle_centers_fullres,
)


@dataclass(frozen=True)
class StereoCalibrationFit:
    """完整双目标定、立体校正及校正后极线验证结果。"""

    image_size: tuple[int, int]
    K_left: np.ndarray
    dist_left: np.ndarray
    K_right: np.ndarray
    dist_right: np.ndarray
    R: np.ndarray
    T_mm: np.ndarray
    E: np.ndarray
    F: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    roi_left: tuple[int, int, int, int]
    roi_right: tuple[int, int, int, int]
    baseline_mm: float
    left_reprojection_rms_px: float
    right_reprojection_rms_px: float
    stereo_rms_px: float
    per_view_left_errors_px: tuple[float, ...]
    per_view_right_errors_px: tuple[float, ...]
    kept_indices: tuple[int, ...]
    rejected_indices: tuple[int, ...]
    initial_sample_count: int
    epipolar_abs_dv_mean_px: float
    epipolar_abs_dv_rms_px: float
    epipolar_abs_dv_max_px: float
    triangulated_spacing_x_mm: float
    triangulated_spacing_y_mm: float


def _compute_rectified_verification(
    pts_left_list: list[np.ndarray],
    pts_right_list: list[np.ndarray],
    K_left: np.ndarray,
    dist_left: np.ndarray,
    K_right: np.ndarray,
    dist_right: np.ndarray,
    R1: np.ndarray,
    R2: np.ndarray,
    P1: np.ndarray,
    P2: np.ndarray,
    board: StereoBoardConfig,
) -> tuple[float, float, float, float, float]:
    """在校正像平面上验证极线垂直误差与三角化圆心间距（mm）。"""
    fx = float(P1[0, 0])
    fy = float(P1[1, 1])
    cx = float(P1[0, 2])
    cy = float(P1[1, 2])
    baseline_mm = abs(float(P2[0, 3]) / fx)

    all_dv: list[np.ndarray] = []
    dx_list: list[np.ndarray] = []
    dy_list: list[np.ndarray] = []

    for pts_l, pts_r in zip(pts_left_list, pts_right_list):
        rect_l = cv2.undistortPoints(pts_l, K_left, dist_left, R=R1, P=P1).reshape(-1, 2)
        rect_r = cv2.undistortPoints(pts_r, K_right, dist_right, R=R2, P=P2).reshape(-1, 2)
        all_dv.append(rect_l[:, 1] - rect_r[:, 1])

        disp = rect_l[:, 0] - rect_r[:, 0]
        if np.all(disp > 1.0):
            z = fx * baseline_mm / disp
            xyz = np.column_stack(
                ((rect_l[:, 0] - cx) * z / fx, (rect_l[:, 1] - cy) * z / fy, z)
            ).reshape(board.rows, board.cols, 3)
            dx_list.append(np.linalg.norm(np.diff(xyz, axis=1), axis=2).ravel())
            dy_list.append(np.linalg.norm(np.diff(xyz, axis=0), axis=2).ravel())

    dv_all = np.concatenate(all_dv)
    abs_dv = np.abs(dv_all)
    dx_mean = float(np.mean(np.concatenate(dx_list))) if dx_list else math.nan
    dy_mean = float(np.mean(np.concatenate(dy_list))) if dy_list else math.nan
    return (
        float(np.mean(abs_dv)),
        float(np.sqrt(np.mean(dv_all**2))),
        float(np.max(abs_dv)),
        dx_mean,
        dy_mean,
    )


def calibrate_stereo_with_outlier_rejection(
    object_points: list[np.ndarray],
    left_points: list[np.ndarray],
    right_points: list[np.ndarray],
    image_size: tuple[int, int],
    board: StereoBoardConfig,
    *,
    max_view_error_px: float | None = 1.0,
    outlier_sigma: float | None = 2.5,
    min_reject_error_px: float = 0.35,
    outlier_max_rounds: int = 5,
    fix_k3: bool = True,
    rational_model: bool = False,
) -> StereoCalibrationFit:
    """先单目剔除异常对，再联合双目标定与立体校正，并验证极线对齐与物理尺度。"""
    initial_count = len(object_points)
    if initial_count < MIN_CALIBRATION_VIEWS:
        raise ValueError(f"至少需要 {MIN_CALIBRATION_VIEWS} 组标定图像，当前为 {initial_count}")

    if rational_model:
        cam_flags = cv2.CALIB_RATIONAL_MODEL
    elif fix_k3:
        # 广角镜头边缘采样不足时固定 k3=0，防止 r^6 在四角发散导致 stereoRectify 异常缩放
        cam_flags = cv2.CALIB_FIX_K3
    else:
        cam_flags = 0
    active = list(range(initial_count))
    rejected: list[int] = []

    K_left = dist_left = K_right = dist_right = None
    left_errs: list[float] = []
    right_errs: list[float] = []
    left_rms = right_rms = 0.0

    for round_idx in range(outlier_max_rounds + 1):
        cur_obj = [object_points[i] for i in active]
        cur_l = [left_points[i] for i in active]
        cur_r = [right_points[i] for i in active]

        _, K_left, dist_left, rvecs_l, tvecs_l = cv2.calibrateCamera(
            cur_obj, cur_l, image_size, None, None, flags=cam_flags
        )
        _, K_right, dist_right, rvecs_r, tvecs_r = cv2.calibrateCamera(
            cur_obj, cur_r, image_size, None, None, flags=cam_flags
        )
        left_errs, left_rms = calculate_reprojection_errors(
            cur_obj, cur_l, rvecs_l, tvecs_l, K_left, dist_left
        )
        right_errs, right_rms = calculate_reprojection_errors(
            cur_obj, cur_r, rvecs_r, tvecs_r, K_right, dist_right
        )

        if round_idx >= outlier_max_rounds:
            break
        pair_errs = [max(el, er) for el, er in zip(left_errs, right_errs)]
        kept_local, rejected_local, _ = select_inlier_indices(
            pair_errs,
            max_error_px=max_view_error_px,
            outlier_sigma=outlier_sigma,
            min_keep=max(MIN_CALIBRATION_VIEWS, 6),
        )
        # 统计阈值过紧时不误杀高精度优质帧（重投影误差低于 min_reject_error_px 一律保留）
        rejected_local = [i for i in rejected_local if pair_errs[i] > min_reject_error_px]
        if not rejected_local:
            break
        rejected_set = set(rejected_local)
        kept_local = [i for i in range(len(active)) if i not in rejected_set]
        rejected.extend(active[i] for i in rejected_local)
        active = [active[i] for i in kept_local]

    assert K_left is not None and dist_left is not None
    assert K_right is not None and dist_right is not None

    kept_obj = [object_points[i] for i in active]
    kept_l = [left_points[i] for i in active]
    kept_r = [right_points[i] for i in active]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    stereo_flags = cv2.CALIB_USE_INTRINSIC_GUESS | cam_flags
    stereo_rms, K_left, dist_left, K_right, dist_right, R, T, E, F = cv2.stereoCalibrate(
        kept_obj,
        kept_l,
        kept_r,
        K_left,
        dist_left,
        K_right,
        dist_right,
        image_size,
        criteria=criteria,
        flags=stereo_flags,
    )

    R1, R2, P1, P2, Q, roi_l, roi_r = cv2.stereoRectify(
        K_left,
        dist_left,
        K_right,
        dist_right,
        image_size,
        R,
        T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0.0,
    )
    baseline_mm = float(np.linalg.norm(T))

    dv_mean, dv_rms, dv_max, dx_mm, dy_mm = _compute_rectified_verification(
        kept_l, kept_r, K_left, dist_left, K_right, dist_right, R1, R2, P1, P2, board
    )

    return StereoCalibrationFit(
        image_size=image_size,
        K_left=K_left,
        dist_left=dist_left,
        K_right=K_right,
        dist_right=dist_right,
        R=R,
        T_mm=T.reshape(3),
        E=E,
        F=F,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        roi_left=tuple(map(int, roi_l)),
        roi_right=tuple(map(int, roi_r)),
        baseline_mm=baseline_mm,
        left_reprojection_rms_px=left_rms,
        right_reprojection_rms_px=right_rms,
        stereo_rms_px=float(stereo_rms),
        per_view_left_errors_px=tuple(left_errs),
        per_view_right_errors_px=tuple(right_errs),
        kept_indices=tuple(active),
        rejected_indices=tuple(sorted(rejected)),
        initial_sample_count=initial_count,
        epipolar_abs_dv_mean_px=dv_mean,
        epipolar_abs_dv_rms_px=dv_rms,
        epipolar_abs_dv_max_px=dv_max,
        triangulated_spacing_x_mm=dx_mm,
        triangulated_spacing_y_mm=dy_mm,
    )


def save_stereo_calibration(
    out_dir: Path,
    board: StereoBoardConfig,
    fit: StereoCalibrationFit,
) -> tuple[Path, Path]:
    """原子保存 stereo_calibration.yaml 与 stereo_calibration.json（兼容 marker 实验格式）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = fit.image_size
    rect_cam = {
        "fx": float(fit.P1[0, 0]),
        "fy": float(fit.P1[1, 1]),
        "cx": float(fit.P1[0, 2]),
        "cy": float(fit.P1[1, 2]),
        "disto": [0.0, 0.0, 0.0, 0.0, 0.0],
        "width": w,
        "height": h,
    }
    rect_baseline_mm = abs(float(fit.P2[0, 3]) / float(fit.P1[0, 0]))

    payload: dict[str, Any] = {
        "coordinate_system": "IMAGE (+X right, +Y down, +Z forward, left rectified optical center)",
        "units": "mm",
        "resolution": [w, h],
        "board": {
            "type": "coded_symmetric_circles",
            "cols": board.cols,
            "rows": board.rows,
            "spacing_mm": float(board.spacing_mm),
            "large_dots": [list(rc) for rc in sorted(board.large_dots)],
        },
        "quality": {
            "initial_sample_count": fit.initial_sample_count,
            "kept_sample_count": len(fit.kept_indices),
            "kept_indices": list(fit.kept_indices),
            "rejected_indices": list(fit.rejected_indices),
            "left_reprojection_rms_px": fit.left_reprojection_rms_px,
            "right_reprojection_rms_px": fit.right_reprojection_rms_px,
            "stereo_rms_px": fit.stereo_rms_px,
            "epipolar_abs_dv_mean_px": fit.epipolar_abs_dv_mean_px,
            "epipolar_abs_dv_rms_px": fit.epipolar_abs_dv_rms_px,
            "epipolar_abs_dv_max_px": fit.epipolar_abs_dv_max_px,
            "triangulated_spacing_x_mm": fit.triangulated_spacing_x_mm,
            "triangulated_spacing_y_mm": fit.triangulated_spacing_y_mm,
        },
        "baseline_mm": rect_baseline_mm,
        "raw_baseline_mm": fit.baseline_mm,
        "rectified": {
            "left": rect_cam,
            "right": dict(rect_cam),
            "T_mm": [rect_baseline_mm, 0.0, 0.0],
            "roi_left": list(fit.roi_left),
            "roi_right": list(fit.roi_right),
        },
        "K_left": fit.K_left.tolist(),
        "dist_left": fit.dist_left.reshape(-1).tolist(),
        "K_right": fit.K_right.tolist(),
        "dist_right": fit.dist_right.reshape(-1).tolist(),
        "R": fit.R.tolist(),
        "T_mm": fit.T_mm.tolist(),
        "E": fit.E.tolist(),
        "F": fit.F.tolist(),
        "R1": fit.R1.tolist(),
        "R2": fit.R2.tolist(),
        "P1": fit.P1.tolist(),
        "P2": fit.P2.tolist(),
        "Q": fit.Q.tolist(),
    }

    yaml_path = out_dir / "stereo_calibration.yaml"
    tmp_yaml = yaml_path.with_suffix(".yaml.tmp")
    with tmp_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
    tmp_yaml.replace(yaml_path)

    json_path = out_dir / "stereo_calibration.json"
    tmp_json = json_path.with_suffix(".json.tmp")
    with tmp_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp_json.replace(json_path)

    return yaml_path, json_path


def load_stereo_calibration(path: Path) -> dict[str, Any]:
    """读取保存的 YAML 或 JSON 双目标定参数。"""
    with path.open("r", encoding="utf-8") as f:
        if path.suffix.lower() == ".json":
            return json.load(f)
        return yaml.safe_load(f)


def rectify_stereo_pair(
    left_raw: np.ndarray,
    right_raw: np.ndarray,
    calib: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """按标定参数将左右原始图校正为极线水平对齐的立体图对。"""
    w, h = map(int, calib["resolution"])
    K_l = np.asarray(calib["K_left"], dtype=np.float64)
    d_l = np.asarray(calib["dist_left"], dtype=np.float64)
    K_r = np.asarray(calib["K_right"], dtype=np.float64)
    d_r = np.asarray(calib["dist_right"], dtype=np.float64)
    R1 = np.asarray(calib["R1"], dtype=np.float64)
    R2 = np.asarray(calib["R2"], dtype=np.float64)
    P1 = np.asarray(calib["P1"], dtype=np.float64)
    P2 = np.asarray(calib["P2"], dtype=np.float64)

    map1_l, map2_l = cv2.initUndistortRectifyMap(K_l, d_l, R1, P1, (w, h), cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(K_r, d_r, R2, P2, (w, h), cv2.CV_32FC1)
    left_rect = cv2.remap(left_raw, map1_l, map2_l, cv2.INTER_LINEAR)
    right_rect = cv2.remap(right_raw, map1_r, map2_r, cv2.INTER_LINEAR)
    return left_rect, right_rect


def find_zed_v4l2_device() -> int:
    """自动查找 ZED 双目相机对应的最小 V4L2 视频设备号。"""
    sys_dir = Path("/sys/class/video4linux")
    matches: list[int] = []
    if sys_dir.exists():
        for entry in sorted(sys_dir.glob("video*")):
            name_file = entry / "name"
            if not name_file.exists():
                continue
            name = name_file.read_text(encoding="utf-8", errors="ignore").strip()
            if "ZED" in name.upper():
                try:
                    matches.append(int(entry.name.removeprefix("video")))
                except ValueError:
                    continue
    if matches:
        return min(matches)
    raise RuntimeError("请检查 ZED 双目相机 USB 3.0 连接，或使用 --device 手动指定视频设备号")


def open_stereo_camera(
    device: int | None,
    width: int = 4416,
    height: int = 1242,
) -> tuple[cv2.VideoCapture, int]:
    """打开 ZED 双目并排原始视频流（默认 HD2K 4416x1242）。"""
    dev = find_zed_v4l2_device() if device is None else device
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"打开双目相机失败: /dev/video{dev}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(5):
        cap.read()
    return cap, dev


def _build_preview(
    frame_sbs: np.ndarray,
    found_l: bool,
    corners_l: np.ndarray | None,
    found_r: bool,
    corners_r: np.ndarray | None,
    board: StereoBoardConfig,
    captured_count: int,
    target_samples: int,
    status_msg: str,
    max_display_width: int = 1600,
) -> np.ndarray:
    """先缩放到显示尺寸再绘制叠层，避免在 4416x1242 全分辨率图上做拷贝和重采样。"""
    scale = min(1.0, max_display_width / frame_sbs.shape[1])
    if scale < 1.0:
        sbs = cv2.resize(frame_sbs, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    else:
        sbs = frame_sbs.copy()

    half_disp = sbs.shape[1] // 2
    draw_coded_board_overlay(sbs[:, :half_disp], found_l, corners_l, board, "LEFT", scale)
    draw_coded_board_overlay(sbs[:, half_disp:], found_r, corners_r, board, "RIGHT", scale)

    banner_h = 68
    banner = np.zeros((banner_h, sbs.shape[1], 3), dtype=np.uint8)
    ready = found_l and found_r
    line1 = (
        f"Samples: {captured_count}/{target_samples}   "
        f"Both eyes: {'READY (press P to capture)' if ready else 'Align board in BOTH views'}"
    )
    line2 = "P: capture   ENTER: calibrate now   D: undo last   Q/ESC: quit"
    if status_msg:
        line2 = f"{status_msg}   |   {line2}"
    cv2.putText(
        banner,
        line1,
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 235, 0) if ready else (0, 200, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        line2,
        (16, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return np.vstack((banner, sbs))


def _show_rectified_verification(
    left_raw: np.ndarray,
    right_raw: np.ndarray,
    calib_path: Path,
    max_display_width: int = 1600,
) -> None:
    calib = load_stereo_calibration(calib_path)
    rect_l, rect_r = rectify_stereo_pair(left_raw, right_raw, calib)
    sbs = np.hstack((rect_l, rect_r))
    scale = min(1.0, max_display_width / sbs.shape[1])
    if scale < 1.0:
        sbs = cv2.resize(sbs, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for y in range(40, sbs.shape[0], 45):
        cv2.line(sbs, (0, y), (sbs.shape[1] - 1, y), (0, 255, 0), 1)
    cv2.putText(
        sbs,
        "Rectified Epipolar Check (press any key to close)",
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    win = "Stereo Rectification Verification"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, sbs)
    cv2.waitKey(0)
    cv2.destroyWindow(win)


def _print_fit_summary(fit: StereoCalibrationFit, yaml_path: Path, json_path: Path) -> None:
    euler_deg = np.degrees(cv2.Rodrigues(fit.R)[0].ravel())
    print("\n================ 双目标定完成 ================")
    print(f"样本统计: 采集 {fit.initial_sample_count} 组，保留 {len(fit.kept_indices)} 组，剔除 {len(fit.rejected_indices)} 组")
    print(f"左目单目重投影 RMS: {fit.left_reprojection_rms_px:.4f} px")
    print(f"右目单目重投影 RMS: {fit.right_reprojection_rms_px:.4f} px")
    print(f"双目联合标定 RMS:   {fit.stereo_rms_px:.4f} px")
    print(f"双目基线 ||T||:     {fit.baseline_mm:.4f} mm  (T = {np.round(fit.T_mm, 3).tolist()} mm)")
    print(f"左右相对旋转向量:   {np.round(euler_deg, 4).tolist()} deg")
    print(
        f"校正后内参 (左右统一): fx={fit.P1[0, 0]:.3f}, fy={fit.P1[1, 1]:.3f}, "
        f"cx={fit.P1[0, 2]:.3f}, cy={fit.P1[1, 2]:.3f}"
    )
    print(
        f"校正后极线垂直误差 |dv|: mean={fit.epipolar_abs_dv_mean_px:.4f} px, "
        f"rms={fit.epipolar_abs_dv_rms_px:.4f} px, max={fit.epipolar_abs_dv_max_px:.4f} px"
    )
    print(
        f"校正后三角化圆心距校验: dx={fit.triangulated_spacing_x_mm:.3f} mm, "
        f"dy={fit.triangulated_spacing_y_mm:.3f} mm"
    )
    print(f"YAML 已保存: {yaml_path}")
    print(f"JSON 已保存: {json_path}")
    print("==============================================")


def calibrate_from_image_dir(
    images_dir: Path,
    out_dir: Path,
    board: StereoBoardConfig,
    *,
    max_view_error_px: float | None = 1.0,
    outlier_sigma: float | None = 2.5,
    fix_k3: bool = True,
    rational_model: bool = False,
) -> StereoCalibrationFit:
    """从已保存的 left_XX.png / right_XX.png 目录离线执行双目标定。"""
    left_files = sorted(images_dir.glob("left_*.png"))
    if not left_files:
        raise FileNotFoundError(f"目录下缺少 left_*.png 标定图像: {images_dir}")

    obj_template = make_stereo_object_points(board)
    obj_pts: list[np.ndarray] = []
    left_pts: list[np.ndarray] = []
    right_pts: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    for lf in left_files:
        rf = images_dir / lf.name.replace("left_", "right_", 1)
        if not rf.exists():
            continue
        img_l = cv2.imread(str(lf), cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(str(rf), cv2.IMREAD_GRAYSCALE)
        if img_l is None or img_r is None:
            continue
        size = (img_l.shape[1], img_l.shape[0])
        if image_size is None:
            image_size = size
        elif size != image_size:
            raise ValueError(f"图像分辨率不一致: {lf.name} 为 {size}，期望 {image_size}")
        ok_l, c_l = detect_coded_circle_board(img_l, board)
        ok_r, c_r = detect_coded_circle_board(img_r, board)
        if ok_l and ok_r and c_l is not None and c_r is not None:
            obj_pts.append(obj_template.copy())
            left_pts.append(c_l)
            right_pts.append(c_r)
            print(f"[离线检测] {lf.name}: OK")
        else:
            print(f"[离线检测] {lf.name}: 跳过 (L={ok_l}, R={ok_r})")

    assert image_size is not None
    fit = calibrate_stereo_with_outlier_rejection(
        obj_pts,
        left_pts,
        right_pts,
        image_size,
        board,
        max_view_error_px=max_view_error_px,
        outlier_sigma=outlier_sigma,
        fix_k3=fix_k3,
        rational_model=rational_model,
    )
    yaml_path, json_path = save_stereo_calibration(out_dir, board, fit)
    _print_fit_summary(fit, yaml_path, json_path)
    return fit


def run_stereo_calibration(
    out_dir: Path,
    board: StereoBoardConfig,
    *,
    num_samples: int = 15,
    device: int | None = None,
    width: int = 4416,
    height: int = 1242,
    preview_scale: float = 0.45,
    max_view_error_px: float | None = 1.0,
    outlier_sigma: float | None = 2.5,
    fix_k3: bool = True,
    rational_model: bool = False,
    show_verify: bool = True,
) -> StereoCalibrationFit | None:
    """打开双目拍摄窗口，按 P 采图，采满后自动标定并将结果保存到 out_dir。"""
    cap, dev = open_stereo_camera(device, width=width, height=height)
    grabber = LatestFrameGrabber(cap)
    images_dir = out_dir / "stereo_calib_images"
    images_dir.mkdir(parents=True, exist_ok=True)
    # 清理旧标定图，保证本次保存目录与标定样本一一对应
    for old_file in images_dir.glob("*.png"):
        old_file.unlink()

    obj_template = make_stereo_object_points(board)
    obj_pts: list[np.ndarray] = []
    left_pts: list[np.ndarray] = []
    right_pts: list[np.ndarray] = []
    saved_pairs: list[tuple[Path, Path]] = []
    last_raw_pair: tuple[np.ndarray, np.ndarray] | None = None
    image_size: tuple[int, int] | None = None
    status_msg = ""
    last_seq = -1
    current_frame: np.ndarray | None = None
    found_l = found_r = False
    preview_c_l: np.ndarray | None = None
    preview_c_r: np.ndarray | None = None

    print(
        f"已打开双目相机 /dev/video{dev}，标定板: {board.cols}x{board.rows} 黑底白圆点"
        f"（带 5 个大定位圆，圆心距 {board.spacing_mm:g} mm）"
    )
    print(f"目标采集 {num_samples} 组；请在不同距离、倾角和视野角落移动标定板。")
    print("按键：P 拍摄 | Enter 提前结束并标定 | D 撤销上一张 | Q/Esc 退出")

    window = "ZED Stereo Calibration"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    trigger_calibrate = False

    try:
        while True:
            seq, new_frame = grabber.read_latest(last_seq)
            if new_frame is not None:
                last_seq = seq
                current_frame = new_frame
                h, w_total = current_frame.shape[:2]
                half_w = w_total // 2
                if image_size is None:
                    image_size = (half_w, h)

                # 先缩放成小灰图再检测，显著降低实时预览耗时
                small_sbs = cv2.resize(
                    current_frame,
                    dsize=None,
                    fx=preview_scale,
                    fy=preview_scale,
                    interpolation=cv2.INTER_LINEAR,
                )
                small_gray = cv2.cvtColor(small_sbs, cv2.COLOR_BGR2GRAY)
                small_half = small_gray.shape[1] // 2
                found_l, c_l_small = detect_coded_circle_board(
                    small_gray[:, :small_half], board, scale=1.0, fast=True
                )
                found_r, c_r_small = detect_coded_circle_board(
                    small_gray[:, small_half:], board, scale=1.0, fast=True
                )
                preview_c_l = c_l_small / preview_scale if c_l_small is not None else None
                preview_c_r = c_r_small / preview_scale if c_r_small is not None else None

                preview = _build_preview(
                    current_frame,
                    found_l,
                    preview_c_l,
                    found_r,
                    preview_c_r,
                    board,
                    len(obj_pts),
                    num_samples,
                    status_msg,
                )
                cv2.imshow(window, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("已退出标定。")
                return None

            if key in (ord("d"), ord("D"), 8):
                if obj_pts:
                    obj_pts.pop()
                    left_pts.pop()
                    right_pts.pop()
                    lf, rf = saved_pairs.pop()
                    lf.unlink(missing_ok=True)
                    rf.unlink(missing_ok=True)
                    status_msg = f"Undid last shot ({len(obj_pts)}/{num_samples})"
                    print(f"已撤销上一张，当前剩余 {len(obj_pts)}/{num_samples} 组")
                continue

            if key in (ord("p"), ord("P")):
                if current_frame is None:
                    continue
                half_w = current_frame.shape[1] // 2
                left_bgr = current_frame[:, :half_w].copy()
                right_bgr = current_frame[:, half_w:].copy()
                gray_l = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
                gray_r = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

                # 若预览已锁定直接全分辨率精化，否则在完整多尺度回退下重新检测并精化
                if found_l and preview_c_l is not None:
                    ok_l_full, c_l_full = refine_circle_centers_fullres(gray_l, preview_c_l, board)
                else:
                    ok_l_full, c_l_full = detect_coded_circle_board(gray_l, board, scale=0.45, fast=False)
                if found_r and preview_c_r is not None:
                    ok_r_full, c_r_full = refine_circle_centers_fullres(gray_r, preview_c_r, board)
                else:
                    ok_r_full, c_r_full = detect_coded_circle_board(gray_r, board, scale=0.45, fast=False)

                if not (ok_l_full and ok_r_full and c_l_full is not None and c_r_full is not None):
                    status_msg = f"Capture failed (L={ok_l_full}, R={ok_r_full}), hold steady"
                    print(f"全分辨率识别失败 (L={ok_l_full}, R={ok_r_full})，请拿稳标定板重试")
                    continue

                idx = len(obj_pts)
                lf = images_dir / f"left_{idx:02d}.png"
                rf = images_dir / f"right_{idx:02d}.png"
                cv2.imwrite(str(lf), left_bgr)
                cv2.imwrite(str(rf), right_bgr)

                obj_pts.append(obj_template.copy())
                left_pts.append(c_l_full)
                right_pts.append(c_r_full)
                saved_pairs.append((lf, rf))
                last_raw_pair = (left_bgr, right_bgr)
                status_msg = f"Captured {len(obj_pts)}/{num_samples}"
                print(f"已拍摄第 {len(obj_pts)}/{num_samples} 组 -> {lf.name}, {rf.name}")

                if len(obj_pts) >= num_samples:
                    print(f"已拍满 {num_samples} 组，自动开始双目标定...")
                    trigger_calibrate = True
                    break
                continue

            if key in (10, 13, ord("c"), ord("C")):
                if len(obj_pts) < MIN_CALIBRATION_VIEWS:
                    status_msg = f"Need >= {MIN_CALIBRATION_VIEWS} pairs (now {len(obj_pts)})"
                    print(f"当前仅 {len(obj_pts)} 组，至少需拍摄 {MIN_CALIBRATION_VIEWS} 组才可标定")
                    continue
                print(f"共拍摄 {len(obj_pts)} 组，开始双目标定...")
                trigger_calibrate = True
                break
    finally:
        grabber.stop()
        cap.release()
        cv2.destroyWindow(window)

    if not trigger_calibrate or image_size is None:
        return None

    fit = calibrate_stereo_with_outlier_rejection(
        obj_pts,
        left_pts,
        right_pts,
        image_size,
        board,
        max_view_error_px=max_view_error_px,
        outlier_sigma=outlier_sigma,
        fix_k3=fix_k3,
        rational_model=rational_model,
    )
    yaml_path, json_path = save_stereo_calibration(out_dir, board, fit)
    _print_fit_summary(fit, yaml_path, json_path)

    if show_verify and last_raw_pair is not None:
        _show_rectified_verification(last_raw_pair[0], last_raw_pair[1], yaml_path)
    return fit
