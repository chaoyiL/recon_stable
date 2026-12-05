"""双目相机标定命令行入口（7x5 带 5 个大定位圆、圆心距 25 mm 标定板）。"""

from __future__ import annotations

import argparse
from pathlib import Path

from calibrate.utils.stereo_calibration import (
    DEFAULT_BOARD_COLS,
    DEFAULT_BOARD_ROWS,
    DEFAULT_SPACING_MM,
    StereoBoardConfig,
    calibrate_from_image_dir,
    run_stereo_calibration,
)

DEFAULT_OUT_DIR = (
    Path(__file__).resolve().parent.parent / "experiments" / "zed_marker_eval" / "assets"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ZED 双目相机标定（按 P 拍摄，拍满或按 Enter 自动标定并保存至 marker 实验 assets 目录）"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"标定结果保存目录，默认 {DEFAULT_OUT_DIR}",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=15,
        help="目标拍摄组数，拍满后自动触发双目标定（默认 15）",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="V4L2 视频设备号，省略时自动搜索 ZED 双目相机",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=4416,
        help="双目并排原始帧宽度，ZED HD2K 默认 4416（单目 2208）",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1242,
        help="双目并排原始帧高度，ZED HD2K 默认 1242",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=DEFAULT_BOARD_COLS,
        help=f"标定板列数（默认 {DEFAULT_BOARD_COLS}）",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=DEFAULT_BOARD_ROWS,
        help=f"标定板行数（默认 {DEFAULT_BOARD_ROWS}）",
    )
    parser.add_argument(
        "--spacing-mm",
        type=float,
        default=DEFAULT_SPACING_MM,
        help=f"相邻圆心物理间距，单位 mm（默认 {DEFAULT_SPACING_MM:g}）",
    )
    parser.add_argument(
        "--max-view-error-px",
        type=float,
        default=1.0,
        help="单帧重投影误差剔除上限，单位 px（默认 1.0）",
    )
    parser.add_argument(
        "--outlier-sigma",
        type=float,
        default=2.5,
        help="MAD 统计剔除倍数（默认 2.5）",
    )
    parser.add_argument(
        "--free-k3",
        action="store_true",
        help="放开 6 阶径向畸变 k3（默认固定 k3=0，避免四角采样不足时 stereoRectify 异常缩放）",
    )
    parser.add_argument(
        "--rational-model",
        action="store_true",
        help="启用 8 参数有理畸变模型（CALIB_RATIONAL_MODEL）",
    )
    parser.add_argument(
        "--from-images",
        type=Path,
        default=None,
        help="离线标定：直接读取指定目录中的 left_XX.png / right_XX.png 重新标定",
    )
    parser.add_argument(
        "--no-verify-preview",
        action="store_true",
        help="标定完成后跳过校正极线预览窗口",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    board = StereoBoardConfig(
        cols=args.cols,
        rows=args.rows,
        spacing_mm=args.spacing_mm,
    )
    if args.from_images is not None:
        calibrate_from_image_dir(
            args.from_images,
            args.out_dir,
            board,
            max_view_error_px=args.max_view_error_px,
            outlier_sigma=args.outlier_sigma,
            fix_k3=not args.free_k3,
            rational_model=args.rational_model,
        )
        return

    run_stereo_calibration(
        args.out_dir,
        board,
        num_samples=args.num_samples,
        device=args.device,
        width=args.width,
        height=args.height,
        max_view_error_px=args.max_view_error_px,
        outlier_sigma=args.outlier_sigma,
        fix_k3=not args.free_k3,
        rational_model=args.rational_model,
        show_verify=not args.no_verify_preview,
    )


if __name__ == "__main__":
    main()
