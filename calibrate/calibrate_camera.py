"""单目相机一键标定命令行入口（7x5 带 5 个大定位圆、圆心距 25 mm 标定板）。"""

from __future__ import annotations

import argparse
from pathlib import Path

from calibrate.utils.camera_calibration import (
    calibrate_from_image_dir,
    run_camera_calibration,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "单目相机一键标定（7x5 带 5 个大定位圆标定板；按 P/空格 拍满 20 张后自动执行 "
            "15 张标定 + 5 张验证，并直接覆盖 YAML 与 camera_params.npz）"
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"YAML 配置文件，默认 {DEFAULT_CONFIG_PATH}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="覆盖 YAML 标定结果保存路径（默认读取 config.yaml 中的 calibration.output）",
    )
    parser.add_argument(
        "--camera-params-output",
        type=Path,
        default=None,
        help=(
            "覆盖 camera_params.npz 保存路径"
            "（默认读取 config.yaml 中的 calibration.camera_params_output）"
        ),
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="拍摄原始标定图保存目录（默认读取 config.yaml 中的 calibration.images_dir）",
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=None,
        help="标定集图像张数（默认读取 config.yaml，当前 15）",
    )
    parser.add_argument(
        "--val-samples",
        type=int,
        default=None,
        help="独立验证集图像张数（默认读取 config.yaml，当前 5）",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="标定/验证划分随机种子（默认读取 config.yaml，当前 42）",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="覆盖 V4L2 相机设备号（默认读取 config.yaml）",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="覆盖采集帧宽度（默认读取 config.yaml）",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="覆盖采集帧高度（默认读取 config.yaml）",
    )
    parser.add_argument(
        "--exposure",
        type=str,
        default=None,
        help=(
            "覆盖标定专用曝光：填 auto 开启自动曝光，或填正数作为手动曝光值"
            "（默认读取 config.yaml 中的 calibration.exposure）"
        ),
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=None,
        help="标定板列数（默认读取 config.yaml，当前 7）",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="标定板行数（默认读取 config.yaml，当前 5）",
    )
    parser.add_argument(
        "--spacing-mm",
        type=float,
        default=None,
        help="相邻圆心物理间距，单位 mm（默认读取 config.yaml，当前 25）",
    )
    parser.add_argument(
        "--max-view-error-px",
        type=float,
        default=None,
        help="单帧重投影误差剔除上限，单位 px（默认读取 config.yaml，当前 1.0）",
    )
    parser.add_argument(
        "--outlier-sigma",
        type=float,
        default=None,
        help="MAD 统计剔除倍数，0 关闭统计剔除（默认读取 config.yaml，当前 2.5）",
    )
    parser.add_argument(
        "--free-k3",
        action="store_true",
        help="放开 6 阶径向畸变 k3（默认固定 k3=0，避免边缘采样稀疏时四角发散）",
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
        help="离线一键标定：直接读取指定目录中的标定板图像并覆盖标定结果",
    )
    parser.add_argument(
        "--no-verify-preview",
        action="store_true",
        help="标定完成后跳过重投影与去畸变验证预览窗口",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    fix_k3 = False if args.free_k3 else None
    rational_model = True if args.rational_model else None

    if args.from_images is not None:
        calibrate_from_image_dir(
            args.from_images,
            args.config,
            output=args.output,
            camera_params_output=args.camera_params_output,
            calibration_samples=args.calib_samples,
            validation_samples=args.val_samples,
            split_seed=args.split_seed,
            cols=args.cols,
            rows=args.rows,
            spacing_mm=args.spacing_mm,
            max_view_error_px=args.max_view_error_px,
            outlier_sigma=args.outlier_sigma,
            fix_k3=fix_k3,
            rational_model=rational_model,
            show_verify=not args.no_verify_preview,
        )
        return

    run_camera_calibration(
        args.config,
        output=args.output,
        camera_params_output=args.camera_params_output,
        images_dir=args.images_dir,
        calibration_samples=args.calib_samples,
        validation_samples=args.val_samples,
        split_seed=args.split_seed,
        device=args.device,
        width=args.width,
        height=args.height,
        exposure=args.exposure,
        cols=args.cols,
        rows=args.rows,
        spacing_mm=args.spacing_mm,
        max_view_error_px=args.max_view_error_px,
        outlier_sigma=args.outlier_sigma,
        fix_k3=fix_k3,
        rational_model=rational_model,
        show_verify=not args.no_verify_preview,
    )


if __name__ == "__main__":
    main()
