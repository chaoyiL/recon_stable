"""Capture ZED Mini HD2K raw stereo pair via V4L2 and rectify with custom stereo calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from calibrate.utils.stereo_calibration import (
    load_stereo_calibration,
    open_stereo_camera,
    rectify_stereo_pair,
)

EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_CALIB_PATH = EXPERIMENT_DIR / "assets" / "stereo_calibration.json"
DEFAULT_OUT_DIR = EXPERIMENT_DIR / "data"


def _format_source_path(calib_path: Path) -> str:
    """Format calibration path relative to the experiment directory when possible."""
    resolved = calib_path.resolve()
    try:
        return resolved.relative_to(EXPERIMENT_DIR).as_posix()
    except ValueError:
        return calib_path.name


def rectify_and_save_pair(
    left_raw: np.ndarray,
    right_raw: np.ndarray,
    calib: dict[str, Any],
    out_dir: Path,
    *,
    calibration_source: str,
    device: int | None = None,
) -> dict[str, Any]:
    """Rectify raw left/right BGR frames with custom stereo calibration and save experiment inputs."""
    expected_w, expected_h = map(int, calib["resolution"])
    for side, img in (("left", left_raw), ("right", right_raw)):
        h, w = img.shape[:2]
        if (w, h) != (expected_w, expected_h):
            raise ValueError(
                f"Raw {side} image resolution {(w, h)} mismatches calibration resolution {(expected_w, expected_h)}"
            )

    left_rect, right_rect = rectify_stereo_pair(left_raw, right_raw, calib)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "left_rect.png"), left_rect)
    cv2.imwrite(str(out_dir / "right_rect.png"), right_rect)

    meta: dict[str, Any] = dict(calib)
    meta["calibration_source"] = calibration_source
    meta["capture_backend"] = "v4l2_custom_stereo_calibration"
    if device is not None:
        meta["v4l2_device"] = f"/dev/video{device}"

    with (out_dir / "calibration.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def capture_rectified_pair(
    out_dir: Path = DEFAULT_OUT_DIR,
    calib_path: Path = DEFAULT_CALIB_PATH,
    *,
    device: int | None = None,
    warmup_frames: int = 15,
) -> dict[str, Any]:
    """Capture a raw HD2K side-by-side frame from ZED Mini and rectify using custom calibration."""
    if not calib_path.exists():
        raise FileNotFoundError(f"Stereo calibration file missing: {calib_path}")
    calib = load_stereo_calibration(calib_path)
    eye_w, eye_h = map(int, calib["resolution"])

    cap, dev = open_stereo_camera(device, width=2 * eye_w, height=eye_h)
    try:
        frame: np.ndarray | None = None
        for _ in range(max(1, warmup_frames)):
            ok, candidate = cap.read()
            if ok and candidate is not None:
                frame = candidate
        ok, final_frame = cap.read()
        if ok and final_frame is not None:
            frame = final_frame
        if frame is None:
            raise RuntimeError(f"Failed to grab stereo frame from /dev/video{dev}")

        h_frame, w_frame = frame.shape[:2]
        if (w_frame, h_frame) != (2 * eye_w, eye_h):
            raise RuntimeError(
                f"Captured side-by-side frame {(w_frame, h_frame)} mismatches expected {(2 * eye_w, eye_h)}"
            )

        left_raw = frame[:, :eye_w].copy()
        right_raw = frame[:, eye_w:].copy()
        return rectify_and_save_pair(
            left_raw,
            right_raw,
            calib,
            out_dir,
            calibration_source=_format_source_path(calib_path),
            device=dev,
        )
    finally:
        cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture ZED Mini raw stereo pair via V4L2 and rectify with custom calibration."
    )
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=int, default=None, help="Optional V4L2 video device index")
    parser.add_argument("--warmup-frames", type=int, default=15)
    args = parser.parse_args()

    meta = capture_rectified_pair(
        args.out_dir,
        args.calib,
        device=args.device,
        warmup_frames=args.warmup_frames,
    )
    lc = meta["rectified"]["left"]
    print(
        f"Captured & rectified {meta['resolution'][0]}x{meta['resolution'][1]} "
        f"via {meta.get('v4l2_device', 'v4l2')} using {meta['calibration_source']} "
        f"(fx={lc['fx']:.3f}, baseline={meta['baseline_mm']:.4f} mm)"
    )


if __name__ == "__main__":
    main()
