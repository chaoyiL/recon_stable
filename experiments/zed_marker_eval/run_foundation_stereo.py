"""Run NVlabs FoundationStereo on ZED Mini rectified stereo pair."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XFORMERS_DISABLED", "1")

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import OmegaConf

DEFAULT_FS_REPO = Path.home() / "source_code" / "FoundationStereo"
DEFAULT_CKPT_PATH = DEFAULT_FS_REPO / "pretrained_models" / "23-51-11" / "model_best_bp2.pth"


def _patch_conv3d_fp32(model: torch.nn.Module) -> None:
    """Force Conv3d ops to run in fp32 so cuDNN avoids huge fp16 im2col fallback on Blackwell GPUs."""
    import torch.nn as nn

    def _wrap(orig_forward):
        def _fp32_forward(x):
            in_dtype = x.dtype
            with torch.amp.autocast("cuda", enabled=False):
                out = orig_forward(x.float())
            return out.to(in_dtype)

        return _fp32_forward

    for mod in model.modules():
        if isinstance(mod, nn.Conv3d):
            mod.forward = _wrap(mod.forward)


def run_inference(
    fs_repo: Path,
    ckpt_path: Path,
    left_path: Path,
    right_path: Path,
    calib_path: Path,
    out_dir: Path,
    tag: str,
    scale: float = 0.5,
    hiera: bool = False,
    valid_iters: int = 32,
    max_disp: int | None = 416,
    low_memory: bool = True,
    save_disp: bool = False,
) -> dict:
    sys.path.insert(0, str(fs_repo))
    from core.foundation_stereo import FoundationStereo
    from core.utils.utils import InputPadder
    from Utils import vis_disparity

    with open(calib_path, "r", encoding="utf-8") as f:
        calib = json.load(f)
    lc = calib["rectified"]["left"]
    rc = calib["rectified"]["right"]
    K_full = np.array(
        [[lc["fx"], 0.0, lc["cx"]], [0.0, lc["fy"], lc["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    doffs = float(rc["cx"]) - float(lc["cx"])
    baseline_mm = float(calib["baseline_mm"])

    img0_full = imageio.imread(left_path)
    img1_full = imageio.imread(right_path)
    H_full, W_full = img0_full.shape[:2]

    if scale < 1.0:
        img0 = cv2.resize(img0_full, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        img1 = cv2.resize(img1_full, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        img0, img1 = img0_full, img1_full
    H, W = img0.shape[:2]

    cfg = OmegaConf.load(ckpt_path.parent / "cfg.yaml")
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"
    cfg["valid_iters"] = valid_iters
    cfg["hiera"] = int(hiera)
    cfg["low_memory"] = int(low_memory)
    if max_disp is not None:
        cfg["max_disp"] = int(max_disp)
    args = OmegaConf.create(cfg)

    torch.backends.cudnn.benchmark = False
    torch.autograd.set_grad_enabled(False)
    model = FoundationStereo(args)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.cuda().eval()
    _patch_conv3d_fp32(model)

    t0 = torch.as_tensor(img0).cuda().float()[None].permute(0, 3, 1, 2)
    t1 = torch.as_tensor(img1).cuda().float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(t0.shape, divis_by=32, force_square=False)
    t0_pad, t1_pad = padder.pad(t0, t1)

    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.amp.autocast("cuda", enabled=True):
        if hiera:
            disp_t = model.run_hierachical(
                t0_pad, t1_pad, iters=valid_iters, test_mode=True, low_memory=low_memory, small_ratio=0.5
            )
        else:
            disp_t = model.forward(t0_pad, t1_pad, iters=valid_iters, test_mode=True, low_memory=low_memory)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    disp_scaled = padder.unpad(disp_t.float()).cpu().numpy().reshape(H, W)

    # Upsample disparity back to full HD2K resolution (scale disparity by W_full / W).
    if (H, W) != (H_full, W_full):
        disp_full = cv2.resize(disp_scaled, (W_full, H_full), interpolation=cv2.INTER_LINEAR) * (W_full / W)
    else:
        disp_full = disp_scaled.copy()

    # Mask non-overlapping pixels (where x_right = x_left - disp < 0) and non-positive disparity.
    yy, xx = np.meshgrid(np.arange(H_full), np.arange(W_full), indexing="ij")
    disp_eff = disp_full + doffs
    valid = np.isfinite(disp_full) & (disp_eff > 1e-3) & ((xx - disp_full) >= 0)
    depth_mm = np.full((H_full, W_full), np.nan, dtype=np.float32)
    depth_mm[valid] = (K_full[0, 0] * baseline_mm / disp_eff[valid]).astype(np.float32)

    xyz_mm = np.full((H_full, W_full, 3), np.nan, dtype=np.float32)
    xyz_mm[valid, 0] = ((xx[valid] - K_full[0, 2]) * depth_mm[valid] / K_full[0, 0]).astype(np.float32)
    xyz_mm[valid, 1] = ((yy[valid] - K_full[1, 2]) * depth_mm[valid] / K_full[1, 1]).astype(np.float32)
    xyz_mm[valid, 2] = depth_mm[valid]

    out_dir.mkdir(parents=True, exist_ok=True)
    if save_disp:
        np.save(out_dir / f"fs_{tag}_disp_full.npy", disp_full.astype(np.float32))
    np.save(out_dir / f"fs_{tag}_depth_mm.npy", depth_mm)
    np.save(out_dir / f"fs_{tag}_xyz_mm.npy", xyz_mm)

    vis = vis_disparity(np.where(valid, disp_full, 0.0))
    imageio.imwrite(out_dir / f"fs_{tag}_disp_vis.png", vis)

    meta = {
        "tag": tag,
        "ckpt": ckpt_path.name,
        "vit_size": str(cfg["vit_size"]),
        "calibration_source": str(calib.get("calibration_source", "custom")),
        "input_hw": [H, W],
        "full_hw": [H_full, W_full],
        "scale": scale,
        "hiera": hiera,
        "valid_iters": valid_iters,
        "max_disp": int(cfg["max_disp"]),
        "inference_time_s": elapsed,
        "valid_fraction": float(valid.mean()),
        "median_depth_mm": float(np.nanmedian(depth_mm)),
    }
    with open(out_dir / f"fs_{tag}_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FoundationStereo on ZED rectified stereo pair.")
    parser.add_argument("--fs-repo", type=Path, default=DEFAULT_FS_REPO)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT_PATH)
    parser.add_argument("--data-dir", type=Path, default=Path("experiments/zed_marker_eval/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/zed_marker_eval/data"))
    parser.add_argument("--tag", type=str, default="vitl")
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--hiera", action="store_true")
    parser.add_argument("--valid-iters", type=int, default=32)
    parser.add_argument("--max-disp", type=int, default=416)
    parser.add_argument("--save-disp", action="store_true")
    args = parser.parse_args()

    run_inference(
        fs_repo=args.fs_repo,
        ckpt_path=args.ckpt,
        left_path=args.data_dir / "left_rect.png",
        right_path=args.data_dir / "right_rect.png",
        calib_path=args.data_dir / "calibration.json",
        out_dir=args.out_dir,
        tag=args.tag,
        scale=args.scale,
        hiera=args.hiera,
        valid_iters=args.valid_iters,
        max_disp=args.max_disp,
        save_disp=args.save_disp,
    )


if __name__ == "__main__":
    main()
