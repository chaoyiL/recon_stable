"""Evaluate monocular marker SurfaceModel accuracy against FoundationStereo dense ground truth.

Retains strictly three dense metrics in the left rectified camera frame (+X right, +Y down, +Z forward):
1. Absolute depth error: e_z = Z_mono - Z_fs (mm), relative accuracy vs GT median depth
2. Zero-mean depth relief error: e_z - mean(e_z) (mm), relative accuracy vs GT depth span (P99 - P1)
3. Local surface normal angular error: arccos(n_mono . n_fs) (deg), relative accuracy vs GT normal span
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.zed_marker_eval.run_marker_mono import eval_bicubic_on_pixels
from reconstruction.surface_reconstruction.surface import SurfaceModel


def sample_depth_at_uv(depth_mm: np.ndarray, uv: np.ndarray, radius: int = 2) -> np.ndarray:
    """Sample depth at subpixel (u, v) via median over a small local patch."""
    H, W = depth_mm.shape
    out = np.full(len(uv), np.nan, dtype=np.float64)
    for i, (u, v) in enumerate(uv):
        iu, iv = int(round(u)), int(round(v))
        patch = depth_mm[max(0, iv - radius) : min(H, iv + radius + 1), max(0, iu - radius) : min(W, iu + radius + 1)]
        valid = patch[np.isfinite(patch) & (patch > 10.0) & (patch < 5000.0)]
        if len(valid) > 0:
            out[i] = float(np.median(valid))
    return out


def compute_mono_analytic_normals(
    mono: dict[str, np.ndarray],
    uv_valid: np.ndarray,
) -> np.ndarray:
    """Compute unit analytic normals of SurfaceModel oriented towards the camera (-Z)."""
    K = mono["K"].astype(np.float64)
    model = SurfaceModel(mono["template_xy"].astype(np.float64), K, np.zeros(5, dtype=np.float64))
    coeff = mono["bicubic_coeff"].astype(np.float64)
    xy_valid, _ = eval_bicubic_on_pixels(
        model,
        coeff,
        uv_valid,
        K,
        mono["template_xy"].astype(np.float64),
        mono["uv_markers"].astype(np.float64),
    )
    qx = model.basis(xy_valid, 1, 0) @ coeff
    qy = model.basis(xy_valid, 0, 1) @ coeff
    normals = np.cross(qx, qy)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    normals[normals[:, 2] > 0.0] *= -1.0
    return normals


def compute_fs_dense_normals(
    xyz_fs: np.ndarray,
    valid_mask: np.ndarray,
    sigma_px: float = 2.5,
) -> np.ndarray:
    """Estimate smooth local surface normals on FoundationStereo dense XYZ oriented towards -Z."""
    x_map = xyz_fs[:, :, 0].astype(np.float64)
    y_map = xyz_fs[:, :, 1].astype(np.float64)
    z_map = xyz_fs[:, :, 2].astype(np.float64)

    x_fill = np.where(np.isfinite(x_map), x_map, float(np.nanmedian(x_map[valid_mask])))
    y_fill = np.where(np.isfinite(y_map), y_map, float(np.nanmedian(y_map[valid_mask])))
    z_fill = np.where(np.isfinite(z_map), z_map, float(np.nanmedian(z_map[valid_mask])))

    xs = cv2.GaussianBlur(x_fill, (0, 0), sigma_px)
    ys = cv2.GaussianBlur(y_fill, (0, 0), sigma_px)
    zs = cv2.GaussianBlur(z_fill, (0, 0), sigma_px)

    du = np.stack((np.gradient(xs, axis=1), np.gradient(ys, axis=1), np.gradient(zs, axis=1)), axis=-1)
    dv = np.stack((np.gradient(xs, axis=0), np.gradient(ys, axis=0), np.gradient(zs, axis=0)), axis=-1)
    normals = np.cross(du, dv)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    normals[normals[:, :, 2] > 0.0] *= -1.0
    return normals


def compute_normal_span_deg(normals: np.ndarray, max_samples: int = 1000) -> float:
    """Compute maximum pairwise angular span (deg) of the GT surface normal field."""
    idx = np.linspace(0, len(normals) - 1, min(len(normals), max_samples), dtype=int)
    sampled = normals[idx]
    dots = np.clip(sampled @ sampled.T, -1.0, 1.0)
    return float(np.degrees(np.arccos(dots.min())))


def summarize_error(values: np.ndarray, *, gt_ref: float, signed: bool) -> dict[str, float]:
    """Compute RMSE, sample Std (ddof=1), P95, and relative accuracy (1 - err / gt_ref) in %."""
    arr = np.asarray(values, dtype=np.float64)
    rmse = float(np.sqrt(np.mean(arr**2)))
    std = float(np.std(arr, ddof=1))
    p95 = float(np.percentile(np.abs(arr) if signed else arr, 95))
    ref = max(float(gt_ref), 1e-12)
    return {
        "gt_ref": ref,
        "rmse": rmse,
        "rmse_rel_accuracy_pct": float((1.0 - rmse / ref) * 100.0),
        "std": std,
        "p95": p95,
        "p95_rel_accuracy_pct": float((1.0 - p95 / ref) * 100.0),
    }


def make_figures(
    out_dir: Path,
    mono: dict[str, np.ndarray],
    depth_fs: np.ndarray,
    normal_err_map: np.ndarray,
    z_fs_markers: np.ndarray,
    report: dict,
    stereo_label: str,
) -> None:
    """Generate evaluation figures covering only depth relief and local normal angular error."""
    x0, y0, w0, h0 = map(int, mono["board_rect"])
    pad = 12
    H, W = mono["board_mask"].shape
    ys = slice(max(0, y0 - pad), min(H, y0 + h0 + pad))
    xs = slice(max(0, x0 - pad), min(W, x0 + w0 + pad))

    hull_crop = mono["marker_hull_mask"][ys, xs]
    bi_crop = mono["depth_bicubic_map_mm"][ys, xs].astype(np.float64)
    fs_crop = depth_fs[ys, xs].astype(np.float64)
    ang_crop = normal_err_map[ys, xs].astype(np.float64)

    valid = hull_crop & np.isfinite(fs_crop) & np.isfinite(bi_crop)
    bi_med = float(np.median(bi_crop[valid]))
    fs_med = float(np.median(fs_crop[valid]))
    rel_bi = np.where(valid, bi_crop - bi_med, np.nan)
    rel_fs = np.where(valid, fs_crop - fs_med, np.nan)
    dz = bi_crop - fs_crop
    dz_zero = np.where(valid, dz - np.mean(dz[valid]), np.nan)

    rel_lim = max(
        1.0,
        float(np.ceil(np.nanpercentile(np.abs(np.concatenate([rel_bi[valid], rel_fs[valid]])), 99) * 2.0) / 2.0),
    )
    dz_lim = max(0.6, float(np.ceil(np.nanpercentile(np.abs(dz_zero[valid]), 99) * 5.0) / 5.0))
    ang_valid = ang_crop[np.isfinite(ang_crop)]
    ang_vmax = max(3.0, float(np.ceil(np.percentile(ang_valid, 99) * 2.0) / 2.0))

    # Figure 1: Depth comparison, zero-mean depth relief error, and local normal angular error.
    fig, axes = plt.subplots(1, 4, figsize=(15.4, 4.0), dpi=160)
    im0 = axes[0].imshow(rel_bi, cmap="viridis", vmin=-rel_lim, vmax=rel_lim)
    axes[0].set_title(f"Mono Marker (SurfaceModel)\nZ_med = {bi_med:.2f} mm", fontsize=9.5)
    axes[0].axis("off")

    axes[1].imshow(rel_fs, cmap="viridis", vmin=-rel_lim, vmax=rel_lim)
    axes[1].set_title(f"{stereo_label} (GT)\nZ_med = {fs_med:.2f} mm", fontsize=9.5)
    axes[1].axis("off")

    im2 = axes[2].imshow(dz_zero, cmap="coolwarm", vmin=-dz_lim, vmax=dz_lim)
    zm = report["zero_mean_depth_error_mm"]
    axes[2].set_title(
        f"Zero-mean ΔZ (Mono - GT)\nRMSE={zm['rmse']:.3f} ({zm['rmse_rel_accuracy_pct']:.1f}%)\n"
        f"P95={zm['p95']:.3f} ({zm['p95_rel_accuracy_pct']:.1f}%)",
        fontsize=9.0,
    )
    axes[2].axis("off")

    im3 = axes[3].imshow(ang_crop, cmap="magma", vmin=0.0, vmax=ang_vmax)
    na = report["local_normal_angle_error_deg"]
    axes[3].set_title(
        f"Local Normal Angle Error\nRMSE={na['rmse']:.2f}° ({na['rmse_rel_accuracy_pct']:.1f}%)\n"
        f"P95={na['p95']:.2f}° ({na['p95_rel_accuracy_pct']:.1f}%)",
        fontsize=9.0,
    )
    axes[3].axis("off")

    fig.subplots_adjust(top=0.76, wspace=0.34)
    fig.colorbar(im0, ax=axes[:2], fraction=0.024, pad=0.02, label="Relative Depth Z - median(Z) [mm]")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.025, label="Zero-mean ΔZ [mm]")
    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.025, label="Normal Angle Error [deg]")
    fig.suptitle(f"Monocular Marker Evaluation vs {stereo_label} Dense GT", fontsize=12, y=0.97)
    fig.savefig(out_dir / "fig1_depth_maps_on_board.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Template-X and Template-Y depth profiles (Mono Marker vs FoundationStereo GT).
    cols_x = np.arange(6) * 3.0
    rows_y = np.arange(8) * 6.0
    bi_grid = mono["pts_bicubic_mm"].reshape(8, 6, 3)[:, :, 2]
    fs_grid = z_fs_markers.reshape(8, 6)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=160)
    ax = axes[0]
    ax.plot(cols_x, fs_grid.mean(0) - fs_grid.mean(), "b-^", lw=2.2, ms=6, label=f"{stereo_label} (GT)")
    ax.plot(cols_x, bi_grid.mean(0) - bi_grid.mean(), "r--s", lw=2.2, ms=5.5, label="Mono Marker (SurfaceModel)")
    ax.set_xlabel("Template X across 6 columns [mm]")
    ax.set_ylabel("Relative Depth Z - mean(Z) [mm]")
    ax.set_title("Template X Profile (Relative Depth along Camera +Z)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(rows_y, fs_grid.mean(1), "b-^", lw=2.2, ms=6, label=f"{stereo_label} (GT)")
    ax.plot(rows_y, bi_grid.mean(1), "r--s", lw=2.2, ms=5.5, label="Mono Marker (SurfaceModel)")
    ax.set_xlabel("Template Y along 8 rows [mm]")
    ax.set_ylabel("Absolute Depth Z [mm]")
    ax.set_title("Template Y Profile (Left Rectified Camera +Z)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_cross_section_profiles.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate monocular marker SurfaceModel vs FoundationStereo dense GT."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("experiments/zed_marker_eval/data"))
    parser.add_argument("--results-dir", type=Path, default=Path("experiments/zed_marker_eval/results"))
    parser.add_argument("--stereo-tag", type=str, default="fs_vitl")
    parser.add_argument("--normal-sigma-px", type=float, default=2.5)
    parser.add_argument("--normal-erode-px", type=int, default=5)
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    with open(args.data_dir / "calibration.json", "r", encoding="utf-8") as f:
        calib = json.load(f)
    mono_npz = np.load(args.results_dir / "marker_mono_result.npz")
    mono = {k: mono_npz[k] for k in mono_npz.files}

    depth_fs = np.load(args.data_dir / f"{args.stereo_tag}_depth_mm.npy")
    xyz_fs = np.load(args.data_dir / f"{args.stereo_tag}_xyz_mm.npy")
    meta_path = args.data_dir / f"{args.stereo_tag}_meta.json"
    fs_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    hull_mask = mono["marker_hull_mask"]
    depth_mono = mono["depth_bicubic_map_mm"]
    valid = hull_mask & np.isfinite(depth_fs) & (depth_fs > 50.0) & (depth_fs < 2000.0) & np.isfinite(depth_mono)

    # 1 & 2: Absolute depth error and zero-mean depth relief error (Mono - GT, along left rectified camera +Z).
    z_mono = depth_mono[valid].astype(np.float64)
    z_fs = depth_fs[valid].astype(np.float64)
    z_fs_med = float(np.median(z_fs))
    z_fs_span = float(np.percentile(z_fs, 99) - np.percentile(z_fs, 1))
    dz = z_mono - z_fs
    dz_zero = dz - float(np.mean(dz))

    abs_depth_stats = summarize_error(dz, gt_ref=z_fs_med, signed=True)
    zm_depth_stats = summarize_error(dz_zero, gt_ref=z_fs_span, signed=True)

    # 3: Local surface normal angular error inside eroded marker hull (left rectified camera frame).
    k_erode = 2 * args.normal_erode_px + 1
    inner_mask = (cv2.erode(valid.astype(np.uint8), np.ones((k_erode, k_erode), np.uint8)) > 0) & valid
    yy_in, xx_in = np.nonzero(inner_mask)
    uv_in = np.column_stack((xx_in, yy_in)).astype(np.float64)

    n_mono = compute_mono_analytic_normals(mono, uv_in)
    n_fs_map = compute_fs_dense_normals(xyz_fs, valid, sigma_px=args.normal_sigma_px)
    n_fs = n_fs_map[inner_mask]
    normal_span_deg = compute_normal_span_deg(n_fs)
    normal_angles_deg = np.degrees(np.arccos(np.clip(np.sum(n_mono * n_fs, axis=1), -1.0, 1.0)))
    normal_stats = summarize_error(normal_angles_deg, gt_ref=normal_span_deg, signed=False)

    normal_err_map = np.full(depth_fs.shape, np.nan, dtype=np.float32)
    normal_err_map[yy_in, xx_in] = normal_angles_deg.astype(np.float32)

    vit_label = "ViT-L" if fs_meta.get("vit_size", "vitl") == "vitl" else str(fs_meta.get("vit_size"))
    stereo_label = f"FoundationStereo {vit_label}"

    report = {
        "reference_gt": f"{stereo_label} dense depth/XYZ (left rectified camera frame)",
        "calibration_source": str(calib.get("calibration_source", "custom")),
        "depth_axis": "Left rectified camera optical axis (+Z, perpendicular to rectified image plane)",
        "error_sign": "Mono SurfaceModel - FoundationStereo GT",
        "relative_accuracy_formula": "(1 - error / gt_ref) * 100%",
        "valid_depth_pixels": int(valid.sum()),
        "valid_normal_pixels": int(inner_mask.sum()),
        "fs_z_median_mm": z_fs_med,
        "mono_z_median_mm": float(np.median(z_mono)),
        "absolute_depth_error_mm": abs_depth_stats,
        "zero_mean_depth_error_mm": zm_depth_stats,
        "local_normal_angle_error_deg": normal_stats,
    }

    z_fs_markers = sample_depth_at_uv(depth_fs, mono["uv_markers"], radius=2)
    make_figures(args.results_dir, mono, depth_fs, normal_err_map, z_fs_markers, report, stereo_label)
    with open(args.results_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
