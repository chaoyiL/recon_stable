"""Monocular marker surface reconstruction on ZED Mini rectified left image.

Uses the repository's bicubic isometric SurfaceModel and template_points.csv
with the rectified left camera intrinsics from calibration.json, plus a rigid
planar PnP fit for cross-checking flatness and pose.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from reconstruction.surface_reconstruction.markers import sort_grid_points
from reconstruction.surface_reconstruction.surface import SurfaceModel


def find_framed_white_board(gray: np.ndarray) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Locate the inner white marker board surrounded by its black frame.

    Returns bounding box (x, y, w, h) and boolean interior mask (eroded slightly
    away from the black frame border).
    """
    h_img, w_img = gray.shape
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(binary_inv, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        raise RuntimeError("No contours found in image")

    best = None
    for idx, contour in enumerate(contours):
        parent = hierarchy[0, idx, 3]
        if parent < 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if not (3000.0 < area < 0.25 * gray.size):
            continue
        aspect = max(w, h) / max(min(w, h), 1)
        if not (1.6 <= aspect <= 3.8):
            continue
        fill = area / max(w * h, 1)
        if fill < 0.78:
            continue
        # Require a dark frame surrounding the bright interior.
        mask = np.zeros_like(gray, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
        ring = (cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 0) & (mask == 0)
        if not ring.any():
            continue
        inside_med = float(np.median(gray[mask > 0]))
        outside_med = float(np.median(gray[ring]))
        if inside_med - outside_med < 40.0:
            continue
        # Prefer largest high-contrast framed board near the central region.
        center_dist = np.hypot((x + w / 2.0) - w_img / 2.0, (y + h / 2.0) - h_img / 2.0)
        score = area - 0.5 * center_dist
        if best is None or score > best[0]:
            best = (score, (x, y, w, h), mask)

    if best is None:
        raise RuntimeError("Framed white marker board not located")

    _, rect, mask = best
    # Erode 3 px from the black border so board pixels stay purely on the white region.
    inner_mask = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0
    return rect, inner_mask


def detect_board_markers(
    gray: np.ndarray,
    board_rect: tuple[int, int, int, int],
    rows: int = 8,
    cols: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect the 48 dark cross centers inside the white board and sort into 8x6 grid.

    Uses local background subtraction + adaptive thresholding and darkness-weighted
    subpixel centroids (matching markers.py's subpixel centroid weighting), then
    calls reconstruction.surface_reconstruction.markers.sort_grid_points.
    """
    x, y, w, h = board_rect
    pad = 4
    crop = gray[y + pad : y + h - pad, x + pad : x + w - pad]
    bg = cv2.GaussianBlur(crop.astype(np.float32), (0, 0), 5.0)
    contrast = np.clip(bg - crop.astype(np.float32), 0.0, 255.0)

    expected = rows * cols
    chosen_pts = None
    for thresh_c in (10, 8, 12, 6, 14):
        th = cv2.adaptiveThreshold(
            crop,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15,
            thresh_c,
        )
        n, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
        pts = []
        for k in range(1, n):
            lx, ly, lw, lh, area = map(int, stats[k])
            if not (3 <= area <= 220 and 2 <= lw <= 25 and 2 <= lh <= 25):
                continue
            if lx <= 1 or ly <= 1 or lx + lw >= crop.shape[1] - 1 or ly + lh >= crop.shape[0] - 1:
                continue
            comp = labels[ly : ly + lh, lx : lx + lw] == k
            yy, xx = np.nonzero(comp)
            weights = np.maximum(contrast[ly : ly + lh, lx : lx + lw][comp], 1e-3)
            cx = x + pad + lx + float(np.average(xx, weights=weights))
            cy = y + pad + ly + float(np.average(yy, weights=weights))
            pts.append([cx, cy])
        if len(pts) == expected:
            chosen_pts = np.asarray(pts, dtype=np.float64)
            break

    if chosen_pts is None:
        raise RuntimeError(f"Expected {expected} markers inside board rect {board_rect}")

    ordered = sort_grid_points(chosen_pts, rows=rows, cols=cols, row_direction="auto")
    # ordered has columns [id, u, v]
    ordered = ordered[np.argsort(ordered[:, 0])]
    uv = ordered[:, 1:3].astype(np.float64)
    return uv, chosen_pts


def fit_plane_svd(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit plane to Nx3 points; return centroid, unit normal (+Z towards camera = -Z or +Z), signed distances."""
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    # Orient normal towards camera (-Z in IMAGE frame) for consistent sign convention.
    if normal[2] > 0:
        normal = -normal
    signed_dist = centered @ normal
    return centroid, normal, signed_dist


def eval_bicubic_on_pixels(
    model: SurfaceModel,
    coeff: np.ndarray,
    uv_pixels: np.ndarray,
    K: np.ndarray,
    template_xy: np.ndarray,
    uv_markers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert projection from image pixels (u, v) to surface 3D points on Q(x, y).

    Initializes (x, y) via planar homography from marker pixels to template_xy,
    then refines (x, y) by 6 Gauss-Newton iterations minimizing reprojection error
    of Q(x, y) onto each pixel (u, v).
    """
    H_img2tpl, _ = cv2.findHomography(uv_markers, template_xy)
    xy = cv2.perspectiveTransform(uv_pixels.reshape(-1, 1, 2).astype(np.float64), H_img2tpl).reshape(-1, 2)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    target_nx = (uv_pixels[:, 0] - cx) / fx
    target_ny = (uv_pixels[:, 1] - cy) / fy

    for _ in range(10):
        B = model.basis(xy, 0, 0)
        Bx = model.basis(xy, 1, 0)
        By = model.basis(xy, 0, 1)
        Q = B @ coeff
        Qx = Bx @ coeff
        Qy = By @ coeff
        z = np.maximum(Q[:, 2], 1.0)
        rx = Q[:, 0] / z - target_nx
        ry = Q[:, 1] / z - target_ny

        j00 = (Qx[:, 0] * z - Q[:, 0] * Qx[:, 2]) / (z * z)
        j01 = (Qy[:, 0] * z - Q[:, 0] * Qy[:, 2]) / (z * z)
        j10 = (Qx[:, 1] * z - Q[:, 1] * Qx[:, 2]) / (z * z)
        j11 = (Qy[:, 1] * z - Q[:, 1] * Qy[:, 2]) / (z * z)

        det = j00 * j11 - j01 * j10
        safe = np.abs(det) > 1e-12
        dx = np.zeros_like(det)
        dy = np.zeros_like(det)
        dx[safe] = (j11[safe] * rx[safe] - j01[safe] * ry[safe]) / det[safe]
        dy[safe] = (-j10[safe] * rx[safe] + j00[safe] * ry[safe]) / det[safe]
        xy[:, 0] -= np.clip(dx, -4.0, 4.0)
        xy[:, 1] -= np.clip(dy, -4.0, 4.0)

    pts_3d = model.basis(xy, 0, 0) @ coeff
    return xy, pts_3d


def main() -> None:
    parser = argparse.ArgumentParser(description="Monocular marker reconstruction on ZED left rectified image.")
    parser.add_argument("--data-dir", type=Path, default=Path("experiments/zed_marker_eval/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/zed_marker_eval/results"))
    parser.add_argument(
        "--template",
        type=Path,
        default=Path("reconstruction/surface_reconstruction/data/template_points.csv"),
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.data_dir / "calibration.json", "r", encoding="utf-8") as f:
        calib = json.load(f)
    lc = calib["rectified"]["left"]
    K = np.array(
        [[lc["fx"], 0.0, lc["cx"]], [0.0, lc["fy"], lc["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.zeros(5, dtype=np.float64)

    img = cv2.imread(str(args.data_dir / "left_rect.png"))
    if img is None:
        raise FileNotFoundError(args.data_dir / "left_rect.png")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    tpl = np.loadtxt(args.template, delimiter=",", skiprows=1)
    template_xy = tpl[:, 1:3].astype(np.float64)

    board_rect, board_mask = find_framed_white_board(gray)
    uv_markers, _ = detect_board_markers(gray, board_rect, rows=8, cols=6)

    # 1. Repository's bicubic flexible SurfaceModel reconstruction.
    model = SurfaceModel(template_xy, K, dist)
    pts_bicubic, coeff, fit_info = model.fit(uv_markers, allow_trim=False)

    # 2. Rigid planar PnP reconstruction (ground-truth planar model under same intrinsics).
    obj_pts = np.column_stack((template_xy, np.zeros(len(template_xy))))
    ok, rvec, tvec = cv2.solvePnP(obj_pts, uv_markers, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise RuntimeError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj_pts, uv_markers, K, dist, rvec, tvec)
    R_pnp, _ = cv2.Rodrigues(rvec)
    t_pnp = tvec.ravel()
    pts_pnp = obj_pts @ R_pnp.T + t_pnp
    proj_pnp = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)[0].reshape(-1, 2)
    pnp_reproj_rms = float(np.sqrt(np.mean(np.sum((proj_pnp - uv_markers) ** 2, axis=1))))

    # Check planarity of bicubic surface on the 48 markers and on a dense 40x100 grid.
    _, n_bicubic, d_bicubic = fit_plane_svd(pts_bicubic)
    xx, yy = np.meshgrid(
        np.linspace(template_xy[:, 0].min(), template_xy[:, 0].max(), 31),
        np.linspace(template_xy[:, 1].min(), template_xy[:, 1].max(), 85),
    )
    dense_xy = np.column_stack((xx.ravel(), yy.ravel()))
    dense_bicubic = model.basis(dense_xy) @ coeff
    _, n_dense, d_dense = fit_plane_svd(dense_bicubic)

    # Evaluate both bicubic surface and PnP plane on every pixel inside the marker convex hull
    # (and inside the white board interior mask) so stereo depth maps can be compared pixel-by-pixel.
    hull = cv2.convexHull(uv_markers.astype(np.float32)).astype(np.int32)
    hull_mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    marker_hull_mask = hull_mask > 0

    ys_b, xs_b = np.nonzero(board_mask)
    uv_board = np.column_stack((xs_b, ys_b)).astype(np.float64)
    _, board_xyz_bicubic = eval_bicubic_on_pixels(model, coeff, uv_board, K, template_xy, uv_markers)

    # Ray-plane intersection for rigid PnP plane on every board pixel.
    n_pnp = R_pnp[:, 2]
    if n_pnp[2] > 0:
        n_pnp = -n_pnp
    p0_pnp = pts_pnp.mean(axis=0)
    rays = np.column_stack(
        (
            (uv_board[:, 0] - K[0, 2]) / K[0, 0],
            (uv_board[:, 1] - K[1, 2]) / K[1, 1],
            np.ones(len(uv_board)),
        )
    )
    denom = rays @ n_pnp
    t_ray = (p0_pnp @ n_pnp) / denom
    board_xyz_pnp = rays * t_ray[:, None]

    # Build dense HxW depth maps (NaN outside board_mask).
    depth_bicubic_map = np.full(gray.shape, np.nan, dtype=np.float32)
    depth_pnp_map = np.full(gray.shape, np.nan, dtype=np.float32)
    depth_bicubic_map[ys_b, xs_b] = board_xyz_bicubic[:, 2].astype(np.float32)
    depth_pnp_map[ys_b, xs_b] = board_xyz_pnp[:, 2].astype(np.float32)

    # Save diagnostic overlay of detected markers.
    x0, y0, w0, h0 = board_rect
    pad = 40
    vis = img.copy()
    cv2.rectangle(vis, (x0, y0), (x0 + w0, y0 + h0), (255, 180, 0), 2)
    for idx, (u, v) in enumerate(uv_markers):
        cv2.circle(vis, (int(round(u)), int(round(v))), 3, (0, 0, 255), -1)
        if idx in (0, 5, 42, 47):
            cv2.putText(
                vis,
                str(idx),
                (int(round(u)) + 4, int(round(v)) - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
    crop_vis = vis[
        max(0, y0 - pad) : min(img.shape[0], y0 + h0 + pad),
        max(0, x0 - pad) : min(img.shape[1], x0 + w0 + pad),
    ]
    cv2.imwrite(str(args.out_dir / "marker_detection_left_rect.png"), crop_vis)

    # Save numerical results.
    np.savez(
        args.out_dir / "marker_mono_result.npz",
        uv_markers=uv_markers,
        template_xy=template_xy,
        board_rect=np.asarray(board_rect, dtype=np.int32),
        board_mask=board_mask,
        marker_hull_mask=marker_hull_mask,
        bicubic_coeff=coeff,
        pts_bicubic_mm=pts_bicubic,
        pts_pnp_mm=pts_pnp,
        dense_bicubic_mm=dense_bicubic,
        depth_bicubic_map_mm=depth_bicubic_map,
        depth_pnp_map_mm=depth_pnp_map,
        K=K,
        rvec_pnp=rvec,
        tvec_pnp=tvec,
        normal_bicubic=n_bicubic,
        normal_pnp=n_pnp,
    )

    bicubic_vs_pnp = np.linalg.norm(pts_bicubic - pts_pnp, axis=1)
    summary = {
        "calibration_source": str(calib.get("calibration_source", "custom")),
        "board_rect": list(board_rect),
        "num_markers": int(len(uv_markers)),
        "surface_model_status": fit_info["status"],
        "surface_model_reprojection_rms_px": float(fit_info["reprojection_rms_px"]),
        "surface_model_metric_max": float(fit_info["metric_max_error"]),
        "surface_model_center_xyz_mm": pts_bicubic.mean(axis=0).tolist(),
        "surface_model_z_range_mm": [float(pts_bicubic[:, 2].min()), float(pts_bicubic[:, 2].max())],
        "surface_model_plane_fit_rms_mm": float(np.sqrt(np.mean(d_bicubic**2))),
        "surface_model_dense_plane_fit_rms_mm": float(np.sqrt(np.mean(d_dense**2))),
        "surface_model_normal": n_bicubic.tolist(),
        "pnp_reprojection_rms_px": pnp_reproj_rms,
        "pnp_center_xyz_mm": pts_pnp.mean(axis=0).tolist(),
        "pnp_z_range_mm": [float(pts_pnp[:, 2].min()), float(pts_pnp[:, 2].max())],
        "pnp_normal": n_pnp.tolist(),
        "bicubic_vs_pnp_3d_rms_mm": float(np.sqrt(np.mean(bicubic_vs_pnp**2))),
        "bicubic_vs_pnp_3d_max_mm": float(bicubic_vs_pnp.max()),
        "bicubic_vs_pnp_z_diff_mean_mm": float(np.mean(pts_bicubic[:, 2] - pts_pnp[:, 2])),
        "bicubic_vs_pnp_normal_angle_deg": float(
            np.degrees(np.arccos(np.clip(np.dot(n_bicubic, n_pnp), -1.0, 1.0)))
        ),
    }
    with open(args.out_dir / "marker_mono_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
