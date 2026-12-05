"""7x5 带 5 个大定位圆的黑底白圆点标定板公共检测、精化与相机取帧工具。

坐标系与单位约定：
- 标定板坐标系：+X 沿 7 列方向向右，+Y 沿 5 行方向向下，Z = 0，单位 mm。
- 大定位圆规范位置（0-indexed，row x col）：(0,2), (0,3), (2,0), (2,6), (4,3)，
  用于消除对称圆阵的 180° 旋转与镜像歧义，保证跨帧与跨相机点编号严格一致。
- 检测输出点顺序：按行优先展开的 (rows*cols, 1, 2) float32 像素坐标。
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_BOARD_COLS = 7
DEFAULT_BOARD_ROWS = 5
DEFAULT_SPACING_MM = 25.0
CANONICAL_LARGE_DOTS: frozenset[tuple[int, int]] = frozenset(
    {(0, 2), (0, 3), (2, 0), (2, 6), (4, 3)}
)
DEFAULT_LARGE_DIAMETER_RATIO = 1.35

_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16))
_OUTER4_GRID_XY = np.array(
    [[3.0, 0.0], [0.0, 2.0], [6.0, 2.0], [3.0, 4.0]],
    dtype=np.float32,
)
_ALL_GRID_XY = (
    np.mgrid[0:DEFAULT_BOARD_COLS, 0:DEFAULT_BOARD_ROWS]
    .T.reshape(-1, 2)
    .astype(np.float32)
)
_LARGE_FLAT_IDX = np.array([0 * 7 + 2, 0 * 7 + 3, 2 * 7 + 0, 2 * 7 + 6, 4 * 7 + 3])
_SMALL_FLAT_IDX = np.array(
    [
        i
        for i in range(DEFAULT_BOARD_COLS * DEFAULT_BOARD_ROWS)
        if i not in set(_LARGE_FLAT_IDX.tolist())
    ]
)


@dataclass(frozen=True)
class CodedCircleBoardConfig:
    """黑底白圆点（带 5 个大定位圆）对称圆阵标定板规格。"""

    cols: int = DEFAULT_BOARD_COLS
    rows: int = DEFAULT_BOARD_ROWS
    spacing_mm: float = DEFAULT_SPACING_MM
    large_dots: frozenset[tuple[int, int]] = CANONICAL_LARGE_DOTS
    large_diameter_ratio: float = DEFAULT_LARGE_DIAMETER_RATIO

    def __post_init__(self) -> None:
        if self.cols != DEFAULT_BOARD_COLS or self.rows != DEFAULT_BOARD_ROWS:
            raise ValueError(
                f"当前带大定位圆标定板检测器固定支持 {DEFAULT_BOARD_COLS}x{DEFAULT_BOARD_ROWS} 阵列，"
                f"收到 {self.cols}x{self.rows}"
            )
        if not math.isfinite(self.spacing_mm) or self.spacing_mm <= 0:
            raise ValueError(f"标定板圆心间距必须为正有限数，收到 {self.spacing_mm}")

    @property
    def board_size(self) -> tuple[int, int]:
        return self.cols, self.rows


def make_coded_board_object_points(board: CodedCircleBoardConfig) -> np.ndarray:
    """生成 (rows*cols, 3) float32 标定板物理坐标，单位 mm。"""
    grid = np.mgrid[0 : board.cols, 0 : board.rows].T.reshape(-1, 2)
    points = np.zeros((board.cols * board.rows, 3), dtype=np.float32)
    points[:, :2] = grid * float(board.spacing_mm)
    return points


def _extract_bright_blobs(
    work: np.ndarray,
    sigma: float,
    thresh: int,
    *,
    do_open: bool = False,
    max_blobs: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """用降采样高斯局部背景差分快速提取黑底上的高亮圆斑中心与等效直径。"""
    H, W = work.shape
    if sigma >= 12.0:
        small = cv2.resize(
            work,
            (max(1, W // 4), max(1, H // 4)),
            interpolation=cv2.INTER_AREA,
        )
        bg_small = cv2.GaussianBlur(small, (0, 0), sigma / 4.0)
        bg = cv2.resize(bg_small, (W, H), interpolation=cv2.INTER_LINEAR)
    elif sigma >= 6.0:
        small = cv2.resize(
            work,
            (max(1, W // 2), max(1, H // 2)),
            interpolation=cv2.INTER_AREA,
        )
        bg_small = cv2.GaussianBlur(small, (0, 0), sigma / 2.0)
        bg = cv2.resize(bg_small, (W, H), interpolation=cv2.INTER_LINEAR)
    else:
        bg = cv2.GaussianBlur(work, (0, 0), sigma)

    diff = cv2.subtract(work, bg)
    _, bw = cv2.threshold(diff, thresh, 255, cv2.THRESH_BINARY)
    if do_open:
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, _OPEN_KERNEL)

    n, _, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n <= 1:
        return np.empty((0, 2), np.float32), np.empty((0,), np.float32)

    xs = stats[1:, cv2.CC_STAT_LEFT]
    ys = stats[1:, cv2.CC_STAT_TOP]
    ws = stats[1:, cv2.CC_STAT_WIDTH]
    hs = stats[1:, cv2.CC_STAT_HEIGHT]
    areas = stats[1:, cv2.CC_STAT_AREA]
    aspect = np.maximum(ws, hs) / np.maximum(np.minimum(ws, hs), 1)
    fill = areas / np.maximum(ws * hs, 1)
    keep = (
        (areas >= 3)
        & (areas <= 0.12 * H * W)
        & (xs > 0)
        & (ys > 0)
        & (xs + ws < W)
        & (ys + hs < H)
        & (aspect <= 3.2)
        & (fill >= 0.45)
    )
    if not np.any(keep):
        return np.empty((0, 2), np.float32), np.empty((0,), np.float32)

    pts = centroids[1:][keep].astype(np.float32)
    diams = np.sqrt(4.0 * areas[keep].astype(np.float32) / np.pi)
    iu = np.clip(np.rint(pts[:, 0]).astype(int), 0, W - 1)
    iv = np.clip(np.rint(pts[:, 1]).astype(int), 0, H - 1)
    peak_ok = diff[iv, iu] >= max(thresh + 2, 10)
    pts, diams = pts[peak_ok], diams[peak_ok]
    if len(pts) > max_blobs:
        # 杂乱场景下优先保留面积最大的前 max_blobs 个高亮圆斑
        top = np.argpartition(diams, -max_blobs)[-max_blobs:]
        pts, diams = pts[top], diams[top]
    return pts, diams


def _quad_geometry_valid(
    pA: np.ndarray,
    pB: np.ndarray,
    pL: np.ndarray,
    pR: np.ndarray,
    pD: np.ndarray,
    dab: float,
) -> bool:
    """对 5 个大定位圆做 O(1) 凸四边形方向、平行度与对角线交汇预检，先于单应性求解剪枝。"""
    vx_x = float(pB[0] - pA[0])
    vx_y = float(pB[1] - pA[1])
    lr_x = float(pR[0] - pL[0])
    lr_y = float(pR[1] - pL[1])
    lr_len = math.hypot(lr_x, lr_y)
    if lr_len < 2.0 * dab or lr_len > 14.0 * dab:
        return False
    # L->R 与 A->B 同向（允许大透视倾角下偏角达 ~65°）
    if vx_x * lr_x + vx_y * lr_y <= 0.35 * dab * lr_len:
        return False

    # 图像坐标系（+X 向右、+Y 向下）中，B 在 L->R 上方，D 在 L->R 下方，形成正定向凸四边形 B-R-D-L
    bl_x, bl_y = float(pB[0] - pL[0]), float(pB[1] - pL[1])
    dl_x, dl_y = float(pD[0] - pL[0]), float(pD[1] - pL[1])
    if bl_x * lr_y - bl_y * lr_x <= 0.0:
        return False
    if lr_x * dl_y - lr_y * dl_x <= 0.0:
        return False
    bd_x, bd_y = float(pD[0] - pB[0]), float(pD[1] - pB[1])
    br_x, br_y = float(pR[0] - pB[0]), float(pR[1] - pB[1])
    if br_x * bd_y - br_y * bd_x <= 0.0:
        return False
    if bd_x * (-bl_y) - bd_y * (-bl_x) <= 0.0:
        return False

    # 标定板上 B-D 与 L-R 的中点均重合于 (3,2)，透视投影下两者偏差远小于 L-R 跨度
    mid_dx = 0.5 * (float(pB[0] + pD[0]) - float(pL[0] + pR[0]))
    mid_dy = 0.5 * (float(pB[1] + pD[1]) - float(pL[1] + pR[1]))
    if mid_dx * mid_dx + mid_dy * mid_dy > (0.35 * lr_len) ** 2:
        return False
    return True


def _verify_five_large_dots(
    pA: np.ndarray,
    pB: np.ndarray,
    pL: np.ndarray,
    pR: np.ndarray,
    pD: np.ndarray,
    local_pts: np.ndarray,
    local_diams: np.ndarray,
    dab: float,
    board: CodedCircleBoardConfig,
) -> np.ndarray | None:
    """用 4 点解析透视变换快速校验第 5 大圆 A，通过后再做全部 35 圆匹配与单应性检验。"""
    dst4 = np.array([pB, pL, pR, pD], dtype=np.float32)
    H_mat = cv2.getPerspectiveTransform(_OUTER4_GRID_XY, dst4)
    # 标量投影 A=(2, 0)：A 紧邻 B=(3, 0)，真实单应性下投影误差远小于 0.30*dab，未通过直接剪枝
    denom = float(H_mat[2, 0] * 2.0 + H_mat[2, 2])
    if abs(denom) < 1e-7:
        return None
    ax = float(H_mat[0, 0] * 2.0 + H_mat[0, 2]) / denom
    ay = float(H_mat[1, 0] * 2.0 + H_mat[1, 2]) / denom
    if (ax - float(pA[0])) ** 2 + (ay - float(pA[1])) ** 2 > (0.30 * dab) ** 2:
        return None

    expected = board.rows * board.cols
    proj35 = cv2.perspectiveTransform(
        _ALL_GRID_XY.reshape(-1, 1, 2), H_mat
    ).reshape(-1, 2)
    p57 = proj35.reshape(board.rows, board.cols, 2)
    min_step = min(
        float(np.min(np.linalg.norm(np.diff(p57, axis=1), axis=2))),
        float(np.min(np.linalg.norm(np.diff(p57, axis=0), axis=2))),
    )
    if min_step <= 2.0:
        return None

    # 用平方距离替代范数避免 35xN 开方开销
    diff_xy = proj35[:, None, :] - local_pts[None, :, :]
    sq35 = diff_xy[..., 0] ** 2 + diff_xy[..., 1] ** 2
    best_l = np.argmin(sq35, axis=1)
    max_sq = float(np.max(sq35[np.arange(expected), best_l]))
    if max_sq > (0.45 * min_step) ** 2:
        return None
    if len(set(best_l.tolist())) != expected:
        return None

    d_large = local_diams[best_l[_LARGE_FLAT_IDX]]
    d_small = local_diams[best_l[_SMALL_FLAT_IDX]]
    if float(np.min(d_large)) < 1.22 * float(np.median(d_small)):
        return None

    matched = local_pts[best_l]
    H35, _ = cv2.findHomography(_ALL_GRID_XY, matched, method=0)
    if H35 is None:
        return None
    reproj = cv2.perspectiveTransform(
        _ALL_GRID_XY.reshape(-1, 1, 2), H35
    ).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((reproj - matched) ** 2, axis=1))))
    if rms > 0.14 * min_step:
        return None

    g57 = matched.reshape(board.rows, board.cols, 2)
    v1 = g57[0, board.cols - 1] - g57[0, 0]
    v2 = g57[board.rows - 1, 0] - g57[0, 0]
    if float(v1[0] * v2[1] - v1[1] * v2[0]) <= 0.0:
        return None
    return matched.reshape(expected, 1, 2)


def _match_five_large_dots(
    pts: np.ndarray,
    local_pts: np.ndarray,
    local_diams: np.ndarray,
    large_cand: list[int],
    idx1: int,
    idx2: int,
    dab: float,
    board: CodedCircleBoardConfig,
    top_k: int,
    seen: set[tuple[int, int, int, int, int]],
) -> np.ndarray | None:
    """给定候选大圆对 (idx1, idx2) 与其余大圆候选集，去重并剪枝建立 35 圆规范单应性。"""
    if len(large_cand) < 3:
        return None
    lc_pts = pts[large_cand]

    for iA, iB in ((idx1, idx2), (idx2, idx1)):
        pA, pB = pts[iA], pts[iB]
        vx = pB - pA
        vy_base = np.array([-vx[1], vx[0]], dtype=np.float32)

        for aspect_y in (1.0, 1.75, 0.55):
            vy = vy_base * aspect_y
            est_L = pA - 2.0 * vx + 2.0 * vy
            est_R = pB + 3.0 * vx + 2.0 * vy
            est_D = pB + 4.0 * vy
            dL = np.hypot(lc_pts[:, 0] - est_L[0], lc_pts[:, 1] - est_L[1])
            dR = np.hypot(lc_pts[:, 0] - est_R[0], lc_pts[:, 1] - est_R[1])
            dD = np.hypot(lc_pts[:, 0] - est_D[0], lc_pts[:, 1] - est_D[1])
            tol = dab * max(1.0, aspect_y)
            if dL.min() > 2.6 * tol or dR.min() > 2.8 * tol or dD.min() > 3.0 * tol:
                continue

            top_L = [large_cand[k] for k in np.argsort(dL)[:top_k] if dL[k] <= 2.6 * tol]
            top_R = [large_cand[k] for k in np.argsort(dR)[:top_k] if dR[k] <= 2.8 * tol]
            top_D = [large_cand[k] for k in np.argsort(dD)[:top_k] if dD[k] <= 3.0 * tol]

            for iL in top_L:
                pL = pts[iL]
                for iR in top_R:
                    if iR == iL:
                        continue
                    pR = pts[iR]
                    for iD in top_D:
                        if iD in (iL, iR):
                            continue
                        key = (iA, iB, iL, iR, iD)
                        if key in seen:
                            continue
                        seen.add(key)
                        pD = pts[iD]
                        if not _quad_geometry_valid(pA, pB, pL, pR, pD, dab):
                            continue
                        matched = _verify_five_large_dots(
                            pA, pB, pL, pR, pD, local_pts, local_diams, dab, board
                        )
                        if matched is not None:
                            return matched
    return None


def _find_coded_grid_homography(
    pts: np.ndarray,
    diams: np.ndarray,
    board: CodedCircleBoardConfig,
    *,
    fast: bool = False,
) -> np.ndarray | None:
    """利用首行共线小圆预筛与 5 大定位圆拓扑几何特征建立透视单应性，定位全部 35 圆。"""
    n_pts = len(pts)
    expected = board.rows * board.cols
    if n_pts < expected:
        return None

    dx = pts[:, 0:1] - pts[None, :, 0]
    dy = pts[:, 1:2] - pts[None, :, 1]
    dmat = np.hypot(dx, dy)
    iu, ju = np.triu_indices(n_pts, k=1)
    di, dj = diams[iu], diams[ju]
    d_mean = 0.5 * (di + dj)
    d_ab = dmat[iu, ju]
    cand_ids = np.flatnonzero(
        (d_mean >= 3.2)
        & (dj >= 0.65 * di)
        & (dj <= 1.55 * di)
        & (d_ab >= 0.90 * d_mean)
        & (d_ab <= 4.20 * d_mean)
    )
    if len(cand_ids) == 0:
        return None

    # 向量化首行共线小圆预筛：真大圆对 A=(2,0), B=(3,0) 左右紧邻 (1,0) 与 (4,0) 两个小圆
    ci = iu[cand_ids]
    cj = ju[cand_ids]
    dm_c = d_mean[cand_ids]
    dab_c = d_ab[cand_ids]
    p_left = 2.0 * pts[ci] - pts[cj]
    p_right = 2.0 * pts[cj] - pts[ci]
    tol_flank_sq = (0.48 * dab_c) ** 2
    flank_small = (diams[None, :] >= 0.25 * dm_c[:, None]) & (
        diams[None, :] <= 0.85 * dm_c[:, None]
    )
    sq_left = (p_left[:, 0:1] - pts[None, :, 0]) ** 2 + (
        p_left[:, 1:2] - pts[None, :, 1]
    ) ** 2
    sq_right = (p_right[:, 0:1] - pts[None, :, 0]) ** 2 + (
        p_right[:, 1:2] - pts[None, :, 1]
    ) ** 2
    has_flanks = np.any(
        flank_small & (sq_left <= tol_flank_sq[:, None]), axis=1
    ) & np.any(flank_small & (sq_right <= tol_flank_sq[:, None]), axis=1)
    keep_c = np.flatnonzero(has_flanks)
    if len(keep_c) == 0:
        return None

    # 向量化邻域小圆/大圆计数打分
    ci = ci[keep_c]
    cj = cj[keep_c]
    dm_c = dm_c[keep_c]
    dab_c = dab_c[keep_c]
    in_r = dmat[ci] <= 9.0 * dab_c[:, None]
    small_cnts = np.count_nonzero(
        in_r
        & (diams[None, :] >= 0.25 * dm_c[:, None])
        & (diams[None, :] <= 0.80 * dm_c[:, None]),
        axis=1,
    )
    large_cnts = np.count_nonzero(
        in_r
        & (diams[None, :] >= 0.58 * dm_c[:, None])
        & (diams[None, :] <= 1.72 * dm_c[:, None]),
        axis=1,
    )
    valid_c = np.flatnonzero((small_cnts >= 20) & (large_cnts >= 5))
    if len(valid_c) == 0:
        return None

    scores = small_cnts[valid_c] - 2 * np.abs(large_cnts[valid_c] - 5)
    order = valid_c[np.argsort(-scores)]
    max_pairs = 8 if fast else 16

    for k_idx in order[:max_pairs]:
        idx1 = int(ci[k_idx])
        idx2 = int(cj[k_idx])
        dm = float(dm_c[k_idx])
        dab = float(dab_c[k_idx])
        mid = 0.5 * (pts[idx1] + pts[idx2])
        dist_mid = np.hypot(pts[:, 0] - mid[0], pts[:, 1] - mid[1])
        local_idx = np.flatnonzero(dist_mid <= 10.0 * dab)
        if len(local_idx) < expected:
            continue
        local_pts = pts[local_idx]
        local_diams = diams[local_idx]
        seen: set[tuple[int, int, int, int, int]] = set()

        # 优先在直径 >= 0.65*dm 的大圆候选中匹配，覆盖大倾角透视缩小同时排除绝大多数小圆
        strict_cand = [
            int(k)
            for k in np.flatnonzero(
                (dist_mid <= 9.0 * dab) & (diams >= 0.65 * dm) & (diams <= 1.80 * dm)
            )
            if k not in (idx1, idx2)
        ]
        matched = _match_five_large_dots(
            pts, local_pts, local_diams, strict_cand, idx1, idx2, dab, board, 2, seen
        )
        if matched is not None:
            return matched

        # 极端倾角下放宽下限至 0.55*dm 回退；实时预览下仅取前 2 近邻以控制最坏耗时
        relaxed_cand = [
            int(k)
            for k in np.flatnonzero(
                (dist_mid <= 9.0 * dab) & (diams >= 0.55 * dm) & (diams <= 1.80 * dm)
            )
            if k not in (idx1, idx2)
        ]
        matched = _match_five_large_dots(
            pts,
            local_pts,
            local_diams,
            relaxed_cand,
            idx1,
            idx2,
            dab,
            board,
            2 if fast else 4,
            seen,
        )
        if matched is not None:
            return matched
    return None


def refine_circle_centers_fullres(
    gray: np.ndarray,
    initial_points: np.ndarray,
    board: CodedCircleBoardConfig,
) -> tuple[bool, np.ndarray]:
    """在全分辨率灰度图上对每个圆斑做局部 Otsu 与亮度加权质心亚像素精化，并校验单应性一致性。"""
    H, W = gray.shape
    pts = initial_points.reshape(board.rows, board.cols, 2).astype(np.float64).copy()
    d_col = np.linalg.norm(np.diff(pts, axis=1), axis=2)
    d_row = np.linalg.norm(np.diff(pts, axis=0), axis=2)
    pitch = float(np.median(np.concatenate([d_col.ravel(), d_row.ravel()])))
    refined_count = 0

    for r in range(board.rows):
        for c in range(board.cols):
            is_large = (r, c) in board.large_dots
            rad = max(5, int(round(pitch * (0.43 if is_large else 0.28))))
            cx, cy = pts[r, c]
            x0 = max(0, int(round(cx)) - rad)
            y0 = max(0, int(round(cy)) - rad)
            x1 = min(W, int(round(cx)) + rad + 1)
            y1 = min(H, int(round(cy)) + rad + 1)
            patch = gray[y0:y1, x0:x1]
            if patch.size < 16:
                continue

            _, bw = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
            pcx, pcy = cx - x0, cy - y0
            best_k = -1
            best_d = math.inf
            for k in range(1, n):
                if stats[k, cv2.CC_STAT_AREA] < 4:
                    continue
                yy, xx = np.nonzero(labels == k)
                d = float(np.hypot(xx.mean() - pcx, yy.mean() - pcy))
                if d < best_d:
                    best_d = d
                    best_k = k

            if best_k > 0 and best_d < rad * 0.65:
                mask = labels == best_k
                bg_vals = patch[~mask]
                bg = float(np.percentile(bg_vals, 30)) if bg_vals.size else 0.0
                in_med = float(np.median(patch[mask]))
                if in_med - bg >= 15.0:
                    yy, xx = np.nonzero(mask)
                    wts = np.maximum(patch[mask].astype(np.float64) - bg, 1.0)
                    pts[r, c, 0] = x0 + float(np.average(xx, weights=wts))
                    pts[r, c, 1] = y0 + float(np.average(yy, weights=wts))
                    refined_count += 1

    flat = pts.reshape(-1, 2).astype(np.float32)
    if refined_count < board.rows * board.cols - 2:
        return False, flat.reshape(-1, 1, 2)

    H35, _ = cv2.findHomography(_ALL_GRID_XY, flat, method=0)
    if H35 is None:
        return False, flat.reshape(-1, 1, 2)
    reproj = cv2.perspectiveTransform(_ALL_GRID_XY.reshape(-1, 1, 2), H35).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((reproj - flat) ** 2, axis=1))))
    if rms > max(3.5, 0.08 * pitch):
        return False, flat.reshape(-1, 1, 2)
    return True, flat.reshape(-1, 1, 2)


def detect_coded_circle_board(
    gray: np.ndarray,
    board: CodedCircleBoardConfig,
    *,
    scale: float | None = None,
    fast: bool = False,
) -> tuple[bool, np.ndarray | None]:
    """检测 7x5 带 5 个大定位圆的黑底白圆点标定板，返回规范顺序的 (35, 1, 2) float32 像素坐标。

    采用降采样高斯局部背景差分 + 首行共线小圆预筛 + 5 大定位圆透视单应性匹配：
    - 抗室内杂点、黑板反光、曝光波动、大倾角及 0°~360° 任意旋转；
    - scale 省略时按分辨率自适应（长边 <= 1000 px 用 1.0，更高分辨率用 0.45）；
    - fast=True 用于实时预览（毫秒级）；fast=False 增加多尺度/CLAHE 回退并在全分辨率精化亚像素圆心。
    """
    eff_scale = (
        (1.0 if max(gray.shape[:2]) <= 1000 else 0.45)
        if scale is None
        else float(scale)
    )
    if eff_scale != 1.0:
        work = cv2.resize(
            gray, dsize=None, fx=eff_scale, fy=eff_scale, interpolation=cv2.INTER_LINEAR
        )
    else:
        work = gray

    passes = (
        (
            (False, 16.0, 28, False),
            (False, 36.0, 28, False),
            (True, 18.0, 24, True),
        )
        if fast
        else (
            (False, 16.0, 28, False),
            (False, 36.0, 28, False),
            (True, 18.0, 24, True),
            (True, 36.0, 22, True),
            (True, 10.0, 20, True),
        )
    )
    max_blobs = 160 if fast else 220

    work_clahe: np.ndarray | None = None
    for use_clahe, sigma, thresh, do_open in passes:
        src = work
        if use_clahe:
            if work_clahe is None:
                work_clahe = _CLAHE.apply(work)
            src = work_clahe
        pts, diams = _extract_bright_blobs(
            src, sigma, thresh, do_open=do_open, max_blobs=max_blobs
        )
        found_pts = _find_coded_grid_homography(pts, diams, board, fast=fast)
        if found_pts is not None:
            full_pts = (found_pts / eff_scale).astype(np.float32)
            if not fast:
                ok_ref, refined = refine_circle_centers_fullres(gray, full_pts, board)
                if ok_ref:
                    return True, refined
                continue
            return True, full_pts
    return False, None


class LatestFrameGrabber:
    """后台线程持续取帧，始终只保留最新一帧以消除 V4L2 缓冲积压延迟。"""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._stopped = False
        self._pending_exposure: tuple[bool, float | None] | None = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_exposure(self, *, auto: bool, value: float | None = None) -> None:
        """在取帧线程内排队切换自动/手动曝光，保证对 VideoCapture 的单线程访问。"""
        with self._lock:
            self._pending_exposure = (auto, value)

    def _apply_pending_exposure(self) -> None:
        with self._lock:
            pending = self._pending_exposure
            self._pending_exposure = None
        if pending is None:
            return
        auto, value = pending
        if auto:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
        else:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            if value is not None:
                self._cap.set(cv2.CAP_PROP_EXPOSURE, float(value))

    def _loop(self) -> None:
        while not self._stopped:
            self._apply_pending_exposure()
            ok, frame = self._cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
                    self._seq += 1

    def read_latest(self, last_seq: int) -> tuple[int, np.ndarray | None]:
        with self._lock:
            if self._frame is None or self._seq == last_seq:
                return self._seq, None
            return self._seq, self._frame

    def stop(self) -> None:
        self._stopped = True
        self._thread.join(timeout=1.0)


def draw_coded_board_overlay(
    canvas: np.ndarray,
    found: bool,
    corners: np.ndarray | None,
    board: CodedCircleBoardConfig,
    label: str,
    scale: float = 1.0,
) -> None:
    """在显示画布上绘制标定板拓扑连线、原点 0 标识与 5 个大定位圆高亮圈。"""
    if found and corners is not None:
        scaled = (corners * scale).astype(np.float32)
        cv2.drawChessboardCorners(canvas, board.board_size, scaled, found)
        pts = scaled.reshape(board.rows, board.cols, 2)
        p0 = tuple(np.rint(pts[0, 0]).astype(int))
        cv2.circle(canvas, p0, 6, (0, 255, 255), 2)
        cv2.putText(
            canvas,
            "0",
            (p0[0] + 6, p0[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )
        for r, c in board.large_dots:
            p = tuple(np.rint(pts[r, c]).astype(int))
            cv2.circle(canvas, p, 7, (255, 0, 255), 2)
    color = (0, 220, 0) if found else (0, 0, 255)
    cv2.putText(
        canvas,
        f"{label}: {'OK' if found else 'SEARCHING'}",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        color,
        2,
        cv2.LINE_AA,
    )
