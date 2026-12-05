"""Rigid registration, plots and error statistics for paired sphere centers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

if TYPE_CHECKING:
    from .runner import Sample


def rigid_transform(camera_mm: np.ndarray, truth_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find R, t such that row vectors camera_mm @ R.T + t match truth_mm."""
    if len(camera_mm) < 3:
        raise ValueError('刚体配准需要至少三个非共线的有效对应点')
    camera_mean, truth_mean = camera_mm.mean(axis=0), truth_mm.mean(axis=0)
    covariance = (camera_mm - camera_mean).T @ (truth_mm - truth_mean)
    u, singular, vh = np.linalg.svd(covariance)
    if singular[1] <= 1e-10 * singular[0]:
        raise ValueError('刚体配准需要至少三个非共线的有效对应点')
    handedness = np.linalg.det(vh.T @ u.T)
    rotation = vh.T @ np.diag([1., 1., np.sign(handedness)]) @ u.T
    return rotation, truth_mean - rotation @ camera_mean


def stats(values: np.ndarray) -> dict:
    return dict(
        count=len(values), rmse=float(np.sqrt(np.mean(values**2))), mean=float(values.mean()),
        median=float(np.median(values)), p95=float(np.percentile(values, 95)),
        minimum=float(values.min()), maximum=float(values.max()),
    )


def plot_trajectory(path: Path, ids: np.ndarray, truth: np.ndarray, aligned: np.ndarray,
                    fallback: np.ndarray) -> None:
    # Use the first WinRDS position as the common plot origin for legible ticks.
    truth, aligned = truth - truth[0], aligned - truth[0]
    valid = np.isfinite(aligned).all(axis=1)
    figure = Figure(figsize=(11.5, 6.7), layout='constrained')
    FigureCanvasAgg(figure)
    figure.suptitle('Sphere-center trajectory after 3D rigid registration', fontsize=16)
    grid = figure.add_gridspec(2, 2, height_ratios=(1, .54), wspace=.12)
    axis = figure.add_subplot(grid[0, 0], projection='3d')
    axis.plot(*truth.T, color='#263650', marker='o', ms=3, label='WinRDS ground truth')
    axis.plot(*aligned.T, color='#cf582b', marker='o', ms=3, label='Reconstruction')
    axis.add_collection3d(Line3DCollection(np.stack((truth[valid], aligned[valid]), axis=1),
                                           colors='#78909c', alpha=.65, linewidths=.8))
    span = np.ptp(np.vstack((truth, aligned[valid])), axis=0)
    axis.set_box_aspect(np.maximum(span, .1 * max(span)), zoom=.88)
    axis.set_xlabel('X (mm)', labelpad=12)
    axis.set_ylabel('Y (mm)', labelpad=8)
    axis.set_zlabel('Z (mm)', labelpad=6)
    axis.tick_params(pad=0)
    axis.zaxis.set_major_locator(MaxNLocator(3))
    axis.set_proj_type('ortho')
    axis.view_init(elev=31, azim=-63)
    for panel, (first, second) in enumerate(((0, 1), (0, 2), (1, 2)), start=1):
        plane = figure.add_subplot(grid[panel // 2, panel % 2])
        plane.plot(truth[:, first], truth[:, second], 'o-', ms=3, color='#263650')
        plane.plot(aligned[:, first], aligned[:, second], 'o-', ms=3, color='#cf582b')
        for expected, reconstructed in zip(truth[valid], aligned[valid], strict=True):
            plane.plot([expected[first], reconstructed[first]],
                       [expected[second], reconstructed[second]], color='#78909c', lw=.7, alpha=.7)
        for index in (0, len(ids) - 1):
            plane.annotate(f'#{ids[index]}', truth[index, [first, second]],
                           xytext=(4, 5), textcoords='offset points', fontsize=8, color='#263650')
        plane.set(xlabel=f'{"XYZ"[first]} (mm)', ylabel=f'{"XYZ"[second]} (mm)')
        plane.set_aspect('equal', adjustable='box')
        plane.grid(alpha=.2)
        if fallback.any():
            plane.plot(aligned[fallback, first], aligned[fallback, second], 'o', ms=5,
                       mfc='white', mec='#cf582b', zorder=4)
    if fallback.any():
        axis.plot(*aligned[fallback].T, 'o', ms=5, mfc='white', mec='#cf582b',
                  label='Fallback cap')
    axis.legend(loc='upper left', fontsize=8, frameon=False)
    figure.supxlabel('WinRDS axes with the first ground-truth center as origin', fontsize=10)
    figure.savefig(path, dpi=180)


def plot_errors(path: Path, ids: np.ndarray, signed: np.ndarray, cap_rmse: np.ndarray,
                *, id_label: str = 'WinRDS point ID') -> None:
    figure = Figure(figsize=(11, 8), layout='constrained')
    FigureCanvasAgg(figure)
    figure.suptitle('Sphere-center trajectory errors', fontsize=16)
    distance_axis, signed_axis, cap_axis = figure.subplots(3, 1, sharex=True)
    distance_axis.plot(ids, np.linalg.norm(signed, axis=1), 'o-', color='#cf582b', ms=4)
    distance_axis.set(title='Global rigid registration', ylabel='3D position error (mm)', ylim=(0, None))
    for values, name, color in zip(signed.T, 'XYZ', ('#52759b', '#cb6339', '#32806c'), strict=True):
        signed_axis.plot(ids, values, 'o-', color=color, ms=3, label=name)
    signed_axis.axhline(0, color='#78909c', lw=.8)
    signed_axis.set(ylabel='Signed residual (mm)')
    signed_axis.legend(ncols=3)
    cap_axis.plot(ids, cap_rmse, 'o-', color='#5b668c', ms=4)
    cap_axis.set(xlabel=id_label, ylabel='Sphere-cap radial RMSE (mm)', ylim=(0, None))
    for axis in (distance_axis, signed_axis, cap_axis):
        axis.grid(alpha=.22)
    figure.savefig(path, dpi=180)


def write_analysis(path: Path, summary: dict) -> None:
    distance = summary['position_error_mm']
    length = summary['matched_path_length_mm']
    timing = summary['image_delay_ms']
    fit = summary['sphere_cap_radial_rmse_mm']
    parameters = summary['inputs']
    scan = parameters['depth_scan']
    length_difference = (f"，相差 {length['difference_percent']:+.2f}%"
                         if length['difference_percent'] is not None else '')
    convergence_line = (f"在连续 {scan['stable_steps']} 个扩展步中，3D 球心相对窗口均值的最大漂移须 ≤ "
                        f"{scan['center_drift_tol_mm']:g} mm。")
    lines = [
        f"{parameters['sphere_diameter_mm']:g} mm 压球轨迹重建与配准误差",
        '',
        f"采集目录 {parameters['session_directory']}",
        f"法向模型 {parameters['model']}",
        f"参考图 {parameters['reference_image']}",
        '',
        f"成功拟合 {summary['paired_centers']}/{summary['input_frames']} 帧。按 points.csv 的 point_id 和图像路径逐帧对应。",
        '使用仓库相机 BT.709 逆传递曲线将图像转为线性 RGB，再按单图流程重建整体和局部形变。',
        f"以位移低于 −{parameters['contact_threshold_mm']:g} mm 的连通区域为候选，先扫描最大区域。"
        '最大区域未收敛时，按各候选区域光度有效点的最深位移依次尝试。',
        f"固定球半径 {parameters['sphere_diameter_mm'] / 2:g} mm，按 {scan['step_mm']:g} mm 从最深处扩大选区，每级至少 {scan['min_fit_points']} 点。",
        convergence_line,
    ]
    if summary['minimum_scan_rmse_point_ids']:
        lines.append(f"补算点 {summary['minimum_scan_rmse_point_ids']} 使用候选区中最小球心漂移窗口的拟合。"
                     '完整窗口不足时，使用该候选区径向 RMSE 最低的拟合。')
    lines.extend([
        '用全部有效的同编号球心等权求解一组从相机到 WinRDS 的旋转和平移，尺度固定为 1。逐帧误差使用这组变换计算。',
        '',
        '误差统计（单位 mm）',
        f"三维逐点误差   RMSE {distance['rmse']:.3f}  均值 {distance['mean']:.3f}  中位数 {distance['median']:.3f}  P95 {distance['p95']:.3f}  最大 {distance['maximum']:.3f}",
        'WinRDS 各轴 RMSE   ' + '  '.join(f'{axis} {value:.3f}' for axis, value in
                                            summary['axis_rmse_mm'].items()),
        f"球冠径向 RMSE   逐帧中位数 {fit['median']:.3f}  P95 {fit['p95']:.3f}  最大 {fit['maximum']:.3f}",
        f"对应相邻段折线总长（{length['segments']} 段）   重建 {length['reconstruction']:.3f}  真值 {length['ground_truth']:.3f}{length_difference}",
        '',
        '配准后误差最大的点',
    ])
    for outlier in summary['largest_errors']:
        dx, dy, dz = outlier['residual_xyz_mm']
        lines.append(f"#{outlier['point_id']:02d}  三维 {outlier['distance_mm']:.3f}  "
                     f"(ΔX, ΔY, ΔZ) = ({dx:+.3f}, {dy:+.3f}, {dz:+.3f})  "
                     f"球冠 RMSE {outlier['cap_rmse_mm']:.3f}（{outlier['fit_points']} 个拟合点）")
    top_share = summary['largest_three_squared_error_fraction']
    if top_share is not None:
        lines.append(f'误差最大的三个点占三维平方误差之和的 {top_share:.1%}。')
    strict = summary['strict_only_position_error_mm']
    fallback = summary['minimum_scan_rmse_position_error_mm']
    if strict and fallback:
        lines.append(f"仅用达到稳定条件的 {strict['count']} 点重新配准并评分，三维 RMSE {strict['rmse']:.3f} mm。"
                     f"全轨迹配准中的 {fallback['count']} 个补算点三维 RMSE 为 {fallback['rmse']:.3f} mm。")
    if summary['failed_point_ids']:
        lines.append(f"拟合失败点 {summary['failed_point_ids']}，具体阶段与原因见 frames.csv。")
    if summary['negative_baseline_center_ids']:
        lines.append(f"稳定收敛帧中，球心落在估计基准面负侧的点 {summary['negative_baseline_center_ids']}，均参与配准。")
    lines.extend(('', '球冠径向 RMSE 描述局部曲面贴合。轨迹残差同时包含整体面与局部形变重建、球心拟合及采集对应误差。'))
    if parameters.get('alignment_method') == 'capture_elapsed_interpolation':
        lines.append('按视频采集时间插值得到 WinRDS 对应坐标。实际硬件延时需由采集端测量。')
    else:
        lines.append(f"该批采用软件触发，点记录到图像读取结束的延迟为 {timing['minimum']:.1f}–{timing['maximum']:.1f} ms，中位数 {timing['median']:.1f} ms。评估沿用原始编号对应。")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_results(output: Path, samples: list[Sample], records: list[dict], inputs: dict) -> dict:
    ids = np.array([sample.point_id for sample in samples])
    truth = np.stack([sample.truth_mm for sample in samples])
    camera = np.array([record['center_mm'] if record['center_mm'] is not None else [np.nan] * 3
                       for record in records])
    valid = np.isfinite(camera).all(axis=1)
    if valid.sum() < 3:
        raise ValueError(f'仅 {valid.sum()}/{len(samples)} 帧拟合成功，配准需要至少 3 帧。详见 frames.csv')
    rotation, translation = rigid_transform(camera[valid], truth[valid])
    aligned = camera @ rotation.T + translation
    signed = aligned - truth
    distance = np.linalg.norm(signed, axis=1)
    cap_rmse = np.array([record['cap_rmse_mm'] for record in records], dtype=float)
    fallback = np.array([record.get('selection_method') in ('minimum_scan_rmse', 'minimum_center_drift')
                         for record in records])
    for index, record in enumerate(records):
        record.update(aligned_mm=aligned[index].tolist() if valid[index] else None,
                      error_xyz_mm=signed[index].tolist() if valid[index] else None,
                      error_3d_mm=float(distance[index]) if valid[index] else None)

    adjacent = valid[1:] & valid[:-1] & (np.diff(ids) == 1)
    reconstruction_length = float(np.linalg.norm(np.diff(aligned, axis=0)[adjacent], axis=1).sum())
    truth_length = float(np.linalg.norm(np.diff(truth, axis=0)[adjacent], axis=1).sum())
    worst = np.flatnonzero(valid)[np.argsort(distance[valid])[-5:][::-1]]
    squared_error = float(np.sum(distance[valid]**2))
    strict_error = None
    strict = valid & ~fallback
    if fallback.any() and strict.sum() >= 3:
        try:
            strict_rotation, strict_translation = rigid_transform(camera[strict], truth[strict])
        except ValueError:
            pass
        else:
            strict_residual = camera[strict] @ strict_rotation.T + strict_translation - truth[strict]
            strict_error = stats(np.linalg.norm(strict_residual, axis=1))
    summary = dict(
        inputs=inputs, input_frames=len(samples), paired_centers=int(valid.sum()),
        failed_point_ids=ids[~valid].tolist(),
        minimum_scan_rmse_point_ids=ids[fallback].tolist(),
        minimum_scan_rmse_position_error_mm=stats(distance[fallback]) if fallback.any() else None,
        strict_only_position_error_mm=strict_error,
        negative_baseline_center_ids=[int(point_id) for point_id, record in zip(ids, records, strict=True)
                                      if 'center_negative_side' in record['warnings']],
        registration=dict(convention='truth_mm = R @ camera_mm + t_mm', rotation=rotation.tolist(),
                          determinant=float(np.linalg.det(rotation)), translation_mm=translation.tolist()),
        position_error_mm=stats(distance[valid]),
        axis_rmse_mm=dict(zip('XYZ', np.sqrt(np.mean(signed[valid]**2, axis=0)).tolist(), strict=True)),
        sphere_cap_radial_rmse_mm=stats(cap_rmse[valid]),
        matched_path_length_mm=dict(segments=int(adjacent.sum()), reconstruction=reconstruction_length,
                                   ground_truth=truth_length, difference_percent=(
                                       100 * (reconstruction_length / truth_length - 1) if truth_length else None)),
        image_delay_ms=(None if inputs.get('alignment_method') == 'capture_elapsed_interpolation'
                        else stats(np.array([sample.image_delay_ms for sample in samples]))),
        largest_three_squared_error_fraction=(float(np.sum(distance[worst[:3]]**2)) / squared_error
                                              if squared_error else None),
        largest_errors=[dict(point_id=int(ids[i]), distance_mm=float(distance[i]),
                             residual_xyz_mm=signed[i].tolist(), cap_rmse_mm=float(cap_rmse[i]),
                             fit_points=records[i]['fit_points']) for i in worst],
    )
    (output / 'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
                                         + '\n', encoding='utf-8')
    write_analysis(output / 'analysis.txt', summary)
    plot_trajectory(output / 'trajectory_aligned.png', ids, truth, aligned, fallback)
    plot_errors(output / 'errors.png', ids, signed, cap_rmse)
    return summary
