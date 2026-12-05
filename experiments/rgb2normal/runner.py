"""Compare RGB2Normal scores from two explicitly annotated calibration datasets."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from .data import load_batch
from .evaluate import (
    BACKGROUND_MAX_NORMAL_ANGLE_DEGREES, BACKGROUND_MIN_FRAMES, SESSION_GAP_SECONDS,
    compare_common_regions, evaluate_batch,
)
from .metric import RAY_NAMES


ROOT = Path(__file__).resolve().parents[2]


def _same_reference_grid(old: Path, new: Path) -> bool:
    keys = ('observation_st', 'observation_xyz', 'template_xy_mm', 'camera_matrix', 'dist_coeffs')
    with (np.load(old / 'reference_surface.npz', allow_pickle=False) as left,
          np.load(new / 'reference_surface.npz', allow_pickle=False) as right):
        return all(np.array_equal(left[key], right[key]) for key in keys)


def _plot(report: dict, output: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    colors = ('#737373', '#007d91')
    spatial = report['common_regions']
    show_common = bool(spatial and spatial['groups'])
    fig = Figure(figsize=(10 if show_common else 5, 4), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2 if show_common else 1, squeeze=False)
    ax = axes[0, 0]
    rng = np.random.default_rng(42)
    for index, name in enumerate(('old', 'new')):
        dataset = report[name]
        for session in dataset['sessions']:
            scores = [row['r_squared']['mean'] for row in dataset['images']
                      if row['session'] == session['index'] and row['valid_rays']]
            offset = (session['index'] - (len(dataset['sessions']) + 1) / 2) * 0.15
            positions = index + offset + rng.uniform(-0.04, 0.04, len(scores))
            ax.scatter(positions, scores, color=colors[index], alpha=0.55, s=16)
        mean = dataset['frame_r_squared']['mean']
        if mean is not None:
            ax.hlines(mean, index - 0.22, index + 0.22, color=colors[index], linewidth=2)
    ax.set(xticks=(0, 1), xticklabels=('Old', 'New'), xlim=(-0.5, 1.5), ylim=(0, 1.02),
           ylabel='Mean $R^2$ per calibration image')
    ax.grid(axis='y', alpha=0.2)
    if show_common:
        ax = axes[0, 1]
        index = np.arange(len(RAY_NAMES))
        for offset, name, color in zip((-0.18, 0.18), ('old', 'new'), colors, strict=True):
            values = []
            for direction in RAY_NAMES:
                group = [row[f'{name}_r_squared'] for row in spatial['groups'] if row['direction'] == direction]
                values.append(np.mean(group) if group else np.nan)
            ax.bar(index + offset, values, 0.34, color=color, label=name.capitalize())
        ax.set(xticks=index, xticklabels=RAY_NAMES, xlabel='Ray direction', ylim=(0, 1.02),
               ylabel='Mean $R^2$ in shared position and depth bins')
        ax.grid(axis='y', alpha=0.2)
        ax.legend(loc='lower right', frameon=False)
    fig.savefig(output, dpi=180)


def _scores(args) -> dict:
    lo, hi = args.tilt_range
    if not np.isfinite([lo, hi]).all() or not 0 <= lo < hi <= 180 or args.tilt_bins < 3:
        raise ValueError('倾角范围须在 [0°, 180°] 内，且至少使用三个倾角箱')
    if not np.isfinite(args.ray_half_width_px) or args.ray_half_width_px <= 0:
        raise ValueError('射线半宽须为有限正数')
    tilt_edges = np.linspace(lo, hi, args.tilt_bins + 1)
    report = dict(format_version=1, config=str(args.config.resolve()),
                  tilt_bin_edges_degrees=tilt_edges.tolist(), ray_half_width_px=args.ray_half_width_px,
                  background_session_gap_seconds=SESSION_GAP_SECONDS,
                  background_minimum_frames=BACKGROUND_MIN_FRAMES,
                  background_maximum_normal_difference_degrees=BACKGROUND_MAX_NORMAL_ANGLE_DEGREES)
    geometries = (args.old_geometry, args.new_geometry)
    for label, geometry in zip(('old', 'new'), geometries, strict=True):
        annotations = getattr(args, f'{label}_annotations')
        image_root = getattr(args, f'{label}_image_root')
        print(f'{label} 读取球面标注 {annotations}', flush=True)
        batch = load_batch(args.config, geometry, annotations, image_root=image_root)
        report[label] = evaluate_batch(batch, tilt_edges=tilt_edges, half_width_px=args.ray_half_width_px,
                                       minimum_bins=args.tilt_bins)
        del batch
    report['same_reference_grid'] = _same_reference_grid(*geometries)
    report['common_regions'] = (compare_common_regions(report['old'], report['new'])
                                if report['same_reference_grid'] else None)
    return report


def _print_report(report: dict) -> None:
    for label in ('old', 'new'):
        dataset = report[label]
        mean = dataset['r_squared']['mean']
        score = f'R² {mean:.4f}' if mean is not None else '有效射线 0'
        print(f"{label}  {score}（{dataset['valid_rays']}/{dataset['ray_count']} 条射线，"
              f"{dataset['scored_images']}/{dataset['image_count']} 张图）")
    common = report['common_regions']
    if common and common['groups']:
        print(f"共同位置、压深与方向分组 {len(common['groups'])} 组，"
              f"old {common['old_r_squared']['mean']:.4f}，new {common['new_r_squared']['mean']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description='用已有压球标注比较两组 RGB2Normal 光照评分')
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml')
    for label in ('old', 'new'):
        parser.add_argument(f'--{label}-annotations', type=Path, required=True, help=f'{label} 已有球面标注 YAML')
        parser.add_argument(f'--{label}-geometry', type=Path, required=True, help=f'{label} 几何清单及缓存目录')
        parser.add_argument(f'--{label}-image-root', type=Path, help=f'{label} 原始图像迁移后的目录')
    parser.add_argument('--tilt-range', nargs=2, metavar=('MIN', 'MAX'), type=float, default=(5., 30.),
                        help='两组共用的法向倾角范围（度，默认 5 30）')
    parser.add_argument('--tilt-bins', type=int, default=5, help='每条射线必须覆盖的等宽倾角箱数')
    parser.add_argument('--ray-half-width-px', type=float, default=2., help='射线的取样半宽（原图像素）')
    parser.add_argument('--output-dir', type=Path, help='新建结果目录，默认在实验 assets 中创建版本目录')
    args = parser.parse_args()
    output = args.output_dir or Path(__file__).parent / 'assets' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    try:
        if output.exists():
            raise ValueError(f'{output} 已存在，请指定新的结果目录')
        report = _scores(args)
        output.mkdir(parents=True, exist_ok=False)
        (output / 'comparison.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                                                encoding='utf-8')
        _plot(report, output / 'comparison.png')
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f'RGB2Normal 实验失败（{error}）\n')
    _print_report(report)
    print(f'实验报告 {output.resolve() / "comparison.json"}')
