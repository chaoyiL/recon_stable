"""Compare WinRDS trajectories reconstructed with separately trained thickness bundles."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import asdict
from datetime import datetime
import json
from multiprocessing import get_context
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from optical_anno_precise.thickness_bundle import load_thickness_bundle
from experiments.video_evaluation import VideoTiming
from utils.config import load_config

from .diagnostics import write_csv
from .runner import OUTPUT_ROOT
from .sweep_trial import Trial, run_trial


def bundle_paths(thicknesses: list[float], paths: list[Path]) -> dict[float, Path]:
    """Resolve ordered bundle directories or a JSON thickness-to-directory mapping."""
    if not thicknesses or any(not np.isfinite(value) or value < 0 for value in thicknesses):
        raise ValueError('厚度须为非负有限数，单位 mm')
    if len(set(thicknesses)) != len(thicknesses):
        raise ValueError('厚度列表须唯一')
    if len(paths) == 1 and paths[0].is_file():
        manifest = paths[0].expanduser().resolve()
        mapping = json.loads(manifest.read_text(encoding='utf-8'))
        if not isinstance(mapping, dict):
            raise ValueError('bundle 清单须为厚度到目录的 JSON 对象')
        resolved = {}
        for key, value in mapping.items():
            try:
                offset = float(key)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'bundle 清单厚度无效: {key!r}') from exc
            if not np.isfinite(offset) or offset < 0 or offset in resolved or not isinstance(value, str) or not value:
                raise ValueError(f'bundle 清单记录无效或厚度重复: {key!r}')
            path = Path(value).expanduser()
            resolved[offset] = (path if path.is_absolute() else manifest.parent / path).resolve()
        if set(resolved) != set(thicknesses):
            raise ValueError('bundle 清单厚度须与 --thicknesses-mm 完全对应')
        return {offset: resolved[offset] for offset in thicknesses}
    if len(paths) != len(thicknesses):
        raise ValueError('bundle 目录数须与厚度数一致，并按 --thicknesses-mm 的顺序提供')
    return {offset: path.expanduser().resolve() for offset, path in zip(thicknesses, paths, strict=True)}


def run_offset(offset: float, bundle_dir: Path, output: Path, source_inputs: dict,
               expected_fingerprint: str) -> Trial:
    cv2.setNumThreads(1)
    with (output.parent / f'{output.name}.log').open('w', encoding='utf-8', buffering=1) as log, redirect_stdout(log):
        bundle = load_thickness_bundle(bundle_dir, expected_offset_mm=offset)
        if bundle.fingerprint != expected_fingerprint:
            raise ValueError(f'{offset:g} mm 标定包在扫描期间发生变化')
        inputs = dict(source_inputs, config=str(bundle.config), model=str(bundle.model),
                      reference_image=str(bundle.reference), material_grid_file=str(bundle.grid))
        trial = run_trial(inputs, output, contact_threshold_mm=source_inputs['contact_threshold_mm'])
        if load_thickness_bundle(bundle_dir, expected_offset_mm=offset).fingerprint != expected_fingerprint:
            raise ValueError(f'{offset:g} mm 标定包在扫描期间发生变化')
        return trial


def common_frame_ids(results: dict[float, Trial]) -> list[int]:
    """Match valid centers by frame ID and ensure each trial uses the same truth."""
    if not results:
        raise ValueError('至少需要一个厚度试验')
    available = []
    for trial in results.values():
        if len(set(trial.ids.tolist())) != len(trial.ids):
            raise ValueError('试验帧编号须唯一')
        available.append(set(trial.ids[trial.paired].tolist()))
    common = sorted(set.intersection(*available))
    reference = next(iter(results.values()))
    reference_by_id = {int(frame_id): index for index, frame_id in enumerate(reference.ids)}
    for trial in results.values():
        indices = {int(frame_id): index for index, frame_id in enumerate(trial.ids)}
        for frame_id in common:
            if not np.array_equal(trial.truth[indices[frame_id]], reference.truth[reference_by_id[frame_id]]):
                raise ValueError(f'帧 {frame_id} 的时间配对真值在不同厚度试验中不一致')
    return common


def summarize(results: dict[float, Trial]) -> list[dict]:
    common = common_frame_ids(results)
    return [_summary_row(offset, trial, common) for offset, trial in sorted(results.items())]


def _summary_row(offset: float, trial: Trial, common: list[int] | None) -> dict:
    count = len(trial.ids)
    return dict(
        thickness_mm=offset, status='completed', error=None, input_frames=count,
        fitted_frames=int(trial.fitted.sum()), paired_frames=int(trial.paired.sum()),
        fitted_coverage=float(trial.fitted.sum() / count) if count else 0.,
        paired_coverage=float(trial.paired.sum() / count) if count else 0.,
        position_rmse_mm=trial.position_rmse(trial.paired),
        common_frames=len(common) if common is not None else None,
        common_position_rmse_mm=trial.position_rmse(np.isin(trial.ids, common)) if common is not None else None,
        missing_frame_ids=' '.join(map(str, trial.ids[~trial.fitted])),
    )


def _failure_row(offset: float, error: str) -> dict:
    return dict(thickness_mm=offset, status='failed', error=error, input_frames=None,
                fitted_frames=None, paired_frames=None, fitted_coverage=None, paired_coverage=None,
                position_rmse_mm=None, common_frames=None, common_position_rmse_mm=None, missing_frame_ids=None)


def best_row(rows: list[dict]) -> tuple[dict | None, str]:
    metric = 'common_position_rmse_mm'
    eligible = [row for row in rows if row[metric] is not None]
    return (min(eligible, key=lambda row: row[metric]) if len(eligible) >= 2 else None), metric


def plot_comparison(path: Path, rows: list[dict], best: dict | None) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    figure = Figure(figsize=(9, 6), layout='constrained')
    FigureCanvasAgg(figure)
    accuracy, coverage = figure.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    thickness = [row['thickness_mm'] for row in rows]
    for key, label, color in [('position_rmse_mm', 'All paired frames', '#4f6198'),
                              ('common_position_rmse_mm', 'Common frame IDs (ranking)', '#0d756b')]:
        accuracy.plot(thickness, [row[key] for row in rows], 'o-', color=color, label=label, ms=4)
    coverage.plot(thickness, [row['fitted_frames'] for row in rows], 'o-', color='#334e6b', label='Fitted')
    coverage.plot(thickness, [row['paired_frames'] for row in rows], 's-', color='#0d756b', label='Paired')
    coverage.plot(thickness, [row['common_frames'] for row in rows], 'd-', color='#b75838', label='Common paired')
    for axis in (accuracy, coverage):
        if best is not None:
            axis.axvline(best['thickness_mm'], color='#b75838', linestyle=':', label='Best thickness')
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    accuracy.set(title='WinRDS trajectory accuracy by calibrated thickness', ylabel='Registered 3D RMSE (mm)')
    coverage.set(xlabel='Marker-to-contact offset (mm)', ylabel='Frames')
    coverage.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    figure.savefig(path, dpi=170)


def run(source: Path, output: Path, thicknesses: list[float], bundles: list[Path], workers: int) -> dict:
    if workers < 1:
        raise ValueError('worker 数须为正整数')
    paths = bundle_paths(thicknesses, bundles)
    metadata = {}
    chart_offsets, background_offsets = {}, {}
    timing = None
    for offset, path in paths.items():
        bundle = load_thickness_bundle(path, expected_offset_mm=offset)
        bundle_timing = VideoTiming.from_config(load_config(bundle.config))
        if timing is not None and bundle_timing != timing:
            raise ValueError(f'{offset:g} mm 标定包的 WinRDS 时间配对或诊断设置与其他标定包不同')
        timing = bundle_timing
        for value, seen, label in ((bundle.chart_id, chart_offsets, '材料坐标图'),
                                   (bundle.background_parameters_sha256, background_offsets, '背景模型参数')):
            if value in seen:
                raise ValueError(f'{seen[value]:g} 与 {offset:g} mm 的{label}相同，请检查各厚度标定包')
            seen[value] = offset
        metadata[str(offset)] = dict(directory=str(path), config=str(bundle.config), model=str(bundle.model),
                                     reference=str(bundle.reference), grid=str(bundle.grid),
                                     chart_id=bundle.chart_id, fingerprint=bundle.fingerprint,
                                     model_sha256=bundle.model_sha256, background_sha256=bundle.background_sha256,
                                     background_parameters_sha256=bundle.background_parameters_sha256)
    source_inputs = json.loads((source / 'metrics.json').read_text(encoding='utf-8'))['inputs']
    inputs = {key: source_inputs[key] for key in ('session_directory', 'sphere_diameter_mm', 'contact_threshold_mm')}
    output.mkdir(parents=True, exist_ok=False)
    results, failures = {}, {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        tasks = {pool.submit(run_offset, offset, path, output / f'h_{offset!r}mm', inputs,
                             metadata[str(offset)]['fingerprint']): offset
                 for offset, path in paths.items()}
        for task in as_completed(tasks):
            offset = tasks[task]
            try:
                trial = task.result()
                if len(set(trial.ids.tolist())) != len(trial.ids):
                    raise ValueError('试验帧编号须唯一')
                results[offset] = trial
                print(f'{offset:g} mm 拟合 {trial.fitted.sum()}/{len(trial.ids)} 帧', flush=True)
            except Exception as exc:
                failures[offset] = dict(error_type=type(exc).__name__, error=str(exc))
                print(f'{offset:g} mm 失败: {type(exc).__name__}: {exc}', flush=True)
    comparison_error = None
    common = []
    try:
        if results:
            common = common_frame_ids(results)
            rows = summarize(results)
        else:
            rows = []
    except ValueError as exc:
        comparison_error = str(exc)
        rows = [_summary_row(offset, trial, None) for offset, trial in sorted(results.items())]
    rows.extend(_failure_row(offset, f'{failure["error_type"]}: {failure["error"]}')
                for offset, failure in failures.items())
    rows.sort(key=lambda row: row['thickness_mm'])
    best, metric = best_row(rows)
    write_csv(output / 'comparison.csv', rows)
    plot_comparison(output / 'comparison.png', rows, best)
    status = ('insufficient_comparable_trials' if best is None else
              'completed_with_failures' if failures else 'completed')
    summary = dict(source_experiment=str(source), inputs=inputs, thicknesses_mm=sorted(thicknesses), bundles=metadata,
                   video_timing=asdict(timing), status=status,
                   ranking_metric=metric, common_frame_ids=common, comparison_error=comparison_error,
                   failures={str(offset): failure for offset, failure in sorted(failures.items())}, best=best)
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                         encoding='utf-8')
    print(f'结果目录 {output}', flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='使用各厚度独立训练的标定包比较 WinRDS 轨迹精度')
    parser.add_argument('source', type=Path, help='含 metrics.json 的轨迹实验目录')
    parser.add_argument('--thicknesses-mm', nargs='+', type=float, required=True, help='各档 marker 到接触面的偏移量')
    parser.add_argument('--bundles', nargs='+', type=Path, required=True,
                        help='按厚度顺序提供各标定包目录，或提供一个厚度到目录的 JSON 清单')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or OUTPUT_ROOT / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('thickness_%Y%m%d_%H%M%S')
    try:
        summary = run(args.source.resolve(), output.resolve(), args.thicknesses_mm, args.bundles, args.workers)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if summary['status'] != 'completed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
