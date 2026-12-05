"""Measure trajectory accuracy versus reconstruction thickness with frozen calibration."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from datetime import datetime
import json
from multiprocessing import get_context
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from utils.config import load_contact_surface_offset_mm

from .diagnostics import write_csv
from .runner import OUTPUT_ROOT
from .sweep_trial import Trial, run_trial


def run_offset(offset: float, output: Path, inputs: dict) -> Trial:
    cv2.setNumThreads(1)
    with (output.parent / f'{output.name}.log').open('w', encoding='utf-8', buffering=1) as log, redirect_stdout(log):
        return run_trial(inputs, output, experimental_contact_offset_mm=offset,
                         contact_threshold_mm=inputs['contact_threshold_mm'])


def summarize(results: dict[float, Trial], coarse: list[float], baseline: float) -> list[dict]:
    reference = results[baseline]
    common = np.logical_and.reduce([trial.paired for trial in results.values()])
    rows = []
    for offset, trial in sorted(results.items()):
        paired = trial.paired & reference.paired
        rows.append(dict(
            thickness_mm=offset, stage='coarse' if offset in coarse else 'refine', input_frames=len(trial.ids),
            fitted_frames=int(trial.fitted.sum()), paired_frames=int(trial.paired.sum()),
            position_rmse_mm=trial.position_rmse(trial.paired), common_frames=int(common.sum()),
            common_position_rmse_mm=trial.position_rmse(common), baseline_paired_frames=int(paired.sum()),
            paired_rmse_mm=trial.position_rmse(paired), paired_baseline_rmse_mm=reference.position_rmse(paired),
            missing_point_ids=' '.join(map(str, trial.ids[~trial.fitted])),
        ))
    return rows


def best_row(rows: list[dict]) -> tuple[dict | None, str]:
    metric = 'position_rmse_mm'
    eligible = [row for row in rows if row[metric] is not None]
    return min(eligible, key=lambda row: row[metric], default=None), metric


def plot_comparison(path: Path, rows: list[dict], baseline: float, best: dict | None) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    figure = Figure(figsize=(9, 6), layout='constrained')
    FigureCanvasAgg(figure)
    accuracy, coverage = figure.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    thickness = [row['thickness_mm'] for row in rows]
    series = [('position_rmse_mm', 'All fitted frames', '#4f6198')]
    if rows[0]['common_frames'] != rows[0]['input_frames']:
        series.append(('common_position_rmse_mm', 'Common frames', '#0d756b'))
    for key, label, color in series:
        accuracy.plot(thickness, [row[key] for row in rows], 'o-', color=color, label=label, ms=4)
    coverage.plot(thickness, [row['fitted_frames'] for row in rows], 'o-', color='#334e6b', label='Fitted')
    coverage.plot(thickness, [row['paired_frames'] for row in rows], 's-', color='#0d756b', label='Time-paired sphere centers')
    for axis in (accuracy, coverage):
        axis.axvline(baseline, color='#8996a5', linestyle='--', label=f'Calibration thickness {baseline:g} mm')
        if best is not None:
            axis.axvline(best['thickness_mm'], color='#b75838', linestyle=':', label='Best thickness')
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    accuracy.set(title='WinRDS trajectory accuracy vs. assumed rubber thickness', ylabel='Registered 3D RMSE (mm)')
    coverage.set(xlabel='Marker-to-contact offset (mm)', ylabel='Frames')
    coverage.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    figure.savefig(path, dpi=170)


def run(source: Path, output: Path, offsets: list[float], refine_step: float, workers: int) -> None:
    inputs = json.loads((source / 'metrics.json').read_text(encoding='utf-8'))['inputs']
    baseline = load_contact_surface_offset_mm(inputs['config'])
    coarse = sorted({baseline, *offsets})
    output.mkdir(parents=True)
    inputs.update(source_experiment=str(source), calibration_contact_offset_mm=baseline)
    results = {}

    def collect(pool: ProcessPoolExecutor, thicknesses: list[float]) -> None:
        tasks = {pool.submit(run_offset, offset, output / f'h_{offset}mm', inputs): offset
                 for offset in thicknesses}
        for task in as_completed(tasks):
            offset = tasks[task]
            trial = results[offset] = task.result()
            print(f'{offset:g} mm 拟合 {trial.fitted.sum()}/{len(trial.ids)} 帧', flush=True)

    refined = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        collect(pool, coarse)
        coarse_rows = summarize(results, coarse, baseline)
        write_csv(output / 'comparison_coarse.csv', coarse_rows)
        best, metric = best_row(coarse_rows)
        if best is not None and refine_step > 0:
            print(f'粗扫最优 {best["thickness_mm"]:g} mm，{metric} {best[metric]:.4f} mm', flush=True)
            index = coarse.index(best['thickness_mm'])
            lo, hi = coarse[max(0, index - 1)], coarse[min(len(coarse) - 1, index + 1)]
            refined = [value for value in np.round(np.arange(lo + refine_step, hi, refine_step), 9).tolist()
                       if value not in results and value < hi]
            collect(pool, refined)

    rows = summarize(results, coarse, baseline)
    best, metric = best_row(rows)
    write_csv(output / 'comparison.csv', rows)
    plot_comparison(output / 'comparison.png', rows, baseline, best)
    summary = dict(inputs=inputs, coarse_offsets_mm=coarse, refined_offsets_mm=refined,
                   ranking_metric=metric, best=best, baseline=next(row for row in rows if row['thickness_mm'] == baseline))
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                         encoding='utf-8')
    print(f'结果目录 {output}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='冻结标定，扫描胶皮厚度并评估 WinRDS 轨迹精度')
    parser.add_argument('source', type=Path, help='含 metrics.json 的基准轨迹实验目录')
    parser.add_argument('--thicknesses-mm', nargs='+', type=float, default=list(range(11)))
    parser.add_argument('--refine-step-mm', type=float, default=.25)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    values = [*args.thicknesses_mm, args.refine_step_mm]
    if not np.isfinite(values).all() or min(values) < 0 or args.workers < 1:
        parser.error('厚度与细扫步长须为非负有限数，worker 数须为正整数')
    output = args.output or OUTPUT_ROOT / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('thickness_%Y%m%d_%H%M%S')
    run(args.source.resolve(), output.resolve(), args.thicknesses_mm, args.refine_step_mm, args.workers)


if __name__ == '__main__':
    main()
