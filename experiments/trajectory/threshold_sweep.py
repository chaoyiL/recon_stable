"""Compare contact-depth thresholds on the same reconstructed trajectory frames."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from .diagnostics import write_csv
from .runner import OUTPUT_ROOT
from .sweep_trial import Trial, run_trial


def summarize_sweep(results: dict[float, Trial], baseline: float) -> list[dict]:
    reference = results[baseline]
    common = np.logical_and.reduce([trial.paired for trial in results.values()])
    summaries = []
    for threshold, trial in results.items():
        paired = trial.paired & reference.paired
        delta = np.linalg.norm(trial.camera - reference.camera, axis=1)
        changed = trial.ids[paired & (delta > 1e-6)]

        def median(name):
            values = [float(row[name]) for row in trial.frames if row.get(name)]
            return float(np.median(values)) if values else None

        score = trial.metrics['position_error_mm']
        summaries.append(dict(
            threshold_mm=threshold, input_frames=len(trial.ids), fitted_frames=int(trial.fitted.sum()),
            paired_frames=int(trial.paired.sum()),
            position_rmse_mm=score['rmse'] if score else None, position_p95_mm=score['p95'] if score else None,
            common_frames=int(common.sum()), common_frame_rmse_mm=trial.position_rmse(common),
            paired_baseline_frames=int(paired.sum()), paired_rmse_mm=trial.position_rmse(paired),
            paired_baseline_rmse_mm=reference.position_rmse(paired),
            median_region_points=median('region_points'), median_candidate_points=median('candidate_points'),
            median_fit_points=median('fit_points'), median_cap_rmse_mm=median('cap_rmse_mm'),
            modified_centers=len(changed), modified_point_ids=' '.join(map(str, changed)),
            missing_point_ids=' '.join(map(str, trial.ids[~trial.fitted])),
        ))
    return summaries


def run(run_directory: Path, thresholds: Sequence[float] | None, output: Path, *,
        allow_legacy_reconstruction_cache: bool = False) -> None:
    inputs = json.loads((run_directory / 'metrics.json').read_text(encoding='utf-8'))['inputs']
    baseline = inputs['contact_threshold_mm']
    if thresholds is None:
        thresholds = [round(baseline + index * .2, 8) for index in range(1, 7)]
    if any(not np.isfinite(value) or value < baseline for value in thresholds):
        raise ValueError(f'阈值为位移绝对值，范围须大于或等于基准 {baseline:g} mm')
    output.mkdir(parents=True, exist_ok=False)
    cached = inputs.get('reconstruction_directory')
    if not cached and (run_directory/'reconstruction').is_dir():
        cached = run_directory/'reconstruction'
    results = {}
    for threshold in sorted({baseline, *thresholds}):
        folder = output / f'threshold_{threshold:g}mm'
        results[threshold] = run_trial(
            inputs, folder, contact_threshold_mm=threshold,
            reconstruction_dir=Path(cached) if cached else None, save_reconstructions=not cached,
            allow_legacy_reconstruction_cache=allow_legacy_reconstruction_cache)
        if not cached:
            cached = folder/'reconstruction'

    from .threshold_plots import plot_comparison
    rows = summarize_sweep(results, baseline)
    write_csv(output / 'comparison.csv', rows)
    plot_comparison(output / 'comparison.png', rows)


def main() -> None:
    parser = argparse.ArgumentParser(description='复用逐帧重建，比较更严格的接触位移阈值')
    parser.add_argument('run_directory', type=Path, help='含原实验 metrics.json 的轨迹结果目录')
    parser.add_argument('--thresholds-mm', nargs='+', type=float,
                        help='接触位移门槛的绝对值，默认从基准档起每 0.2 mm 测一档，共六档')
    parser.add_argument('--output', type=Path, help='默认 assets/reconstruction/traj/<北京时间>')
    parser.add_argument('--allow-legacy-reconstruction-cache', action='store_true',
                        help='允许复用缺少来源清单的历史点云')
    args = parser.parse_args()
    output = args.output or OUTPUT_ROOT / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    cv2.setNumThreads(1)
    run(args.run_directory.resolve(), args.thresholds_mm, output.resolve(),
        allow_legacy_reconstruction_cache=args.allow_legacy_reconstruction_cache)


if __name__ == '__main__':
    main()
