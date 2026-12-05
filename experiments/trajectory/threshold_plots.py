"""Plot trajectory reconstruction metrics across contact thresholds."""
from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


def plot_comparison(path: Path, summaries: list[dict]) -> None:
    """Save a threshold comparison; optional metrics use None for unavailable values.

    Each summary describes one positive threshold magnitude in millimetres.
    The contact displacement threshold shown on the horizontal axis is its negative.
    """
    rows = sorted(summaries, key=lambda row: -row['threshold_mm'])
    thresholds = [-row['threshold_mm'] for row in rows]

    def values(name: str) -> np.ndarray:
        return np.array([np.nan if row[name] is None else row[name] for row in rows], dtype=float)

    input_frames = values('input_frames')
    fitted_frames = values('fitted_frames')
    paired_frames = values('paired_frames')
    coverage = np.divide(100 * fitted_frames, input_frames, out=np.full_like(input_frames, np.nan),
                         where=input_frames > 0)
    paired_coverage = np.divide(100 * paired_frames, input_frames, out=np.full_like(input_frames, np.nan),
                                where=input_frames > 0)

    figure = Figure(figsize=(12, 8), layout='constrained')
    FigureCanvasAgg(figure)
    figure.suptitle('Contact threshold comparison', fontsize=16)
    (error_axis, coverage_axis), (count_axis, points_axis) = figure.subplots(2, 2, sharex=True)

    for name, label, color, marker in (
        ('position_rmse_mm', 'All fitted frames', '#cf582b', 'o'),
        ('common_frame_rmse_mm', 'Common frames', '#32806c', 's'),
    ):
        error_axis.plot(thresholds, values(name), marker=marker, color=color, lw=1.5, ms=5, label=label)
    error_axis.set(title='3D position error', ylabel='RMSE (mm)', ylim=(0, None))
    error_axis.legend(fontsize=9)

    coverage_axis.plot(thresholds, coverage, 'o-', color='#cf582b', lw=1.5, ms=5,
                       label='Fitted / input')
    coverage_axis.plot(thresholds, paired_coverage, 's--', color='#32806c', lw=1.5, ms=5,
                       label='Time-paired / input')
    coverage_axis.set(title='Frame coverage', ylabel='Percent of input frames', ylim=(0, 105))
    coverage_axis.legend(fontsize=9)

    for name, label, color, marker, linestyle in (
        ('input_frames', 'Input frames', '#71829c', 'o', ':'),
        ('fitted_frames', 'Fitted frames', '#cf582b', 'o', '-'),
        ('paired_frames', 'Time-paired frames', '#32806c', 's', '--'),
        ('modified_centers', 'Changed vs baseline (> 1e-6 mm)', '#7856a3', '^', '-.'),
    ):
        count_axis.plot(thresholds, values(name), marker=marker, color=color, ls=linestyle,
                        lw=1.4, ms=5, label=label)
    count_axis.set(title='Frame and center counts', ylabel='Frames', ylim=(0, None))
    count_axis.legend(fontsize=8)

    for name, label, color, marker in (
        ('median_candidate_points', 'Photometrically valid candidates', '#52759b', 'o'),
        ('median_fit_points', 'Actual fit points', '#cf582b', 's'),
    ):
        points_axis.plot(thresholds, values(name), marker=marker, color=color, lw=1.5, ms=5, label=label)
    points_axis.set(title='Points per frame', ylabel='Median number of points', ylim=(0, None))
    points_axis.legend(fontsize=9)

    for axis in (error_axis, coverage_axis, count_axis, points_axis):
        axis.grid(alpha=.22)
    for axis in (count_axis, points_axis):
        axis.set_xlabel('Contact displacement threshold (mm)')
    figure.savefig(path, dpi=180)
