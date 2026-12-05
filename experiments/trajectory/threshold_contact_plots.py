"""Compare contact and fitted-cap boundaries at selected depth thresholds."""
from __future__ import annotations

import csv
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np

from experiments.indentation_analysis.analysis import Reconstruction, find_contacts
from experiments.indentation_analysis.depth_fitting import DepthScanOptions
from experiments.indentation_analysis.runner import select_largest_contact

from .diagnostic_plots import CONTACT, MINIMUM, crop_axis, grid_outlines


def display_thresholds(summaries: list[dict]) -> list[float]:
    thresholds = [row['threshold_mm'] for row in summaries]
    full = [row for row in summaries if row['fitted_frames'] == row['input_frames']
            and row['position_rmse_mm'] is not None]
    best = min(full, key=lambda row: (row['position_rmse_mm'], -row['stable_frames']), default=None)
    middle = best['threshold_mm'] if best else thresholds[0]
    if middle in (thresholds[0], thresholds[-1]):
        middle = thresholds[len(thresholds) // 2]
    return sorted({thresholds[0], middle, thresholds[-1]})


def plot_contact_examples(path: Path, examples: dict[int, Reconstruction],
                          records: dict[float, list[dict]], summaries: list[dict],
                          options: DepthScanOptions) -> None:
    thresholds = display_thresholds(summaries)
    with (path.parent / f'threshold_{thresholds[0]:g}mm' / 'frames.csv').open(newline='', encoding='utf-8') as stream:
        frame_index = {int(row['point_id']): index for index, row in enumerate(csv.DictReader(stream))}
    figure = Figure(figsize=(13.5, 3.15 * len(examples) + .5), layout='constrained')
    FigureCanvasAgg(figure)
    figure.suptitle('Contact selection at deeper displacement cutoffs', fontsize=16)
    axes = figure.subplots(len(examples), len(thresholds), squeeze=False)
    for (point_id, reconstruction), row_axes in zip(examples.items(), axes, strict=True):
        displacement = np.where(reconstruction.valid, reconstruction.displacement, np.nan)
        crop_pixels = None
        for threshold, axis in zip(thresholds, row_axes, strict=True):
            raster = axis.imshow(displacement, vmin=float(np.nanmin(displacement)), vmax=0,
                                 cmap='viridis', interpolation='nearest')
            record = records[threshold][frame_index[point_id]]
            if record['region_points'] is not None:
                regions = find_contacts(reconstruction, count=None, threshold_mm=threshold,
                                        min_region_points=options.min_fit_points)
                contacts, _ = select_largest_contact(regions, reconstruction.photometric_valid)
                region = contacts[0].region_mask
                grid_outlines(axis, region, CONTACT)
                if crop_pixels is None:
                    crop_pixels = np.argwhere(region)[:, ::-1]
                if record['scan_depth_mm'] is not None:
                    candidates = region & reconstruction.photometric_valid
                    offsets = displacement - displacement[candidates].min()
                    chosen = candidates & (offsets <= record['scan_depth_mm'])
                    grid_outlines(axis, chosen, MINIMUM, linewidth=1.5)
                    assert int(chosen.sum()) == record['fit_points']
            if crop_pixels is not None:
                crop_axis(axis, crop_pixels, displacement.shape, 11)
            cap = f'{record["fit_points"]} fit' if record['fit_points'] else 'No fitted cap'
            axis.set(title=f'#{point_id:02d}  |  −{threshold:g} mm\n'
                     f'{record["candidate_points"] or 0} candidates  ·  {cap}',
                     xlabel='Grid column', ylabel='Grid row')
        figure.colorbar(raster, ax=row_axes, shrink=.8, label='Normal displacement (mm)')
    axes[0, 0].legend(handles=[Line2D([], [], color=CONTACT, label='Contact region'),
                               Line2D([], [], color=MINIMUM, label='Fitted cap')],
                      loc='lower left', fontsize=8, framealpha=.9)
    figure.savefig(path, dpi=160)
