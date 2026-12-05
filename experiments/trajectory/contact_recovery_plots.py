"""Plot image evidence, reconstruction support and the effect of a contact guard."""
from __future__ import annotations

import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np

from .diagnostic_plots import CONTACT, crop_axis, grid_outlines


METHODS = {
    'current': ('Current', '#af4929', 'x'),
    'image_sphere': ('Image sphere', '#00989c', '+'),
    'image_region_only': ('Image ROI only', '#dc9418', 's'),
    'guarded_reconstruction': ('Guarded solve', '#5361ab', 'o'),
    'guarded_without_color_protection': ('Guarded, protection off', '#79528d', 'd'),
}


def show_image(axis, point_id: int, frame: dict) -> None:
    contour = np.asarray(frame['region'].contour_px)
    axis.imshow(frame['photo'])
    axis.plot(*np.vstack((contour, contour[0])).T, color=CONTACT, label='Auto contact proposal', lw=1.2)
    inside = [contour, frame['expected_uv'][None]]
    for row in frame['methods']:
        if row['center_uv_px'] is None:
            continue
        name, color, marker = METHODS[row['method']]
        x, y = row['center_uv_px']
        axis.plot(x, y, ls='', marker=marker, color=color, markerfacecolor='none', ms=7, label=name)
        inside.append(np.array([[x, y]]))
    axis.plot(*frame['expected_uv'], marker='*', color='white', markeredgecolor='black', ms=10,
              label='WinRDS sphere center')
    crop_axis(axis, np.concatenate(inside), frame['photo'].shape[:2], 18)
    axis.set(title=f'#{point_id:02d}  |  Projected sphere centers', xlabel='u (px)', ylabel='v (px)')


def show_support(axis, frame: dict) -> None:
    rec = frame['original']
    result = frame['result']
    support = np.full(rec.valid.shape, np.nan)
    support[rec.valid] = 0
    support[rec.photometric_valid] = 1
    support[rec.photometric_valid & result.equation_valid_mask] = 2
    support[rec.photometric_valid & result.model_valid_mask] = 3
    colors = ('#e3e8ed', '#bf6664', '#e8b26b', '#538986')
    axis.imshow(support, vmin=-.5, vmax=3.5, cmap=ListedColormap(colors), interpolation='nearest')
    grid_outlines(axis, frame['footprint'], CONTACT, linewidth=1.4)
    crop_axis(axis, np.argwhere(frame['guard'])[:, ::-1], rec.valid.shape, 15)
    axis.set(title='Current slope support', xlabel='Grid column', ylabel='Grid row')
    axis.legend(handles=[Patch(color=color, label=name) for color, name in zip(
        colors, ('Photometry masked', 'No slope equation', 'Zero-slope prior', 'LUT supported'), strict=True)],
        loc='upper center', bbox_to_anchor=(.5, -.15), ncols=2, frameon=False, fontsize=8)


def plot_frame(path: Path, point_id: int, frame: dict) -> None:
    figure = Figure(figsize=(13, 8), layout='constrained')
    FigureCanvasAgg(figure)
    figure.suptitle(f'Point {point_id:02d}  |  Image-guided recovery of the contact', fontsize=16)
    axes = figure.subplots(2, 3)
    show_image(axes[0, 0], point_id, frame)
    axes[0, 0].legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncols=2, frameon=False, fontsize=8)
    show_support(axes[0, 1], frame)
    fits = [row for row in frame['methods'] if row['error_3d_mm'] is not None]
    errors = [row['error_3d_mm'] for row in fits]
    styles = [METHODS[row['method']] for row in fits]
    axis = axes[0, 2]
    positions = np.arange(len(errors))
    bars = axis.barh(positions, errors, color=[style[1] for style in styles])
    axis.bar_label(bars, fmt='%.2f', padding=4, fontsize=9)
    axis.set(yticks=positions, yticklabels=[style[0] for style in styles],
             xlabel='3D sphere-center error (mm)', xlim=(0, 1.22 * max(errors)))
    axis.invert_yaxis()
    axis.grid(axis='x', alpha=.2)

    displacement_fields = [frame[key] for key in ('original', 'constrained', 'unprotected')]
    crop = np.argwhere(frame['guard'])[:, ::-1]
    minimum = min(float(rec.displacement[rec.valid].min()) for rec in displacement_fields)
    for axis, rec, name in zip(axes[1], displacement_fields,
                               ('Current', 'Guarded solve', 'Guarded, protection off'), strict=True):
        raster = axis.imshow(np.where(rec.valid, rec.displacement, np.nan),
                             vmin=minimum, vmax=0., cmap='viridis', interpolation='nearest')
        grid_outlines(axis, frame['footprint'], CONTACT)
        grid_outlines(axis, frame['guard'], '#e4dbff', linestyle='--')
        crop_axis(axis, crop, rec.valid.shape, 15)
        axis.set(title=name, xlabel='Grid column', ylabel='Grid row')
    figure.colorbar(raster, ax=axes[1], label='Normal displacement (mm)', shrink=.8)
    figure.savefig(path, dpi=170)


def plot_recovery(output: Path, panels: dict[int, dict]) -> None:
    for point_id, frame in panels.items():
        plot_frame(output / f'frame_{point_id:03d}_recovery.png', point_id, frame)
    fits = json.loads((output / 'metrics.json').read_text(encoding='utf-8'))['fits']
    figure = Figure(figsize=(10, 4.8), layout='constrained')
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for method, (name, color, marker) in METHODS.items():
        rows = sorted((row for row in fits if row['method'] == method), key=lambda row: row['point_id'])
        axis.plot([row['point_id'] for row in rows], np.asarray([row['error_3d_mm'] for row in rows], dtype=float),
                  color=color, marker=marker, label=name, lw=1.15)
    axis.set(title='Sphere-center errors on the held-out trajectory segment', xlabel='WinRDS point ID',
             ylabel='3D position error (mm)', ylim=(0, None))
    axis.legend(ncols=2, fontsize=9)
    axis.grid(alpha=.22)
    figure.savefig(output / 'held_out_errors.png', dpi=170)
