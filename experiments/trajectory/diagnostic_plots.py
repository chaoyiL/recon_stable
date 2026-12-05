"""Static diagnostics for observed sphere-cap fits and their depth windows."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np

from utils.surface_projection import CameraModel, project_points

if TYPE_CHECKING:
    from experiments.indentation_analysis.depth_fitting import DepthScanOptions

    from .diagnostics import FrameDiagnostic


CONTACT = '#00c1d4'
MINIMUM = '#db8411'
WINDOW = '#5c439c'
TRACE = '#253f61'
LIMIT = '#ba4245'


def depth_arrays(frame: FrameDiagnostic) -> tuple[np.ndarray, ...]:
    depths = np.array([level.depth_mm for level in frame.depth_levels])
    counts = np.array([level.sample_count for level in frame.depth_levels])
    rmse = np.array([row['radial_rmse_mm'] for row in frame.checks], dtype=float)
    ratios = np.array([row['window_ratio'] for row in frame.checks], dtype=float)
    return depths, counts, rmse, ratios


def grid_outlines(axis, mask: np.ndarray, color: str, uv: np.ndarray | None = None,
                  *, linestyle: str = '-', linewidth: float = 1.1) -> None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        xy = contour[:, 0]
        if uv is not None:
            xy = uv[xy[:, 1], xy[:, 0]]
        closed = np.vstack((xy, xy[0]))
        axis.plot(*closed.T, color=color, ls=linestyle, lw=linewidth)


def crop_axis(axis, xy: np.ndarray, shape: tuple[int, int], margin: float) -> None:
    low = np.maximum(xy.min(axis=0) - margin, [0, 0])
    high = np.minimum(xy.max(axis=0) + margin, shape[::-1])
    axis.set_xlim(low[0] - .5, high[0] - .5)
    axis.set_ylim(high[1] - .5, low[1] - .5)


def plot_contact_panels(figure: Figure, photo_axis, displacement_axis, residual_axis,
                        frame: FrameDiagnostic, camera: CameraModel) -> None:
    rec = frame.reconstruction
    offsets = rec.displacement - rec.displacement[frame.candidates].min()
    fit_mask = frame.candidates & (offsets <= frame.selected.depth_mm)
    residual_sample = frame.closest_window_end or frame.selected
    residual_mask = frame.candidates & (offsets <= residual_sample.depth_mm)
    deepest_rc = np.unravel_index(np.argmin(np.where(frame.candidates, offsets, np.inf)), offsets.shape)
    uv, uv_valid = project_points(rec.baseline_xyz, camera)
    visible = frame.region & uv_valid
    excluded = visible & ~frame.candidates

    photo_axis.imshow(frame.photo_rgb8)
    photo_axis.scatter(*uv[excluded].T, s=2, alpha=.45, color='#e776e6', edgecolors='none')
    grid_outlines(photo_axis, frame.region, CONTACT, uv)
    grid_outlines(photo_axis, fit_mask, MINIMUM, uv, linewidth=1.5)
    photo_axis.scatter(*uv[deepest_rc], marker='+', color='white', s=55, linewidths=1.5)
    crop_axis(photo_axis, uv[visible], camera.image_shape, 19)
    photo_axis.set(title='Contact on original JPEG', xlabel='u (px)', ylabel='v (px)')
    cap_label = 'Converged fit cap' if frame.converged else 'Fallback fit cap'
    photo_axis.legend(handles=[Line2D([], [], color=CONTACT, label='Largest region'),
                               Line2D([], [], color=MINIMUM, label=cap_label),
                               Line2D([], [], ls='', marker='.', color='#e776e6', label='Photometry excluded')],
                      loc='upper center', bbox_to_anchor=(.5, -.15), ncols=2, fontsize=8, frameon=False)

    displacement = np.where(rec.valid, rec.displacement, np.nan)
    raster = displacement_axis.imshow(displacement, cmap='viridis',
                                     vmin=float(displacement[frame.region].min()), vmax=0.,
                                     interpolation='nearest')
    grid_outlines(displacement_axis, frame.region, CONTACT)
    grid_outlines(displacement_axis, fit_mask, MINIMUM, linewidth=1.5)
    displacement_axis.scatter(*deepest_rc[::-1], marker='+', color='white', s=45, linewidths=1.5)
    figure.colorbar(raster, ax=displacement_axis, label='Normal displacement (mm)', shrink=.76)
    displacement_axis.set(title='Reconstructed displacement', xlabel='Grid column', ylabel='Grid row')

    residual = np.full(rec.displacement.shape, np.nan)
    residual[frame.candidates] = (np.linalg.norm(rec.xyz[frame.candidates] - residual_sample.fit.center_xyz_mm, axis=1)
                                  - residual_sample.fit.radius_mm)
    limit = max(.01, float(np.nanpercentile(np.abs(residual), 95)))
    raster = residual_axis.imshow(residual, cmap='RdBu_r', vmin=-limit, vmax=limit,
                                 interpolation='nearest')
    grid_outlines(residual_axis, residual_mask, WINDOW, linewidth=1.4)
    if frame.converged:
        fit_name = 'first passing window, last level'
    else:
        fit_name = 'closest window, last level' if frame.closest_window_end is not None else 'minimum-RMSE level'
    residual_axis.set(title=f'Sphere residual at {residual_sample.depth_mm:.2f} mm\n{fit_name}',
                      xlabel='Grid column', ylabel='Grid row')
    figure.colorbar(raster, ax=residual_axis, label='Radial residual (mm)', shrink=.76, extend='both')
    grid_xy = np.argwhere(frame.region)[:, ::-1]
    for axis in (displacement_axis, residual_axis):
        crop_axis(axis, grid_xy, rec.valid.shape, 12)


def mark_closest_window(axis, frame: FrameDiagnostic) -> None:
    summary = frame.summary
    if frame.closest_window_end is not None:
        axis.axvspan(summary['closest_start_mm'], summary['closest_end_mm'], color=WINDOW, alpha=.12, lw=0)


def draw_ratio(axis, frame: FrameDiagnostic, *, common_max: float | None = None) -> None:
    depths, _, _, ratios = depth_arrays(frame)
    axis.plot(depths, ratios, '.-', ms=4, lw=1, color=TRACE)
    axis.axhline(1, color=LIMIT, lw=1.2, ls='--')
    mark_closest_window(axis, frame)
    if frame.closest_window_end is not None:
        axis.scatter(frame.closest_window_end.depth_mm, frame.summary['closest_ratio'],
                     color=WINDOW, s=27, zorder=3)
    peak = max(1.25, float(np.nanmax(ratios))) if np.isfinite(ratios).any() else 1.25
    if frame.converged:
        axis.set_yscale('symlog', linthresh=.1)
    else:
        axis.set_yscale('log')
    axis.set(ylim=(-.02 if frame.converged else .85, 1.16 * (common_max or peak)),
             xlim=(0, depths[-1] * 1.025))
    axis.grid(which='both', alpha=.23)


def plot_frame(path: Path, frame: FrameDiagnostic, camera: CameraModel, options: DepthScanOptions) -> None:
    figure = Figure(figsize=(14.7, 9.0), layout='constrained')
    FigureCanvasAgg(figure)
    status = 'converged' if frame.converged else 'did not converge'
    figure.suptitle(f'Point {frame.point_id:02d}  |  Sphere-cap depth scan {status}', fontsize=17)
    axes = figure.subplots(2, 3, gridspec_kw={'height_ratios': (1.22, 1.)})
    plot_contact_panels(figure, *axes[0], frame, camera)
    rmse_axis, count_axis, ratio_axis = axes[1]
    depths, counts, rmse, _ = depth_arrays(frame)
    selected = frame.selected
    summary = frame.summary
    rmse_axis.plot(depths, rmse, '.-', ms=3, lw=1.05, color=TRACE)
    label = 'Selected' if frame.converged else 'Fallback'
    rmse_axis.scatter(selected.depth_mm, selected.fit.radial_rms_mm, s=32, color=MINIMUM, zorder=4,
                     label=f'{label} {selected.fit.radial_rms_mm:.4f} mm\n'
                           f'{selected.sample_count} points at {selected.depth_mm:.2f} mm')
    best = frame.minimum_rmse
    if best is not selected:
        rmse_axis.scatter(best.depth_mm, best.fit.radial_rms_mm, s=32, facecolors='none', edgecolors=TRACE,
                         zorder=4, label=f'Lowest scanned RMSE: {best.fit.radial_rms_mm:.4f} mm')
    rmse_axis.legend(loc='best', fontsize=8)
    rmse_axis.set(title='Fit error at each depth', ylabel='Radial RMSE (mm)', yscale='log')

    count_axis.plot(depths, counts, color=TRACE, lw=1.25)
    count_axis.axhline(options.min_fit_points, color=LIMIT, lw=1, ls='--',
                       label=f'Minimum {options.min_fit_points} points')
    count_axis.scatter(selected.depth_mm, selected.sample_count, s=27, color=MINIMUM, zorder=3)
    failed = np.array([row['reset_reason'] == 'fit_failed' for row in frame.checks])
    repeated = np.array([row['reset_reason'] == 'points_not_added' for row in frame.checks])
    for mask, marker, label in ((failed, 'x', 'Fit failed'), (repeated, 's', 'Repeated point set')):
        if mask.any():
            count_axis.scatter(depths[mask], counts[mask], s=14, marker=marker, color=LIMIT, label=label, zorder=3)
    count_axis.legend(loc='best', fontsize=8)
    count_axis.set(title=f'Candidate points  |  {summary["successful_fits"]}/{summary["scanned_depths"]} levels fit',
                   ylabel='Included points', ylim=(0, None))

    draw_ratio(ratio_axis, frame)
    ratio_axis.set(title=f'{options.stable_steps + 1}-level center-drift stability test',
                   ylabel='Center drift / tolerance')
    if frame.closest_window_end is not None:
        window_label = 'First pass' if frame.converged else 'Closest'
        x, y, ha, va = (.02, .04, 'left', 'bottom') if frame.converged else (.98, .97, 'right', 'top')
        ratio_axis.text(x, y,
                        f'{window_label}: {summary["closest_ratio"]:.2f}× at {summary["closest_end_mm"]:.2f} mm\n'
                        f'{summary["closest_drift_mm"]:.5f} / {summary["closest_tolerance_mm"]:.5f} mm',
                        va=va, ha=ha, transform=ratio_axis.transAxes, fontsize=8,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.88, pad=3))
    for axis in axes[1]:
        axis.set(xlabel='Depth from deepest candidate (mm)', xlim=(0, depths[-1] * 1.025))
        axis.grid(alpha=.22)
    for axis in (rmse_axis, count_axis):
        mark_closest_window(axis, frame)
    figure.savefig(path, dpi=160)


def plot_overview(path: Path, frames: list[FrameDiagnostic], options: DepthScanOptions) -> None:
    converged = frames[0].converged
    columns = min(4 if converged else 2, len(frames))
    rows = (len(frames) + columns - 1) // columns
    figure = Figure(figsize=(max(11.2, 4. * columns), 2.05 * rows + .8), layout='constrained')
    FigureCanvasAgg(figure)
    title = 'Converged sphere caps' if converged else 'Nonconvergent sphere caps'
    figure.suptitle(f'{title}  |  {options.stable_steps + 1}-level stability test', fontsize=16)
    axes = figure.subplots(rows, columns, squeeze=False)
    peak = max(1.25, max(row['window_ratio'] for frame in frames for row in frame.checks
                        if row['window_ratio'] is not None))
    for axis, frame in zip(axes.flat, frames):
        draw_ratio(axis, frame, common_max=peak)
        summary = frame.summary
        ratio = summary['closest_ratio']
        if frame.converged:
            detail = f'First pass at {summary["selected_depth_mm"]:.2f} mm, {ratio:.2f}×'
        else:
            detail = (f'{summary["full_windows"]} windows, closest {ratio:.2f}×'
                      if ratio is not None else 'No complete window')
        axis.set_title(f'#{frame.point_id:02d}  |  {detail}', fontsize=11)
    for axis in list(axes.flat)[len(frames):]:
        axis.set_axis_off()
    figure.supylabel('Window center drift / tolerance (pass at or below red line)')
    figure.supxlabel('Window end depth from deepest candidate (mm)')
    figure.savefig(path, dpi=170)
