"""Plot normal sections of the reconstructed surface and the registered spheres."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np

from experiments.indentation_analysis.depth_fitting import DepthScanOptions

from .diagnostic_plots import CONTACT, MINIMUM, TRACE, grid_outlines
from .diagnostics import FrameDiagnostic, diagnose_frame
from .runner import read_samples


BASELINE = '#69727b'
TRUTH = '#198057'


def section_coordinates(frame: FrameDiagnostic) -> tuple[np.ndarray, np.ndarray]:
    """Return the plane origin and column/row/normal axes in camera coordinates."""
    rec = frame.reconstruction
    center = frame.selected.fit.center_xyz_mm
    rc = np.argwhere(frame.candidates)
    r, c = rc[np.argmin(np.linalg.norm(rec.baseline_xyz[frame.candidates] - center, axis=1))]
    anchor = rec.baseline_xyz[r, c]
    normal = (rec.xyz[r, c] - anchor) / rec.displacement[r, c]
    normal /= np.linalg.norm(normal)
    height, width = rec.valid.shape
    col = rec.baseline_xyz[r, min(c + 1, width - 1)] - rec.baseline_xyz[r, max(c - 1, 0)]
    row_direction = rec.baseline_xyz[min(r + 1, height - 1), c] - rec.baseline_xyz[max(r - 1, 0), c]
    col -= np.dot(col, normal) * normal
    col /= np.linalg.norm(col)
    row = np.cross(normal, col)
    if np.dot(row, row_direction) < 0:
        row = -row
    origin = center - np.dot(center - anchor, normal) * normal
    return origin, np.stack((col, row, normal), axis=1)


def grid_triangles(valid: np.ndarray) -> np.ndarray:
    """Join neighboring valid vertices in each of the two halves of a grid cell."""
    indices = np.arange(valid.size).reshape(valid.shape)
    tl, tr = indices[:-1, :-1].ravel(), indices[:-1, 1:].ravel()
    bl, br = indices[1:, :-1].ravel(), indices[1:, 1:].ravel()
    triangles = np.concatenate((np.column_stack((tl, tr, br)), np.column_stack((tl, br, bl))))
    return triangles[valid.ravel()[triangles].all(axis=1)]


def plane_sections(vertices: np.ndarray, horizontal: int) -> tuple[np.ndarray, np.ndarray]:
    """Intersect triangles with the local plane through zero on the other tangent axis."""
    distances = vertices[..., 1 - horizontal]
    positive = distances >= 0
    crossing = positive != np.roll(positive, -1, axis=1)
    triangles, starts = np.nonzero(crossing)
    ends = (starts + 1) % 3
    first, last = distances[triangles, starts], distances[triangles, ends]
    weights = first / (first - last)
    points = vertices[triangles, starts] + weights[:, None] * (
        vertices[triangles, ends] - vertices[triangles, starts])
    return points[:, [horizontal, 2]].reshape(-1, 2, 2), np.flatnonzero(crossing.any(axis=1))


def add_sphere_arc(axis, center: np.ndarray, radius: float, horizontal: int, **style) -> np.ndarray:
    """Draw the contact-facing arc in the plane, accounting for cross-plane offset."""
    section_radius = np.sqrt(max(0., radius**2 - center[1 - horizontal]**2))
    if section_radius == 0.:
        return np.empty(0)
    theta = np.linspace(-np.pi / 2, np.pi / 2, 301)
    x = center[horizontal] + section_radius * np.sin(theta)
    z = center[2] - section_radius * np.cos(theta)
    axis.plot(x, z, **style)
    return z


def plot_row(axes, frame: FrameDiagnostic, truth_camera: np.ndarray, width: float, norm: Normalize):
    map_axis, *profile_axes = axes
    rec, best = frame.reconstruction, frame.selected
    origin, basis = section_coordinates(frame)
    surface = (rec.xyz - origin) @ basis
    baseline = (rec.baseline_xyz - origin) @ basis
    fit_mask = frame.candidates & (rec.displacement - rec.displacement[frame.candidates].min() <= best.depth_mm)
    np.testing.assert_equal(int(fit_mask.sum()), best.sample_count)
    fit_center = (best.fit.center_xyz_mm - origin) @ basis
    truth_center = (truth_camera - origin) @ basis
    nearby = (np.abs(baseline[..., :2]) <= width + 1.).all(axis=-1)
    triangles = grid_triangles(rec.valid & nearby)
    vertices, local_triangles = np.unique(triangles, return_inverse=True)
    xy = surface.reshape(-1, 3)[vertices, :2]
    raster = map_axis.tripcolor(*xy.T, local_triangles.reshape(-1, 3),
                                rec.displacement.ravel()[vertices], shading='gouraud',
                                cmap='viridis', norm=norm, rasterized=True)
    grid_outlines(map_axis, frame.region, CONTACT, surface[..., :2], linewidth=1.)
    grid_outlines(map_axis, fit_mask, MINIMUM, surface[..., :2], linewidth=1.45)
    map_axis.axhline(0, color='white', lw=1., linestyle='--')
    map_axis.axvline(0, color='white', lw=1., linestyle='--')
    map_axis.text(width - .25, .18, 'A', color='white', weight='bold', ha='right')
    map_axis.text(.18, width - .25, 'B', color='white', weight='bold', va='top')
    map_axis.set(title=f'Frame {frame.point_id:02d}  |  Section locations', aspect='equal',
                 xlim=(-width, width), ylim=(-width, width), xlabel='Local A (mm)', ylabel='Local B (mm)')

    profile_heights = []
    fitted_triangles = fit_mask.ravel()[triangles].all(axis=1)
    for horizontal, axis in enumerate(profile_axes):
        ref, _ = plane_sections(baseline.reshape(-1, 3)[triangles], horizontal)
        section, cut_triangles = plane_sections(surface.reshape(-1, 3)[triangles], horizontal)
        axis.add_collection(LineCollection(ref, colors=BASELINE, linewidths=1.25))
        axis.add_collection(LineCollection(section, colors=TRACE, linewidths=2.05, zorder=3))
        axis.add_collection(LineCollection(section[fitted_triangles[cut_triangles]],
                                           colors=MINIMUM, linewidths=2.6, zorder=4))
        for sphere, color, linestyle in ((fit_center, MINIMUM, '--'), (truth_center, TRUTH, ':')):
            profile_heights.append(add_sphere_arc(axis, sphere, best.fit.radius_mm, horizontal,
                                                  color=color, ls=linestyle, lw=1.6, zorder=2))
        profile_heights.extend(curve[..., 1][np.abs(curve[..., 0]) <= width] for curve in (ref, section))
        plane = 'A' if horizontal == 0 else 'B'
        axis.axvline(0, color='#b2b9bf', lw=.75)
        axis.set(title=f'Section {plane}  |  Grid {"column" if horizontal == 0 else "row"} direction',
                 xlim=(-width, width), xlabel=f'Distance along {plane} (mm)',
                 aspect='equal', adjustable='box')
        axis.grid(alpha=.17)
    profile_axes[0].set_ylabel('Local normal height (mm)')
    profile_axes[0].text(.03, .05, f'Fit RMSE {best.fit.radial_rms_mm:.3f} mm',
                         transform=profile_axes[0].transAxes, fontsize=8.5)
    return raster, np.concatenate(profile_heights)


def run(run_directory: Path, point_ids: list[int]) -> Path:
    metrics = json.loads((run_directory / 'metrics.json').read_text(encoding='utf-8'))
    inputs, registration = metrics['inputs'], metrics['registration']
    samples = {sample.point_id: sample for sample in read_samples(Path(inputs['session_directory']))}
    with (run_directory / 'frames.csv').open(encoding='utf-8', newline='') as stream:
        recorded = {int(row['point_id']): row for row in csv.DictReader(stream)}
    options = DepthScanOptions(**inputs['depth_scan'])
    frames = []
    for point_id in point_ids:
        frame = diagnose_frame(samples[point_id], inputs, options)
        best, row = frame.selected, recorded[point_id]
        np.testing.assert_allclose(
            [best.depth_mm, best.fit.radial_rms_mm, *best.fit.center_xyz_mm],
            [float(row[key]) for key in ('scan_depth_mm', 'cap_rmse_mm', 'camera_x_mm',
                                         'camera_y_mm', 'camera_z_mm')], rtol=1e-6, atol=1e-8)
        truth_camera = (samples[point_id].truth_mm - registration['translation_mm']) @ registration['rotation']
        frames.append((frame, truth_camera))

    figure = Figure(figsize=(13, 3.85 * len(frames) + .8), layout='constrained')
    FigureCanvasAgg(figure)
    figure.suptitle(f'Contact cross-sections  |  {inputs["sphere_diameter_mm"]:g} mm sphere', fontsize=17)
    subfigures = figure.subfigures(2, 1, height_ratios=(3.85 * len(frames), .42))
    axes = subfigures[0].subplots(len(frames), 3, squeeze=False, width_ratios=(.84, 1., 1.))
    norm = Normalize(min(frame.reconstruction.displacement[frame.region].min() for frame, _ in frames), 0.)
    heights = []
    for row, (frame, truth_camera) in zip(axes, frames, strict=True):
        raster, z = plot_row(row, frame, truth_camera, width=6.5, norm=norm)
        heights.append(z)
    lower, upper = min(z.min() for z in heights), max(z.max() for z in heights)
    for axis in axes[:, 1:].flat:
        axis.set_ylim(lower - .25, upper + .25)
    subfigures[0].colorbar(raster, ax=axes[:, 0].tolist(), shrink=.84, pad=.02,
                           label='Normal displacement (mm)')
    entries = (('Reconstructed surface', TRACE, '-'), ('Undeformed baseline', BASELINE, '-'),
               ('Fit subset', MINIMUM, '-'), ('Fitted sphere', MINIMUM, '--'),
               ('Registered WinRDS sphere', TRUTH, ':'), ('Contact region', CONTACT, '-'))
    subfigures[1].legend(handles=[Line2D([], [], label=label, color=color, ls=ls, lw=1.8)
                                  for label, color, ls in entries],
                         loc='center', ncols=3, frameon=False, fontsize=9.5)
    output = run_directory / 'nonconvergence' / ('cross_sections_' + '_'.join(f'{p:03d}' for p in point_ids) + '.png')
    output.parent.mkdir(exist_ok=True)
    figure.savefig(output, dpi=180)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description='绘制轨迹实验回退帧的重建曲面剖面')
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('point_ids', type=int, nargs='+')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(run(args.run_directory.resolve(), args.point_ids))


if __name__ == '__main__':
    main()
