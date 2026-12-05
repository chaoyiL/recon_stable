"""Per-batch scoring and a spatially balanced lighting comparison."""

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from .data import CalibrationBatch, CalibrationFrame
from .metric import score_rays


SESSION_GAP_SECONDS = 60
BACKGROUND_MIN_FRAMES = 4
BACKGROUND_MAX_NORMAL_ANGLE_DEGREES = 15
MATERIAL_BINS_PER_AXIS = 4
DEPTH_BIN_MM = 1.0


def capture_sessions(frames: list[CalibrationFrame]) -> list[list[CalibrationFrame]]:
    """Group timestamped captures; a batch with other names is one session."""
    try:
        timed = [(datetime.strptime(Path(frame.image_key).stem, 'capture_%Y%m%d_%H%M%S_%f'), frame)
                 for frame in frames]
    except ValueError:
        return [frames]
    sessions = []
    previous = None
    for stamp, frame in sorted(timed, key=lambda item: (item[0], item[1].image_key)):
        if previous is None or (stamp - previous).total_seconds() > SESSION_GAP_SECONDS:
            sessions.append([])
        sessions[-1].append(frame)
        previous = stamp
    return sessions


def contact_color_difference(
    target: int, colors: np.ndarray, normals: np.ndarray, background_valid: np.ndarray,
    contact_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return signed RGB and a support mask for the target's contact points.

    Axes in the session arrays are frame, material-grid row and column. Each
    contact point uses unpressed observations at its own material coordinates.
    """
    view_normals = normals[:, contact_valid]
    cosine = np.sum(view_normals * view_normals[target], axis=-1)
    eligible = (background_valid[:, contact_valid]
                & (cosine >= np.cos(np.deg2rad(BACKGROUND_MAX_NORMAL_ANGLE_DEGREES))))
    eligible[target] = False
    supported = eligible.sum(axis=0) >= BACKGROUND_MIN_FRAMES
    observations = colors[:, contact_valid][:, supported]
    valid = eligible[:, supported, None]
    background = np.ma.median(np.ma.array(observations, mask=np.broadcast_to(~valid, observations.shape)), axis=0)
    return (colors[target, contact_valid][supported] - background.data).astype(np.float32), supported


def _summary(values: list[float]) -> dict:
    if not values:
        return dict(count=0, mean=None, median=None, p10=None, p90=None)
    p10, median, p90 = np.percentile(values, (10, 50, 90))
    return dict(count=len(values), mean=float(np.mean(values)), median=float(median),
                p10=float(p10), p90=float(p90))


def _ray_summary(rays: list[dict]) -> dict:
    valid = [ray for ray in rays if ray['r_squared'] is not None]
    return dict(ray_count=len(rays), valid_rays=len(valid),
                r_squared=_summary([ray['r_squared'] for ray in valid]),
                rgb_per_degree=_summary([ray['rgb_per_degree'] for ray in valid]))


def _evaluate_session(
    frames: list[CalibrationFrame], session: int, tilt_edges: np.ndarray, half_width_px: float, minimum_bins: int,
) -> list[dict]:
    colors = np.stack([frame.rgb for frame in frames])
    normals = np.stack([frame.reference_normals for frame in frames])
    background = np.stack([frame.background_valid for frame in frames])
    rows = []
    for target, frame in enumerate(frames):
        contact = frame.contact_valid
        delta, supported = contact_color_difference(target, colors, normals, background, contact)
        rays = [asdict(fit) for fit in score_rays(
            frame.uv[contact][supported], frame.center_px, frame.tilt_degrees[contact][supported], delta,
            tilt_edges=tilt_edges, half_width_px=half_width_px, minimum_bins=minimum_bins,
        )]
        rows.append(dict(image_key=frame.image_key, annotation_status=frame.annotation_status, session=session,
                         source_image=str(frame.source_image),
                         center_px=np.asarray(frame.center_px).tolist(), center_st=np.asarray(frame.center_st).tolist(),
                         indentation_depth_mm=float(frame.indentation_depth_mm), contact_points=int(contact.sum()),
                         background_supported_contact_points=int(supported.sum()), rays=rays, **_ray_summary(rays)))
    return rows


def evaluate_batch(
    batch: CalibrationBatch, *, tilt_edges: np.ndarray, half_width_px: float, minimum_bins: int,
) -> dict:
    """Evaluate every explicit, usable sphere annotation in a dataset."""
    images = []
    session_summaries = []
    for index, session in enumerate(capture_sessions(batch.frames), 1):
        rows = _evaluate_session(session, index, tilt_edges, half_width_px, minimum_bins)
        rays = [ray for row in rows for ray in row['rays']]
        session_summaries.append(dict(index=index, first_image=rows[0]['image_key'], last_image=rows[-1]['image_key'],
                                      image_count=len(rows), **_ray_summary(rays)))
        images.extend(rows)
    return dict(
        annotations=str(batch.annotations), geometry_dir=str(batch.geometry_dir), image_root=str(batch.image_root),
        manifest=str(batch.manifest_path), original_image_root=str(batch.manifest_image_root),
        reference_image=str(batch.reference_image), coordinate_chart_id=batch.chart_id,
        sphere_radius_mm=float(batch.sphere_radius_mm), excluded=batch.excluded, failed=batch.failed,
        image_count=len(images), scored_images=sum(row['valid_rays'] > 0 for row in images),
        contact_points=sum(row['contact_points'] for row in images),
        background_supported_contact_points=sum(row['background_supported_contact_points'] for row in images),
        indentation_depth_mm=_summary([row['indentation_depth_mm'] for row in images]),
        frame_r_squared=_summary([row['r_squared']['mean'] for row in images if row['valid_rays']]),
        sessions=session_summaries, images=images,
        **_ray_summary([ray for row in images for ray in row['rays']]),
    )


def _group_rays(report: dict) -> dict[tuple[int, int, int, str], list[dict]]:
    groups = {}
    for image in report['images']:
        s, t = np.clip(np.floor(np.asarray(image['center_st']) * MATERIAL_BINS_PER_AXIS).astype(int),
                       0, MATERIAL_BINS_PER_AXIS - 1)
        depth = int(image['indentation_depth_mm'] // DEPTH_BIN_MM)
        for ray in image['rays']:
            if ray['r_squared'] is not None:
                groups.setdefault((int(s), int(t), depth, ray['direction']), []).append(ray)
    return groups


def compare_common_regions(old: dict, new: dict) -> dict:
    """Weight each shared material cell, depth bin and ray direction equally."""
    groups = [_group_rays(report) for report in (old, new)]
    rows = []
    for s, t, depth, direction in sorted(groups[0].keys() & groups[1].keys()):
        old_rays, new_rays = [group[(s, t, depth, direction)] for group in groups]
        rows.append(dict(s_bin=s, t_bin=t, depth_bin=depth, direction=direction,
                         old_rays=len(old_rays), new_rays=len(new_rays),
                         old_r_squared=_summary([ray['r_squared'] for ray in old_rays])['mean'],
                         new_r_squared=_summary([ray['r_squared'] for ray in new_rays])['mean'],
                         old_rgb_per_degree=_summary([ray['rgb_per_degree'] for ray in old_rays])['mean'],
                         new_rgb_per_degree=_summary([ray['rgb_per_degree'] for ray in new_rays])['mean']))
    deltas = [row['new_r_squared'] - row['old_r_squared'] for row in rows]
    return dict(
        material_bins_per_axis=MATERIAL_BINS_PER_AXIS, depth_bin_mm=DEPTH_BIN_MM, groups=rows,
        common_cells=len({(row['s_bin'], row['t_bin']) for row in rows}),
        common_position_depth_bins=len({(row['s_bin'], row['t_bin'], row['depth_bin']) for row in rows}),
        old_r_squared=_summary([row['old_r_squared'] for row in rows]),
        new_r_squared=_summary([row['new_r_squared'] for row in rows]),
        new_minus_old_r_squared=_summary(deltas),
        new_higher_groups=sum(delta > 0 for delta in deltas),
        old_rgb_per_degree=_summary([row['old_rgb_per_degree'] for row in rows]),
        new_rgb_per_degree=_summary([row['new_rgb_per_degree'] for row in rows]),
    )
