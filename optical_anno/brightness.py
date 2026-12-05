"""Compare non-contact brightness on a shared material-coordinate grid."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from calibrate.utils.norm_pipeline import CalibrationSettings, FrameCalibrationData
from optical_anno.background import _normal_grid
from optical_anno.dataset import capture_sessions, load_initial_frame
from utils.image_io import load_linear_image
from utils.region_annotations import RegionAnnotation, region_masks
from utils.surface_sampling import sample_linear_rgb_to_surface, sample_mask_to_surface


_STRIDE = 3
_MIN_POINTS = 200
_MIN_POINTS_PER_CELL = 20
_MIN_CELLS = 4
_MIN_PEERS = 3
_CHANGE_PERCENT = 10.0
_STEP_WINDOW = 12
_MIN_NORMAL_DOT = float(np.cos(np.deg2rad(2.0)))
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


@dataclass(frozen=True)
class _Sample:
    xyz: np.ndarray
    normals: np.ndarray
    luminance: np.ndarray
    outside: np.ndarray
    cells: np.ndarray


def _sample_frame(
    entry: dict, region: RegionAnnotation, settings: CalibrationSettings, anchor: FrameCalibrationData,
) -> _Sample:
    frame = load_initial_frame(entry, settings, anchor)
    if not np.array_equal(frame.linear_rgb, load_linear_image(entry['source_image'])):
        raise ValueError('原图与几何缓存内容不同')
    grid = frame.systems.lightfield
    if grid.st is None or grid.st.shape != (*grid.xyz.shape[:2], 2):
        raise ValueError('材料坐标网格不可用')
    anchor_st = anchor.systems.lightfield.st
    if anchor_st is None or grid.st.shape != anchor_st.shape or not np.allclose(grid.st, anchor_st, atol=1e-7, rtol=0):
        raise ValueError('材料坐标网格与几何锚点不一致')
    normals, normals_valid = _normal_grid(frame)
    image = frame.linear_rgb
    visible = (np.asarray(frame.surface_mask, bool) & ~np.asarray(frame.marker_image_mask, bool)
               & np.isfinite(image).all(axis=-1) & (image < 1).all(axis=-1))
    color = sample_linear_rgb_to_surface(image, grid.uv, visible)
    st = np.asarray(grid.st)
    st_valid = np.isfinite(st).all(axis=-1) & ((st >= 0) & (st <= 1)).all(axis=-1)
    valid = color.valid & normals_valid & st_valid & np.isfinite(grid.xyz).all(axis=-1)
    margin = settings.background_contact_exclusion_margin_px
    excluded = region_masks(region, image.shape, outer_margin_px=margin)['exclusion']
    outside = valid & sample_mask_to_surface(~excluded, grid.uv)

    step = np.s_[::_STRIDE, ::_STRIDE]
    sampled_st = np.where(np.isfinite(anchor_st[step]), anchor_st[step], 0).reshape(-1, 2)
    cells_xy = np.minimum(np.floor(np.clip(sampled_st, 0, 1) * 4).astype(np.int32), 3)
    return _Sample(
        xyz=np.asarray(grid.xyz[step], np.float32).reshape(-1, 3),
        normals=normals[step].reshape(-1, 3),
        luminance=color.values[step].reshape(-1, 3) @ _LUMA,
        outside=outside[step].ravel(),
        cells=cells_xy[:, 0] * 4 + cells_xy[:, 1],
    )


def _difference(first: _Sample, second: _Sample, matching: np.ndarray) -> dict:
    mask = matching & first.outside & second.outside
    points = int(mask.sum())
    cells = int(np.count_nonzero(np.bincount(first.cells[mask], minlength=16) >= _MIN_POINTS_PER_CELL))
    result = dict(matching_points=points, material_regions=cells, relative_difference_pct=None)
    if points < _MIN_POINTS or cells < _MIN_CELLS:
        return result
    a, b = first.luminance[mask], second.luminance[mask]
    intensity = float(np.median((a + b) / 2))
    if intensity <= 1e-8:
        return result
    result['relative_difference_pct'] = float(100 * np.median(b - a) / intensity)
    return result


def _peer_differences(peers: list[dict]) -> np.ndarray:
    """Return signed relative luminance differences (in percent) for valid peers."""
    return np.asarray([peer['relative_difference_pct'] for peer in peers
                       if peer['relative_difference_pct'] is not None], dtype=float)


def _summary(peers: list[dict], exclusion_margin_px: int) -> dict:
    differences = _peer_differences(peers)
    return dict(
        contact_exclusion_margin_px=exclusion_margin_px,
        comparable_peers=len(differences),
        median_relative_difference_pct=float(np.median(differences)) if len(differences) else None,
        brighter_peers_10pct=int(np.count_nonzero(differences <= -_CHANGE_PERCENT)),
        darker_peers_10pct=int(np.count_nonzero(differences >= _CHANGE_PERCENT)),
        peers=peers,
    )


def _window_pairs(earlier: list[str], later: list[str], lookup: dict[str, dict[str, dict]]) -> list[dict]:
    return [dict(lookup[target][peer], target=target) for target in later for peer in earlier
            if peer in lookup[target] and lookup[target][peer]['relative_difference_pct'] is not None]


def _stable_window(keys: list[str], lookup: dict[str, dict[str, dict]]) -> bool:
    internal = [pair for i, key in enumerate(keys) for pair in _window_pairs(keys[:i], [key], lookup)]
    values = _peer_differences(internal)
    return len(values) >= _MIN_PEERS and float(np.median(np.abs(values))) < _CHANGE_PERCENT


def _temporal_step(
    keys: list[str], lookup: dict[str, dict[str, dict]], exclusion_margin_px: int,
) -> tuple[list[str], dict]:
    """Compare adjacent capture windows before assigning either side a role."""
    best, strength = None, 0.0
    for i in range(_MIN_PEERS, len(keys) - _MIN_PEERS + 1):
        before, after = keys[max(0, i - _STEP_WINDOW):i], keys[i:i + _STEP_WINDOW]
        cross = _window_pairs(before, after, lookup)
        if min(len({pair['image'] for pair in cross}), len({pair['target'] for pair in cross})) < _MIN_PEERS:
            continue
        values = _peer_differences(cross)
        median = float(np.median(values))
        score = abs(median)
        if (score < _CHANGE_PERCENT or score <= strength
                or not _stable_window(before, lookup) or not _stable_window(after, lookup)):
            continue
        # Most independently matched pairs should confirm the direction and size of the change.
        agreed = values * np.sign(median) >= _CHANGE_PERCENT
        if int(agreed.sum()) <= len(cross) // 2:
            continue
        best, strength = (i, before, cross, median), score
    if best is None:
        return [], {}
    cut, references, cross, median = best
    recovered = 0
    end = len(keys)
    for i in range(cut, len(keys)):
        values = _peer_differences(_window_pairs(references, [keys[i]], lookup))
        returned = len(values) >= _MIN_PEERS and abs(float(np.median(values))) < _CHANGE_PERCENT / 2
        recovered = recovered + 1 if returned else 0
        if recovered == _MIN_PEERS:
            end = i - recovered + 1
            break
    if end - cut < _MIN_PEERS:
        return [], {}
    return keys[cut:end], dict(first_frame=keys[cut], last_frame=keys[end - 1],
                               matched_pairs=len(cross), reference_frames=references,
                               contact_exclusion_margin_px=exclusion_margin_px,
                               median_relative_difference_pct=median)


def _isolated_change(peers: list[dict], lookup: dict[str, dict[str, dict]]) -> bool:
    values = _peer_differences(peers)
    if len(values) < _MIN_PEERS:
        return False
    median = float(np.median(values))
    if abs(median) < _CHANGE_PERCENT:
        return False
    controls = [peer['image'] for peer in peers
                if peer['relative_difference_pct'] is not None
                and peer['relative_difference_pct'] * np.sign(median) >= _CHANGE_PERCENT]
    return len(controls) >= _MIN_PEERS and _stable_window(controls, lookup)


def _assess_session(keys: list[str], peers: dict[str, list[dict]], exclusion_margin_px: int) -> dict[str, dict]:
    """Classify temporal changes from matched local material points."""
    lookup = {key: {peer['image']: peer for peer in peers[key]} for key in keys}
    shifted, step = _temporal_step(keys, lookup, exclusion_margin_px)
    segment = set(shifted)
    results = {}
    for key in keys:
        # A dark segment is a separate baseline. Its frames must not vote
        # that the earlier reference frames are abnormally bright.
        controls = [peer for peer in peers[key] if (peer['image'] in segment) == (key in segment)]
        summary = _summary(controls, exclusion_margin_px)
        comparable = _peer_differences(controls)
        possible_change = bool(len(comparable) and np.any(np.abs(comparable) >= _CHANGE_PERCENT))
        candidate_kind = None
        if key in segment:
            outcome, reason, candidate_kind = 'suspect', '同期序列发生同向亮度跳变', 'segment'
        elif _isolated_change(controls, lookup):
            outcome, reason, candidate_kind = 'suspect', '多张稳定同期参照支持该帧亮度偏离', 'isolated'
        elif len(controls) < _MIN_PEERS or not len(comparable):
            outcome, reason = 'insufficient', '有效材料区域或同期参照不足，归档需有亮度异常证据'
        else:
            outcome, reason = 'supported', '同期材料点比较未形成一致的亮度异常证据'
        results[key] = dict(outcome=outcome, reason=reason, possible_change=possible_change or outcome == 'suspect',
                            candidate_kind=candidate_kind, **summary)
        if key in segment:
            results[key].update(step=step, consecutive_change_frames=len(segment), peers=peers[key])
    return results


def brightness_review(
    entries: list[dict], settings: CalibrationSettings, anchor: FrameCalibrationData,
    regions: Mapping[str, RegionAnnotation], *, groups: Mapping[str, str] | None = None,
) -> dict[str, dict]:
    """Screen brightness changes without contact on a common material grid.

    ``entries`` are geometry-manifest rows in any order. ``regions`` maps each
    image key to its contact annotation, including skipped drafts. ``groups``,
    when provided, maps every image key to its known illumination preset. With
    no mapping, each capture-time session is assumed to share one preset.

    Results are keyed by image name. ``outcome`` is ``supported``, ``suspect``
    or ``insufficient``; a suspected change requires subsequent review. Each
    pair stores signed frame-minus-peer relative luminance in percent, matched
    material-point counts and coverage using the configured
    ``settings.background_contact_exclusion_margin_px`` exclusion margin. Images
    with missing or inconsistent geometry, annotations or capture times have an
    ``insufficient`` outcome with a reason. Measurements use a stride of three
    material-grid nodes and do not establish an absolute illumination level.
    """
    keys = [entry['key'] for entry in entries]
    if len(set(keys)) != len(keys):
        raise ValueError('几何清单的图像文件名必须唯一')
    exclusion_margin_px = settings.background_contact_exclusion_margin_px
    sessions, unknown = capture_sessions(entries, groups)
    results = {entry['key']: dict(outcome='insufficient', reason='文件名缺少可解析的采集时间', peers=[])
               for entry in unknown}
    for session in sessions:
        samples = {}
        for entry in session:
            key = entry['key']
            region = regions.get(key)
            if entry.get('status') != 'prepared' or region is None:
                results[key] = dict(outcome='insufficient', reason='缺少已准备几何或接触标注', peers=[])
                continue
            try:
                samples[key] = _sample_frame(entry, region, settings, anchor)
            except (OSError, ValueError, RuntimeError, cv2.error) as error:
                results[key] = dict(outcome='insufficient', reason=str(error), peers=[])
        peer_lists: dict[str, list[dict]] = {key: [] for key in samples}
        for a, b in combinations(samples, 2):
            first, second = samples[a], samples[b]
            if first.xyz.shape != second.xyz.shape or not np.array_equal(first.cells, second.cells):
                raise ValueError('亮度比对需要一致的材料坐标网格')
            matching = ((np.sum((first.xyz - second.xyz) ** 2, axis=1) <= 1.0)
                        & (np.sum(first.normals * second.normals, axis=1) >= _MIN_NORMAL_DOT))
            diff = _difference(first, second, matching)
            if diff['relative_difference_pct'] is None:
                continue
            for target, peer, sign in ((a, b, -1.0), (b, a, 1.0)):
                row = diff.copy()
                row['relative_difference_pct'] *= sign
                peer_lists[target].append(dict(image=peer, **row))

        for key, result in _assess_session(list(peer_lists), peer_lists, exclusion_margin_px).items():
            results[key] = dict(result, session_start=session[0]['key'], session_end=session[-1]['key'],
                                illumination_group=groups[key] if groups is not None else None)
    return results
