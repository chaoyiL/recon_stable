"""Prepare an optical annotation review, then validate and publish Agent decisions."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from shlex import quote
import shutil
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import BadZipFile

import cv2
import numpy as np

from calibrate.utils.norm_pipeline import (
    contact_core_boundary_px,
    contact_normalized_radius_grid,
    load_frame_calibration_data,
    parse_settings,
)
from optical_anno.annotation import annotate_batch
from optical_anno.brightness import brightness_review
from optical_anno.dataset import (
    capture_images,
    capture_sessions,
    geometry_settings,
    match_geometry,
    prepared_frame_path,
    review_settings,
)
from optical_anno.preview import save_png, solver_overlay
from optical_anno.parallel import frame_results
from optical_anno.review_evidence import build_review_evidence
from optical_anno.storage import (
    ARCHIVE,
    ASSETS,
    PASS,
    file_sha256,
    read_json,
    replace_publication,
    write_audit_csv,
    write_json,
)
from optical_learning.calibration import load_contact_record
from optical_learning.samples import prepare_calibration_frame, validate_calibration_frames
from utils.config import get_curvature_smoothing_half_width_mm, load_config
from utils.image_io import linear_rgb_to_tracking_bgr8, load_linear_image
from utils.region_annotations import RegionAnnotation, load_regions, region_boundary_points, region_masks, save_regions


REVIEW = '重标后保留'
WORK = 'review'
FRAME_ERRORS = (OSError, ValueError, RuntimeError, EOFError, BadZipFile, cv2.error)


def _machine_annotation(work: Path, config: Path, images: list[Path], geometry: Path | None,
                        groups: dict[str, str], *, workers: int = 1) -> tuple[Path, list[dict]]:
    machine = work / 'automatic'
    machine.mkdir()
    if geometry is None:
        settings, manifest = geometry_settings(config, machine, geometry_dir=None, geometry_image=None,
                                               images=[str(path) for path in images])
    else:
        settings = review_settings(config, geometry)
        manifest, _ = match_geometry(geometry, {str(path): path for path in images})
    image_set = {image.resolve() for image in images}
    root = Path(manifest['image_root'])
    selected = [entry for entry in manifest['images'] if Path(entry['source_image']).resolve() in image_set]
    buckets, unknown_time = capture_sessions(selected, groups or None)
    rows = []
    regions = {}
    rows.extend(dict(image=row['key'], diagnostics=dict(status='abstain', reason='unknown_capture_time'))
                for row in unknown_time)
    for number, entries in enumerate(buckets):
        # The primary background uses all frames in this call, so
        # split presets and sessions before passing it the image set.
        usable = [row for row in entries if row['status'] == 'prepared'
                  and (prepared_frame_path(settings.work_dir, row['index'])).is_file()]
        if len(usable) < 5:
            rows.extend(dict(image=row['key'], diagnostics=dict(status='abstain',
                             reason='insufficient_machine_background')) for row in entries)
            continue
        output = machine / f'{number:02d}'
        output.mkdir()
        annotate_batch(output, settings, dict(manifest, images=usable), None, workers=workers)
        rows.extend(read_json(output / 'report.json')['per_image'])
        regions.update(load_regions(output / 'regions.yaml', root))
    save_regions(machine / 'regions.yaml', regions, image_root=root)
    return settings.work_dir, rows


def _triage(old: RegionAnnotation | None, auto: RegionAnnotation | None, row: dict, light: dict,
            evidence: dict, hard_error: str | None, radius_mm: float) -> tuple[str, list[str]]:
    if hard_error:
        return ARCHIVE, [hard_error]
    flags = []
    detail = row.get('diagnostics', {})
    outcome = detail.get('center_review', {}).get('outcome')
    if auto is None or auto.status == 'skip':
        flags.append(detail.get('reason', '自动标注不可用'))
    if outcome != 'first_pass_supported':
        flags.append(outcome or '自动标注缺少独立验证')
    if old is not None:
        if old.status == 'skip':
            flags.append('已有复核标注曾判为异常')
        if auto is not None:
            if np.linalg.norm(np.subtract(old.center_px, auto.center_px)) >= 8:
                flags.append('自动球心与已有复核相差至少 8 px')
            if abs(old.indentation_depth_mm - auto.indentation_depth_mm) >= 1:
                flags.append('自动压深与已有复核相差至少 1 mm')
    if auto is not None and auto.indentation_depth_mm >= .85 * radius_mm:
        flags.append('压深接近球半径')
    if light.get('outcome') == 'suspect' or light.get('possible_change'):
        flags.append('非接触亮度存在变化线索')
    if evidence.get('status') != 'ready':
        flags.append(f"独立色差 {evidence.get('status', 'unavailable')}")
    if comparison := evidence.get('center_comparison'):
        if 'shift_px' in comparison:
            flags.append(f"两组色带指向距现有标注 {comparison['shift_px']:.1f} px 的球心，需比较候选轮廓")
        else:
            flags.append(f"两组色带球心相差 {comparison['donor_gap_px']:.1f} px，需分别复核")
    if core := evidence.get('core_diagnostics'):
        core_count = core.get('core_sample_count')
        if core_count is not None and core_count < 30:
            flags.append(f"接触核心区有效点仅 {core_count} 个（低于 30），需核对轮廓或归档")
        peak_u = core.get('peak_u')
        if peak_u is not None and not (0.70 <= peak_u <= 1.25):
            flags.append(f"色差峰值位置 peak_u={peak_u:.2f} 偏离正常外脊区间 [0.70, 1.25]，需核对压深与球心")
    return (REVIEW if flags else PASS), list(dict.fromkeys(flags))


def prepare(args) -> None:
    root, config = args.images.resolve(), args.config.resolve()
    workers = args.workers
    if workers < 1:
        raise ValueError('--workers 须为正整数')
    if workers > 1:
        cv2.setNumThreads(1)
    if root.is_relative_to(ASSETS) or ASSETS.is_relative_to(root):
        raise ValueError('请提供独立于发布目录的原图目录')
    sources = capture_images(root)
    groups = read_json(args.groups) if args.groups else {}
    if (not isinstance(groups, dict) or any(key not in sources or not isinstance(group, str) or not group
                                            for key, group in groups.items())):
        raise ValueError('分组 JSON 需要以原图相对路径为键、光场预设名为值')
    if groups and set(groups) != set(sources):
        raise ValueError('显式光场分组需覆盖批次中的全部图像')
    run = args.output.resolve() if args.output else Path(mkdtemp(prefix='optical-anno-')) / 'run'
    if run.is_relative_to(root) or run.is_relative_to(ASSETS):
        raise ValueError('复核工作目录应放在原图和发布目录外')
    run.mkdir(parents=True, exist_ok=False)
    work = run / WORK
    work.mkdir()
    hashes = {}
    cache_hashes = {}
    bad = {}
    for key, path in sources.items():
        hashes[key] = file_sha256(path)
        try:
            load_linear_image(path)
        except FRAME_ERRORS as error:
            bad[key] = f'原图无法读取或格式无效：{error}'
    usable = [path for key, path in sources.items() if key not in bad]
    reference = args.reference
    if args.auto_run:
        auto_run = args.auto_run.resolve()
        report = read_json(auto_run / 'report.json')
        geometry = (auto_run / report['geometry_dir']).resolve()
        raw_report = report['per_image']
        auto_yaml = auto_run / 'regions.yaml'
        if reference is None:
            for directory in (auto_run, geometry.parent):
                path = directory / 'reviewed_regions.yaml'
                if path.is_file():
                    reference = path
                    break
    elif usable:
        if args.geometry_dir and reference is None:
            path = args.geometry_dir.resolve().parent / 'reviewed_regions.yaml'
            reference = path if path.is_file() else None
        geometry, raw_report = _machine_annotation(work, config, usable,
                                                    args.geometry_dir.resolve() if args.geometry_dir else None, groups,
                                                    workers=workers)
        auto_yaml = work / 'automatic' / 'regions.yaml'
    else:
        geometry, auto_yaml, raw_report = None, None, []
    automatic = load_regions(auto_yaml, root) if auto_yaml else {}
    published = ASSETS / PASS
    latest = published / 'regions.yaml'
    if reference is None and latest.is_file():
        reference = latest
    if reference and reference.resolve() == latest:
        published_images = published / 'images'
        earlier = {key: region for key, region in load_regions(reference, published_images).items()
                   if key in hashes and (published_images / key).is_file()
                   and file_sha256(published_images / key) == hashes[key]}
    else:
        earlier = load_regions(reference, root) if reference else {}
    if geometry is None:
        entries = {key: None for key in sources}
        evidence, light, radius = {}, {}, parse_settings(config).sphere_radius_mm
    else:
        settings = review_settings(config, geometry)
        manifest, entries = match_geometry(geometry, sources)
        anchor = load_frame_calibration_data(geometry / 'reference_surface.npz', settings)
        if anchor.chart.chart_id != manifest['coordinate_chart_id']:
            raise ValueError('几何锚点与清单材料坐标不一致')
        # Use the input-relative key throughout the packet while keeping the
        # original entry key for load_contact_record's cache identity check.
        selected = [dict(entry, source_key=key) for key, entry in entries.items()
                    if entry is not None and entry['status'] == 'prepared' and key not in bad]
        if any(entry['key'] != entry['source_key'] for entry in selected):
            raise ValueError('原图目录与几何清单根目录需要使用相同相对路径')
        for key, entry in entries.items():
            if key not in bad and (entry is None or entry['status'] != 'prepared'):
                bad[key] = f"可用几何缺失：{entry.get('reason') if entry else '几何清单无对应源图'}"
        for count, entry in enumerate(selected, 1):
            key = entry['key']
            try:
                cache = prepared_frame_path(geometry, entry['index'])
                frame = load_frame_calibration_data(cache, settings)
                if (frame.image_key != key or frame.image_index != entry['index'] or frame.chart.chart_id != anchor.chart.chart_id
                        or not np.array_equal(frame.linear_rgb, load_linear_image(sources[key]))):
                    raise ValueError('原图与缓存不一致')
                cache_hashes[key] = file_sha256(cache)
            except FRAME_ERRORS as error:
                bad[key] = f'几何缓存核验失败：{error}'
            if count % 50 == 0:
                print(f'几何缓存核验 {count}/{len(selected)}', flush=True)
        selected = [entry for entry in selected if entry['key'] not in bad]
        brightness_masks = dict(automatic)
        brightness_masks.update({key: value for key, value in earlier.items()
                                 if value.status != 'skip' or key not in brightness_masks})
        light = brightness_review(selected, settings, anchor, brightness_masks, groups=groups or None)
        evidence = build_review_evidence(selected, settings, anchor, automatic, earlier, groups or None, work / 'evidence',
                                         workers=workers)
        radius = settings.sphere_radius_mm
    save_regions(work / 'automatic_regions.yaml', automatic, image_root=root)
    save_regions(work / 'reference_regions.yaml', earlier, image_root=root)
    lookup = {row['image']: row for row in raw_report}
    rows = []
    for key, path in sources.items():
        row = lookup.get(key, {})
        state, flags = _triage(earlier.get(key), automatic.get(key), row, light.get(key, {}),
                               evidence.get(key, {}), bad.get(key), radius)
        rows.append(dict(image=key, source=str(path), sha256=hashes[key], entry=entries[key],
                         cache_sha256=cache_hashes.get(key), state=state, flags=flags,
                         brightness=light.get(key, {}), evidence=evidence.get(key, {}), automatic=row))
    queue = dict(version=1, root=str(root), config=str(config), config_sha256=file_sha256(config),
                 geometry=str(geometry) if geometry is not None else None,
                 geometry_manifest_sha256=file_sha256(geometry / 'manifest.json') if geometry is not None else None,
                 automatic_sha256=file_sha256(work / 'automatic_regions.yaml'),
                 reference_sha256=file_sha256(work / 'reference_regions.yaml'),
                 reference_source=str(reference.resolve()) if reference else None, frames=rows)
    write_json(work / 'queue.json', queue)
    print(f"初筛 {len(rows)} 张 {dict(Counter(row['state'] for row in rows))}")
    print(work / 'queue.json')


def _queue(run: Path):
    work = run / WORK
    queue = read_json(work / 'queue.json')
    frozen = [(Path(queue['config']), queue['config_sha256']),
              (work / 'automatic_regions.yaml', queue['automatic_sha256']),
              (work / 'reference_regions.yaml', queue['reference_sha256'])]
    if queue['geometry']:
        frozen.append((Path(queue['geometry']) / 'manifest.json', queue['geometry_manifest_sha256']))
    if any(file_sha256(path) != digest for path, digest in frozen):
        raise ValueError('配置、几何清单或标注草稿已在复核期间发生变化')
    return work, queue


def _decisions(path: Path, rows: list[dict]) -> dict[str, dict]:
    decisions = read_json(path)
    required = {row['image']: row for row in rows}
    indexed = {}
    if not isinstance(decisions, list):
        raise ValueError('Agent 决策文件必须是 JSON 数组')
    for item in decisions:
        key = item.get('image') if isinstance(item, dict) else None
        if not isinstance(key, str) or key not in required or key in indexed:
            raise ValueError('Agent 决策中出现未知或重复的图像')
        if item.get('action') not in ('keep', 'relabel', 'archive'):
            raise ValueError(f'{key} 的 action 须为 keep、relabel 或 archive')
        if not isinstance(item.get('reason'), str) or not item['reason'].strip():
            raise ValueError(f'{key} 缺少复核依据')
        light = required[key]['brightness']
        archive_brightness = item['action'] == 'archive' and item.get('archive_kind') == 'brightness'
        check_brightness = item['action'] != 'archive' and (light.get('outcome') == 'suspect' or light.get('possible_change'))
        if archive_brightness or check_brightness:
            if not isinstance(item.get('brightness_reason'), str) or not item['brightness_reason'].strip():
                raise ValueError(f'{key} 需记录亮度变化的复核依据')
        if archive_brightness and 'brightness_reference' in item:
            if not any(peer['image'] == item['brightness_reference'] and
                       peer.get('relative_difference_pct') is not None for peer in light.get('peers', [])):
                raise ValueError(f'{key} 的亮度对照需在配置的接触外扩下有效')
        if item['action'] != 'archive':
            if item.get('source') not in ('automatic', 'reference'):
                raise ValueError(f'{key} 缺少标注来源')
            if item.get('center_confidence') not in ('high', 'medium') or item.get('depth_confidence') not in ('high', 'medium', 'low'):
                raise ValueError(f'{key} 缺少球心或压深置信度')
            if item['depth_confidence'] == 'low' and not item.get('depth_reason'):
                raise ValueError(f'{key} 低置信压深需记录仍可使用该轮廓的依据')
        indexed[key] = item
    if missing := required.keys() - indexed.keys():
        raise ValueError(f'Agent 决策缺少 {len(missing)} 张，首张为 {sorted(missing)[0]}')
    return indexed


def _candidate(decision: dict, auto: RegionAnnotation | None, earlier: RegionAnnotation | None,
               shape: tuple[int, int], radius: float, *, automatic_pending: bool = False) -> RegionAnnotation:
    base = auto if decision['source'] == 'automatic' else earlier
    if decision['action'] == 'keep':
        pending_choice = decision['source'] == 'automatic' and automatic_pending
        if base is None or (base.status == 'skip' and not pending_choice):
            raise ValueError('保留需有可用的原标注')
        if earlier is not None and earlier.status == 'skip' and not pending_choice:
            raise ValueError('历史复核已判异常，需提交明确重标值')
        return replace(base, status='draft')
    xy, depth = decision.get('center_px'), decision.get('indentation_depth_mm')
    if (not isinstance(xy, list) or len(xy) != 2
            or any(isinstance(v, bool) or not isinstance(v, (float, int)) for v in xy)
            or not np.isfinite(xy).all() or not np.all((np.array(xy) >= 0) & (np.array(xy) < shape))
            or isinstance(depth, bool) or not isinstance(depth, (float, int)) or not 0 < depth <= radius):
        raise ValueError('重标需提供图像内的有限球心和 (0, R] 内的压深')
    if base is None:
        # The sphere solver computes and replaces this seed polygon from the submitted center and depth.
        base = RegionAnnotation(decision['image'], shape, semantics='contact_boundary',
                                center_px=tuple(xy), shape='sphere_contact', indentation_depth_mm=depth,
                                contour_px=[[xy[0] - 1, xy[1]], [xy[0], xy[1] - 1], [xy[0] + 1, xy[1]]])
    return replace(base, status='draft', center_px=tuple(xy), indentation_depth_mm=float(depth))


def _validate(row: dict, decision: dict, auto: RegionAnnotation | None, earlier: RegionAnnotation | None,
              settings, anchor, half_width: float, first_record):
    image = load_linear_image(row['source'])
    entry = row['entry']
    diagnostics = row.get('automatic', {}).get('diagnostics', {})
    automatic_pending = (diagnostics.get('center_review', {}).get('outcome') == 'pending'
                         or diagnostics.get('border_recovery', {}).get('deferred', False))
    region = _candidate(decision, auto, earlier, image.shape[:2][::-1], settings.sphere_radius_mm,
                        automatic_pending=automatic_pending)
    if region.indentation_depth_mm > settings.sphere_radius_mm:
        raise ValueError('压深超过球半径')
    record = load_contact_record(entry, region, settings, anchor, verify_source=True)
    boundary = np.asarray(record['contact_boundary_px'])
    if (boundary.ndim != 2 or boundary.shape[1] != 2 or len(boundary) < 3 or not np.isfinite(boundary).all()
            or not np.all((boundary >= 0) & (boundary < np.asarray(region.image_size)))):
        raise ValueError('球面轮廓未完整投影在图像内')
    region = replace(region, contour_px=boundary.tolist(),
                     semi_axes_px=tuple(map(float, np.ptp(boundary, axis=0) / 2)))
    region_boundary_points(region)
    mask = region_masks(region, image.shape, outer_margin_px=0)['contact']
    if np.any(mask & ~record['frame'].surface_mask) or cv2.connectedComponents(mask.astype(np.uint8))[0] != 2:
        raise ValueError('接触轮廓越出有效胶面或不连通')
    if first_record is not None:
        validate_calibration_frames([first_record, record])
    samples = prepare_calibration_frame(record, settings, half_width)
    u_grid, a_geom_mm = contact_normalized_radius_grid(
        record['frame'], record['contact_center_parameters'],
        settings.sphere_radius_mm, region.indentation_depth_mm,
    )
    alpha = settings.contact_core_radius_fraction
    core_points = int(np.count_nonzero(samples.contact_valid & np.isfinite(u_grid) & (u_grid <= alpha)))
    counts = dict(
        background_points=int(samples.background_valid.sum()),
        contact_points=int(samples.contact_valid.sum()),
        core_points=core_points,
        core_radius_fraction=alpha,
        a_geom_mm=round(a_geom_mm, 4),
    )
    return region, record, counts, image


def _verify_cache(row: dict, geometry: Path) -> None:
    expected = row.get('cache_sha256')
    if expected is None:
        return
    index = row['entry']['index']
    if file_sha256(prepared_frame_path(geometry, index)) != expected:
        raise ValueError(f"{row['image']} 的几何缓存在复核期间发生变化")


def _copy_source(row: dict, destination: Path) -> None:
    if file_sha256(Path(row['source'])) != row['sha256']:
        raise ValueError(f"{row['image']} 在复核期间发生变化")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(row['source'], destination)
    if file_sha256(destination) != row['sha256']:
        raise ValueError(f"{row['image']} 复制后的校验和不一致")


def _brightness_comparison(
    row: dict, sources: dict[str, dict], target: Path, reference: str | None = None,
) -> str | None:
    light = row['brightness']
    references = {reference} if reference is not None else light.get('step', {}).get('reference_frames')
    peers = [p for p in light.get('peers', []) if p['image'] in sources
             and (references is None or p['image'] in references)]
    if not peers:
        return None
    peer = max(peers, key=lambda p: (p.get('relative_difference_pct') is not None,
                                    p['material_regions'], p['matching_points']))
    before = linear_rgb_to_tracking_bgr8(load_linear_image(sources[peer['image']]['source']))
    after = linear_rgb_to_tracking_bgr8(load_linear_image(row['source']))
    if before.shape != after.shape:
        return None
    panels = []
    for image, title in ((before, peer['image']), (after, row['image'])):
        panel = cv2.copyMakeBorder(image, 24, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(panel, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(panel)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_png(target, np.hstack(panels))
    return peer['image']


def _publication_job(geometry, settings, anchor, half_width, job):
    row, decision, auto, earlier = job
    if row['state'] == ARCHIVE:
        return None, None, None, None, '；'.join(row['flags'])
    if decision['action'] == 'archive':
        return None, None, None, None, None
    _verify_cache(row, geometry)
    try:
        candidate, record, counts, image = _validate(
            row, decision, auto, earlier, settings, anchor, half_width, {'frame': anchor})
    except FRAME_ERRORS as error:
        return None, None, None, None, str(error)
    core_boundary = None
    if decision['action'] == 'relabel' and settings.contact_core_radius_fraction < 1.0:
        try:
            core_boundary = contact_core_boundary_px(
                record['frame'], candidate.center_px, candidate.indentation_depth_mm,
                settings.sphere_radius_mm, settings.side, settings.contact_core_radius_fraction,
            )
        except FRAME_ERRORS:
            core_boundary = None
    return candidate, counts, (image if decision['action'] == 'relabel' else None), core_boundary, None


def _publication_inputs(rows, decisions, auto, earlier):
    for row in rows:
        key = row['image']
        fields = ('image', 'source', 'entry', 'state', 'flags', 'cache_sha256', 'automatic')
        yield {field: row[field] for field in fields}, decisions[key], auto.get(key), earlier.get(key)


def _publish(
    assets: Path, queue: dict, decisions: dict, work: Path, *, replace_existing: bool = True, workers: int = 1,
) -> dict:
    geometry = Path(queue['geometry']) if queue['geometry'] else None
    root = Path(queue['root'])
    auto = load_regions(work / 'automatic_regions.yaml', root)
    earlier = load_regions(work / 'reference_regions.yaml', root)
    settings = anchor = half_width = None
    if geometry:
        config = Path(queue['config'])
        settings = review_settings(config, geometry)
        anchor = load_frame_calibration_data(geometry / 'reference_surface.npz', settings)
        half_width = get_curvature_smoothing_half_width_mm(load_config(config))
    labels, entries, audit, archive = {}, [], [], []
    sources = {row['image']: row for row in queue['frames']}
    with TemporaryDirectory(prefix='.optical-anno-publish-', dir=assets.parent) as temp:
        stage = Path(temp) / 'assets'
        passed, rejected = stage / PASS, stage / ARCHIVE
        for folder in (passed / 'images', passed / 'comparison', rejected / 'images', rejected / 'evidence'):
            folder.mkdir(parents=True)
        validation = frame_results(
            _publication_job, (geometry, settings, anchor, half_width),
            _publication_inputs(queue['frames'], decisions, auto, earlier), workers,
        )
        for row, (candidate, counts, image, core_boundary, validation_error) in zip(queue['frames'], validation, strict=True):
            key, decision = row['image'], decisions[row['image']]
            reason = decision['reason']
            category = PASS if candidate is not None else ARCHIVE
            destination = (passed if candidate is not None else rejected) / 'images' / key
            _copy_source(row, destination)
            detail = dict(image=key, state=category, source=row['source'], sha256=row['sha256'],
                          destination=(assets / destination.relative_to(stage)).as_posix(),
                          agent_action=decision['action'], reason=reason, validation_error=validation_error,
                          archive_kind=(decision.get('archive_kind') or ('geometry' if validation_error else 'annotation'))
                          if category == ARCHIVE else None,
                          proposed_center_px=decision.get('center_px'), proposed_depth_mm=decision.get('indentation_depth_mm'),
                          center_confidence=decision.get('center_confidence'),
                          depth_confidence=decision.get('depth_confidence'), depth_reason=decision.get('depth_reason'),
                          brightness_outcome=row['brightness'].get('outcome'),
                          brightness_reason=decision.get('brightness_reason'),
                          initial_flags='；'.join(row['flags']))
            base = auto.get(key)
            if base is None:
                base = earlier.get(key)
            if base is not None:
                detail.update(old_center_px=list(base.center_px), old_depth_mm=base.indentation_depth_mm)
            if candidate is not None:
                labels[key] = candidate
                entries.append(dict(row['entry'], source_image=detail['destination']))
                detail.update(center_px=list(candidate.center_px), depth_mm=candidate.indentation_depth_mm, **counts)
                if decision['action'] == 'relabel':
                    preview = passed / 'comparison' / Path(key).with_suffix('.png')
                    preview.parent.mkdir(parents=True, exist_ok=True)
                    save_png(preview, solver_overlay(
                        linear_rgb_to_tracking_bgr8(image), candidate, None, comparison=base,
                        core_boundary_px=core_boundary,
                        core_radius_fraction=settings.contact_core_radius_fraction if settings else None,
                    ))
            else:
                archive.append(detail)
                card = row['evidence'].get('image_file')
                if card is not None and (source := work / 'evidence' / card).is_file():
                    preview = rejected / 'evidence' / Path(key).with_suffix('.png')
                    preview.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, preview)
                if (decision.get('archive_kind') == 'brightness' and row['state'] != ARCHIVE):
                    path = rejected / 'brightness_comparison' / Path(key).with_suffix('.png')
                    try:
                        if peer := _brightness_comparison(row, sources, path, decision.get('brightness_reference')):
                            detail['brightness_reference'] = peer
                    except FRAME_ERRORS as error:
                        detail['brightness_comparison_error'] = str(error)
            audit.append(detail)
            if len(audit) % 50 == 0:
                print(f'发布验证 {len(audit)}/{len(queue["frames"])}', flush=True)
        if geometry:
            new_geometry = passed / 'geometry'
            (new_geometry / 'prepared').mkdir(parents=True)
            for name in ('reference_coordinates.npz', 'reference_surface.npz'):
                shutil.copy2(geometry / name, new_geometry / name)
            for entry in entries:
                index = entry['index']
                shutil.copy2(prepared_frame_path(geometry, index), prepared_frame_path(new_geometry, index))
            manifest = read_json(geometry / 'manifest.json')
            write_json(new_geometry / 'manifest.json', dict(manifest, image_root=str(assets / PASS / 'images'),
                                                        images=entries))
        save_regions(passed / 'regions.yaml', labels, image_root=passed / 'images')
        write_audit_csv(passed / 'frame_audit.csv', audit)
        write_audit_csv(rejected / 'archive.csv', archive)
        result = dict(images=len(audit), counts={PASS: len(labels), ARCHIVE: len(archive)},
                      relabelled=sum(row['agent_action'] == 'relabel' and row['state'] == PASS for row in audit),
                      trainable=len(labels) >= 3 and geometry is not None, geometry_dir='geometry' if geometry else None,
                      regions_sha256=file_sha256(passed / 'regions.yaml'))
        if settings is not None:
            result.update(sphere_radius_mm=settings.sphere_radius_mm, sphere_side=settings.sphere_side)
        write_json(passed / 'report.json', result)
        replace_publication(stage, assets, replace_existing=replace_existing)
    return result


def finalize(args) -> None:
    run = args.run.resolve()
    if run.is_relative_to(ASSETS):
        raise ValueError('请在发布目录外准备复核材料')
    if args.workers < 1:
        raise ValueError('--workers 须为正整数')
    if args.workers > 1:
        cv2.setNumThreads(1)
    work, queue = _queue(run)
    decisions = _decisions(args.decisions, queue['frames'])
    assets = ASSETS if args.output is None else args.output.expanduser().resolve()
    if args.output is not None:
        source = Path(queue['root'])
        reserved = (ASSETS / PASS, ASSETS / ARCHIVE, run, source)
        if ASSETS.is_relative_to(assets) or any(
                assets.is_relative_to(path) or path.is_relative_to(assets) for path in reserved):
            raise ValueError('新批次目录应独立于当前发布、复核和原图目录')
        if assets.exists():
            raise FileExistsError(f'新批次目录已存在：{assets}')
        assets.parent.mkdir(parents=True, exist_ok=True)
    result = _publish(assets, queue, decisions, work, replace_existing=args.output is None, workers=args.workers)
    print(json.dumps(result, ensure_ascii=False))
    print(assets)
    if result['trainable']:
        command = 'uv run optical-train'
        if args.output is not None:
            command += f' --annotation-run {quote(str(assets / PASS))}'
        print(command)


def probe(args) -> None:
    work, queue = _queue(args.run.resolve())
    row = next((item for item in queue['frames'] if item['image'] == args.image), None)
    if row is None or row['state'] == ARCHIVE:
        raise ValueError('该图没有可用的源图或冻结几何')
    geometry, config = Path(queue['geometry']), Path(queue['config'])
    _verify_cache(row, geometry)
    settings = review_settings(config, geometry)
    anchor = load_frame_calibration_data(geometry / 'reference_surface.npz', settings)
    half_width = get_curvature_smoothing_half_width_mm(load_config(config))
    auto = load_regions(work / 'automatic_regions.yaml', queue['root']).get(args.image)
    reference = load_regions(work / 'reference_regions.yaml', queue['root']).get(args.image)
    decision = dict(image=args.image, action='relabel', source=args.source,
                    center_px=args.center, indentation_depth_mm=args.depth)
    candidate, record, counts, image = _validate(row, decision, auto, reference, settings, anchor, half_width, None)
    if args.preview:
        core_boundary = None
        if settings.contact_core_radius_fraction < 1.0:
            try:
                core_boundary = contact_core_boundary_px(
                    record['frame'], candidate.center_px, candidate.indentation_depth_mm,
                    settings.sphere_radius_mm, settings.side, settings.contact_core_radius_fraction,
                )
            except FRAME_ERRORS:
                core_boundary = None
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        save_png(args.preview, solver_overlay(
            linear_rgb_to_tracking_bgr8(image), candidate, None,
            comparison=reference or auto, core_boundary_px=core_boundary,
            core_radius_fraction=settings.contact_core_radius_fraction,
        ))
    print(json.dumps(dict(image=args.image, center_px=candidate.center_px, depth_mm=candidate.indentation_depth_mm,
                          semi_axes_px=candidate.semi_axes_px, **counts), ensure_ascii=False))


def main() -> None:
    from optical_anno.cli import main as run_cli

    run_cli()


if __name__ == '__main__':
    main()
