"""Prepare, review, train and evaluate a measured-sphere optical calibration."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
import csv
from dataclasses import dataclass
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import local

import cv2
import numpy as np
import yaml

from optical_anno.storage import file_sha256, read_json, write_audit_csv, write_json

from .alignment import AlignedFrame, _read_csv, _timeline, align_frames, export_frames, save_alignment
from .audit import audit_light, sample_light, write_preview
from .configuration import CONFIG_SCOPE, calibration_config_sha256, matches_legacy_config


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'
SPHERE_RADIUS_MM = 3.0
TRAIN = '标定'
VALIDATION = '验证'


@dataclass(frozen=True)
class Run:
    config: Path
    reference: Path
    hand_eye: Path
    output: Path
    train: Path
    validation: Path

    @property
    def anchor_path(self) -> Path:
        return self.output / 'reference' / 'reference_surface.npz'

    @property
    def sessions(self) -> dict[str, Path]:
        return {TRAIN: self.train, VALIDATION: self.validation}

    def settings(self):
        from calibrate.utils.norm_pipeline import parse_settings
        return parse_settings(self.config, dict(
            method='mlp8', sphere_radius_mm=SPHERE_RADIUS_MM, reference_image=self.reference,
            work_dir=self.anchor_path.parent,
        ))

    def builder(self, *, reuse_anchor: bool = True):
        from .geometry import PreciseGeometryBuilder
        return PreciseGeometryBuilder(
            self.config, self.reference, self.anchor_path.parent, radius_mm=SPHERE_RADIUS_MM,
            anchor_path=self.anchor_path if reuse_anchor and self.anchor_path.exists() else None,
        )

    def verify_inputs(self, *, initialize: bool = False) -> None:
        paths = {key: getattr(self, key) for key in ('config', 'reference', 'hand_eye')}
        for name, session in self.sessions.items():
            paths.update({f'{name}/{file}': session / file for file in ('camera.avi', 'frames.csv', 'points.csv')})
        sources = {key: {'path': str(path), 'sha256': file_sha256(path)} for key, path in paths.items()}
        sources['config'] = dict(path=str(self.config), sha256=calibration_config_sha256(self.config),
                                 scope=CONFIG_SCOPE)
        inputs = dict(sphere_radius_mm=SPHERE_RADIUS_MM, sources=sources)
        path = self.output / 'inputs.json'
        if path.exists():
            previous = read_json(path)
            old_sources = previous.get('sources', {}) if isinstance(previous, dict) else {}
            old_config = old_sources.get('config', {}) if isinstance(old_sources, dict) else {}
            if isinstance(old_config, dict) and 'scope' not in old_config:
                # Legacy records hash the configuration file's raw bytes. The
                # video-only section can be removed only when its remaining
                # bytes reproduce that exact recorded hash.
                same_config = (old_config.get('path') == str(self.config)
                               and isinstance(old_config.get('sha256'), str)
                               and matches_legacy_config(self.config, old_config['sha256']))
                expected = dict(inputs, sources=dict(sources, config=old_config))
                valid = same_config and previous == expected
                if not same_config and previous == expected:
                    raise ValueError(f'{path} 的旧版配置字节不符。请用 --config 指向准备时的原始配置，'
                                     '并用 --timing-config 单独指定视频评价配置')
            else:
                valid = previous == inputs
            if not valid:
                raise ValueError(f'{path} 与当前输入不符，请为新的批次选择工作目录')
        elif initialize:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, inputs)
        else:
            raise ValueError(f'请先执行 prepare 生成 {path}')

    def align(self, name: str, *, export: bool = False) -> list[AlignedFrame]:
        source = self.sessions[name]
        destination = self.output / name
        frames = align_frames(source, self.hand_eye)
        if export:
            images = destination / 'images'
            if not (destination / 'alignment.csv').is_file() or any(
                not (images / frame.key).is_file() for frame in frames
            ):
                export_frames(source / 'camera.avi', frames, images)
            save_alignment(destination / 'alignment.csv', frames)
        return frames


@dataclass(frozen=True)
class BundleEvaluationRun(Run):
    bundle_dir: Path
    bundle_fingerprint: str
    radius_mm: float

    @property
    def anchor_path(self) -> Path:
        return self.bundle_dir / 'reference' / 'reference_surface.npz'

    @property
    def sessions(self) -> dict[str, Path]:
        return {VALIDATION: self.validation}

    def settings(self):
        from calibrate.utils.norm_pipeline import parse_settings
        return parse_settings(self.config, dict(
            method='mlp8', sphere_radius_mm=self.radius_mm, reference_image=self.reference,
            work_dir=self.anchor_path.parent,
        ))

    def builder(self, *, reuse_anchor: bool = True):
        from .geometry import PreciseGeometryBuilder
        if not self.anchor_path.is_file():
            raise FileNotFoundError(f'标定包缺少参考曲面：{self.anchor_path}')
        return PreciseGeometryBuilder(self.config, self.reference, self.anchor_path.parent,
                                      radius_mm=self.radius_mm, anchor_path=self.anchor_path)

    def verify_inputs(self, *, initialize: bool = False) -> None:
        paths = {'hand_eye': self.hand_eye, **{
            f'{VALIDATION}/{name}': self.validation / name for name in ('camera.avi', 'frames.csv', 'points.csv')
        }}
        inputs = dict(format_version=1, bundle=str(self.bundle_dir), bundle_fingerprint=self.bundle_fingerprint,
                      sphere_radius_mm=self.radius_mm,
                      sources={key: dict(path=str(path), sha256=file_sha256(path)) for key, path in paths.items()})
        path = self.output / 'inputs.json'
        if path.exists():
            if read_json(path) != inputs:
                raise ValueError(f'{path} 与当前标定包或验证数据不一致，请选择新的工作目录')
        elif initialize:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, inputs)
        else:
            raise ValueError(f'请先执行 prepare 生成 {path}')


_AUDIT_WORKER = None
_AUDIT_CORE_FRACTION: float | None = None


def _init_audit_worker(run: Run) -> None:
    global _AUDIT_WORKER, _AUDIT_CORE_FRACTION
    cv2.setNumThreads(1)
    _AUDIT_WORKER = run.builder()
    _AUDIT_CORE_FRACTION = run.settings().contact_core_radius_fraction


def _audit_one(task: tuple[AlignedFrame, Path]) -> tuple[dict, object, np.ndarray | None]:
    frame, directory = task
    row = dict(image=frame.key, frame_id=frame.frame_id, elapsed_s=frame.elapsed_s,
               position_source=frame.position_source)
    try:
        record = _AUDIT_WORKER.build(frame.key, frame.center_camera_mm, directory / 'images' / frame.key)
    except (ValueError, RuntimeError, cv2.error) as exc:
        return dict(row, geometry='failed', reason=str(exc)), None, None
    mask = record['contact_mask']
    row.update(geometry=record['contact_status'], contact_points=int(np.count_nonzero(mask)),
               label_points=int(np.count_nonzero(record['sample_valid_mask'])),
               indentation_depth_mm=record.get('indentation_depth_mm'),
               center_signed_distance_mm=record['center_signed_distance_mm'],
               marker_reprojection_rms_px=record['metrics']['reprojection_rms_px'])
    write_preview(record, directory / 'previews' / frame.key, core_fraction=_AUDIT_CORE_FRACTION)
    try:
        light = sample_light(record)
    except (ValueError, RuntimeError, cv2.error) as exc:
        row['light_sample_error'] = str(exc)
        light = None
    return row, light, mask


def _prepare(run: Run, workers: int) -> None:
    run.verify_inputs(initialize=True)
    anchor = run.builder().anchor
    pool = (ProcessPoolExecutor(workers, mp_context=get_context('spawn'),
                                initializer=_init_audit_worker, initargs=(run,))
            if workers > 1 else nullcontext())
    with pool as executor:
        if executor is None:
            _init_audit_worker(run)
        for name in run.sessions:
            frames = run.align(name, export=True)
            directory = run.output / name
            path = directory / 'light_audit.json'
            if path.is_file():
                print(f'{name}复用已生成的几何和光场审核材料。', flush=True)
                continue
            (directory / 'previews').mkdir(exist_ok=True)
            tasks = ((frame, directory) for frame in frames)
            outcomes = executor.map(_audit_one, tasks) if executor else map(_audit_one, tasks)
            rows, samples, masks = [], {}, {}
            for index, (row, light, mask) in enumerate(outcomes, 1):
                rows.append(row)
                if light is not None:
                    samples[row['image']] = light
                if mask is not None:
                    masks[row['image']] = mask
                if index == 1 or index % max(1, len(frames) // 10) == 0 or index == len(frames):
                    print(f'{name}几何 {index}/{len(frames)} 帧。', flush=True)
            write_audit_csv(directory / 'geometry.csv', rows)
            if not masks:
                raise ValueError(f'{name}几何处理失败，请检查 {directory / "geometry.csv"}')
            np.savez_compressed(directory / 'contact_masks.npz', **masks)
            light = audit_light(samples, run.settings().background_contact_exclusion_margin_px)
            for row in rows:
                row['light'] = light.get(row['image'], dict(
                    outcome='insufficient', reason=row.get('light_sample_error') or row.get('reason') or '材料点不足',
                ))
            suspects = [dict(image=row['image'], action='', reason='') for row in rows
                        if row['light']['outcome'] == 'suspect']
            with NamedTemporaryFile(dir=directory, suffix='.json', delete=False) as handle:
                temporary = Path(handle.name)
            try:
                write_json(temporary, dict(coordinate_chart_id=anchor.chart.chart_id, frames=rows))
                write_json(directory / 'light_decisions.template.json',
                           dict(audit_sha256=file_sha256(temporary), decisions=suspects))
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            print(f'{name}光场审核材料已写入 {path}，需复核 {len(suspects)} 帧。', flush=True)
    _prepare_presence(run, anchor.camera)


def _prepare_presence(run: Run, camera) -> None:
    from .presence import check_presence
    margin = run.settings().background_contact_exclusion_margin_px
    for name in run.sessions:
        directory = run.output / name
        path = directory / 'contact_audit.json'
        if not path.is_file():
            check_presence(directory, camera, radius_mm=getattr(run, 'radius_mm', SPHERE_RADIUS_MM),
                           exclusion_margin_px=margin)
        rows = read_json(path)['frames']
        suspects = [dict(image=row['image'], action='', reason='') for row in rows
                    if row['geometry'] == 'contact' and row['outcome'] != 'supported']
        write_json(directory / 'contact_decisions.template.json',
                   dict(audit_sha256=file_sha256(path), decisions=suspects))
        print(f'{name}压入可见性审核材料已写入 {path}，需复核 {len(suspects)} 帧。', flush=True)


def _decisions(audit_path: Path, review_path: Path, images: set[str], required: set[str]) -> dict[str, str]:
    if not review_path.is_file():
        raise ValueError(f'请完成复核并保存 {review_path}')
    review = read_json(review_path)
    if review['audit_sha256'] != file_sha256(audit_path):
        raise ValueError(f'{review_path} 对应的审核材料已变化')
    decisions = {}
    for decision in review['decisions']:
        image, action, reason = (decision[key] for key in ('image', 'action', 'reason'))
        if image not in images or image in decisions or action not in ('keep', 'archive') or not reason.strip():
            raise ValueError(f'{review_path} 有无效或重复的审核记录：{image}')
        decisions[image] = action
    missing = sorted(required - decisions.keys())
    if missing:
        raise ValueError(f'{review_path} 还有 {len(missing)} 帧待复核，首帧 {missing[0]}')
    return decisions


def read_validation_exclusions(session: Path, frames: list[AlignedFrame]) -> dict[int, str]:
    """Return excluded capture IDs and reasons after checking them against aligned frames."""
    path = session / 'validation_exclusions.json'
    if not path.exists():
        return {}
    data = read_json(path)
    if not isinstance(data, dict) or set(data) != {'frames'} or not isinstance(data['frames'], list):
        raise ValueError(f'{path} 必须包含 frames 数组')
    by_id = {frame.frame_id: frame.key for frame in frames}
    exclusions = {}
    for index, entry in enumerate(data['frames'], 1):
        if not isinstance(entry, dict) or set(entry) != {'capture_frame_id', 'image_key', 'reason'}:
            raise ValueError(f'{path} 第 {index} 条排除记录的字段无效')
        frame_id, image_key, reason = (entry[key] for key in ('capture_frame_id', 'image_key', 'reason'))
        if (type(frame_id) is not int or not isinstance(image_key, str)
                or not isinstance(reason, str) or not reason.strip()):
            raise ValueError(f'{path} 第 {index} 条排除记录的帧编号、图像或原因无效')
        if by_id.get(frame_id) != image_key:
            raise ValueError(f'{path} 第 {index} 条排除记录与录像帧不一致：{frame_id}, {image_key}')
        if frame_id in exclusions:
            raise ValueError(f'{path} 存在重复的排除记录：{image_key}')
        exclusions[frame_id] = reason.strip()
    return exclusions


def _accepted_frames(run: Run, name: str) -> tuple[list[AlignedFrame], dict, dict[str, bool]]:
    directory = run.output / name
    audit_path, review_path = (directory / f'light_{filename}.json' for filename in ('audit', 'decisions'))
    contact_path, contact_review = (directory / f'contact_{filename}.json' for filename in ('audit', 'decisions'))
    if not audit_path.is_file() or not contact_path.is_file():
        raise ValueError(f'请先执行 prepare 生成 {name}录像的审核材料')
    report, contact_report = read_json(audit_path), read_json(contact_path)
    if (contact_report['geometry_sha256'] != file_sha256(directory / 'geometry.csv')
            or contact_report['alignment_sha256'] != file_sha256(directory / 'alignment.csv')):
        raise ValueError(f'{contact_path} 与当前几何或逐帧对齐结果不一致')
    rows = {row['image']: row for row in report['frames']}
    contact_rows = {row['image']: row for row in contact_report['frames'] if row['geometry'] == 'contact'}
    frames = run.align(name)
    if set(rows) != {frame.key for frame in frames}:
        raise ValueError(f'{audit_path} 的帧清单与对齐结果不一致')
    if set(contact_rows) != {key for key, row in rows.items() if row['geometry'] == 'contact'}:
        raise ValueError(f'{contact_path} 的帧清单与接触几何不一致')
    exclusions_path = run.sessions[name] / 'validation_exclusions.json'
    exclusions = read_validation_exclusions(run.sessions[name], frames) if name == VALIDATION else {}
    light_decisions = _decisions(audit_path, review_path, set(rows), {
        key for key, row in rows.items() if row['light']['outcome'] == 'suspect'
    })
    contact_decisions = _decisions(contact_path, contact_review, set(contact_rows), {
        key for key, row in contact_rows.items() if row['outcome'] != 'supported'
    })
    settings = run.settings()
    is_train = name == TRAIN
    lut_max = settings.lut_max_indentation_depth_mm if is_train else None
    bg_max = settings.background_max_indentation_depth_mm if is_train else None
    accepted = []
    include_for_lut: dict[str, bool] = {}
    selection = []
    counts = dict(total=len(frames), included=0, background_only_no_contact=0, background_only_deep=0,
                  endpoint=0, geometry_failed=0, no_contact=0, beyond_surface=0,
                  light_archived=0, no_visible_contact=0)
    if not is_train:
        counts['validation_excluded'] = 0
    for frame in frames:
        row = rows[frame.key]
        if frame.frame_id in exclusions:
            status = 'validation_excluded'
        elif row['geometry'] == 'failed' or (row['geometry'] != 'no_contact' and not row['label_points']):
            status = 'geometry_failed'
        elif row['geometry'] == 'no_contact':
            if row['center_signed_distance_mm'] < 0:
                status = 'beyond_surface'
            elif not is_train:
                status = 'no_contact'
            elif light_decisions.get(frame.key) == 'archive':
                status = 'light_archived'
            elif frame.position_source == 'endpoint':
                status = 'endpoint'
            else:
                status = 'background_only_no_contact'
                accepted.append(frame)
                include_for_lut[frame.key] = False
        elif contact_decisions.get(frame.key) == 'archive':
            status = 'no_visible_contact'
        elif light_decisions.get(frame.key) == 'archive':
            status = 'light_archived'
        elif frame.position_source == 'endpoint':
            status = 'endpoint'
        else:
            depth = float(row['indentation_depth_mm'])
            if bg_max is not None and depth >= bg_max:
                status = 'beyond_surface'
            elif lut_max is not None and depth > lut_max:
                status = 'background_only_deep'
                accepted.append(frame)
                include_for_lut[frame.key] = False
            else:
                status = 'included'
                accepted.append(frame)
                include_for_lut[frame.key] = True
        counts[status] += 1
        selected = dict(image=frame.key, frame_id=frame.frame_id, elapsed_s=frame.elapsed_s, status=status)
        if frame.frame_id in exclusions:
            selected['exclusion_reason'] = exclusions[frame.frame_id]
        selection.append(selected)
    write_audit_csv(directory / 'selection.csv', selection)
    if name == VALIDATION and exclusions_path.exists():
        counts.update(validation_exclusions=str(exclusions_path),
                      validation_exclusions_sha256=file_sha256(exclusions_path))
    counts.update(light_audit=str(audit_path), light_decisions=str(review_path),
                  contact_audit=str(contact_path), contact_decisions=str(contact_review),
                  chart_id=report['coordinate_chart_id'],
                  sphere_radius_mm=getattr(run, 'radius_mm', SPHERE_RADIUS_MM),
                  background_exclusion_margin_px=settings.background_contact_exclusion_margin_px,
                  deep_contact_depth_mm=settings.deep_contact_depth_mm,
                  deep_background_exclusion_margin_px=settings.deep_background_contact_exclusion_margin_px,
                  lut_max_indentation_depth_mm=lut_max,
                  background_max_indentation_depth_mm=bg_max)
    return accepted, counts, include_for_lut


def _records(run: Run, name: str, frames: list[AlignedFrame], workers: int,
             include_for_lut: dict[str, bool] | None = None):
    images = run.output / name / 'images'
    state = local()

    def build(frame: AlignedFrame) -> dict:
        if not hasattr(state, 'builder'):
            state.builder = run.builder()
        record = state.builder.build(frame.key, frame.center_camera_mm, images / frame.key)
        record['capture_frame_id'] = frame.frame_id
        record['capture_elapsed_s'] = frame.elapsed_s
        if include_for_lut is not None:
            record['include_for_lut'] = bool(include_for_lut[frame.key])
        return record

    pool = ThreadPoolExecutor(workers) if workers > 1 else nullcontext()
    with pool as executor:
        remaining = iter(frames)
        index = 0
        while batch := list(islice(remaining, workers)):
            records = executor.map(build, batch) if executor else map(build, batch)
            for record in records:
                index += 1
                if index == 1 or index % max(1, len(frames) // 10) == 0 or index == len(frames):
                    print(f'{name}读取通过复核的样本 {index}/{len(frames)} 帧。', flush=True)
                yield record


@dataclass(frozen=True)
class TrainingSession:
    name: str
    kind: str
    path: Path
    selection_file: Path
    selection_basis: str
    selection: dict[int, str]
    sphere_radius_mm: float | None


@dataclass(frozen=True)
class CaptureFrame:
    frame_id: int
    elapsed_s: float
    video_time_s: float

    @property
    def key(self) -> str:
        return f'frame_{self.frame_id:06d}.png'


def _manifest_path(value, base: Path, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} 必须是非空路径')
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _read_training_manifest(path: Path) -> tuple[list[TrainingSession], list[Path]]:
    """Load explicit frame decisions and session identities for multi-video training."""
    path = path.expanduser().resolve()
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or set(data) != {'format_version', 'sessions', 'validation_sessions'}:
        raise ValueError(f'{path} 必须包含 format_version、sessions 和 validation_sessions')
    if data['format_version'] != 1 or not isinstance(data['sessions'], list) or not data['sessions']:
        raise ValueError(f'{path} 的格式版本或训练场次无效')
    if not isinstance(data['validation_sessions'], list) or not data['validation_sessions']:
        raise ValueError(f'{path} 需显式列出独立验证场次')
    validations = [_manifest_path(value, path.parent, 'validation_sessions')
                   for value in data['validation_sessions']]
    if len(set(validations)) != len(validations):
        raise ValueError('验证场次重复')
    sessions = []
    for raw in data['sessions']:
        required = {'id', 'kind', 'path', 'selection_file', 'selection_basis'}
        if (not isinstance(raw, dict) or not required <= raw.keys()
                or set(raw) - required - {'sphere_radius_mm'}):
            raise ValueError(f'{path} 存在字段无效的训练场次')
        name, kind = raw['id'], raw['kind']
        if not isinstance(name, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name) is None:
            raise ValueError('场次 id 只能包含字母、数字、下划线和连字符')
        if kind not in ('measured_sphere', 'pure_bend'):
            raise ValueError(f'{name}: kind 应为 measured_sphere 或 pure_bend')
        basis = raw['selection_basis']
        if not isinstance(basis, str) or not basis.strip():
            raise ValueError(f'{name}: 请说明帧接触状态及候选帧的依据')
        radius = raw.get('sphere_radius_mm')
        if kind == 'measured_sphere':
            if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not np.isfinite(radius) or radius <= 0:
                raise ValueError(f'{name}: sphere_radius_mm 必须是有限正数')
            radius = float(radius)
        elif radius is not None:
            raise ValueError(f'{name}: 纯弯曲场次不使用球半径')
        session_path = _manifest_path(raw['path'], path.parent, f'{name}.path')
        selection_path = _manifest_path(raw['selection_file'], path.parent, f'{name}.selection_file')
        with selection_path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not {'frame_id', 'contact_state'} <= set(reader.fieldnames or ()):
                raise ValueError(f'{selection_path} 需包含 frame_id 和 contact_state 列')
            selection = {}
            for row in reader:
                try:
                    frame_id = int(row['frame_id'])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'{selection_path} 的帧编号无效') from exc
                state = row['contact_state']
                allowed = ('contact', 'no_contact') if kind == 'measured_sphere' else ('pure_bend',)
                if frame_id < 1 or frame_id in selection or state not in allowed:
                    raise ValueError(f'{selection_path} 的帧编号或接触状态无效：{frame_id}, {state}')
                selection[frame_id] = state
        if not selection:
            raise ValueError(f'{selection_path} 必须至少指定一帧')
        sessions.append(TrainingSession(name, kind, session_path, selection_path, basis.strip(), selection, radius))
    if len({s.name for s in sessions}) != len(sessions) or len({s.path for s in sessions}) != len(sessions):
        raise ValueError('训练场次 id 或路径重复')
    if not any(s.kind == 'measured_sphere' for s in sessions):
        raise ValueError('训练需要带实测球心的接触场次')
    train_videos = {file_sha256(session.path / 'camera.avi') for session in sessions}
    if len(train_videos) != len(sessions):
        raise ValueError('训练场次包含相同录像')
    if train_videos & {file_sha256(session / 'camera.avi') for session in validations}:
        raise ValueError('训练和验证场次使用了相同录像')
    return sessions, validations


def _capture_frames(session: Path) -> list[CaptureFrame]:
    source = session / 'frames.csv'
    rows = _read_csv(source, ('frame_id', 'elapsed_s', 'timestamp_utc', 'video_time_s'))
    ids, elapsed = _timeline(rows, 'frame_id', source)
    video_times = np.asarray([float(row['video_time_s']) for row in rows])
    if (not np.array_equal(ids, np.arange(1, len(ids) + 1))
            or not np.isfinite(video_times).all() or video_times[0] != 0
            or np.any(np.diff(video_times) <= 0)):
        raise ValueError(f'{source} 的帧编号或录像时间无效')
    return [CaptureFrame(int(frame_id), float(t), float(video_time))
            for frame_id, t, video_time in zip(ids, elapsed, video_times)]


def _manifest_records(sessions: list[TrainingSession], builder, output: Path, hand_eye: Path):
    from .training import training_role

    for session in sessions:
        directory = output / 'sessions' / session.name
        directory.mkdir(parents=True, exist_ok=True)
        frames = (align_frames(session.path, hand_eye) if session.kind == 'measured_sphere'
                  else _capture_frames(session.path))
        ids = {frame.frame_id for frame in frames}
        missing = session.selection.keys() - ids
        if missing:
            raise ValueError(f'{session.name}: 候选清单包含不存在的帧 {min(missing)}')
        images = directory / 'images'
        if any(not (images / frame.key).is_file() for frame in frames):
            export_frames(session.path / 'camera.avi', frames, images)
        if session.kind == 'measured_sphere':
            save_alignment(directory / 'alignment.csv', frames)
            from .geometry import PreciseGeometryBuilder
            current = PreciseGeometryBuilder(builder.config_path, builder.settings.reference_image,
                builder.anchor_path.parent, radius_mm=session.sphere_radius_mm, anchor_path=builder.anchor_path)
            sequence = None
        else:
            current = builder
            sequence = builder.pure_bend_sequence()
        rows = []
        try:
            for index, frame in enumerate(frames, 1):
                if frame.frame_id > max(session.selection):
                    break
                selected = frame.frame_id in session.selection
                if not selected and sequence is None:
                    continue
                key = f'{session.name}/{frame.key}'
                row = dict(image=key, frame_id=frame.frame_id, elapsed_s=frame.elapsed_s,
                           declared_contact=session.selection.get(frame.frame_id),
                           sphere_radius_mm=session.sphere_radius_mm)
                try:
                    if sequence is not None:
                        record = sequence.advance(key, images / frame.key, selected=selected)
                        if not selected:
                            continue
                    elif frame.position_source == 'endpoint':
                        row['training_role'] = 'endpoint'
                        rows.append(row)
                        continue
                    else:
                        record = current.build(key, frame.center_camera_mm, images / frame.key)
                    record['capture_frame_id'] = frame.frame_id
                    record['capture_elapsed_s'] = frame.elapsed_s
                    record['declared_contact'] = session.selection[frame.frame_id]
                    row.update(geometry=record.get('contact_status', 'pure_bend'),
                               indentation_depth_mm=record.get('indentation_depth_mm'),
                               center_signed_distance_mm=record.get('center_signed_distance_mm'),
                               training_role=training_role(record, builder.settings))
                    rows.append(row)
                    yield record
                except (ValueError, RuntimeError, cv2.error, OSError) as exc:
                    if selected:
                        rows.append(dict(row, training_role='geometry_failed', reason=str(exc)))
                if index == 1 or index % max(1, len(frames) // 10) == 0 or index == len(frames):
                    print(f'{session.name}目标厚度几何 {index}/{len(frames)} 帧。', flush=True)
        finally:
            write_audit_csv(directory / 'selection.csv', rows)


def _train_manifest(args) -> None:
    from utils.config import get_curvature_smoothing_half_width_mm, load_config
    from .geometry import PreciseGeometryBuilder
    from .thickness_bundle import write_bundle_config, write_thickness_bundle
    from .training import train

    if args.offset_mm is None or not np.isfinite(args.offset_mm):
        raise ValueError('--manifest 需要有限的 --offset-mm，单位 mm')
    output = args.work_dir.expanduser().resolve()
    if (output / 'config.yaml').exists() or (output / 'models').exists() or (output / 'reference').exists():
        raise FileExistsError(f'标定包目录已使用，请选择新目录：{output}')
    sessions, validations = _read_training_manifest(args.manifest)
    output.mkdir(parents=True, exist_ok=True)
    reference = args.reference.expanduser().resolve()
    hand_eye = args.hand_eye.expanduser().resolve()
    config = write_bundle_config(args.config, output, offset_mm=args.offset_mm, reference_image=reference)
    first_sphere = next(session for session in sessions if session.kind == 'measured_sphere')
    builder = PreciseGeometryBuilder(config, reference, output / 'reference', radius_mm=first_sphere.sphere_radius_mm)
    sources = []
    for session in sessions:
        names = ('camera.avi', 'frames.csv', 'points.csv') if session.kind == 'measured_sphere' else ('camera.avi', 'frames.csv')
        sources.append(dict(id=session.name, kind=session.kind, path=str(session.path),
                            sphere_radius_mm=session.sphere_radius_mm, selection_file=str(session.selection_file),
                            selection_sha256=file_sha256(session.selection_file), selection_basis=session.selection_basis,
                            files={name: file_sha256(session.path / name) for name in names}))
    inputs = dict(format_version=1, manifest=str(args.manifest.resolve()), manifest_sha256=file_sha256(args.manifest),
                  config=str(config), config_sha256=file_sha256(config), reference=str(reference),
                  reference_sha256=file_sha256(reference), hand_eye=str(hand_eye), hand_eye_sha256=file_sha256(hand_eye),
                  contact_offset_mm=args.offset_mm, sessions=sources,
                  validation_sessions=[dict(path=str(path), files={name: file_sha256(path / name)
                      for name in ('camera.avi', 'frames.csv', 'points.csv')}) for path in validations])
    write_json(output / 'training_inputs.json', inputs)
    half_width = get_curvature_smoothing_half_width_mm(load_config(config))
    train(_manifest_records(sessions, builder, output, hand_eye), builder.settings, builder.anchor,
          output / 'models', half_width, annotation_source=inputs)
    write_thickness_bundle(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('align', 'prepare', 'train', 'evaluate'))
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml')
    parser.add_argument('--timing-config', type=Path, help='评估时单独读取 video_evaluation 设置的配置文件')
    parser.add_argument('--reference', type=Path, default=ASSETS / 'reference_flat.npz')
    parser.add_argument('--hand-eye', type=Path, default=ASSETS / 'camera_measurement_transform.json')
    parser.add_argument('--train-session', type=Path, default=ASSETS / 'cali_norm_videos' / TRAIN)
    parser.add_argument('--validation-session', type=Path, help='独立验证录像目录')
    parser.add_argument('--work-dir', type=Path, default=ASSETS / 'optical_anno_precise')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--manifest', type=Path, help='多场次训练规格 YAML，仅用于 train')
    inputs.add_argument('--bundle', type=Path, help='逐厚度标定包，用于验证录像准备和评估')
    parser.add_argument('--offset-mm', type=float, help='多场次标定包的接触面偏移，单位 mm')
    parser.add_argument('--validation-radius-mm', type=float, help='标定包验证录像的实测球半径，单位 mm')
    parser.add_argument('--workers', type=int, default=1, help='审核准备和评估的并行工作数；多场次训练按顺序处理')
    parser.add_argument('--save-reconstruction', action='store_true', help='评估时另存完整重建网格')
    parser.add_argument('--resume', action='store_true', help='评估时复用已校验的逐帧结果')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers 必须为正整数')
    cv2.setNumThreads(1)
    if args.manifest is not None:
        if args.stage != 'train':
            parser.error('--manifest 仅用于 train')
        if args.validation_radius_mm is not None:
            parser.error('--validation-radius-mm 仅用于 --bundle')
        if args.workers != 1:
            parser.error('多场次训练按顺序处理，请使用 --workers 1')
        _train_manifest(args)
        return
    if args.offset_mm is not None:
        parser.error('--offset-mm 需与 --manifest 一起使用')
    if args.bundle:
        if args.stage not in ('align', 'prepare', 'evaluate'):
            parser.error('--bundle 用于 align、prepare 和 evaluate')
        if args.validation_session is None or args.validation_radius_mm is None:
            parser.error('--bundle 需要显式指定 --validation-session 和 --validation-radius-mm')
        if not np.isfinite(args.validation_radius_mm) or args.validation_radius_mm <= 0:
            parser.error('--validation-radius-mm 必须是有限正数')
        from .thickness_bundle import load_thickness_bundle
        bundle = load_thickness_bundle(args.bundle)
        output = args.work_dir.expanduser().resolve()
        if output.is_relative_to(bundle.directory):
            parser.error('--work-dir 必须位于标定包目录之外')
        validation = args.validation_session.expanduser().resolve()
        training_inputs = bundle.directory / 'training_inputs.json'
        if training_inputs.is_file():
            video_sha = file_sha256(validation / 'camera.avi')
            previous = read_json(training_inputs)
            if any(item['files']['camera.avi'] == video_sha for item in previous['sessions']):
                parser.error('验证录像与标定包的训练录像相同')
        run = BundleEvaluationRun(bundle.config, bundle.reference, args.hand_eye.expanduser().resolve(),
                                  output, validation, validation, bundle.directory, bundle.fingerprint,
                                  args.validation_radius_mm)
        models = bundle.directory / 'models'
    else:
        if args.validation_radius_mm is not None:
            parser.error('--validation-radius-mm 需与 --bundle 一起使用')
        validation = args.validation_session or ASSETS / 'cali_norm_videos' / VALIDATION
        run = Run(*(path.expanduser().resolve() for path in (
            args.config, args.reference, args.hand_eye, args.work_dir, args.train_session, validation,
        )))
        models = run.output / 'models'
    if args.stage == 'align':
        run.verify_inputs(initialize=True)
        for name in run.sessions:
            frames = run.align(name, export=True)
            print(f'{name}已对齐 {len(frames)} 帧。')
    elif args.stage == 'prepare':
        _prepare(run, args.workers)
    else:
        run.verify_inputs()
        name = TRAIN if args.stage == 'train' else VALIDATION
        frames, details, include_for_lut = _accepted_frames(run, name)
        builder = run.builder()
        settings = run.settings()
        if details['chart_id'] != builder.anchor.chart.chart_id:
            raise ValueError('光场审核使用的材料图表与当前参考图表不一致')
        records = _records(run, name, frames, args.workers,
                           include_for_lut=include_for_lut if args.stage == 'train' else None)
        if args.stage == 'train':
            from utils.config import get_curvature_smoothing_half_width_mm, load_config
            from .training import train
            half_width = get_curvature_smoothing_half_width_mm(load_config(run.config))
            train(records, settings, builder.anchor, models, half_width, annotation_source=details)
        else:
            from experiments.video_evaluation import MeasurementSeries, VideoTiming
            from utils.config import load_config
            from .evaluation import evaluate
            output = run.output / 'evaluation'
            output.mkdir(exist_ok=True)
            write_json(output / 'selection.json', details)
            measurements = MeasurementSeries.from_csv(run.validation / 'points.csv', run.hand_eye)
            timing_config = args.timing_config.expanduser().resolve() if args.timing_config else run.config
            video_timing = VideoTiming.from_config(load_config(timing_config))
            evaluate(records, settings, models / 'lut' / 'normal_lut.npz', output, run.config,
                     save_reconstruction=args.save_reconstruction, resume=args.resume, workers=args.workers,
                     measurements=measurements, video_timing=video_timing)
