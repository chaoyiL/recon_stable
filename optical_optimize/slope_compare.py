"""Score two real PWM acquisition archives under explicit optical assumptions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hardware.led_protocol import LedLayout
from utils.color_difference import CAMERA_RGB_TRANSFER_FUNCTION, bgr8_to_linear_rgb
from utils.image_io import load_linear_image

from .__main__ import create_run, write_json
from .field import detect_surface
from .slope_geometry import SurfaceSamples, load_surface, nominal_light_positions
from .slope_information import response_repeatability, score_information, slope_jacobian
from .slope_replay import MaterialSampler, ProbeResponse, reduce_preset


NOMINAL_MOUNT = dict(length_mm=55.9, width_mm=21.8, pitch_mm=6.25, center_clearance_mm=1.1)
NOMINAL_HEIGHT_MM = 6.25


def read_acquisition(directory: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'complete' or manifest['pixel_format'] != 'BGR8':
        raise ValueError('A complete BGR8 acquisition archive is required')
    states = [json.loads(line) for line in (directory / 'states.jsonl').read_text(encoding='utf-8').splitlines()]
    if (len(states) != manifest['planned_states'] or [row['index'] for row in states] != list(range(len(states)))
            or any(not row['complete'] for row in states)):
        raise ValueError('Acquisition has missing or incomplete states')
    return manifest, states


def marker_drift(directory: Path, states: list[dict], reference: Path) -> dict:
    base = detect_surface(load_linear_image(reference)).pixels
    drift = {}
    for row in states:
        if row['kind'] not in ('reference', 'end', 'noise'):
            continue
        frames = np.load(directory / row['file'], mmap_mode='r', allow_pickle=False)
        mean = np.mean([bgr8_to_linear_rgb(frame) for frame in frames[:10]], axis=0)
        name = f"{row['preset'] or 'session'}_{row['state']}"
        try:
            moving = detect_surface(mean).pixels
            drift[name] = float(np.sqrt(np.mean(np.sum((moving - base) ** 2, axis=-1))))
        except ValueError as error:
            drift[name] = str(error)
    return drift


def _load_power(path: Path | None, layout: LedLayout) -> np.ndarray | None:
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as data:
        power = np.asarray(data['relative_power'], float)
    if (power.shape != (layout.active_count, 3, 256) or not np.isfinite(power).all()
            or np.any(power < 0) or np.any(np.diff(power, axis=-1) < 0)):
        raise ValueError('relative_power must be a finite, monotone LED × RGB × 256 table')
    return power.reshape(-1, 256)


def _load_positions(path: Path, layout: LedLayout) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        xyz = np.asarray(data['positions_camera_mm'], float)
    if xyz.shape != (layout.active_count, 3) or not np.isfinite(xyz).all():
        raise ValueError('positions_camera_mm must contain one finite camera-frame XYZ in mm per LED')
    return xyz


def _estimate(surface: SurfaceSamples, positions: np.ndarray, response: ProbeResponse, min_mu: float):
    lights = positions[response.active_channels // 3]
    direction = lights[None] - surface.xyz_mm[:, None]
    distance = np.linalg.norm(direction, axis=-1)
    projection = -np.einsum('nlc,nc->nl', direction, surface.normals)
    mu = np.divide(projection, distance, out=np.full(distance.shape, np.nan), where=distance > 0)
    active = mu > min_mu
    uncertain = ~np.isfinite(mu) | (np.abs(mu) <= min_mu)
    if len(response.derivatives) > 1:
        repeats = response_repeatability(response.derivatives)
        measured, repeat_error = repeats.mean, repeats.standard_error_norm
    else:
        measured = response.derivatives[0]
        repeat_error = np.zeros(mu.shape)
    # Four state means contribute to the drift-corrected contrast. Adjacent
    # block samples are treated as independent for this diagnostic threshold.
    noise = np.sqrt(np.trace(response.covariance, axis1=-2, axis2=-1))
    step = np.min(response.fractional_spans, axis=0)
    noise_bound = (noise[:, None] * np.sqrt(4 / (response.frames_per_state * len(response.derivatives)))
                   / step[None])
    tolerance = 3 * np.maximum(repeat_error, noise_bound)

    def estimate(g, inactive_tolerance):
        return slope_jacobian(surface.xyz_mm, surface.normals, surface.tangent_frames, lights,
                              g, active, uncertain, min_mu, inactive_response_tolerance=inactive_tolerance)

    return estimate(measured, tolerance), [estimate(block, None).jacobian for block in response.derivatives]


def _finite_metrics(metrics: dict) -> dict:
    return {key: None if isinstance(value, float) and not np.isfinite(value) else value
            for key, value in metrics.items()}


def _repeatability(response: ProbeResponse, area: np.ndarray) -> dict:
    data = response.derivatives.astype(np.float64)
    mean = data.mean(axis=0)
    weights = area * response.photometric_valid
    energy = np.einsum('nlc,n->l', mean ** 2, weights)
    scatter = np.einsum('bnlc,n->l', (data - mean) ** 2, weights) / len(data)
    relative = np.sqrt(scatter / np.where(energy > 0, energy, np.nan))
    finite = relative[np.isfinite(relative)]
    span = response.fractional_spans / 2
    return dict(repeats=len(data), active_rgb_channels=len(energy),
                median_relative_channel_rms=float(np.median(finite)) if len(finite) else None,
                p90_relative_channel_rms=float(np.percentile(finite, 90)) if len(finite) else None,
                channels_above_20_percent_step=int(np.any(span > 0.2 + 1e-10, axis=0).sum()),
                maximum_relative_step=float(span.max()), pwm_sum=int(response.pwm.sum()),
                mean_dark_rgb=(np.average(response.dark_rgb, axis=0, weights=area)).tolist())


def _compare_scenario(surface: SurfaceSamples, positions: np.ndarray, responses: dict, min_mu: float) -> tuple[dict, dict]:
    scores, blocks, arrays = {}, {}, {}
    for name, response in responses.items():
        estimate, blocks[name] = _estimate(surface, positions, response, min_mu)
        reasons = dict(saturated_or_clipped=~response.photometric_valid,
                       uncertain_or_invalid_light_branch=estimate.branch_invalid_mask.any(axis=1),
                       response_on_geometrically_inactive_branch=estimate.inactive_mismatch_mask.any(axis=1))
        score = score_information(estimate.jacobian, response.covariance, surface.areas_mm2,
                                  estimate.valid_mask, invalid_reasons=reasons)
        scores[name] = (score, estimate)
        arrays.update({f'{name}_D': estimate.jacobian, f'{name}_F': score.information,
                       f'{name}_lambda_min': score.minimum_eigenvalue, f'{name}_valid': score.valid_mask,
                       f'{name}_cosines': estimate.cosines})
    common_mask = np.logical_and.reduce([score.valid_mask for score, _ in scores.values()])
    summary = {}
    for name, (score, estimate) in scores.items():
        covariance = responses[name].covariance
        common = score_information(estimate.jacobian, covariance, surface.areas_mm2, common_mask)
        per_block = [score_information(d, covariance, surface.areas_mm2, common_mask).metrics['information_p05']
                     for d in blocks[name]]
        area = surface.areas_mm2[common_mask]
        mean_d = estimate.jacobian[common_mask]
        energy = np.einsum('n,nij,nij->', area, mean_d, mean_d)
        block_spread = []
        for d in blocks[name]:
            delta = d[common_mask] - mean_d
            error = np.einsum('n,nij,nij->', area, delta, delta)
            block_spread.append(float(np.sqrt(error / energy)) if energy > 0 else None)
        summary[name] = dict(full_domain=_finite_metrics(score.metrics), common_domain=_finite_metrics(common.metrics),
                             block_information_p05=per_block, relative_D_block_rms=block_spread)
    old, new = (summary[name]['common_domain']['information_p05'] for name in ('old', 'new'))
    preferred = ('old' if old > new else 'new' if new > old else 'tie') if old is not None and new is not None else None
    return dict(preferred=preferred, **summary), dict(common_mask=common_mask, light_xyz_mm=positions, **arrays)


def _plot(surface: SurfaceSamples, arrays: dict, path: Path, title: str, labels: list[str]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    values = []
    for name in ('old', 'new'):
        field = np.full(np.prod(surface.grid_shape), np.nan)
        information = arrays[f'{name}_lambda_min']
        valid = arrays['common_mask'] & (information > 0)
        field[surface.indices[valid]] = np.log10(information[valid])
        values.append(field.reshape(surface.grid_shape))
    visible = np.concatenate([field[np.isfinite(field)] for field in values])
    if not len(visible):
        return
    lo, hi = np.percentile(visible, (1, 99))
    fig = Figure(figsize=(7, 5), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for ax, name, field in zip(axes, labels, values, strict=True):
        im = ax.imshow(field, vmin=lo, vmax=hi, cmap='viridis')
        ax.set(title=name, xticks=[], yticks=[])
    fig.suptitle(title)
    fig.colorbar(im, ax=axes, label=r'$\log_{10}\lambda_{\min}(F)$')
    fig.savefig(path, dpi=170)


def _benchmark(path: Path | None, scenarios: dict) -> dict | None:
    if path is None:
        return None
    report = json.loads(path.read_text(encoding='utf-8'))
    scores = {name: float(report['common_regions'][f'{name}_r_squared']['mean']) for name in ('old', 'new')}
    preferred = 'old' if scores['old'] > scores['new'] else 'new' if scores['new'] > scores['old'] else 'tie'
    return dict(report=str(path.resolve()), common_region_r_squared=scores, preferred=preferred,
                same_order={name: result['preferred'] == preferred if result['preferred'] is not None else None
                            for name, result in scenarios.items()})


def compare(args) -> Path:
    manifest, states = read_acquisition(args.raw)
    layout = LedLayout(**manifest['layout'])
    config = args.config or Path(manifest['config'])
    output = create_run(args.output)
    if args.geometry is None:
        with TemporaryDirectory(prefix='optical-slope-geometry-') as directory:
            surface = load_surface(config, args.reference, Path(directory))
    else:
        surface = load_surface(config, args.reference, args.geometry)
    sampler = MaterialSampler(surface)
    power = _load_power(args.power, layout)
    responses = {}
    for name in ('old', 'new'):
        print(f'读取 {name} 的原始帧，计算功率响应和单帧噪声', flush=True)
        response = reduce_preset(args.raw, [row for row in states if row['preset'] == name], sampler, power=power)
        if not np.array_equal(response.pwm, manifest['presets'][name]['pwm_rgb']):
            raise ValueError('Captured PWM and preset manifest differ')
        responses[name] = response

    if args.lights is None:
        positions = [(f'nominal_{height:g}mm', nominal_light_positions(
            surface, layout, height_mm=height, **NOMINAL_MOUNT)) for height in args.heights]
    else:
        positions = [('measured_lights', _load_positions(args.lights, layout))]
    drift = marker_drift(args.raw, states, args.reference)
    scenarios = {}
    np.savez_compressed(output / 'geometry.npz', xyz_mm=surface.xyz_mm, normals=surface.normals,
                        tangent_frames=surface.tangent_frames, area_mm2=surface.areas_mm2, uv=surface.uv,
                        grid_shape=surface.grid_shape, indices=surface.indices)
    for name, response in responses.items():
        np.savez_compressed(output / f'{name}_response.npz', pwm=response.pwm, active_channels=response.active_channels,
                            power_derivative_blocks=response.derivatives, covariance=response.covariance,
                            photometric_valid=response.photometric_valid, baseline_rgb=response.baseline_rgb,
                            dark_rgb=response.dark_rgb, fractional_spans=response.fractional_spans)
    labels = [Path(manifest['presets'][name]['path']).stem.replace('_', ' ').capitalize()
              for name in ('old', 'new')]
    for name, lights in positions:
        result, arrays = _compare_scenario(surface, lights, responses, args.min_mu)
        scenarios[name] = result
        np.savez_compressed(output / f'{name}.npz', **arrays)
        if args.preview:
            _plot(surface, arrays, output / f'{name}.png', name, labels)

    write_json(output / 'report.json', dict(
        acquisition=str(args.raw.resolve()), reference=str(args.reference.resolve()), presets=manifest['presets'],
        marker_rms_px=drift, rgb_transfer_function=CAMERA_RGB_TRANSFER_FUNCTION,
        covariance='individual mixed RGB frames at the preset',
        light_positions=str(args.lights) if args.lights else 'nominal perimeter layout in current surface frame',
        power=str(args.power) if args.power else 'linear PWM proxy', minimum_mu=args.min_mu,
        direct_straight_point_light=True, scenarios=scenarios,
        nominal_mount=None if args.lights else dict(**NOMINAL_MOUNT, heights_mm=list(args.heights)),
        benchmark=_benchmark(args.rgb2normal_report, scenarios),
        response_repeatability={name: _repeatability(response, surface.areas_mm2) for name, response in responses.items()},
    ))
    for name, result in scenarios.items():
        brief = ', '.join(f"{label} {result[label]['common_domain']['information_p05']}"
                          for label in ('old', 'new'))
        print(f'{name} 共同比较域 P05 {brief}，排序 {result["preferred"]}', flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description='计算无压入微扰坡度 D 和 Fisher 信息评分')
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, help='读写可复用几何缓存，默认为临时缓存')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--lights', type=Path, help='相机坐标系灯位 NPZ')
    parser.add_argument('--power', type=Path, help='逐通道相对辐射功率 NPZ')
    parser.add_argument('--rgb2normal-report', type=Path, help='旧、新压球对照的 RGB2Normal JSON 报告')
    parser.add_argument('--heights', type=float, nargs='+', default=(NOMINAL_HEIGHT_MM,),
                        help=f'名义安装灯距，单位 mm，默认 {NOMINAL_HEIGHT_MM:g}')
    parser.add_argument('--min-mu', type=float, default=.02)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preview', action='store_true', help='同时导出各灯距的信息图')
    args = parser.parse_args()
    if not 0 < args.min_mu < 1 or not np.isfinite(args.heights).all() or min(args.heights) <= 0:
        parser.error('入射余弦下限须在 (0, 1)，名义灯距须为有限正数')
    try:
        result = compare(args)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'评分失败（{error}）\n')
    print(f'评分报告 {result / "report.json"}')


if __name__ == '__main__':
    main()
