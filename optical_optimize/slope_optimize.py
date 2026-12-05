"""Propose an equal-PWM-budget candidate from measured slope probe responses."""

import argparse
import json
from pathlib import Path

import numpy as np

from hardware.led_protocol import LedLayout

from .__main__ import create_run, load_preset, save_preset, write_json
from .slope_information import _weighted_percentile


def _whitened_components(surface: dict, response: dict, scenario: dict, minimum_mu: float) -> tuple:
    selected = scenario['common_mask']
    indices = response['active_channels'] // 3
    points, normals = surface['xyz_mm'][selected], surface['normals'][selected]
    frame = surface['tangent_frames'][selected]
    direction = scenario['light_xyz_mm'][indices][None] - points[:, None]
    distance = np.linalg.norm(direction, axis=-1)
    cosine = -np.einsum('nlc,nc->nl', direction, normals) / distance
    tangent = np.einsum('nlc,nca->nla', direction, frame)
    factor = np.divide(tangent, (distance * cosine)[..., None], out=np.zeros_like(tangent),
                       where=(cosine > minimum_mu)[..., None])
    covariance = response['covariance'][selected]
    whitening = np.linalg.inv(np.linalg.cholesky(covariance))
    shades = response['power_derivative_blocks'][:, selected]
    shades = np.concatenate((shades, shades.mean(axis=0, keepdims=True)))
    whitened = np.einsum('ncd,bnld->bnlc', whitening, shades, optimize=True)
    components = np.einsum('bnlc,nla->bncal', whitened, factor, optimize=True).astype(np.float32)
    return components, surface['area_mm2'][selected]


def _tail_scores(components: np.ndarray, area: np.ndarray, scales: np.ndarray) -> np.ndarray:
    rounds, points, _, _, channels = components.shape
    entries = components.reshape(-1, channels)
    slopes = (scales @ entries.T).reshape(len(scales), rounds, points, 3, 2)
    first, second = slopes[..., 0], slopes[..., 1]
    a = np.sum(first ** 2, axis=-1)
    b = np.sum(first * second, axis=-1)
    d = np.sum(second ** 2, axis=-1)
    smallest = 0.5 * (a + d - np.hypot(a - d, 2 * b))
    sorted_indices = np.argsort(smallest, axis=-1)
    weight = np.cumsum(area[sorted_indices], axis=-1)
    percentile_index = np.argmax(weight >= 0.05 * area.sum(), axis=-1)
    original_index = np.take_along_axis(sorted_indices, percentile_index[..., None], axis=-1)
    return np.take_along_axis(smallest, original_index, axis=-1)[..., 0]


def _candidates(rng: np.random.Generator, best: np.ndarray, lower: np.ndarray,
                upper: np.ndarray, count: int) -> np.ndarray:
    proposals = np.tile(best, (count + 1, 1))
    for proposal in proposals[1:]:
        for _ in range(int(rng.integers(1, 5))):
            donors = np.flatnonzero(proposal > lower)
            if len(donors) == 0:
                break
            source = rng.choice(donors)
            recipients = np.flatnonzero((proposal < upper) & (np.arange(len(proposal)) != source))
            if len(recipients) == 0:
                continue
            target = rng.choice(recipients)
            limit = min(proposal[source] - lower[source], upper[target] - proposal[target], 8)
            amount = int(rng.integers(1, limit + 1))
            proposal[source] -= amount
            proposal[target] += amount
    return proposals


def _read_report(path: Path) -> dict:
    return json.loads((path / 'report.json').read_text(encoding='utf-8'))


def _benchmark_preference(report: dict) -> str:
    benchmark = report.get('benchmark')
    if not benchmark or not benchmark['same_order'] or not all(benchmark['same_order'].values()):
        raise ValueError('Optimization requires agreement with the RGB2Normal ranking')
    name = benchmark['preferred']
    if name not in ('old', 'new'):
        raise ValueError('The benchmark must prefer one preset')
    return name


def _objective_scenarios(report: dict) -> tuple[str, ...]:
    scenarios = report['scenarios']
    if scenarios.keys() == {'nominal_2mm', 'nominal_5mm', 'nominal_7mm'}:
        # The original sensitivity study used 2 mm for diagnostics only.
        return 'nominal_5mm', 'nominal_7mm'
    return tuple(scenarios)


def _save_selection(verification: dict, output: Path, preset: dict, **report) -> Path:
    acquisition = json.loads((Path(verification['acquisition']) / 'manifest.json').read_text(encoding='utf-8'))
    layout = LedLayout(**acquisition['layout'])
    pwm = load_preset(Path(preset['path']), layout)
    if not np.array_equal(pwm, preset['pwm_rgb']):
        raise ValueError('The selected preset differs from its recorded capture')
    output = create_run(output)
    save_preset(output / 'selected_preset.json', layout, pwm)
    write_json(output / 'selection.json', dict(source_preset=preset['path'], **report))
    print(f'同域实拍评分选取 {report["choice"]}，预设 {output / "selected_preset.json"}', flush=True)
    return output


def _stable_geometry(report: dict) -> bool:
    drift = report['marker_rms_px'].values()
    return bool(drift) and all(isinstance(value, (int, float)) and 0 <= value <= 2 for value in drift)


def _block_median(preset_score: dict) -> float | None:
    blocks = np.asarray(preset_score['block_information_p05'], dtype=float)
    return float(np.median(blocks)) if blocks.size and np.isfinite(blocks).all() else None


def propose(scores: Path, output: Path, *, rounds: int, candidates: int,
            incumbent_scores: Path | None = None) -> Path:
    initial = _read_report(scores)
    name = _benchmark_preference(initial)
    source = scores if incumbent_scores is None else incumbent_scores
    metadata = initial if incumbent_scores is None else _read_report(source)
    if incumbent_scores is not None:
        name = 'new'
        if metadata['scenarios'].keys() != initial['scenarios'].keys():
            raise ValueError('Incumbent and benchmark reports need the same light scenarios')
    acquisition = json.loads((Path(metadata['acquisition']) / 'manifest.json').read_text(encoding='utf-8'))
    if metadata['power'] != 'linear PWM proxy':
        raise ValueError('Candidate scaling is defined for the linear PWM proxy')
    with np.load(source / 'geometry.npz', allow_pickle=False) as data:
        surface = dict(data)
    with np.load(source / f'{name}_response.npz', allow_pickle=False) as data:
        response = dict(data)
    models = {}
    for scenario in _objective_scenarios(metadata):
        with np.load(source / f'{scenario}.npz', allow_pickle=False) as data:
            models[scenario] = _whitened_components(surface, response, dict(data), metadata['minimum_mu'])

    active = response['active_channels']
    base = response['pwm'].ravel()[active]
    delta = np.maximum(1, np.floor(base * 0.25).astype(int))
    lower, upper = np.maximum(base - delta, 1), np.minimum(base + delta, 112)
    if len(base) < 2 or np.any(upper < base):
        raise ValueError('The reference preset must have at least two active channels, each at most 112 PWM')
    reference_scores = {key: _tail_scores(kernel, area, np.ones((1, len(base)), np.float32))[0]
                        for key, (kernel, area) in models.items()}
    if any(np.any(value <= 0) for value in reference_scores.values()):
        raise ValueError('The local PWM model must score positively on every included block')

    rng = np.random.default_rng(42)
    best = base.copy()
    history = []
    for index in range(rounds):
        trial = _candidates(rng, best, lower, upper, candidates)
        scales = (trial / base).astype(np.float32)
        raw = {key: _tail_scores(kernel, area, scales) for key, (kernel, area) in models.items()}
        relative = np.concatenate([value / reference_scores[key] for key, value in raw.items()], axis=1)
        worst = np.min(relative, axis=1)
        winner = int(np.argmax(worst))
        best = trial[winner].copy()
        history.append(float(worst[winner]))
        print(f'候选搜索 {index + 1}/{rounds}，最小预测增益 {worst[winner] - 1:+.1%}', flush=True)

    if np.array_equal(best, base):
        raise ValueError('The measured PWM linearization produced no improving candidate')
    layout = LedLayout(**acquisition['layout'])
    pwm = response['pwm'].copy()
    pwm.flat[active] = best
    assert pwm.sum() == response['pwm'].sum()
    output = create_run(output)
    save_preset(output / 'candidate_preset.json', layout, pwm)
    write_json(output / 'proposal.json', dict(
        benchmark_score_report=str((scores / 'report.json').resolve()),
        reference_score_report=str((source / 'report.json').resolve()), reference_preset=name,
        model='local PWM response scaling with fixed measured covariance', pwm_budget=int(pwm.sum()),
        pwm_cap=112, maximum_relative_change=0.25, minimum_integer_change_budget=1,
        candidate_pwm=pwm.tolist(), reductions_and_increases=int(np.count_nonzero(best - base)),
        worst_block_ratios=history, rounds=rounds, candidates_per_round=candidates, seed=42,
        baseline={key: value.tolist() for key, value in reference_scores.items()},
        predicted={key: value[winner].tolist() for key, value in raw.items()},
    ))
    return output


def select_verified(initial: Path, verification: Path, output: Path) -> Path:
    """Select among the three measured presets on the declared P05 objective."""
    primary = _read_report(initial)
    measured = _read_report(verification)
    with np.load(initial / 'geometry.npz', allow_pickle=False) as a, np.load(
        verification / 'geometry.npz', allow_pickle=False
    ) as b:
        for key in ('xyz_mm', 'uv', 'indices', 'area_mm2'):
            if not np.array_equal(a[key], b[key]):
                raise ValueError('Both acquisitions need the same frozen material geometry')
        area = a['area_mm2']
    if not np.array_equal(primary['presets']['old']['pwm_rgb'], measured['presets']['old']['pwm_rgb']):
        raise ValueError('Verification must replay the winning reference preset')

    ranking = {}
    for key in _objective_scenarios(measured):
        nominal = measured['scenarios'][key]
        with np.load(initial / f'{key}.npz', allow_pickle=False) as a, np.load(
            verification / f'{key}.npz', allow_pickle=False
        ) as b:
            common = a['new_valid'] & b['common_mask']
            if not common.any():
                raise ValueError('Initial and verification captures have no common scored material area')
            current = _weighted_percentile(a['new_lambda_min'][common], area[common], .05)
            old = _weighted_percentile(b['old_lambda_min'][common], area[common], .05)
            candidate = _weighted_percentile(b['new_lambda_min'][common], area[common], .05)
        old_median, candidate_median = (_block_median(nominal[name]) for name in ('old', 'new'))
        both_medians = old_median is not None and candidate_median is not None
        ranking[key] = dict(default_p05=old, candidate_p05=candidate,
                            default_block_median_p05=old_median, candidate_block_median_p05=candidate_median,
                            verified_over_default=both_medians and candidate > old and candidate_median > old_median,
                            current_from_initial_p05=current,
                            comparison_coverage=float(area[common].sum() / area.sum()),
                            default_over_current=old > current, candidate_over_current=candidate > current)

    stable_geometry = _stable_geometry(measured)
    if stable_geometry and all(row['verified_over_default'] and row['candidate_over_current'] for row in ranking.values()):
        choice = 'candidate'
        preset = measured['presets']['new']
    elif stable_geometry and all(row['default_over_current'] for row in ranking.values()):
        choice = 'default'
        preset = measured['presets']['old']
    else:
        choice = 'current'
        preset = primary['presets']['new']

    return _save_selection(measured, output, preset,
        initial_report=str((initial / 'report.json').resolve()),
        verification_report=str((verification / 'report.json').resolve()),
        choice=choice, verified_marker_geometry=stable_geometry,
        rankings=ranking,
    )


def select_incumbent(initial: Path, incumbent_scores: Path, verification: Path, output: Path) -> Path:
    """Adopt a candidate only when the repeat capture beats the incumbent."""
    benchmark = _read_report(initial)
    _benchmark_preference(benchmark)
    incumbent = _read_report(incumbent_scores)
    measured = _read_report(verification)
    baseline = measured['presets']['old']
    if not np.array_equal(baseline['pwm_rgb'], incumbent['presets']['new']['pwm_rgb']):
        raise ValueError('Verification must replay the measured incumbent preset')
    if not measured['scenarios'].keys() == incumbent['scenarios'].keys() == benchmark['scenarios'].keys():
        raise ValueError('Verification, incumbent and benchmark need the same light scenarios')

    rankings = {}
    for key in _objective_scenarios(measured):
        scenario = measured['scenarios'][key]
        old, new = (scenario[name]['common_domain'] for name in ('old', 'new'))
        old_median, new_median = (_block_median(scenario[name]) for name in ('old', 'new'))
        old_p05, new_p05 = old['information_p05'], new['information_p05']
        valid = all(value is not None and np.isfinite(value) for value in (old_p05, new_p05, old_median, new_median))
        rankings[key] = dict(incumbent_p05=old_p05, candidate_p05=new_p05,
                             common_area_fraction=old['scored_area_fraction'],
                             incumbent_block_median_p05=old_median, candidate_block_median_p05=new_median,
                             verified_gain=valid and new_p05 > old_p05 and new_median > old_median)

    stable_geometry = _stable_geometry(measured)
    adopt_candidate = stable_geometry and all(row['verified_gain'] for row in rankings.values())
    choice = 'candidate' if adopt_candidate else 'incumbent'
    preset = measured['presets']['new'] if adopt_candidate else baseline
    return _save_selection(measured, output, preset,
        benchmark_score_report=str((initial / 'report.json').resolve()),
        incumbent_score_report=str((incumbent_scores / 'report.json').resolve()),
        verification_report=str((verification / 'report.json').resolve()),
        choice=choice, verified_marker_geometry=stable_geometry, rankings=rankings,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='根据无压入评分提出等 PWM 总量候选')
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verification', type=Path, help='同域实拍复核评分目录，传入时选择已实测预设')
    parser.add_argument('--incumbent-scores', type=Path, help='从该实拍评分目录的 new 预设继续优化')
    parser.add_argument('--rounds', type=int, default=14)
    parser.add_argument('--candidates', type=int, default=48)
    args = parser.parse_args()
    if min(args.rounds, args.candidates) < 1:
        parser.error('搜索轮数和候选数须为正整数')
    try:
        if args.verification is not None:
            if args.incumbent_scores is None:
                select_verified(args.scores, args.verification, args.output)
            else:
                select_incumbent(args.scores, args.incumbent_scores, args.verification, args.output)
            return
        output = propose(args.scores, args.output, rounds=args.rounds, candidates=args.candidates,
                         incumbent_scores=args.incumbent_scores)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'候选计算失败（{error}）\n')
    print(f'待实拍复核的预设 {output / "candidate_preset.json"}')


if __name__ == '__main__':
    main()
