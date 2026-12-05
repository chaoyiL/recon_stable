"""Reduce raw no-contact probe frames to material-grid RGB derivatives and noise."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from utils.color_difference import bgr8_to_linear_rgb

from .slope_geometry import SurfaceSamples
from .slope_information import power_response, single_frame_covariance


@dataclass(frozen=True)
class ProbeResponse:
    """One preset, with G in (repeat, point, channel, RGB) order."""

    pwm: np.ndarray
    active_channels: np.ndarray
    derivatives: np.ndarray
    covariance: np.ndarray
    photometric_valid: np.ndarray
    baseline_rgb: np.ndarray
    dark_rgb: np.ndarray
    fractional_spans: np.ndarray
    frames_per_state: int


class MaterialSampler:
    """Bilinear BT.709 RGB observations at a fixed set of subpixel UVs."""

    def __init__(self, surface: SurfaceSamples):
        self.image_shape = surface.image_shape
        h, w = surface.image_shape
        uv = surface.uv
        if np.any((uv < 0) | (uv >= (w - 1, h - 1))):
            raise ValueError('Material samples extend beyond the image')
        i, j = np.floor(uv).astype(int).T
        dx, dy = (uv - np.column_stack((i, j))).T
        self.x = np.column_stack((i, i + 1, i, i + 1))
        self.y = np.column_stack((j, j, j + 1, j + 1))
        self.weights = np.column_stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy))
        gray = np.repeat(np.arange(256, dtype=np.uint8)[:, None, None], 3, axis=2)
        self.linear = bgr8_to_linear_rgb(gray)[:, 0, 0]

    def read(self, directory: Path, row: dict) -> tuple[np.ndarray, np.ndarray]:
        file = (directory / row['file']).resolve()
        if not file.is_relative_to(directory.resolve()):
            raise ValueError('Probe frame path is outside the acquisition directory')
        frames = np.load(file, mmap_mode='r', allow_pickle=False)
        if frames.ndim != 4 or frames.shape[1:] != (*self.image_shape, 3) or frames.dtype != np.uint8:
            raise ValueError(f'{file}: expected BGR8 frame stack at the reference resolution')
        if not len(frames):
            raise ValueError(f'{file}: empty acquisition state')
        pixels = frames[:, self.y, self.x, ::-1]
        valid = (pixels < 255).all(axis=(0, 2, 3))
        sampled = np.einsum('knqc,nq->knc', self.linear[pixels], self.weights, optimize=True)
        return sampled, valid


def _level(power: np.ndarray | None, channel: int, pwm: int) -> float:
    return float(pwm if power is None else power[channel, pwm])


def _block_response(
    directory: Path, states: dict[str, dict], channel: int, pwm: np.ndarray,
    sampler: MaterialSampler, power: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    names = ('baseline_before', 'plus', 'minus', 'baseline_after')
    samples = [sampler.read(directory, states[name]) for name in names]
    means = [frames.mean(axis=0) for frames, _ in samples]
    valid = np.logical_and.reduce([mask for _, mask in samples])
    origin = states[names[0]]['frame_times_monotonic_ns'][0]
    stamps = np.array([np.mean(np.asarray(states[name]['frame_times_monotonic_ns']) - origin) for name in names])
    if not (stamps[0] < min(stamps[1:3]) < max(stamps[1:3]) < stamps[3]):
        raise ValueError('Probe timestamps must bracket both perturbation states')
    fractions = (stamps[1:3] - stamps[0]) / (stamps[-1] - stamps[0])
    plus, minus = [mean - ((1 - frac) * means[0] + frac * means[3])
                   for mean, frac in zip(means[1:3], fractions, strict=True)]
    base_power = _level(power, channel, int(pwm.flat[channel]))
    plus_pwm, minus_pwm = (int(np.asarray(states[name]['pwm_rgb']).flat[channel]) for name in names[1:3])
    if base_power <= 0:
        raise ValueError(f'Active probe channel {channel} needs positive baseline power')
    relative_plus = _level(power, channel, plus_pwm) / base_power - 1
    relative_minus = _level(power, channel, minus_pwm) / base_power - 1
    if not relative_minus < 0 < relative_plus:
        raise ValueError(f'Probe channel {channel} needs power levels on both sides of baseline')
    response = power_response(plus[:, None], minus[:, None], [relative_plus], [relative_minus])[:, 0]
    return response, valid, relative_plus - relative_minus, min(len(frames) for frames, _ in samples)


def reduce_preset(
    directory: Path, rows: list[dict], sampler: MaterialSampler, *, power: np.ndarray | None = None,
) -> ProbeResponse:
    """Estimate blockwise PWM or calibrated power response, and single-frame RGB noise."""
    noise, = [row for row in rows if row['kind'] == 'noise']
    dark, = [row for row in rows if row['kind'] == 'dark']
    pwm = np.asarray(noise['pwm_rgb'], dtype=int)
    channels = np.flatnonzero(pwm)
    baseline, valid = sampler.read(directory, noise)
    dark_rgb = sampler.read(directory, dark)[0].mean(axis=0)

    blocks = defaultdict(dict)
    for row in rows:
        if row['kind'] == 'probe':
            channel = row['channel']
            index = 3 * channel['led'] + channel['rgb_index']
            states = blocks[row['repeat'], index]
            name = row['state']
            if name in states:
                raise ValueError(f'Duplicate probe state {index}, {row["repeat"]}, {name}')
            states[name] = row
    repeats = sorted({key[0] for key in blocks})
    if not repeats or blocks.keys() != {(repeat, int(channel)) for repeat in repeats for channel in channels}:
        raise ValueError('Probe archive does not cover every active channel in every repeat')

    derivatives = np.empty((len(repeats), baseline.shape[1], len(channels), 3), dtype=np.float32)
    spans = np.empty((len(repeats), len(channels)))
    frames_per_state = []
    for r, repeat in enumerate(repeats):
        for index, channel in enumerate(channels):
            response, mask, span, count = _block_response(directory, blocks[repeat, channel], channel,
                                                          pwm, sampler, power)
            derivatives[r, :, index] = response
            valid &= mask
            spans[r, index] = span
            frames_per_state.append(count)

    return ProbeResponse(pwm, channels, derivatives, single_frame_covariance(baseline), valid,
                         baseline.mean(axis=0), dark_rgb, spans, min(frames_per_state))
