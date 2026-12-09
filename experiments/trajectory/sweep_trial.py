"""One threshold/thickness trial scored through the production video evaluator."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .report import rigid_transform
from .runner import run


@dataclass
class Trial:
    ids: np.ndarray
    camera: np.ndarray
    truth: np.ndarray
    frames: list[dict]
    metrics: dict

    @property
    def fitted(self) -> np.ndarray:
        return np.isfinite(self.camera).all(axis=1)

    @property
    def paired(self) -> np.ndarray:
        return self.fitted & np.isfinite(self.truth).all(axis=1)

    def position_rmse(self, mask):
        try:
            rotation, shift = rigid_transform(self.camera[mask], self.truth[mask])
        except (ValueError, np.linalg.LinAlgError):
            return None
        delta = self.camera[mask] @ rotation.T + shift - self.truth[mask]
        rmse = float(np.mean(np.sum(delta**2, axis=1))**.5)
        return rmse if np.isfinite(rmse) else None


def run_trial(inputs, directory, **overrides) -> Trial:
    model = Path(inputs['model']) if inputs.get('model') else None
    reference = Path(inputs['reference_image']) if inputs.get('reference_image') else None
    grid = Path(inputs['material_grid_file']) if inputs.get('material_grid_file') else None
    metrics = run(Path(inputs['session_directory']), Path(inputs['config']), model, reference,
                  inputs['sphere_diameter_mm'], directory, material_grid_file=grid, **overrides)
    with (directory/'frames.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))

    def xyz(prefix):
        return np.array([[float(r[key]) if r[key] else np.nan for key in
                          (f'{prefix}_x_mm', f'{prefix}_y_mm', f'{prefix}_z_mm')] for r in rows])

    return Trial(np.array([int(r['frame_id']) for r in rows]), xyz('camera'), xyz('truth'), rows, metrics)
