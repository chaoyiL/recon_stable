"""Load the MLP8 local-slope calibration and predict slopes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from utils.normal_mlp import MLPCalibration, MODEL_KIND, predict_mlp


@dataclass(frozen=True)
class SlopePrediction:
    slopes: np.ndarray
    supported_mask: np.ndarray


def load_normal_model(path: str | Path) -> MLPCalibration:
    """Load a validated MLP8 artifact without loading pickled objects."""
    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        kind = str(data['model_kind']) if 'model_kind' in data else ''
    if kind != MODEL_KIND:
        raise ValueError(f'Unsupported normal model kind: {kind!r}; rerun optical-train with mlp8')
    model = MLPCalibration.load(path)
    if model.method != 'mlp8':
        raise ValueError(f'Unsupported normal model method: {model.method!r}; rerun optical-train with mlp8')
    return model


def predict_normal_model(
    colors: np.ndarray,
    model: MLPCalibration,
    valid_mask: np.ndarray | None = None,
    *,
    st: np.ndarray | None = None,
    curvature_per_mm: np.ndarray | None = None,
    curvature_valid_mask: np.ndarray | None = None,
) -> SlopePrediction:
    """Predict anchored local slopes from signed linear RGB residuals."""
    slopes, supported = predict_mlp(
        colors, model, valid_mask, st=st, curvature_per_mm=curvature_per_mm,
        curvature_valid_mask=curvature_valid_mask,
    )
    return SlopePrediction(slopes, supported)
