"""Load a paired background and inverse-slope calibration for linear RGB."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np

from optical_learning.background import BackgroundMLP, contact_offset_value, require_contact_offset
from utils.color_difference import residual_alignment
from utils.normal_mlp import MLPCalibration
from utils.normal_models import SlopePrediction, predict_normal_model


@dataclass(frozen=True)
class OpticalPair:
    background: BackgroundMLP
    lut: MLPCalibration
    contact_offset_mm: float
    background_sha256: str
    _background_is_bound: bool

    @classmethod
    def load(cls, directory: str | Path) -> 'OpticalPair':
        directory = Path(directory)
        lut = MLPCalibration.load(directory / 'normal_lut.npz')
        return cls.from_lut(directory, lut)

    @classmethod
    def from_lut(cls, directory: str | Path, lut: MLPCalibration) -> 'OpticalPair':
        """Bind an already loaded LUT to its background in the LUT directory."""
        directory = Path(directory)
        if lut.method != 'mlp8':
            raise ValueError(f'Unsupported normal model method: {lut.method!r}; only mlp8 is supported')
        residual_alignment(lut.metadata)
        if 'background_model' not in lut.metadata:
            raise ValueError('mlp8 calibration is missing background_model; rerun optical-train')
        background_path = directory / lut.metadata['background_model']
        offset = contact_offset_value(lut.metadata.get('contact_offset_mm'), 'Normal model contact_offset_mm')
        content = background_path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        background = BackgroundMLP.load(BytesIO(content))
        if background.chart_id != lut.metadata.get('coordinate_chart_id'):
            raise ValueError('Background and LUT use different material charts')
        if background.curvature_smoothing_half_width_mm != lut.metadata.get('background_curvature_smoothing_half_width_mm'):
            raise ValueError('Background and LUT declare different background curvature smoothing')
        bound = 'background_sha256' in lut.metadata
        if bound != (background.contact_offset_mm is not None):
            raise ValueError('Background and LUT have incomplete offset/hash binding; rerun optical-train')
        if bound:
            declared_digest = lut.metadata['background_sha256']
            if not isinstance(declared_digest, str) or declared_digest != digest:
                raise ValueError('Background file SHA-256 differs from the LUT binding')
            require_contact_offset(background.contact_offset_mm, offset, 'Background contact_offset_mm')
        return cls(background, lut, offset, digest, bound)

    def require_bound_background(self) -> 'OpticalPair':
        """Require a background file and offset explicitly bound by the LUT."""
        if not self._background_is_bound:
            raise ValueError('Legacy background lacks offset/hash binding; migrate or retrain before bundling')
        return self

    def _raw_residual(
        self, context: np.ndarray, observed_rgb: np.ndarray, valid_mask: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        features = np.asarray(context, np.float32)
        observed = np.asarray(observed_rgb, np.float32)
        if (features.ndim not in (2, 3) or features.shape[-1] != 5
                or observed.shape != (*features.shape[:-1], 3)):
            raise ValueError('Context and RGB must describe one matching material frame')
        valid = (np.isfinite(features).all(axis=-1) & np.isfinite(observed).all(axis=-1)
                 & np.all((features[..., :2] >= 0) & (features[..., :2] <= 1), axis=-1))
        if valid_mask is not None:
            requested = np.asarray(valid_mask, bool)
            if requested.shape != valid.shape:
                raise ValueError('valid_mask shape mismatch')
            valid &= requested
        raw = np.zeros_like(observed)
        if valid.any():
            raw[valid] = observed[valid] - self.background.predict(
                features[valid],
                curvature_smoothing_half_width_mm=self.lut.metadata['background_curvature_smoothing_half_width_mm'],
            )
        return raw, valid

    def residual(
        self, context: np.ndarray, observed_rgb: np.ndarray, valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return signed raw linear RGB residuals (observed - background) on valid points.

        Context is N×5 or rows×columns×5, observed RGB has matching leading
        dimensions, and valid_mask optionally restricts the evaluated points.
        Invalid points are zeroed.
        """
        return self._raw_residual(context, observed_rgb, valid_mask)[0]

    def lookup(self, context: np.ndarray, observed_rgb: np.ndarray, curvature_per_mm: np.ndarray | None = None,
               curvature_valid_mask: np.ndarray | None = None, valid_mask: np.ndarray | None = None) -> SlopePrediction:
        """Map one frame of linear RGB to local p/q using raw observed-minus-background residuals."""
        colors, valid = self._raw_residual(context, observed_rgb, valid_mask)
        return predict_normal_model(
            colors, self.lut, valid,
            st=context[..., :2], curvature_per_mm=curvature_per_mm, curvature_valid_mask=curvature_valid_mask,
        )
