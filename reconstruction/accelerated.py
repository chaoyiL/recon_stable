"""Reusable GPU session for marker-based optical reconstruction."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import jax
import jax.numpy as jnp
import numpy as np

from optical_learning.background import BackgroundMLP, encode_inputs
from optical_learning.model import OpticalPair
from reconstruction.local_recon import LocalReconstructionResult
from reconstruction.pipeline import (
    DEFAULT_CONFIG_PATH, _ImageReconstructionInputs, _aspect_matched_shape, _fit_current_frame,
    _fit_current_observations, _fit_frame, _match_current_markers, _resolve_image_inputs,
    load_sampling_grid,
)
from reconstruction.get_surface import build_reconstruction_provider
from reconstruction.surface_reconstruction.markers import (
    MarkerFrameCache, build_marker_image_mask_from_cache, find_tracking_region, marker_reference_sizes,
    prepare_marker_channel,
)
from utils.color_difference import require_camera_rgb_transfer, residual_alignment, signed_color_difference_jax
from utils.color_protection import resolve_zero_color_radii
from utils.cuda_lsmr import cuda_lsmr_available
from utils.image_io import (
    bgr8_to_linear_rgb_for_tracking, load_linear_image, load_linear_image_for_tracking, validate_linear_rgb,
)
from utils.jax_device import enable_x64, require_gpu_device
from utils.jax_local_reconstruction import prepare_local_geometry_jax, solve_local_surface_jax
from utils.jax_optical_reconstruction import (
    background_residual_jax, curvature_components_jax, normal_model_parameters, slope_evidence_jax,
    smooth_surface_curvature_jax,
)
from utils.jax_surface_reconstruction import (
    MaterialBasis, prepare_material_basis, sample_material_frame_jax, surface_grid_curve_lengths_jax,
)
from utils.reconstruction_interface import load_material_coordinate_specs
from utils.surface_curvature import SurfaceCurvature
from utils.surface_projection import CameraModel

# The offline LSMR tolerance validated on the production grid against SciPy.
_FLOAT32_SOLVER_TOLERANCE = 1e-6


@dataclass(frozen=True)
class _PreparedGrid:
    basis: MaterialBasis
    native: jax.Array
    st: np.ndarray
    device_st: jax.Array
    encoded_st: jax.Array | None
    reference_colors: tuple[jax.Array, jax.Array, jax.Array] | None
    extrapolated: np.ndarray
    chart_id: str


def _material_xyz(xyz):
    # Preserve the float32 storage boundary of MaterialCoordinateMap through XLA fusion.
    return jax.lax.optimization_barrier(xyz.astype(jnp.float32)).astype(jnp.float64)


class GPUReconstructionSession:
    """Reconstruct independent frames using one fixed reference and model pair."""

    @classmethod
    def from_files(
        cls, image_path: str | Path, config_path: str | Path = DEFAULT_CONFIG_PATH, *,
        reference_image: str | None = None, material_grid_file: str | None = None,
        calibration_file: str | None = None, experimental_contact_offset_mm: float | None = None,
        lsmr_backend: str = 'auto',
    ) -> 'GPUReconstructionSession':
        """Create a session with the same model selection as the single-image CLI."""
        inputs = _resolve_image_inputs(image_path, config_path, reference_image=reference_image,
                                       material_grid_file=material_grid_file, calibration_file=calibration_file,
                                       experimental_contact_offset_mm=experimental_contact_offset_mm)
        return cls(inputs, lsmr_backend=lsmr_backend)

    def __init__(self, inputs: _ImageReconstructionInputs, *, device=None, linear_solver: str | None = None,
                 solver_dtype: str | None = None, lsmr_backend: str = 'auto'):
        if device is not None and device.platform != 'gpu':
            raise ValueError('重建设备必须是 JAX GPU')
        if device is None:
            device = require_gpu_device()
        self.device = device
        self.inputs = inputs
        self._frame_lock = Lock()
        self._closed = False
        calibration = inputs.calibration
        require_camera_rgb_transfer(calibration.metadata, 'Normal model')
        self.residual_alignment = residual_alignment(calibration.metadata)
        self.background: BackgroundMLP | None = None
        if 'background_model' in calibration.metadata:
            self.background = OpticalPair.from_lut(inputs.settings.calibration_file.parent, calibration).background
            if self.background.curvature_smoothing_half_width_mm != inputs.curvature_smoothing_half_width_mm:
                raise ValueError('Reconstruction curvature smoothing differs from the Background calibration')

        reference = load_linear_image(inputs.reference_path)
        self.marker_session = build_reconstruction_provider(inputs.config_path).session
        reference_cache = MarkerFrameCache.from_linear_rgb(reference)
        self.reference_fit = _fit_frame(self.marker_session, reference, '参考图', frame_cache=reference_cache)
        self.reference_tracker = self.marker_session.tracker
        self.camera = CameraModel(self.marker_session.camera, self.marker_session.distortion, reference.shape[:2])
        self.marker_sizes = marker_reference_sizes(reference, self.reference_fit['tracking']['pixels'],
                                                   frame_cache=reference_cache)
        observation = load_material_coordinate_specs(inputs.config_path).observation
        self.pilot_shape = (observation.rows, observation.columns)
        self.grids: dict[tuple[int, int], _PreparedGrid] = {}
        self.linear_solver = inputs.settings.linear_solver if linear_solver is None else linear_solver
        if solver_dtype is None:
            tolerance = min(inputs.settings.lsmr_atol, inputs.settings.lsmr_btol)
            solver_dtype = 'float32' if tolerance >= _FLOAT32_SOLVER_TOLERANCE else 'float64'
        self.solver_dtype = solver_dtype
        self.geometry_dtype = 'float32' if self.background is not None and solver_dtype == 'float32' else None
        if lsmr_backend not in ('auto', 'jax', 'cuda'):
            raise ValueError(f'Unsupported LSMR backend: {lsmr_backend}')
        use_cuda = lsmr_backend != 'jax' and self.linear_solver == 'lsmr' and solver_dtype == 'float32'
        self.lsmr_backend = 'cuda' if use_cuda and cuda_lsmr_available(device) else 'jax'
        if lsmr_backend == 'cuda' and self.lsmr_backend != 'cuda':
            raise ValueError('原生 CUDA 求解需要兼容设备上的 float32 LSMR 和已构建的扩展')
        # Two independent channels can prepare marker evidence for the same frame.
        self._marker_workers = (ThreadPoolExecutor(max_workers=2, thread_name_prefix='recon-marker')
                                if self.background is not None else None)
        self.radii = resolve_zero_color_radii(
            inputs.settings.zero_color_inner_radius, inputs.settings.zero_color_outer_radius,
            inputs.settings.zero_color_negative_inner_radius, inputs.settings.zero_color_negative_outer_radius)

        self._width_height = jax.jit(self._sample_width_height)
        self._sample = jax.jit(sample_material_frame_jax)
        self._solve = jax.jit(self._reconstruct_grid, static_argnames=('return_residual',))
        template = self.marker_session.xy
        self.bounds = (template.min(axis=0), template.max(axis=0))
        with enable_x64():
            self.device_bounds = self._put(self.bounds)
            self.device_camera = self._put((self.camera.matrix, self.camera.distortion.ravel()))
            self.offset = self._put(inputs.contact_offset_mm)
            self.normal_method, normal_parameters = normal_model_parameters(calibration)
            self.normal_parameters = self._put(normal_parameters)
            self.background_parameters = None
            self.reference_inputs = None
            if self.background is not None:
                background = self.background
                self.background_parameters = self._put((background.layers, background.curvature_mean,
                                                         background.curvature_scale))
            else:
                reference_fit = self.reference_fit
                marker_mask = self._marker_mask(reference_fit, reference_cache)
                self.reference_inputs = self._put((reference_fit['coefficients'], reference_fit['inner_region'].mask,
                                                   reference, marker_mask))
            self._grid(self.pilot_shape)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        """Release the session's marker workers after its current frame."""
        with self._frame_lock:
            self._closed = True
            if self._marker_workers is not None:
                self._marker_workers.shutdown()

    def _put(self, arrays):
        return jax.device_put(arrays, self.device)

    def _marker_mask(self, fit, frame_cache):
        tracking = fit['tracking']
        return build_marker_image_mask_from_cache(
            frame_cache, tracking['pixels'], fit.get('marker_fit_valid', tracking['valid']),
            self.marker_sizes, fallback_pixels=fit.get('projected_marker_pixels'))

    def _grid(self, shape):
        if shape not in self.grids:
            source = load_sampling_grid(
                self.inputs.grid_path, self.inputs.calibration, self.camera, shape,
                template_xy_mm=self.marker_session.xy, contact_offset_mm=self.inputs.calibration_offset_mm)
            basis = self._put(prepare_material_basis(source.parameters, self.marker_session.xy))
            native, st = self._put((source.parameters, source.st))
            lower, upper = self.bounds
            extrapolated = np.any((source.parameters < lower) | (source.parameters > upper), axis=-1)
            encoded = None
            reference_colors = None
            if self.background_parameters is not None:
                features = np.concatenate((source.st, np.zeros((*shape, 3), np.float32)), axis=-1)
                encoded = self._put(encode_inputs(features, np.zeros(3, np.float32), np.ones(3, np.float32))[..., :-3])
            else:
                coefficients, surface_mask, image, marker_mask = self.reference_inputs
                _, _, valid, rgb, photo, normals_valid = self._sample(
                    coefficients, basis, self.offset, *self.device_camera, surface_mask, image, marker_mask)
                reference_colors = (rgb, valid & photo, jnp.all(normals_valid))
            self.grids[shape] = _PreparedGrid(basis, native, source.st, st, encoded, reference_colors,
                                              extrapolated, source.chart_id)
        return self.grids[shape]

    @staticmethod
    def _sample_width_height(coefficients, basis, offset, camera, mask, image):
        xyz, _, valid, _, _, normals_valid = sample_material_frame_jax(
            coefficients, basis, offset, *camera, mask, image, mask)
        lengths = surface_grid_curve_lengths_jax(_material_xyz(xyz), valid)
        return lengths, (offset == 0) | jnp.all(normals_valid)

    def _reconstruct_grid(self, coefficients, basis, offset, camera, mask, image, marker_mask,
                          native, st, encoded_st, bounds, normal_parameters, background_parameters,
                          reference_colors, *, return_residual=False):
        xyz, _, valid, rgb, photo, normals_valid = sample_material_frame_jax(
            coefficients, basis, offset, *camera, mask, image, marker_mask)
        tangents_valid = jnp.all(normals_valid)
        xyz = _material_xyz(xyz)
        geometry = prepare_local_geometry_jax(xyz, valid, geometry_dtype=self.geometry_dtype)
        raw_curvature = curvature_components_jax(geometry)
        support = geometry['valid']
        smoothing_xyz = xyz if self.geometry_dtype is None else xyz.astype(self.geometry_dtype)
        curvature = smooth_surface_curvature_jax(
            raw_curvature, support, smoothing_xyz, valid, native, bounds,
            self.inputs.curvature_smoothing_half_width_mm)
        if background_parameters is None:
            reference_rgb, reference_photo, reference_normals_valid = reference_colors
            tangents_valid &= reference_normals_valid
            photo = photo & reference_photo
            residual = signed_color_difference_jax(rgb, reference_rgb, photo)
        else:
            photo = photo & support & jnp.isfinite(curvature).all(axis=-1)
            residual = background_residual_jax(rgb, encoded_st, curvature, background_parameters)
            residual = jnp.where(photo[..., None], residual, 0)
        slopes, confidence, model_valid, prior, equations, photo = slope_evidence_jax(
            residual, valid & photo, st, raw_curvature, support, self.normal_method, normal_parameters, self.radii)
        settings = self.inputs.settings
        output = solve_local_surface_jax(
            xyz, valid, geometry, slopes, equations, jnp.zeros_like(valid),
            displacement_zero_lambda_per_mm2=0., screened_poisson_lambda_per_mm2=settings.screened_poisson_lambda_per_mm2,
            lsmr_atol=settings.lsmr_atol, lsmr_btol=settings.lsmr_btol,
            lsmr_max_iterations=settings.lsmr_max_iterations, linear_solver=self.linear_solver,
            solver_dtype=self.solver_dtype, geometry_dtype=self.geometry_dtype, lsmr_backend=self.lsmr_backend,
            cuda_device=self.device if self.lsmr_backend == 'cuda' else None)
        output.update(confidence=confidence, model_valid_mask=model_valid, prior_valid_mask=prior,
                      equation_valid_mask=equations, photometric_valid_mask=photo)
        return output, curvature, support, (offset == 0) | tangents_valid, residual if return_residual else None

    def reconstruct(self, image_path: str | Path) -> LocalReconstructionResult:
        """Read one image and return synchronized, host-resident results."""
        image, tracking_bgr = load_linear_image_for_tracking(image_path)
        return self._run_frame(image, tracking_bgr)

    def reconstruct_with_residual(self, image_path: str | Path) -> tuple[LocalReconstructionResult, np.ndarray]:
        """Return the reconstruction and its H×W×3 signed linear RGB residual grid."""
        image, tracking_bgr = load_linear_image_for_tracking(image_path)
        return self._run_frame(image, tracking_bgr, return_residual=True)

    def reconstruct_frame(self, image: np.ndarray) -> LocalReconstructionResult:
        """Reconstruct an in-memory H×W×3 linear RGB frame."""
        return self._run_frame(validate_linear_rgb(image), None)

    def reconstruct_bgr(self, image: np.ndarray) -> LocalReconstructionResult:
        """Reconstruct an independent H×W×3 uint8 BGR frame from a camera buffer."""
        return self._run_frame(bgr8_to_linear_rgb_for_tracking(image), image)

    def _run_frame(self, image, tracking_bgr, *, return_residual=False):
        if image.shape[:2] != self.camera.image_shape:
            raise ValueError(f'Calibration is for {self.camera.image_shape[::-1]}; input is {image.shape[1::-1]}')
        with self._frame_lock, enable_x64(), jax.default_matmul_precision('highest'):
            if self._closed:
                raise RuntimeError('GPU 重建会话已关闭')
            return self._reconstruct(image, tracking_bgr, return_residual=return_residual)

    def _fit_paired_frame(self, frame_cache):
        workers = self._marker_workers
        strongest = frame_cache.strongest_channel
        grayscale_work = workers.submit(prepare_marker_channel, frame_cache.gray, full_frame=True)
        strongest_work = workers.submit(prepare_marker_channel, strongest)
        session = self.marker_session
        try:
            _, region = find_tracking_region(frame_cache.tracking_bgr, frame_cache=frame_cache)
            frame_cache.merge_preprocessed(strongest_work.result())
            tracking = _match_current_markers(session, self.reference_fit, region, frame_cache)
            frame_cache.merge_preprocessed(grayscale_work.result())
        finally:
            # Keep worker ownership within this frame, including a failed marker search.
            for work in (grayscale_work, strongest_work):
                if not work.cancel():
                    work.exception()
        if not tracking['valid'].all():
            return _fit_current_observations(session, self.reference_fit, region, tracking), None

        fit_work = workers.submit(_fit_current_observations, session, self.reference_fit, region, tracking)
        try:
            candidate_mask = self._marker_mask({'tracking': tracking}, frame_cache)
        finally:
            fit = fit_work.result()
        # The fitted projection supplies marker positions for any rejected slots.
        mask = candidate_mask if np.array_equal(fit['marker_fit_valid'], tracking['valid']) else None
        return fit, mask

    def _reconstruct(self, image, tracking_bgr, *, return_residual):
        session = self.marker_session
        frame_cache = (MarkerFrameCache.from_linear_rgb(image) if tracking_bgr is None
                       else MarkerFrameCache(tracking_bgr))
        predicted_mask = None
        if self.background is not None:
            image_device = self._put(image)
            fit, predicted_mask = self._fit_paired_frame(frame_cache)
            coefficients, mask = self._put((fit['coefficients'], fit['inner_region'].mask))
        else:
            session.tracker = deepcopy(self.reference_tracker)
            session.shape_failed_frames = session.lost_frames = 0
            fit = _fit_current_frame(session, image, self.reference_fit, learned_background=False,
                                     frame_cache=frame_cache)
            coefficients, mask, image_device = self._put((fit['coefficients'], fit['inner_region'].mask, image))
        shape = self.pilot_shape
        lengths = None
        if self.inputs.match_aspect:
            pilot = self.grids[shape]
            lengths = self._width_height(coefficients, pilot.basis, self.offset, self.device_camera, mask, image_device)
        marker_mask = self._put(self._marker_mask(fit, frame_cache)
                                if predicted_mask is None else predicted_mask)
        if lengths is not None:
            (width, height), tangents_valid = jax.device_get(lengths)
            if not tangents_valid:
                raise ValueError('Contact-surface offset encountered a degenerate tangent')
            if not np.isfinite((width, height)).all() or min(width, height) <= 0:
                raise ValueError('Surface grid has no measurable coordinate curves')
            shape = _aspect_matched_shape(*shape, float(width), float(height))
        grid = self._grid(shape)
        output, curvature, support, tangents_valid, residual = jax.device_get(self._solve(
            coefficients, grid.basis, self.offset, self.device_camera, mask, image_device, marker_mask,
            grid.native, grid.device_st, grid.encoded_st, self.device_bounds,
            self.normal_parameters, self.background_parameters, grid.reference_colors,
            return_residual=return_residual))
        if not tangents_valid:
            raise ValueError('Contact-surface offset encountered a degenerate tangent')
        solver = self.linear_solver
        if solver == 'lsmr':
            solver += f'/{self.lsmr_backend}'
        print(f"整体重建完成: marker={int(fit['tracking']['valid'].sum())} "
              f"reprojection_rms_px={fit['info']['reprojection_rms_px']:.6g} "
              f"solver_grid={shape[0]}x{shape[1]} backend={self.device.platform} solver={solver}")
        result = LocalReconstructionResult.from_device_fields(
            output, trusted_no_contact_mask=np.zeros(shape, bool),
            contact_offset_mm=self.inputs.contact_offset_mm, extrapolated_mask=grid.extrapolated & output['valid_mask'],
            domain_kind=self.inputs.calibration.metadata['domain_kind'], st=grid.st, coordinate_chart_id=grid.chart_id,
            overall_curvature=SurfaceCurvature(curvature, support, self.inputs.curvature_smoothing_half_width_mm),
            rgb_residual_alignment=self.residual_alignment)
        return (result, residual) if return_residual else result
