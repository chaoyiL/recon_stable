"""Per-frame bicubic fitting objectives, with an optional native Jacobian.

The basis maps template coordinates in millimetres to camera-frame points in
millimetres. Image observations are in pixels; the frame stores their normalized
camera coordinates and weights. Each evaluator owns its iteration cache.
"""

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

import cv2
import numpy as np


_DOUBLE = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_native_lock = threading.Lock()
_native_attempted = False
_native_directory = None
_native_path = None
_loaded_libraries = {}


def _open_kernel(path):
    library = ctypes.CDLL(path)
    kernel = library.fill_dynamic_rows
    kernel.argtypes = [ctypes.c_size_t] * 3 + [_DOUBLE] * 10 + [ctypes.c_double, _DOUBLE]
    kernel.restype = None
    return library, kernel


def prepare_native():
    """Compile once in the parent and return a path that spawned workers can load.

    A missing compiler, source, or usable shared library selects NumPy for this
    process. The temporary directory stays alive for the lifetime of the parent.
    """
    global _native_attempted, _native_directory, _native_path
    with _native_lock:
        if _native_attempted:
            return _native_path
        _native_attempted = True
        compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        source = Path(__file__).with_suffix(".c")
        if os.name != "posix" or compiler is None or not source.is_file():
            return None
        directory = None
        try:
            directory = tempfile.TemporaryDirectory(prefix="recon-surface-")
            output = str(Path(directory.name) / "surface_objective.so")
            shared_flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            command = [compiler, "-O3", "-std=c11", "-fno-fast-math", "-ffp-contract=off",
                       "-fPIC", shared_flag, str(source), "-o", output]
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            _loaded_libraries[output] = _open_kernel(output)
        except (OSError, subprocess.SubprocessError, AttributeError):
            if directory is not None:
                directory.cleanup()
            return None
        _native_directory, _native_path = directory, output
        return _native_path


def _kernel_for_path(path):
    if path is None:
        return None
    # Store the CDLL along with its function so the code remains loaded.
    if path not in _loaded_libraries:
        with _native_lock:
            if path not in _loaded_libraries:
                try:
                    _loaded_libraries[path] = _open_kernel(path)
                except (OSError, AttributeError):
                    _loaded_libraries[path] = None
    loaded = _loaded_libraries[path]
    return None if loaded is None else loaded[1]


class SurfaceObjective:
    """Template and camera data used to construct independent frame objectives.

    ``B`` has shape (template points, coefficients); ``Dx``, ``Dy`` and
    ``dense_basis`` have shape (sample points, coefficients). Camera and
    distortion use OpenCV conventions, and ``powers`` supplies coefficient
    exponents in the same order as the basis columns.
    """

    def __init__(self, B, Dx, Dy, dense_basis, powers, camera, distortion, options):
        self.B = np.ascontiguousarray(B, dtype=np.float64)
        self.Dx = np.ascontiguousarray(Dx, dtype=np.float64)
        self.Dy = np.ascontiguousarray(Dy, dtype=np.float64)
        self.dense_basis = np.ascontiguousarray(dense_basis, dtype=np.float64)
        self.reg = np.array([0.015 if i + j >= 3 else 0.0 for i, j in powers])
        if (self.B.ndim != 2 or self.Dx.ndim != 2
                or self.Dy.shape != self.Dx.shape or self.dense_basis.shape != self.Dx.shape
                or self.Dx.shape[1] != self.B.shape[1] or len(self.reg) != self.B.shape[1]):
            raise ValueError("Inconsistent template and sample basis shapes")
        self.camera = np.asarray(camera, dtype=np.float64)
        self.distortion = np.asarray(distortion, dtype=np.float64)
        self.options = options

    def frame(self, pixels, visible, confidence, *, compile_native=True):
        """Prepare visible pixel observations and confidence weights once.

        ``pixels`` is (template points, 2), ``visible`` is a boolean mask,
        and ``confidence`` contains one weight per template point. When
        ``compile_native`` is false, reuse an already prepared library only.
        """
        pixel_sigma = self.options["pixel_sigma"]
        metric_sigma = self.options["metric_sigma"]
        temporal_sigma = self.options["temporal_sigma_mm"]
        basis = np.ascontiguousarray(self.B[visible])
        normalized = cv2.undistortPoints(
            np.ascontiguousarray(pixels[visible, None, :]), self.camera, self.distortion
        ).reshape(-1, 2)
        focal = np.array([self.camera[0, 0], self.camera[1, 1]])
        weight = np.ascontiguousarray(
            np.sqrt(np.maximum(confidence[visible], 0.15))[:, None] * focal / pixel_sigma
        )
        if weight.shape != (len(basis), 2):
            raise ValueError("Expected one confidence value per template point")
        return SurfaceObjectiveFrame(
            self.B, self.Dx, self.Dy, self.dense_basis, self.reg,
            basis, normalized, weight, metric_sigma, temporal_sigma,
            prepare_native() if compile_native else _native_path,
        )


class SurfaceObjectiveFrame:
    """Compact, pickleable observations and immutable basis data for one fit."""

    def __init__(self, B, Dx, Dy, dense_basis, reg, basis, normalized, weight,
                 metric_sigma, temporal_sigma, native_path):
        self.B = B
        self.Dx = Dx
        self.Dy = Dy
        self.dense_basis = dense_basis
        self.reg = reg
        self.basis = basis
        self.normalized = normalized
        self.weight = weight
        self.metric_sigma = metric_sigma
        self.temporal_sigma = temporal_sigma
        self.native_path = native_path
        self._static = {}

    def __getstate__(self):
        state = self.__dict__.copy()
        # A dense zero-filled matrix is inexpensive to build at its destination
        # and much larger than the inputs sent for each candidate.
        state["_static"] = {}
        return state

    def evaluator(self, prior):
        """Return an independent callable for an optional (template points, 3) prior."""
        return SurfaceEvaluator(self, prior)

    def _static_jacobian(self, has_prior):
        static = self._static.get(has_prior)
        if static is None:
            n, p = self.basis.shape
            m = len(self.Dx)
            width = 3 * p
            reg_start = 2 * n + 3 * m
            positive_start = reg_start + width
            prior_start = positive_start + m
            static = np.zeros((prior_start + (3 * len(self.B) if has_prior else 0), width))
            static[reg_start:positive_start] = np.diag(np.repeat(self.reg, 3))
            if has_prior:
                static[prior_start:] = (
                    np.einsum("ij,ab->iajb", self.B, np.eye(3)).reshape(-1, width)
                    / self.temporal_sigma
                )
            self._static[has_prior] = static
        return static


class SurfaceEvaluator:
    """Residual and analytic Jacobian with a private most-recent-iterate cache."""

    def __init__(self, frame, prior):
        self.frame = frame
        self.prior = prior
        self._cached_x = None
        self._cached_geometry = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cached_x"] = None
        state["_cached_geometry"] = None
        return state

    def __call__(self, vector, jac=False):
        frame = self.frame
        B, Dx, Dy = frame.basis, frame.Dx, frame.Dy
        dense_basis, weight = frame.dense_basis, frame.weight
        n, p = B.shape
        m = len(Dx)
        coeff = vector.reshape(p, 3)
        key = vector.dtype, vector.tobytes()
        if jac and self._cached_x == key:
            Q, z, U, V, sample_depth = self._cached_geometry
        else:
            Q = B @ coeff
            z = np.maximum(Q[:, 2], 0.1)
            U, V = Dx @ coeff, Dy @ coeff
            sample_depth = dense_basis @ coeff[:, 2]
            if not jac:
                self._cached_x = key
                self._cached_geometry = Q, z, U, V, sample_depth
        sigma_g = frame.metric_sigma
        if not jac:
            terms = [
                ((Q[:, :2] / z[:, None] - frame.normalized) * weight).ravel(),
                (np.sum(U * U, axis=1) - 1) / 2 / sigma_g,
                (np.sum(V * V, axis=1) - 1) / 2 / sigma_g,
                np.sum(U * V, axis=1) / sigma_g,
                (frame.reg[:, None] * coeff).ravel(),
                np.maximum(1 - sample_depth, 0) * 10,
            ]
            if self.prior is not None:
                terms.append(((frame.B @ coeff - self.prior) / frame.temporal_sigma).ravel())
            return np.concatenate(terms)

        # NumPy can promote the metric or prior blocks to extended precision.
        # In that case assembling into a float64 static matrix would round them.
        if (Q.dtype != np.float64 or weight.dtype != np.float64
                or not isinstance(sigma_g, (float, np.float64))
                or (self.prior is not None
                    and not isinstance(frame.temporal_sigma, (float, np.float64)))):
            return _general_jacobian(frame, Q, z, U, V, sample_depth, self.prior is not None)

        J = frame._static_jacobian(self.prior is not None).copy()
        kernel = _kernel_for_path(frame.native_path)
        if kernel is not None:
            kernel(n, m, p, B, weight, Q, z, Dx, Dy, U, V, dense_basis,
                   sample_depth, sigma_g, J)
            return J

        # Keep the same operation order as the original NumPy implementation.
        pixel_j = J[:2 * n].reshape(n, 2, p, 3)
        pixel_j[:, 0, :, 0] = B / z[:, None] * weight[:, 0, None]
        pixel_j[:, 1, :, 1] = B / z[:, None] * weight[:, 1, None]
        pixel_j[:, 0, :, 2] = -B * (Q[:, 0] / z**2 * weight[:, 0])[:, None]
        pixel_j[:, 1, :, 2] = -B * (Q[:, 1] / z**2 * weight[:, 1])[:, None]
        reg_start = 2 * n + 3 * m
        metric_j = J[2 * n:reg_start].reshape(3, m, p, 3)
        metric_j[0] = Dx[:, :, None] * U[:, None, :] / sigma_g
        metric_j[1] = Dy[:, :, None] * V[:, None, :] / sigma_g
        metric_j[2] = (Dx[:, :, None] * V[:, None, :] + Dy[:, :, None] * U[:, None, :]) / sigma_g
        positive_start = reg_start + 3 * p
        J[positive_start:positive_start + m].reshape(m, p, 3)[:, :, 2] = (
            -10 * dense_basis * (sample_depth < 1)[:, None]
        )
        return J


def _general_jacobian(frame, Q, z, U, V, sample_depth, has_prior):
    """Preserve NumPy promotion and block assembly for nonstandard dtypes."""
    B, Dx, Dy = frame.basis, frame.Dx, frame.Dy
    n, p = B.shape
    width = 3 * p
    weight, sigma = frame.weight, frame.metric_sigma
    pixel_j = np.zeros((n, 2, p, 3))
    pixel_j[:, 0, :, 0] = B / z[:, None] * weight[:, 0, None]
    pixel_j[:, 1, :, 1] = B / z[:, None] * weight[:, 1, None]
    pixel_j[:, 0, :, 2] = -B * (Q[:, 0] / z**2 * weight[:, 0])[:, None]
    pixel_j[:, 1, :, 2] = -B * (Q[:, 1] / z**2 * weight[:, 1])[:, None]
    terms = [
        pixel_j.reshape(-1, width),
        (Dx[:, :, None] * U[:, None, :] / sigma).reshape(-1, width),
        (Dy[:, :, None] * V[:, None, :] / sigma).reshape(-1, width),
        ((Dx[:, :, None] * V[:, None, :] + Dy[:, :, None] * U[:, None, :])
         / sigma).reshape(-1, width),
        np.diag(np.repeat(frame.reg, 3)),
    ]
    positive = np.zeros((len(frame.dense_basis), p, 3))
    positive[:, :, 2] = -10 * frame.dense_basis * (sample_depth < 1)[:, None]
    terms.append(positive.reshape(-1, width))
    if has_prior:
        prior_jac = (
            np.einsum("ij,ab->iajb", frame.B, np.eye(3)).reshape(-1, width)
            / frame.temporal_sigma
        )
        terms.append(prior_jac)
    return np.vstack(terms)
