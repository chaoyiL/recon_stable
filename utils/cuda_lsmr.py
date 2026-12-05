"""Optional CUDA FFI implementation of the local float32 LSMR operator.

Build with ``python -m utils.cuda_lsmr --build`` for the local CUDA devices.
Shared libraries live in the XDG cache and are loaded for an explicit device.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from threading import Lock

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np


_SOURCE = Path(__file__).with_suffix('.cu')
_LOCK = Lock()
_LIBRARIES: dict[str, ctypes.CDLL] = {}
_READY_DEVICES: set[tuple[str, int]] = set()


def _cache_dir() -> Path:
    root = os.environ.get('XDG_CACHE_HOME')
    return (Path(root).expanduser() if root else Path.home() / '.cache') / 'recon' / 'cuda_lsmr'


def _device_properties(device: jax.Device | None) -> tuple[str, int]:
    if device is None or device.platform != 'gpu':
        raise ValueError('CUDA LSMR 需要显式指定 JAX CUDA 设备')
    capability = str(getattr(device, 'compute_capability', ''))
    match = re.fullmatch(r'(\d+)\.(\d+)', capability)
    if match is None or device.process_index != jax.process_index():
        raise ValueError('CUDA LSMR 需要本进程中的 NVIDIA CUDA 设备')
    ordinal = device.local_hardware_id
    if ordinal is None:
        raise ValueError('CUDA 设备缺少本地设备编号')
    return f'{match.group(1)}{match.group(2)}', int(ordinal)


def _cache_key(architecture: str) -> str:
    identity = '\0'.join((architecture, platform.system(), platform.machine(),
                          jax.__version__, jaxlib.__version__)).encode()
    return hashlib.sha256(identity + b'\0' + _SOURCE.read_bytes()).hexdigest()


def _target_for_device(device: jax.Device | None) -> str:
    architecture, ordinal = _device_properties(device)
    key = _cache_key(architecture)
    name = f'recon_cuda_lsmr_{key}'
    binary = _cache_dir() / f'{key}.so'
    with _LOCK:
        if (name, ordinal) in _READY_DEVICES:
            return name
        if not binary.is_file():
            raise RuntimeError('CUDA LSMR 缓存缺失，请运行 uv run python -m utils.cuda_lsmr --build')
        if not hasattr(jax, 'ffi'):
            raise RuntimeError('当前 JAX 版本缺少 FFI 接口')
        try:
            library = _LIBRARIES.get(name) or ctypes.CDLL(str(binary))
            probe = library.recon_cuda_lsmr_available
            probe.argtypes = [ctypes.c_int]
            probe.restype = ctypes.c_int
            status = probe(ordinal)
            if status:
                raise RuntimeError(f'CUDA LSMR 与该设备或 CUDA 运行时不兼容（状态 {status}）')
            if name not in _LIBRARIES:
                jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(library.ffi_lsmr), platform='CUDA')
                _LIBRARIES[name] = library
        except (OSError, AttributeError) as error:
            raise RuntimeError(f'加载 CUDA LSMR 失败: {error}') from error
        _READY_DEVICES.add((name, ordinal))
    return name


def cuda_lsmr_available(device: jax.Device | None) -> bool:
    """Return whether the cached kernel can run on this local JAX device."""
    try:
        _target_for_device(device)
        return True
    except (OSError, ValueError, RuntimeError):
        return False


def solve_cuda_lsmr(
    gamma: jax.Array,
    k_matrix: jax.Array,
    inverse_h: jax.Array,
    hole_neighbour: jax.Array,
    prior_scale: jax.Array,
    unknown: jax.Array,
    closure_rows: jax.Array,
    closure_columns: jax.Array,
    closure_coefficients: jax.Array,
    target: jax.Array,
    *,
    device: jax.Device | None,
    atol: float,
    btol: float,
    max_iterations: int | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Solve the local operator from zero; arrays describe an H×W grid.

    The float32 operator arrays are gamma H×W×2, k H×W×2×2, inverse_h and
    prior_scale H×W, hole_neighbour 4×H×W in up/down/left/right order, and
    closure_coefficients 4×4. The boolean unknown mask is H×W; closure row
    and column indices are 4×4. The target has length 4*H*W+4, with interleaved
    two-component gradient, hole, prior, and closure equations in that order.
    Returns the displacement H×W, stop code, iteration count and residual norm.
    """
    if unknown.ndim != 2 or min(unknown.shape) == 0:
        raise ValueError('unknown 必须是非空二维网格')
    rows, columns = unknown.shape
    size = rows * columns
    arrays = (gamma, k_matrix, inverse_h, hole_neighbour, prior_scale, closure_coefficients, target)
    shapes = ((rows, columns, 2), (rows, columns, 2, 2), (rows, columns),
              (4, rows, columns), (rows, columns), (4, 4), (4 * size + 4,))
    if any(array.shape != shape or array.dtype != jnp.float32 for array, shape in zip(arrays, shapes)):
        raise ValueError('CUDA LSMR 算子数组的尺寸或 float32 类型不正确')
    indices = (closure_rows, closure_columns)
    if (unknown.dtype != jnp.bool_ or any(index.shape != (4, 4)
            or not jnp.issubdtype(index.dtype, jnp.integer) for index in indices)):
        raise ValueError('CUDA LSMR 掩码或闭合索引的尺寸或类型不正确')

    target_name = _target_for_device(device)
    results = (jax.ShapeDtypeStruct((rows, columns), jnp.float32),
               jax.ShapeDtypeStruct((), jnp.int32), jax.ShapeDtypeStruct((), jnp.int32),
               jax.ShapeDtypeStruct((), jnp.float32),
               jax.ShapeDtypeStruct((10 * size + 4,), jnp.float32))
    native = jax.ffi.ffi_call(target_name, results, vmap_method='sequential')
    solution, istop, iterations, residual, _workspace = native(
        gamma, k_matrix, inverse_h, hole_neighbour, prior_scale, unknown,
        closure_rows.astype(jnp.int32), closure_columns.astype(jnp.int32),
        closure_coefficients, target, jnp.asarray(max_iterations, jnp.int32),
        atol=np.float32(atol), btol=np.float32(btol))
    return solution, istop, iterations, residual


def _find_nvcc() -> str:
    candidates = [os.environ.get('NVCC')]
    for variable in ('CUDA_HOME', 'CUDA_PATH'):
        if os.environ.get(variable):
            candidates.append(str(Path(os.environ[variable]) / 'bin' / 'nvcc'))
    candidates.extend((shutil.which('nvcc'), '/usr/local/cuda/bin/nvcc'))
    for candidate in candidates:
        if candidate:
            executable = shutil.which(candidate)
            if executable:
                return executable
    raise RuntimeError('找不到 nvcc；请安装 CUDA toolkit，或设置 NVCC / CUDA_HOME')


def build_cuda_lsmr() -> list[Path]:
    """Compile one cache entry for each CUDA architecture visible to JAX."""
    if not hasattr(jax, 'ffi'):
        raise RuntimeError('当前 JAX 版本缺少 FFI 接口')
    try:
        devices = jax.local_devices(backend='gpu')
    except RuntimeError as error:
        raise RuntimeError('构建 CUDA LSMR 需要可用的 JAX CUDA 设备') from error
    architectures = sorted({_device_properties(device)[0] for device in devices})
    if not architectures:
        raise RuntimeError('构建 CUDA LSMR 需要可用的 JAX CUDA 设备')
    nvcc = _find_nvcc()
    include = Path(jax.ffi.include_dir())
    if not (include / 'xla/ffi/api/ffi.h').is_file():
        raise RuntimeError(f'找不到 JAX FFI 头文件: {include}')
    directory = _cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    binaries = []
    for architecture in architectures:
        binary = directory / f'{_cache_key(architecture)}.so'
        with tempfile.TemporaryDirectory(prefix='.cuda_lsmr_', dir=directory) as temporary:
            output = str(Path(temporary) / 'kernel.so')
            command = [nvcc, '-std=c++17', '-O3', '-shared', '-Xcompiler', '-fPIC',
                       f'-arch=sm_{architecture}', f'-I{include}', str(_SOURCE), '-o', output]
            subprocess.run(command, check=True)
            os.replace(output, binary)
        binaries.append(binary)
    return binaries


def main() -> None:
    parser = argparse.ArgumentParser(description='构建可选的 CUDA LSMR 内核')
    parser.add_argument('--build', action='store_true', required=True, help='为本机 JAX CUDA 设备构建内核')
    parser.parse_args()
    for binary in build_cuda_lsmr():
        print(binary)


if __name__ == '__main__':
    main()
