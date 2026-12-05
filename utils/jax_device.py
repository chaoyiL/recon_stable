"""Select the device used by the reconstruction entry points."""

import os

import jax

try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64


def require_gpu_device() -> jax.Device:
    """Return a local JAX GPU, or report a missing GPU runtime."""
    # Calibration and trajectory workers share one GPU across processes.
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    try:
        return jax.local_devices(backend='gpu')[0]
    except (RuntimeError, IndexError) as error:
        raise RuntimeError('重建需要可用的 JAX CUDA 设备，请检查 NVIDIA 驱动和 CUDA 环境') from error
