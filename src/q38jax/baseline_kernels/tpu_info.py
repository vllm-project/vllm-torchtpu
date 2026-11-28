"""Host-safe TPU device record for the copied kernels (q38jax addition)."""
from __future__ import annotations

from jax._src.pallas.mosaic import tpu_info as _tpu_info_mod
from jax.experimental.pallas import tpu as pltpu


def tpu_info():
    """The device record, or TPU7x's when compiling on a CPU host against a TPU target."""
    if _tpu_info_mod.is_tpu_device():
        return pltpu.get_tpu_info()
    return _tpu_info_mod.get_tpu_info_for_chip(_tpu_info_mod.ChipVersion.TPU_7X, 1)
