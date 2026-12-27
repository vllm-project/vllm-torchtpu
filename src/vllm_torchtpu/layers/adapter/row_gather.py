# SPDX-License-Identifier: Apache-2.0
"""Torch bridge for the DMA row gather (``kernels/row_gather.py``)."""

import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.row_gather import gather_rows as _gather_rows_jax
from vllm_torchtpu.kernels.row_gather import is_supported

# Registered at import: the sampler calls it inside a compiled region.
_op = pallas.jax_op("pallas::gather_rows", _gather_rows_jax)
_op.register_fake(lambda x, idx: x.new_empty((idx.shape[0], x.shape[1])))


def gather_rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``x[idx]`` for a 2-D ``x`` and non-negative 1-D ``idx``, without letting
    the consumers' fusions relayout all of ``x``."""
    if x.device.type != "tpu" or not is_supported(
        tuple(x.shape), idx.shape[0], x.element_size()
    ):
        return x[idx.clamp(0, x.shape[0] - 1)]
    return _op(x, idx.to(torch.int32))
