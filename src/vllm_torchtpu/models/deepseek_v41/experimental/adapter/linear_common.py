# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Copied from src/vllm_torchtpu/layers/adapter/linear_common.py at commit e1f83adb291c56d5a862f172a9c0ff88d3c03039
# (the code the DeepSeek-V4.1 agentx server was measured with). Temporary copy
# of the FP8 dense-linear entry with its buffered-matmul dispatch; every other
# path is the shared layers/adapter/linear_common. Graduation merges it back
# into src/vllm_torchtpu/layers/adapter/linear_common.py.
"""FP8 dense-linear matmul for DeepSeek-V4.1 (buffered kernel on tuned shapes)."""

from collections.abc import Callable
from threading import Lock

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.layers.adapter import linear_common
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR as KEEP_VLLM_LAYOUT_ATTR,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    WEIGHT_FLIPPED_ATTR as WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.quantized_matmul import (
    buffered,
)


def _quantized_matmul_jax(x: jax.Array, w_q: jax.Array, w_s: jax.Array) -> jax.Array:
    """The shared FP8 dense matmul, with the buffered kernel on its tuned
    per-channel shapes (`buffered.is_supported`; blockwise scales keep
    `gmm_v2`)."""
    if buffered.is_supported(x, w_q, w_s):
        return buffered.buffered_matmul(x, w_q, w_s)
    return linear_common._quantized_matmul_jax(x, w_q, w_s)


_quantized_matmul_kernel_op: Callable | None = None
_quantized_matmul_kernel_op_lock = Lock()


def _get_quantized_matmul_op() -> Callable:
    global _quantized_matmul_kernel_op
    if _quantized_matmul_kernel_op is not None:
        return _quantized_matmul_kernel_op

    with _quantized_matmul_kernel_op_lock:
        if _quantized_matmul_kernel_op is not None:
            return _quantized_matmul_kernel_op

        op = pallas.jax_op(
            "deepseek_v41::quantized_matmul_kernel", _quantized_matmul_jax
        )

        def _fake_quantized_matmul(
            x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor
        ):
            del w_s
            return torch.empty(
                x.shape[0], w_q.shape[-1], dtype=x.dtype, device=x.device
            )

        op.register_fake(_fake_quantized_matmul)
        _quantized_matmul_kernel_op = op
        return op


def initialize_quantized_matmul() -> None:
    """Build the op before torch.compile traces a caller: Dynamo cannot trace
    the lock that guards its lazy construction."""
    _get_quantized_matmul_op()


def quantized_matmul(
    x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor
) -> torch.Tensor:
    """Torch entry point for the runtime FP8 dense-linear matmul.

    Reshapes `x` to 2-D, runs `_quantized_matmul_jax` through a cached
    `pallas.jax_op` and reshapes the output back. `w_q` is the canonical
    (k, n) layout `[n_in, n_out]`. Rank-4 block scales take `gmm_v2`, the
    tuned per-channel shapes take the buffered kernel, other per-channel
    shapes take `xla_quantized_matmul`.
    """
    if x.shape[-1] != w_q.shape[0]:
        raise ValueError(
            f"Input hidden dim {x.shape[-1]} must match weight hidden dim "
            f"{w_q.shape[0]}."
        )

    orig_out_shape = (*x.shape[:-1], w_q.shape[-1])
    x_2d = x.reshape(-1, x.shape[-1])
    out_2d = _get_quantized_matmul_op()(x_2d, w_q, w_s)
    return out_2d.reshape(orig_out_shape)
