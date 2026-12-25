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
"""Collectives over vLLM groups that their GroupCoordinator does not provide.

Also the eager collective helpers for callers whose ranks do different work
before them (`isolated_collective`, `isolated_all_gather`, `isolated_all_reduce`).
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import vllm.distributed as vllm_distributed

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator


def all_to_all(x: torch.Tensor, group: "GroupCoordinator") -> torch.Tensor:
    """Block `d` of `x`'s leading axis goes to rank `d`; block `r` of the result
    came from rank `r`."""
    from torch.distributed import _functional_collectives as funcol

    out = funcol.all_to_all_single(x.contiguous(), None, None, group.device_group)
    if isinstance(out, funcol.AsyncCollectiveTensor):
        return funcol.wait_tensor(out)
    return out


_PACKED_SCALE_TAIL_BYTES = 128


def quantized_all_gather(
    x: torch.Tensor,
    group: "GroupCoordinator",
    *,
    packed: bool | None = None,
) -> torch.Tensor:
    """All-gather `x` along its leading axis as per-row FP8 with float32 scales.

    When ``packed`` (or ``TPU_QUANTIZED_ALL_GATHER_PACKED``) is enabled for 2-D
    inputs, the float32 per-row scales are packed into a 128-byte-aligned tail
    of the int8 payload so rows and scales travel in a single ``all_gather``.

    Args:
        x: Activations this rank holds, rows on the leading axis.
        group: Group whose `all_gather` joins the ranks' rows.
        packed: Override ``envs.TPU_QUANTIZED_ALL_GATHER_PACKED`` when set.

    Returns:
        The gathered rows, restored to `x.dtype`.
    """
    # Lazy import: importing layers.core.quantization runs layers/__init__.py,
    # which loads cp_mla_attention -> distributed.collectives (import cycle).
    from vllm_torchtpu import envs  # noqa: PLC0415
    from vllm_torchtpu.layers.core.quantization import (  # noqa: PLC0415
        dequantize_tensor,
        quantize_tensor,
    )

    # Promote float16 to float32 before quantizing so small per-row scales do
    # not overflow 1.0 / scale to inf (turning zeros into NaN) or underflow.
    work_x = x.to(torch.float32) if x.dtype == torch.float16 else x
    quantized, scale = quantize_tensor(work_x, quant_dtype=torch.float8_e4m3fn, axis=-1)
    use_packed = envs.TPU_QUANTIZED_ALL_GATHER_PACKED if packed is None else packed
    if use_packed and x.ndim == 2:
        hidden = quantized.shape[-1]
        scale_bytes = scale.contiguous().view(torch.int8)
        pad_tail = torch.zeros(
            (quantized.shape[0], _PACKED_SCALE_TAIL_BYTES - scale_bytes.shape[-1]),
            dtype=torch.int8,
            device=quantized.device,
        )
        payload = torch.cat(
            [quantized.view(torch.int8), scale_bytes, pad_tail], dim=-1
        )
        gathered = group.all_gather(payload, dim=0)
        rows = gathered.narrow(-1, 0, hidden)
        scales = (
            gathered.narrow(-1, hidden, scale_bytes.shape[-1])
            .contiguous()
            .view(torch.float32)
        )
        return dequantize_tensor(
            rows.view(torch.float8_e4m3fn), scales, axis=-1, out_dtype=x.dtype
        )
    # The FP8 payload travels as int8, which every collective group carries.
    rows = group.all_gather(quantized.view(torch.int8), dim=0)
    scales = group.all_gather(scale, dim=0)
    return dequantize_tensor(
        rows.view(torch.float8_e4m3fn), scales, axis=-1, out_dtype=x.dtype
    )


def isolated_collective(
    input_: torch.Tensor,
    collective: Callable[[torch.Tensor], torch.Tensor],
    *,
    copy_input: bool = True,
) -> torch.Tensor:
    """Materialize an eager collective's input and output in their own program.

    Skips sync while compiling. See `docs/developers_guide/eager_collectives.md`.
    """
    if torch.compiler.is_compiling():
        return collective(input_)
    from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

    materialized = fresh_buffer(input_) if copy_input else input_
    synchronize_tensors(materialized, wait=True)
    output = collective(materialized)
    synchronize_tensors(output, wait=True)
    return output


def isolated_all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """`tensor_model_parallel_all_gather` in a device program of its own."""
    return isolated_collective(
        input_,
        lambda x: vllm_distributed.tensor_model_parallel_all_gather(x, dim=dim),
    )


def isolated_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """`tensor_model_parallel_all_reduce` in a device program of its own."""
    return isolated_collective(
        input_,
        vllm_distributed.tensor_model_parallel_all_reduce,
    )
