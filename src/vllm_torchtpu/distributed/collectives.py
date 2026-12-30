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


def quantized_all_gather(x: torch.Tensor, group: "GroupCoordinator") -> torch.Tensor:
    """All-gather `x` along its leading axis as per-row FP8 with float32 scales.

    Args:
        x: Activations this rank holds, rows on the leading axis.
        group: Group whose `all_gather` joins the ranks' rows.

    Returns:
        The gathered rows, restored to `x.dtype`.
    """
    # Lazy import: importing layers.core.quantization runs layers/__init__.py,
    # which loads cp_mla_attention -> distributed.collectives (import cycle).
    from vllm_torchtpu.layers.core.quantization import (  # noqa: PLC0415
        dequantize_tensor,
        quantize_tensor,
    )

    # Promote float16 to float32 before quantizing so small per-row scales do
    # not overflow 1.0 / scale to inf (turning zeros into NaN) or underflow.
    work_x = x.to(torch.float32) if x.dtype == torch.float16 else x
    quantized, scale = quantize_tensor(work_x, quant_dtype=torch.float8_e4m3fn, axis=-1)
    from vllm_torchtpu.distributed.subgroup_all_gather import tp_all_gather_dim0

    # The FP8 payload travels as int8, which every collective group carries.
    rows = tp_all_gather_dim0(quantized.view(torch.int8), group)
    scales = group.all_gather(scale, dim=0)
    return dequantize_tensor(
        rows.view(torch.float8_e4m3fn), scales, axis=-1, out_dtype=x.dtype
    )


_PACKED_FP8_SCALE_BYTES = 128


def quantized_all_gather_fp8(
    x: torch.Tensor,
    group: "GroupCoordinator",
    extra_payload: torch.Tensor | None = None,
    *,
    return_packed: bool = False,
) -> tuple[torch.Tensor, ...]:
    """All-gather 2-D `x` along dim 0 in a single packed FP8+scale collective.

    Packs per-row ``float8_e4m3fn`` bytes and ``float32`` scale (padded to
    128 bytes for lane alignment) as ``int8[M_loc, K + 128]`` so
    ``group.all_gather`` launches once instead of twice, and returns
    ``(rows_u8 [M, K], scales_f32 [M, 1])`` without dequantizing.

    When ``extra_payload`` (2-D tensor with matching leading dim) is provided,
    appends its 128-byte-aligned raw bytes so e.g. router logits piggyback on
    the exact same collective, returning ``(rows_u8, scales_f32, extra_out)``.
    """
    if x.ndim != 2:
        raise ValueError(
            f"quantized_all_gather_fp8 expects 2-D activations, got {tuple(x.shape)}"
        )
    # Lazy imports avoid cycles via layers/__init__.py -> cp_mla_attention.
    from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op  # noqa: PLC0415

    if x.dtype == torch.bfloat16 and x.device.type != "cpu" and fp8_linear_op._ops:
        q_u8, scale = fp8_linear_op.quantize_fp8_activations(x)
    else:
        from vllm_torchtpu.layers.core.quantization import (  # noqa: PLC0415
            quantize_tensor,
        )

        work_x = x.to(torch.float32) if x.dtype == torch.float16 else x
        quantized, scale = quantize_tensor(
            work_x, quant_dtype=torch.float8_e4m3fn, axis=-1
        )
        q_u8 = quantized.view(torch.uint8)

    k = x.shape[1]
    scale_i8 = scale.contiguous().view(torch.int8)
    pad_bytes = _PACKED_FP8_SCALE_BYTES - scale_i8.shape[-1]
    scale_padded = torch.nn.functional.pad(scale_i8, (0, pad_bytes))
    parts = [q_u8.view(torch.int8), scale_padded]
    extra_cols = 0
    extra_bytes = 0
    extra_dtype = None
    if extra_payload is not None:
        if extra_payload.ndim != 2 or extra_payload.shape[0] != x.shape[0]:
            raise ValueError(
                "extra_payload must be 2-D with matching dim 0, got "
                f"{tuple(extra_payload.shape)} vs {tuple(x.shape)}"
            )
        extra_cols = extra_payload.shape[1]
        extra_dtype = extra_payload.dtype
        extra_i8 = extra_payload.contiguous().view(torch.int8)
        extra_bytes = extra_i8.shape[-1]
        rem = extra_bytes % _PACKED_FP8_SCALE_BYTES
        if rem:
            extra_i8 = torch.nn.functional.pad(
                extra_i8, (0, _PACKED_FP8_SCALE_BYTES - rem)
            )
        parts.append(extra_i8)
    packed = torch.cat(parts, dim=-1)
    from vllm_torchtpu.distributed.subgroup_all_gather import tp_all_gather_dim0

    gathered = tp_all_gather_dim0(packed, group)
    rows_u8 = gathered.narrow(-1, 0, k).view(torch.uint8)
    scales_f32 = gathered.narrow(-1, k, 4).contiguous().view(torch.float32)
    if extra_payload is None:
        if return_packed:
            return rows_u8, scales_f32, gathered
        return rows_u8, scales_f32
    extra_off = k + _PACKED_FP8_SCALE_BYTES
    assert extra_dtype is not None
    extra_out = (
        gathered.narrow(-1, extra_off, extra_bytes)
        .contiguous()
        .view(extra_dtype)
        .reshape(gathered.shape[0], extra_cols)
    )
    if return_packed:
        return rows_u8, scales_f32, extra_out, gathered
    return rows_u8, scales_f32, extra_out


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
