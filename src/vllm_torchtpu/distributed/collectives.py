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
"""Collectives over a vLLM group that its GroupCoordinator does not provide."""

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

_LANE_ALIGN_BYTES = 128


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
    # The FP8 payload travels as int8, which every collective group carries.
    rows = group.all_gather(quantized.view(torch.int8), dim=0)
    scales = group.all_gather(scale, dim=0)
    return dequantize_tensor(
        rows.view(torch.float8_e4m3fn), scales, axis=-1, out_dtype=x.dtype
    )


def packed_fp8_all_gather_dispatch(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor | None,
    topk_ids: torch.Tensor | None,
    group: "GroupCoordinator",
    *,
    packed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """All-gather FP8 activations + routing metadata over `group`.

    Reduces dispatch wire bytes by ~2x (per-row FP8 E4M3 activations instead of
    BF16) and consolidates collectives:
    - ``packed=True`` (when ``hidden_states.shape[-1]`` is 128-byte aligned):
      packs ``[q_i8, scale_f32, topk_ids_i32, topk_weights, pad]`` into a
      single 128-lane-aligned ``int8`` tensor so dispatch runs in ONE
      ``all_gather`` collective.
    - ``packed=False`` (or unaligned hidden dim): runs TWO ``all_gather``
      collectives (``int8`` activations + packed ``int32`` metadata), avoiding
      the payload concat copy while still eliminating two collectives compared
      to gathering activations, scales, weights, and ids separately.

    Activations are dequantized back to ``hidden_states.dtype`` immediately
    after arrival so downstream SparseCore/TC permute kernels stay on native
    BF16 without triggering FP8 ``bitcast_convert_type`` layout copies.
    """
    from vllm_torchtpu.layers.core.quantization import (  # noqa: PLC0415
        dequantize_tensor,
        quantize_tensor,
    )

    if topk_weights is None or topk_ids is None:
        ag_hs = quantized_all_gather(hidden_states, group)
        ag_tw = (
            group.all_gather(topk_weights, dim=0) if topk_weights is not None else None
        )
        ag_ti = group.all_gather(topk_ids, dim=0) if topk_ids is not None else None
        return ag_hs, ag_tw, ag_ti

    hidden = hidden_states.shape[-1]
    topk = topk_ids.shape[-1]
    weights_dtype = topk_weights.dtype
    weights_elem_bytes = topk_weights.element_size()

    work_x = (
        hidden_states.to(torch.float32)
        if hidden_states.dtype == torch.float16
        else hidden_states
    )
    quantized, scale = quantize_tensor(work_x, quant_dtype=torch.float8_e4m3fn, axis=-1)
    q_i8 = quantized.view(torch.int8)

    if packed and hidden % _LANE_ALIGN_BYTES == 0:
        scale_i8 = scale.contiguous().view(torch.int8)  # [T, 4]
        ids_i8 = topk_ids.to(torch.int32).contiguous().view(torch.int8)  # [T, 4*K]
        weights_i8 = topk_weights.contiguous().view(torch.int8)  # [T, w_bytes*K]
        meta_bytes = 4 + 4 * topk + weights_elem_bytes * topk
        meta_pad = (-meta_bytes) % _LANE_ALIGN_BYTES
        meta_i8 = torch.cat([scale_i8, ids_i8, weights_i8], dim=-1)
        if meta_pad:
            meta_i8 = F.pad(meta_i8, (0, meta_pad))
        send = torch.cat([q_i8, meta_i8], dim=-1)
        ag = group.all_gather(send, dim=0)

        ag_q = ag[:, :hidden].contiguous().view(torch.float8_e4m3fn)
        scale_end = hidden + 4
        ids_end = scale_end + 4 * topk
        weights_end = ids_end + weights_elem_bytes * topk
        ag_scale = ag[:, hidden:scale_end].contiguous().view(torch.float32)
        ag_ids = ag[:, scale_end:ids_end].contiguous().view(torch.int32)
        ag_weights = ag[:, ids_end:weights_end].contiguous().view(weights_dtype)
        ag_hs = dequantize_tensor(
            ag_q, ag_scale, axis=-1, out_dtype=hidden_states.dtype
        )
        return ag_hs, ag_weights, ag_ids

    # Split mode: 2 collectives (int8 activations + packed int32 metadata).
    ag_q_i8 = group.all_gather(q_i8, dim=0)
    scale_i32 = scale.contiguous().view(torch.int32)  # [T, 1]
    ids_i32 = topk_ids.to(torch.int32).contiguous()  # [T, K]
    if weights_elem_bytes == 2 and topk % 2 == 0:
        weights_i32 = topk_weights.contiguous().view(torch.int32)  # [T, K//2]
        weights_words = topk // 2
        weights_packed_16 = True
    else:
        weights_i32 = topk_weights.to(torch.float32).contiguous().view(torch.int32)
        weights_words = topk
        weights_packed_16 = False
    meta_i32 = torch.cat([scale_i32, ids_i32, weights_i32], dim=-1)
    ag_meta = group.all_gather(meta_i32, dim=0)

    ag_scale = ag_meta[:, :1].contiguous().view(torch.float32)
    ag_ids = ag_meta[:, 1 : 1 + topk].contiguous()
    ag_w_raw = ag_meta[:, 1 + topk : 1 + topk + weights_words].contiguous()
    if weights_packed_16:
        ag_weights = ag_w_raw.view(weights_dtype)
    else:
        ag_weights = ag_w_raw.view(torch.float32).to(weights_dtype)
    ag_hs = dequantize_tensor(
        ag_q_i8.view(torch.float8_e4m3fn),
        ag_scale,
        axis=-1,
        out_dtype=hidden_states.dtype,
    )
    return ag_hs, ag_weights, ag_ids


def quantized_all_to_all_combine(
    x: torch.Tensor,
    group: "GroupCoordinator",
    *,
    packed: bool = True,
) -> torch.Tensor:
    """EP combine via FP8 all-to-all + local FP32 dequant-sum.

    Replaces BF16 ``reduce_scatter(x, dim=0)`` on ``x`` of shape ``[EP * T, H]``
    with per-row FP8 E4M3 quantization, an ``all_to_all`` over ``group``
    (halving ICI wire bytes from 2B to ~1B per element), and a local FP32 sum
    across the ``EP`` received shards back to ``[T, H]`` in ``x.dtype``.
    """
    from vllm_torchtpu.layers.core.quantization import quantize_tensor  # noqa: PLC0415

    ep_size = int(group.world_size)
    hidden = x.shape[-1]
    work_x = x.to(torch.float32) if x.dtype == torch.float16 else x
    quantized, scale = quantize_tensor(work_x, quant_dtype=torch.float8_e4m3fn, axis=-1)
    q_i8 = quantized.view(torch.int8)

    if packed and hidden % _LANE_ALIGN_BYTES == 0:
        scale_i8 = F.pad(
            scale.contiguous().view(torch.int8), (0, _LANE_ALIGN_BYTES - 4)
        )
        send = torch.cat([q_i8, scale_i8], dim=-1).reshape(
            ep_size, -1, hidden + _LANE_ALIGN_BYTES
        )
        recv = all_to_all(send, group)
        recv_q = recv[:, :, :hidden].contiguous().view(torch.float8_e4m3fn)
        recv_s = recv[:, :, hidden : hidden + 4].contiguous().view(torch.float32)
        return (recv_q.to(torch.float32) * recv_s).sum(dim=0).to(x.dtype)

    recv_q = all_to_all(q_i8.reshape(ep_size, -1, hidden), group).view(
        torch.float8_e4m3fn
    )
    recv_s = all_to_all(scale.reshape(ep_size, -1, 1), group)
    return (recv_q.to(torch.float32) * recv_s).sum(dim=0).to(x.dtype)
