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
"""PyTorch bridge for tokamax's fused Qwen4Exp PLE ops.

The kernel keeps each request's PLE state (its conv window, then its last two
token ids) in the request's state block of the unified KV pool, as raw bytes
moved by DMA. Only this module reads or writes that state.
"""

from __future__ import annotations

import torch
from jax.experimental.pallas import tpu as pltpu
from tokamax.experimental.torch_tpu import ops as tokamax_ops
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.device_utils.annotations import LayoutContext, TpuLayout


def tpu_num_lanes(device: torch.device) -> int:
    """Hardware VPU lane count for the active TPU chip."""
    if device.type != "tpu":
        return 128
    return int(pltpu.get_tpu_info().num_lanes)


def to_row_major(tensor: torch.Tensor) -> torch.Tensor:
    """Re-materializes a 2D TPU tensor with row-major ``{1, 0}`` device layout.

    XLA already compiles ``i32[N, num_lanes]`` gathers expecting ``{1, 0}``, so
    aligning the buffer at load removes per-step layout copies without needing
    an entry-layout pin on ``StaticCompiler``.
    """
    if tensor.device.type != "tpu":
        return tensor
    _, tiles, elem_bits = tpu_torch_compile.get_default_layout(
        tensor.dtype, tensor.shape
    )
    row_major = TpuLayout(
        minor_to_major=[1, 0], tiles=tiles, element_size_in_bits=elem_bits
    )
    host = tensor.cpu()
    with LayoutContext(row_major):
        return host.to(tensor.device)


def read_ngram_context(
    *,
    pool: torch.Tensor,
    block_ids: torch.Tensor,
    pages_per_block: int,
    hc_hidden: int,
) -> torch.Tensor:
    """int32 [num_reqs, 2]: each request's last two token ids, oldest first."""
    return tokamax_ops.ple_context(
        pool,
        block_ids.to(torch.int32),
        hc_hidden=hc_hidden,
        pages_per_block=pages_per_block,
    )


def ple_gate_conv(
    *,
    key: torch.Tensor,
    value: torch.Tensor,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    pool: torch.Tensor,
    block_ids: torch.Tensor,
    has_history: torch.Tensor,
    query_start_loc: torch.Tensor,
    norm_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    conv_weight: torch.Tensor,
    write_block_ids: torch.Tensor | None = None,
    checkpoint_block_ids: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    pages_per_block: int,
    eos_token_id: int,
    conv_dilation: int,
    rms_norm_eps: float,
) -> torch.Tensor:
    """Returns hidden_states + PLE(hidden_states); updates ``pool`` in place.

    Request r reads its previous state from ``block_ids[r]`` and writes its new
    state to ``write_block_ids[r]`` (defaults to ``block_ids[r]``; skipped where
    negative). When checkpoints (shape ``[R]`` or ``[R, C]``) are passed, each
    slot of request r also writes its state after ``checkpoint_offsets`` tokens
    to ``checkpoint_block_ids`` (skipped where negative).
    """
    write_ids = ckpt_ids = ckpt_offsets = None
    if write_block_ids is not None:
        write_ids = write_block_ids.to(torch.int32)
    if checkpoint_block_ids is not None:
        ckpt_ids = checkpoint_block_ids.to(torch.int32)
    if checkpoint_offsets is not None:
        ckpt_offsets = checkpoint_offsets.to(torch.int32)
    hidden_out, new_pool = tokamax_ops.ple_gate_conv(
        key,
        value,
        hidden_states,
        input_ids.to(torch.int32),
        pool,
        block_ids.to(torch.int32),
        has_history,
        query_start_loc.to(torch.int32),
        norm_weights,
        conv_weight,
        eos_token_id=eos_token_id,
        conv_dilation=conv_dilation,
        rms_norm_eps=rms_norm_eps,
        pages_per_block=pages_per_block,
        write_block_ids=write_ids,
        checkpoint_block_ids=ckpt_ids,
        checkpoint_offsets=ckpt_offsets,
    )
    # Donation plus copy_ is aliased in place by XLA, as for pooled GDN.
    pool.copy_(new_pool)
    return hidden_out


def scratch_pool(hc_hidden: int, device: torch.device) -> torch.Tensor:
    """A two-block fp8 pool for runs before the KV cache exists."""
    # A window is hc_hidden bf16 values padded to 16 rows, in rows of 1 KiB.
    rows = hc_hidden * 32 // 1024 + 8
    return torch.zeros((2, rows, 1, 4, 256), dtype=torch.float8_e4m3fn, device=device)
