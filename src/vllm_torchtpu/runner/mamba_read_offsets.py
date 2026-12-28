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
"""Compiled per-step Mamba read-offset updates and startup precompilation.

Under speculative decoding, each verify step scatters `num_accepted - 1` into
`mamba_slot_read_offsets` so the next GDN step resumes from the checkpoint of
each request's last accepted token, and each non-verify chunk resets those
offsets to 0. Compiling both paths into single TPU programs removes the
per-step eager dispatch sequence; passing `num_reqs` as a pre-populated 0-D
device scalar keeps shapes static across varying batch sizes without lazy
runtime allocations or Dynamo recompilations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadataBuilder
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID
from vllm_torchtpu.spec_decode.utils import fit_rows
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _update_read_offsets_verify_impl(
    read_offsets: torch.Tensor,
    next_tokens: torch.Tensor,
    num_reqs_t: torch.Tensor,
    indices_per_group: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Compute and scatter verify-step mamba read offsets in one program.

    `num_reqs_t` is a 0-D device scalar so varying `num_reqs` never enters
    compiled program shapes. `indices_per_group` is a fixed tuple parameter
    (not `*args`) so `fast_dispatch` stays enabled.
    """
    width = indices_per_group[0].shape[0]
    fitted = fit_rows(next_tokens, width, INVALID_TOKEN_ID)
    num_valid = (fitted != INVALID_TOKEN_ID).sum(dim=1).to(read_offsets.dtype)
    live_mask = (
        torch.arange(width, dtype=read_offsets.dtype, device=read_offsets.device)
        < num_reqs_t
    ).to(read_offsets.dtype)
    offsets = (num_valid - 1).clamp(min=0) * live_mask
    if len(indices_per_group) == 1:
        read_offsets.index_put_((indices_per_group[0].long(),), offsets)
    else:
        all_indices = torch.cat(indices_per_group, dim=0).long()
        all_offsets = offsets.repeat(len(indices_per_group))
        read_offsets.index_put_((all_indices,), all_offsets)
    return offsets


def _clear_read_offsets_impl(
    read_offsets: torch.Tensor,
    indices_per_group: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Reset chunk mamba read offsets to 0 across all groups in one program."""
    width = indices_per_group[0].shape[0]
    offsets = torch.zeros(width, dtype=read_offsets.dtype, device=read_offsets.device)
    all_indices = (
        indices_per_group[0].long()
        if len(indices_per_group) == 1
        else torch.cat(indices_per_group, dim=0).long()
    )
    zero = torch.zeros((), dtype=read_offsets.dtype, device=read_offsets.device)
    read_offsets.index_put_((all_indices,), zero)
    return offsets


_update_read_offsets_verify_compiled = tpu_compile(_update_read_offsets_verify_impl)
_clear_read_offsets_compiled = tpu_compile(_clear_read_offsets_impl)


def get_num_reqs_scalar(
    cache: dict[tuple[int, str, torch.dtype], torch.Tensor],
    num_reqs: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a cached 0-D device scalar holding `num_reqs`."""
    key = (num_reqs, str(device), dtype)
    scalar = cache.get(key)
    if scalar is None:
        scalar = torch.tensor(num_reqs, dtype=dtype).to(device)
        cache[key] = scalar
    return scalar


@torch.no_grad()
def update(
    runner: TPUModelRunner,
    indices_per_group: list[torch.Tensor] | None,
    next_tokens: torch.Tensor | None,
    num_reqs: int,
) -> torch.Tensor | None:
    """Scatter this chunk's mamba read offsets into `runner.mamba_slot_read_offsets`."""
    read_offsets = runner.mamba_slot_read_offsets
    if read_offsets is None or not indices_per_group:
        return None
    groups = tuple(indices_per_group)
    on_tpu = read_offsets.device.type == "tpu"
    if next_tokens is None:
        fn = _clear_read_offsets_compiled if on_tpu else _clear_read_offsets_impl
        return fn(read_offsets, groups)
    width = groups[0].shape[0]
    if next_tokens.ndim != 2:
        raise ValueError(
            f"next_tokens must be 2D, got shape {tuple(next_tokens.shape)}"
        )
    if not (0 <= num_reqs <= width and num_reqs <= next_tokens.shape[0]):
        raise ValueError(
            f"num_reqs={num_reqs} out of range for slot width={width} "
            f"and next_tokens rows={next_tokens.shape[0]}"
        )
    num_reqs_t = get_num_reqs_scalar(
        runner._read_offset_num_reqs,
        num_reqs,
        read_offsets.device,
        read_offsets.dtype,
    )
    fn = (
        _update_read_offsets_verify_compiled
        if on_tpu
        else _update_read_offsets_verify_impl
    )
    return fn(read_offsets, next_tokens, num_reqs_t, groups)


def precompile_updates(runner: Any) -> None:
    """Warm compiled read-offset clear and verify programs at every serving shape.

    Non-async drafters, `VLLM_TPU_SPEC_WARMUP=0`, and long-context batches
    using `num_reqs_max_model_len` can reach shapes that `_warmup_spec_decode`
    never runs. All-zero indices scatter into the null slot, moving no state;
    each group gets a distinct tensor so Dynamo does not specialize on aliasing
    across groups. Pre-populates 0-D `num_reqs` device scalars for `0..max_width`
    so live decode steps perform zero lazy HBM allocations or H2D copies.
    """
    if runner.is_pooling_model or not runner._pp_is_last:
        return
    offsets = runner.mamba_slot_read_offsets
    if offsets is None:
        return
    # Runtime precedence gives compact `mamba_state_indices` (`_has_mamba_state`)
    # priority over `_unified_kv_layout`, always passing a single-element list.
    if runner._unified_kv_layout and not runner._has_mamba_state:
        num_groups = sum(
            1
            for group_list in runner.attn_groups
            for group in group_list
            if cast(AttentionMetadataBuilder, group.metadata_builders[0]).is_mamba_group
        )
        if num_groups == 0:
            return
    else:
        num_groups = 1
    widths = sorted(
        {
            w
            for w in (runner.num_reqs_max_model_len, runner.num_reqs_most_model_len)
            if w is not None
        }
    )
    if not widths:
        return
    k_plus_1 = (
        runner.speculative_config.num_speculative_tokens + 1
        if runner.speculative_config is not None
        else 0
    )
    with runner._precompile_timed("mamba read-offset updates"):
        if k_plus_1 > 0:
            for count in range(widths[-1] + 1):
                get_num_reqs_scalar(
                    runner._read_offset_num_reqs,
                    count,
                    offsets.device,
                    offsets.dtype,
                )
        for width in widths:
            groups = tuple(
                torch.zeros(width, dtype=torch.int32).to(offsets.device)
                for _ in range(num_groups)
            )
            _clear_read_offsets_compiled(offsets, groups)
            if k_plus_1 > 0:
                num_reqs_t = get_num_reqs_scalar(
                    runner._read_offset_num_reqs,
                    0,
                    offsets.device,
                    offsets.dtype,
                )
                nt_rows_set = sorted(set(runner.num_reqs_paddings) | {width})
                for nt_rows in nt_rows_set:
                    next_tokens = torch.zeros(
                        (nt_rows, k_plus_1), dtype=torch.int32
                    ).to(offsets.device)
                    _update_read_offsets_verify_compiled(
                        offsets, next_tokens, num_reqs_t, groups
                    )
        synchronize_tensors(offsets)
