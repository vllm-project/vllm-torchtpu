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
"""Two-slot GDN checkpoints (shared feature `gdn_two_slot_ckpts`) on the
runner side.

Under speculative decoding on the unified pool, each GDN group of a request
keeps two state blocks instead of one per verify-window position: the
window's start state and the state after its last token
(`GDNConfig.two_slot_ckpts` of the kernel that shared feature
`gdn_kernel_module` names). `mamba_slot_read_offsets` then holds a read code
per request instead of a checkpoint position (`read_codes`). This module
holds the startup checks, the code arithmetic and the device programs that
seed and update the codes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

from vllm_torchtpu import model_features
from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.gdn_pool_layout import gdn_two_slot_ckpts
from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.platforms.tpu_block_size_utils import unified_kv_layout_enabled
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)


def enabled(vllm_config: VllmConfig, num_speculative_tokens: int) -> bool:
    """Whether the runner keeps two-slot checkpoints. Refuses them where they
    would be wrong (`check_supported`), and logs once when the shared
    feature `gdn_two_slot_ckpts` is on without the two draft tokens it
    needs, or when they leave the shared feature `spec_seed_rows_compiled`
    without effect."""
    if gdn_two_slot_ckpts(num_speculative_tokens):
        check_supported(vllm_config)
        if model_features.current().spec_seed_rows_compiled:
            logger.warning_once(
                "spec_seed_rows_compiled has no effect with gdn_two_slot_ckpts: "
                "speculative crossings use the eager seed path, which carries "
                "the two-slot read codes."
            )
        return True
    if model_features.current().gdn_two_slot_ckpts:
        logger.warning_once(
            "gdn_two_slot_ckpts has no effect with num_speculative_tokens=%d: "
            "two-slot GDN checkpoints need at least 2 draft tokens.",
            num_speculative_tokens,
        )
    return False


def check_supported(vllm_config: VllmConfig) -> None:
    """Refuse two-slot GDN checkpoints where they would be wrong: they need
    the unified KV pool.

    With block hashes (prefix caching or a KV connector) the verify window
    that completes a mamba block writes the exact boundary state into it
    (the two-slot kernel's `memory_ref.two_slot_boundary`), the state the
    one-block-per-position mode copies there after sampling
    (`spec_boundary_state`).
    """
    if not unified_kv_layout_enabled(vllm_config):
        raise ValueError(
            "Two-slot GDN checkpoints (gdn_two_slot_ckpts) need the unified KV "
            "pool; remove TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0."
        )


def check_mamba_specs(kv_cache_config: KVCacheConfig) -> None:
    """Refuse two-slot GDN checkpoints when a mamba group keeps other than
    two state blocks per request: its layers do not run the two-slot kernel
    (`VllmGatedDeltaNetAttention.get_kv_cache_spec` declares one speculative
    block under two-slot checkpoints)."""
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, MambaSpec) and spec.num_speculative_blocks != 1:
            raise ValueError(
                "Two-slot GDN checkpoints need every mamba group to keep two "
                f"state blocks per request; the group of {group.layer_names[0]} "
                f"declares {spec.num_speculative_blocks} speculative blocks."
            )


def check_block_length(runner: TPUModelRunner) -> None:
    """Refuse mamba blocks shorter than one verify window: a window must
    complete at most the one mamba block before its state column (the
    two-slot kernel's `memory_ref.two_slot_boundary`)."""
    assert runner.speculative_config is not None
    window = runner.speculative_config.num_speculative_tokens + 1
    stride = runner._mamba_column_stride()
    if stride < window:
        raise ValueError(
            "Two-slot GDN checkpoints need mamba blocks of at least "
            f"{window} tokens (one verify window), got {stride}."
        )


def check_megakernel(megakernel: object | None) -> None:
    """Refuse the megakernel, which reads the read offsets as checkpoint
    positions."""
    if megakernel is not None:
        raise ValueError(
            "Two-slot GDN checkpoints do not support the megakernel "
            "(VLLM_TPU_MEGAKERNEL)."
        )


def read_codes(
    codes: torch.Tensor,
    num_valid: torch.Tensor,
    drafts: torch.Tensor,
    window_boundary: torch.Tensor,
) -> torch.Tensor:
    """Next read code of each request under two-slot GDN checkpoints.

    A code is `start + 2 * pending`: `start` (0 or 1) names the request's
    block holding the next window's start state, `pending` how many leading
    tokens of the last window were accepted but are not in it. A verify
    window (drafts > 0) read its start state from block `codes & 1`; it
    wrote its last state to the other block and kept the start one, so all
    drafts accepted means the other block starts the next window, and
    otherwise the start block does, with the `accepted + 1` committed tokens
    pending. A window whose last token completes a mamba block (its
    `window_boundary` position is `drafts`) wrote its last state to block 0,
    which that block boundary reuses, and its start state to block 1. One-
    token windows and prefill chunks wrote their final state to block 0 and
    leave nothing pending. `codes` may carry a leading group axis;
    `num_valid` (accepted drafts + 1), `drafts` and `window_boundary`
    broadcast over it.
    """
    accepted = (num_valid - 1).clamp(min=0)
    start = torch.where(window_boundary == drafts, 1, start_block(codes))
    resumed = torch.where(accepted >= drafts, 1 - start, start + 2 * (accepted + 1))
    return torch.where(drafts > 0, resumed, torch.zeros_like(resumed))


def start_block(codes: torch.Tensor) -> torch.Tensor:
    """The block of a request's pair (0 or 1) that holds the next window's
    start state."""
    return codes & 1


def seeded_codes(codes: torch.Tensor, new_owners: torch.Tensor) -> torch.Tensor:
    """Codes of the blocks a crossing seeds from the start blocks of `codes`:
    the seeded block is block 0 of the new pair, and its tokens still to
    recompute ride in the copied conv tile. A new owner starts with
    nothing pending."""
    return torch.where(new_owners, 0, codes - start_block(codes))


def update_read_codes(
    runner: TPUModelRunner,
    indices_per_group: list[torch.Tensor],
    next_tokens: torch.Tensor,
    num_reqs: int,
    draft_lengths: torch.Tensor,
    window_boundary: torch.Tensor,
) -> None:
    """Writes each request's next read code (`read_codes`) after a verify
    chunk into `mamba_slot_read_offsets`, for every mamba group's block."""
    offsets = runner.mamba_slot_read_offsets
    assert offsets is not None
    groups = len(indices_per_group)
    width = indices_per_group[0].shape[0]
    all_indices = torch.cat(indices_per_group, dim=0).long()
    codes = offsets[all_indices].view(groups, width)
    num_valid = (next_tokens[:num_reqs] != INVALID_TOKEN_ID).sum(dim=1).to(torch.int32)
    new = read_codes(
        codes[:, :num_reqs],
        num_valid,
        draft_lengths[:num_reqs].to(torch.int32),
        window_boundary[:num_reqs].to(torch.int32),
    )
    codes = torch.zeros_like(codes)
    codes[:, :num_reqs] = new
    offsets.index_put_((all_indices,), codes.reshape(-1))


def _seed_codes_impl(
    read_offsets: torch.Tensor, dst_t: torch.Tensor, codes: torch.Tensor
) -> None:
    read_offsets.index_put_((dst_t,), codes)


_seed_codes_compiled = tpu_compile(_seed_codes_impl)


def _seed_codes(
    read_offsets: torch.Tensor, dst_t: torch.Tensor, codes: torch.Tensor
) -> None:
    fn = _seed_codes_compiled if read_offsets.device.type == "tpu" else _seed_codes_impl
    fn(read_offsets, dst_t, codes)


def seed_codes(
    runner: TPUModelRunner, dsts: list[int], codes: list[torch.Tensor]
) -> None:
    """Writes the codes of the blocks this step's crossings seed
    (`seeded_codes`, one device tensor per group) at blocks `dsts`."""
    dst_t = stage_h2d_upload(
        runner, torch.tensor(runner._pad_to_bucket(dsts), dtype=torch.long)
    )
    assert runner.mamba_slot_read_offsets is not None
    _seed_codes(
        runner.mamba_slot_read_offsets,
        dst_t,
        runner._pad_dev_to_bucket(torch.cat(codes)),
    )


def precompile_seed_codes(read_offsets: torch.Tensor, dst: torch.Tensor) -> None:
    """Compiles the code seeding program for `dst`'s bucket."""
    codes = torch.zeros(dst.shape[0], dtype=read_offsets.dtype).to(read_offsets.device)
    _seed_codes_compiled(read_offsets, dst, codes)
