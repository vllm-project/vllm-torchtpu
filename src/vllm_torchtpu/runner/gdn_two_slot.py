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
"""Runner side of two-slot GDN checkpoints: startup checks, read-code
arithmetic and the programs that seed and update the codes
(docs/developers_guide/model_directories.md, "Two-slot GDN checkpoints")."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_torchtpu import model_features
from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.core.kv_cache_compat import (
    get_mamba_num_speculative_blocks,
    is_mamba_entry,
)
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
    """Whether the runner keeps two-slot checkpoints; refuses them where they
    would be wrong (`check_supported`) and logs once when the shared feature
    is on with fewer than the two draft tokens it needs."""
    if gdn_two_slot_ckpts(num_speculative_tokens):
        check_supported(vllm_config)
        return True
    if model_features.current().gdn_two_slot_ckpts:
        logger.warning_once(
            "gdn_two_slot_ckpts has no effect with num_speculative_tokens=%d: "
            "two-slot GDN checkpoints need at least 2 draft tokens.",
            num_speculative_tokens,
        )
    return False


def check_supported(vllm_config: VllmConfig) -> None:
    """Refuse two-slot GDN checkpoints without the unified KV pool."""
    if not unified_kv_layout_enabled(vllm_config):
        raise ValueError(
            "Two-slot GDN checkpoints (gdn_two_slot_ckpts) need the unified KV "
            "pool; remove TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0."
        )


def check_mamba_specs(kv_cache_config: KVCacheConfig) -> None:
    """Refuse two-slot GDN checkpoints when a mamba group declares other than
    one speculative block (`VllmGatedDeltaNetAttention.get_kv_cache_config`):
    its layers do not run them."""
    for group in kv_cache_config.kv_cache_groups:
        if not is_mamba_entry(group):
            continue
        num_spec_blocks = get_mamba_num_speculative_blocks(group)
        if num_spec_blocks != 1:
            raise ValueError(
                "Two-slot GDN checkpoints need every mamba group to keep two "
                f"state blocks per request; the group of {group.layer_names[0]} "
                f"declares {num_spec_blocks} speculative blocks."
            )


def check_block_length(runner: TPUModelRunner) -> None:
    """Refuse mamba blocks shorter than one verify window, which must
    complete at most one mamba block."""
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
    """Next read code of each request after a verify chunk, by the rule in
    docs/developers_guide/model_directories.md, "Two-slot GDN checkpoints".
    `codes` may carry a leading group axis; `num_valid` is accepted drafts + 1."""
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
    block 0 of the new pair with the same pending tokens, 0 for a new owner."""
    return torch.where(new_owners, 0, codes - start_block(codes))


def update_read_codes(
    runner: TPUModelRunner,
    indices_per_group: list[torch.Tensor] | None,
    next_tokens: torch.Tensor,
    num_reqs: int,
    draft_lengths: torch.Tensor,
    window_boundary: torch.Tensor | None,
) -> None:
    """Writes each request's next read code (`read_codes`) after a verify
    chunk into `mamba_slot_read_offsets`, for every mamba group's block; a
    no-op without that buffer or mamba groups."""
    offsets = runner.mamba_slot_read_offsets
    if offsets is None or not indices_per_group:
        return
    assert window_boundary is not None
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


def write_codes(
    read_offsets: torch.Tensor, dst_t: torch.Tensor, codes: torch.Tensor
) -> None:
    """Writes `codes` at blocks `dst_t` of `read_offsets`."""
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
    write_codes(
        runner.mamba_slot_read_offsets,
        dst_t,
        runner._pad_dev_to_bucket(torch.cat(codes)),
    )


def precompile_seed_codes(read_offsets: torch.Tensor, dst: torch.Tensor) -> None:
    """Compiles `write_codes` for `dst`'s length."""
    codes = torch.zeros(dst.shape[0], dtype=read_offsets.dtype).to(read_offsets.device)
    _seed_codes_compiled(read_offsets, dst, codes)
