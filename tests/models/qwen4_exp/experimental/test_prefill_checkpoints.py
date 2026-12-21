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
"""Mamba tail-fold prefill checkpoints on vLLM's native offsets, on CPU.

The served reference placed each prefill's internal Mamba checkpoint itself
(`prefill_checkpoints`, then `prefill_checkpoint_targets` in the forward).
This model reads vLLM's offsets (`PrefillCheckpointUnits.fill_offsets`), the
shared metadata's checkpoint block (`_gather_prefill_ckpt_ids`) and
`mamba_tail_fold.prefill_checkpoint_of`. Both must put every checkpoint at
the same query offset and in the same block, at the served geometry: no
EAGLE block drop (VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP=1), hash block, cache-hit
alignment and checkpoint alignment all equal to the fold unit
(VLLM_TPU_MAMBA_TAIL_FOLD_UNIT=256 at c1-c16, the Mamba block at c32, where
main-KV DCP shards only the QSA main KV and leaves the Mamba tables alone).
"""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm_torchtpu.gdn_pool_layout import PrefillCheckpointUnits
from vllm_torchtpu.layers.core.attention_metadata import _gather_prefill_ckpt_ids
from vllm_torchtpu.models.qwen4_exp.experimental.mamba_tail_fold import (
    prefill_checkpoint_of,
)


def _reference_prefill_checkpoints(num_computed, num_scheduled, block_size, unit):
    """The served reference's `core.mamba_tail_fold.prefill_checkpoints`
    (without the unserved NOBOUNDARY case): per request (offset in the
    step's query, block-table column); offset 0 means none."""
    start = num_computed.astype(np.int64)
    end = start + num_scheduled.astype(np.int64)
    position = np.maximum((end - 1) // unit * unit, 0)
    column = -(-end // block_size) - 2
    initial_column = (start - 1) // block_size
    valid = (
        (num_scheduled > 0)
        & (start % unit == 0)
        & (column > initial_column)
        & (start + unit <= position)
        & (start < position)
        & (position < end)
        & (column >= 0)
    )
    offsets = np.where(valid, position - start, 0).astype(np.int32)
    columns = np.where(valid, column, 0).astype(np.int32)
    return offsets, columns


def _reference_targets(prefill_ckpt, block_tables, num_reqs):
    """The served reference's `prefill_checkpoint_targets`."""
    offsets = prefill_ckpt[0].to(torch.int32)
    table = block_tables.reshape(num_reqs, -1)
    columns = prefill_ckpt[1].to(torch.int64).clamp(0, table.shape[1] - 1)
    blocks = torch.gather(table, 1, columns[:, None]).squeeze(1).to(torch.int32)
    blocks = torch.where(offsets > 0, blocks, torch.zeros_like(blocks))
    return offsets, blocks


def _requests(rng, num_reqs, block_size, unit):
    """Prefill chunks around the checkpoint rule's edges: unit-aligned and
    unaligned starts, chunk ends just past / on / before unit and block
    boundaries, short and long queries, decodes and idle rows."""
    num_computed = np.zeros(num_reqs, dtype=np.int64)
    num_scheduled = np.zeros(num_reqs, dtype=np.int64)
    for i in range(num_reqs):
        kind = rng.integers(0, 4)
        if kind == 0:
            start = int(rng.integers(0, 64)) * unit
        elif kind == 1:
            start = int(rng.integers(0, 64 * unit))
        elif kind == 2:
            start = int(rng.integers(0, 64)) * block_size
        else:
            start = 0
        end_kind = rng.integers(0, 4)
        if end_kind == 0:
            length = int(rng.integers(1, 8 * block_size))
        elif end_kind == 1:
            length = int(rng.integers(1, 8)) * unit + int(rng.integers(-2, 3))
        elif end_kind == 2:
            length = int(rng.integers(1, 4))  # decode / verify rows
        else:
            length = int(rng.integers(0, 2)) * int(rng.integers(1, 3 * unit))
        num_computed[i] = start
        num_scheduled[i] = max(length, 0)
    return num_computed, num_scheduled


@pytest.mark.parametrize(
    "block_size,unit", [(512, 256), (512, 512), (1024, 256), (256, 256)]
)
@pytest.mark.parametrize("seed", range(4))
def test_native_offsets_place_the_reference_checkpoints(block_size, unit, seed):
    rng = np.random.default_rng(seed)
    num_reqs = 64
    num_computed, num_scheduled = _requests(rng, num_reqs, block_size, unit)
    end = num_computed + num_scheduled

    ref_offsets, ref_columns = _reference_prefill_checkpoints(
        num_computed, num_scheduled, block_size, unit
    )
    assert ref_offsets.any(), "the workload must hold checkpoints"

    width = int(-(-end.max() // block_size)) + 2
    table = (
        torch.arange(num_reqs, dtype=torch.int32)[:, None] * 1000
        + torch.arange(width, dtype=torch.int32)[None, :]
        + 1
    )
    ref_off, ref_blk = _reference_targets(
        torch.from_numpy(np.stack([ref_offsets, ref_columns])),
        table.reshape(-1),
        num_reqs,
    )

    units = PrefillCheckpointUnits(
        hash_block_size=unit,
        cache_hit_alignment_tokens=unit,
        mamba_block_size=block_size,
        alignment=unit,
        drop_eagle_block=False,
        num_hash_lookahead_tokens=0,
    )
    offsets = np.full(num_reqs + 3, 7, dtype=np.int32)  # stale padded tail
    units.fill_offsets(offsets, end.astype(np.int32), num_scheduled.astype(np.int32))
    assert not offsets[num_reqs:].any()
    seq_lens = torch.from_numpy(end.astype(np.int32))
    state_cols = torch.where(
        seq_lens > 0, (seq_lens - 1) // block_size, torch.zeros_like(seq_lens)
    )
    ids = _gather_prefill_ckpt_ids(
        table, state_cols, torch.from_numpy(offsets[:num_reqs]), 0
    )
    got = prefill_checkpoint_of(
        NS(
            mamba_prefill_ckpt_offsets=torch.from_numpy(offsets),
            mamba_prefill_ckpt_indices=ids,
        ),
        num_reqs,
    )
    assert got is not None
    got_off, got_blk = got

    np.testing.assert_array_equal(offsets[:num_reqs], ref_offsets)
    assert torch.equal(got_off, ref_off)
    assert torch.equal(got_blk, ref_blk)
