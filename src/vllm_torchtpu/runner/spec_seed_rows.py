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
"""Seed-copy sources of speculative mamba crossings in one compiled program
(`SharedFeatures.spec_seed_rows_compiled`).

Under speculative decoding a crossing seeds the request's new state block
from the checkpoint it resumes from, picked by its device-resident read
offset. With the feature on, the runner stages every crossing of a pool-buffer
set as one row (`spec_row`), pads the rows to the seed-copy bucket ladder
(`pack_rows`), uploads them once and selects + fans out the sources in one
program (`spec_seed_rows_impl`). `packed_shape` is the one place that maps a
ladder length to the uploaded shape, for the step and for the warm-up.
"""

from __future__ import annotations

import torch

from vllm_torchtpu.runner.gdn_two_slot import seeded_codes, start_block

# Columns of a row before the checkpoint blocks: state source block, new-owner
# flag, valid flag, destination block.
_HEAD_COLUMNS = 4


def spec_row(src: int, new_owner: bool, dst: int, ckpts: list[int]) -> list[int]:
    """One crossing's row of `spec_seed_rows_impl`'s `packed` input."""
    return [src, int(new_owner), 1, dst, *ckpts]


def packed_shape(out_len: int, split: int, window: int) -> tuple[int, int]:
    """Shape of the `packed` rows for `out_len` copies on the seed-copy bucket
    ladder: `ceil(out_len / split)` rows, so `(rows, out_len)` sits 1-to-1 on
    the ladder, of `4 + window` columns."""
    return (out_len + split - 1) // split, _HEAD_COLUMNS + window


def expand_pool_split(x: torch.Tensor, split: int) -> torch.Tensor:
    """Fan each manager block id along the last dim out to ``split``
    consecutive pool block ids."""
    if split <= 1:
        return x
    j = torch.arange(split, dtype=x.dtype, device=x.device)
    return (x.unsqueeze(-1) * split + j).flatten(-2)


def pack_rows(
    rows: list[list[int]], out_len: int, split: int, window: int
) -> torch.Tensor:
    """CPU int64 `packed` input for `rows`, padded to `packed_shape` with rows
    that come out as (0, 0) null-block self-copies."""
    num_rows, _ = packed_shape(out_len, split, window)
    pad = [0, 1, 0, 0] + [0] * window
    return torch.tensor(rows + [pad] * (num_rows - len(rows)), dtype=torch.long)


def spec_seed_rows_impl(
    read_offsets: torch.Tensor,
    packed: torch.Tensor,
    split: int,
    out_len: int,
    two_slot: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Seed-copy (src, dst) pool rows for a step's speculative crossings.

    `packed` is int64 [B, 4 + window], one row per crossing: state source block,
    new-owner flag, valid flag (0 on bucket padding), destination block, then the
    pre-crossing group's checkpoint blocks. The source is the checkpoint the
    request resumes from, picked by its device-resident read offset (checkpoint 0
    for a new owner: a recycled source block can carry another request's offset).
    Each manager block fans out to `split` consecutive pool blocks, cut to
    `out_len` on the seed-copy bucket ladder (`packed_shape` gives at least
    `out_len` of them); padding rows become (0, 0) null-block self-copies.

    The source rule (clamp, new-owner checkpoint 0) is the one of the eager
    selection, `TPUModelRunner._spec_seed_sources`. With `two_slot` (two-slot
    GDN checkpoints) it picks the start block instead, and the program also
    returns each row's destination block and its seeded read code.
    """
    # Literal 4 (= _HEAD_COLUMNS): the graph reads no module global.
    state, dst, ckpt = packed[:, 0], packed[:, 3], packed[:, 4:]
    new_owner = packed[:, 1] != 0
    code = read_offsets[state]
    if two_slot:
        off = start_block(code).long()
    else:
        off = code.long().clamp(0, ckpt.shape[1] - 1)
    off = torch.where(new_owner, 0, off)
    src = ckpt.gather(1, off.unsqueeze(1)).squeeze(1)
    code_dst = dst
    valid = packed[:, 2] != 0
    if split > 1:
        src = expand_pool_split(src, split)
        dst = expand_pool_split(dst, split)
        valid = valid.unsqueeze(1).expand(-1, split).reshape(-1)
    src = torch.where(valid, src, 0).reshape(-1).to(torch.int32)
    dst = torch.where(valid, dst, 0).reshape(-1).to(torch.int32)
    if src.shape[0] > out_len:
        src = src[:out_len]
        dst = dst[:out_len]
    if two_slot:
        # Padding rows (new owners, destination 0) write code 0 to the null block.
        return src, dst, code_dst, seeded_codes(code, new_owner)
    return src, dst
