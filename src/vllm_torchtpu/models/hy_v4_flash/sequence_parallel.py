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
"""Sequence parallelism for Hy4-Flash's iHC streams.

Each layer keeps `hc` residual streams, `[T, hc * d]` bf16, and mixes them
twice (`models/hy_v4_flash/kernels/hc.py`): it adds the block output, computes the
gates and reduces the streams to the next block's input. Every TP rank used
to do that for every token, reading and writing all the streams: on a v6e-8,
34.5 us per mix at 1,024 tokens, 2.8 ms of a 40 ms step.

With `Settings.sequence_parallel`, in a step of at least `MIN_TOKENS` tokens
whose rows the ring splits (`PallasAllReduce.splits_rows`), each rank keeps
the streams of its `T / n` tokens only. The attention and MLP outputs are
reduce-scattered instead of all-reduced, the mixes, the Engram updates and
the final `HCHead` run on the rank's tokens, and each mix's output (the
next block's input) and the model's output are all-gathered. The ring's two
phases move the same bytes as its all-reduce. The sums round in a different
order than the all-reduce's (each row block runs its own ring), so outputs
differ in the last bits. A MoE layer routes its own tokens before the
all-gather, and the gather carries the routing along (`gather_with`). Where
a prefill request scores its IndexPool groups, each rank selects the prefill
tokens of its own rows only, and the ranks gather the selections
(`row_ranges`, `gather_selected_rows`).

`rows` holds the decision for the forward it wraps, while it is traced.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch
from vllm.distributed import tensor_model_parallel_all_reduce

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.models.hy_v4_flash.all_reduce import (
    PallasAllReduce,
    installed_pallas_all_reduce,
)

# The fewest tokens of a step that splits the streams: below, on a v6e-8, the
# mixes cost about what the extra collective launches do.
MIN_TOKENS = 512

_active = False
# This rank's two row blocks (`[2]` int32), once per traced forward.
_row_blocks: torch.Tensor | None = None
# Rows of the probe tensor whose `take` gives the blocks: a bf16 tile.
_PROBE_ROWS = 16


def enabled(sequence_parallel: bool, num_tokens: int, hidden_size: int) -> bool:
    """Whether a step of `num_tokens` tokens splits the streams, given
    `Settings.sequence_parallel`. A branch on the token count: each side gets
    its own trace."""
    if not sequence_parallel or num_tokens < MIN_TOKENS:
        return False
    impl = installed_pallas_all_reduce()
    if impl is None or not impl.splits_rows(num_tokens, hidden_size):
        return False
    return shape_variants.can_branch_on_token_count()


@contextlib.contextmanager
def rows(split: bool) -> Iterator[None]:
    """While tracing the layers of a forward: whether they split the
    streams."""
    global _active, _row_blocks
    previous, _active = _active, split
    blocks, _row_blocks = _row_blocks, None
    try:
        yield
    finally:
        _active, _row_blocks = previous, blocks


def active() -> bool:
    """Whether the forward being traced splits the streams."""
    return _active


def _impl() -> PallasAllReduce:
    impl = installed_pallas_all_reduce()
    assert impl is not None
    return impl


def ranks() -> int:
    """The ranks that the split streams span."""
    return _impl().size


def reduce(out: torch.Tensor) -> torch.Tensor:
    """A block's partial output `[T, d]` summed over the TP group: this
    rank's rows of the sum when the streams are split."""
    if not _active:
        return tensor_model_parallel_all_reduce(out)
    return _impl().reduce_scatter(out)


def reduce_gated_output(
    attn: torch.Tensor,
    x: torch.Tensor,
    w_uv: torch.Tensor,
    w_gate: torch.Tensor,
    w_o: torch.Tensor,
) -> torch.Tensor | None:
    """`reduce` of a gated MLA layer's output (`kernels/mla/gated_output.py`)
    while the streams are split, computed in the reduce-scatter's kernel in
    the order the ring adds the rows, so the output's computation runs while
    the ring's sums cross the links; None in steps too small for it to pay
    (`PallasAllReduce.gated_output_reduce_scatter`)."""
    assert _active
    return _impl().gated_output_reduce_scatter(attn, x, w_uv, w_gate, w_o)


def gather(x: torch.Tensor) -> torch.Tensor:
    """Every rank's rows of a mix's output, when the streams are split."""
    return _impl().all_gather(x) if _active else x


def gather_with(
    x: torch.Tensor, rider: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`gather` of `x` and of `rider`, a tensor of the same rows (its width a
    multiple of 128), in one collective."""
    return _impl().all_gather_with(x, rider) if _active else (x, rider)


def take(x: torch.Tensor) -> torch.Tensor:
    """This rank's rows of `x` `[T, ...]`, when the streams are split."""
    return _impl().take_rows(x) if _active else x


def row_ranges(num_tokens: int, device: torch.device) -> torch.Tensor:
    """`[4]` int32 `lo, hi` of the two row ranges of a `num_tokens`-token
    step that this rank keeps (`take`), when the streams are split."""
    global _row_blocks
    assert _active
    n = _impl().size
    if _row_blocks is None:
        # Row `r` of the probe holds its block `r // _PROBE_ROWS`; this
        # rank's rows of it name its blocks.
        block = torch.arange(2 * n * _PROBE_ROWS, device=device) // _PROBE_ROWS
        probe = block.to(torch.bfloat16)[:, None].expand(-1, 128).contiguous()
        _row_blocks = take(probe)[::_PROBE_ROWS, 0].to(torch.int32)
    height = num_tokens // (2 * n)
    lo = _row_blocks * height
    return torch.stack([lo, lo + height], dim=1).reshape(4)


def gather_selected_rows(words: torch.Tensor, split: torch.Tensor) -> torch.Tensor:
    """The IndexPool's `[T, 1, W]` int32 words with every rank's own rows
    (`row_ranges`) gathered where the ranks selected only those (`split`,
    `[1]` int32, is above 0); else the rank's words, which hold every row."""
    assert _active
    return _impl().gather_own_rows_if(words, split)
