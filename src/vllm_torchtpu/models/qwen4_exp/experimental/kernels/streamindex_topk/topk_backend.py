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

# Provenance: model-owned copy of
# src/vllm_torchtpu/kernels/deepseek_v4/streamindex_topk/topk_backend.py
#   (reference at 33ee547ba947, Qwen3.8 changes through
#   835bba505d66098e33845352b67e3b3830c4e275).
#   Owned by models/qwen4_exp from this copy on.
"""Static selection backends for StreamIndex's score-buffer contract."""

from dataclasses import dataclass
from typing import ClassVar, Protocol

import jax

from ...kernels.sparsecore_topk import (
    sparsecore_topk,
)


class TopKBackend(Protocol):
    """Select exact winners from i32 buffers containing IEEE float32 score bits.

    Only columns below each row length are eligible; -inf marks invalid scores.
    Return i32 column IDs, with valid winners packed before a -1 suffix. Winner
    order is unspecified; threshold ties may choose any eligible tied IDs. Optional
    scores use the same i32 float32-bit representation, with -inf padding.
    Backends own any input reinterpretation, hardware eligibility and tiling.
    Implementations must be hashable because they are static JIT arguments.
    """

    overlaps_scoring: ClassVar[bool]

    def select(
        self,
        score_bits: jax.Array,
        k: int,
        row_lengths: jax.Array,
        *,
        scheduling_group_id: int | None,
        return_scores: bool,
        live_rows: int | None = None,
    ) -> jax.Array | tuple[jax.Array, jax.Array]: ...


@dataclass(frozen=True)
class SparseCoreTopK:
    """The original selector, including its score/next-chunk overlap schedule.

    ``bounded_copy`` copies only each row's live prefix of the score buffer
    (see ``sparsecore_topk``); same winners.

    ``inline`` traces ``sparsecore_topk`` into the caller's computation instead
    of a nested jit. XLA legalizes scheduling groups before it inlines nested
    calls and drops a group whose members sit in different computations, so a
    group pairing the top-k with the caller's ops needs it.
    """

    overlaps_scoring: ClassVar[bool] = True
    bounded_copy: bool = False
    inline: bool = False

    def select(
        self,
        score_bits: jax.Array,
        k: int,
        row_lengths: jax.Array,
        *,
        scheduling_group_id: int | None,
        return_scores: bool,
        live_rows: int | None = None,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        select = sparsecore_topk.__wrapped__ if self.inline else sparsecore_topk
        return select(
            score_bits,
            k,
            row_lengths=row_lengths,
            write_empty_rows=True,
            scheduling_group_id=scheduling_group_id,
            return_scores=return_scores,
            bounded_copy=self.bounded_copy,
            **({"live_rows": live_rows} if live_rows is not None else {}),
        )
