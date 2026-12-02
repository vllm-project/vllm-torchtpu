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
"""The draft vocabulary of the in-kernel draft heads (VLLM_TPU_DRAFT_VOCAB).

A greedy draft head that scores a subset of the vocabulary streams only that subset's
lm_head columns. The target verifies every drafted token over the full vocabulary, so
the subset changes which tokens can be drafted (acceptance), never the output.

The subset is the `size - TAIL` lowest token ids and the vocabulary's last `TAIL` ids.
Byte-level BPE vocabularies number their tokens in merge order, most frequent merges
first, and append the added chat / thinking / tool-call tokens at the end, which the
tail keeps (it may also hold vocabulary padding ids, which are never drafted). Rank `r` of `R` scores the ids `ids[r * size // R : (r + 1) * size // R]`.
"""

from __future__ import annotations

import numpy as np

TAIL = 512
LANES = 128  # the greedy head's column blocks are 128-column multiples


def draft_vocab_ids(vocab: int, size: int, ranks: int) -> np.ndarray | None:
    """Sorted int32 `[size]` target token ids the draft heads score; None at size 0."""
    if size == 0:
        return None
    if size % (ranks * LANES) or not TAIL < size < vocab:
        raise ValueError(
            f"VLLM_TPU_DRAFT_VOCAB={size}: needs a multiple of {ranks * LANES} "
            f"between {TAIL} and the vocabulary ({vocab})"
        )
    return np.concatenate(
        [np.arange(size - TAIL), np.arange(vocab - TAIL, vocab)]
    ).astype(np.int32)
