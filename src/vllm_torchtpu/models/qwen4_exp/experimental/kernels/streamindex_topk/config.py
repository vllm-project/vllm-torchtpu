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
# src/vllm_torchtpu/kernels/deepseek_v4/streamindex_topk/config.py
#   (reference at 33ee547ba947, Qwen3.8 changes through
#   21f940aaadb9d025bcb12fa675775fea3b9cf6be).
#   Owned by models/qwen4_exp from this copy on.
"""StreamIndex Top-K Configuration."""

import enum

# Scheduling-group ids are process-wide and shared by every kernel, including
# this model-owned copy: the compiler restarts the shared counter for every
# program it builds, and a private counter here would neither be reset nor
# stay disjoint from the shared ids. Re-exported so existing callers keep
# working.
from vllm_torchtpu.kernels.scheduling_groups import (
    MAX_IDS_PER_SLOT as MAX_IDS_PER_SLOT,
)
from vllm_torchtpu.kernels.scheduling_groups import (
    MAX_SCHEDULING_GROUP_SLOT as MAX_SCHEDULING_GROUP_SLOT,
)
from vllm_torchtpu.kernels.scheduling_groups import SLOT_ID_BASE as SLOT_ID_BASE
from vllm_torchtpu.kernels.scheduling_groups import (
    layer_scheduling_group_slot as layer_scheduling_group_slot,
)
from vllm_torchtpu.kernels.scheduling_groups import (
    reserve_scheduling_group_ids as reserve_scheduling_group_ids,
)
from vllm_torchtpu.kernels.scheduling_groups import (
    reset_scheduling_group_ids as reset_scheduling_group_ids,
)
from vllm_torchtpu.kernels.scheduling_groups import (
    slot_scheduling_group_ids as slot_scheduling_group_ids,
)


class MlaCase(enum.Enum):
    """Represents the different cases for MLA.

    - DECODE: Sequences are in decode-only mode (q_len = 1).
    - PREFILL: Sequences are in prefill-only mode (q_len > 1, static).
    - MIXED: Sequences can be a mix of prefill and decode (q_len > 1, dynamic).
    """

    DECODE = 0
    PREFILL = 1
    MIXED = 2

    @property
    def symbol(self):
        return {
            MlaCase.DECODE: "d",
            MlaCase.PREFILL: "p",
            MlaCase.MIXED: "m",
        }[self]


class KVLayout(enum.Enum):
    """Memory layout of the packed FP8 index KV cache.

    - HEAD_ALONG_SUBLANE: `[pages, page_size // packing, packing, width]`.
      Tokens live on the sublane dimension and the `head_dim` features live on
      the lane dimension. Because per-token quantization appends a UE8M0 scale
      byte after the `head_dim` FP8 bytes, `width` must be padded up to a
      multiple of the 128-lane register width. For `head_dim=128` that means 129
      useful bytes are stored in 256, i.e. **half of the HBM traffic is padding**
      and the kernel can never exceed ~0.5 of the HBM roofline.

    - SEQ_ALONG_LANE: `[pages, head_dim // packing + 1, packing, page_size]`.
      The sequence is packed along the lane dimension and `head_dim` lives on the
      sublane dimension, so the per-token scale only needs to grow the *sublane*
      count. One extra packed sublane group (`packing` rows, of which the first
      holds the UE8M0 scale) is enough, giving `head_dim + packing` bytes per
      token (132 instead of 256 for `head_dim=128`).

      This also makes the QK product the MXU-native `[n, d] x [d, m]` form and
      yields the per-token scales directly as a `[1, bkv_sz]` row vector, so the
      lane broadcast of the dequantization scale becomes free.
    """

    HEAD_ALONG_SUBLANE = 0
    SEQ_ALONG_LANE = 1

    @classmethod
    def parse(cls, value: "str | KVLayout | None") -> "KVLayout":
        """Parses a `KVLayout` from a case-insensitive string (or passes through)."""
        if value is None:
            return cls.HEAD_ALONG_SUBLANE
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        aliases = {
            "head_along_sublane": cls.HEAD_ALONG_SUBLANE,
            "seq_along_lane": cls.SEQ_ALONG_LANE,
            # Tolerate the common typo seen in flags/configs.
            "seq_alone_lane": cls.SEQ_ALONG_LANE,
        }
        if normalized not in aliases:
            raise ValueError(
                f"Unknown kv_layout {value!r}; expected one of {sorted(aliases)}."
            )
        return aliases[normalized]


# Default buffer_count for (DECODE, PREFILL, MIXED) cases.
# Determined from microbenchmarks for 8k/1k and 256k/1k.
DEFAULT_BUFFER_COUNT: tuple[int, int, int] = (4, 3, 3)


def num_chunks(num_tokens: int, chunk_tokens: int | None) -> int:
    """How many chunks the top-k pipeline cuts a `num_tokens` bucket into.

    One (an unpipelined pass) unless `chunk_tokens` divides `num_tokens` into
    at least two.
    """
    if chunk_tokens is None or num_tokens % chunk_tokens:
        return 1
    return num_tokens // chunk_tokens


def chunked_scheduling_group_slot(
    slot: int | None, num_tokens: int, chunk_tokens: int | None
) -> int | None:
    """`slot` if a `num_tokens` call is pipelined, else None.

    Only a pipelined call has scheduling groups, so only it needs its own
    slot. The slot is a static argument of the jitted kernel: passing one to
    an unpipelined call would split `jax.jit`'s trace cache by call site for
    nothing, and every layer would trace every unchunked bucket again.
    """
    return slot if num_chunks(num_tokens, chunk_tokens) > 1 else None


# Fixed per-layer ranges for the ragged prefill indexer without its early-exit
# cond (VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND), sharing the unified scheduling
# group slot space.
LAYER_SCHEDULING_GROUP_STRIDE = MAX_IDS_PER_SLOT


def layer_scheduling_group_base(key: str) -> int:
    """First scheduling-group id of the fixed range for layer ``key``."""
    return slot_scheduling_group_ids(layer_scheduling_group_slot(key), 1)
