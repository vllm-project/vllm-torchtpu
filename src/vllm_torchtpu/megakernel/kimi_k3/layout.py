# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Kimi-K3's unified pools at TP32 (the layout vLLM allocates with
``gdn_pool_layout`` and the Raiden connector moves).

24 pools, one per MLA layer (every fourth layer, and the last); pool ``p``
also holds KDA layers ``3p .. 3p + 2`` (the last pool none). A block is
``[128, 2, 640]`` bf16 (2560-byte rows; FP8 caches use :data:`FP8_LAYOUT`):

* an MLA page holds 256 tokens' latents, token ``t`` at ``[t // 2, t % 2]``
  (FP8: 512 tokens at ``[t // 4, t % 4]``), 576 lanes used (the 512-lane
  normalized latent, then the 64-lane rope part);
* a KDA state block holds a layer's state for this rank's 3 heads: rows 0-76
  the recurrent state (f32, ``[3, 128, 128]``), rows 77-80 the conv taps
  (bf16, ``[3, 3, 3, 128]``), heads in TP-rank order; rows 81-115 carry a
  fifteenth of the request's DSpark draft ring (``kernels.dspark.pack_ring``:
  the 69 blocks hold this rank's KV head's ring and its header), written with
  the state by a prefill that computes the ring. A PP8 prefill's last stage
  holds only 6 of those layers: the other 9 slots are in the last pool's pages
  at the request's state blocks (``pools.ring_pool_slots``).
"""

import dataclasses

from vllm_torchtpu.megakernel.layout import KVLayout, StateRegion

NUM_LAYERS = 93
MLA = tuple(i for i in range(NUM_LAYERS) if i % 4 == 3 or i == NUM_LAYERS - 1)
KDA = tuple(i for i in range(NUM_LAYERS) if i not in MLA)
KDA_HEADS = 3  # per rank at TP32
HEAD_DIM = 128
CONV_TAPS = 3
# The decoder's conv-history slots keep each (tap, q/k/v) group's KDA_HEADS
# heads in four rows: with a second-minor dimension of three, the slot bank's
# default device layout puts its layer axis second-minor, and XLA relayouts
# the whole bank into and out of the decode kernels every step.
CONV_HEAD_ROWS = 4

LAYOUT = KVLayout(
    block_shape=(128, 2, 640),
    dtype="bfloat16",
    tokens_per_block=256,
    tokens_per_row=2,
    entry_lanes=576,
    attention_layers=MLA,
    state_layers=KDA,
    state_regions=(
        StateRegion("recurrent", 0, 77, "float32"),
        StateRegion("conv", 77, 4, "bfloat16"),
        StateRegion("draft", 81, 35, "bfloat16"),
    ),
)


FP8_LAYOUT = dataclasses.replace(
    LAYOUT,
    block_shape=(128, 4, 640),
    dtype="float8_e4m3fn",
    tokens_per_block=512,
    tokens_per_row=4,
)


def cache_layout(dtype: str = "auto") -> KVLayout:
    """The physical contract selected by vLLM's cache dtype.

    FP8 doubles tokens per page, preserving the 2560-byte physical row and
    every FP32/BF16 state region. Cache latents use E4M3FN with scale one.
    """
    dtype = str(dtype).removeprefix("torch.")
    if dtype in ("auto", "bfloat16"):
        return LAYOUT
    if dtype in ("fp8", "fp8_e4m3", "float8_e4m3fn"):
        return FP8_LAYOUT
    raise NotImplementedError(
        f"K3 cache dtype {dtype!r} is unsupported; use auto/bfloat16 or fp8/fp8_e4m3"
    )


STAGE_SPLIT = 4  # decode blocks per block of a prefill pipeline stage


def stage_cache_layout(
    dtype: str, attention_layers: tuple[int, ...], state_layers: tuple[int, ...]
) -> KVLayout:
    """The pools of a prefill pipeline stage holding ``attention_layers`` and
    ``state_layers``: a block is :data:`STAGE_SPLIT` of :func:`cache_layout`'s
    blocks, one after another, each in the decode layout -- an MLA page of
    that many consecutive decode pages; a KDA state block of the core's head
    shards, those of TP32 ranks ``4 c .. 4 c + 3`` on stage core ``c``
    (``state_regions`` describe one of them)."""
    base = cache_layout(dtype)
    rows, *rest = base.block_shape
    return dataclasses.replace(
        base,
        block_shape=(STAGE_SPLIT * rows, *rest),
        tokens_per_block=STAGE_SPLIT * base.tokens_per_block,
        attention_layers=tuple(attention_layers),
        state_layers=tuple(state_layers),
    )


# The prefill's pipeline depths and their stages' layers (``[first, last)``):
# whole 4-layer groups per stage, the last stage one group short for layer 92
# and the logits.
STAGE_LAYERS = ((0, 24), (24, 48), (48, 72), (72, 93))
PIPELINE_STAGE_LAYERS = {
    4: STAGE_LAYERS,
    8: tuple((12 * s, 12 * s + 12) for s in range(7)) + ((84, 93),),
}

# The DSpark ring's slots: the draft rows of the last 15 KDA layers' state
# blocks (``kernels.dspark.pack_ring``). A prefill whose last pipeline stage
# holds only some of those layers (PP8: 84..90 of 72..90) keeps the other
# slots in the pool of the last MLA layer (92), which holds no KDA layer: its
# pages at a request's state block ids are free. Ring slot j < pool slots is
# at rows DRAFT_ROWS * (j // 3) of that pool's page at the state block of the
# j % 3-th held ring layer (the block of KDA group j % 3, as for slot j).
RING_STATE_LAYERS = 15
RING_POOL_LAYER = LAYOUT.attention_layers[-1]
RING_POOL_PAGES = 3


def ring_pool_rows(pool_slots: int) -> int:
    """Rows of each pool page the ring's ``pool_slots`` slots take."""
    return -(-int(pool_slots) // RING_POOL_PAGES) * LAYOUT.region("draft").rows


def ring_pool_slots(
    last_stage_kda_layers: int, ring_slots: int = RING_STATE_LAYERS
) -> int:
    """Ring slots in the last MLA layer's pool when a prefill's last stage
    holds ``last_stage_kda_layers`` KDA layers: 0 when it holds all
    ``ring_slots`` ring layers (PP4, no pipeline)."""
    held = min(int(last_stage_kda_layers), int(ring_slots))
    slots = int(ring_slots) - held
    if slots and (
        held < RING_POOL_PAGES or ring_pool_rows(slots) > LAYOUT.block_shape[0]
    ):
        raise NotImplementedError(
            f"the DSpark ring's {slots} slots do not fit the last MLA layer's pool "
            f"with {held} ring layers on the last stage"
        )
    return slots


def stage_ring_pool_slots(stages: int) -> int:
    """:func:`ring_pool_slots` of a ``stages``-deep prefill (0 without a
    pipeline)."""
    if stages <= 1 or stages not in PIPELINE_STAGE_LAYERS:
        return 0
    first, last = PIPELINE_STAGE_LAYERS[stages][-1]
    kda = sum(1 for layer in LAYOUT.state_layers if first <= layer < last)
    return ring_pool_slots(kda)


def ring_pool_pages(pool_slots: int) -> list[list[int]]:
    """Per pool page ``g`` (the block of held ring layer ``g``), the ring
    slots it holds, in row order."""
    return [
        list(range(g, pool_slots, RING_POOL_PAGES))
        for g in range(min(RING_POOL_PAGES, pool_slots))
    ]
