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
"""Byte round trip of a request-owned DSpark draft load.

A DCP producer writes a request's draft K/V with `cp_draft_attention`; its
pages are lowered (`lower_request_owned_draft_spans`, re-addressed for the
owner's rotated units by `_rotate_owned_draft_units`) and copied span by span
into the decode's owner slab bases. Every decode rank must then hold exactly
the bytes the decode's own `cp_draft_attention` write of the same K/V puts at
the request's engine blocks (`dflash.draft_kv_tp_split`, `owner_slab_rows`).
"""

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer.raiden import byte_spans as bs
from vllm_torchtpu.distributed.kv_transfer.raiden.tags import owner_draft_tag
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    _rotate_owned_draft_units,
)
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    owner_slab_rows,
)

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

TP = 8  # decode TP = producer DCP = destination units
HEADS = 4  # draft KV heads
HEAD_RANKS = TP // HEADS
BLOCK = 128
D = 128
SPLIT = HEAD_RANKS * 2  # fp8: packing 4 -> split = head_ranks * 2


def _bytes(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


@pytest.mark.parametrize("num_tokens", [1000, 128 * 8 * 2 + 77])
@pytest.mark.parametrize("owner", [0, 3, 7])
def test_dcp_producer_draft_lands_as_the_decode_writes_it(num_tokens, owner):
    from vllm_torchtpu.layers.adapter import cp_draft_attention as cda

    rng = np.random.default_rng(owner * 7 + num_tokens)
    kw = dict(k_scale=0.05, v_scale=0.04, interpret=True)
    keys = [jnp.asarray(rng.standard_normal((num_tokens, 1, D)), jnp.bfloat16)
            for _ in range(HEADS)]  # fmt: skip
    vals = [jnp.asarray(rng.standard_normal((num_tokens, 1, D)), jnp.bfloat16)
            for _ in range(HEADS)]  # fmt: skip
    seq = jnp.asarray([num_tokens], jnp.int32)
    cu = jnp.asarray([0, num_tokens], jnp.int32)

    # Producer: DCP TP, scheduler block j covers global blocks j*TP .. j*TP+TP-1.
    sched = -(-num_tokens // (BLOCK * TP))
    p_blocks = sched + 3
    p_ids = list(range(2, 2 + sched))
    p_shape = tuple(PallasAttentionBackend.get_kv_cache_shape(
        p_blocks, BLOCK, TP // HEAD_RANKS, D, torch.float8_e4m3fn))  # fmt: skip
    p_tables = jnp.asarray([p_ids], jnp.int32)
    p_pages = {}
    for r in range(TP):
        cache = cda.write_kv(
            jnp.zeros(p_shape, jnp.float8_e4m3fn), keys[r // HEAD_RANKS],
            vals[r // HEAD_RANKS], seq, p_tables, cu, dcp=TP,
            head_ranks=HEAD_RANKS, rank=jnp.int32(r), **kw,
        )  # fmt: skip
        p_pages[r] = _bytes(cache).reshape(p_blocks, -1)
    live = p_pages[0].shape[1]

    # Decode: owner-local pages of the owner's slab; engine block = owner*bpr + j.
    pages = -(-num_tokens // BLOCK)
    bpr = pages + 4
    local = [int(x) for x in 1 + rng.permutation(bpr - 1)[:pages]]
    assert len(set(local)) == pages
    engine = [owner * bpr + j for j in local]
    d_shape = tuple(
        PallasAttentionBackend.get_kv_cache_shape(
            bpr * TP, BLOCK // SPLIT, SPLIT // HEAD_RANKS, D, torch.float8_e4m3fn
        )
    )
    rows = owner_slab_rows(torch.tensor([engine]), bpr, TP).numpy()
    want = {}
    for r in range(TP):
        cache = cda.write_kv(
            jnp.zeros(d_shape, jnp.float8_e4m3fn), keys[r // HEAD_RANKS],
            vals[r // HEAD_RANKS], seq, jnp.asarray(rows, jnp.int32), cu,
            dcp=SPLIT, head_ranks=HEAD_RANKS, rank=jnp.int32(r), **kw,
        )  # fmt: skip
        want[r] = _bytes(cache).reshape(bpr, TP, -1)  # base [bpr, parts, page]
    dst_live = want[0].shape[2]

    # Transfer: each producer rank's spans, rotated for the owner; units
    # [units[(owner + k) % TP] for k] (`_stage3_owned_dst_units`); the draft
    # part's destination blocks are the owner-local pages.
    got = {r: np.zeros_like(want[r]) for r in range(TP)}
    tag = owner_draft_tag("mm3.draft.l60", owner)
    for r in range(TP):
        reg = bs.lower_request_owned_draft_spans(
            tag=tag, num_tokens=num_tokens, page_tokens=BLOCK, src_dcp_size=TP,
            transfer_rank=r, head_ranks=HEAD_RANKS, split=SPLIT,
            live_bytes_per_block=live, block_ids=p_ids, unit_base=1,
        )  # fmt: skip
        reg = _rotate_owned_draft_units(reg, TP)
        for s in reg.spans:
            unit = (owner + int(s.dst_unit_ordinal)) % TP
            src = p_pages[r][reg.block_ids[s.src_block_ordinal]]
            chunk = src[s.src_offset_bytes : s.src_offset_bytes + s.size_bytes]
            index, off = divmod(int(s.dst_offset_bytes), dst_live)
            assert off + s.size_bytes <= dst_live
            got[unit][local[index], owner, off : off + s.size_bytes] = chunk

    for r in range(TP):
        mine = want[r][:, owner]
        assert mine[local].any()
        for i, j in enumerate(local):
            np.testing.assert_array_equal(
                got[r][j, owner], mine[j], err_msg=f"rank {r} page {i} (local {j})"
            )
        # Nothing lands outside the owner's slab.
        others = [o for o in range(TP) if o != owner]
        assert not got[r][:, others].any()
