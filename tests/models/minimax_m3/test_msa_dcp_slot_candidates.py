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
"""`msa_dcp.decode_candidates_packed` (TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS)
against `pack_candidates(*local_candidates(...))` bit for bit and against a
NumPy top-k, in Pallas interpret mode: decode row counts (partial last
blocks, several blocks), ranks, slot-list depths down to 1 (many passes),
coarse scores (many ties), rows that see fewer blocks than topk or none,
garbage (NaN / inf) past every row's context, and picks crowded into one
column slot; each with the served picks and with `sentinel` (the c32 split
layer's)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_select

BLOCK_SIZE = 128
TOPK = 16


def _reference(scores, pos, *, init_blocks, local_blocks, rank, dcp):
    num_cols = scores.shape[1]
    blocks = np.arange(num_cols)[None] * dcp + rank
    nv = (pos.astype(np.int64) // BLOCK_SIZE + 1)[:, None]
    visible = blocks < nv
    s = np.where(visible, scores, -np.inf)
    s = np.where(
        visible & (blocks >= nv - local_blocks), msa_select._FORCED_LOCAL_SCORE, s
    )
    s = np.where(visible & (blocks < init_blocks), msa_select._FORCED_INIT_SCORE, s)
    order = np.argsort(-s, axis=1, kind="stable")[:, :TOPK]
    picked = np.take_along_axis(s, order, axis=1).astype(np.float32)
    ids = np.where(picked > -np.inf, order * dcp + rank, -1)
    return np.concatenate([picked, ids.astype(np.float32)], axis=1)


def _inputs(num_rows, num_cols, *, dcp, seed, crowd=False):
    rng = np.random.default_rng(seed)
    # A coarse grid (many exact ties) without -0.0: the old kernel returns
    # max() of equal +0 / -0 scores, whose sign the slot lists do not track
    # (block-max index scores never are -0: the MXU sums from +0).
    scores = (np.round(rng.standard_normal((num_rows, num_cols)) * 4) / 4).astype(
        np.float32
    ) + np.float32(0)
    if crowd:
        # Every row's best scores sit in one column slot (column mod 32).
        slot = rng.integers(0, 32, (num_rows, 1))
        scores = np.where(np.arange(num_cols)[None] % 32 == slot, scores + 10, scores)
    top = num_cols * dcp * BLOCK_SIZE
    # Decode contexts: mostly short, some long, a few past the columns.
    pos = rng.integers(0, top // 4, num_rows)
    pos[::7] = rng.integers(top // 2, top + 4 * BLOCK_SIZE, len(pos[::7]))
    pos[:4] = [0, BLOCK_SIZE, 5 * BLOCK_SIZE, 17 * BLOCK_SIZE]
    pos[4] = -1  # sees no block
    pos = pos.astype(np.int32)
    visible_cols = -(-(pos // BLOCK_SIZE + 1) // dcp)
    garbage = np.arange(num_cols)[None] >= visible_cols[:, None] + 1
    scores = np.where(garbage & (np.arange(num_cols) % 3 == 0)[None], np.nan, scores)
    scores = np.where(garbage & (np.arange(num_cols) % 3 == 1)[None], np.inf, scores)
    return scores, pos


def _sentinel_packed(scores, pos, *, depth, pair, rank, **kw):
    """`decode_candidates_packed`'s call with `_slot_candidates_kernel` sentinel."""
    num_rows, num_cols = scores.shape
    parts = msa_dcp.decode_candidates_parts(
        num_rows, num_cols, block_size=BLOCK_SIZE, topk=TOPK, depth=depth, pair=pair,
        sentinel=True, **kw,
    )
    p = np.full((1, parts["pos_lanes"]), -BLOCK_SIZE, np.int32)
    p[0, :num_rows] = pos
    return pl.pallas_call(
        parts["kern"],
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct((num_rows, 2 * TOPK), jnp.float32),
        scratch_shapes=list(parts["scratch"]),
        interpret=True,
    )(msa_dcp.rank_array(rank), jnp.asarray(p), jnp.asarray(scores))


def _both(scores, pos, depth, pair=2, sentinel=False, **kw):
    s = jnp.asarray(scores[:, None, :])
    p = jnp.asarray(pos)
    if sentinel:
        got = _sentinel_packed(scores, pos, depth=depth, pair=pair, **kw)
    else:
        got = msa_dcp.decode_candidates_packed(
            s,
            p,
            block_size=BLOCK_SIZE,
            topk=TOPK,
            depth=depth,
            pair=pair,
            interpret=True,
            **kw,
        )
    base = msa_dcp.pack_candidates(
        *msa_dcp.local_candidates(
            s, p, block_size=BLOCK_SIZE, topk=TOPK, interpret=True, **kw
        )
    )
    return np.asarray(got), np.asarray(base)


@pytest.mark.parametrize(
    "num_rows,num_cols,depth,crowd",
    [
        (96, 256, 4, False),  # c48 T48 (G=2): one partial block
        (192, 256, 4, False),  # c48 T96: one full + one partial block
        (256, 384, 4, False),  # c48/c64 T128: two full blocks
        (136, 128, 4, True),  # crowded slot: further passes
        (64, 256, 1, False),  # depth 1: a pass per pick
        (200, 256, 2, True),
    ],
)
@pytest.mark.parametrize("rank,dcp", [(0, 4), (3, 4), (1, 2)])
@pytest.mark.parametrize("sentinel", [False, True])
def test_slot_candidates_bitwise(num_rows, num_cols, depth, crowd, rank, dcp, sentinel):
    scores, pos = _inputs(
        num_rows, num_cols, dcp=dcp, seed=num_rows + num_cols + rank, crowd=crowd
    )
    kw = dict(init_blocks=1, local_blocks=2, rank=rank, dcp=dcp)
    got, base = _both(scores, pos, depth, sentinel=sentinel, **kw)
    want = _reference(scores, pos, **kw)
    np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("pair", [1, 2])
@pytest.mark.parametrize("sentinel", [False, True])
def test_slot_candidates_block_pairs(pair, sentinel):
    """Blocks picking alone or in pairs, with an odd block count."""
    scores, pos = _inputs(300, 256, dcp=4, seed=11, crowd=True)
    kw = dict(init_blocks=1, local_blocks=2, rank=1, dcp=4)
    got, base = _both(scores, pos, 3, pair=pair, sentinel=sentinel, **kw)
    np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))


@pytest.mark.parametrize("sentinel", [False, True])
def test_slot_candidates_all_equal_scores(sentinel):
    """All-equal scores: picks are the lowest blocks; one slot list per
    column mod 32 runs out after `depth` picks of its slot."""
    scores = np.zeros((40, 256), np.float32)
    pos = np.full((40,), 256 * 4 * BLOCK_SIZE - 1, np.int32)
    pos[1::2] = 9 * 4 * BLOCK_SIZE
    kw = dict(init_blocks=0, local_blocks=0, rank=2, dcp=4)
    for depth in (1, 3):
        got, base = _both(scores, pos, depth, sentinel=sentinel, **kw)
        np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))


@pytest.mark.parametrize("sentinel", [False, True])
def test_reference_catches_a_wrong_order(sentinel):
    """Control: the bitwise comparison sees the picks of a row reversed."""
    scores, pos = _inputs(96, 256, dcp=4, seed=3)
    kw = dict(init_blocks=1, local_blocks=2, rank=0, dcp=4)
    got, base = _both(scores, pos, 4, sentinel=sentinel, **kw)
    assert not np.array_equal(got[:, TOPK - 1 :: -1], base[:, :TOPK])


@pytest.mark.parametrize("num_rows,num_cols,rank,dcp,loop_blocks,sentinel,scores_vmem", [
    (64, 256, 5, 8, False, False, False), (128, 384, 2, 8, False, False, False), (96, 256, 1, 2, False, False, False),
    (256, 256, 3, 8, True, False, False), (384, 384, 6, 8, True, False, False),  # T64 / T96: the blocks in a loop
    (64, 256, 5, 8, False, True, False), (96, 256, 1, 2, False, True, False),  # c32 split: sentinel
    (256, 384, 2, 8, False, True, True), (384, 384, 6, 8, True, True, True),  # c32 split: the scores in VMEM
])
def test_candidates_parts_in_parent(num_rows, num_cols, rank, dcp, loop_blocks, sentinel, scores_vmem):
    """decode_candidates_parts run as an MKB stage (stage.run, scratch in run_scoped, output copied to HBM) =
    decode_candidates_packed, bit for bit (c32 split: vrank = lane * 2 + dcp rank, vdcp = 8), with the blocks
    unrolled in pairs or in a loop (loop_blocks), the served or the sentinel picks, the scores in HBM or VMEM
    (scores_vmem)."""
    _check_parts_in_parent(num_rows, num_cols, rank, dcp, loop_blocks, sentinel, scores_vmem, scores_vmem)


@pytest.mark.parametrize("num_rows", [192, 320])
def test_candidates_parts_vmem_scores_partial_blocks(num_rows):
    """ws_period at T48 / T80: sentinel picks on VMEM scores with a partial last block, so the chunks are copied
    (scores_in_vmem off) from VMEM."""
    _check_parts_in_parent(num_rows, 384, 3, 8, False, True, False, True)


def _check_parts_in_parent(num_rows, num_cols, rank, dcp, loop_blocks, sentinel, scores_vmem, vmem_operand):
    from vllm_torchtpu.kernels.experimental.mkb import stage

    scores, pos = _inputs(num_rows, num_cols, dcp=dcp, seed=num_rows + rank)
    kw = dict(block_size=BLOCK_SIZE, topk=TOPK, init_blocks=1, local_blocks=4, dcp=dcp, depth=6)
    want = msa_dcp.decode_candidates_packed(jnp.asarray(scores[:, None, :]), jnp.asarray(pos), rank=rank,
                                            interpret=True, **kw)
    parts = msa_dcp.decode_candidates_parts(num_rows, num_cols, loop_blocks=loop_blocks, sentinel=sentinel,
                                            scores_in_vmem=scores_vmem, **kw)
    p = np.full((1, parts["pos_lanes"]), -BLOCK_SIZE, np.int32)
    p[0, :num_rows] = pos

    def parent(rank_ref, pos_ref, s_ref, out_ref):
        stage.run(parts["kern"], [pos_ref, s_ref], [stage.ToVmem(out_ref)], parts["scratch"], lead=(rank_ref,))

    got = pl.pallas_call(
        parent,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM), pl.BlockSpec(memory_space=pltpu.VMEM),
                  pl.BlockSpec(memory_space=pltpu.VMEM if vmem_operand else pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((num_rows, 2 * TOPK), jnp.float32),
        interpret=True,
    )(jnp.asarray([rank], jnp.int32), jnp.asarray(p), jnp.asarray(scores))
    np.testing.assert_array_equal(np.asarray(got).view(np.uint32), np.asarray(want).view(np.uint32))
