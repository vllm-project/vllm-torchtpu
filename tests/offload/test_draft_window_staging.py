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
"""pp_draft_kv_window staging: side caches indexed per pair by their slot
(XLA and DMA programs), rows byte-identical to a per-block draft cache on
the window, zero pages elsewhere (CPU, DMA kernels in interpret mode)."""

import sys
from pathlib import Path

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
import torch

from vllm_torchtpu.core import draft_window as dw
from vllm_torchtpu.offload import raiden_staging as rs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "distributed"))

NUM_BLOCKS = 16
MAIN = [((NUM_BLOCKS, 16, 4, 512), "uint8"), ((NUM_BLOCKS, 17, 4, 128), "uint8")]
DRAFT_PAGE = (128, 1, 4, 128)  # head-major fp8 draft page (one 128-token block)
GEOM = dw.DraftWindowGeometry(
    window_tokens=256, block_tokens=128, align_tokens=256, max_live=1, finished=1
)  # 2 x 3 slots + zero + dump = 8 pages


def _rand(shape, dtype, rng):
    np_dtype = getattr(ml_dtypes, dtype, None) or np.dtype(dtype)
    n = int(np.prod(shape)) * np.dtype(np_dtype).itemsize
    return rng.integers(0, 256, size=(n,), dtype=np.uint8).view(np_dtype).reshape(shape)


def _pools(seed, draft_pages):
    rng = np.random.default_rng(seed)
    out = [_rand(s, d, rng) for s, d in MAIN]
    for _ in range(2):  # two draft layers
        out.append(_rand((draft_pages, *DRAFT_PAGE), "float8_e4m3fn", rng))
    return out


def _geoms(pools):
    return tuple(
        rs.PoolGeometry(shape=p.shape, dtype=str(p.dtype), itemsize=p.itemsize)
        for p in pools
    )


def _layout(pools, slot=True, dma=False):
    kw = dict(slot_pools=(2, 3), num_slot_pages=GEOM.num_pages) if slot else {}
    return rs.StagingLayout(
        num_blocks=NUM_BLOCKS, rows=8, pools=_geoms(pools), dma=dma, **kw
    )


def _bytes(x):
    return np.asarray(x).view(np.uint8).reshape(-1)


def test_slot_layout_keeps_the_row_and_changes_only_the_signature():
    full = _pools(0, NUM_BLOCKS)
    side = _pools(0, GEOM.num_pages)
    a, b = _layout(full, slot=False), _layout(side)
    assert (a.offsets, a.row_bytes, a.page_bytes) == (
        b.offsets,
        b.row_bytes,
        b.page_bytes,
    )
    assert a.signature() != b.signature()
    # A plain layout's signature is unchanged by the new (empty) fields.
    assert a == rs.StagingLayout(num_blocks=NUM_BLOCKS, rows=8, pools=_geoms(full))
    with pytest.raises(ValueError, match="whole blocks"):
        _layout(side, slot=False)
    with pytest.raises(ValueError, match="num_slot_pages"):
        rs.StagingLayout(
            num_blocks=NUM_BLOCKS, rows=8, pools=_geoms(side), slot_pools=(2,)
        )
    # DMA placement is the same for slot-indexed arrays.
    da, db = _layout(full, slot=False, dma=True), _layout(side, dma=True)
    assert da.dma_plan is not None and da.dma_plan == db.dma_plan


@pytest.mark.parametrize("dma", [False, True])
def test_pack_reads_slots_and_unpack_writes_them(dma):
    """Blocks 4 (slot 1) and 2 (slot 3) carry their slot's draft page, block
    9 (no slot) the zero page; the rows equal those of a per-block draft
    cache holding the same pages; unpack writes main pages by block and draft
    pages by the receiver's slots (dump for none)."""
    side = _pools(0, GEOM.num_pages)
    for p in side[2:]:
        p[GEOM.zero_slot] = 0
    slots = {4: 1, 2: 3}
    full = [p.copy() for p in side[:2]]
    for p in side[2:]:
        q = np.zeros((NUM_BLOCKS, *DRAFT_PAGE), p.dtype)
        for blk, s in slots.items():
            q[blk] = p[s]
        full.append(q)
    blocks = jnp.array([4, 9, 2, 4], jnp.int32)  # padded by repeating
    rows = jnp.array([5, 0, 3, 5], jnp.int32)
    pack_slots = jnp.array([1, GEOM.zero_slot, 3, 1], jnp.int32)
    lay_side, lay_full = _layout(side, dma=dma), _layout(full, slot=False, dma=dma)
    if dma:
        pack_s, unpack_s = rs.make_dma_programs(lay_side, interpret=True)
        pack_f, _ = rs.make_dma_programs(lay_full, interpret=True)
    else:
        pack_s, unpack_s = rs.make_pack_fn(lay_side), rs.make_unpack_fn(lay_side)
        pack_f = rs.make_pack_fn(lay_full)
    stg = jnp.zeros(lay_side.staging_shape, jnp.int8)
    got = pack_s(stg, [jnp.asarray(p) for p in side], blocks, rows, pack_slots)
    want = pack_f(stg, [jnp.asarray(p) for p in full], blocks, rows)
    np.testing.assert_array_equal(_bytes(got), _bytes(want))

    dst = _pools(1, GEOM.num_pages)
    before = [p.copy() for p in dst]
    dst_blocks = jnp.array([7, 8, 1, 7], jnp.int32)
    dst_slots = jnp.array([0, GEOM.dump_slot, 4, 0], jnp.int32)
    out = unpack_s([jnp.asarray(p) for p in dst], got, rows, dst_blocks, dst_slots)
    out = [np.asarray(o) for o in out]
    for i in range(2):
        for sb, db in ((4, 7), (9, 8), (2, 1)):
            np.testing.assert_array_equal(_bytes(out[i][db]), _bytes(side[i][sb]))
    for i in (2, 3):
        np.testing.assert_array_equal(_bytes(out[i][0]), _bytes(side[i][1]))
        np.testing.assert_array_equal(_bytes(out[i][4]), _bytes(side[i][3]))
        assert not _bytes(out[i][GEOM.dump_slot]).any()  # block 9's zero page
        for s in set(range(GEOM.num_pages)) - {0, 4, GEOM.dump_slot}:
            np.testing.assert_array_equal(_bytes(out[i][s]), _bytes(before[i][s]))


def _torch_programs(layout):
    """The XLA programs over byte views of torch tensors (as the torch_tpu
    programs), taking the optional slot operand."""

    def to_jax(t):
        name = str(t.dtype).removeprefix("torch.")
        dtype = getattr(ml_dtypes, name, None) or np.dtype(name)
        return jnp.asarray(
            t.contiguous().view(torch.uint8).numpy().view(dtype)
        ).reshape(t.shape)

    def back(t, arr):
        raw = np.array(arr).view(np.uint8).reshape(t.view(torch.uint8).shape)
        t.view(torch.uint8).copy_(torch.from_numpy(raw))

    pack_fn, unpack_fn = rs.make_pack_fn(layout), rs.make_unpack_fn(layout)

    def run_pack(staging, pools, blocks, rows, *slots):
        extra = [jnp.asarray(s.numpy()) for s in slots]
        back(
            staging,
            pack_fn(
                to_jax(staging),
                [to_jax(p) for p in pools],
                jnp.asarray(blocks.numpy()),
                jnp.asarray(rows.numpy()),
                *extra,
            ),
        )

    def run_unpack(pools, staging, rows, blocks, *slots):
        extra = [jnp.asarray(s.numpy()) for s in slots]
        new = unpack_fn(
            [to_jax(p) for p in pools],
            to_jax(staging),
            jnp.asarray(rows.numpy()),
            jnp.asarray(blocks.numpy()),
            *extra,
        )
        for p, n in zip(pools, new):
            back(p, n)

    return run_pack, run_unpack


def _torch_pools(seed, draft_pages):
    out = []
    for p in _pools(seed, draft_pages):
        raw = torch.from_numpy(np.ascontiguousarray(p).view(np.uint8))
        dtype = torch.float8_e4m3fn if p.itemsize == 1 and p.dtype != np.uint8 else None
        out.append(raw.view(dtype) if dtype is not None else raw)
    return out


def test_staging_buffer_translates_blocks_through_the_window():
    src = _torch_pools(0, GEOM.num_pages)
    for p in src[2:]:
        p[GEOM.zero_slot].view(torch.uint8).zero_()
    window = dw.WorkerDraftWindow(GEOM, NUM_BLOCKS, ["d0", "d1"])
    for p in src[2:]:
        window.register_tensor(p)
    window.apply([(4, 1), (2, 3)])
    buf = rs.StagingBuffer(
        src,
        num_blocks=NUM_BLOCKS,
        rows=8,
        device=torch.device("cpu"),
        programs=_torch_programs,
        draft_window=window,
    )
    assert buf.layout.slot_pools == (2, 3)
    buf.pack([4, 9, 2], [5, 0, 3])
    row = buf.tensor.view(torch.uint8).reshape(8, -1)
    off, page = buf.layout.offsets[2], buf.layout.page_bytes[2]
    np.testing.assert_array_equal(
        row[5, off : off + page].numpy(),
        src[2][1].view(torch.uint8).reshape(-1).numpy(),
    )
    assert not row[0, off : off + page].numpy().any()  # block 9: zero page
    # Receiver: block 7 has slot 6, block 1 none (-> dump).
    dst = _torch_pools(1, GEOM.num_pages)
    rwin = dw.WorkerDraftWindow(GEOM, NUM_BLOCKS, ["d0", "d1"])
    for p in dst[2:]:
        rwin.register_tensor(p)
    rwin.apply([(7, 5)])
    other = rs.StagingBuffer(
        dst,
        num_blocks=NUM_BLOCKS,
        rows=8,
        device=torch.device("cpu"),
        programs=_torch_programs,
        draft_window=rwin,
    )
    other.tensor.copy_(buf.tensor)
    other.unpack([5, 3], [7, 1])
    assert torch.equal(dst[2][5].view(torch.uint8), src[2][1].view(torch.uint8))
    assert torch.equal(
        dst[2][GEOM.dump_slot].view(torch.uint8), src[2][3].view(torch.uint8)
    )
    assert torch.equal(dst[0][7], src[0][4]) and torch.equal(dst[0][1], src[0][2])
    # Precompile packs block 0 (zero page) and unpacks to the dump page only.
    zero_before = dst[3][GEOM.zero_slot].view(torch.uint8).clone()
    other.precompile(max_pairs=4)
    assert torch.equal(dst[3][GEOM.zero_slot].view(torch.uint8), zero_before)
    # No window: the plain buffer refuses a slot-sized array.
    with pytest.raises((AssertionError, ValueError)):
        rs.StagingBuffer(
            src,
            num_blocks=NUM_BLOCKS,
            rows=8,
            device=torch.device("cpu"),
            programs=_torch_programs,
        )


def test_manifest_admits_side_caches_by_name():
    from raiden_test_utils import minimax_m3_named_kv_caches

    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

    caches = minimax_m3_named_kv_caches(num_blocks=8, num_layers=2, num_draft_layers=2)
    for name in ("model.layers.2.self_attn.attn", "model.layers.3.self_attn.attn"):
        caches[name] = torch.zeros((5, 128, 1, 4, 128), dtype=torch.float8_e4m3fn)
    # Rejected by the target-count check or, for draft-tagged pools, by the
    # whole-multiple draft-pool rule.
    with pytest.raises(rpm.ManifestError, match="disagree|not a multiple"):
        rpm.build_minimax_m3_pool_manifest(
            named_kv_caches=caches, raw_tensors=(), block_size_tokens=128
        )
    manifest = rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=caches,
        raw_tensors=(),
        block_size_tokens=128,
        slot_layers={"model.layers.2.self_attn.attn", "model.layers.3.self_attn.attn"},
    )
    draft = [p for p in manifest.pools if p.tag == rpm.TAG_MM3_DRAFT]
    assert [p.num_blocks for p in draft] == [5, 5]


def test_dma_kernel_rejects_missing_slots():
    side = _pools(0, GEOM.num_pages)
    pack, _ = rs.make_dma_programs(_layout(side, dma=True), interpret=True)
    stg = jnp.zeros(_layout(side).staging_shape, jnp.int8)
    with pytest.raises(AssertionError, match="slot"):
        pack(
            stg,
            [jnp.asarray(p) for p in side],
            jnp.zeros(2, jnp.int32),
            jnp.zeros(2, jnp.int32),
        )
