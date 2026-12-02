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
"""The whole-step compressed-key page table addresses what the stock selection reads.

The stock `pooled_qsa.select_blocks` expands each compressed block-table column to
`pool.shape[1] // 128` kernel pages of 32 groups, `column * physical_pages + slot * that
+ j`.
Served pools have 512-token blocks (4 pages per column); the whole-step inputs once
mapped one
page per column, which only selects correctly while a row selects all its groups
(contexts up
to 4 * budget tokens): w07ar real AL 2.59 vs ~3.3 at AgentX contexts.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_inputs as wsi
from vllm_torchtpu.megakernel_runtime.qwen38_wholestep_inputs import (
    carrier_pages_per_block,
    qsa_step_inputs,
    ring_page_ids,
    select_stack,
)


@pytest.fixture(autouse=True)
def _xla_inputs(monkeypatch):
    """These tests pin the XLA paths (the fused kernel is checked against them in
    test_qwen38_wholestep_inputs_kernel.py)."""
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_INPUTS_KERNEL", False, raising=False)


def _stock_pages(comp, pool, slot):
    """Stock expand_pages over a request's compressed columns."""
    physical = carrier_pages_per_block(pool)
    logical = pool.shape[1] // 128
    first = np.arange(logical) + slot * logical
    return (np.asarray(comp)[:, :, None] * physical + first).reshape(comp.shape[0], -1)


@pytest.mark.parametrize("block_tokens", [128, 512])
@pytest.mark.parametrize("slot", [0, 1])
def test_compressed_pages_match_stock_expand(block_tokens, slot, monkeypatch):
    # The ring/tag read is a TPU kernel; the page tables do not depend on it.
    monkeypatch.setattr(
        wsi,
        "read_ring_and_tags",
        lambda pool, ids, n, m: (
            jnp.zeros((len(ids), n), jnp.bfloat16), jnp.zeros((len(ids), m), jnp.int32)
        ),
    )
    pool = jnp.zeros((64, block_tokens, 1, 4, 256), jnp.float8_e4m3fn)
    nreq, T, max_groups = 2, 4, 1024
    n_ck = max_groups // 32
    cols = -(-n_ck // (block_tokens // 128))
    rng = np.random.default_rng(0)
    comp = rng.integers(1, 60, size=(nreq, cols)).astype(np.int32)
    main = rng.integers(1, 60, size=(nreq, 64)).astype(np.int32)
    ring = np.ones((nreq, 1), np.int32)
    tables = [(jnp.asarray(ring), jnp.asarray(main), jnp.asarray(comp))]
    out = qsa_step_inputs(
        pool,
        tables,
        [(-1, slot)],
        jnp.zeros((4096, 128), jnp.float32),
        jnp.arange(nreq * T, dtype=jnp.int32),
        jnp.arange(0, nreq * T + 1, T, dtype=jnp.int32),
        jnp.asarray([3000, 100], jnp.int32),
        M=nreq * T,
        T=T,
        pages_per_seq=64,
        max_groups=max_groups,
    )
    want = _stock_pages(comp, pool, slot)[:, :n_ck]
    np.testing.assert_array_equal(np.asarray(out["qsa_cktab"]), want)
    if (
        block_tokens == 512
    ):  # positive control: one page per column (the old mapping) differs
        old = comp[:, :n_ck] * carrier_pages_per_block(pool) + slot
        assert not np.array_equal(old, want[:, : old.shape[1]])


def test_long_request_tables_match_stock_selection_addressing(monkeypatch):
    """End to end for a served-shaped long request: a 100K-token context (25,000 groups
    over
    196 compressed blocks of 512 tokens, cap 131072 = 1024 kernel pages), packed slot 1,
    and a
    second short request. Every visible group's kernel page in the whole-step table is
    the one
    the stock selection reads (its expand_pages of the same block table)."""
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import compressed_kernel_pages

    monkeypatch.setattr(
        wsi,
        "read_ring_and_tags",
        lambda pool, ids, n, m: (
            jnp.zeros((len(ids), n), jnp.bfloat16), jnp.zeros((len(ids), m), jnp.int32)
        ),
    )
    pool = jnp.zeros((4096, 512, 1, 4, 256), jnp.float8_e4m3fn)
    nreq, T, max_groups, slot = 2, 4, 32768, 1
    ctx = np.array([100_000, 3_000], np.int32)
    blocks = -(-ctx // 512)
    rng = np.random.default_rng(1)
    width = 260  # the runner's table is wider than the cap needs (256 columns)
    comp = np.zeros((nreq, width), np.int32)
    for q in range(nreq):
        comp[q, : blocks[q]] = rng.choice(
            np.arange(1, 4096), size=blocks[q], replace=False
        )
    tables = [
        (
            jnp.ones((nreq, 1), jnp.int32),
            jnp.ones((nreq, 1024), jnp.int32),
            jnp.asarray(comp),
        )
    ]
    out = qsa_step_inputs(
        pool,
        tables,
        [(0, slot)],
        jnp.zeros((200_000, 128), jnp.float32),
        jnp.arange(nreq * T, dtype=jnp.int32),
        jnp.arange(0, nreq * T + 1, T, dtype=jnp.int32),
        jnp.asarray(ctx),
        M=nreq * T,
        T=T,
        pages_per_seq=1024,
        max_groups=max_groups,
        layer_major_tables=True,
    )
    cktab = np.asarray(out["qsa_cktab"])[0]  # layer 0: [requests, kernel pages]
    for q in range(nreq):
        stock = np.asarray(compressed_kernel_pages(jnp.asarray(comp[q]), pool, slot))
        n_pages = -(-(ctx[q] // 4) // 32)
        np.testing.assert_array_equal(cktab[q, :n_pages], stock[:n_pages])


def test_shared_addressing_is_the_former_inline_stock_formula():
    """compressed_kernel_pages is byte-for-byte select_blocks' former inline
    expand_pages."""
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import compressed_kernel_pages

    for shape in ((16, 512, 1, 4, 256), (16, 128, 1, 4, 256)):
        pool = jnp.zeros(shape, jnp.float8_e4m3fn)
        physical = carrier_pages_per_block(pool)
        logical = shape[1] // 128
        pages = jnp.asarray([[3, 7, 0], [1, 2, 5]], jnp.int32)
        for slot in (0, 1):
            first = jnp.arange(logical) + (slot * logical if slot else 0)
            want = (pages[..., None] * physical + first).reshape(-1)
            np.testing.assert_array_equal(
                compressed_kernel_pages(pages, pool, slot), want
            )


@pytest.mark.parametrize(
    "n_req,cols,rows", [(16, 32, 4), (16, 32, 16), (3, 1, 2), (5, 7, 5)]
)
def test_ring_page_ids_are_column_zero_of_each_table(n_req, cols, rows):
    """The select-stacked ring ids equal each layer's `[n_req, cols]` view, column 0."""
    rng = np.random.default_rng(n_req * cols + rows)
    tables = [jnp.asarray(rng.integers(-1, 1 << 20, size=n_req * cols), jnp.int32)
              for _ in range(12)]
    want = np.stack([np.asarray(t).reshape(n_req, cols)[:rows, 0] for t in tables])
    got = jax.jit(lambda ts: ring_page_ids(ts, n_req, rows))(tables)
    assert got.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.parametrize("dtype,size", [(jnp.bfloat16, 256), (jnp.int32, 512)])
def test_select_stack_is_the_stack_bit_for_bit(dtype, size):
    """Signed zeros, NaN payloads and extremes come through the selects unchanged."""
    rng = np.random.default_rng(size)
    bits = rng.integers(0, 1 << 16, size=(12, size)).astype(np.uint16)
    bits[:, :4] = [0x0000, 0x8000, 0x7FC1, 0xFF81]
    xs = [jnp.asarray(b.view(np.int16).astype(np.int32)) for b in bits]
    if dtype == jnp.bfloat16:
        xs = [jnp.asarray(b.view(jnp.bfloat16)) for b in bits]
    got = jax.jit(select_stack)(xs)
    want = jnp.stack(xs)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8)
    )


@pytest.mark.parametrize("layer_major", [False, True])
def test_layer_batched_inputs_match_the_per_layer_loop(layer_major, monkeypatch):
    """VLLM_TPU_MK_WHOLE_BATCHED_INPUTS: every output equals the per-layer loop's, for
    several layers with their own tables and slots, an idle request and a fresh one."""
    from vllm_torchtpu import envs

    def fake_read(pool, ids, n, m):  # ring rows that name the page they were read from
        rows = ids.astype(jnp.float32)[:, None] + jnp.arange(n, dtype=jnp.float32)[None] / n
        return rows.astype(jnp.bfloat16), jnp.tile(ids[:, None], (1, m))

    monkeypatch.setattr(wsi, "read_ring_and_tags", fake_read)
    pool = jnp.zeros((256, 512, 1, 4, 256), jnp.float8_e4m3fn)
    n_req, nreq, T, max_groups, L = 3, 4, 4, 1024, 5
    rng = np.random.default_rng(2)
    tables = [
        (
            jnp.asarray(rng.integers(1, 250, size=(n_req, 1)), jnp.int32),
            jnp.asarray(rng.integers(1, 250, size=(n_req, 40)), jnp.int32),
            jnp.asarray(rng.integers(1, 250, size=(n_req, 6)), jnp.int32),
        )
        for _ in range(L)
    ]
    slots = [(o % 2 if o % 3 else -1, o % 2) for o in range(L)]
    starts = jnp.asarray([0, 4, 4, 8], jnp.int32)  # request 1 idle
    args = (
        pool,
        tables,
        slots,
        jnp.asarray(rng.standard_normal((8192, 128)), jnp.bfloat16),
        jnp.arange(nreq * T, dtype=jnp.int32),
        starts,
        jnp.asarray([3000, 100, 0], jnp.int32),  # request 2 fresh (no ring yet)
    )
    kw = dict(M=nreq * T, T=T, pages_per_seq=64, max_groups=max_groups,
              layer_major_tables=layer_major)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS", False, raising=False)
    want = qsa_step_inputs(*args, **kw)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS", True, raising=False)
    got = qsa_step_inputs(*args, **kw)
    assert want.keys() == got.keys()
    for k in want:
        for a, b in zip(jax.tree.leaves(want[k]), jax.tree.leaves(got[k]), strict=True):
            a, b = np.asarray(a), np.asarray(b)
            assert a.shape == b.shape and a.dtype == b.dtype, k
            np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), err_msg=k)


@pytest.mark.parametrize("n_req,nreq", [(3, 4), (16, 16)])
def test_concurrent_ring_read_is_the_batched_read(n_req, nreq, monkeypatch):
    """VLLM_TPU_MK_WHOLE_RING_READ_CONCURRENT: the batched inputs read the same ring and
    tag rows with every DMA in flight, the rows of requests without context zeroed in
    the reader (CPU, Pallas interpret): idle and fresh requests, a partly filled bucket,
    12 layers."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu import envs

    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    original = pl.pallas_call
    monkeypatch.setattr(
        pl, "pallas_call", lambda *a, **k: original(*a, **{**k, "interpret": True})
    )
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS", True, raising=False)
    rng = np.random.default_rng(n_req)
    pool = jnp.asarray(rng.normal(0, 1, (256, 512, 1, 4, 256)), jnp.float8_e4m3fn)
    T, L = 4, 12
    tables = [
        tuple(jnp.asarray(rng.integers(1, 250, size=(n_req, c)), jnp.int32)
              for c in (1, 40, 6))
        for _ in range(L)
    ]
    q_len = np.where(rng.random(n_req) < 0.25, 0, T)
    starts = jnp.asarray(np.concatenate([[0], np.cumsum(q_len)]), jnp.int32)
    fresh = rng.random(n_req) < 0.25
    context = jnp.asarray(np.where(fresh, 0, rng.integers(1, 5000, n_req)), jnp.int32)
    args = (pool, tables, [(o % 2, o % 6) for o in range(L)],
            jnp.asarray(rng.standard_normal((8192, 128)), jnp.bfloat16),
            jnp.arange(nreq * T, dtype=jnp.int32), starts, context)
    kw = dict(M=nreq * T, T=T, pages_per_seq=64, max_groups=1024)
    outs = {}
    for flag in (False, True):
        monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_RING_READ_CONCURRENT", flag)
        d = qsa_step_inputs(*args, **kw)
        outs[flag] = (d["qsa_ring"], d["ring_tags"])
    assert np.asarray(outs[False][1]).any(), "nothing read"
    fresh = np.pad(np.asarray(context), (0, max(0, nreq - n_req)))[:nreq] == 0
    fresh = np.tile(fresh, L)
    assert fresh.any() and (~fresh).any()
    ring = np.asarray(outs[True][0]).reshape(L * nreq, -1)
    assert not ring[fresh].any() and ring[~fresh].any()
    for a, b in zip(outs[False], outs[True], strict=True):
        np.testing.assert_array_equal(np.asarray(a).view(np.uint8),
                                      np.asarray(b).view(np.uint8))


@pytest.mark.parametrize("n_blocks", [None, 50])
def test_layer_batched_gdn_blocks_match_the_per_layer_loop(n_blocks, monkeypatch):
    """VLLM_TPU_MK_WHOLE_BATCHED_INPUTS: gdn_blocks' vmapped pass equals the per-layer
    loop, padding / idle / negative / out-of-range ids included."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.megakernel_runtime.qwen38_segment_call import gdn_blocks

    rng = np.random.default_rng(3)
    n, NS, slots = 3, 4, 9
    meta = []
    off = jnp.asarray(rng.integers(0, 5, size=slots), jnp.int32)  # the runner's one table
    for _ in range(6):
        meta += [
            jnp.asarray(rng.integers(-1, slots, size=n), jnp.int32),  # state indices
            off,  # read offsets (every mamba group's metadata holds the same tensor)
            jnp.asarray(rng.integers(-3, 64, size=(n, 5)), jnp.int32),  # ckpt ids
            jnp.asarray([0, 4, 4, 8], jnp.int32),  # query_start_loc (request 1 idle)
            jnp.asarray(rng.integers(0, 9, size=n), jnp.int32),  # seq lens
        ]
    for write in (True, False):
        monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS", False, raising=False)
        want = gdn_blocks(meta, NS, write, n_blocks)
        monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS", True, raising=False)
        got = gdn_blocks(meta, NS, write, n_blocks)
        for a, b in zip(want, got, strict=True):
            assert a.shape == b.shape and a.dtype == b.dtype
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("n_blocks", [None, 50])
@pytest.mark.parametrize("n", [3, 6])
@pytest.mark.parametrize("rows", [(2, 3, 4, 5), (5, 0, 3, 6)])
def test_stacked_gdn_blocks_match_the_per_layer_operands(
    rows, n, n_blocks, monkeypatch
):
    """VLLM_TPU_MK_STACKED_MAMBA_OPERANDS: gdn_blocks on the staged walk's stacks
    (static rows, consecutive or not, among unused rows) equals gdn_blocks on the
    per-layer operands those rows hold, in both per-layer paths: request slots
    fewer or more than the stacks' width, idle / negative / out-of-range ids."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.megakernel_runtime.qwen38_segment_call import (
        gdn_blocks,
        gdn_meta_count,
    )

    rng = np.random.default_rng(5)
    G, NS, slots = 8, 4, 9
    st_stack = jnp.asarray(rng.integers(-1, slots, size=(G, n)), jnp.int32)
    ck_stack = jnp.asarray(rng.integers(-3, 64, size=(G, n, 5)), jnp.int32)
    off = jnp.asarray(rng.integers(0, 5, size=slots), jnp.int32)
    qsl = jnp.asarray([0, 4, 4, 8, 12, 16, 20][: n + 1], jnp.int32)  # request 1 idle
    seq = jnp.asarray(rng.integers(0, 9, size=n), jnp.int32)
    per_layer = [x for r in rows for x in (st_stack[r], off, ck_stack[r], qsl, seq)]
    stacked = [st_stack, off, ck_stack, qsl, seq]
    assert len(stacked) == gdn_meta_count(len(rows), rows)
    assert len(per_layer) == gdn_meta_count(len(rows), None)
    for write in (True, False):
        got = gdn_blocks(stacked, NS, write, n_blocks, stack_rows=rows)
        for batched in (False, True):
            monkeypatch.setattr(
                envs, "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS", batched, raising=False
            )
            want = gdn_blocks(per_layer, NS, write, n_blocks)
            for a, b in zip(want, got, strict=True):
                assert a.shape == b.shape and a.dtype == b.dtype
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("n_blocks", [None, 50])
def test_gdn_prep_matches_each_calls_gdn_blocks(n_blocks):
    """gdn_prep (one pass over every call's stack rows) then given_blocks equals
    each call's own gdn_blocks on the stacks, written or not."""
    from vllm_torchtpu.megakernel_runtime.qwen38_segment_call import (
        GDN_BLOCKS,
        gdn_blocks,
        gdn_meta_count,
        gdn_prep,
        given_blocks,
        prep_rows,
    )

    rng = np.random.default_rng(7)
    G, n, NS, slots = 8, 6, 4, 9
    stacked = [
        jnp.asarray(rng.integers(-1, slots, size=(G, n)), jnp.int32),
        jnp.asarray(rng.integers(0, 5, size=slots), jnp.int32),
        jnp.asarray(rng.integers(-3, 64, size=(G, n, 5)), jnp.int32),
        jnp.asarray([0, 4, 4, 8, 12, 16, 20], jnp.int32),
        jnp.asarray(rng.integers(0, 9, size=n), jnp.int32),
    ]
    groups = ((0,), (1, 2), (3, 4, 5, 6))
    assert gdn_meta_count(2, None, pre_rows=(1, 7)) == GDN_BLOCKS
    out = gdn_prep(stacked, NS, groups)
    assert len(out) == GDN_BLOCKS
    assert prep_rows(groups) == [(0, 7), (1, 7), (3, 7)]
    for (r0, total), rows in zip(prep_rows(groups), groups, strict=True):
        for write in (True, False):
            got = [x[r0 : r0 + len(rows)] for x in given_blocks(out, write, n_blocks)]
            assert out[0].shape[0] == total
            assert all(x.shape[0] == len(rows) for x in got)
            want = gdn_blocks(stacked, NS, write, n_blocks, stack_rows=rows)
            for a, b in zip(want, got, strict=True):
                assert a.shape == b.shape
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("mp", [2, 4])
def test_manager_page_table_expands_to_the_per_page_table(mp, batched, monkeypatch):
    """`wholekeymp=N` (manager_pages): entry m of a request's key table addresses kernel pages
    [N m, N m + N), and expanding it gives exactly the per-page table (512-token blocks, both
    compressed slots, two layers, a 100K and a short context, either table builder). N = 8
    spans two block columns, which are not adjacent: refused."""
    from vllm_torchtpu import envs

    monkeypatch.setattr(
        wsi, "read_ring_and_tags",
        lambda pool, ids, n, m: (
            jnp.zeros((len(ids), n), jnp.bfloat16), jnp.zeros((len(ids), m), jnp.int32)
        ),
    )
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS", batched, raising=False)
    pool = jnp.zeros((4096, 512, 1, 4, 256), jnp.float8_e4m3fn)
    nreq, T, max_groups = 2, 4, 32768
    ctx = np.array([100_000, 3_000], np.int32)
    rng = np.random.default_rng(3)
    tables = []
    for _ in range(2):
        comp = np.zeros((nreq, 260), np.int32)
        for q, b in enumerate(-(-ctx // 512)):
            comp[q, :b] = rng.choice(np.arange(1, 4096), size=b, replace=False)
        tables.append((jnp.ones((nreq, 1), jnp.int32), jnp.ones((nreq, 1024), jnp.int32),
                       jnp.asarray(comp)))

    def run(n):
        return np.asarray(qsa_step_inputs(
            pool, tables, [(0, 1), (1, 0)], jnp.zeros((200_000, 128), jnp.float32),
            jnp.arange(nreq * T, dtype=jnp.int32), jnp.arange(0, nreq * T + 1, T, dtype=jnp.int32),
            jnp.asarray(ctx), M=nreq * T, T=T, pages_per_seq=1024, max_groups=max_groups,
            layer_major_tables=True, manager_pages=n,
        )["qsa_cktab"])

    per_page, managed = run(0), run(mp)
    assert managed.shape[-1] * mp == per_page.shape[-1]
    expanded = (managed[..., None] * mp + np.arange(mp)).reshape(per_page.shape)
    np.testing.assert_array_equal(expanded, per_page)
    with pytest.raises(AssertionError):
        run(8)


def test_key_slots_auto_by_bucket(monkeypatch):
    """`wholekeyslots=auto`: 4 key-ring slots up to 48 rows, 3 at 64 (b64 under DCP-2 has no
    VMEM for a fourth 512 KiB slot), 2 without a bucket; a fixed count passes through."""
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as wsc

    monkeypatch.setattr(wsc, "KEY_SLOTS", wsc.KEY_SLOTS_AUTO)
    assert [wsc.key_slots_for(b) for b in (4, 8, 16, 24, 32, 48, 64)] == [4] * 6 + [3]
    assert wsc.key_slots_for(None) == 2
    monkeypatch.setattr(wsc, "KEY_SLOTS", 3)
    assert wsc.key_slots_for(16) == 3 and wsc.key_slots_for(None) == 3
