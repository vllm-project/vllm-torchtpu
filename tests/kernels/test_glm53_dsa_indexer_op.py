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
"""CPU tests for the GLM-5.3 dsa indexer op (Index-K + ring in the aux owner).

Each step runs `glm53_dsa_indexer_core` on a flattened batch over an `aux`
owner pre-filled with garbage, and checks the Index-K records it writes
against the sequential torch reference of the reference GPU kernels, plus the
token rows it selects.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from glm53_dsa_reference import ref_pool_compress, ref_records

from vllm_torchtpu.glm53_dsa_pool_layout import glm53_dsa_pool_layout
from vllm_torchtpu.kernels.glm53_dsa import kpool, selection
from vllm_torchtpu.layers.adapter.custom_ops import glm53_dsa_indexer_op as indexer_op
from vllm_torchtpu.layers.adapter.custom_ops.glm53_dsa_indexer_op import (
    Glm53DsaIndexerSpec,
    glm53_dsa_indexer_core,
    glm53_dsa_indexer_select,
    index_k_layout,
)

D = 128
H = 32
K = 4


def _small_layout(block_size=64, num_spec=3):
    return glm53_dsa_pool_layout(
        block_size=block_size,
        kda_local_heads=1,
        kda_head_dim=16,
        kda_conv_kernel_size=4,
        num_speculative_tokens=num_spec,
    )


class Driver:
    """Runs the indexer op step by step for up to `seqs` requests."""

    def __init__(self, layout, num_blocks, seqs, max_model_len, seed=0):
        self.rng = np.random.default_rng(seed)
        self.layout = layout
        self.spec = Glm53DsaIndexerSpec(
            layout=layout,
            num_heads=H,
            head_dim=D,
            topk_pools=512,
            max_model_len=max_model_len,
            query_size=layout.num_speculative_tokens + 1,
        )
        self.num_blocks = num_blocks
        self.pages = -(-max_model_len // layout.block_size)
        garbage = self.rng.integers(0, 2**32, (num_blocks, layout.aux_rows, 128))
        self.aux = jnp.asarray(garbage, jnp.uint32)
        perm = self.rng.permutation(np.arange(1, num_blocks))
        self.tables = perm[: seqs * self.pages].reshape(seqs, self.pages)
        self.ape = torch.from_numpy(self.rng.standard_normal((K, D)).astype(np.float32))
        self.seq_lens = np.zeros(seqs, np.int64)
        self.core = jax.jit(
            functools.partial(glm53_dsa_indexer_core, spec=self.spec, use_kernels=False)
        )

    def token(self, seq, pos, salt=0):
        """Deterministic (k, gate) of a token; salt != 0 for rejected drafts."""
        g = np.random.default_rng(seq * 1_000_003 + pos * 7 + salt)
        k = torch.from_numpy(g.standard_normal(D).astype(np.float32)).bfloat16()
        gate = torch.from_numpy(g.standard_normal(D).astype(np.float32) * 2).bfloat16()
        return k, gate

    def step(self, rows, pad=3):
        """rows: list of (seq, pos, salt) grouped by seq in position order."""
        seqs = sorted({r[0] for r in rows}, key=[r[0] for r in rows].index)
        n = len(rows) + pad
        cap = self.tables.shape[0]
        qsl = [0]
        order = []
        for s in seqs:
            mine = [r for r in rows if r[0] == s]
            order += mine
            qsl.append(qsl[-1] + len(mine))
            self.seq_lens[s] = max(self.seq_lens[s], mine[-1][1] + 1)
        qsl += [qsl[-1]] * (cap + 1 - len(qsl))
        ks, gs, pos = [], [], []
        for s, p, salt in order:
            k, g = self.token(s, p, salt)
            ks.append(k)
            gs.append(g)
            pos.append(p)
        for _ in range(pad):
            ks.append(torch.zeros(D, dtype=torch.bfloat16))
            gs.append(torch.zeros(D, dtype=torch.bfloat16))
            pos.append(0)
        seq_lens = np.zeros(cap, np.int32)
        table = np.zeros((cap, self.pages), np.int32)
        for i, s in enumerate(seqs):
            seq_lens[i] = self.seq_lens[s]
            table[i] = self.tables[s]
        q = jnp.asarray(self.rng.standard_normal((n, H, D)), jnp.float32)
        weights = jnp.asarray(self.rng.standard_normal((n, H)), jnp.float32)
        self.aux, out = self.core(
            self.aux,
            q.astype(jnp.bfloat16),
            jnp.asarray(torch.stack(ks).float().numpy()).astype(jnp.bfloat16),
            jnp.asarray(torch.stack(gs).float().numpy()).astype(jnp.bfloat16),
            weights,
            jnp.asarray(self.ape.numpy()),
            jnp.asarray(pos, jnp.int32),
            jnp.asarray(seq_lens),
            jnp.asarray(table.reshape(-1)),
            jnp.asarray(qsl, jnp.int32),
            jnp.asarray([len(seqs)] * 3, jnp.int32),
        )
        self.last = dict(q=q, weights=weights, order=order, seqs=seqs, table=table)
        return np.asarray(out), order

    def record(self, seq, pool):
        """(fp8 bytes, scale bits) of a pool record read from aux."""
        block = self.tables[seq][pool // self.layout.index_k_records]
        rid = block * self.layout.index_k_records + pool % self.layout.index_k_records
        banks = jax.lax.bitcast_convert_type(self.aux, jnp.int32).reshape(-1, 128)
        words, valid = selection.gather_index_records(
            (banks,), jnp.asarray([rid]), index_k_layout(self.layout, self.num_blocks)
        )
        assert bool(valid[0])
        values, scales = kpool.unpack_index_records(words[0])
        return (
            np.asarray(jax.lax.bitcast_convert_type(values, jnp.uint8)),
            np.asarray(scales).view(np.uint32),
        )

    def check_pools(self, seq, upto):
        """Records of all pools ending before `upto` match the true history."""
        for pool in range(upto // K):
            ks, gs = zip(*(self.token(seq, p) for p in range(pool * K, pool * K + K)))
            truth = ref_pool_compress(
                torch.stack(ks)[None], torch.stack(gs)[None], self.ape
            )
            want_bytes, want_scale = ref_records(truth)
            got_bytes, got_scale = self.record(seq, pool)
            np.testing.assert_array_equal(got_bytes, want_bytes[0], err_msg=f"{pool}")
            np.testing.assert_array_equal(got_scale, want_scale[:1])


def _check_causal(out, order, width):
    for i, (_, pos, _) in enumerate(order):
        expect = np.full(width, -1)
        expect[: pos + 1] = np.arange(pos + 1)
        np.testing.assert_array_equal(out[i], expect)
    for row in out[len(order) :]:
        assert row[0] == 0 and np.all(row[1:] == -1)


@pytest.mark.parametrize("split", [1, 3, 6, 61, 62, 63, 66])
def test_prefill_splits_and_decode_records(split):
    """Chunk boundaries at every pool phase and across a block boundary."""
    layout = _small_layout()
    drv = Driver(layout, num_blocks=40, seqs=2, max_model_len=1024, seed=split)
    total = 75
    out, order = drv.step([(0, p, 0) for p in range(split)] + [(1, 0, 0)])
    _check_causal(out, order, drv.spec.topk_width)
    out, order = drv.step(
        [(0, p, 0) for p in range(split, 70)] + [(1, p, 0) for p in range(1, 9)]
    )
    _check_causal(out, order, drv.spec.topk_width)
    for p in range(70, total):
        out, order = drv.step([(1, 9 + p - 70, 0), (0, p, 0)])
        _check_causal(out, order, drv.spec.topk_width)
    drv.check_pools(0, total)
    drv.check_pools(1, 14)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_verify_windows_with_rejected_drafts_wrapping_the_ring(seed):
    layout = _small_layout(num_spec=3)
    assert layout.ring_size == 8 >= K + 3
    drv = Driver(layout, num_blocks=40, seqs=2, max_model_len=1024, seed=10 + seed)
    rng = np.random.default_rng(seed)
    hist = {0: 13, 1: 6}
    drv.step([(0, p, 0) for p in range(13)] + [(1, p, 0) for p in range(6)])
    salt = 1
    for _ in range(40):
        rows, accepted = [], {}
        for s in (0, 1):
            n_acc = int(rng.integers(0, 4))
            accepted[s] = n_acc
            for i in range(4):
                p = hist[s] + i
                rows.append((s, p, 0 if i <= n_acc else salt))
                salt += 1
        out, order = drv.step(rows)
        _check_causal(out, order, drv.spec.topk_width)
        for s in (0, 1):
            hist[s] += 1 + accepted[s]
    drv.check_pools(0, hist[0])
    drv.check_pools(1, hist[1])


def test_pool_at_block_end_and_stale_ring_of_next_block():
    """Pool 255 completes at pos 1023 from its own block's ring; pool 256
    completes in the next block, whose ring starts as garbage."""
    layout = _small_layout(block_size=1024, num_spec=3)
    drv = Driver(layout, num_blocks=8, seqs=1, max_model_len=4096, seed=5)
    drv.step([(0, p, 0) for p in range(1020)])
    drv.step([(0, 1020, 0), (0, 1021, 0)])
    drv.step([(0, 1022, 0), (0, 1023, 0)])
    drv.step([(0, 1024, 0)])
    drv.step([(0, 1025, 0), (0, 1026, 0), (0, 1027, 0)])
    drv.check_pools(0, 1028)
    # The garbage ring rows of other blocks were never read or written.
    block0, block1 = drv.tables[0][:2]
    ring = slice(layout.ring_row0, layout.ring_row0 + layout.ring_size)
    for blk in range(drv.num_blocks):
        if blk in (block0, block1):
            continue
        rows = np.asarray(drv.aux[blk, ring])
        assert rows.any()


def test_sparse_selection_past_2051_tokens():
    layout = _small_layout()
    drv = Driver(layout, num_blocks=80, seqs=1, max_model_len=4096, seed=7)
    drv.step([(0, p, 0) for p in range(2200)], pad=0)
    out, order = drv.step([(0, 2200, 0), (0, 2201, 0)], pad=6)
    width = drv.spec.topk_width
    for i, (_, pos, _) in enumerate(order):
        row = out[i]
        n = int((row >= 0).sum())
        visible = (pos + 1) // K
        tail = (pos + 1) % K
        assert n == 512 * K + tail
        assert np.all(row[n:] == -1) and row.shape == (width,)
        hist, tail_tokens = row[: 512 * K], row[512 * K : n]
        np.testing.assert_array_equal(tail_tokens, np.arange(visible * K, pos + 1))
        pools = hist.reshape(512, K)
        np.testing.assert_array_equal(
            pools - pools[:, :1], np.tile(np.arange(K), (512, 1))
        )
        chosen = set((pools[:, 0] // K).tolist())
        assert max(chosen) < visible
        # Independent float64 scores from the records actually written.
        q8, qs = kpool.quantize_query(drv.last["q"][i : i + 1].astype(jnp.bfloat16))
        w = np.asarray(kpool.indexer_weights(drv.last["weights"][i : i + 1], qs))[0]
        qf = np.asarray(q8.astype(jnp.float32), np.float64)[0]
        scores = np.empty(visible)
        for pool in range(visible):
            vals, scale = drv.record(0, pool)
            kv = np.asarray(
                jax.lax.bitcast_convert_type(
                    jnp.asarray(vals), jnp.float8_e4m3fn
                ).astype(jnp.float32),
                np.float64,
            )
            logits = np.maximum(qf @ kv, 0.0)
            scores[pool] = (logits * w).sum() * scale.reshape(-1).view(np.float32)[0]
        expected = set(np.argsort(-scores, kind="stable")[:512].tolist())
        assert len(chosen & expected) >= 510


@pytest.mark.parametrize("seed", [0, 1])
def test_ring_stash_scatters_only_writing_rows(seed):
    """A step past `max_ring_writes` rows scatters only the rows that write, and
    leaves `aux` bit-identical to scattering every row: prefills that cross
    blocks, start mid-pool or are shorter than the ring, decode rows, padding."""
    from unittest import mock

    from vllm_torchtpu.layers.adapter.custom_ops import glm53_dsa_indexer_op as op

    layout = _small_layout(block_size=64, num_spec=0)
    spec = Glm53DsaIndexerSpec(layout, H, D, 512, 1024, 1)
    rng = np.random.default_rng(seed)
    tokens, seqs, pages, num_blocks = 512, 8, 16, 140
    assert op.max_ring_writes(tokens, seqs, layout) < tokens
    chunks = [(61, 200), (0, 3), (127, 1), (5, 130), (900, 1), (2, 100)]
    pos, qsl, seq_lens = [], [0], np.zeros(seqs, np.int32)
    for i, (start, count) in enumerate(chunks):
        pos += list(range(start, start + count))
        qsl.append(qsl[-1] + count)
        seq_lens[i] = start + count
    pad = tokens - len(pos)
    pos = np.asarray(pos + [0] * pad, np.int32)
    qsl += [qsl[-1]] * (seqs + 1 - len(qsl))
    tables = rng.permutation(np.arange(1, num_blocks))[: seqs * pages]
    args = (
        jnp.asarray(
            rng.integers(0, 2**32, (num_blocks, layout.aux_rows, 128)), jnp.uint32
        ),
        jnp.asarray(rng.standard_normal((tokens, D), np.float32), jnp.bfloat16),
        jnp.asarray(rng.standard_normal((tokens, D), np.float32), jnp.bfloat16),
        jnp.asarray(rng.standard_normal((K, D), np.float32)),
        jnp.asarray(pos),
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1).astype(np.int32)),
        jnp.asarray(qsl, jnp.int32),
        jnp.asarray([0, 0, len(chunks)], jnp.int32),
    )
    compacted = jax.jit(functools.partial(op.glm53_dsa_indexer_write, spec=spec))(*args)
    with mock.patch.object(op, "max_ring_writes", lambda tokens, *_: tokens):
        # A fresh callable: jit would reuse the trace of the first one.
        every_row = jax.jit(functools.partial(op.glm53_dsa_indexer_write, spec=spec))(
            *args
        )
    np.testing.assert_array_equal(np.asarray(compacted), np.asarray(every_row))


def test_indexer_core_donates_aux():
    layout = _small_layout()
    spec = Glm53DsaIndexerSpec(layout, H, D, 512, 1024, 4)
    t, s, pages = 8, 4, 16
    args = (
        jnp.zeros((10, layout.aux_rows, 128), jnp.uint32),
        jnp.zeros((t, H, D), jnp.bfloat16),
        jnp.zeros((t, D), jnp.bfloat16),
        jnp.zeros((t, D), jnp.bfloat16),
        jnp.zeros((t, H), jnp.float32),
        jnp.zeros((K, D), jnp.float32),
        jnp.zeros((t,), jnp.int32),
        jnp.zeros((s,), jnp.int32),
        jnp.zeros((s * pages,), jnp.int32),
        jnp.zeros((s + 1,), jnp.int32),
        jnp.zeros((3,), jnp.int32),
    )
    fn = jax.jit(
        functools.partial(glm53_dsa_indexer_core, spec=spec, use_kernels=False),
        donate_argnums=(0,),
    )
    hlo = fn.lower(*args).compile().as_text()
    assert "input_output_alias" in hlo
    alias = hlo[hlo.index("input_output_alias") :].split("\n", 1)[0]
    assert "(0, {}" in alias


@pytest.mark.parametrize("tokens", (48, 512, 768))
def test_multi_chunk_200k_lowers_without_while_around_streaming_topk(tokens):
    """At 200K context (`score_width=50000 > 16384`), `streaming_topk` must not
    sit inside an HLO `while` (`fori_loop`), which fails SparseCore lowering.
    """
    from unittest import mock

    from jax._src import tpu_info as src_tpu_info
    from jax._src.pallas.mosaic import tpu_info
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    info = src_tpu_info.get_tpu_info_for_chip(src_tpu_info.ChipVersion.TPU_7X, 1)
    layout = glm53_dsa_pool_layout(
        block_size=1024, kda_local_heads=8, kda_head_dim=128, kda_conv_kernel_size=4
    )
    spec = Glm53DsaIndexerSpec(layout, H, D, 512, 200_000, 1)
    seqs, pages = 4, 200
    args = (
        jax.ShapeDtypeStruct((256, layout.aux_rows, 128), jnp.uint32),
        jax.ShapeDtypeStruct((tokens, H, D), jnp.bfloat16),
        jax.ShapeDtypeStruct((tokens, D), jnp.bfloat16),
        jax.ShapeDtypeStruct((tokens, D), jnp.bfloat16),
        jax.ShapeDtypeStruct((tokens, H), jnp.float32),
        jax.ShapeDtypeStruct((K, D), jnp.float32),
        jax.ShapeDtypeStruct((tokens,), jnp.int32),
        jax.ShapeDtypeStruct((seqs,), jnp.int32),
        jax.ShapeDtypeStruct((seqs * pages,), jnp.int32),
        jax.ShapeDtypeStruct((seqs + 1,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
    )
    fn = jax.jit(functools.partial(glm53_dsa_indexer_core, spec=spec, use_kernels=True))
    with (
        mock.patch.object(jax, "default_backend", return_value="tpu"),
        mock.patch.object(src_tpu_info, "get_tpu_info", return_value=info),
        mock.patch.object(src_tpu_info, "is_tpu_device", return_value=True),
        mock.patch.object(tpu_info, "get_tpu_info", return_value=info),
        mock.patch.object(tpu_info, "is_tpu_device", return_value=True),
        mock.patch.object(pltpu, "get_tpu_info", return_value=info),
        pl.pallas_export_experimental(dynamic_shapes=False),
    ):
        mlir = str(jax.export.export(fn, platforms=["tpu"])(*args).mlir_module())
    assert "streaming_topk" in mlir
    # `jnp.searchsorted` emits a tiny scalar binary-search `while`, so walk
    # balanced `{...}` regions of every `stablehlo.while` and verify none of
    # them call `streaming_topk`.
    pos_idx = 0
    while True:
        idx = mlir.find("stablehlo.while", pos_idx)
        if idx < 0:
            break
        depth = 0
        seen_brace = False
        end = idx
        for end in range(idx, len(mlir)):
            ch = mlir[end]
            if ch == "{":
                depth += 1
                seen_brace = True
            elif ch == "}":
                depth -= 1
                if seen_brace and depth == 0:
                    # `stablehlo.while` has two `{...}` regions (`cond`, `body`).
                    next_non_ws = mlir[end + 1 :].lstrip()
                    if not next_non_ws.startswith("{"):
                        break
        while_block = mlir[idx : end + 1]
        assert "streaming_topk" not in while_block
        pos_idx = end + 1
    assert mlir.count("call @streaming_topk") == -(-tokens // 256)
    # A chunk's scorer waits on the selection two chunks back.
    if tokens > 2 * 256:
        assert "stablehlo.optimization_barrier" in mlir


@pytest.mark.parametrize("shards", (2, 8, 3))
def test_row_sharded_select_matches_unsharded(shards):
    """Each shard selects a slice of the rows and all-gathers: every shard ends
    with the unsharded rows. 3 shards do not divide the bucket: every shard
    selects every row."""
    layout = _small_layout(block_size=64, num_spec=0)
    # `topk_pools=4`: most rows see more pools than they select.
    spec = Glm53DsaIndexerSpec(layout, H, D, 4, 256, 1)
    rng = np.random.default_rng(3)
    tokens, seqs, pages = 64, 4, 4
    pos = np.zeros(tokens, np.int32)
    pos[:3] = [84, 79, 75]
    pos[3:50] = np.arange(10, 57, dtype=np.int32)
    tables = np.full((seqs, pages), -1, np.int32)
    tables[:4] = np.arange(1, 17, dtype=np.int32).reshape(4, 4)
    meta = (
        jnp.asarray(pos),
        jnp.asarray([85, 80, 76, 57], jnp.int32),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray([0, 1, 2, 3, 50], jnp.int32),
        jnp.asarray([3, 3, 4], jnp.int32),
    )
    aux, _ = glm53_dsa_indexer_core(
        jnp.zeros((20, layout.aux_rows, 128), jnp.uint32),
        *(
            jnp.asarray(rng.standard_normal(shape, np.float32), jnp.bfloat16)
            for shape in ((tokens, H, D), (tokens, D), (tokens, D))
        ),
        jnp.zeros((tokens, H), jnp.float32),
        jnp.asarray(rng.standard_normal((K, D), np.float32)),
        *meta,
        spec=spec,
        use_kernels=False,
    )
    args = (
        aux,
        jnp.asarray(rng.standard_normal((tokens, H, D), np.float32), jnp.bfloat16),
        jnp.asarray(np.abs(rng.standard_normal((tokens, H), np.float32)) + 0.1),
        *meta,
    )
    expected = glm53_dsa_indexer_select(*args, spec=spec, use_kernels=False)
    # A named vmap axis stands in for the TP mesh axis of `shard_map`.
    sharded = jax.vmap(
        lambda index: glm53_dsa_indexer_select(
            *args,
            spec=spec,
            row_axis="tp",
            row_shards=shards,
            row_index=index[None],
            use_kernels=False,
        ),
        axis_name="tp",
    )(jnp.arange(shards, dtype=jnp.int32))
    for got in np.asarray(sharded):
        np.testing.assert_array_equal(got, np.asarray(expected))
    if tokens % shards:
        return
    # keep_local_rows: no all-gather; a shard's own rows equal the unsharded
    # rows and every other row is the padding row.
    local = jax.vmap(
        lambda index: glm53_dsa_indexer_select(
            *args,
            spec=spec,
            row_axis="tp",
            row_shards=shards,
            row_index=index[None],
            keep_local_rows=True,
            use_kernels=False,
        ),
        axis_name="tp",
    )(jnp.arange(shards, dtype=jnp.int32))
    rows = tokens // shards
    padding = np.full(spec.topk_width, -1, np.int32)
    padding[0] = 0
    for shard, got in enumerate(np.asarray(local)):
        mine = slice(shard * rows, (shard + 1) * rows)
        np.testing.assert_array_equal(got[mine], np.asarray(expected)[mine])
        others = np.delete(got, np.arange(tokens)[mine], axis=0)
        assert (others == padding).all()


@pytest.mark.parametrize(
    "shards, query_size, tokens, block, end",
    # A decode bucket: contiguous shards, the second starting inside a
    # request's query tile (query size 4, a request of rows [3, end)). Prefill
    # sized steps: rows dealt to the shards in 8-row blocks, scored in 16-row
    # query tiles; the last scored in two chunks per shard (the second in
    # 32-row tiles), its long request holding several of a shard's blocks (one
    # scorer group across them).
    ((16, 4, 32, 2, 25), (8, 1, 128, 8, 25), (8, 1, 512, 8, 203)),
)
def test_row_shard_pallas_scorer_matches_unsharded(
    shards, query_size, tokens, block, end
):
    """A shard's rows scored by the Pallas scorer equal the unsharded rows, and
    the all-gathered shards land on their step rows."""
    from unittest import mock

    from jax._src import tpu_info as src_tpu_info
    from jax.experimental.pallas import tpu as pltpu

    info = src_tpu_info.get_tpu_info_for_chip(src_tpu_info.ChipVersion.TPU_7X, 1)
    layout = _small_layout(block_size=64, num_spec=query_size - 1)
    spec = Glm53DsaIndexerSpec(layout, H, D, 4, 256, query_size)
    rng = np.random.default_rng(5)
    seqs, pages = 8, 4
    pos = np.zeros(tokens, np.int32)
    pos[0], pos[1], pos[2] = 84, 79, 75
    pos[3:end] = np.arange(50, 47 + end, dtype=np.int32)
    tables = np.full((seqs, pages), -1, np.int32)
    tables[:4] = np.arange(1, 17, dtype=np.int32).reshape(4, 4)
    meta = (
        jnp.asarray(pos),
        jnp.asarray([85, 80, 76, 47 + end, 0, 0, 0, 0], jnp.int32),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray([0, 1, 2, 3, end, end, end, end, end], jnp.int32),
        jnp.asarray([3, 4, 4], jnp.int32),
    )
    aux, _ = glm53_dsa_indexer_core(
        jnp.zeros((40, layout.aux_rows, 128), jnp.uint32),
        *(
            jnp.asarray(rng.standard_normal(shape, np.float32), jnp.bfloat16)
            for shape in ((tokens, H, D), (tokens, D), (tokens, D))
        ),
        jnp.zeros((tokens, H), jnp.float32),
        jnp.asarray(rng.standard_normal((K, D), np.float32)),
        *meta,
        spec=spec,
        use_kernels=False,
    )
    args = (
        aux,
        jnp.asarray(rng.standard_normal((tokens, H, D), np.float32), jnp.bfloat16),
        jnp.asarray(np.abs(rng.standard_normal((tokens, H), np.float32)) + 0.1),
        *meta,
    )
    kernel = functools.partial(
        glm53_dsa_indexer_select,
        spec=spec,
        use_kernels=True,
        scorer_interpret=True,
    )
    local = tokens // shards
    with (
        mock.patch.object(pltpu, "get_tpu_info", return_value=info),
        mock.patch.object(indexer_op, "_PREFILL_QUERY_CHUNK", 32),
    ):
        expected = np.asarray(kernel(*args))
        for shard in range(shards):
            blocks = np.arange(shard, tokens // block, shards)
            rows = (blocks[:, None] * block + np.arange(block)).reshape(-1)
            assert rows.size == local

            def place(packed, axis_name, axis, tiled, shard=shard):
                # Shard-major slots; the other shards' pools stay empty here.
                full = jnp.full((tokens, packed.shape[1]), kpool.PACKED_POOL_NONE)
                return full.at[shard * local : (shard + 1) * local].set(packed)

            with mock.patch.object(jax.lax, "all_gather", side_effect=place):
                got = kernel(
                    *args,
                    row_axis="tp",
                    row_shards=shards,
                    row_index=jnp.asarray([shard], jnp.int32),
                )
            got = np.asarray(got)
            np.testing.assert_array_equal(got[rows], expected[rows])


@pytest.mark.parametrize("seqs", (8, 64))
def test_padded_mixed_batch_pallas_scorer_matches_reference(seqs):
    """When `query_start_loc[num_seqs:] == valid_end < tokens` (a padded step,
    e.g. `[1, 1, 1, 22]` padded to bucket `32`), the Pallas scorer
    `while_loop` must advance past `valid_end` to `tokens` instead of spinning,
    also with more request slots than rows (max_num_seqs > bucket).
    """
    from unittest import mock

    from jax._src import tpu_info as src_tpu_info
    from jax.experimental.pallas import tpu as pltpu

    info = src_tpu_info.get_tpu_info_for_chip(src_tpu_info.ChipVersion.TPU_7X, 1)
    layout = _small_layout(block_size=64, num_spec=0)
    # `topk_pools=4`: rows with `seq_lens >= 72` see more pools than they select.
    spec = Glm53DsaIndexerSpec(layout, H, D, 4, 256, 1)
    rng = np.random.default_rng(42)
    tokens, pages = 32, 4
    aux = jnp.zeros((40, layout.aux_rows, 128), jnp.uint32)
    q = jnp.asarray(rng.standard_normal((tokens, H, D), np.float32), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((tokens, D), np.float32), jnp.bfloat16)
    gate = jnp.asarray(rng.standard_normal((tokens, D), np.float32), jnp.bfloat16)
    weights = jnp.asarray(np.abs(rng.standard_normal((tokens, H), np.float32)) + 0.1)
    ape = jnp.asarray(rng.standard_normal((K, D), np.float32))
    pos = np.zeros(tokens, np.int32)
    pos[0], pos[1], pos[2] = 84, 79, 75
    pos[3:25] = np.arange(50, 72, dtype=np.int32)
    seq_lens = jnp.asarray([85, 80, 76, 72] + [0] * (seqs - 4), jnp.int32)
    tables = np.full((seqs, pages), -1, np.int32)
    tables[:4] = np.arange(1, 17, dtype=np.int32).reshape(4, 4)
    qsl = jnp.asarray([0, 1, 2, 3] + [25] * (seqs - 3), jnp.int32)
    dist = jnp.asarray([3, 4, 4], jnp.int32)
    call_args = (
        aux,
        q,
        k,
        gate,
        weights,
        ape,
        jnp.asarray(pos),
        seq_lens,
        jnp.asarray(tables.reshape(-1)),
        qsl,
        dist,
    )
    aux_ref, rows_ref = glm53_dsa_indexer_core(*call_args, spec=spec, use_kernels=False)
    with mock.patch.object(pltpu, "get_tpu_info", return_value=info):
        aux_ker, rows_ker = glm53_dsa_indexer_core(
            *call_args, spec=spec, use_kernels=True, scorer_interpret=True
        )
    np.testing.assert_array_equal(np.asarray(aux_ker), np.asarray(aux_ref))
    # Unordered top-k pool sets must match row-by-row; padding rows read `[0]`.
    for row in range(tokens):
        got = sorted(int(x) for x in np.asarray(rows_ker[row]) if x >= 0)
        exp = sorted(int(x) for x in np.asarray(rows_ref[row]) if x >= 0)
        assert got == exp
