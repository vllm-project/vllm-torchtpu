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
"""Packed compressed keys: slot ``s`` of a shared page equals an unpacked page.

The Pallas writers run in TPU interpret mode on CPU. Interpret mode cannot
bitcast refs, so the carrier is the BF16 pool (two BF16 rows per pair), whose
pair addressing is the FP8 carrier's.
"""

import functools
import logging
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen4_exp.experimental import envs as qwen4_envs
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
    compressed_write,
    fused_kv_write,
    pooled_qsa,
)

RATIO = 4
PAGES, TOKENS_PER_PAGE, WIDTH = 7, 512, 256
# One layer's compressed keys for a manager page: 512 / 4 rows = 64 pairs.
LAYER_PAIRS = TOKENS_PER_PAGE // (2 * RATIO)
PAIRS_PER_PAGE = TOKENS_PER_PAGE
SLOTS = PAIRS_PER_PAGE // LAYER_PAIRS


@pytest.fixture
def interpret(monkeypatch):
    monkeypatch.setattr(
        sys.modules["vllm_torchtpu.logger"]._LazyVllmLogger,
        "_resolve",
        lambda self: logging.getLogger(self._name),
    )
    monkeypatch.setattr(
        pooled_qsa.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )


def region(pool, slot):
    pairs = np.asarray(pool).reshape(PAGES, PAIRS_PER_PAGE, 2, WIDTH)
    return pairs[:, slot * LAYER_PAIRS : (slot + 1) * LAYER_PAIRS]


def with_region0(pool, slot):
    """``pool`` whose slot-0 bytes are its slot-``slot`` bytes."""
    pairs = np.asarray(pool).reshape(PAGES, PAIRS_PER_PAGE, 2, WIDTH).copy()
    pairs[:, :LAYER_PAIRS] = region(pool, slot)
    return jnp.asarray(pairs.reshape(np.shape(pool)))


def step(starts, context, tokens):
    """Per-token request/logical positions of a ragged step."""
    starts = np.asarray(starts)
    req = np.zeros(tokens, np.int32)
    logical = np.zeros(tokens, np.int32)
    for r in range(len(context)):
        span = range(starts[r], starts[r + 1])
        req[span.start : span.stop] = r
        logical[span.start : span.stop] = context[r] + np.arange(len(span))
    valid = np.arange(tokens) < starts[-1]
    complete = valid & (logical % RATIO == RATIO - 1)
    return (
        jnp.asarray(complete),
        jnp.asarray(req),
        jnp.asarray(logical),
        jnp.asarray(starts, jnp.int32),
        jnp.asarray(context, jnp.int32),
    )


CASES = {
    # 128-token multiples take the tiled page writer, page-crossing included.
    "tiled_prefill": ([0, 128, 384], [0, 384], 384),
    # Odd offsets start and end on half-written pairs (read/modify/write).
    "partial_pairs": ([0, 37, 100, 101], [4, 509, 3], 104),
    "decode": ([0, 1, 2, 3, 3], [3, 7, 1022, 0], 8),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_packed_write_matches_unpacked_per_layer(interpret, case):
    starts, context, tokens = CASES[case]
    complete, req, logical, starts, context = step(starts, context, tokens)
    rng = np.random.default_rng(len(case))
    half_init = rng.normal(size=(PAGES, TOKENS_PER_PAGE, 1, 2, 128))
    initial = jnp.asarray(np.concatenate([half_init, half_init], axis=-1), jnp.bfloat16)
    table = jnp.asarray([[3, 5, 0], [1, 6, 2], [4, 0, 0], [0, 0, 0]], jnp.int32)
    table = table[: len(context)]
    slots = (0, 1, SLOTS - 1)
    keys = [jnp.asarray(rng.normal(size=(tokens, 128)), jnp.bfloat16) for _ in slots]
    write = jax.jit(pooled_qsa.write_compressed, static_argnames=("ratio", "slot"))
    packed = initial
    for slot, k in zip(slots, keys):
        packed = write(
            packed,
            k,
            complete,
            req,
            logical,
            starts,
            context,
            table,
            ratio=RATIO,
            slot=slot,
        )
    for slot, k in zip(slots, keys):
        unpacked = write(
            with_region0(initial, slot),
            k,
            complete,
            req,
            logical,
            starts,
            context,
            table,
            ratio=RATIO,
        )
        np.testing.assert_array_equal(region(packed, slot), region(unpacked, 0))
        # The unpacked writer touches only slot 0 of its pages.
        for other in range(1, SLOTS):
            np.testing.assert_array_equal(
                region(unpacked, other), region(with_region0(initial, slot), other)
            )
    for slot in set(range(SLOTS)) - set(slots):
        np.testing.assert_array_equal(region(packed, slot), region(initial, slot))
    assert bool(complete.any())
    assert not np.array_equal(np.asarray(packed), np.asarray(initial))


def test_unpacked_write_is_unchanged_by_slot_zero(interpret):
    starts, context, tokens = CASES["partial_pairs"]
    complete, req, logical, starts, context = step(starts, context, tokens)
    rng = np.random.default_rng(3)
    pool = jnp.asarray(
        rng.normal(size=(PAGES, TOKENS_PER_PAGE, 1, 2, WIDTH)), jnp.bfloat16
    )
    keys = jnp.asarray(rng.normal(size=(tokens, 128)), jnp.bfloat16)
    table = jnp.asarray([[3, 5, 0], [1, 6, 2], [4, 0, 0]], jnp.int32)
    args = (pool, keys, complete, req, logical, starts, context, table, RATIO)
    lower = jax.jit(pooled_qsa.write_compressed, static_argnums=(8, 9)).lower
    assert lower(*args).as_text() == lower(*args, 0).as_text()


def gather_pages(query, scale, cache, lengths, pages, *args, **kwargs):
    """Stand-in for the TPU top-k: expose exactly the key pages it was given."""
    return cache[pages]


@pytest.mark.parametrize("prefill", [False, True])
def test_packed_selection_reads_the_layer_slot(monkeypatch, interpret, prefill):
    monkeypatch.setattr(pooled_qsa, "streamindex_topk", gather_pages)
    # The decode chunk bound reads TPU scalar memory; one chunk suffices here.
    monkeypatch.setattr(pooled_qsa, "decode_query_chunk_size", lambda pages: 1 << 20)
    rng = np.random.default_rng(11)
    pool = jnp.asarray(
        rng.normal(size=(PAGES, TOKENS_PER_PAGE, 1, 2, WIDTH)), jnp.bfloat16
    )
    table = jnp.asarray([[3, 5], [1, 6], [4, 2]], jnp.int32)
    requests = len(table)
    tokens = 2 * requests if prefill else requests
    starts = jnp.arange(requests + 1, dtype=jnp.int32) * (tokens // requests)
    context = jnp.asarray([5, 600, 900], jnp.int32)
    req = jnp.repeat(jnp.arange(requests, dtype=jnp.int32), tokens // requests)
    query = jnp.asarray(rng.normal(size=(tokens, 4, 128)), jnp.bfloat16)
    lengths = context[req] + 1
    select = functools.partial(
        pooled_qsa.select_blocks,
        query,
        lengths=lengths,
        table=table,
        req=req,
        starts=starts,
        context=context,
        ratio=RATIO,
        block_topk=16,
    )
    for slot in (1, 3, SLOTS - 1):
        packed = select(pool=pool, slot=slot)
        unpacked = select(pool=with_region0(pool, slot))
        np.testing.assert_array_equal(np.asarray(packed), np.asarray(unpacked))
    np.testing.assert_array_equal(
        np.asarray(select(pool=pool)), np.asarray(select(pool=pool, slot=0))
    )
    with pytest.raises(AssertionError, match="slot exceeds"):
        select(pool=pool, slot=SLOTS)


def region_128(pool, slot):
    row_slot = slot % SLOTS
    lane_half = slot // SLOTS
    pairs = np.asarray(pool).reshape(PAGES, PAIRS_PER_PAGE, 2, WIDTH)
    return pairs[
        :,
        row_slot * LAYER_PAIRS : (row_slot + 1) * LAYER_PAIRS,
        :,
        lane_half * 128 : (lane_half + 1) * 128,
    ]


def with_region0_128(pool, slot):
    """``pool`` whose slot-0 first-128-lane region holds ``region_128(pool, slot)``."""
    pairs = np.asarray(pool).reshape(PAGES, PAIRS_PER_PAGE, 2, WIDTH).copy()
    pairs[:, :LAYER_PAIRS, :, :128] = region_128(pool, slot)
    return jnp.asarray(pairs.reshape(np.shape(pool)))


@pytest.mark.parametrize("case", sorted(CASES))
def test_packed_128_write_matches_unpacked_and_preserves_partner_half(
    monkeypatch, interpret, case
):
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K_128", "1")
    monkeypatch.setattr(qwen4_envs, "QWEN4_EXP_PACK_COMPRESSED_K_128", True)
    starts, context, tokens = CASES[case]
    complete, req, logical, starts, context = step(starts, context, tokens)
    rng = np.random.default_rng(100 + len(case))
    half_init = rng.normal(size=(PAGES, TOKENS_PER_PAGE, 1, 2, 128))
    initial = jnp.asarray(np.concatenate([half_init, half_init], axis=-1), jnp.bfloat16)
    table = jnp.asarray([[3, 5, 0], [1, 6, 2], [4, 0, 0], [0, 0, 0]], jnp.int32)
    table = table[: len(context)]
    slots = (0, 1, SLOTS - 1, SLOTS, SLOTS + 1, 2 * SLOTS - 1)
    keys = [jnp.asarray(rng.normal(size=(tokens, 128)), jnp.bfloat16) for _ in slots]
    write = jax.jit(pooled_qsa.write_compressed, static_argnames=("ratio", "slot"))
    packed = initial
    for slot, k in zip(slots, keys):
        packed = write(
            packed,
            k,
            complete,
            req,
            logical,
            starts,
            context,
            table,
            ratio=RATIO,
            slot=slot,
        )
    for slot, k in zip(slots, keys):
        unpacked = write(
            with_region0_128(initial, slot),
            k,
            complete,
            req,
            logical,
            starts,
            context,
            table,
            ratio=RATIO,
            slot=0,
        )
        np.testing.assert_array_equal(region_128(packed, slot), region_128(unpacked, 0))
    for slot in set(range(2 * SLOTS)) - set(slots):
        np.testing.assert_array_equal(
            region_128(packed, slot), region_128(initial, slot)
        )
    with pytest.raises(AssertionError, match="slot exceeds"):
        pooled_qsa.compressed_pairs(
            initial,
            keys[0],
            complete,
            req,
            logical,
            starts,
            context,
            table,
            RATIO,
            slot=2 * SLOTS,
        )


@pytest.mark.parametrize("lean", [False, True])
def test_packed_128_write_runs_pairs_and_fused_layer(monkeypatch, interpret, lean):
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K_128", "1")
    monkeypatch.setattr(qwen4_envs, "QWEN4_EXP_PACK_COMPRESSED_K_128", True)
    monkeypatch.setattr(
        compressed_write.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    monkeypatch.setattr(
        fused_kv_write.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    monkeypatch.setattr(
        fused_kv_write,
        "lean_writer_enabled",
        lambda: lean,
    )
    starts, context, tokens = CASES["partial_pairs"]
    complete, req, logical, starts, context = step(starts, context, tokens)
    rng = np.random.default_rng(77 + int(lean))
    half_init = rng.normal(size=(PAGES, TOKENS_PER_PAGE, 1, 2, 128))
    initial = jnp.asarray(np.concatenate([half_init, half_init], axis=-1), jnp.bfloat16)
    table = jnp.asarray([[3, 5, 0], [1, 6, 2], [4, 0, 0]], jnp.int32)
    k0 = jnp.asarray(rng.normal(size=(tokens, 128)), jnp.bfloat16)
    k8 = jnp.asarray(rng.normal(size=(tokens, 128)), jnp.bfloat16)

    # Reference via write_compressed on slots 0 and SLOTS (partner halves of row_slot 0).
    ref_write = jax.jit(pooled_qsa.write_compressed, static_argnames=("ratio", "slot"))
    expected = ref_write(
        initial, k0, complete, req, logical, starts, context, table, ratio=RATIO, slot=0
    )
    expected = ref_write(
        expected,
        k8,
        complete,
        req,
        logical,
        starts,
        context,
        table,
        ratio=RATIO,
        slot=SLOTS,
    )

    # write_runs + write_pairs
    view = initial.reshape(-1, 2, WIDTH)
    p0, w0, m0, v0 = pooled_qsa.compressed_pairs(
        initial, k0, complete, req, logical, starts, context, table, RATIO, slot=0
    )
    p8, w8, m8, v8 = pooled_qsa.compressed_pairs(
        initial, k8, complete, req, logical, starts, context, table, RATIO, slot=SLOTS
    )
    view_runs = compressed_write.write_runs(
        view, p0, w0, m0, v0, len(context), RATIO, lane_offset=0
    )
    view_runs = compressed_write.write_runs(
        view_runs, p8, w8, m8, v8, len(context), RATIO, lane_offset=128
    )
    np.testing.assert_array_equal(
        np.asarray(view_runs.reshape(initial.shape)), np.asarray(expected)
    )
    view_pairs = compressed_write.write_pairs(view, p0, w0, m0, v0, lane_offset=0)
    view_pairs = compressed_write.write_pairs(
        view_pairs, p8, w8, m8, v8, lane_offset=128
    )
    np.testing.assert_array_equal(
        np.asarray(view_pairs.reshape(initial.shape)), np.asarray(expected)
    )

    # fused_kv_write: verify comp_lane_width flows through lean_comp_fields &
    # invalid windows fail closed (fused_kv_write uses typed_ldst which hits
    # JAX's ReshapeTransform limitation under CPU interpret mode).
    assert (
        fused_kv_write.lean_comp_fields(w0, m0, 128)[2].shape == (tokens, 2, 128)
    )
    with pytest.raises(ValueError, match="out of bounds"):
        fused_kv_write.fused_layer_write(
            initial,
            main_rows=jnp.zeros((tokens, 1, 2, WIDTH), jnp.bfloat16),
            main_page=jnp.zeros((tokens,), jnp.int32),
            main_offset=jnp.zeros((tokens,), jnp.int32),
            main_valid=jnp.zeros((tokens,), jnp.int32),
            main_slot=None,
            comp_pair=p8,
            comp_write=w8,
            comp_mask=m8,
            comp_values=v8,
            ring=jnp.zeros((len(context), 128), jnp.bfloat16),
            tags=jnp.zeros((len(context), 4), jnp.int32),
            ring_ids=jnp.zeros((len(context),), jnp.int32),
            comp_lane_offset=128,
            comp_lane_width=256,
        )


def test_packed_128_end_to_end_write_and_streamindex_topk(monkeypatch, interpret):
    """End-to-end check: write two partner halves (slots 0 and SLOTS) with
    ``write_compressed``, then verify ``StreamIndexKVBufferedRef`` and
    ``streamindex_topk`` TPU7x lowering select the matching 128-lane half."""
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.streamindex_topk import (
        bref_override,
    )

    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K_128", "1")
    monkeypatch.setattr(qwen4_envs, "QWEN4_EXP_PACK_COMPRESSED_K_128", True)
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(pooled_qsa, "decode_query_chunk_size", lambda pages: 1 << 20)
    rng = np.random.default_rng(314)
    half_init = rng.normal(size=(PAGES, TOKENS_PER_PAGE, 1, 2, 128))
    initial = jnp.asarray(np.concatenate([half_init, half_init], axis=-1), jnp.bfloat16)
    table = jnp.asarray([[1, 3], [4, 2]], jnp.int32)
    tokens = 256
    starts = jnp.asarray([0, 128, 256], jnp.int32)
    context = jnp.asarray([0, 0], jnp.int32)
    complete, req, logical, starts, context = step(starts, context, tokens)
    shared_keys = jnp.asarray(rng.normal(size=(tokens, 128)), jnp.bfloat16)
    noise_keys = jnp.asarray(rng.normal(size=(tokens, 128)), jnp.bfloat16) * 5.0

    # Pack shared_keys into slot 0 and noise into slot SLOTS on pool_a,
    # and the reverse on pool_b.
    pool_a = pooled_qsa.write_compressed(
        initial, shared_keys, complete, req, logical, starts, context, table, RATIO, slot=0
    )
    pool_a = pooled_qsa.write_compressed(
        pool_a, noise_keys, complete, req, logical, starts, context, table, RATIO, slot=SLOTS
    )
    pool_b = pooled_qsa.write_compressed(
        initial, noise_keys, complete, req, logical, starts, context, table, RATIO, slot=0
    )
    pool_b = pooled_qsa.write_compressed(
        pool_b, shared_keys, complete, req, logical, starts, context, table, RATIO, slot=SLOTS
    )

    # Verify the BufferedRef reader slices exact [0, 128) vs [128, 256) halves
    # so pool_a[:, ..., :128] equals pool_b[:, ..., 128:256].
    rows_per_page = 128 // (2 * RATIO)
    cache_a = pool_a.reshape(-1, rows_per_page, 2, WIDTH)
    cache_b = pool_b.reshape(-1, rows_per_page, 2, WIDTH)

    class _SliceProbeRef:
        def __init__(self, arr):
            self._arr = np.asarray(arr)
            self.shape = self._arr.shape

        @property
        def at(self):
            class _At:
                def __init__(self, arr):
                    self._arr = arr

                def __getitem__(self, key):
                    idx, ell, ds = key
                    assert ell is Ellipsis
                    return self._arr[idx, ..., ds.start : ds.start + ds.size]

            return _At(self._arr)

    spec = pl.BlockSpec((1, rows_per_page, 2, 128))
    ref_0 = bref_override.StreamIndexKVBufferedRef.input(
        spec, jnp.bfloat16, 2, True, 8, rows_per_page, 2, 8, 2, lanes=128, lane_offset=0
    )
    ref_8 = bref_override.StreamIndexKVBufferedRef.input(
        spec, jnp.bfloat16, 2, True, 8, rows_per_page, 2, 8, 2, lanes=128, lane_offset=128
    )
    assert ref_0.lane_offset == 0 and ref_8.lane_offset == 128
    assert ref_0.lanes == 128 and ref_8.lanes == 128
    for p_id in range(PAGES * (TOKENS_PER_PAGE // 128)):
        np.testing.assert_array_equal(
            ref_0.row_source(_SliceProbeRef(cache_a), p_id),
            ref_8.row_source(_SliceProbeRef(cache_b), p_id),
        )


@pytest.mark.parametrize("prefill", [False, True])
def test_packed_128_selection_reads_both_halves(monkeypatch, interpret, prefill):
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K_128", "1")
    monkeypatch.setattr(qwen4_envs, "QWEN4_EXP_PACK_COMPRESSED_K_128", True)
    seen = []

    def gather_half(query, scale, cache, lengths, pages, *args, **kwargs):
        seen.append(kwargs.get("components"))
        comp = kwargs["components"]
        offset = comp.key_lane_offset
        lanes = comp.key_lanes or cache.shape[-1] - offset
        return cache[pages][..., offset : offset + lanes]

    monkeypatch.setattr(pooled_qsa, "streamindex_topk", gather_half)
    monkeypatch.setattr(pooled_qsa, "decode_query_chunk_size", lambda pages: 1 << 20)
    rng = np.random.default_rng(29 + int(prefill))
    pool = jnp.asarray(
        rng.normal(size=(PAGES, TOKENS_PER_PAGE, 1, 2, WIDTH)), jnp.bfloat16
    )
    table = jnp.asarray([[3, 5], [1, 6], [4, 2]], jnp.int32)
    requests = len(table)
    tokens = 2 * requests if prefill else requests
    starts = jnp.arange(requests + 1, dtype=jnp.int32) * (tokens // requests)
    context = jnp.asarray([5, 600, 900], jnp.int32)
    req = jnp.repeat(jnp.arange(requests, dtype=jnp.int32), tokens // requests)
    query = jnp.asarray(rng.normal(size=(tokens, 4, 128)), jnp.bfloat16)
    lengths = context[req] + 1
    select = functools.partial(
        pooled_qsa.select_blocks,
        query,
        lengths=lengths,
        table=table,
        req=req,
        starts=starts,
        context=context,
        ratio=RATIO,
        block_topk=16,
    )
    for slot in (0, 1, SLOTS - 1, SLOTS, SLOTS + 1, 2 * SLOTS - 1):
        packed = select(pool=pool, slot=slot)
        comp = seen[-1]
        assert comp.key_lanes == 128
        assert comp.key_lane_offset == (0 if slot < SLOTS else 128)
        unpacked = select(pool=with_region0_128(pool, slot), slot=0)
        np.testing.assert_array_equal(np.asarray(packed), np.asarray(unpacked))
    with pytest.raises(AssertionError, match="slot exceeds"):
        select(pool=pool, slot=2 * SLOTS)


def test_packed_128_lowers_on_tpu7x(monkeypatch):
    """Verify 128-lane offset writes and StreamIndex reads lower cleanly to TPU7x."""
    monkeypatch.setattr(
        sys.modules["vllm_torchtpu.logger"]._LazyVllmLogger,
        "_resolve",
        lambda self: logging.getLogger(self._name),
    )
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K_128", "1")
    monkeypatch.setattr(qwen4_envs, "QWEN4_EXP_PACK_COMPRESSED_K_128", True)
    monkeypatch.setattr(qwen4_envs, "QWEN4_EXP_PACK_COMPRESSED_K", True)
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    shape = jax.ShapeDtypeStruct
    with jax.sharding.use_abstract_mesh(mesh):
        write_hlo = (
            jax.jit(
                functools.partial(
                    pooled_qsa.write_compressed, ratio=RATIO, slot=SLOTS + 1
                )
            )
            .trace(
                shape((PAGES, TOKENS_PER_PAGE, 1, 2, WIDTH), jnp.bfloat16),
                shape((32, 128), jnp.bfloat16),
                shape((32,), jnp.bool_),
                shape((32,), jnp.int32),
                shape((32,), jnp.int32),
                shape((5,), jnp.int32),
                shape((4,), jnp.int32),
                shape((4, 2), jnp.int32),
            )
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        for n_q, req_arr in (
            (4, shape((4,), jnp.int32)),
            (16, shape((16,), jnp.int32)),
        ):
            sel_hlo = (
                jax.jit(
                    functools.partial(
                        pooled_qsa.select_blocks, ratio=RATIO, block_topk=128, slot=SLOTS + 1
                    )
                )
                .trace(
                    shape((n_q, 4, 128), jnp.bfloat16),
                    shape((PAGES, TOKENS_PER_PAGE, 1, 2, WIDTH), jnp.bfloat16),
                    shape((n_q,), jnp.int32),
                    shape((4, 2), jnp.int32),
                    req_arr,
                    shape((5,), jnp.int32),
                    shape((4,), jnp.int32),
                )
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )
            assert "StreamIdx" in sel_hlo
            assert "-l128-o128" in sel_hlo
    assert write_hlo
    from vllm_torchtpu import envs as top_envs

    assert "QWEN4_EXP_PACK_COMPRESSED_K_128" in top_envs.environment_variables
    with monkeypatch.context() as mp:
        mp.delenv("QWEN4_EXP_PACK_COMPRESSED_K_128", raising=False)
        assert top_envs.environment_variables["QWEN4_EXP_PACK_COMPRESSED_K_128"]() is False
