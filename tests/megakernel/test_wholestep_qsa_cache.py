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
"""Whole-step post-kernel QSA cache writes vs the stock QSA layers (CPU, Pallas
interpret).

Two QSA layers share one unified pool the way the served Qwen3.8 packs it (main KV pages
paired: slots 0 / 1; compressed keys packed: slots 0 / 1). Stock: `pooled_qsa_step` per
layer, in layer order (selection and attention stubbed: they only read the pool). Whole
step: `wholestep_qsa_writes` from the same projections. The pool must be byte-identical
after each of two consecutive verify steps, the second advancing every request by its
accepted count only, so the first step's rejected drafts are overwritten exactly as
stock
overwrites them.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
import types

try:
    import vllm.logger  # noqa: F401
except (
    ImportError
):  # CPU venv without vllm: the kernels only need a logger and the KV layout.
    _vllm = types.ModuleType("vllm")
    _envs = types.ModuleType("vllm.envs")
    _envs.VLLM_KV_CACHE_LAYOUT = "NHD"
    _logger = types.ModuleType("vllm.logger")

    def _init_logger(name):
        log = logging.getLogger(name)
        log.warning_once = log.info_once = log.debug_once = log.warning
        return log

    _logger.init_logger = _init_logger
    _vllm.envs, _vllm.logger = _envs, _logger
    sys.modules.update({"vllm": _vllm, "vllm.envs": _envs, "vllm.logger": _logger})

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp import pooled_qsa
from vllm_torchtpu.kernels.qwen4_exp.qsa_state import read_ring_and_tags
from vllm_torchtpu.megakernel_runtime.qwen38_wholestep_cache import (
    QSALayerCache,
    wholestep_qsa_writes,
)
from vllm_torchtpu.megakernel_runtime.qwen38_wholestep_inputs import ring_page_ids

PAGES, PAGE_ROWS, WIDTH = 48, 512, 256
HEAD_DIM, INDEX_DIM, HEADS, INDEX_HEADS = 256, 128, 2, 2
RATIO, TOPK, ROTARY, T = 4, 64, 64, 4
LAYERS = [
    QSALayerCache(compressed_slot=0, main_slot=0, k_scale=0.375, v_scale=2.5),
    QSALayerCache(compressed_slot=1, main_slot=1, k_scale=0.5, v_scale=1.25),
]


@pytest.fixture
def interpret(monkeypatch):
    original = pl.pallas_call
    monkeypatch.setattr(
        pl, "pallas_call", lambda *a, **k: original(*a, **{**k, "interpret": True})
    )
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(
        pooled_qsa,
        "select_blocks",
        lambda query, *a, block_topk, **k: jnp.zeros(
            (len(query), block_topk), jnp.int32
        ),
    )
    monkeypatch.setattr(
        pooled_qsa,
        "qsa_attention",
        lambda q, gate, blocks, lengths, table, pool, *a, **k: (
            jnp.zeros(q.shape, jnp.bfloat16),
            pool,
        ),
    )


def raw(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


def tables(rng, contexts, active):
    """Per-request pages shared by both layers (paired / packed), distinct per
    request.
    """
    n, columns = len(contexts), 4
    free = iter(rng.permutation(np.arange(1, PAGES)))
    main = np.zeros((n, columns), np.int32)
    comp = np.zeros((n, columns), np.int32)
    rings = [np.zeros((n, 8), np.int32) for _ in LAYERS]
    for r in range(n):
        if active[r]:
            for c in range((contexts[r] + 2 * T) // PAGE_ROWS + 1):
                main[r, c], comp[r, c] = next(free), next(free)
            for ring in rings:
                ring[r, 0] = next(free)
    return main, comp, rings


def step_inputs(rng, contexts, active):
    lens = np.where(active, T, 0)
    starts = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    positions = np.zeros(len(contexts) * T, np.int32)
    for r in range(len(contexts)):
        positions[starts[r] : starts[r + 1]] = contexts[r] + np.arange(lens[r])

    def normal(*shape):
        return jnp.asarray(rng.normal(0, 1, shape), jnp.bfloat16)

    rows = len(positions)
    per_layer = [
        dict(
            qgate=normal(rows, 2 * HEADS * HEAD_DIM),
            key=normal(rows, HEAD_DIM),
            value=normal(rows, HEAD_DIM),
            index_qk=normal(rows, (INDEX_HEADS + 1) * INDEX_DIM),
            nq=normal(HEAD_DIM),
            nk=normal(HEAD_DIM),
            niq=normal(INDEX_DIM),
            nik=normal(INDEX_DIM),
        )
        for _ in LAYERS
    ]
    return jnp.asarray(positions), jnp.asarray(starts), per_layer


def stock(pool, per_layer, positions, trig, starts, context, main, comp, rings):
    step = jax.jit(
        pooled_qsa.pooled_qsa_step,
        static_argnames=(
            "compress_ratio",
            "token_topk",
            "norm_eps",
            "rotary_dim",
            "k_scale",
            "v_scale",
            "compressed_slot",
            "main_slot",
            "max_query_len",
        ),
    )
    for p, lay, ring in zip(per_layer, LAYERS, rings):
        pool, _, _ = step(
            p["qgate"],
            p["key"],
            p["value"],
            p["index_qk"],
            p["nq"],
            p["nk"],
            p["niq"],
            p["nik"],
            positions,
            trig,
            pool,
            starts,
            context,
            jnp.asarray(ring.reshape(-1)),
            jnp.asarray(main.reshape(-1)),
            jnp.asarray(comp.reshape(-1)),
            compress_ratio=RATIO,
            token_topk=TOPK,
            norm_eps=1e-6,
            rotary_dim=ROTARY,
            k_scale=lay.k_scale,
            v_scale=lay.v_scale,
            compressed_slot=lay.compressed_slot,
            main_slot=lay.main_slot,
            max_query_len=T,
        )
    return pool


def whole(
    pool,
    per_layer,
    positions,
    trig,
    starts,
    context,
    main,
    comp,
    rings,
    num_requests=None,
    batched=True,
    reuse_ring=False,
    uniform=False,
):
    fn = jax.jit(
        lambda pool,
        rows,
        norms,
        tabs,
        positions,
        trig,
        starts,
        context,
        ring_tags: wholestep_qsa_writes(
            pool,
            rows,
            norms,
            tabs,
            LAYERS,
            positions,
            trig,
            starts,
            context,
            compress_ratio=RATIO,
            norm_eps=1e-6,
            rotary_dim=ROTARY,
            max_query_len=T,
            num_requests=num_requests,
            batched=batched,
            ring_tags=ring_tags,
            # shared with the kernel inputs, as the whole-step call does
            ring_ids=ring_page_ids(
                [t[0] for t in tabs], len(context), min(len(context), num_requests)
            )
            if reuse_ring
            else None,
            # the kernel inputs' rope rows: padded past the step's tokens
            trig_rows=(
                jnp.pad(trig[positions], ((0, 3), (0, 0))) if reuse_ring else None
            ),
            uniform_rows=T if uniform else 0,
        )
    )
    rows = [(p["key"], p["value"], p["index_qk"][:, -INDEX_DIM:]) for p in per_layer]
    norms = [(p["nk"], p["nik"]) for p in per_layer]
    tabs = [
        (
            jnp.asarray(ring.reshape(-1)),
            jnp.asarray(main.reshape(-1)),
            jnp.asarray(comp.reshape(-1)),
        )
        for ring in rings
    ]
    ring_tags = None
    if reuse_ring:  # read before the writes, as the whole-step kernel inputs do
        live = np.diff(np.asarray(starts))[:num_requests] > 0
        ids = jnp.asarray(np.concatenate([np.where(live, r[:num_requests, 0], 0) for r in rings]))
        ring, tags = read_ring_and_tags(pool, ids, 8 * INDEX_DIM, 8 * 2)
        # as the whole-step call hands them over: the kernel's qsa_ring, zero rows
        # where the context is empty
        empty = np.tile(np.asarray(context)[:num_requests] == 0, len(rings))
        empty = jnp.asarray(empty).reshape((-1,) + (1,) * (ring.ndim - 1))
        ring_tags = (jnp.where(empty, 0, ring).astype(ring.dtype), tags)
    return fn(pool, rows, norms, tabs, positions, trig, starts, context, ring_tags)


# Contexts on every ring / compression-group phase and a page crossing; two idle rows.
CONTEXTS = [37, 0, 509, 0, 1022, 6, 3, 2]
ACTIVE = [True, True, True, False, True, True, False, True]
ACCEPTED = [1, 4, 2, 0, 3, 1, 0, 4]


@pytest.mark.parametrize(
    "fused,batched,stacked",
    [(False, False, False), (False, True, False), (True, False, False), (False, True, True)],
)  # the fused writer keeps the per-layer sequence (batched is ignored there)
@pytest.mark.parametrize("pad", [0, 4])
@pytest.mark.parametrize("unique", [False, True])
@pytest.mark.parametrize("reuse_ring", [False, True])
@pytest.mark.parametrize("one_call", [False, True])
def test_wholestep_qsa_writes_match_stock_over_two_steps(
    interpret, monkeypatch, fused, batched, stacked, pad, unique, reuse_ring, one_call
):
    """`pad` idle requests past the kernel's request count (the runner's max_num_seqs
    rows):
    the whole-step writer crops them (`num_requests`) and must still match stock.
    `stacked`: the layer-stacked writer (VLLM_TPU_MK_STACKED_QSA_WRITES); both paired
    layers name one main group. `one_call`: its writes in one call
    (VLLM_TPU_MK_ONE_CALL_QSA_WRITE, taken with the kernel inputs' ring read)."""
    if one_call and not (stacked and reuse_ring):
        pytest.skip("the one-call writer: stacked writes with the inputs' ring read")
    monkeypatch.setattr(envs, "VLLM_TPU_MK_ONE_CALL_QSA_WRITE", one_call)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_FUSED_KV_WRITE", fused)
    if unique and not stacked:
        pytest.skip("the unique compressed writer runs under the stacked writes only")
    if reuse_ring and (fused or not batched):
        pytest.skip("only the batched / stacked writers take the kernel inputs' ring read")
    monkeypatch.setattr(envs, "VLLM_TPU_MK_STACKED_QSA_WRITES", stacked)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE", unique)
    if stacked:
        monkeypatch.setattr(
            sys.modules[__name__],
            "LAYERS",
            [dataclasses.replace(lay, main_group="main") for lay in LAYERS],
        )
    rng = np.random.default_rng(7 + fused)
    contexts, active = CONTEXTS + [0] * pad, ACTIVE + [False] * pad
    main, comp, rings = tables(rng, contexts, active)
    pool0 = jnp.asarray(
        rng.normal(0, 1, (PAGES, PAGE_ROWS, 1, 4, WIDTH)), jnp.float8_e4m3fn
    )
    trig = jnp.pad(
        jnp.asarray(rng.normal(0, 1, (4096, ROTARY)), jnp.bfloat16),
        ((0, 0), (0, 128 - ROTARY)),
    )
    ctx = np.array(contexts, np.int32)
    p_stock = p_whole = pool0
    for _ in range(2):
        positions, starts, per_layer = step_inputs(rng, ctx, active)
        context = jnp.asarray(ctx)
        p_stock = stock(
            p_stock, per_layer, positions, trig, starts, context, main, comp, rings
        )
        p_whole = whole(
            p_whole,
            per_layer,
            positions,
            trig,
            starts,
            context,
            main,
            comp,
            rings,
            num_requests=len(CONTEXTS) if pad or reuse_ring else None,
            batched=batched,
            reuse_ring=reuse_ring,
        )
        assert not np.array_equal(raw(p_stock), raw(pool0)), "nothing written"
        np.testing.assert_array_equal(raw(p_whole), raw(p_stock))
        ctx = ctx + np.where(active, ACCEPTED + [0] * pad, 0).astype(np.int32)


@pytest.mark.parametrize("n,live", [(8, 8), (8, 5), (3, 3), (3, 2)])
def test_uniform_token_meta_is_the_stock_metadata(n, live):
    """A uniform verify step (live requests first, T tokens each, the rest idle): the
    gather-free `uniform_token_meta` gives `token_meta`'s validity for every token and
    its values for every valid one (the writers read nothing else), at token counts
    below, at and above the step's request rows (a partly filled bucket: fewer request
    rows than the kernel's)."""
    from vllm_torchtpu.kernels.qwen4_exp.qsa import token_meta, uniform_token_meta

    context = jnp.asarray([37, 0, 509, 1022, 6, 3, 2, 11][:n], jnp.int32)
    starts = jnp.asarray(T * np.minimum(np.arange(n + 1), live), jnp.int32)
    slots = jnp.where(starts[1:] > starts[:-1], jnp.arange(n, dtype=jnp.int32), -1)
    for count in (n * T, 4 * T, 16 * T, T):
        want = token_meta(count, starts, context, slots)
        got = uniform_token_meta(count, T, starts, context)
        valid = np.asarray(want.valid)
        np.testing.assert_array_equal(np.asarray(got.valid), valid)
        assert valid.sum() == min(count, live * T)
        for a, b in zip(want, got, strict=True):
            np.testing.assert_array_equal(np.asarray(a)[valid], np.asarray(b)[valid])


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("reuse_ring", [False, True])
@pytest.mark.parametrize("one_call", [False, True])
def test_uniform_rows_writes_match_stock_over_two_steps(
    interpret, monkeypatch, reuse_ring, short, one_call
):
    """The stacked writer with `uniform_rows` (the whole-step call's) on uniform
    verify steps, two idle rows last and two padding rows past the kernel's: the
    stock bytes. `short`: a partly filled bucket, the runner's request rows (5)
    fewer than the step's token slots (8 requests of T)."""
    if short and reuse_ring:
        pytest.skip("the helper's ring read assumes the kernel's request rows")
    if one_call and not reuse_ring:
        pytest.skip("the one-call writer is taken with the kernel inputs' ring read")
    for flag, value in (("VLLM_TPU_QSA_FUSED_KV_WRITE", False),
                        ("VLLM_TPU_MK_STACKED_QSA_WRITES", True),
                        ("VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE", True),
                        ("VLLM_TPU_MK_ONE_CALL_QSA_WRITE", one_call)):
        monkeypatch.setattr(envs, flag, value)
    monkeypatch.setattr(
        sys.modules[__name__],
        "LAYERS",
        [dataclasses.replace(lay, main_group="main") for lay in LAYERS],
    )
    rng = np.random.default_rng(11)
    contexts = [37, 509, 1022, 6, 3, 2, 0, 0]
    active = [True] * 6 + [False] * 2
    main, comp, rings = tables(rng, contexts + [0, 0], active + [False, False])
    pool0 = jnp.asarray(
        rng.normal(0, 1, (PAGES, PAGE_ROWS, 1, 4, WIDTH)), jnp.float8_e4m3fn
    )
    trig = jnp.pad(
        jnp.asarray(rng.normal(0, 1, (4096, ROTARY)), jnp.bfloat16),
        ((0, 0), (0, 128 - ROTARY)),
    )
    ctx = np.array(contexts + [0, 0], np.int32)
    act = active + [False, False]
    p_stock = p_whole = pool0
    rows = 5 if short else len(ctx)  # the runner's request rows
    for _ in range(2):
        positions, starts, per_layer = step_inputs(rng, ctx[:rows], act[:rows])
        count = len(contexts) * T
        positions = jnp.pad(positions, (0, max(0, count - len(positions))))[:count]
        per_layer = [{k: jnp.pad(v, ((0, max(0, count - len(v))), (0, 0)))[:count]
                      if v.ndim == 2 else v for k, v in p.items()} for p in per_layer]
        context = jnp.asarray(ctx[:rows])
        p_stock = stock(
            p_stock, per_layer, positions, trig, starts, context, main[:rows],
            comp[:rows], [r[:rows] for r in rings],
        )
        p_whole = whole(
            p_whole, per_layer, positions, trig, starts, context, main[:rows],
            comp[:rows], [r[:rows] for r in rings],
            num_requests=len(contexts), reuse_ring=reuse_ring, uniform=True,
        )
        assert not np.array_equal(raw(p_stock), raw(pool0)), "nothing written"
        np.testing.assert_array_equal(raw(p_whole), raw(p_stock))
        ctx = ctx + np.where(act, [1, 4, 2, 3, 1, 4, 0, 0, 0, 0], 0).astype(np.int32)


def test_check_catches_a_swapped_main_slot(interpret, monkeypatch):
    """Positive control: the two layers' main head slots swapped must change the
    pool.
    """
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_FUSED_KV_WRITE", False)
    rng = np.random.default_rng(3)
    main, comp, rings = tables(rng, CONTEXTS, ACTIVE)
    pool0 = jnp.asarray(
        rng.normal(0, 1, (PAGES, PAGE_ROWS, 1, 4, WIDTH)), jnp.float8_e4m3fn
    )
    trig = jnp.pad(
        jnp.asarray(rng.normal(0, 1, (4096, ROTARY)), jnp.bfloat16),
        ((0, 0), (0, 128 - ROTARY)),
    )
    positions, starts, per_layer = step_inputs(
        rng, np.array(CONTEXTS, np.int32), ACTIVE
    )
    context = jnp.asarray(CONTEXTS, jnp.int32)
    want = stock(pool0, per_layer, positions, trig, starts, context, main, comp, rings)
    got = whole(
        pool0, per_layer[::-1], positions, trig, starts, context, main, comp, rings
    )
    assert not np.array_equal(raw(got), raw(want))


def test_check_catches_swapped_ring_pages_in_the_batched_writer(interpret, monkeypatch):
    """Positive control for the stacked ring read/write: layers' ring pages swapped must
    change the pool (a layer-major / request-major mix-up in the batch looks like this).
    """
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_FUSED_KV_WRITE", False)
    rng = np.random.default_rng(5)
    main, comp, rings = tables(rng, CONTEXTS, ACTIVE)
    pool0 = jnp.asarray(
        rng.normal(0, 1, (PAGES, PAGE_ROWS, 1, 4, WIDTH)), jnp.float8_e4m3fn
    )
    trig = jnp.pad(
        jnp.asarray(rng.normal(0, 1, (4096, ROTARY)), jnp.bfloat16),
        ((0, 0), (0, 128 - ROTARY)),
    )
    positions, starts, per_layer = step_inputs(
        rng, np.array(CONTEXTS, np.int32), ACTIVE
    )
    context = jnp.asarray(CONTEXTS, jnp.int32)
    want = stock(pool0, per_layer, positions, trig, starts, context, main, comp, rings)
    got = whole(
        pool0, per_layer, positions, trig, starts, context, main, comp, rings[::-1]
    )
    assert not np.array_equal(raw(got), raw(want))


@pytest.mark.parametrize(
    "layout",
    [
        [("a", 0), ("a", 1)],
        [(f"g{o // 2}", o % 2) for o in range(12)],  # served: consecutive pairs
        [("a", 1), ("b", 0), ("a", 0), ("b", 1), ("c", 1), ("c", 0)],  # gathered
        [("a", 0), ("b", 0), ("a", 1)],  # b lacks slot 1: merged with its old rows
    ],
)
def test_main_rows_equal_the_per_group_merge(layout):
    """The groups-at-once main rows equal the per-layer merge of each group."""
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_cache as wc

    rng = np.random.default_rng(len(layout))
    layers = [QSALayerCache(main_slot=s, main_group=g) for g, s in layout]
    groups: dict[str, list[int]] = {}
    for i, lay in enumerate(layers):
        groups.setdefault(lay.main_group, []).append(i)
    pool = jnp.asarray(
        rng.normal(0, 1, (PAGES, PAGE_ROWS, 1, 4, WIDTH)), jnp.float8_e4m3fn
    )
    tokens = 6
    packed = jnp.asarray(
        rng.normal(0, 1, (len(layers), tokens, 1, 4, WIDTH)), jnp.float8_e4m3fn
    )
    page = jnp.asarray(rng.integers(0, PAGES, (len(groups), tokens)), jnp.int32)
    offsets = jnp.asarray(rng.integers(0, PAGE_ROWS, tokens), jnp.int32)
    args = (pool, packed, layers, groups, page, offsets)
    want = wc._merged_main_rows(*args)
    got = wc._main_rows(*args)
    np.testing.assert_array_equal(raw(got), raw(want))


@pytest.mark.parametrize(
    "conflict",
    ["none", "shared_pair", "cross_pair", "pair_on_main", "ring_on_pair", "dropped"],
)
@pytest.mark.parametrize("live", [1, 3])
def test_verify_writes_match_the_stacked_writer(
    interpret, monkeypatch, conflict, live, bucket=(4, 6, 12)
):
    """`_verify_writes` (a uniform verify step of one compression group per request)
    leaves the bytes of the stacked one-call writer it replaces: three main groups of
    paired layers with their own tables, `live` requests of a 4-request kernel bucket
    (the rest idle, one row past the step's tokens), contexts on every group phase, a
    page crossing and a live request with no context. `conflict`: regions the phases
    share (the writer then runs them in order, pairs one after another), or a main
    page past the pool (dropped). `bucket`: the kernel's requests, the runner's rows
    and the step's token rows."""
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_cache as wc

    for flag, value in (("VLLM_TPU_QSA_FUSED_KV_WRITE", False),
                        ("VLLM_TPU_MK_STACKED_QSA_WRITES", True),
                        ("VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE", True),
                        ("VLLM_TPU_MK_ONE_CALL_QSA_WRITE", True)):
        monkeypatch.setattr(envs, flag, value)
    layers = [QSALayerCache(compressed_slot=o % 2, main_slot=o % 2,
                            k_scale=0.375 + o / 8, v_scale=2.5 - o / 8,
                            main_group=f"g{o // 2}") for o in range(6)]
    rng = np.random.default_rng(17 + live)
    nreq, n, count = bucket
    contexts = rng.integers(0, 1000, n).astype(np.int32)
    contexts[:4] = [509, 0, 1022, 37]  # request 1: live with no context (fresh ring)
    contexts[live:] = rng.integers(0, 600, n - live)
    starts = np.array([T * min(q, live) for q in range(n + 1)], np.int32)
    cols, pages = 4, max(2 * PAGES, 3 * live * 4 * 2 + 6 * (live + 1) + 8)
    free = iter(rng.permutation(np.arange(1, pages)))
    tabs = []
    for o, lay in enumerate(layers):
        main = rng.integers(1, pages, (n, cols)).astype(np.int32)
        comp = rng.integers(1, pages, (n, cols)).astype(np.int32)
        ring = rng.integers(1, pages, (n, 8)).astype(np.int32)
        if o % 2:
            main, comp = tabs[-1][1], tabs[-1][2]
        else:
            for q in range(live):
                for c in range(cols):
                    main[q, c], comp[q, c] = next(free), next(free)
        for q in range(live):
            ring[q, 0] = next(free)
        tabs.append((ring, main, comp))
    # Overlapping bytes: request 1 (context 0) puts layer 0's pair in row 0 of its page,
    # request 2 (context 1022) main rows 0, 1 of its third page, a ring page rows 0-2.
    if conflict == "shared_pair":  # requests 0, 2: the two halves of one pair row
        contexts[2] = contexts[0] + PAGE_ROWS - 4
        for _, _, comp in tabs:
            comp[2, contexts[2] // PAGE_ROWS] = comp[0, contexts[0] // PAGE_ROWS]
    elif conflict == "cross_pair":  # layers 2 / 0 of requests 0 / 2: one half
        tabs[2][2][0, 0] = tabs[0][2][2, 1]
    elif conflict == "pair_on_main":
        tabs[0][2][1, 0] = tabs[2][1][2, 2]
    elif conflict == "ring_on_pair":
        tabs[3][0][0, 0] = tabs[0][2][1, 0]
    elif conflict == "dropped":
        tabs[2][1][0, (contexts[0] + T - 1) // PAGE_ROWS] = pages + 3
    pool = jnp.asarray(
        rng.normal(0, 1, (pages, PAGE_ROWS, 1, 4, WIDTH)), jnp.float8_e4m3fn
    )
    trig = jnp.pad(
        jnp.asarray(rng.normal(0, 1, (4096, ROTARY)), jnp.bfloat16),
        ((0, 0), (0, 128 - ROTARY)),
    )
    positions = np.zeros(count, np.int32)
    for q in range(live):
        positions[q * T : q * T + T] = contexts[q] + np.arange(T)

    def normal(*shape):
        return jnp.asarray(rng.normal(0, 1, shape), jnp.bfloat16)

    rows = [(normal(count, HEAD_DIM), normal(count, HEAD_DIM), normal(count, INDEX_DIM))
            for _ in layers]
    norms = [(normal(HEAD_DIM), normal(INDEX_DIM)) for _ in layers]
    flat = [tuple(jnp.asarray(t.reshape(-1)) for t in tab) for tab in tabs]
    ids = jnp.asarray(np.concatenate(
        [np.where(np.arange(nreq) < live, r[:nreq, 0], 0) for r, _, _ in tabs]))
    ring, tags = read_ring_and_tags(pool, ids, 8 * INDEX_DIM, 8 * 2)
    empty = jnp.asarray(np.tile(contexts[:nreq] == 0, len(layers)))[:, None]
    ring_tags = (jnp.where(empty, 0, ring).astype(ring.dtype), tags)

    def write(pool):
        return jax.jit(lambda pool: wholestep_qsa_writes(
            pool, rows, norms, flat, layers, jnp.asarray(positions), trig,
            jnp.asarray(starts), jnp.asarray(contexts), compress_ratio=RATIO,
            norm_eps=1e-6, rotary_dim=ROTARY, max_query_len=T, num_requests=nreq,
            ring_tags=ring_tags,
            ring_ids=ring_page_ids([t[0] for t in flat], n, nreq),
            trig_rows=jnp.pad(trig[jnp.asarray(positions)], ((0, nreq), (0, 0))),
            uniform_rows=T))(pool)

    got = write(pool)
    monkeypatch.setattr(wc, "_verify_ok", lambda *a: False)
    want = write(pool)
    assert not np.array_equal(raw(want), raw(pool)), "nothing written"
    np.testing.assert_array_equal(raw(got), raw(want))


@pytest.mark.parametrize("bucket,live", [((8, 10, 24), 6), ((16, 18, 64), 16),
                                         ((16, 18, 64), 11)])
def test_verify_writes_large_buckets(interpret, monkeypatch, bucket, live):
    """The verify writer at the larger served buckets (M = 32 / 64: 8 / 16 kernel
    requests, 24 / 64 token rows), full and partly filled."""
    test_verify_writes_match_the_stacked_writer(
        interpret, monkeypatch, "none", live, bucket=bucket
    )
