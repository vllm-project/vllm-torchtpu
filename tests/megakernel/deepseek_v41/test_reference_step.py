# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whole reduced-config steps: plain decode, DSpark verify rows, cache writes."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels import caches
from vllm_torchtpu.megakernel.deepseek_v41.kernels.caches import Geometry

from .references.step import StepInput, reference_step

pytestmark = pytest.mark.cpu_test

CONTEXTS = [1, 40, 300]


@pytest.fixture(scope="module")
def context(cfg, stock, rope):
    return caches.build_context(cfg, stock, rope, CONTEXTS, seed=5)


@pytest.fixture(scope="module")
def tokens(cfg):
    rng = np.random.default_rng(3)
    return jnp.asarray(
        rng.integers(0, cfg.vocab, (len(CONTEXTS), cfg.verify_rows)), jnp.int32
    )


@pytest.fixture(scope="module")
def step(cfg, stock, rope, token_map):
    run = jax.jit(functools.partial(reference_step, cfg, trace=True))
    return lambda caches, step: run(stock, rope, token_map, caches, step)


@pytest.fixture(scope="module")
def verify(context, tokens, step):
    return step(
        context.caches,
        StepInput(tokens, context.positions, context.history, context.tables),
    )


@pytest.fixture(scope="module")
def sequential(context, tokens, step):
    outputs, state = [], context.caches
    sequence = jnp.concatenate((context.history, tokens), 1)
    lookback = context.history.shape[1]
    for r in range(tokens.shape[1]):
        out = step(
            state,
            StepInput(
                tokens[:, r : r + 1],
                context.positions + r,
                sequence[:, r : r + lookback],
                context.tables,
            ),
        )
        outputs.append(out)
        state = out.caches
    return outputs


def _repeated(context, copies):
    """``context`` with request b repeated ``copies`` times (request b *
    copies + k), each copy on its own pages holding b's content: every pool
    stacked ``copies`` times along its page axis, copy k's page ids shifted by
    k pools (page 0, the null page, stays null)."""

    def shift(table, pages):
        table = jnp.repeat(table, copies, axis=0)
        k = jnp.tile(jnp.arange(copies), table.shape[0] // copies)
        k = k.reshape((-1,) + (1,) * (table.ndim - 1))
        return jnp.where(table > 0, table + k * pages, 0)

    c, t = context.caches, context.tables
    record_pages = next(iter(c.records.values())).shape[0]
    ring_pages = next(iter(c.rings.values())).shape[0]

    def stack(pool, axis=0):
        return jnp.concatenate([pool] * copies, axis=axis)

    caches = c._replace(
        swa=stack(c.swa, 1),
        records={k: stack(v) for k, v in c.records.items()},
        record_scales={k: stack(v) for k, v in c.record_scales.items()},
        index_keys={k: stack(v) for k, v in c.index_keys.items()},
        rings={k: stack(v) for k, v in c.rings.items()},
    )
    tables = t._replace(
        swa=shift(t.swa, c.swa.shape[1]),
        blocks=shift(t.blocks, record_pages),
        ring=shift(t.ring, ring_pages),
    )
    return context._replace(
        caches=caches,
        tables=tables,
        positions=jnp.repeat(context.positions, copies),
        history=jnp.repeat(context.history, copies, axis=0),
    )


@pytest.fixture(scope="module")
def sequential_matched(cfg, context, tokens, step):
    """Six one-row steps at the verify step's row count: each request repeated
    six times on its own pages, every copy decoding the same tokens."""
    copies = tokens.shape[1]
    repeated = _repeated(context, copies)
    sequence = jnp.repeat(jnp.concatenate((context.history, tokens), 1), copies, 0)
    lookback = context.history.shape[1]
    outputs, state = [], repeated.caches
    for r in range(copies):
        out = step(
            state,
            StepInput(
                jnp.repeat(tokens[:, r : r + 1], copies, 0),
                repeated.positions + r,
                sequence[:, r : r + lookback],
                repeated.tables,
            ),
        )
        outputs.append(out)
        state = out.caches
    return outputs


def _np(array):
    return np.asarray(array.astype(jnp.float32))


def test_decode_step_is_well_scaled(cfg, sequential):
    out = sequential[0]
    assert np.isfinite(_np(out.logits)).all()
    for spec in cfg.layer_specs:
        residual = _np(out.trace[f"{spec.layer}.residual"])
        assert 0.01 < np.sqrt(np.mean(residual**2)) < 10, spec.layer
    assert out.features.shape == (len(CONTEXTS), 1, 3 * cfg.hidden)


def test_decode_writes_land_at_their_positions(cfg, context, sequential):
    out, geometry = sequential[0], Geometry.for_config(cfg)
    requests = jnp.arange(len(CONTEXTS))
    slots = caches.swa_records(
        geometry, context.tables.swa, requests, context.positions
    )
    for layer in (0, 8, 39):
        rows = caches.read_swa(out.caches.swa[layer], slots)
        assert np.array_equal(_np(rows), _np(out.writes.swa[layer]))
    for source in cfg.kv_sources:
        ratio = cfg.compress_ratios[source]
        closes = np.asarray(out.writes.closes[source])
        assert closes.tolist() == [(p + 1) % ratio == 0 for p in CONTEXTS]
        page, column = caches.record_address(
            context.tables.blocks,
            requests,
            context.positions // ratio,
            geometry.records_per_page(ratio),
        )
        stored = out.caches.records[source][page, column]
        for b in np.flatnonzero(closes):
            assert np.array_equal(
                np.asarray(stored[b]), np.asarray(out.writes.records[source][b])
            )


def test_short_contexts_select_every_record(cfg, sequential):
    trace = sequential[0].trace
    ratio2, ratio1 = np.asarray(trace["2.selected"]), np.asarray(trace["20.selected"])
    for b, position in enumerate(CONTEXTS):
        for selected, ratio in ((ratio2, 2), (ratio1, 1)):
            visible = (position + 1) // ratio
            if visible <= cfg.index_topk:
                expected = list(range(visible)) + [-1] * (cfg.index_topk - visible)
                assert selected[b].tolist() == expected
            else:
                assert (selected[b] >= 0).all() and (selected[b] < visible).all()


def test_candidates_restrict_long_contexts(cfg, sequential):
    trace = sequential[0].trace
    published = np.asarray(trace["20.candidates"])[2, 0]
    visible = CONTEXTS[2] + 1
    assert published.sum() == cfg.candidate_blocks
    assert published[(visible - 1) // cfg.candidate_block_size]
    for layer in (24, 28, 32, 36):
        selected = np.asarray(trace[f"{layer}.selected"])[2]
        assert published[selected // cfg.candidate_block_size].all(), layer


def test_verify_rows_match_sequential_decode(cfg, verify, sequential_matched):
    """Six verify rows equal six one-row steps run at the same row count
    (XLA's rounding depends on a program's row count, so the one-row steps
    run every request six times): request b's step r is row b * 6 + r of
    step r, compared with verify row (b, r)."""
    copies = cfg.verify_rows
    requests = len(CONTEXTS)
    picks = np.arange(requests) * copies
    for r, out in enumerate(sequential_matched):
        logits = out.logits[picks + r, 0]
        if r == 0:  # no in-step rows: exact
            assert np.array_equal(_np(verify.logits[:, 0]), _np(logits))
        np.testing.assert_allclose(
            _np(verify.logits[:, r]), _np(logits), rtol=0, atol=1e-3
        )
        assert np.array_equal(
            np.asarray(verify.tokens[:, r]), np.asarray(out.tokens[picks + r, 0])
        )
        np.testing.assert_allclose(
            _np(verify.writes.swa.reshape(cfg.layers, requests, copies, -1)[:, :, r]),
            _np(out.writes.swa[:, picks + r]),
            atol=2e-2,
        )
    final = sequential_matched[-1].caches
    for source in cfg.kv_sources:
        for name in ("records", "record_scales", "index_keys"):
            pool = np.asarray(getattr(verify.caches, name)[source])
            copied = np.asarray(getattr(final, name)[source])
            for k in range(copies):  # every copy's pages
                part = copied[k * pool.shape[0] : (k + 1) * pool.shape[0]]
                assert np.array_equal(pool[1:], part[1:]), (name, source, k)
    for source, ring in verify.caches.rings.items():
        ring = np.asarray(ring)
        copied = np.asarray(final.rings[source])
        for k in range(copies):
            part = copied[k * ring.shape[0] : (k + 1) * ring.shape[0]]
            np.testing.assert_allclose(ring[1:], part[1:], rtol=1e-4, atol=1e-5)
