# SPDX-License-Identifier: Apache-2.0
"""`write_step_cache` leaves the bytes of `write_main_rows`, then
`write_compressed_pairs_unique`, then `write_ring_and_tags` (CPU, Pallas interpret):
dropped main rows, idle / partial / full / shared compressed pairs, skipped ring ids,
and regions two phases share (the later phase's bytes win, a partial pair merges into
the main row written before it). FP8 and BF16 carriers."""

from __future__ import annotations

import logging
import sys
import types

try:
    import vllm.logger  # noqa: F401
except ImportError:  # CPU venv without vllm: the kernels need a logger and the layout.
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

from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import (
    write_compressed_pairs_unique,
    write_main_rows,
)
from vllm_torchtpu.kernels.qwen4_exp.qsa_state import write_ring_and_tags
from vllm_torchtpu.kernels.qwen4_exp.step_cache_write import write_step_cache

PAGES, BLOCK, WIDTH = 12, 32, 256


@pytest.fixture
def interpret(monkeypatch):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)  # the ring DMA batch
    original = pl.pallas_call
    monkeypatch.setattr(
        pl, "pallas_call", lambda *a, **k: original(*a, **{**k, "interpret": True})
    )


def raw(pool):
    return np.asarray(jax.lax.bitcast_convert_type(pool, jnp.uint8))


def sequential(pool, main, pairs, ring):
    pool = write_main_rows(pool, *main)
    pool = write_compressed_pairs_unique(pool, *pairs)
    return write_ring_and_tags(pool, *ring)


def operands(rng, dtype, writers, overlap, n_main=24, n_pair=48, n_ring=16):
    packing = 4 if dtype == jnp.float8_e4m3fn else 2
    pool = jnp.asarray(rng.normal(0, 1, (PAGES, BLOCK, 1, packing, WIDTH)), dtype)
    # Pages 1..3 main, 4..7 compressed, 8..11 ring; page 0 is the null page.
    cells = rng.permutation(3 * BLOCK)[:n_main]
    page = (1 + cells // BLOCK).astype(np.int32)
    offsets = (cells % BLOCK).astype(np.int32)
    page[rng.random(n_main) < 0.25] = PAGES  # dropped rows
    rows = jnp.asarray(rng.normal(0, 1, (n_main, 1, packing, WIDTH)), dtype)
    write = {
        "none": np.zeros(n_pair, bool),
        "some": rng.random(n_pair) < 0.3,
        "all": np.ones(n_pair, bool),
        "shared": rng.random(n_pair) < 0.3,
    }[writers]
    pair = (4 * BLOCK + rng.permutation(4 * BLOCK)[:n_pair]).astype(np.int32)
    if writers == "shared":  # the last two writers hit one pair: last one wins
        last = np.flatnonzero(write)[-2:]
        pair[last[1]] = pair[last[0]]
    mask = np.asarray([(1, 1), (1, 0), (0, 1)])[rng.integers(0, 3, n_pair)].astype(bool)
    values = jnp.asarray(rng.normal(0, 1, (n_pair, 2, WIDTH)), jnp.bfloat16)
    ids = rng.permutation(np.arange(8, 12))
    ids = np.concatenate([ids, np.zeros(n_ring - 6, np.int64), [-1, 0]])[:n_ring]
    ids = rng.permutation(ids).astype(np.int32)
    ring = jnp.asarray(rng.normal(0, 1, (n_ring, 8 * 128)), jnp.bfloat16)
    tags = jnp.asarray(rng.integers(-1, 4096, (n_ring, 16)), jnp.int32)
    if overlap:
        live_main = np.flatnonzero(page < PAGES)
        w = np.flatnonzero(write)
        # A written pair and a ring page on live main rows' cells, a ring page on a
        # written pair's page.
        pair[w[0]] = page[live_main[0]] * BLOCK + offsets[live_main[0]]
        mask[w[0]] = (True, False)
        ids[np.flatnonzero(ids > 0)[0]] = page[live_main[1]]
        offsets[live_main[1]] = 1
        ids[np.flatnonzero(ids > 0)[1]] = pair[w[1]] // BLOCK
    main = (rows, jnp.asarray(page), jnp.asarray(offsets))
    pairs = (jnp.asarray(pair), jnp.asarray(write), jnp.asarray(mask), values)
    return pool, main, pairs, (ring, tags, jnp.asarray(ids))


@pytest.mark.parametrize("dtype", [jnp.float8_e4m3fn, jnp.bfloat16])
@pytest.mark.parametrize("writers", ["none", "some", "all", "shared"])
@pytest.mark.parametrize("overlap", [False, True])
def test_one_call_matches_the_three_writers(interpret, dtype, writers, overlap):
    if overlap and writers == "none":
        pytest.skip("overlaps need writers")
    rng = np.random.default_rng(
        len(writers) + 10 * (dtype == jnp.bfloat16) + 100 * overlap
    )
    pool, main, pairs, ring = operands(rng, dtype, writers, overlap)
    want = jax.jit(sequential)(pool, main, pairs, ring)
    got = jax.jit(write_step_cache)(pool, main, pairs, ring)
    assert not np.array_equal(raw(want), raw(pool)), "nothing written"
    np.testing.assert_array_equal(raw(got), raw(want))


def test_phase_order_is_observable(interpret):
    """Positive control: with shared regions, another phase order leaves other bytes."""
    rng = np.random.default_rng(7)
    pool, main, pairs, ring = operands(rng, jnp.float8_e4m3fn, "some", True)
    want = jax.jit(write_step_cache)(pool, main, pairs, ring)
    reordered = write_main_rows(
        write_ring_and_tags(write_compressed_pairs_unique(pool, *pairs), *ring), *main
    )
    assert not np.array_equal(raw(reordered), raw(want))
