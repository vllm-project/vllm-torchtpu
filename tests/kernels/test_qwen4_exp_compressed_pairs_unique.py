# SPDX-License-Identifier: Apache-2.0
"""`write_compressed_pairs_unique` leaves the bytes `write_compressed_pairs` leaves
(CPU, Pallas interpret): writers scattered among idle rows, distinct pairs (concurrent
path) and a shared pair (in-order path), FP8 and BF16 carriers."""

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

from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import (
    write_compressed_pairs,
    write_compressed_pairs_unique,
)


@pytest.fixture
def interpret(monkeypatch):
    original = pl.pallas_call
    monkeypatch.setattr(
        pl, "pallas_call", lambda *a, **k: original(*a, **{**k, "interpret": True})
    )


def raw(pool):
    return np.asarray(jax.lax.bitcast_convert_type(pool, jnp.uint8))


@pytest.mark.parametrize("dtype", [jnp.float8_e4m3fn, jnp.bfloat16])
@pytest.mark.parametrize("writers", ["none", "some", "all", "shared"])
def test_unique_writer_matches_the_ordered_writer(interpret, dtype, writers):
    rng = np.random.default_rng(len(writers) + (dtype == jnp.bfloat16))
    packing = 4 if dtype == jnp.float8_e4m3fn else 2
    pool = jnp.asarray(rng.normal(0, 1, (6, 32, 1, packing, 256)), dtype)
    n_pairs = pool.size // (packing * 256)
    n = 48
    write = {
        "none": np.zeros(n, bool),
        "some": rng.random(n) < 0.3,
        "all": np.ones(n, bool),
        "shared": rng.random(n) < 0.3,
    }[writers]
    pair = rng.permutation(n_pairs)[:n].astype(np.int32)
    if writers == "shared":  # the last two writers hit one pair: last one wins
        last = np.flatnonzero(write)[-2:]
        pair[last[1]] = pair[last[0]]
    mask = np.asarray([(1, 1), (1, 0), (0, 1)])[rng.integers(0, 3, n)].astype(bool)
    values = jnp.asarray(rng.normal(0, 1, (n, 2, 256)), jnp.bfloat16)
    args = (jnp.asarray(pair), jnp.asarray(write), jnp.asarray(mask), values)
    want = jax.jit(write_compressed_pairs)(pool, *args)
    got = jax.jit(write_compressed_pairs_unique)(pool, *args)
    if writers != "none":
        assert not np.array_equal(raw(want), raw(pool)), "nothing written"
    np.testing.assert_array_equal(raw(got), raw(want))
