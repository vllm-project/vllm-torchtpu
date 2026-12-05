# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared reduced-config fixtures: checkpoint-format and stock weights, tables."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels.config import Config
from vllm_torchtpu.megakernel.deepseek_v41.kernels.numerics import rope_tables
from vllm_torchtpu.megakernel.deepseek_v41.kernels.weights import stock_weights

from .dummy_checkpoint import dummy_weights


@pytest.fixture(scope="session")
def cfg():
    return Config.reduced()


@pytest.fixture(scope="session")
def checkpoint(cfg):
    return dummy_weights(cfg, seed=0)


@pytest.fixture(scope="session")
def stock(cfg, checkpoint):
    return stock_weights(cfg, checkpoint)


@pytest.fixture(scope="session")
def rope(cfg):
    return rope_tables(cfg, 1024)


@pytest.fixture(scope="session")
def token_map(cfg):
    rng = np.random.default_rng(0)
    return jnp.asarray(
        rng.integers(0, cfg.engram_compressed_vocab, cfg.vocab), jnp.int32
    )
