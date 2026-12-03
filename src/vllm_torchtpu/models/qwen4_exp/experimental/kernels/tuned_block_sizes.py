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

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/tuned_block_sizes.py
#   at 82b1f4168b694a51c368eec05e750e7161288580.
#   Owned by models/qwen4_exp from this copy on.
"""Measured QSA attention and cache I/O tile choices."""

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.logger import init_logger

from .. import envs

logger = init_logger(__name__)

# Served-setup options, set by the model plan through `configure`.
_OPTIONS = {
    # Ring/tag DMA batch override (served reference flag; 0: the measured table).
    "VLLM_TPU_QSA_RING_DMA_BATCH": 0,
}


def configure(**options) -> None:
    """Set this module's per-setup options (keys of ``_OPTIONS``)."""
    unknown = set(options) - set(_OPTIONS)
    if unknown:
        raise ValueError(f"unknown tuned_block_sizes options: {sorted(unknown)}")
    _OPTIONS.update(options)


RING_TAG_DMA_BATCHES = {
    (
        pltpu.ChipVersion.TPU_7X,
        (1664, 1, 4, 256),
        jnp.dtype(jnp.float8_e4m3fn),
        1024,
        16,
    ): 8,
    (pltpu.ChipVersion.TPU_7X, (896, 1, 2, 256), jnp.dtype(jnp.bfloat16), 1024, 16): 8,
}

# (chip, physical page shape, carrier dtype, packed row shape) -> DMA batch.
# Eight concurrent decode-row DMAs preserve ordered writes across packets.
# Native FP8 B128 writer latency falls from 72.39 us to 10.48 us; contiguous
# prefill tiles retain one bulk DMA. Duplicate destinations use serial DMAs.
MAIN_KV_DMA_BATCHES = {
    (
        pltpu.ChipVersion.TPU_7X,
        (1664, 1, 4, 256),
        jnp.dtype(jnp.float8_e4m3fn),
        (1, 4, 256),
    ): 8,
    (
        pltpu.ChipVersion.TPU_7X,
        (896, 1, 2, 256),
        jnp.dtype(jnp.bfloat16),
        (1, 2, 256),
    ): 8,
}

# Expanded TPU v7x unified-pool page shape tables (gated by
# VLLM_TPU_QSA_DMA_BATCH_OPT=1, default off):
# BF16 SSM gives block_size=256 (TP8), 512 (TP4), 896 (TP2); FP32 SSM gives
# 512 (TP8), 896 (TP4), 1664 (TP2); plus 1024-token pages.
_FP8_PAGE_TOKENS = (256, 512, 896, 1024, 1664)
_FP8_HEAD_SLOTS = (4, 8)
_BF16_PAGE_TOKENS = (256, 512, 896, 1024, 1664)
_BF16_HEAD_SLOTS = (2, 4, 8)

RING_TAG_DMA_BATCHES_OPT = {
    **RING_TAG_DMA_BATCHES,
    **{
        (
            pltpu.ChipVersion.TPU_7X,
            (pt, 1, hs, 256),
            jnp.dtype(jnp.float8_e4m3fn),
            1024,
            16,
        ): 8
        for pt in _FP8_PAGE_TOKENS
        for hs in _FP8_HEAD_SLOTS
    },
    **{
        (
            pltpu.ChipVersion.TPU_7X,
            (pt, 1, hs, 256),
            jnp.dtype(jnp.bfloat16),
            1024,
            16,
        ): 8
        for pt in _BF16_PAGE_TOKENS
        for hs in _BF16_HEAD_SLOTS
    },
}

MAIN_KV_DMA_BATCHES_OPT = {
    **MAIN_KV_DMA_BATCHES,
    **{
        (
            pltpu.ChipVersion.TPU_7X,
            (pt, 1, hs, 256),
            jnp.dtype(jnp.float8_e4m3fn),
            (1, hs, 256),
        ): 8
        for pt in _FP8_PAGE_TOKENS
        for hs in _FP8_HEAD_SLOTS
    },
    **{
        (
            pltpu.ChipVersion.TPU_7X,
            (pt, 1, hs, 256),
            jnp.dtype(jnp.bfloat16),
            (1, hs, 256),
        ): 8
        for pt in _BF16_PAGE_TOKENS
        for hs in _BF16_HEAD_SLOTS
    },
}


_Q38_MKV_LOGGED: set[tuple[tuple[int, ...], int]] = set()


def get_main_kv_dma_batch(pool: jax.Array, rows: jax.Array) -> int:
    """Select measured row concurrency, preserving serial writes on misses.

    ``VLLM_TPU_QSA_MAIN_KV_DMA_BATCH`` > 0 overrides the table with the largest
    power of two <= the override that divides the 128-row tile.
    """
    override = envs.VLLM_TPU_QSA_MAIN_KV_DMA_BATCH
    if override:
        if rows.dtype != pool.dtype:
            return 1
        batch = 1 << (min(override, 128).bit_length() - 1)
        while 128 % batch:
            batch //= 2
        logged_key = (tuple(pool.shape[1:]), batch)
        if logged_key not in _Q38_MKV_LOGGED:
            _Q38_MKV_LOGGED.add(logged_key)
            logger.info(
                "QSA main KV DMA batch %d for page %s "
                "(VLLM_TPU_QSA_MAIN_KV_DMA_BATCH=%d)",
                batch,
                tuple(pool.shape[1:]),
                override,
            )
        return batch
    key = (
        pltpu.get_tpu_info().chip_version,
        pool.shape[1:],
        jnp.dtype(pool.dtype),
        rows.shape[1:],
    )
    table = (
        MAIN_KV_DMA_BATCHES_OPT
        if envs.VLLM_TPU_QSA_DMA_BATCH_OPT
        else MAIN_KV_DMA_BATCHES
    )
    if key not in table:
        logger.warning_once("QSA uses serial main KV DMA tiles for key: %s", key)
        return 1
    return table[key] if rows.dtype == pool.dtype else 1


def get_ring_tag_dma_batch(
    pool: jax.Array, requests: int, *, ring_elements: int, tag_elements: int
) -> int:
    """Use a measured DMA batch that divides the request count."""
    key = (
        pltpu.get_tpu_info().chip_version,
        pool.shape[1:],
        jnp.dtype(pool.dtype),
        ring_elements,
        tag_elements,
    )
    override = _OPTIONS["VLLM_TPU_QSA_RING_DMA_BATCH"]
    if override:
        # The largest power-of-two divisor of the request rows up to it.
        batch = 1 << (override.bit_length() - 1)
        while requests % batch:
            batch //= 2
        return batch
    opt = bool(envs.VLLM_TPU_QSA_DMA_BATCH_OPT)
    table = RING_TAG_DMA_BATCHES_OPT if opt else RING_TAG_DMA_BATCHES
    if key not in table:
        logger.warning_once("QSA uses single-request state DMA tiles for key: %s", key)
        return 1
    batch = table[key]
    if opt:
        while requests % batch:
            batch //= 2
        return batch
    return batch if requests % batch == 0 else 1
