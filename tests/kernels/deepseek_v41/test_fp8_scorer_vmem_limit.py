# SPDX-License-Identifier: Apache-2.0
"""Decode FP8 MQA scorer calls ask for the scoped VMEM their buffers use."""

import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy
pltpu = pytest.importorskip("jax.experimental.pallas.tpu")

from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8 import (  # noqa: E402
    common,
)

CAPACITY = 64 << 20


def _scratch():
    """The gathered scorer's decode buffers, with SMEM and semaphores beside."""
    return (
        pltpu.VMEM((8, 32, 128), jnp.float8_e4m3fn),
        pltpu.VMEM((12, 4224, 128), jnp.int32),
        pltpu.VMEM((4, 2, 16512), jnp.float32),
        pltpu.SMEM((4,), jnp.int32),
        pltpu.SemaphoreType.DMA((12,)),
        pltpu.VMEM((2, 16384), jnp.float32),
        pltpu.SMEM((1,), jnp.int32),
        pltpu.SemaphoreType.DMA,  # a bare semaphore, as the gathered scorer holds
    )


def test_decode_call_asks_for_its_padded_buffers_plus_headroom():
    weights = jax.ShapeDtypeStruct((16, 32), jnp.float32)
    want = (
        12 * 4224 * 128 * 4  # K buffers
        + 4 * 8 * 16512 * 4  # score slots: 2 rows pad to 8 sublanes
        + 8 * 32 * 128  # FP8 queries: 32-row tiles
        + 8 * 16384 * 4  # output rows
        + 16 * 128 * 4  # weights: 32 lanes pad to 128
        + (8 << 20)
    )
    got = common.scoped_vmem_limit(16, _scratch(), (weights,), CAPACITY)
    assert got == want < CAPACITY


def test_prefill_call_keeps_all_vmem():
    weights = jax.ShapeDtypeStruct((1024, 32), jnp.float32)
    assert common.scoped_vmem_limit(1024, _scratch(), (weights,), CAPACITY) == CAPACITY


def test_limit_never_exceeds_capacity():
    big = (pltpu.VMEM((64, 4096, 128), jnp.int32),)
    assert common.scoped_vmem_limit(16, big, (), CAPACITY) == CAPACITY


def test_gathered_scorer_traces_with_its_decode_limit(monkeypatch):
    """The gathered scorer's own scratch (bare semaphores included) yields a
    decode limit below capacity; traced abstractly, no TPU needed."""
    from types import SimpleNamespace

    from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8 import (
        sparse_logits,
    )

    info = SimpleNamespace(
        mxu_column_size=256, num_sublanes=8, num_lanes=128, vmem_capacity_bytes=CAPACITY
    )
    monkeypatch.setattr(sparse_logits.pltpu, "get_tpu_info", lambda: info)
    limits = []

    def record(*args):
        limits.append(common.scoped_vmem_limit(*args))
        return limits[-1]

    monkeypatch.setattr(sparse_logits, "scoped_vmem_limit", record)
    rows, groups, region = 16, 8, 33 * 128  # 16 queries in 8 pairs, 16k keys each
    jax.eval_shape(
        lambda q, k, w, win, loc: sparse_logits.fp8_gathered_mqa_logits(
            q, k, w, win, query_start_loc=loc, output_width=16384
        ),
        jax.ShapeDtypeStruct((rows, 32, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((groups * region, 128), jnp.int32),
        jax.ShapeDtypeStruct((rows, 32), jnp.float32),
        jax.ShapeDtypeStruct((rows, 4), jnp.int32),
        jax.ShapeDtypeStruct((groups + 1,), jnp.int32),
    )
    assert len(limits) == 1 and (8 << 20) < limits[0] < CAPACITY
