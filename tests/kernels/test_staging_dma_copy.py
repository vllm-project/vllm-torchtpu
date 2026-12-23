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
"""CPU interpret-mode and dispatch tests for fused multi-pool Pallas CoW DMA."""

from __future__ import annotations

import logging
import zlib
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu
from torch._subclasses.fake_tensor import FakeTensorMode

import vllm_torchtpu.layers.adapter.custom_ops.mamba_state_copy_op as copy_op_mod
from vllm_torchtpu.kernels.staging_dma import (
    DMA_UNIT_BYTES,
    DMA_VMEM_OVERHEAD_BYTES,
    make_copy_dma_program,
)
from vllm_torchtpu.offload.raiden_staging import PoolGeometry, StagingLayout


def _make_mixed_pools(
    num_blocks: int, seed: int
) -> tuple[StagingLayout, list[jax.Array]]:
    """Mixed-geometry pools matching MiniMax-M3.1 target + leftover draft shapes."""
    specs = [
        ((num_blocks, 4, 4, 1024), jnp.uint8),
        ((num_blocks, 8, 2, 4, 128), jnp.float8_e4m3fn),
        ((num_blocks, 8, 2, 4, 128), jnp.float8_e4m3fn),
        ((num_blocks, 8, 2, 4, 128), jnp.float8_e4m3fn),
        ((num_blocks, 8, 2, 4, 128), jnp.float8_e4m3fn),
        ((num_blocks, 8, 2, 4, 128), jnp.float8_e4m3fn),
        ((num_blocks, 5, 4, 128), jnp.uint8),
        ((num_blocks, 4, 128), jnp.float32),
    ]
    geoms = tuple(
        PoolGeometry(shape=s, dtype=jnp.dtype(d).name, itemsize=jnp.dtype(d).itemsize)
        for s, d in specs
    )
    layout = StagingLayout(
        num_blocks=num_blocks,
        rows=1,
        pools=geoms,
        dma=True,
        wide_pages=True,
        contiguous_leftover=True,
    )
    assert layout.dma_plan is not None
    rng = np.random.default_rng(seed)
    pools: list[jax.Array] = []
    for shape, dtype in specs:
        if jnp.dtype(dtype).itemsize == 4:
            # Avoid NaN bit patterns while preserving distinct 32-bit values.
            vals = rng.integers(-100000, 100000, size=shape, dtype=np.int32).astype(
                np.float32
            )
            pools.append(jnp.asarray(vals))
        else:
            raw = jnp.asarray(rng.integers(0, 256, size=shape, dtype=np.uint8))
            pools.append(
                jax.lax.bitcast_convert_type(raw, dtype) if dtype != jnp.uint8 else raw
            )
    return layout, pools


def _reference_copy(
    pools: list[jax.Array], src: list[int], dst: list[int], num_valid: int
) -> list[np.ndarray]:
    out = [np.asarray(jax.lax.bitcast_convert_type(p, jnp.uint8)).copy() for p in pools]
    for s, d in zip(src[:num_valid], dst[:num_valid]):
        for arr in out:
            arr[d] = arr[s]
    return out


def _assert_pools_match_bytes(got: list[jax.Array], want: list[np.ndarray]) -> None:
    assert len(got) == len(want)
    for k, (g, w) in enumerate(zip(got, want)):
        gb = np.asarray(jax.lax.bitcast_convert_type(g, jnp.uint8))
        assert np.array_equal(gb, w), f"pool {k} byte mismatch"


@pytest.mark.parametrize("n_valid", [0, 1, 2, 3, 7, 8])
def test_copy_dma_num_valid_and_padded_tail_untouched(n_valid: int) -> None:
    """Padded pairs past num_valid must not modify destination blocks."""
    layout, pools = _make_mixed_pools(num_blocks=16, seed=100 + n_valid)
    copy_fn = make_copy_dma_program(layout, interpret=True)

    real_src = list(range(n_valid))
    real_dst = [8 + i for i in range(n_valid)]
    # Padded tail points at block 15 (distinct from real_dst when n_valid < 8).
    src = real_src + [0] * (8 - n_valid)
    dst = real_dst + [15] * (8 - n_valid)
    want = _reference_copy(pools, src, dst, n_valid)

    got = copy_fn(
        pools,
        jnp.asarray(src, dtype=jnp.int32),
        jnp.asarray(dst, dtype=jnp.int32),
        jnp.asarray([n_valid], dtype=jnp.int32),
    )
    _assert_pools_match_bytes(got, want)


@pytest.mark.parametrize(
    ("name", "pairs"),
    [
        ("two_step_chain", [(1, 2), (2, 3)]),
        ("three_step_chain", [(1, 2), (2, 3), (3, 4)]),
        ("chain_then_pipelined_then_chain", [(1, 2), (2, 3), (5, 6), (6, 7), (0, 8)]),
        ("pipelined_then_final_chain", [(5, 6), (1, 2), (2, 3)]),
        ("raw_distance_2", [(1, 4), (5, 6), (4, 7)]),
        ("waw_m2", [(1, 4), (2, 4)]),
        ("waw_duplicate_dst", [(1, 4), (2, 4), (3, 5)]),
        ("war_chain", [(1, 2), (0, 1), (3, 0)]),
        ("fanout_same_src", [(1, 3), (1, 4), (1, 5)]),
        ("self_copy_and_real", [(3, 3), (1, 2), (4, 4)]),
        ("swap_via_temp", [(1, 9), (2, 1), (9, 2)]),
        ("single_pair", [(4, 7)]),
    ],
)
def test_copy_dma_hazards_and_chains_sequentially_consistent(
    name: str, pairs: list[tuple[int, int]]
) -> None:
    """Chained, WAW, WAR, fan-out, swap, and self copies match sequential order."""
    seed = zlib.crc32(name.encode()) % 10000
    layout, pools = _make_mixed_pools(num_blocks=10, seed=seed)
    copy_fn = make_copy_dma_program(layout, interpret=True)

    src = [s for s, _ in pairs]
    dst = [d for _, d in pairs]
    want = _reference_copy(pools, src, dst, len(pairs))
    got = copy_fn(
        pools,
        jnp.asarray(src, dtype=jnp.int32),
        jnp.asarray(dst, dtype=jnp.int32),
    )
    _assert_pools_match_bytes(got, want)


def test_compact_copy_pairs_strips_noops_and_preserves_chain_order() -> None:
    """Compacting src == dst no-ops keeps active pairs in exact relative order."""
    layout, pools = _make_mixed_pools(num_blocks=10, seed=77)
    copy_fn = make_copy_dma_program(layout, interpret=True)

    src = jnp.asarray([1, 0, 2, 5, 3, 0, 0, 0], dtype=jnp.int32)
    dst = jnp.asarray([2, 0, 3, 5, 4, 0, 0, 0], dtype=jnp.int32)
    src_c, dst_c, num_valid = copy_op_mod._compact_copy_pairs(src, dst)

    assert int(num_valid[0]) == 3
    assert src_c[:3].tolist() == [1, 2, 3]
    assert dst_c[:3].tolist() == [2, 3, 4]

    want = _reference_copy(pools, src.tolist(), dst.tolist(), len(src))
    got = copy_fn(pools, src_c, dst_c, num_valid)
    _assert_pools_match_bytes(got, want)

    # All-zero precompile input produces num_valid == 0 and leaves pools intact.
    zeros = jnp.zeros(8, dtype=jnp.int32)
    z_src, z_dst, z_valid = copy_op_mod._compact_copy_pairs(zeros, zeros)
    assert int(z_valid[0]) == 0
    got_zero = copy_fn(pools, z_src, z_dst, z_valid)
    _assert_pools_match_bytes(got_zero, _reference_copy(pools, [], [], 0))


def test_plan_copy_dma_layout_minimax_target_draft_and_fallbacks() -> None:
    """Verify MiniMax-M3.1 target (180 pools), draft (5 pools), narrow mixed-width
    packing, exact VMEM bounds, and rejection of invalid geometries/dtypes."""
    vmem_64m = 64 << 20
    # MiniMax-M3.1-Flash target pools: 60 layers x 3 tensors = 180 arrays.
    target_geoms = tuple(
        [((10474, 16, 4, 1024), "uint8", 1)] * 60
        + [((10474, 17, 4, 128), "uint8", 1)] * 60
        + [((10474, 8, 128), "float32", 4)] * 60
    )
    target_layout = copy_op_mod._plan_copy_dma_layout(target_geoms, vmem_64m)
    assert target_layout is not None
    assert len(target_layout.dma_plan) == 240
    assert target_layout.row_bytes == 2295 * DMA_UNIT_BYTES

    # Exact VMEM bound fits; 1 byte smaller must reject cleanly.
    exact_vmem = 2 * target_layout.row_bytes + DMA_VMEM_OVERHEAD_BYTES
    assert copy_op_mod._plan_copy_dma_layout(target_geoms, exact_vmem) is not None
    assert copy_op_mod._plan_copy_dma_layout(target_geoms, exact_vmem - 1) is None

    # MiniMax-M3.1-Flash compact draft pools: 5 layers x (768, 8, 2, 4, 128) fp8.
    draft_geoms = tuple([((768, 8, 2, 4, 128), "float8_e4m3fn", 1)] * 5)
    draft_layout = copy_op_mod._plan_copy_dma_layout(draft_geoms, vmem_64m)
    assert draft_layout is not None
    assert len(draft_layout.dma_plan) == 8

    # Mixed narrow widths (128 + 256) with padding overhead larger than payload_bytes
    # must succeed using actual planned units instead of raw payload_bytes.
    narrow_mixed = (
        ((12, 1, 4, 128), "uint8", 1),
        ((12, 3, 4, 256), "uint8", 1),
    )
    narrow_layout = copy_op_mod._plan_copy_dma_layout(narrow_mixed, vmem_64m)
    assert narrow_layout is not None
    assert narrow_layout.row_bytes == 3 * DMA_UNIT_BYTES
    rng = np.random.default_rng(19)
    narrow_pools = [
        jnp.asarray(rng.integers(0, 256, size=s, dtype=np.uint8))
        for s, _, _ in narrow_mixed
    ]
    narrow_copy = make_copy_dma_program(narrow_layout, interpret=True)
    got_narrow = narrow_copy(
        narrow_pools,
        jnp.asarray([1, 2], dtype=jnp.int32),
        jnp.asarray([2, 5], dtype=jnp.int32),
    )
    _assert_pools_match_bytes(
        got_narrow, _reference_copy(narrow_pools, [1, 2], [2, 5], 2)
    )

    # Single pool -> None (already one kernel).
    assert copy_op_mod._plan_copy_dma_layout(draft_geoms[:1], vmem_64m) is None

    # Mismatched num_blocks across pools -> None.
    mismatched = (
        ((10, 4, 4, 512), "uint8", 1),
        ((20, 4, 4, 512), "uint8", 1),
    )
    assert copy_op_mod._plan_copy_dma_layout(mismatched, vmem_64m) is None

    # Unsupported geometry/dtypes (float16, bool, float4_e2m1fn_x2, 0-D, 0-dim).
    for bad_geoms in (
        (((10, 4, 4, 512), "float16", 2), ((10, 4, 4, 512), "float16", 2)),
        (((10, 4, 4, 512), "bool", 1), ((10, 4, 4, 512), "bool", 1)),
        (
            ((10, 4, 4, 512), "float4_e2m1fn_x2", 1),
            ((10, 4, 4, 512), "float4_e2m1fn_x2", 1),
        ),
        (((), "uint8", 1), ((), "uint8", 1)),
        (((10, 0, 4, 512), "uint8", 1), ((10, 4, 4, 512), "uint8", 1)),
        (((10, 0, 4, 512), "uint8", 1), ((10, 0, 4, 512), "uint8", 1)),
    ):
        assert copy_op_mod._plan_copy_dma_layout(bad_geoms, vmem_64m) is None


def test_copy_pool_blocks_dispatch_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """copy_pool_blocks routes multi-pool TPU tensors to the fused runner and
    falls back on CPU, meta, mixed devices, single-pool, or None."""
    dispatched: list[str] = []
    marker_dma = torch.tensor(1, dtype=torch.int32)
    marker_fallback = torch.tensor(2, dtype=torch.int32)

    def fake_fallback(pools, src, dst):
        dispatched.append("fallback")
        return marker_fallback

    def fake_dma(pools, src, dst):
        dispatched.append("dma")
        return marker_dma

    monkeypatch.setattr(copy_op_mod, "copy_mamba_state_blocks", fake_fallback)
    monkeypatch.setattr(copy_op_mod, "_copy_dma_runner", lambda geoms: fake_dma)

    src = torch.zeros(8, dtype=torch.int32)
    dst = torch.zeros(8, dtype=torch.int32)

    # CPU and meta tensors bypass _copy_dma_runner and fall back cleanly.
    cpu_pools = [torch.zeros(8, 4, 4, 512, dtype=torch.uint8) for _ in range(2)]
    assert copy_op_mod.copy_pool_blocks(cpu_pools, src, dst) is marker_fallback

    meta_pools = [
        torch.empty((8, 4, 4, 512), dtype=torch.uint8, device="meta") for _ in range(2)
    ]
    assert copy_op_mod.copy_pool_blocks(meta_pools, src, dst) is marker_fallback

    # Multi-pool TPU tensors take the fused DMA runner.
    fake_tpu_pools = cast(
        list[torch.Tensor],
        [
            SimpleNamespace(
                device=SimpleNamespace(type="tpu"),
                shape=(8, 4, 4, 512),
                dtype=torch.uint8,
                element_size=lambda: 1,
            )
            for _ in range(2)
        ],
    )
    assert copy_op_mod.copy_pool_blocks(fake_tpu_pools, src, dst) is marker_dma

    # Mixed TPU + CPU list falls back directly.
    mixed_pools = [fake_tpu_pools[0], cpu_pools[0]]
    assert copy_op_mod.copy_pool_blocks(mixed_pools, src, dst) is marker_fallback

    # Single TPU pool falls back directly.
    assert copy_op_mod.copy_pool_blocks(fake_tpu_pools[:1], src, dst) is marker_fallback

    # Ineligible geometry (_copy_dma_runner returns None) falls back.
    monkeypatch.setattr(copy_op_mod, "_copy_dma_runner", lambda geoms: None)
    assert copy_op_mod.copy_pool_blocks(fake_tpu_pools, src, dst) is marker_fallback
    assert dispatched == [
        "fallback",
        "fallback",
        "dma",
        "fallback",
        "fallback",
        "fallback",
    ]


def test_copy_dma_runner_fake_tensor_compile_and_fallback_log(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Exercise real `_copy_dma_runner` through `FakeTensorMode` + eager
    `torch.compile(fullgraph=True, dynamic=False)` and verify fallback logging."""
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(vmem_capacity_bytes=64 << 20),
    )
    orig_compile: Any = torch.compile

    def eager_compile(fn: Any = None, **kwargs: Any) -> Any:
        kwargs = {**kwargs, "backend": "eager"}
        return orig_compile(fn, **kwargs) if fn is not None else orig_compile(**kwargs)

    monkeypatch.setattr(torch, "compile", eager_compile)
    copy_op_mod._copy_dma_runner.cache_clear()
    try:
        geoms = (
            ((10, 4, 4, 1024), "uint8", 1),
            ((10, 8, 2, 4, 128), "float8_e4m3fn", 1),
            ((10, 4, 128), "float32", 4),
        )
        runner = copy_op_mod._copy_dma_runner(geoms)
        assert runner is not None
        with FakeTensorMode():
            pools = [
                torch.empty((10, 4, 4, 1024), dtype=torch.uint8),
                torch.empty((10, 8, 2, 4, 128), dtype=torch.float8_e4m3fn),
                torch.empty((10, 4, 128), dtype=torch.float32),
            ]
            src = torch.empty((8,), dtype=torch.int32)
            dst = torch.empty((8,), dtype=torch.int32)
            marker = runner(pools, src, dst)
            assert marker.shape == ()
            assert marker.dtype == torch.int32

        bad_geoms = (
            ((10, 4, 4, 512), "float16", 2),
            ((10, 4, 4, 512), "float16", 2),
        )
        monkeypatch.setattr(copy_op_mod.logger, "propagate", True)
        with caplog.at_level(logging.INFO, logger=copy_op_mod.logger.name):
            assert copy_op_mod._copy_dma_runner(bad_geoms) is None
        assert any(
            "falling back to per-pool copy loop" in r.message for r in caplog.records
        )
    finally:
        copy_op_mod._copy_dma_runner.cache_clear()
