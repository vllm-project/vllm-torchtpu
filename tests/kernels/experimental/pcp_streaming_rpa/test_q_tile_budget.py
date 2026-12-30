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
"""CPU checks for the default PCP attention Q tile and its VMEM budget."""

from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa.wrapper import get_kv_cache_shape
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import wrapper as pcp_wrapper

FP8 = jnp.float8_e4m3fn
BF16 = jnp.bfloat16
HEAD = pcp_wrapper.KVLayout.HEAD_ALONG_SUBLANE
SEQ = pcp_wrapper.KVLayout.SEQ_ALONG_LANE
MIB = 1024**2


def _q_tile_inputs(q_heads, kv_heads, head_dim, kv_dtype, page_size, kv_layout):
    q_per_kv = q_heads // kv_heads
    q_per_kv += q_per_kv % 2
    q = SimpleNamespace(
        shape=(512, kv_heads, q_per_kv, head_dim), dtype=jnp.dtype(jnp.bfloat16)
    )
    cache_shape = get_kv_cache_shape(
        64, page_size, kv_heads, head_dim, kv_dtype, kv_layout
    )
    return q, SimpleNamespace(shape=cache_shape, dtype=jnp.dtype(kv_dtype))


def _patch_vmem_capacity(monkeypatch, capacity_mib):
    monkeypatch.setattr(
        pcp_wrapper.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(vmem_capacity_bytes=capacity_mib * MIB),
    )


# Tilings of the BF16 Q buffer and FP32 accumulator and softmax states in v7x
# compile reports.
@pytest.mark.parametrize(
    "rows,expected",
    [(2, 2), (4, 4), (6, 8), (8, 8), (12, 16), (16, 16), (24, 24)],
)
def test_vmem_sublanes_pads_to_the_vmem_tile(rows, expected):
    assert pcp_wrapper._vmem_sublanes(rows) == expected


# Q rows with the current-tokens pass's declared scratch (Q tile scratch, ring
# slots and about 0.01 MiB of metadata) and total VMEM in v7x compile reports.
@pytest.mark.parametrize(
    "q_heads,kv_heads,head_dim,kv_dtype,page_size,kv_layout,rows,declared,total",
    [
        pytest.param(32, 2, 256, FP8, 256, HEAD, 512, 40.76, 52.36, id="qwen35-fp8"),
        pytest.param(32, 2, 256, BF16, 256, HEAD, 512, 41.51, 53.10, id="qwen35-bf16"),
        pytest.param(32, 2, 256, FP8, 256, SEQ, 512, 40.76, 50.29, id="qwen35-hnd"),
        pytest.param(16, 4, 256, BF16, 256, HEAD, 512, 23.01, 39.02, id="4-q-per-kv"),
        pytest.param(32, 32, 256, BF16, 256, HEAD, 128, 44.01, 63.49, id="1-q-per-kv"),
        pytest.param(48, 8, 128, BF16, 256, HEAD, 256, 31.01, 42.01, id="6-q-per-kv"),
        pytest.param(96, 8, 128, BF16, 256, HEAD, 128, 31.01, 38.22, id="12-q-per-kv"),
        pytest.param(48, 2, 128, BF16, 256, HEAD, 512, 42.76, 52.35, id="24-q-per-kv"),
        pytest.param(32, 4, 128, BF16, 128, HEAD, 512, 28.76, 39.86, id="128-page"),
        pytest.param(32, 2, 128, FP8, 512, HEAD, 512, 28.76, 59.72, id="512-page"),
        pytest.param(32, 2, 256, FP8, 1024, HEAD, 128, 13.01, 33.86, id="1024-page"),
        # Over VMEM, so the report gives the total and its 83.64 MiB of spill.
        pytest.param(
            32, 2, 256, FP8, 1024, HEAD, 512, 43.01, 126.65, id="1024-page-512-rows"
        ),
    ],
)
def test_q_tile_vmem_matches_compile_reports(
    q_heads, kv_heads, head_dim, kv_dtype, page_size, kv_layout, rows, declared, total
):
    q, cache = _q_tile_inputs(
        q_heads, kv_heads, head_dim, kv_dtype, page_size, kv_layout
    )
    scratch_per_row, spill_per_row, ring_bytes = pcp_wrapper._q_tile_vmem_bytes(
        q, cache, page_size=page_size
    )
    allocated = rows * scratch_per_row + ring_bytes
    assert declared - 0.02 <= allocated / MIB <= declared
    estimate = allocated + rows * spill_per_row + pcp_wrapper._FIXED_VMEM_BYTES
    assert estimate / MIB >= total


# Rank-local heads, page tokens and the largest Q tile that compiled on v7x.
@pytest.mark.parametrize(
    "q_heads,kv_heads,head_dim,kv_dtype,page_size,kv_layout,expected_tile",
    [
        pytest.param(32, 2, 256, FP8, 256, HEAD, 512, id="qwen35-tp1-fp8"),
        pytest.param(32, 2, 256, BF16, 256, HEAD, 512, id="qwen35-tp1-bf16"),
        pytest.param(32, 2, 256, FP8, 256, SEQ, 512, id="qwen35-tp1-fp8-hnd"),
        pytest.param(16, 1, 256, FP8, 256, HEAD, 512, id="qwen35-tp2-fp8"),
        pytest.param(16, 4, 256, BF16, 256, HEAD, 512, id="4-q-per-kv"),
        pytest.param(32, 4, 128, BF16, 128, HEAD, 512, id="128-token-pages"),
        pytest.param(32, 8, 256, BF16, 256, HEAD, 256, id="8-kv-heads"),
        pytest.param(64, 8, 128, BF16, 256, HEAD, 256, id="64-q-heads"),
        pytest.param(48, 8, 128, BF16, 256, HEAD, 256, id="6-q-per-kv-pads"),
        pytest.param(96, 8, 128, BF16, 256, HEAD, 128, id="12-q-per-kv-pads"),
        pytest.param(32, 2, 256, FP8, 512, HEAD, 256, id="512-token-pages"),
        pytest.param(32, 2, 256, FP8, 1024, HEAD, 128, id="1024-token-pages"),
        pytest.param(32, 32, 256, BF16, 256, HEAD, 128, id="32-kv-heads"),
        pytest.param(48, 2, 128, BF16, 256, HEAD, 512, id="24-q-per-kv"),
        pytest.param(32, 2, 128, FP8, 1024, HEAD, 256, id="head-dim-128-1024-pages"),
    ],
)
def test_default_q_tile_is_largest_tile_that_compiles(
    monkeypatch,
    q_heads,
    kv_heads,
    head_dim,
    kv_dtype,
    page_size,
    kv_layout,
    expected_tile,
):
    _patch_vmem_capacity(monkeypatch, 64)
    q, cache = _q_tile_inputs(
        q_heads, kv_heads, head_dim, kv_dtype, page_size, kv_layout
    )
    tile = pcp_wrapper._default_q_block_size(
        q, cache, page_size=page_size, interleave_size=128
    )
    assert tile == expected_tile


def test_default_q_tile_keeps_compile_multiple_with_larger_vmem(monkeypatch):
    _patch_vmem_capacity(monkeypatch, 128)
    q, cache = _q_tile_inputs(64, 8, 128, BF16, 256, HEAD)
    tile = pcp_wrapper._default_q_block_size(
        q, cache, page_size=256, interleave_size=128
    )
    assert tile == 512


@pytest.mark.parametrize(
    "q_heads,kv_heads,page_size,interleave_size",
    [
        # 256 rows of Q tile scratch alone take 80 MiB.
        (128, 8, 256, 256),
        (128, 8, 256, 512),
        # 20 MiB of scratch at 128 rows and 48 MiB of ring slots each fit,
        # but not together.
        (32, 32, 512, 128),
    ],
)
def test_default_q_tile_rejects_interleave_floor(
    monkeypatch, q_heads, kv_heads, page_size, interleave_size
):
    _patch_vmem_capacity(monkeypatch, 64)
    q, cache = _q_tile_inputs(q_heads, kv_heads, 256, BF16, page_size, HEAD)
    with pytest.raises(ValueError, match="smallest size"):
        pcp_wrapper._default_q_block_size(
            q, cache, page_size=page_size, interleave_size=interleave_size
        )


@pytest.mark.parametrize("interleave_size", [1, 8, 16])
def test_default_q_tile_stops_at_the_16_row_hbm_tile(monkeypatch, interleave_size):
    # 5 MiB of VMEM fits no 16-row tile by the spill estimate, but its scratch
    # and ring slots (2 MiB) fit, so the tile stops at 16 rows.
    _patch_vmem_capacity(monkeypatch, 5)
    q, cache = _q_tile_inputs(32, 2, 256, FP8, 256, HEAD)
    tile = pcp_wrapper._default_q_block_size(
        q, cache, page_size=256, interleave_size=interleave_size
    )
    assert tile == 16


def test_default_q_tile_rejects_kv_ring_over_vmem(monkeypatch):
    _patch_vmem_capacity(monkeypatch, 64)
    # Three 24 MiB KV ring slots exceed the 64 MiB VMEM.
    q, cache = _q_tile_inputs(32, 8, 128, BF16, 6144, HEAD)
    with pytest.raises(ValueError, match="reduce the KV cache page size"):
        pcp_wrapper._default_q_block_size(q, cache, page_size=6144, interleave_size=128)
