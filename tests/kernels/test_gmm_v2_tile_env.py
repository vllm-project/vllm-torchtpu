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
"""CPU tests of the opt-in gmm_v2 tile overrides (TPU_GMM_V2_*)."""

from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.megablox import gmm_v2 as G

# MiniMax-M3.1-Flash per-core MoE shapes (EP8, 16 local experts, NVFP4 block 128).
H, FE, LOCAL = 6144, 3072, 16
VMEM = int(64 * 1024 * 1024 * 0.9)


@pytest.fixture(autouse=True)
def _tpu7x(monkeypatch):
    monkeypatch.setattr(
        G.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            num_lanes=128,
            mxu_column_size=256,
            vmem_capacity_bytes=64 * 1024 * 1024,
            is_matmul_supported=lambda a, b: True,
            get_sublane_tiling=lambda dtype: 16,
        ),
    )
    for name in (G._PREFILL_TILES_ENV, G._DECODE_W13_ENV):
        monkeypatch.delenv(name, raising=False)
    G._tile_env.cache_clear()
    yield
    G._tile_env.cache_clear()


def _cfgs(size_k):
    lhs = G.InputConfigs(quant_dtype=None, quant_block_size=size_k, dtype=jnp.bfloat16)
    rhs = G.InputConfigs(
        quant_dtype=jnp.float4_e2m1fn,
        quant_block_size=128,
        dtype=jnp.float4_e2m1fn,
        has_scale=True,
    )
    return lhs, rhs


def _tiles(size_m, gate_up):
    k, n = (H, 2 * FE) if gate_up else (FE, H)
    dims = G.Dimensions(
        size_m=size_m, size_k=k, size_n=n, size_group=LOCAL,
        size_lhs_group=LOCAL, size_lhs_sublane=16,
    )
    lhs, rhs = _cfgs(k)
    return G.calculate_tiling(dims, lhs, rhs, VMEM, "swigluoai" if gate_up else None)


@pytest.mark.parametrize("size_m", [128, 2048, 4096, 32768])
@pytest.mark.parametrize("gate_up", [True, False])
def test_unset_env_keeps_default_tiles(size_m, gate_up):
    assert _tiles(size_m, gate_up) == G._calculate_tiling(
        *_args(size_m, gate_up)
    )


def _args(size_m, gate_up):
    k, n = (H, 2 * FE) if gate_up else (FE, H)
    dims = G.Dimensions(
        size_m=size_m, size_k=k, size_n=n, size_group=LOCAL,
        size_lhs_group=LOCAL, size_lhs_sublane=16,
    )
    lhs, rhs = _cfgs(k)
    return dims, lhs, rhs, VMEM, "swigluoai" if gate_up else None


@pytest.mark.parametrize("gate_up", [True, False])
def test_prefill_tiles_apply_above_decode_max(monkeypatch, gate_up):
    monkeypatch.setenv(G._PREFILL_TILES_ENV, "256:128/256")
    for size_m in (4096, 32768):
        t = _tiles(size_m, gate_up)
        assert (t.tile_m, t.bucket_base, t.bucket_sizes) == (256, 128, (128, 256))
        default = G._calculate_tiling(*_args(size_m, gate_up))
        assert (t.tile_k, t.tile_n, t.rhs_buffer_count) == (
            default.tile_k, default.tile_n, default.rhs_buffer_count)
    # decode-sized buffers keep their tiles
    assert _tiles(2048, gate_up) == G._calculate_tiling(*_args(2048, gate_up))


def test_prefill_tiles_max_size_m(monkeypatch):
    monkeypatch.setenv(G._PREFILL_TILES_ENV, "256:128/256@12288")
    assert _tiles(12288, True).bucket_sizes == (128, 256)
    assert _tiles(16384, True) == G._calculate_tiling(*_args(16384, True))


def test_prefill_tiles_bad_spec(monkeypatch):
    monkeypatch.setenv(G._PREFILL_TILES_ENV, "256:128")
    with pytest.raises(ValueError):
        _tiles(4096, True)


def test_decode_w13_small_and_large_decode(monkeypatch):
    monkeypatch.setenv(G._DECODE_W13_ENV, "3072:2:2")
    for size_m in (32, 512):
        t = _tiles(size_m, True)
        d = G._calculate_tiling(*_args(size_m, True))
        assert (t.tile_n, t.rhs_buffer_count) == (3072, 2)
        assert (t.tile_m, t.bucket_sizes) == (d.tile_m, d.bucket_sizes)
        t2 = _tiles(size_m, False)
        assert t2 == G.dataclasses.replace(
            G._calculate_tiling(*_args(size_m, False)), rhs_buffer_count=2)
    for size_m in (1536, 2048):
        t = _tiles(size_m, True)
        assert t == G.dataclasses.replace(
            G._calculate_tiling(*_args(size_m, True)), rhs_buffer_count=2)
        assert _tiles(size_m, False) == G._calculate_tiling(*_args(size_m, False))
    assert _tiles(4096, True) == G._calculate_tiling(*_args(4096, True))


def test_decode_w13_default_down_depth(monkeypatch):
    monkeypatch.setenv(G._DECODE_W13_ENV, "3072:2")
    assert _tiles(512, False) == G._calculate_tiling(*_args(512, False))
    assert _tiles(512, True).tile_n == 3072


def test_decode_w13_over_vmem_falls_back(monkeypatch):
    # three 18.9 MB gate_up blocks do not fit
    monkeypatch.setenv(G._DECODE_W13_ENV, "3072:3")
    assert _tiles(512, True) == G._calculate_tiling(*_args(512, True))


def test_vmem_estimate_counts_rhs_buffers():
    lhs, rhs = _cfgs(H)
    e3 = G.gmm_vmem_estimate(32, 3072, H, lhs_cfgs=lhs, rhs_cfgs=rhs, fuse_act="swigluoai")
    e2 = G.gmm_vmem_estimate(
        32, 3072, H, lhs_cfgs=lhs, rhs_cfgs=rhs, fuse_act="swigluoai", rhs_buffer_count=2
    )
    assert e3 - e2 == 2 * G.rhs_weight_block_bytes(H, 3072, rhs)


# Multi-range specs ("+"), and the optional tile_n / rhs-buffer fields.

def test_parse_single_spec_unchanged():
    (s,) = G._parse_prefill_tiles("256:128/256@12288")
    assert s == G._PrefillTiles(256, (128, 256), 12288, None, None, None)
    (s,) = G._parse_prefill_tiles("256:128,192,256")
    assert s == G._PrefillTiles(256, (128, 192, 256), None, None, None, None)


def test_parse_multi_spec_and_fields():
    specs = G._parse_prefill_tiles("256:128/256@12288+384:256/320/384:1536:2@65536")
    assert specs == (
        G._PrefillTiles(256, (128, 256), 12288, None, None, None),
        G._PrefillTiles(384, (256, 320, 384), 65536, 1536, 2, 1536),
    )
    assert G._prefill_spec_for(specs, 4096) is specs[0]
    assert G._prefill_spec_for(specs, 12288) is specs[0]
    assert G._prefill_spec_for(specs, 32768) is specs[1]
    assert G._prefill_spec_for(specs, 65536) is specs[1]
    assert G._prefill_spec_for(specs, 65537) is None
    # an unbounded spec catches everything after it
    specs = G._parse_prefill_tiles("256:128/256@12288+320:192/256/320")
    assert G._prefill_spec_for(specs, 1 << 20) is specs[1]


@pytest.mark.parametrize(
    "raw", ["256:128", "256:128/256:100", "256:128/256:1536:1", "256:128/256:1:2:3",
            "256:128/256+320:256", "256:128/256:1536/3072/768", "256:128/256:1536/100"]
)
def test_parse_bad_specs(raw):
    with pytest.raises(ValueError):
        G._parse_prefill_tiles(raw)


def test_old_string_still_skips_16k_chunk(monkeypatch):
    # the c16 served string: m=65536 (16K tokens x top-4) keeps the default
    monkeypatch.setenv(G._PREFILL_TILES_ENV, "256:128/256@12288")
    assert _tiles(65536, True) == G._calculate_tiling(*_args(65536, True))
    assert _tiles(65536, False) == G._calculate_tiling(*_args(65536, False))


@pytest.mark.parametrize("gate_up", [True, False])
def test_second_range_reaches_16k_chunk(monkeypatch, gate_up):
    monkeypatch.setenv(G._PREFILL_TILES_ENV, "256:128/256@12288+320:192/256/320@65536")
    small = _tiles(8192, gate_up)
    assert (small.tile_m, small.bucket_sizes) == (256, (128, 256))
    big = _tiles(65536, gate_up)
    d = G._calculate_tiling(*_args(65536, gate_up))
    assert (big.tile_m, big.bucket_base, big.bucket_sizes) == (320, 192, (192, 256, 320))
    assert (big.tile_k, big.tile_n, big.rhs_buffer_count) == (
        d.tile_k, d.tile_n, d.rhs_buffer_count)
    # past the last bound: default
    assert _tiles(131072, gate_up) == G._calculate_tiling(*_args(131072, gate_up))


def test_tile_n_and_buffers_fields(monkeypatch):
    monkeypatch.setenv(G._PREFILL_TILES_ENV, "320:192/256/320:768:3@65536")
    t = _tiles(65536, True)
    assert (t.tile_m, t.tile_n, t.rhs_buffer_count) == (320, 768, 3)
    # tile_n must divide the per-rhs n (3072 gate_up / 6144 down): 768 divides both
    assert _tiles(65536, False).tile_n == 768


def test_tile_n_not_dividing_falls_back(monkeypatch):
    monkeypatch.setenv(G._PREFILL_TILES_ENV, "320:192/256/320:1280@65536")
    assert _tiles(65536, True) == G._calculate_tiling(*_args(65536, True))


def test_over_vmem_spec_falls_back(monkeypatch):
    # tile_n 3072 with 3 gate_up buffers is ~71 MiB > the 57.6 MiB limit
    monkeypatch.setenv(G._PREFILL_TILES_ENV, "320:192/256/320:3072:3@65536")
    assert _tiles(65536, True) == G._calculate_tiling(*_args(65536, True))


def test_per_op_tile_n(monkeypatch):
    # the c16 16K-chunk pick (j-c5a7d3d8): tm384, gate_up tn 1536, down tn 3072
    monkeypatch.setenv(
        G._PREFILL_TILES_ENV, "256:128/256@12288+384:128/192/256/320/384:1536/3072@65536"
    )
    w13, w2 = _tiles(65536, True), _tiles(65536, False)
    assert (w13.tile_m, w13.tile_n, w13.bucket_sizes) == (384, 1536, (128, 192, 256, 320, 384))
    assert (w2.tile_m, w2.tile_n, w2.bucket_sizes) == (384, 3072, (128, 192, 256, 320, 384))
    d13, d2 = (G._calculate_tiling(*_args(65536, g)) for g in (True, False))
    assert (w13.tile_k, w13.rhs_buffer_count) == (d13.tile_k, d13.rhs_buffer_count)
    assert (w2.tile_k, w2.rhs_buffer_count) == (d2.tile_k, d2.rhs_buffer_count)
    assert _tiles(8192, False).tile_m == 256
