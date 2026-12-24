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
"""Unit tests for the heads-major Pallas ``fused_vspace_weighted_hm`` kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.layers.adapter import dcp_vspace
from vllm_torchtpu.layers.adapter.dcp_vspace import (
    _choose_vspace_token_block,
    can_use_fused_vspace_weighted_hm,
    fused_vspace_weighted_hm,
)


def test_can_use_fused_vspace_weighted_hm_predicates():
    assert can_use_fused_vspace_weighted_hm(128, 64, 512, 256)
    assert can_use_fused_vspace_weighted_hm(256, 64, 512, 256)
    assert can_use_fused_vspace_weighted_hm(384, 64, 512, 256)
    assert can_use_fused_vspace_weighted_hm(512, 64, 512, 256)
    assert can_use_fused_vspace_weighted_hm(2048, 64, 512, 256)
    assert _choose_vspace_token_block(128) == 128
    assert _choose_vspace_token_block(256) == 256
    assert _choose_vspace_token_block(384) == 128
    assert _choose_vspace_token_block(512) == 256
    assert not can_use_fused_vspace_weighted_hm(64, 64, 512, 256)
    assert not can_use_fused_vspace_weighted_hm(512, 4, 512, 256)
    assert not can_use_fused_vspace_weighted_hm(512, 64, 192, 256)


@pytest.mark.parametrize("tokens", [128, 256, 512])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("out_dtype_name", ["bfloat16", "float32"])
def test_fused_vspace_weighted_hm_race_checked_and_nan_safe(
    tokens, scaled, out_dtype_name
):
    out_dtype = getattr(jnp, out_dtype_name)
    rng = np.random.default_rng(700 + tokens + int(scaled))
    heads, latent_dim, v_head_dim = 16, 512, 256
    o_np = rng.standard_normal((tokens, heads, latent_dim)).astype(np.float32)
    w_np = np.exp(rng.standard_normal((tokens, heads)).astype(np.float32) - 2.0)
    w_np[5, :] = 0.0
    o_np[5, :, :] = np.nan
    w_np[tokens - 3, 2] = 0.0
    o_np[tokens - 3, 2, :] = np.nan

    o = jnp.array(o_np, dtype=jnp.bfloat16)
    w = jnp.array(w_np, dtype=jnp.float32)
    if scaled:
        w_bits = rng.integers(
            0, 120, size=(heads, latent_dim, v_head_dim), dtype=np.uint8
        )
        w_uv = jnp.array(w_bits).view(jnp.float8_e4m3fn)
        w_scale = jnp.array(
            np.abs(rng.standard_normal((heads, 1, v_head_dim))) * 0.03 + 1e-3,
            dtype=jnp.float32,
        )
    else:
        w_uv = jnp.array(
            rng.standard_normal((heads, latent_dim, v_head_dim)) * 0.05,
            dtype=jnp.bfloat16,
        )
        w_scale = None

    actual = fused_vspace_weighted_hm(
        o,
        w,
        w_uv,
        w_scale,
        out_dtype=out_dtype,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    assert actual.shape == (heads, tokens, v_head_dim)
    assert actual.dtype == out_dtype
    got = np.asarray(actual, dtype=np.float32)
    assert np.isfinite(got).all()

    o_clean = np.nan_to_num(np.asarray(o, dtype=np.float32), nan=0.0)
    wuv_f32 = np.asarray(w_uv.astype(jnp.float32), dtype=np.float64)
    ref = np.einsum("thc,hcv->htv", o_clean.astype(np.float64), wuv_f32)
    if w_scale is not None:
        ref = ref * np.asarray(w_scale, dtype=np.float64)
    wt = w_np.T[:, :, None].astype(np.float64)
    ref = np.where(wt > 0, ref * wt, 0.0).astype(np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=2e-3)
    np.testing.assert_array_equal(got[:, 5, :], 0.0)
    np.testing.assert_array_equal(got[2, tokens - 3, :], 0.0)


@pytest.mark.parametrize("tokens", [128, 256, 512, 2048])
@pytest.mark.parametrize("scaled", [False, True])
def test_vspace_weighted_heads_major_jax_lowers_on_tpu7x(tokens, scaled, monkeypatch):
    from jax._src import tpu_custom_call

    monkeypatch.setattr(tpu_custom_call, "ir_version_override", lambda: 16)
    monkeypatch.setattr(
        dcp_vspace.envs, "TPU_FUSED_VSPACE_WEIGHTED_HM", True, raising=False
    )
    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="tpu7x:2x2x1",
        chip_config_name="megachip",
        num_slices=1,
    )
    o_sh = jax.ShapeDtypeStruct((tokens, 64, 512), jnp.bfloat16)
    w_sh = jax.ShapeDtypeStruct((tokens, 64), jnp.float32)
    wuv_dtype = jnp.float8_e4m3fn if scaled else jnp.bfloat16
    wuv_sh = jax.ShapeDtypeStruct((64, 512, 256), wuv_dtype)
    with jax.default_device(topo.devices[0]):
        if scaled:
            sc_sh = jax.ShapeDtypeStruct((64, 1, 256), jnp.float32)
            comp = (
                jax.jit(
                    lambda o, w, wuv, sc: (
                        dcp_vspace.vspace_weighted_heads_major_jax(
                            o, w, wuv, sc, out_dtype=jnp.bfloat16
                        )
                    )
                )
                .lower(o_sh, w_sh, wuv_sh, sc_sh)
                .compile()
            )
        else:
            comp = (
                jax.jit(
                    lambda o, w, wuv: (
                        dcp_vspace.vspace_weighted_heads_major_jax(
                            o, w, wuv, None, out_dtype=jnp.bfloat16
                        )
                    )
                )
                .lower(o_sh, w_sh, wuv_sh)
                .compile()
            )
    ma = comp.memory_analysis()
    assert getattr(ma, "temp_size_in_bytes", 0) == 0


@pytest.mark.parametrize(("tokens", "pieces"), [(1024, 2), (1024, 4), (512, 2)])
@pytest.mark.parametrize("scaled", [False, True])
def test_row_block_is_read_in_place_bit_for_bit(tokens, pieces, scaled):
    """A merge chunk read in place from the whole partial (`start`) is
    bitwise the kernel on that chunk's slice, and a wrong block is not."""
    rng = np.random.default_rng(900 + tokens + pieces + int(scaled))
    heads, latent_dim, v_head_dim = 16, 512, 256
    o = jnp.array(rng.standard_normal((tokens, heads, latent_dim)), jnp.bfloat16)
    if scaled:
        w_bits = rng.integers(
            0, 120, size=(heads, latent_dim, v_head_dim), dtype=np.uint8
        )
        w_uv = jnp.array(w_bits).view(jnp.float8_e4m3fn)
        w_scale = jnp.array(
            np.abs(rng.standard_normal((heads, 1, v_head_dim))) * 0.03 + 1e-3,
            dtype=jnp.float32,
        )
    else:
        w_uv = jnp.array(
            rng.standard_normal((heads, latent_dim, v_head_dim)) * 0.05,
            dtype=jnp.bfloat16,
        )
        w_scale = None
    rows = tokens // pieces

    def bits(x):
        return np.asarray(x).view(np.uint16)

    for piece in range(pieces):
        w = jnp.array(
            np.exp(rng.standard_normal((rows, heads)) - 2.0), dtype=jnp.float32
        )
        sliced = fused_vspace_weighted_hm(
            o[piece * rows : (piece + 1) * rows], w, w_uv, w_scale, interpret=True
        )
        in_place = fused_vspace_weighted_hm(
            o, w, w_uv, w_scale, start=piece * rows, interpret=True
        )
        np.testing.assert_array_equal(bits(in_place), bits(sliced))
        if piece:
            wrong = fused_vspace_weighted_hm(
                o, w, w_uv, w_scale, start=(piece - 1) * rows, interpret=True
            )
            assert not np.array_equal(bits(wrong), bits(sliced))


def test_row_block_start_must_be_a_whole_token_block():
    assert can_use_fused_vspace_weighted_hm(512, 64, 512, 256, start=1024)
    assert not can_use_fused_vspace_weighted_hm(512, 64, 512, 256, start=256)
    assert can_use_fused_vspace_weighted_hm(256, 64, 512, 256, start=256)
    assert not can_use_fused_vspace_weighted_hm(256, 64, 512, 256, start=128)
