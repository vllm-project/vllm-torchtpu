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

    view_dt = np.uint16 if out_dtype == jnp.bfloat16 else np.uint32
    ref_bits = np.asarray(actual).view(view_dt)
    for fast_mode in (1, 2):
        fast = fused_vspace_weighted_hm(
            o,
            w,
            w_uv,
            w_scale,
            out_dtype=out_dtype,
            fast_mode=fast_mode,
            interpret=pltpu.InterpretParams(detect_races=True),
        )
        np.testing.assert_array_equal(np.asarray(fast).view(view_dt), ref_bits)


@pytest.mark.parametrize(("tokens", "row_start"), [(512, 1536), (256, 768), (512, 0)])
@pytest.mark.parametrize("scaled", [False, True])
def test_fused_vspace_weighted_hm_reads_its_rows_in_place(tokens, row_start, scaled):
    """`row_start` reads rows `[row_start, row_start + T)` of a longer partial:
    bit for bit the kernel on the sliced partial."""
    rng = np.random.default_rng(900 + tokens + row_start)
    heads, latent_dim, v_head_dim = 16, 512, 256
    o = jnp.array(
        rng.standard_normal((2048, heads, latent_dim)), dtype=jnp.bfloat16
    )
    w = jnp.array(np.exp(rng.standard_normal((tokens, heads)) - 1.0), jnp.float32)
    w = w.at[3].set(0.0)
    w_uv = jnp.array(
        rng.standard_normal((heads, latent_dim, v_head_dim)) * 0.05, jnp.bfloat16
    )
    w_scale = (
        jnp.array(rng.random((heads, 1, v_head_dim)) + 0.5, jnp.float32)
        if scaled
        else None
    )
    got = fused_vspace_weighted_hm(
        o, w, w_uv, w_scale, row_start=row_start, interpret=True
    )
    want = fused_vspace_weighted_hm(
        o[row_start : row_start + tokens], w, w_uv, w_scale, interpret=True
    )
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
    )


def test_vspace_merge_chunks_read_the_partial_without_a_copy(monkeypatch):
    """Eight 512-row chunks of a 4096-row partial (the c4k merge) compile to
    eight kernels over the one partial buffer, with no temporary: a sliced
    operand compiles to a 256 MiB copy of the partial."""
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
    rows, step = 4096, 512

    def merge_operands(o, w, w_uv):
        return [
            dcp_vspace.vspace_weighted_heads_major_jax(
                o,
                w[c * step : (c + 1) * step],
                w_uv,
                None,
                out_dtype=jnp.bfloat16,
                row_start=c * step,
            )
            for c in range(rows // step)
        ]

    with jax.default_device(topo.devices[0]):
        comp = (
            jax.jit(merge_operands)
            .lower(
                jax.ShapeDtypeStruct((rows, 64, 512), jnp.bfloat16),
                jax.ShapeDtypeStruct((rows, 64), jnp.float32),
                jax.ShapeDtypeStruct((64, 512, 256), jnp.bfloat16),
            )
            .compile()
        )
    assert comp.as_text().count("tpu_custom_call") == rows // step
    assert comp.memory_analysis().temp_size_in_bytes == 0


@pytest.mark.parametrize("tokens", [128, 256, 512, 2048])
@pytest.mark.parametrize("scaled", [False, True])
def test_vspace_weighted_heads_major_jax_lowers_on_tpu7x(
    tokens, scaled, monkeypatch
):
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
