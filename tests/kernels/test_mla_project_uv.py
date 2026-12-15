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
"""Unit tests for the token-major Pallas ``fused_project_uv`` kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla.project_uv import (
    _choose_token_block,
    can_use_fused_project_uv,
    can_use_fused_project_uv_vmem,
    fused_project_uv,
    fused_project_uv_vmem,
)


def _reference_project_uv_f64(
    partial: jax.Array,
    w_uv: jax.Array,
    w_uv_scale: jax.Array | None,
) -> np.ndarray:
    """IEEE ``float64`` oracle for ``(partial @ w_uv) * w_uv_scale``."""
    p_f64 = np.asarray(partial.astype(jnp.float32), dtype=np.float64)
    w_f64 = np.asarray(w_uv.astype(jnp.float32), dtype=np.float64)
    out = np.einsum("thc,hcv->thv", p_f64, w_f64)
    if w_uv_scale is not None:
        s_f64 = np.asarray(w_uv_scale.astype(jnp.float32), dtype=np.float64).reshape(
            1, partial.shape[1], -1
        )
        out = out * s_f64
    return out


def _assert_close_to_f64_bf16(actual_bf16: jax.Array, ref_f64: np.ndarray):
    """Every ``bfloat16`` element matches ``bfloat16(ref_f64)`` within 1 bf16 ULP
    plus the ``f32`` K=512 cancellation floor (``5e-4``)."""
    ref_f32 = ref_f64.astype(np.float32)
    ref_bf16_f32 = np.asarray(jnp.array(ref_f32, dtype=jnp.bfloat16), dtype=np.float32)
    got_f32 = np.asarray(actual_bf16, dtype=np.float32)
    exp = np.floor(np.log2(np.maximum(np.abs(ref_bf16_f32), 2.0**-126))).astype(
        np.int32
    )
    one_bf16_ulp = np.ldexp(np.ones_like(ref_bf16_f32), exp - 7)
    diff = np.abs(got_f32 - ref_bf16_f32)
    assert bool(np.all(diff <= one_bf16_ulp + 5e-4)), (
        f"max diff = {float(np.max(diff))}"
    )


def _reference_project_uv_tiled(
    partial: jax.Array,
    w_uv: jax.Array,
    w_uv_scale: jax.Array | None,
    out_dtype: jnp.dtype,
    block_t: int | None = None,
) -> jax.Array:
    """Exact bit-for-bit reference matching the kernel's ``jnp.dot`` tile shape."""
    tokens, heads, _ = partial.shape
    step = _choose_token_block(tokens) if block_t is None else min(tokens, block_t)
    row_blocks = []
    for t0 in range(0, tokens, step):
        p_tile = partial[t0 : t0 + step].astype(jnp.bfloat16)
        cols = []
        for h in range(heads):
            acc = jnp.dot(p_tile[:, h, :], w_uv[h], preferred_element_type=jnp.float32)
            if w_uv_scale is not None:
                sc = w_uv_scale.astype(jnp.float32).reshape(heads, -1)[h : h + 1]
                acc = acc * sc
            cols.append(acc.astype(out_dtype)[:, None, :])
        row_blocks.append(jnp.concatenate(cols, axis=1))
    return jnp.concatenate(row_blocks, axis=0)


def test_can_use_fused_project_uv_predicates():
    assert can_use_fused_project_uv(64, 64, 512, 256)
    assert can_use_fused_project_uv(72, 64, 512, 256)
    assert can_use_fused_project_uv(80, 64, 512, 256)
    assert can_use_fused_project_uv(96, 64, 512, 256)
    assert can_use_fused_project_uv(160, 64, 512, 256)
    assert can_use_fused_project_uv(192, 64, 512, 256)
    assert can_use_fused_project_uv(224, 64, 512, 256)
    assert can_use_fused_project_uv(256, 64, 512, 256)
    assert can_use_fused_project_uv(384, 64, 512, 256)
    assert can_use_fused_project_uv(512, 64, 512, 256)
    assert _choose_token_block(72) == 72
    assert _choose_token_block(80) == 80
    assert _choose_token_block(192) == 192
    assert _choose_token_block(256) == 256
    assert _choose_token_block(384) == 192
    assert _choose_token_block(512) == 256
    assert not can_use_fused_project_uv(4, 64, 512, 256)
    assert not can_use_fused_project_uv(12, 64, 512, 256)
    assert not can_use_fused_project_uv(64, 4, 512, 256)
    assert not can_use_fused_project_uv(64, 64, 192, 256)
    assert not can_use_fused_project_uv(64, 64, 512, 64)


@pytest.mark.parametrize("tokens", [8, 16, 64, 72, 80, 96, 160, 192, 384, 512])
@pytest.mark.parametrize("out_dtype", [jnp.bfloat16, jnp.float32])
def test_fused_project_uv_fp8_scaled_race_checked(tokens, out_dtype):
    rng = np.random.default_rng(100 + tokens)
    heads, latent_dim, v_head_dim = 16, 512, 256
    partial = jnp.array(
        rng.standard_normal((tokens, heads, latent_dim)), dtype=jnp.bfloat16
    )
    w_bits = rng.integers(0, 120, size=(heads, latent_dim, v_head_dim), dtype=np.uint8)
    w_uv = jnp.array(w_bits).view(jnp.float8_e4m3fn)
    w_scale = jnp.array(
        np.abs(rng.standard_normal((heads, 1, v_head_dim))) * 0.03 + 1e-3,
        dtype=jnp.bfloat16,
    )

    ref_f64 = _reference_project_uv_f64(partial, w_uv, w_scale)
    ref_tiled = _reference_project_uv_tiled(partial, w_uv, w_scale, out_dtype)
    actual = fused_project_uv(
        partial,
        w_uv,
        w_scale,
        out_dtype=out_dtype,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    assert actual.shape == (tokens, heads, v_head_dim)
    assert actual.dtype == out_dtype
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(ref_tiled))
    if out_dtype == jnp.float32:
        np.testing.assert_allclose(
            np.asarray(actual), ref_f64.astype(np.float32), rtol=2e-5, atol=5e-4
        )
    else:
        _assert_close_to_f64_bf16(actual, ref_f64)


@pytest.mark.parametrize("tokens", [16, 80, 96, 192])
def test_fused_project_uv_bf16_unscaled_race_checked(tokens):
    rng = np.random.default_rng(200 + tokens)
    heads, latent_dim, v_head_dim = 16, 512, 256
    partial = jnp.array(
        rng.standard_normal((tokens, heads, latent_dim)) * 0.5,
        dtype=jnp.bfloat16,
    )
    w_uv = jnp.array(
        rng.standard_normal((heads, latent_dim, v_head_dim)) * 0.1,
        dtype=jnp.bfloat16,
    )

    ref_f64 = _reference_project_uv_f64(partial, w_uv, None)
    ref_tiled = _reference_project_uv_tiled(partial, w_uv, None, jnp.bfloat16)
    actual = fused_project_uv(
        partial,
        w_uv,
        None,
        out_dtype=jnp.bfloat16,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(ref_tiled))
    _assert_close_to_f64_bf16(actual, ref_f64)


@pytest.mark.parametrize("tokens", [64, 72, 80, 96, 160, 192, 224, 256, 384, 512])
def test_fused_project_uv_lowers_on_tpu7x(tokens, monkeypatch):
    from jax._src import tpu_custom_call

    monkeypatch.setattr(tpu_custom_call, "ir_version_override", lambda: 16)
    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="tpu7x:2x2x1",
        chip_config_name="megachip",
        num_slices=1,
    )
    p_sh = jax.ShapeDtypeStruct((tokens, 64, 512), jnp.bfloat16)
    w_sh = jax.ShapeDtypeStruct((64, 512, 256), jnp.float8_e4m3fn)
    s_sh = jax.ShapeDtypeStruct((64, 1, 256), jnp.bfloat16)
    lowered = jax.jit(
        lambda p, w, s: fused_project_uv(p, w, s, out_dtype=jnp.bfloat16),
        device=topo.devices[0],
    ).lower(p_sh, w_sh, s_sh)
    compiled = lowered.compile()
    assert compiled.memory_analysis().temp_size_in_bytes == 0


def test_can_use_fused_project_uv_vmem_predicates():
    assert can_use_fused_project_uv_vmem(96, 64, 512, 256)
    assert can_use_fused_project_uv_vmem(128, 64, 512, 256)
    assert can_use_fused_project_uv_vmem(48, 32, 512, 256)
    assert not can_use_fused_project_uv_vmem(256, 64, 512, 256)
    assert not can_use_fused_project_uv_vmem(96, 8, 512, 256)
    assert not can_use_fused_project_uv_vmem(4, 64, 512, 256)
    # Footprint cap: a 128-head group at 128 tokens with f32 output (40 MiB).
    assert not can_use_fused_project_uv_vmem(128, 128, 512, 256, out_itemsize=4)


@pytest.mark.parametrize("tokens", [16, 48, 96, 128])
@pytest.mark.parametrize("scaled", [False, True])
def test_fused_project_uv_vmem_matches_gridded_kernel(tokens, scaled):
    """Three head blocks, so both W_UV buffers are reused; every row equals the
    gridded kernel's tiled reference bit for bit."""
    rng = np.random.default_rng(300 + tokens)
    heads, latent_dim, v_head_dim = 48, 512, 256
    partial = jnp.array(
        rng.standard_normal((tokens, heads, latent_dim)) * 0.5, dtype=jnp.bfloat16
    )
    if scaled:
        w_bits = rng.integers(
            0, 120, size=(heads, latent_dim, v_head_dim), dtype=np.uint8
        )
        w_uv = jnp.array(w_bits).view(jnp.float8_e4m3fn)
        w_scale = jnp.array(
            np.abs(rng.standard_normal((heads, 1, v_head_dim))) * 0.03 + 1e-3,
            dtype=jnp.bfloat16,
        )
    else:
        w_uv = jnp.array(
            rng.standard_normal((heads, latent_dim, v_head_dim)) * 0.1,
            dtype=jnp.bfloat16,
        )
        w_scale = None

    ref_tiled = _reference_project_uv_tiled(partial, w_uv, w_scale, jnp.bfloat16)
    actual = fused_project_uv_vmem(
        partial,
        w_uv,
        w_scale,
        out_dtype=jnp.bfloat16,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    assert actual.shape == (tokens, heads, v_head_dim)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(ref_tiled))
    _assert_close_to_f64_bf16(actual, _reference_project_uv_f64(partial, w_uv, w_scale))
    # Positive control: W_UV blocks swapped between heads is caught.
    swapped = fused_project_uv_vmem(
        partial,
        jnp.roll(w_uv, 16, axis=0),
        w_scale,
        out_dtype=jnp.bfloat16,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    assert not np.array_equal(np.asarray(swapped), np.asarray(ref_tiled))


def _vmem_case(tokens, heads, scaled, seed):
    rng = np.random.default_rng(seed)
    latent_dim, v_head_dim = 512, 256
    partial = jnp.array(
        rng.standard_normal((tokens, heads, latent_dim)) * 0.5, dtype=jnp.bfloat16
    )
    if scaled:
        w_bits = rng.integers(
            0, 120, size=(heads, latent_dim, v_head_dim), dtype=np.uint8
        )
        w_uv = jnp.array(w_bits).view(jnp.float8_e4m3fn)
        w_scale = jnp.array(
            np.abs(rng.standard_normal((heads, 1, v_head_dim))) * 0.03 + 1e-3,
            dtype=jnp.bfloat16,
        )
    else:
        w_uv = jnp.array(
            rng.standard_normal((heads, latent_dim, v_head_dim)) * 0.1,
            dtype=jnp.bfloat16,
        )
        w_scale = None
    return partial, w_uv, w_scale


# (tokens, out dtype, fp8-scaled W_UV): the bf16 decode buckets, the 128-token
# x 64-head f32-output edge `project_uv_heads` admits (the largest footprint,
# 24 MiB on a v7x core), and fp8 W_UV with per-head scales.
_VMEM_LOWERING_CASES = [
    (48, jnp.bfloat16, False),
    (96, jnp.bfloat16, False),
    (128, jnp.bfloat16, False),
    (128, jnp.float32, False),
    (96, jnp.bfloat16, True),
    (128, jnp.float32, True),
]


@pytest.mark.parametrize("tokens, out_dtype, scaled", _VMEM_LOWERING_CASES)
def test_fused_project_uv_vmem_lowers_on_tpu7x(tokens, out_dtype, scaled, monkeypatch):
    from jax._src import tpu_custom_call

    monkeypatch.setattr(tpu_custom_call, "ir_version_override", lambda: 16)
    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="tpu7x:2x2x1",
        chip_config_name="megachip",
        num_slices=1,
    )
    heads = 64
    w_dtype = jnp.float8_e4m3fn if scaled else jnp.bfloat16
    assert can_use_fused_project_uv_vmem(
        tokens,
        heads,
        512,
        256,
        out_itemsize=jnp.dtype(out_dtype).itemsize,
        w_itemsize=jnp.dtype(w_dtype).itemsize,
    )
    p_sh = jax.ShapeDtypeStruct((tokens, heads, 512), jnp.bfloat16)
    w_sh = jax.ShapeDtypeStruct((heads, 512, 256), w_dtype)
    if scaled:
        s_sh = jax.ShapeDtypeStruct((heads, 1, 256), jnp.bfloat16)
        jax.jit(
            lambda p, w, s: fused_project_uv_vmem(p, w, s, out_dtype=out_dtype),
            device=topo.devices[0],
        ).lower(p_sh, w_sh, s_sh).compile()
    else:
        jax.jit(
            lambda p, w: fused_project_uv_vmem(p, w, None, out_dtype=out_dtype),
            device=topo.devices[0],
        ).lower(p_sh, w_sh).compile()


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("out_dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("tokens", [96, 128])
def test_fused_project_uv_vmem_on_tpu(tokens, out_dtype, scaled):
    """Executed on the chip (Mosaic numerics, the W_UV DMA double buffer)
    against the float64 oracle, fp8-scaled and bf16 W_UV, bf16 and f32 out."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("needs a TPU")
    partial, w_uv, w_scale = _vmem_case(tokens, 64, scaled, seed=500 + tokens)
    actual = jax.jit(
        lambda p, w, s: fused_project_uv_vmem(p, w, s, out_dtype=out_dtype)
    )(partial, w_uv, w_scale)
    ref = _reference_project_uv_f64(partial, w_uv, w_scale)
    if out_dtype == jnp.bfloat16:
        _assert_close_to_f64_bf16(actual, ref)
    else:
        np.testing.assert_allclose(
            np.asarray(actual, dtype=np.float64),
            ref,
            rtol=2e-5,
            atol=5e-4 * float(np.abs(ref).max()),
        )
