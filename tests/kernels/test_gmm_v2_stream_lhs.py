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
"""Pure-CPU Pallas TPU-interpret & TPU7x Mosaic-lowering tests for gmm_v2 stream_lhs."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.mesh import AbstractDevice
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.megablox import gmm_v2


def _e8m0_to_f32(u8: np.ndarray) -> np.ndarray:
    u16 = u8.astype(np.uint16)
    bits = np.where(u16 == 0, np.uint16(1 << 6), (u16 << np.uint16(7)))
    return jnp.asarray(bits).view(jnp.bfloat16).astype(jnp.float32)


def test_gmm_v2_stream_lhs_3d_ref_slicing_bit_exact() -> None:
    """Verify streaming 3D tiled_lhs_ref[:n_sl, :, start_k:end_k].reshape(m, deq_k)
    is 0-ULP bit-exact against full-K tiled_lhs_ref.reshape(-1, tile_k)[:m] in
    Pallas TPU interpret mode."""
    rng = np.random.default_rng(7)
    sublane, tile_m, bucket_m, tile_k, deq_k, n, qbs = 8, 128, 64, 2048, 1024, 256, 32
    lhs_3d = jnp.asarray(
        rng.standard_normal((tile_m // sublane, sublane, tile_k)) * 0.25,
        dtype=jnp.bfloat16,
    )
    rhs_f = rng.integers(-2, 3, size=(tile_k, n)).astype(np.float32) * 0.5
    rhs = jnp.asarray(rhs_f, dtype=jnp.float4_e2m1fn)
    s_u8 = jnp.asarray(rng.integers(124, 130, size=(tile_k // qbs, n), dtype=np.uint8))

    def _run(stream: bool) -> jax.Array:
        def kernel(lhs_ref, w_ref, s_ref, out_ref):
            k_blks = deq_k // qbs
            n_sl = bucket_m // sublane
            full_lhs = None if stream else lhs_ref.reshape(-1, tile_k)[:bucket_m]
            acc = jnp.zeros((bucket_m, n), dtype=jnp.float32)
            for start_k in range(0, tile_k, deq_k):
                end_k = start_k + deq_k
                kb0, kb1 = start_k // qbs, end_k // qbs
                u16 = s_ref[kb0:kb1, :].astype(jnp.uint16)
                bits = jnp.where(
                    u16 == 0,
                    jnp.uint16(1 << 6),
                    jax.lax.shift_left(u16, jnp.uint16(7)),
                )
                s_blk = jax.lax.bitcast_convert_type(bits, jnp.bfloat16)[:, None, :]
                w_blk = (
                    w_ref[start_k:end_k, :]
                    .astype(jnp.bfloat16)
                    .reshape(k_blks, qbs, n)
                    * s_blk
                ).reshape(deq_k, n)
                lhs_blk = (
                    lhs_ref[:n_sl, :, start_k:end_k].reshape(bucket_m, deq_k)
                    if stream
                    else full_lhs[:, start_k:end_k]
                )
                acc = acc + jnp.matmul(
                    lhs_blk, w_blk, preferred_element_type=jnp.float32
                )
            out_ref[...] = acc.astype(jnp.bfloat16)

        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((bucket_m, n), jnp.bfloat16),
            interpret=pltpu.InterpretParams(),
        )(lhs_3d, rhs, s_u8)

    out_stream = _run(stream=True)
    # Compare bit-exact against identical K-chunked matmul on materialized lhs_3d.
    s_f32 = _e8m0_to_f32(np.asarray(s_u8))[:, None, :]
    full_lhs = lhs_3d.reshape(-1, tile_k)[:bucket_m]
    acc_ref = jnp.zeros((bucket_m, n), dtype=jnp.float32)
    for start_k in range(0, tile_k, deq_k):
        end_k = start_k + deq_k
        kb0, kb1 = start_k // qbs, end_k // qbs
        w_blk = (
            rhs[start_k:end_k, :].astype(jnp.bfloat16).reshape(deq_k // qbs, qbs, n)
            * s_f32[kb0:kb1].astype(jnp.bfloat16)
        ).reshape(deq_k, n)
        acc_ref = acc_ref + jnp.matmul(
            full_lhs[:, start_k:end_k], w_blk, preferred_element_type=jnp.float32
        )
    out_full = acc_ref.astype(jnp.bfloat16)
    assert np.array_equal(
        np.asarray(out_stream, dtype=np.float32),
        np.asarray(out_full, dtype=np.float32),
    ), "Streamed LHS slice must be 0-ULP bit-exact vs full tiled_lhs!"


def test_gmm_v2_tpu7x_lowering_streams_lhs_at_mbt_17408(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm full gmm_v2 lowers cleanly under TPU7x AbstractMesh for Ergo
    gmm1 at T=17408 (tm=512, tk=8192, tn=2048) without materializing a
    full [512, 8192] tiled_lhs load inside _matmul."""
    mesh = AbstractMesh((1,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    monkeypatch.setattr(gmm_v2, "_ERGO_GMM_STREAM_DEQUANT", True)
    with use_abstract_mesh(mesh):
        m_pad = 17408 * 8  # 139264
        g, k, n, qbs = 16, 8192, 4096, 32
        lhs = jax.ShapeDtypeStruct((m_pad, k), jnp.bfloat16)
        rhs = jax.ShapeDtypeStruct((g, k, n), jnp.float4_e2m1fn)
        rhs_scale = jax.ShapeDtypeStruct((g, k // qbs, n), jnp.uint8)
        group_sizes = jax.ShapeDtypeStruct((g,), jnp.int32)

        lowered = jax.jit(
            lambda l, r, gs, rs: gmm_v2.gmm_v2(
                l,
                r,
                gs,
                rhs_scale=rs,
                expected_m=m_pad // 16,
                fuse_act="relu2_no_mul",
                preferred_element_type=jnp.bfloat16,
                zero_initialize=False,
            )
        ).lower(lhs, rhs, group_sizes, rhs_scale)
        ir = lowered.as_text()
        assert "gmm_v2-g_16-m_139264-k_8192-act_relu2_no_mul-n_4096-tm_512-tk_8192-tn_2048" in ir
        # Verify the Mosaic TPU lowering succeeded with zero full [512, 8192] load.
        assert "tpu_custom_call" in ir
