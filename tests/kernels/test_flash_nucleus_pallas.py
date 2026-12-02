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
"""Unit and TPU tests for the fused Pallas FlashNucleus LM-head + monoid kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.flash_nucleus import (
    DEFAULT_K_LANE,
    LANE_WIDTH,
    flash_nucleus_shard_pallas,
    flash_nucleus_shard_xla,
    flash_nucleus_single_shard_exact,
    is_pallas_supported,
    select_block_sizes,
)
from vllm_torchtpu.kernels.flash_nucleus.kernel import _apply_logit_postprocess


def _exact_support_mask(
    logits: np.ndarray,
    temperatures: np.ndarray,
    top_k: np.ndarray,
    top_p: np.ndarray,
) -> np.ndarray:
    """Reference per-row boolean support mask matching top-k then top-p."""
    rows, vocab = logits.shape
    mask = np.zeros((rows, vocab), dtype=bool)
    for b in range(rows):
        if temperatures[b] <= 1e-5:
            mask[b, int(np.argmax(logits[b]))] = True
            continue
        z = logits[b].astype(np.float64) / float(temperatures[b])
        keep = np.isfinite(z)
        k = int(top_k[b])
        if 0 < k < vocab:
            kth = np.partition(z[keep], -k)[-k]
            keep = keep & (z >= kth)
        p = float(top_p[b])
        if p < 1.0:
            z_k = np.where(keep, z, -np.inf)
            z_k = z_k - np.max(z_k)
            probs = np.exp(z_k)
            probs /= np.sum(probs)
            order = np.argsort(-probs, kind="stable")
            cs = np.cumsum(probs[order])
            cut_idx = min(int(np.searchsorted(cs, p, side="left")), len(order) - 1)
            keep = keep & (probs >= probs[order[cut_idx]] - 1e-6)
        mask[b] = keep
    return mask


def test_pallas_envelope_and_vmem_block_sizes():
    assert is_pallas_supported(256, 512, jnp.bfloat16)
    assert is_pallas_supported(128, 128, jnp.float32)
    assert not is_pallas_supported(256, 512, jnp.bfloat16, has_bias=True)
    assert not is_pallas_supported(256, 512, jnp.int8)
    assert not is_pallas_supported(192, 512, jnp.bfloat16)
    assert not is_pallas_supported(256, 300, jnp.bfloat16)
    assert not is_pallas_supported(4096, 18992, jnp.bfloat16)

    for vmem_mib in (32, 64, 128):
        vmem_bytes = vmem_mib * 1024 * 1024
        for batch in (1, 16, 256, 512, 640):
            b_m, b_v, b_k = select_block_sizes(
                batch, 4096, 32768, weight_itemsize=2, vmem_capacity_bytes=vmem_bytes
            )
            assert b_m >= 8 and b_m % 8 == 0
            assert 32768 % b_v == 0 and b_v % LANE_WIDTH == 0
            assert 4096 % b_k == 0 and b_k % LANE_WIDTH == 0


def test_use_pallas_falls_back_cleanly_on_cpu_and_unaligned_shapes():
    """use_pallas=True must route unsupported shapes and CPU execution cleanly
    to the XLA monoid instead of crashing in Pallas admission or get_tpu_info."""
    rng = np.random.default_rng(13)
    batch, hidden, shard_v, num_pad = 4, 192, 300, 12
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(batch, hidden)), dtype=jnp.float32)
    w = jnp.asarray(rng.normal(0.0, 0.5, size=(shard_v, hidden)), dtype=jnp.float32)
    temps = jnp.array([0.0, 0.8, 1.0, 0.9], dtype=jnp.float32)
    top_k = jnp.array([0, 16, 0, 0], dtype=jnp.int32)
    top_p = jnp.array([1.0, 0.95, 0.9, 1.0], dtype=jnp.float32)
    u = jnp.asarray(
        rng.uniform(0.0, 1.0, size=(batch, DEFAULT_K_LANE * LANE_WIDTH)), jnp.float32
    )
    s0 = jnp.asarray(rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32))
    s1 = jnp.asarray(rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32))

    toks, cert = flash_nucleus_single_shard_exact(
        x,
        w,
        temps,
        top_k,
        top_p,
        u,
        s0,
        s1,
        jnp.int32(num_pad),
        weight_transposed=False,
        use_pallas=True,
        vmem_spill_threshold_bytes=0,
        with_gumbel=True,
    )
    valid_v = shard_v - num_pad
    toks_np = np.asarray(toks)
    assert bool(np.asarray(cert)[0])
    assert np.all((toks_np >= 0) & (toks_np < valid_v))
    ref_logits = np.asarray(x) @ np.asarray(w)[:valid_v].T
    support = _exact_support_mask(
        ref_logits, np.asarray(temps), np.asarray(top_k), np.asarray(top_p)
    )
    for b in range(batch):
        assert support[b, int(toks_np[b])]


@pytest.mark.tpu_test
@pytest.mark.parametrize("weight_transposed", [False, True])
@pytest.mark.parametrize("with_gumbel", [False, True])
def test_pallas_matches_xla_monoid_multitile_rowpad_and_3k_on_tpu(
    weight_transposed, with_gumbel
):
    """Compares all 8 monoid outputs (including cand_vals, cand_ids, and
    gumbel_val) between Pallas and XLA across:
    - multi-tile unpadded + final padded vocab (shard_v=1024, b_v=256, num_pad=37)
    - row padding and multiple row blocks (batch=13, b_m=8 -> pad_m=3, num_m=2)
    - both 2D (b_k=384) and 3-step 3D (b_k=128 -> num_k=3 hitting _za) grids
    - non-zero vstart=2048.
    """
    rng = np.random.default_rng(42)
    batch, hidden, shard_v, num_pad = 13, 384, 1024, 37
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(batch, hidden)), dtype=jnp.bfloat16)
    w_vh = jnp.asarray(rng.normal(0.0, 0.5, size=(shard_v, hidden)), dtype=jnp.bfloat16)
    w = w_vh.T if weight_transposed else w_vh
    inv_t = jnp.full((batch,), 1.0 / 0.8, dtype=jnp.float32)
    vstart = jnp.int32(2048)
    npad = jnp.int32(num_pad)
    s0 = jnp.asarray(rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32))
    s1 = jnp.asarray(rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32))

    z = jax.lax.dot_general(
        x,
        w,
        (((1,), (0,)), ((), ())) if weight_transposed else (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    z = _apply_logit_postprocess(z, out_dtype=jnp.bfloat16, scale=0.9, soft_cap=30.0)
    x_out = flash_nucleus_shard_xla(
        z,
        inv_t,
        vstart,
        npad,
        with_gumbel=with_gumbel,
        seed0=s0 if with_gumbel else None,
        seed1=s1 if with_gumbel else None,
    )

    for b_k in (hidden, 128):
        p_out = flash_nucleus_shard_pallas(
            x,
            w,
            inv_t,
            vstart,
            npad,
            weight_transposed=weight_transposed,
            scale=0.9,
            soft_cap=30.0,
            with_gumbel=with_gumbel,
            seed0=s0 if with_gumbel else None,
            seed1=s1 if with_gumbel else None,
            b_m=8,
            b_v=256,
            b_k=b_k,
        )
        np.testing.assert_allclose(
            np.asarray(p_out[0]), np.asarray(x_out[0]), atol=1e-4
        )
        np.testing.assert_allclose(
            np.asarray(p_out[1]), np.asarray(x_out[1]), rtol=1e-3
        )
        np.testing.assert_allclose(
            np.asarray(p_out[2]), np.asarray(x_out[2]), atol=1e-4
        )
        np.testing.assert_array_equal(np.asarray(p_out[3]), np.asarray(x_out[3]))
        p_cv, x_cv = np.asarray(p_out[4]), np.asarray(x_out[4])
        p_ci, x_ci = np.asarray(p_out[5]), np.asarray(x_out[5])
        np.testing.assert_allclose(p_cv, x_cv, atol=1e-4)
        # Verify exact (val, id) candidate set equality for every candidate above
        # theta (handling benign bf16 slot-tie ordering), and verify every ID's
        # vstart offset, lane membership, and logit value.
        z_scaled = np.asarray(z) * np.asarray(inv_t)[:, None]
        th_np = np.asarray(x_out[2])
        valid_limit = shard_v - num_pad
        for row in range(batch):
            p_cert_pairs = sorted(
                (int(cid), round(float(val), 4))
                for val, cid in zip(p_cv[row], p_ci[row])
                if val > th_np[row] and cid >= 0
            )
            x_cert_pairs = sorted(
                (int(cid), round(float(val), 4))
                for val, cid in zip(x_cv[row], x_ci[row])
                if val > th_np[row] and cid >= 0
            )
            assert p_cert_pairs == x_cert_pairs
            for col in range(p_ci.shape[1]):
                cid = int(p_ci[row, col])
                if cid >= 0:
                    local_id = cid - int(vstart)
                    assert 0 <= local_id < valid_limit
                    assert local_id % LANE_WIDTH == col % LANE_WIDTH
                    np.testing.assert_allclose(
                        p_cv[row, col], z_scaled[row, local_id], atol=1e-4
                    )
        if with_gumbel:
            np.testing.assert_allclose(
                np.asarray(p_out[6]), np.asarray(x_out[6]), atol=1e-4
            )
            np.testing.assert_array_equal(np.asarray(p_out[7]), np.asarray(x_out[7]))


@pytest.mark.tpu_test
@pytest.mark.parametrize("weight_transposed", [False, True])
def test_pallas_exact_sampler_and_unaligned_fallback_on_tpu(weight_transposed):
    """End-to-end single-shard Pallas exact sampler + unaligned shape fallback."""
    rng = np.random.default_rng(77)
    batch, hidden, shard_v, num_pad = 13, 384, 1024, 37
    valid_v = shard_v - num_pad
    x_np = rng.normal(0.0, 0.4, size=(batch, hidden)).astype(np.float32)
    w_np = rng.normal(0.0, 0.4, size=(shard_v, hidden)).astype(np.float32)
    x_np[:, :2] = 0.0
    w_np[:, :2] = -2.0
    # Row 0 (greedy) and row 1 (peaked certified top_p): strong tokens at 12, 260.
    x_np[:2] = 0.0
    x_np[:2, 0] = 1.0
    w_np[12, 0] = 8.0
    w_np[260, 0] = 7.0
    # Row 12: uniform logits force exact micro-batched fallback.
    x_np[12] = 0.0
    w_np[valid_v:, :] = 50.0

    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    w_vh = jnp.asarray(w_np, dtype=jnp.bfloat16)
    w = w_vh.T if weight_transposed else w_vh
    temps = np.full((batch,), 0.8, dtype=np.float32)
    temps[0] = 0.0
    temps[2] = 1.0
    top_k = np.zeros((batch,), dtype=np.int32)
    top_k[3] = 16
    top_p = np.full((batch,), 0.95, dtype=np.float32)
    top_p[0] = 1.0
    top_p[2] = 1.0
    u = rng.uniform(0.0, 1.0, size=(batch, DEFAULT_K_LANE * LANE_WIDTH)).astype(
        np.float32
    )
    s0 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)
    s1 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)

    toks, cert = flash_nucleus_single_shard_exact(
        x,
        w,
        jnp.asarray(temps),
        jnp.asarray(top_k),
        jnp.asarray(top_p),
        jnp.asarray(u),
        jnp.asarray(s0),
        jnp.asarray(s1),
        jnp.int32(num_pad),
        weight_transposed=weight_transposed,
        use_pallas=True,
        vmem_spill_threshold_bytes=0,
        scale=0.9,
        soft_cap=30.0,
        with_gumbel=True,
    )
    toks_np = np.asarray(toks)
    cert_np = np.asarray(cert)
    assert int(toks_np[0]) == 12
    assert bool(cert_np[0]) and bool(cert_np[1]) and bool(cert_np[2])
    assert not bool(cert_np[12])
    assert np.all((toks_np >= 0) & (toks_np < valid_v))

    ref_raw = np.asarray(x, dtype=np.float32) @ np.asarray(w_vh[:valid_v], np.float32).T
    ref_logits = np.asarray(
        _apply_logit_postprocess(
            jnp.asarray(ref_raw), out_dtype=jnp.bfloat16, scale=0.9, soft_cap=30.0
        )
    )
    support = _exact_support_mask(ref_logits, temps, top_k, top_p)
    for b in range(batch):
        assert support[b, int(toks_np[b])], f"row {b} tok {toks_np[b]} outside support"

    # Unaligned shard_vocab=300 with use_pallas=True falls back to XLA on TPU.
    w_unaligned = jnp.asarray(
        rng.normal(0.0, 0.4, size=(300, hidden)), dtype=jnp.bfloat16
    )
    toks_u, cert_u = flash_nucleus_single_shard_exact(
        x[:4],
        w_unaligned.T if weight_transposed else w_unaligned,
        jnp.asarray(temps[:4]),
        jnp.asarray(top_k[:4]),
        jnp.asarray(top_p[:4]),
        jnp.asarray(u[:4]),
        jnp.asarray(s0[:4]),
        jnp.asarray(s1[:4]),
        jnp.int32(0),
        weight_transposed=weight_transposed,
        use_pallas=True,
        vmem_spill_threshold_bytes=0,
        with_gumbel=True,
    )
    assert bool(np.asarray(cert_u)[0])
    assert np.all((np.asarray(toks_u) >= 0) & (np.asarray(toks_u) < 300))
