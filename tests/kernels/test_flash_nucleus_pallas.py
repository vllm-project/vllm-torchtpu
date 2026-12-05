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

from tests.kernels.test_flash_nucleus_kernel import (
    exact_ref_log_probs,
    exact_support_mask,
)
from vllm_torchtpu.kernels.flash_nucleus import (
    DEFAULT_K_LANE,
    LANE_WIDTH,
    flash_nucleus_exact,
    flash_nucleus_shard_pallas,
    flash_nucleus_shard_xla,
    flash_nucleus_single_shard_exact,
    is_pallas_supported,
    select_block_sizes,
)
from vllm_torchtpu.kernels.flash_nucleus import kernel as kernel_mod
from vllm_torchtpu.kernels.flash_nucleus import pallas_kernel as pallas_mod
from vllm_torchtpu.kernels.flash_nucleus.kernel import _apply_logit_postprocess
from vllm_torchtpu.kernels.flash_nucleus.pallas_kernel import (
    _VMEM_BUDGET_FRACTION,
    _est_vmem_bytes,
)


def test_pallas_envelope_and_vmem_block_sizes():
    assert is_pallas_supported(256, 512, jnp.bfloat16)
    assert is_pallas_supported(256, 512, jnp.bfloat16, x_dtype=jnp.bfloat16)
    assert is_pallas_supported(256, 512, jnp.bfloat16, x_dtype=jnp.float32)
    assert is_pallas_supported(256, 512, jnp.float32, x_dtype=jnp.bfloat16)
    assert is_pallas_supported(128, 128, jnp.float32)
    assert is_pallas_supported(128, 128, jnp.float32, x_dtype=jnp.float32)
    assert not is_pallas_supported(256, 512, jnp.float16)
    assert not is_pallas_supported(256, 512, jnp.bfloat16, x_dtype=jnp.float16)
    assert not is_pallas_supported(256, 512, jnp.int8)
    assert not is_pallas_supported(192, 512, jnp.bfloat16)
    assert not is_pallas_supported(256, 300, jnp.bfloat16)
    assert not is_pallas_supported(4096, 18992, jnp.bfloat16)

    # Pin the 64 MiB VMEM tile choice cited for B=512, H=4096, V=32768.
    assert select_block_sizes(
        512, 4096, 32768, weight_itemsize=2, vmem_capacity_bytes=64 * 1024 * 1024
    ) == (512, 1024, 2048)

    # Mixed bf16/fp32 accounts for the single-buffered fp32 cast temporary.
    assert _est_vmem_bytes(64, 512, 512, 4096, weight_itemsize=4, x_itemsize=2) == (
        _est_vmem_bytes(64, 512, 512, 4096, weight_itemsize=4, x_itemsize=4)
    )
    assert _est_vmem_bytes(64, 512, 512, 4096, weight_itemsize=2, x_itemsize=4) > (
        _est_vmem_bytes(64, 512, 512, 4096, weight_itemsize=2, x_itemsize=2)
    )

    bm_by_vmem: dict[tuple[int, int], int] = {}
    for vmem_mib in (32, 64, 128):
        vmem_bytes = vmem_mib * 1024 * 1024
        budget = int(vmem_bytes * _VMEM_BUDGET_FRACTION)
        for x_sz, w_sz in ((2, 2), (2, 4), (4, 2), (4, 4)):
            for batch in (1, 16, 256, 512, 640):
                b_m, b_v, b_k = select_block_sizes(
                    batch,
                    4096,
                    32768,
                    weight_itemsize=w_sz,
                    vmem_capacity_bytes=vmem_bytes,
                    x_itemsize=x_sz,
                )
                assert b_m >= 8 and b_m % 8 == 0
                assert 32768 % b_v == 0 and b_v % LANE_WIDTH == 0
                assert 4096 % b_k == 0 and b_k % LANE_WIDTH == 0
                assert (
                    _est_vmem_bytes(
                        b_m,
                        b_v,
                        b_k,
                        hidden_size=4096,
                        weight_itemsize=w_sz,
                        x_itemsize=x_sz,
                    )
                    <= budget
                )
                if (x_sz, w_sz) == (2, 2):
                    rounded_batch = max(8, ((batch + 7) // 8) * 8)
                    if rounded_batch <= 128:
                        assert b_m == rounded_batch
                    bm_by_vmem[(vmem_mib, batch)] = b_m

    for batch in (512, 640):
        assert bm_by_vmem[(32, batch)] <= bm_by_vmem[(64, batch)]
        assert bm_by_vmem[(64, batch)] <= bm_by_vmem[(128, batch)]


@pytest.mark.parametrize(
    ("hidden", "shard_v", "num_pad", "dtype"),
    [
        # Aligned bf16: is_pallas_supported is True, so only the backend gate
        # keeps CPU runs off the Pallas path.
        (256, 512, 12, jnp.bfloat16),
        # Unaligned fp32: rejected by is_pallas_supported as well.
        (192, 300, 12, jnp.float32),
    ],
)
def test_use_pallas_falls_back_cleanly_on_cpu_and_unaligned_shapes(
    monkeypatch, hidden, shard_v, num_pad, dtype
):
    """use_pallas=True must route both aligned CPU inputs and unsupported shapes
    cleanly to the XLA monoid without calling flash_nucleus_shard_pallas."""
    calls = [0]
    orig_pallas = pallas_mod.flash_nucleus_shard_pallas

    def _spy(*args, **kwargs):
        calls[0] += 1
        return orig_pallas(*args, **kwargs)

    monkeypatch.setattr(pallas_mod, "flash_nucleus_shard_pallas", _spy)
    if jax.default_backend() == "cpu" and dtype == jnp.bfloat16:
        assert is_pallas_supported(hidden, shard_v, dtype, x_dtype=dtype)

    rng = np.random.default_rng(13)
    batch = 4
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(batch, hidden)), dtype=dtype)
    w = jnp.asarray(rng.normal(0.0, 0.5, size=(shard_v, hidden)), dtype=dtype)
    temps = jnp.array([0.0, 0.8, 1.0, 0.9], dtype=jnp.float32)
    top_k = jnp.array([0, 16, 0, 0], dtype=jnp.int32)
    top_p = jnp.array([1.0, 0.95, 0.9, 1.0], dtype=jnp.float32)
    u = jnp.asarray(
        rng.uniform(0.0, 1.0, size=(batch, DEFAULT_K_LANE * LANE_WIDTH)), jnp.float32
    )
    s0 = jnp.asarray(rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32))
    s1 = jnp.asarray(rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32))

    toks, cert, _ = flash_nucleus_single_shard_exact(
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
    if jax.default_backend() != "tpu":
        assert calls[0] == 0
    valid_v = shard_v - num_pad
    toks_np = np.asarray(toks)
    assert bool(np.asarray(cert)[0])
    assert np.all((toks_np >= 0) & (toks_np < valid_v))
    ref_raw = (
        np.asarray(x, dtype=np.float32) @ np.asarray(w, dtype=np.float32)[:valid_v].T
    )
    ref_logits = np.asarray(
        _apply_logit_postprocess(
            jnp.asarray(ref_raw), out_dtype=dtype, scale=1.0, soft_cap=None
        )
    )
    support = exact_support_mask(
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
    """Compares all 9 monoid outputs (including cand_vals, cand_ids,
    gumbel_val, and gumbel_z) between Pallas and XLA across:
    - multi-tile unpadded + final padded vocab (shard_v=1024, b_v=256, num_pad=37)
    - row padding and multiple row blocks (batch=13, b_m=8 -> pad_m=3, num_m=2)
    - distinct per-row inverse temperatures (including greedy inv_t=1.0)
    - both 2D (b_k=384) and 3-step 3D (b_k=128 -> num_k=3 hitting _za) grids
    - non-zero vstart=2048.
    """
    rng = np.random.default_rng(42)
    batch, hidden, shard_v, num_pad = 13, 384, 1024, 37
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(batch, hidden)), dtype=jnp.bfloat16)
    w_vh = jnp.asarray(rng.normal(0.0, 0.5, size=(shard_v, hidden)), dtype=jnp.bfloat16)
    w = w_vh.T if weight_transposed else w_vh
    inv_t_np = (1.0 / rng.uniform(0.5, 1.5, size=(batch,))).astype(np.float32)
    inv_t_np[0] = 1.0  # greedy row
    inv_t = jnp.asarray(inv_t_np, dtype=jnp.float32)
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
            np.testing.assert_allclose(
                np.asarray(p_out[8]), np.asarray(x_out[8]), atol=1e-4
            )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("x_dtype", "w_dtype"),
    [
        (jnp.bfloat16, jnp.bfloat16),
        (jnp.bfloat16, jnp.float32),
        (jnp.float32, jnp.bfloat16),
        (jnp.float32, jnp.float32),
    ],
)
@pytest.mark.parametrize("weight_transposed", [False, True])
def test_pallas_fp32_weights_mixed_dtypes_and_keep_fp32_logits_on_tpu(
    monkeypatch, x_dtype, w_dtype, weight_transposed
):
    """Verifies Pallas fp32 logit retention, fp32 weights, and mixed bf16/fp32
    pairs preserve fp32 precision (Precision.HIGHEST) and exact log_probs on
    both 2D/3D grids and exact fallback rows."""
    calls = [0]
    orig_pallas = pallas_mod.flash_nucleus_shard_pallas

    def _spy(*args, **kwargs):
        calls[0] += 1
        return orig_pallas(*args, **kwargs)

    monkeypatch.setattr(pallas_mod, "flash_nucleus_shard_pallas", _spy)

    rng = np.random.default_rng(55)
    batch, hidden, shard_v, num_pad = 10, 384, 1024, 29
    valid_v = shard_v - num_pad
    x_raw = (
        rng.normal(0.0, 0.4, size=(batch, hidden))
        + rng.uniform(-1e-3, 1e-3, size=(batch, hidden))
    ).astype(np.float32)
    w_raw = (
        rng.normal(0.0, 0.4, size=(shard_v, hidden))
        + rng.uniform(-1e-3, 1e-3, size=(shard_v, hidden))
    ).astype(np.float32)
    w_raw[valid_v:, :] = 50.0

    x = jnp.asarray(x_raw, dtype=x_dtype)
    w_vh = jnp.asarray(w_raw, dtype=w_dtype)
    w = w_vh.T if weight_transposed else w_vh
    temps = np.array(
        [0.0, 0.8, 1.0, 0.9, 1.2, 0.7, 1.0, 0.85, 1.1, 0.9], dtype=np.float32
    )
    # Row 9 uses top_k=600 (> 512 candidates, < valid_v) on non-uniform random
    # logits with fp32 mantissa jitter so exact fallback precision is exercised.
    top_k = np.array([0, 16, 0, 0, 32, 8, 0, 0, 64, 600], dtype=np.int32)
    top_p = np.array(
        [1.0, 0.95, 1.0, 0.9, 0.95, 1.0, 1.0, 0.85, 1.0, 0.95], dtype=np.float32
    )
    u = rng.uniform(0.0, 1.0, size=(batch, DEFAULT_K_LANE * LANE_WIDTH)).astype(
        np.float32
    )
    s0 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)
    s1 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)

    ref_raw = np.asarray(x, np.float64) @ np.asarray(w_vh[:valid_v], np.float64).T
    ref_logits = (30.0 * np.tanh(ref_raw / 30.0)) * 0.9

    # Check both 2D (b_k=hidden) and 3D (b_k=128) direct monoid m_s/l_s/gz_s accuracy.
    inv_t = jnp.where(temps <= 1e-5, jnp.float32(1.0), jnp.float32(1.0) / temps)
    ref_scaled = ref_logits * np.asarray(inv_t, np.float64)[:, None]
    ref_m = np.max(ref_scaled, axis=-1)
    for b_k in (hidden, 128):
        m_p, _, _, _, _, _, _, gi_p, gz_p = orig_pallas(
            x,
            w,
            inv_t,
            jnp.int32(0),
            jnp.int32(num_pad),
            weight_transposed=weight_transposed,
            keep_fp32_logits=True,
            scale=0.9,
            soft_cap=30.0,
            with_gumbel=True,
            seed0=jnp.asarray(s0),
            seed1=jnp.asarray(s1),
            b_m=8,
            b_v=256,
            b_k=b_k,
        )
        np.testing.assert_allclose(np.asarray(m_p), ref_m, atol=1e-4)
        gi_np = np.asarray(gi_p)
        np.testing.assert_allclose(
            np.asarray(gz_p),
            ref_scaled[np.arange(batch), gi_np],
            atol=1e-4,
        )

    toks, cert, lps = flash_nucleus_single_shard_exact(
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
        keep_fp32_logits=True,
        use_pallas=True,
        vmem_spill_threshold_bytes=0,
        scale=0.9,
        soft_cap=30.0,
        with_gumbel=True,
    )
    assert calls[0] == 1
    assert not bool(np.asarray(cert)[9])
    toks_np = np.asarray(toks)
    np.testing.assert_allclose(
        np.asarray(lps),
        exact_ref_log_probs(ref_logits, temps, toks_np),
        atol=1e-4,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("weight_transposed", [False, True])
def test_pallas_exact_sampler_dispatch_threshold_and_fallback_on_tpu(
    monkeypatch, weight_transposed
):
    """End-to-end single-shard Pallas exact sampler proving Pallas dispatch,
    spill-threshold gating (below vs above logit_bytes), and unaligned fallback."""
    calls = [0]
    orig_pallas = pallas_mod.flash_nucleus_shard_pallas

    def _spy(*args, **kwargs):
        calls[0] += 1
        return orig_pallas(*args, **kwargs)

    monkeypatch.setattr(pallas_mod, "flash_nucleus_shard_pallas", _spy)

    rng = np.random.default_rng(77)
    batch, hidden, shard_v, num_pad = 13, 384, 1024, 37
    valid_v = shard_v - num_pad
    logit_bytes = batch * shard_v * 4
    x_np = rng.normal(0.0, 0.4, size=(batch, hidden)).astype(np.float32)
    w_np = rng.normal(0.0, 0.4, size=(shard_v, hidden)).astype(np.float32)
    x_np[:, :2] = 0.0
    w_np[:, :2] = -2.0
    # Row 0 (greedy) and row 1 (peaked certified top_p): strong tokens at 12, 260.
    x_np[:2] = 0.0
    x_np[:2, 0] = 1.0
    w_np[12, 0] = 8.0
    w_np[260, 0] = 7.0
    w_np[valid_v:, :] = 50.0

    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    w_vh = jnp.asarray(w_np, dtype=jnp.bfloat16)
    w = w_vh.T if weight_transposed else w_vh
    temps = np.full((batch,), 0.8, dtype=np.float32)
    temps[0] = 0.0
    temps[2] = 1.0
    top_k = np.zeros((batch,), dtype=np.int32)
    top_k[3] = 16
    # Row 12: top_k=600 (> 512 candidates, < valid_v) forces exact fallback on
    # non-uniform logits.
    top_k[12] = 600
    top_p = np.full((batch,), 0.95, dtype=np.float32)
    top_p[0] = 1.0
    top_p[2] = 1.0
    u = rng.uniform(0.0, 1.0, size=(batch, DEFAULT_K_LANE * LANE_WIDTH)).astype(
        np.float32
    )
    s0 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)
    s1 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)

    # Threshold below logit_bytes -> must dispatch to Pallas.
    toks, cert, lps = flash_nucleus_single_shard_exact(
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
        vmem_spill_threshold_bytes=logit_bytes - 1,
        scale=0.9,
        soft_cap=30.0,
        with_gumbel=True,
    )
    assert calls[0] == 1
    toks_np = np.asarray(toks)
    cert_np = np.asarray(cert)
    assert int(toks_np[0]) == 12
    assert bool(cert_np[0]) and bool(cert_np[1]) and bool(cert_np[2])
    assert not bool(cert_np[12])
    assert np.all((toks_np >= 0) & (toks_np < valid_v))

    ref_raw = np.asarray(x, dtype=np.float64) @ np.asarray(w_vh[:valid_v], np.float64).T
    ref_logits_bf16 = np.asarray(
        _apply_logit_postprocess(
            jnp.asarray(ref_raw, jnp.float32),
            out_dtype=jnp.bfloat16,
            scale=0.9,
            soft_cap=30.0,
        )
    )
    expected_lps = exact_ref_log_probs(ref_logits_bf16, temps, toks_np)
    np.testing.assert_allclose(np.asarray(lps), expected_lps, atol=1e-4)
    support_bf16 = exact_support_mask(ref_logits_bf16, temps, top_k, top_p)
    for b in range(batch):
        assert support_bf16[b, int(toks_np[b])], (
            f"row {b} tok {toks_np[b]} outside support"
        )

    # Threshold above logit_bytes -> stays on XLA without calling Pallas again.
    toks_xla, cert_xla, lps_xla = flash_nucleus_single_shard_exact(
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
        vmem_spill_threshold_bytes=logit_bytes + 1,
        scale=0.9,
        soft_cap=30.0,
        with_gumbel=True,
    )
    assert calls[0] == 1
    assert int(np.asarray(toks_xla)[0]) == 12
    cert_xla_np = np.asarray(cert_xla)
    toks_xla_np = np.asarray(toks_xla)
    assert bool(cert_xla_np[0])
    expected_xla_lps = exact_ref_log_probs(ref_logits_bf16, temps, toks_xla_np)
    np.testing.assert_allclose(np.asarray(lps_xla), expected_xla_lps, atol=1e-4)

    # Unaligned shard_vocab=300 with use_pallas=True falls back to XLA on TPU
    # without calling Pallas and emits a warning_once diagnostic.
    warnings: list[tuple] = []
    monkeypatch.setattr(
        kernel_mod.logger, "warning_once", lambda *args, **kw: warnings.append(args)
    )
    w_unaligned = jnp.asarray(
        rng.normal(0.0, 0.4, size=(300, hidden)), dtype=jnp.bfloat16
    )
    toks_u, cert_u, _ = flash_nucleus_single_shard_exact(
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
    assert calls[0] == 1
    assert len(warnings) == 1
    assert bool(np.asarray(cert_u)[0])
    assert np.all((np.asarray(toks_u) >= 0) & (np.asarray(toks_u) < 300))


@pytest.mark.tpu_test
def test_pallas_bf16_exact_rank_parity_on_fallback_rows_on_tpu():
    """bf16 Pallas and XLA fallback agree on ranks when cert=True, rank_exact=False."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    rng = np.random.default_rng(7)
    batch, shard_v, hidden, num_pad = 8, 1024, 128, 19
    valid_v = shard_v - num_pad
    x_np = rng.normal(0.0, 0.25, size=(batch, hidden)).astype(np.float32)
    w_np = rng.normal(0.0, 0.25, size=(shard_v, hidden)).astype(np.float32)

    # Rows 0..1: 6 lane-0 tokens whose fp32 logits decrease strictly from tid=0
    # (6.015 down to 6.000) so all 6 tie after bf16 soft_cap/scale rounding
    # (forcing m_star == theta_cert, rank=6), whereas folding away bf16 rounding
    # inside lax.cond leaves tid=0 strictly largest and drops its rank to 1.
    x_np[0] = 0.0
    x_np[0, 0] = 1.0
    x_np[0, 1] = 1.0
    x_np[1] = x_np[0]
    for slot in range(6):
        tid = slot * LANE_WIDTH
        w_np[tid, 0] = 6.0
        w_np[tid, 1] = float(5 - slot) * 0.003

    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    w = jnp.asarray(w_np, dtype=jnp.bfloat16)
    temps = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    top_k = np.full((batch,), -1, dtype=np.int32)
    top_p = np.ones((batch,), dtype=np.float32)
    u = rng.uniform(0.05, 0.95, size=(batch, 512)).astype(np.float32)
    s0 = np.arange(100, 100 + batch, dtype=np.uint32)
    s1 = np.arange(200, 200 + batch, dtype=np.uint32)

    def _run(need_rank_arr):
        return flash_nucleus_exact(
            x,
            w,
            jnp.asarray(temps),
            jnp.asarray(top_k),
            jnp.asarray(top_p),
            jnp.asarray(u),
            jnp.asarray(s0),
            jnp.asarray(s1),
            jnp.int32(0),
            jnp.int32(num_pad),
            weight_transposed=False,
            use_pallas=True,
            vmem_spill_threshold_bytes=0,
            scale=0.9,
            soft_cap=30.0,
            with_gumbel=True,
            need_rank=need_rank_arr,
        )

    jitted = jax.jit(_run)
    toks_no_r, cert_no_r, lps_no_r, _ = jitted(jnp.zeros((batch,), dtype=jnp.bool_))
    toks, cert, lps, ranks = jitted(jnp.ones((batch,), dtype=jnp.bool_))

    toks_np = np.asarray(toks)
    cert_np = np.asarray(cert)
    lps_np = np.asarray(lps)
    ranks_np = np.asarray(ranks)
    assert bool(cert_np.all())
    assert np.array_equal(toks_np, np.asarray(toks_no_r))
    np.testing.assert_allclose(lps_np, np.asarray(lps_no_r), atol=0.0, rtol=0.0)

    # Build exact bf16-rounded reference matching _apply_logit_postprocess.
    raw = np.asarray(
        jax.lax.dot_general(
            x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
    )
    ref_bf16 = np.array(
        _apply_logit_postprocess(
            jnp.asarray(raw, jnp.float32),
            out_dtype=jnp.bfloat16,
            scale=0.9,
            soft_cap=30.0,
        ),
        copy=True,
    )
    ref_bf16[:, valid_v:] = -np.inf
    expected_lps = exact_ref_log_probs(ref_bf16, temps, toks_np)
    np.testing.assert_allclose(lps_np, expected_lps, atol=1e-4)

    expected_ranks = np.array(
        [
            int(np.sum(ref_bf16[b] >= ref_bf16[b, int(toks_np[b])]))
            for b in range(batch)
        ],
        dtype=np.int32,
    )
    ref_fp32 = np.array((30.0 * np.tanh(raw / 30.0)) * 0.9, copy=True)
    ref_fp32[:, valid_v:] = -np.inf
    assert int(np.sum(ref_fp32[0] >= ref_fp32[0, int(toks_np[0])])) == 1
    assert expected_ranks[0] >= 6
    assert np.array_equal(ranks_np, expected_ranks)
    # Confirm at least one pure-temp row drew a low-ranked tail token.
    assert int(np.max(ranks_np[2:])) > 512
