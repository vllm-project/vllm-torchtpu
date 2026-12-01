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
"""Unit tests for the FlashNucleus JAX/Pallas sampling kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.flash_nucleus import (
    DEFAULT_K_LANE,
    LANE_WIDTH,
    flash_nucleus_sample_from_monoid,
    flash_nucleus_shard_pallas,
    flash_nucleus_shard_xla,
    flash_nucleus_single_shard_exact,
    flash_nucleus_tp_shard_exact,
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
            cut_idx = int(np.searchsorted(cs, p, side="left"))
            cut_idx = min(cut_idx, len(order) - 1)
            p_cut = probs[order[cut_idx]]
            keep = keep & (probs >= p_cut - 1e-6)
        mask[b] = keep
    return mask


def test_pallas_envelope_and_vmem_block_sizes():
    assert is_pallas_supported(256, 512, jnp.bfloat16)
    assert is_pallas_supported(128, 128, jnp.float32)
    assert not is_pallas_supported(256, 512, jnp.bfloat16, has_bias=True)
    assert not is_pallas_supported(256, 512, jnp.int8)
    assert not is_pallas_supported(192, 512, jnp.bfloat16)
    assert not is_pallas_supported(256, 300, jnp.bfloat16)

    for vmem_mib in (32, 64):
        vmem_bytes = vmem_mib * 1024 * 1024
        for batch in (1, 16, 256, 640):
            b_m, b_v, b_k = select_block_sizes(
                batch, 4096, 32768, weight_itemsize=2, vmem_capacity_bytes=vmem_bytes
            )
            assert b_m >= 8 and b_m % 8 == 0
            assert 32768 % b_v == 0 and b_v % LANE_WIDTH == 0
            assert 4096 % b_k == 0 and b_k % LANE_WIDTH == 0


def test_apply_logit_postprocess_matches_vllm_bf16_order():
    raw = jnp.array([-40.0, -3.5, 0.0, 2.25, 45.0], dtype=jnp.float32)
    got = _apply_logit_postprocess(
        raw, out_dtype=jnp.bfloat16, scale=0.75, soft_cap=30.0
    )
    ref = (
        (
            jnp.float32(30.0)
            * jnp.tanh(raw.astype(jnp.bfloat16).astype(jnp.float32) / jnp.float32(30.0))
        ).astype(jnp.bfloat16)
        * jnp.bfloat16(0.75)
    ).astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


def test_certification_theorem_peaked_uniform_and_lane_overflow():
    rng = np.random.default_rng(7)
    vocab = 2048
    logits = rng.normal(-6.0, 1.0, size=(3, vocab)).astype(np.float32)
    # Row 0: peaked -> certifies top_p=0.95.
    logits[0, [5, 130, 517, 1029]] = [10.0, 9.0, 8.0, 7.0]
    # Row 1: uniform across 2048 tokens -> cannot certify top_p=0.95 with 512 cands.
    logits[1, :] = 1.0
    # Row 2: 6 top tokens on lane 7 (> DEFAULT_K_LANE=4) -> top_k=6 uncertified.
    for i in range(6):
        logits[2, 7 + i * LANE_WIDTH] = 12.0 - 0.1 * i

    temps = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)
    top_k = jnp.array([0, 0, 6], dtype=jnp.int32)
    top_p = jnp.array([0.95, 0.95, 1.0], dtype=jnp.float32)
    monoid = flash_nucleus_shard_xla(
        jnp.asarray(logits),
        jnp.ones((3,), dtype=jnp.float32),
        jnp.int32(0),
        jnp.int32(0),
        k_lane=DEFAULT_K_LANE,
    )
    m_s, l_s, th_s, gid_s, cv_s, ci_s, _, gi_s = monoid
    u = jnp.asarray(
        rng.uniform(0.0, 1.0, size=(3, DEFAULT_K_LANE * LANE_WIDTH)), jnp.float32
    )
    toks, cert = flash_nucleus_sample_from_monoid(
        m_s, l_s, th_s, gid_s, cv_s, ci_s, gi_s, temps, top_k, top_p, u
    )
    assert list(np.asarray(cert)) == [True, False, False]
    assert int(toks[0]) in {5, 130, 517, 1029}


def test_topp_near_one_never_falsely_certifies_or_collapses():
    vocab = 1024
    logits = np.zeros((1, vocab), dtype=np.float32)
    logits[0, :64] = 4.0
    monoid = flash_nucleus_shard_xla(
        jnp.asarray(logits),
        jnp.ones((1,), dtype=jnp.float32),
        jnp.int32(0),
        jnp.int32(0),
    )
    m_s, l_s, th_s, gid_s, cv_s, ci_s, _, gi_s = monoid
    u = jnp.full((1, DEFAULT_K_LANE * LANE_WIDTH), 0.5, dtype=jnp.float32)
    _, cert = flash_nucleus_sample_from_monoid(
        m_s,
        l_s,
        th_s,
        gid_s,
        cv_s,
        ci_s,
        gi_s,
        jnp.array([1.0], dtype=jnp.float32),
        jnp.array([0], dtype=jnp.int32),
        jnp.array([0.9999], dtype=jnp.float32),
        u,
    )
    assert not bool(cert[0])


@pytest.mark.parametrize("weight_transposed", [False, True])
@pytest.mark.parametrize("with_gumbel", [False, True])
def test_single_shard_exact_modes_ties_padding_and_fallback(
    weight_transposed, with_gumbel
):
    rng = np.random.default_rng(19)
    batch, hidden, valid_v, shard_v = 10, 32, 700, 768
    num_pad = shard_v - valid_v
    x_np = rng.normal(0.0, 0.5, size=(batch, hidden)).astype(np.float32)
    w_np = rng.normal(0.0, 0.5, size=(shard_v, hidden)).astype(np.float32)
    # Force an exact argmax tie on row 0 between IDs 11 and 300 -> lowest ID 11 wins.
    x_np[0] = 0.0
    x_np[0, 0] = 1.0
    w_np[:, 0] = -2.0
    w_np[11, 0] = 6.0
    w_np[300, 0] = 6.0
    # Make trailing padded columns huge to confirm masking on fast & fallback paths.
    w_np[valid_v:, :] = 50.0
    # Force row 9 uniform to trigger exact micro-batched fallback on chunk 1.
    x_np[9] = 0.0

    temps = np.array([0.0, 1.0, 0.8, 1.2, 0.9, 1.0, 0.7, 1.1, 1.0, 1.0], np.float32)
    top_k = np.array([0, 0, 16, 0, 64, 0, 8, 0, 0, 0], np.int32)
    top_p = np.array([1.0, 0.9, 0.95, 1.0, 0.85, 0.95, 1.0, 1.0, 0.5, 0.95], np.float32)

    w_arg = w_np.T if weight_transposed else w_np
    u = rng.uniform(0.0, 1.0, size=(batch, DEFAULT_K_LANE * LANE_WIDTH)).astype(
        np.float32
    )
    s0 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)
    s1 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)

    toks, cert = flash_nucleus_single_shard_exact(
        jnp.asarray(x_np),
        jnp.asarray(w_arg),
        jnp.asarray(temps),
        jnp.asarray(top_k),
        jnp.asarray(top_p),
        jnp.asarray(u),
        jnp.asarray(s0),
        jnp.asarray(s1),
        jnp.int32(num_pad),
        weight_transposed=weight_transposed,
        use_pallas=False,
        scale=0.9,
        soft_cap=30.0,
        with_gumbel=with_gumbel,
    )
    toks_np = np.asarray(toks)
    cert_np = np.asarray(cert)
    assert int(toks_np[0]) == 11
    assert bool(cert_np[0])
    assert bool(cert_np[3]) is with_gumbel  # pure_temp certifies iff with_gumbel
    assert not bool(cert_np[9])  # uniform row triggers exact fallback
    assert np.all((toks_np >= 0) & (toks_np < valid_v))

    ref_logits = (30.0 * np.tanh((x_np @ w_np[:valid_v].T) / 30.0)) * 0.9
    support = _exact_support_mask(ref_logits, temps, top_k, top_p)
    for b in range(batch):
        assert support[b, int(toks_np[b])], (
            f"row {b} token {toks_np[b]} outside support"
        )


def test_tp_shard_exact_sentencepiece_skew_and_all_padded_shard():
    tp_size = 2 if jax.device_count() >= 2 else 1
    devices = np.array(jax.devices()[:tp_size])
    mesh = Mesh(devices, ("tp",))

    rng = np.random.default_rng(31)
    batch, hidden, shard_v = 4, 32, 256
    # All valid tokens live on shard 0 when tp_size == 2 (shard 1 is all-padded).
    x_np = rng.normal(0.0, 0.5, size=(batch, hidden)).astype(np.float32)
    w_full = rng.normal(0.0, 0.5, size=(tp_size * shard_v, hidden)).astype(np.float32)
    w_full[0:64, :] += 2.0  # SentencePiece shard-0 concentration
    vstarts = np.arange(tp_size, dtype=np.int32) * shard_v
    num_pads = np.array([0] + [shard_v] * (tp_size - 1), dtype=np.int32)

    k_send = 128
    temps = np.array([0.0, 1.0, 0.8, 1.0], dtype=np.float32)
    top_k = np.array([0, 64, 0, 0], dtype=np.int32)
    top_p = np.array([1.0, 0.95, 0.9, 1.0], dtype=np.float32)
    u = rng.uniform(0.0, 1.0, size=(batch, tp_size * k_send)).astype(np.float32)
    s0 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)
    s1 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)

    def _per_shard(x, w, t, tk, tp, uc, seed0, seed1, vs, npad):
        return flash_nucleus_tp_shard_exact(
            x,
            w,
            t,
            tk,
            tp,
            uc,
            seed0,
            seed1,
            vs[0],
            npad[0],
            tp_axis_name="tp",
            tp_size=tp_size,
            k_send=k_send,
            weight_transposed=False,
            use_pallas=False,
            vmem_spill_threshold_bytes=0,
            with_gumbel=True,
        )

    mapped = jax.shard_map(
        _per_shard,
        mesh=mesh,
        in_specs=(
            P(),
            P("tp", None),
            P(),
            P(),
            P(),
            P(),
            P(),
            P(),
            P("tp"),
            P("tp"),
        ),
        out_specs=(P(), P()),
        check_vma=False,
    )
    toks, cert = mapped(
        jnp.asarray(x_np),
        jnp.asarray(w_full),
        jnp.asarray(temps),
        jnp.asarray(top_k),
        jnp.asarray(top_p),
        jnp.asarray(u),
        jnp.asarray(s0),
        jnp.asarray(s1),
        jnp.asarray(vstarts),
        jnp.asarray(num_pads),
    )
    toks_np = np.asarray(toks)
    assert np.all((toks_np >= 0) & (toks_np < shard_v))
    assert bool(np.asarray(cert)[0]) and bool(np.asarray(cert)[1])


@pytest.mark.tpu_test
@pytest.mark.parametrize("weight_transposed", [False, True])
@pytest.mark.parametrize("with_gumbel", [False, True])
def test_pallas_matches_xla_monoid_and_exact_sampling_on_tpu(
    weight_transposed, with_gumbel
):
    rng = np.random.default_rng(42)
    batch, hidden, shard_v, num_pad = 16, 256, 1024, 37
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(batch, hidden)), dtype=jnp.bfloat16)
    w_vh = jnp.asarray(rng.normal(0.0, 0.5, size=(shard_v, hidden)), dtype=jnp.bfloat16)
    w = w_vh.T if weight_transposed else w_vh
    inv_t = jnp.full((batch,), 1.0 / 0.8, dtype=jnp.float32)
    vstart = jnp.int32(2048)
    npad = jnp.int32(num_pad)
    s0 = jnp.asarray(rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32))
    s1 = jnp.asarray(rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32))

    # Exercise both 2D (b_k == hidden) and 3D (b_k < hidden) Pallas grids.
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
            b_k=b_k,
        )
        z = jax.lax.dot_general(
            x,
            w,
            (((1,), (0,)), ((), ())) if weight_transposed else (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        z = _apply_logit_postprocess(
            z, out_dtype=jnp.bfloat16, scale=0.9, soft_cap=30.0
        )
        x_out = flash_nucleus_shard_xla(
            z,
            inv_t,
            vstart,
            npad,
            with_gumbel=with_gumbel,
            seed0=s0 if with_gumbel else None,
            seed1=s1 if with_gumbel else None,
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
        if with_gumbel:
            np.testing.assert_array_equal(np.asarray(p_out[7]), np.asarray(x_out[7]))

    # End-to-end single-shard Pallas exact sampler + lax.cond fallback on TPU.
    temps = jnp.full((batch,), 0.8, dtype=jnp.float32).at[0].set(0.0)
    top_k = jnp.zeros((batch,), dtype=jnp.int32)
    top_p = jnp.full((batch,), 0.95, dtype=jnp.float32)
    u = jnp.full((batch, DEFAULT_K_LANE * LANE_WIDTH), 0.5, dtype=jnp.float32)
    toks, cert = flash_nucleus_single_shard_exact(
        x,
        w,
        temps,
        top_k,
        top_p,
        u,
        s0,
        s1,
        npad,
        weight_transposed=weight_transposed,
        use_pallas=True,
        vmem_spill_threshold_bytes=0,
        scale=0.9,
        soft_cap=30.0,
        with_gumbel=with_gumbel,
    )
    toks_np = np.asarray(toks)
    assert np.all((toks_np >= 0) & (toks_np < shard_v - num_pad))
    assert bool(np.asarray(cert)[0])
