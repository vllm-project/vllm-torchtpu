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
"""The dual expert layout (TPU_MOE_DUAL_LAYOUT_MAX_TOKENS,
layers/adapter/dense_fp4_dual.py): the TP slicing through a simulated
all-to-all, fused_moe_func's routing to the dense fp4 kernel on the copy, and
the op variants (jax_op smoke)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.layers.core import fused_moe_gmm as fmg  # noqa: E402

R, E, H, I = 4, 2, 256, 512  # ranks, experts per rank, hidden, intermediate


def _fp4(rng, *shape):
    vals = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.5, -1, -2, -6], np.float32)
    return jnp.asarray(rng.choice(vals, shape), jnp.float4_e2m1fn)


def _rank_weights(rng):
    """One EP rank's experts: [E, H, 2I] [gate | up], [E, I, H], scales."""
    return (
        _fp4(rng, E, H, 2 * I),
        _fp4(rng, E, I, H),
        jnp.asarray(rng.random((E, H // 128, 1, 2 * I)), jnp.float32),
        jnp.asarray(rng.random((E, I // 128, 1, H)), jnp.float32),
    )


def test_fp4_words_roundtrip():
    rng = np.random.default_rng(0)
    w = _fp4(rng, 3, 64)
    back = fmg._words_to_fp4(fmg._fp4_to_words(w))
    assert back.dtype == w.dtype and back.shape == w.shape
    np.testing.assert_array_equal(
        np.asarray(back.astype(jnp.float32)), np.asarray(w.astype(jnp.float32))
    )


def test_tp_slices_through_all_to_all():
    """Rank q's copy holds slice q of every expert, in global expert order."""
    rng = np.random.default_rng(1)
    ranks = [_rank_weights(rng) for _ in range(R)]
    sends = [fmg.tp_slice_sends(*w, num_ranks=R) for w in ranks]
    i_r = I // R
    for q in range(R):
        # all_to_all_single: block q of each source's send, source-major.
        recv = [
            jnp.concatenate([sends[src][t][q * E : (q + 1) * E] for src in range(R)])
            for t in range(4)
        ]
        tp = fmg.tp_slices_from_received(*recv)
        assert tp.w1.shape == (R * E, H, 2 * i_r)
        assert tp.w2.shape == (R * E, i_r, H)
        assert tp.s1.shape == (R * E, H // 128, 1, 2 * i_r)
        assert tp.s2.shape == (R * E, i_r // 128, 1, H)
        cols = slice(q * i_r, (q + 1) * i_r)
        for g in range(R * E):
            w1, w2, s1, s2 = (v[g % E] for v in ranks[g // E])
            f32 = lambda v: np.asarray(v.astype(jnp.float32))  # noqa: E731
            want_w1 = np.concatenate([f32(w1)[:, cols], f32(w1)[:, I:][:, cols]], -1)
            np.testing.assert_array_equal(f32(tp.w1[g]), want_w1)
            np.testing.assert_array_equal(f32(tp.w2[g]), f32(w2)[cols])
            want_s1 = np.concatenate(
                [f32(s1)[..., cols], f32(s1)[..., I:][..., cols]], -1
            )
            np.testing.assert_array_equal(f32(tp.s1[g]), want_s1)
            blk = slice(q * i_r // 128, (q + 1) * i_r // 128)
            np.testing.assert_array_equal(f32(tp.s2[g]), f32(s2)[blk])


@pytest.mark.parametrize("tokens,want_dual", [(8, True), (64, False)])
def test_fused_moe_func_takes_dual_up_to_cap(monkeypatch, tokens, want_dual):
    monkeypatch.setattr(fmg, "_DUAL_LAYOUT_MAX_TOKENS", 32)
    calls = []

    def fake_dense(hidden, w1, w2, s1, s2, weights, ids, **kw):
        calls.append((w1.shape, ids))
        return hidden * 2

    monkeypatch.setattr(fmg, "dense_expert_moe_fp4", fake_dense)
    monkeypatch.setattr(fmg, "can_use_dense_expert_fp4", lambda *a, **k: True)
    rng = np.random.default_rng(2)
    tp = fmg.TpSlicedExperts(*_rank_weights(rng))
    hidden = jnp.ones((tokens, H), jnp.bfloat16)
    ids = jnp.zeros((tokens, 2), jnp.int32)
    weights = jnp.ones((tokens, 2), jnp.bfloat16)
    w1, w2, s1, s2 = _rank_weights(rng)
    monkeypatch.setattr(fmg, "_DENSE_FP4_MAX_TOKENS", 0)
    monkeypatch.setattr(fmg, "_DENSE_FP4_SPARSE_MAX_TOKENS", 0)
    try:
        out = fmg.fused_moe_func(
            hidden, w1, w2, s1, s2, None, None, weights, ids,
            jnp.array(0, jnp.int32), topk=2, activation="silu", use_ep=True,
            use_sparse_core=False, tp_experts=tp,
        )  # fmt: skip
    except Exception:  # noqa: BLE001 - above the cap: the EP path (no TPU here)
        out = None
    assert bool(calls) == want_dual
    if want_dual:
        assert calls[0][0] == tp.w1.shape  # the copy, not the EP weights
        np.testing.assert_array_equal(np.asarray(out, np.float32), 2.0)


def test_dual_op_variants_construct():
    """jax_op smoke: the dual custom op and the arming exchange's ops."""
    pytest.importorskip("torch_tpu")
    from vllm_torchtpu.layers.adapter import dense_fp4_dual
    from vllm_torchtpu.layers.adapter import fused_moe as adapter

    plain = adapter._get_fused_moe_custom_op(topk=4, activation="silu", use_ep=True)
    dual = adapter._get_fused_moe_custom_op(
        topk=4, activation="silu", use_ep=True, with_dual=True
    )
    assert plain is not dual
    assert plain is adapter._get_fused_moe_custom_op(
        topk=4, activation="silu", use_ep=True
    )
    sends, received = dense_fp4_dual._ops(8)
    assert "moe_dual_layout_sends_r8" in str(sends)
    assert "moe_dual_layout_received" in str(received)
