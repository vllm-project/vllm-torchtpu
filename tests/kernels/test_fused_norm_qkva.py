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
"""TPU_FUSED_NORM_QKVA: the fused MLA decode prologue vs today's three ops.

Today: XLA add + RMSNorm, ``xla_quantized_matmul`` on the fp8 ``[6144, 2624]``
weight, the split and the q_a / kv_a ``rms_norm``s. y and the new residual
must be bit for bit; q_c, kv_c and k_pe within 2 bf16 ulps (the kernel's bf16 x
fp8 dot accumulates in f32 per 1024-row slab, XLA's fp8 dot in its own order);
the q_c fp8 output bit for bit ``quantize_tensor`` of the kernel's own q_c.
A planted fault (kv_a eps 1e-2 in the reference) must be caught.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import fused_norm_qkva as K
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

H, Q, KV, ROPE = 6144, 2048, 512, 64
EPS, Q_EPS, KV_EPS = 1e-5, 1e-6, 1e-6


def _inputs(rows, seed=0):
    rng = np.random.default_rng(seed + rows)
    x = (rng.standard_normal((rows, H), dtype=np.float32) * 0.5).astype(jnp.bfloat16)
    r = (rng.standard_normal((rows, H), dtype=np.float32) * 2.0).astype(jnp.bfloat16)
    x[-1] = 0  # a padded row: amax 0 -> scale 1
    r[-1] = 0
    ln_w = (1 + 0.1 * rng.standard_normal(H, dtype=np.float32)).astype(jnp.bfloat16)
    w_q = (rng.standard_normal((H, Q + KV + ROPE), dtype=np.float32) * 0.3).astype(
        jnp.float8_e4m3fn
    )
    w_s = rng.uniform(0.002, 0.02, Q + KV + ROPE).astype(np.float32)
    qa_w = (1 + 0.1 * rng.standard_normal(Q, dtype=np.float32)).astype(jnp.bfloat16)
    kva_w = (1 + 0.1 * rng.standard_normal(KV, dtype=np.float32)).astype(jnp.bfloat16)
    return tuple(jnp.asarray(a) for a in (x, r, ln_w, w_q, w_s, qa_w, kva_w))


def _bits(a):
    return np.asarray(a).tobytes()


def _max_ulps(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    mag = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-30)
    return float(np.max(np.abs(a - b) / np.exp2(np.floor(np.log2(mag)) - 7)))


@pytest.mark.parametrize("rows", [4, 8, 16, 32, 48, 64])
def test_matches_today(rows):
    on_tpu = jax.devices()[0].platform == "tpu"
    args = _inputs(rows)
    emit_q8 = rows > 16
    got = K.fused_norm_qkva(
        *args,
        eps=EPS,
        q_eps=Q_EPS,
        kv_eps=KV_EPS,
        q_rank=Q,
        kv_rank=KV,
        emit_q8=emit_q8,
        hbm_pin=on_tpu,
        interpret=not on_tpu,
    )
    want = K.reference(*args, eps=EPS, q_eps=Q_EPS, kv_eps=KV_EPS, q_rank=Q, kv_rank=KV)
    assert _bits(got[0]) == _bits(want[0])  # y
    assert _bits(got[1]) == _bits(want[1])  # new residual
    for g, w in zip(got[2:5], want[2:5]):
        assert _max_ulps(g, w) <= 2.0
    if emit_q8:
        q8, qs = quantize_tensor(got[2], jnp.float8_e4m3fn)
        assert _bits(got[5]) == _bits(q8)
        assert _bits(got[6]) == _bits(qs)
    bad = K.reference(*args, eps=EPS, q_eps=Q_EPS, kv_eps=1e-2, q_rank=Q, kv_rank=KV)
    assert _bits(got[3]) != _bits(bad[3])


@pytest.mark.parametrize("rows", [16, 48, 64])
@pytest.mark.parametrize("emit_q8", [False, True])
@pytest.mark.parametrize(
    "on_tpu",
    [
        pytest.param(False, id="interpret"),
        pytest.param(True, marks=pytest.mark.tpu_test, id="tpu"),
    ],
)
def test_emit_y_false_matches_emit_y_true_bit_for_bit(rows, emit_q8, on_tpu):
    """Skipping the dead y output must preserve every remaining output bit-for-bit."""
    if on_tpu and jax.devices()[0].platform != "tpu":
        pytest.skip("TPU hardware required for Mosaic compilation")
    args = _inputs(rows, seed=7)
    with_y = K.fused_norm_qkva(
        *args,
        eps=EPS,
        q_eps=Q_EPS,
        kv_eps=KV_EPS,
        q_rank=Q,
        kv_rank=KV,
        emit_q8=emit_q8,
        emit_y=True,
        hbm_pin=on_tpu,
        interpret=not on_tpu,
    )
    no_y = K.fused_norm_qkva(
        *args,
        eps=EPS,
        q_eps=Q_EPS,
        kv_eps=KV_EPS,
        q_rank=Q,
        kv_rank=KV,
        emit_q8=emit_q8,
        emit_y=False,
        hbm_pin=on_tpu,
        interpret=not on_tpu,
    )
    expected_len = 6 if emit_q8 else 4
    assert len(no_y) == expected_len
    assert len(with_y) == expected_len + 1
    for got, want in zip(no_y, with_y[1:]):
        assert _bits(got) == _bits(want)


def test_skip_dead_y_flag_default_and_arming_gating(monkeypatch):
    """TPU_FUSED_NORM_QKVA_SKIP_DEAD_Y defaults off and only omits y on
    non-indexed, ungated MLA layers."""
    import torch

    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter import linear_common, rmsnorm
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUMultiHeadLatentAttentionWrapper,
    )
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    monkeypatch.delenv("TPU_FUSED_NORM_QKVA_SKIP_DEAD_Y", raising=False)
    assert envs.TPU_FUSED_NORM_QKVA_SKIP_DEAD_Y is False

    def _make_plain_norm(dim: int, eps: float):
        m = torch.nn.Module()
        m.has_weight = True
        m.variance_size_override = None
        m.variance_epsilon = eps
        m.weight = torch.nn.Parameter(
            torch.ones(dim, dtype=torch.bfloat16), requires_grad=False
        )
        return m

    def _make_fp8_linear(in_dim: int, out_dim: int):
        m = torch.nn.Module()
        m.weight = torch.nn.Parameter(
            torch.zeros((in_dim, out_dim), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        m.weight_scale = torch.nn.Parameter(
            torch.ones(out_dim, dtype=torch.float32), requires_grad=False
        )
        m.bias = None
        m.quant_method = object.__new__(VllmFp8LinearMethodTPU)
        return m

    def _make_model(*, reads_indexer: bool, has_g_proj: bool):
        ln_in = object.__new__(rmsnorm.TpuRMSNorm)
        torch.nn.Module.__init__(ln_in)
        ln_in.has_weight = True
        ln_in.variance_size_override = None
        ln_in.hidden_size = H
        ln_in.variance_epsilon = EPS
        ln_in.weight = torch.nn.Parameter(
            torch.ones(H, dtype=torch.bfloat16), requires_grad=False
        )
        ln_in._pallas_ok = False
        ln_in._prequant_slot = None
        ln_in._op_quant = None
        ln_in._prequant_moe_slot = None
        ln_in._op_quant_moe = None
        ln_in._router_slot = None
        ln_in._nq_slot = None
        ln_in._nq_ops = {}
        ln_in._nq_emit_y = True
        ln_in._nq_max_rows = 0

        w = object.__new__(VllmTPUMultiHeadLatentAttentionWrapper)
        torch.nn.Module.__init__(w)
        w.kimi_preprocess = None
        w.q_lora_rank = Q
        w.kv_lora_rank = KV
        w.qk_rope_head_dim = ROPE
        w.gate_is_fused = False
        w.qb_overlap = False
        w.skip_topk = not reads_indexer
        w.is_sparse = True
        w.indexer = object() if reads_indexer else None
        w.g_proj = object() if has_g_proj else None
        w.fused_qkv_a_proj = _make_fp8_linear(H, Q + KV + ROPE)
        w.q_b_proj = _make_fp8_linear(Q, 4096)
        w.q_a_layernorm = _make_plain_norm(Q, Q_EPS)
        w.kv_a_layernorm = _make_plain_norm(KV, KV_EPS)

        layer = torch.nn.Module()
        layer.input_layernorm = ln_in
        layer.self_attn = w
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([layer])
        return model, ln_in, w

    monkeypatch.setenv("TPU_FUSED_NORM_QKVA", "1")
    monkeypatch.setattr(rmsnorm, "_retain_buffers", rmsnorm._retain_buffers)
    monkeypatch.setattr(rmsnorm, "_get_norm_qkva_op", lambda *a, **kw: ("op", a, kw))
    monkeypatch.setattr(linear_common, "get_prequantized_matmul_op", lambda: None)

    # Default off -> emit_y stays True even on non-indexed layer.
    monkeypatch.setenv("TPU_FUSED_NORM_QKVA_SKIP_DEAD_Y", "0")
    m0, ln0, _ = _make_model(reads_indexer=False, has_g_proj=False)
    assert rmsnorm.arm_norm_qkva(m0) == 1
    assert ln0._nq_emit_y is True
    assert ln0._nq_ops[False][2]["emit_y"] is True

    # Opt-in on non-indexed, ungated layer -> emit_y=False.
    monkeypatch.setenv("TPU_FUSED_NORM_QKVA_SKIP_DEAD_Y", "1")
    m1, ln1, w1 = _make_model(reads_indexer=False, has_g_proj=False)
    assert rmsnorm.arm_norm_qkva(m1) == 1
    assert ln1._nq_emit_y is False
    assert ln1._nq_ops[False][2]["emit_y"] is False

    # Verify _forward unpacks outs[1:] into slot and retains self.weight on
    # live new_residual (outs[0]), returning x as dead placeholder.
    retained: list[tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = []

    def _fake_retain(t, *bufs):
        retained.append((t, bufs))
        return t

    monkeypatch.setattr(rmsnorm, "_retain_buffers", _fake_retain)
    monkeypatch.setattr(ln1, "_norm_qkva_applies", lambda x, r: True)
    fake_outs = (
        torch.full((16, H), 1.0, dtype=torch.bfloat16),  # new_residual
        torch.full((16, Q), 2.0, dtype=torch.bfloat16),  # q_c
        torch.full((16, KV), 3.0, dtype=torch.bfloat16),  # kv_c_normed
        torch.full((16, ROPE), 4.0, dtype=torch.bfloat16),  # k_pe
    )
    ln1._nq_ops[False] = lambda *args: fake_outs
    x_in = torch.zeros((16, H), dtype=torch.bfloat16)
    r_in = torch.ones((16, H), dtype=torch.bfloat16)
    y_out, res_out = ln1._forward(x_in, r_in)
    assert y_out is x_in
    assert res_out is fake_outs[0]
    assert w1._nq_slot.value == fake_outs[1:]
    assert len(retained) == 1
    assert retained[0][0] is fake_outs[0]
    assert retained[0][1] == (ln1.weight,)

    # Indexed layer -> emit_y stays True.
    m2, ln2, _ = _make_model(reads_indexer=True, has_g_proj=False)
    assert rmsnorm.arm_norm_qkva(m2) == 1
    assert ln2._nq_emit_y is True

    # Output-gated layer -> emit_y stays True.
    m3, ln3, _ = _make_model(reads_indexer=False, has_g_proj=True)
    assert rmsnorm.arm_norm_qkva(m3) == 1
    assert ln3._nq_emit_y is True
