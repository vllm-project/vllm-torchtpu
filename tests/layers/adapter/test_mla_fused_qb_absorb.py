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
"""Adapter tests for VMEM-fused q_b_proj + absorb_q_head routing."""

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.mla.absorb_q import HEAD_TAIL_LANES, absorb_q_head
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_prequantized_matmul,
)
from vllm_torchtpu.layers.adapter import attention as attn_mod
from vllm_torchtpu.layers.adapter import prefill_token_split
from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as mla_op
from vllm_torchtpu.layers.adapter.linear_common import PREQUANT_ATTR, PrequantSlot

_PLACES_16 = [
    ((x, y, z), c)
    for x in range(2)
    for y in range(2)
    for z in range(2)
    for c in range(2)
]


def test_fused_qb_absorb_env_defaults_off(monkeypatch):
    monkeypatch.delenv("TPU_PREFILL_FUSED_QB_ABSORB", raising=False)
    monkeypatch.delenv("TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS", raising=False)
    assert envs.environment_variables["TPU_PREFILL_FUSED_QB_ABSORB"]() is False
    assert envs.environment_variables["TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS"]() == 0


def test_fused_qb_absorb_decode_min_tokens_rejects_negative(monkeypatch):
    monkeypatch.setenv("TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS", "-1")
    with pytest.raises(ValueError, match="must be >= 0"):
        envs.environment_variables["TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS"]()


class _FakeLinear:
    def __init__(self, k_dim: int, n_out: int):
        self.weight = torch.zeros(k_dim, n_out, dtype=torch.float8_e4m3fn)
        self.weight_scale = torch.ones(n_out, dtype=torch.float32)
        self.calls: list[torch.Tensor] = []

    def __call__(self, x):
        self.calls.append(x)
        return (
            torch.zeros(x.shape[0], self.weight.shape[1], dtype=torch.bfloat16),
            None,
        )


def _fake_wrapper(monkeypatch, *, is_sparse=True, dcp_q_replicate=True):
    w_uk = torch.randn(16, 192, 512, dtype=torch.bfloat16)
    mla_attn = SimpleNamespace(W_UK_T_dcp_qrep=w_uk, W_UK_T_dcp_qrep_scale=None)
    q_b_proj = _FakeLinear(256, 16 * 256)
    wrapper = object.__new__(mla_op.VllmTPUMultiHeadLatentAttentionWrapper)
    wrapper.is_sparse = is_sparse
    wrapper.dcp_q_replicate = dcp_q_replicate
    wrapper.decode_prologue = True
    wrapper._rope_neox_permuted = True
    wrapper.qk_head_dim = 256
    wrapper.q_lora_rank = 256
    wrapper.kv_lora_rank = 512
    wrapper.qk_rope_head_dim = 64
    wrapper.q_b_proj = q_b_proj
    wrapper.mla_attn = mla_attn
    wrapper.indexer = None
    wrapper.skip_topk = True
    wrapper.q_a_layernorm = lambda x: x
    wrapper.kv_a_layernorm = lambda x: x
    wrapper.fp8_q_latent_projections = 1
    monkeypatch.setattr(mla_op, "is_xla_fp8_projection", lambda layer: True)
    monkeypatch.setattr(mla_op.vllm_compilation_backends, "model_tag", "backbone")
    return wrapper, w_uk


def test_norm_and_gather_latents_routes_fused_qb_absorb(monkeypatch):
    wrapper, w_uk = _fake_wrapper(monkeypatch)
    qkv_lora = torch.zeros(32, 256 + 512 + 64, dtype=torch.bfloat16)
    hidden = torch.zeros(32, 256, dtype=torch.bfloat16)
    ql_nope = torch.ones(256, 16, 512, dtype=torch.bfloat16)
    q_pe = torch.ones(256, 16, 128, dtype=torch.bfloat16)
    kv_c = torch.ones(256, 512, dtype=torch.bfloat16)
    k_pe = torch.ones(256, 64, dtype=torch.bfloat16)

    token_split = SimpleNamespace(
        quantized_gather=False,
        fused_qb_absorb=True,
        gather_quantized_absorb_columns=Mock(return_value=(ql_nope, q_pe, kv_c, k_pe)),
        gather_quantized_columns=Mock(),
        gather_columns=Mock(return_value=(qkv_lora[:, :256], kv_c, k_pe)),
    )

    q_c, kv_out, k_pe_out, idx_kw, q_out, ql_out = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, 256, token_split
    )
    assert q_c is None and ql_out is ql_nope and q_out is q_pe
    assert kv_out is kv_c and k_pe_out is k_pe and idx_kw == {}
    token_split.gather_quantized_absorb_columns.assert_called_once()
    assert token_split.gather_quantized_absorb_columns.call_args.args[2] is w_uk

    # count == 2 (layer with own indexer) unpacks q_index and kw.
    q_index = torch.ones(256, 128, dtype=torch.bfloat16)
    kw = torch.ones(256, 64, dtype=torch.bfloat16)
    wrapper.fp8_q_latent_projections = 2
    wrapper.skip_topk = False
    wrapper.indexer = SimpleNamespace(
        wq_b=_FakeLinear(256, 128),
        wk_weights_proj=lambda h: (torch.zeros(h.shape[0], 64, dtype=torch.bfloat16),),
    )
    token_split.gather_quantized_absorb_columns = Mock(
        return_value=(ql_nope, q_pe, q_index, kv_c, k_pe, kw)
    )
    q_c, kv_out, k_pe_out, idx_kw, q_out, ql_out = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, 256, token_split
    )
    assert q_c is None and ql_out is ql_nope and q_out is q_pe
    assert idx_kw == {"kw": kw, "q_index": q_index}
    assert len(token_split.gather_quantized_absorb_columns.call_args.args[1]) == 2

    # llama_4_scaling must bypass fused absorb even on backbone.
    wrapper.fp8_q_latent_projections = 1
    wrapper.skip_topk = True
    wrapper.indexer = None
    token_split.gather_quantized_absorb_columns.reset_mock()
    q_c, _, _, _, q_out, ql_out = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, 256, token_split, llama_4_scaling=torch.ones(256, 1)
    )
    assert ql_out is None and q_out is None and q_c is not None
    token_split.gather_quantized_absorb_columns.assert_not_called()
    assert token_split.gather_columns.call_count == 1

    # Non-backbone (e.g. MTP drafter) must bypass fused absorb.
    monkeypatch.setattr(mla_op.vllm_compilation_backends, "model_tag", "draft")
    q_c, _, _, _, q_out, ql_out = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, 256, token_split
    )
    assert ql_out is None and q_out is None and q_c is not None
    assert token_split.gather_columns.call_count == 2


def test_project_q_b_or_fused_standalone_prefill_and_decode(monkeypatch):
    wrapper, w_uk = _fake_wrapper(monkeypatch)
    fake_standalone = Mock(
        return_value=(
            torch.ones(96, 16, 512, dtype=torch.bfloat16),
            torch.ones(96, 16, 128, dtype=torch.bfloat16),
        )
    )
    fake_prequant = Mock(
        return_value=(
            torch.ones(64, 16, 512, dtype=torch.bfloat16),
            torch.ones(64, 16, 128, dtype=torch.bfloat16),
        )
    )
    monkeypatch.setattr(mla_op, "_STANDALONE_FUSED_QB_ABSORB_OP", fake_standalone)
    monkeypatch.setattr(
        mla_op, "_STANDALONE_PREQUANT_FUSED_QB_ABSORB_OP", fake_prequant
    )

    class _FakeTpuTensor:
        def __init__(self, shape):
            self.shape = shape
            self.device = SimpleNamespace(type="tpu")

        def dim(self):
            return len(self.shape)

    # Default flags off -> plain q_b_proj and _nq_qb_slot preserved.
    monkeypatch.setattr(mla_op.envs, "TPU_PREFILL_FUSED_QB_ABSORB", False)
    monkeypatch.setattr(mla_op.envs, "TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS", 0)
    nq_slot = PrequantSlot()
    wrapper._nq_qb_slot = nq_slot
    setattr(wrapper.q_b_proj, PREQUANT_ATTR, nq_slot)
    q_c_64 = torch.zeros(64, 256, dtype=torch.bfloat16)
    q_fp8_64 = (_FakeTpuTensor((64, 256)), _FakeTpuTensor((64, 1)))
    ql_nope, _ = wrapper._project_q_b_or_fused(q_c_64, q_fp8_64, None)  # type: ignore[arg-type]
    assert ql_nope is None and nq_slot.value is q_fp8_64
    fake_prequant.assert_not_called()

    # Decode prequant bucket (T=64 <= fused_norm_qkva.MAX_ROWS) -> prequant op.
    nq_slot.value = None
    monkeypatch.setattr(mla_op.envs, "TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS", 64)
    ql_nope, q_pe = wrapper._project_q_b_or_fused(q_c_64, q_fp8_64, None)  # type: ignore[arg-type]
    assert ql_nope is fake_prequant.return_value[0]
    assert q_pe is fake_prequant.return_value[1]
    assert nq_slot.value is None
    assert fake_prequant.call_args.args[4] is w_uk

    # Below-cutoff decode bucket (T=32 <= bucket_gate_edge(64)) -> plain q_b_proj.
    q_fp8_32 = (_FakeTpuTensor((32, 256)), _FakeTpuTensor((32, 1)))
    ql_nope, _ = wrapper._project_q_b_or_fused(
        torch.zeros(32, 256, dtype=torch.bfloat16),
        q_fp8_32,
        None,  # type: ignore[arg-type]
    )
    assert ql_nope is None and nq_slot.value is q_fp8_32

    # Non-prequant decode/mixed bucket (T=96, q_c_fp8=None, prefill flag OFF) ->
    # standalone op reaches 80..224 even without fused_norm_qkva.
    q_c_96 = _FakeTpuTensor((96, 256))
    ql_nope, q_pe = wrapper._project_q_b_or_fused(q_c_96, None, None)  # type: ignore[arg-type]
    assert ql_nope is fake_standalone.return_value[0]
    assert q_pe is fake_standalone.return_value[1]
    assert fake_standalone.call_args.args[3] is w_uk

    # Prefill standalone armed (decode flag OFF) -> standalone op at T=256.
    monkeypatch.setattr(mla_op.envs, "TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS", 0)
    monkeypatch.setattr(mla_op.envs, "TPU_PREFILL_FUSED_QB_ABSORB", True)
    fake_standalone.reset_mock()
    q_c_256 = _FakeTpuTensor((256, 256))
    ql_nope, _ = wrapper._project_q_b_or_fused(q_c_256, None, None)  # type: ignore[arg-type]
    assert ql_nope is fake_standalone.return_value[0]


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("prequant_gather", [True, False])
@pytest.mark.parametrize("projections", [1, 2])
def test_quantized_gather_absorb_fn_matches_reference(
    monkeypatch, rotated, prequant_gather, projections
):
    """Both XLA (places=None) and rotated (places!=None) gather invoke
    `fused_qb_absorb` and match the separate reference bit-for-bit."""
    called_names: list[str] = []
    orig_call = pl.pallas_call
    monkeypatch.setattr(
        pl,
        "pallas_call",
        lambda *a, **kw: (
            called_names.append(kw.get("name", "")),
            orig_call(*a, **kw, interpret=pltpu.InterpretParams()),
        )[1],
    )
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    if rotated:
        monkeypatch.setattr(
            prefill_token_split.rotated_collectives,
            "all_gather_supports",
            lambda *a, **kw: True,
        )
        monkeypatch.setattr(
            prefill_token_split.rotated_collectives,
            "all_gather_many_chunks",
            lambda xs, *a, **kw: xs,
        )
        monkeypatch.setattr(
            prefill_token_split, "_rotated_gather", lambda block, *a, **kw: block
        )

    mesh = Mesh(np.array([jax.devices("cpu")[0]]), ("tp",))
    places = _PLACES_16 if rotated else None
    fn, _, _, _, _ = prefill_token_split.quantized_gather_absorb_fn(
        mesh, places=places, projections=projections, prequant_gather=prequant_gather
    )
    rng = np.random.default_rng(123)
    t, k_dim, heads, head_dim, nope, rank_dim = 256, 128, 8, 256, 192, 128
    q = jnp.asarray(rng.normal(scale=0.3, size=(t, k_dim)), dtype=jnp.bfloat16)
    rest = jnp.asarray(rng.normal(scale=0.3, size=(t, 64)), dtype=jnp.bfloat16)
    w_qb, s_qb = quantize_tensor(
        jnp.asarray(rng.normal(scale=0.1, size=(k_dim, heads * head_dim))),
        jnp.float8_e4m3fn,
        dim=0,
    )
    s_qb = s_qb.reshape(-1)
    w_uk = jnp.asarray(
        rng.normal(scale=0.1, size=(heads, nope, rank_dim)), dtype=jnp.bfloat16
    )
    args = [q, rest, w_qb, s_qb]
    if projections == 2:
        w2, s2 = quantize_tensor(
            jnp.asarray(rng.normal(scale=0.1, size=(k_dim, 128))),
            jnp.float8_e4m3fn,
            dim=0,
        )
        args.extend([w2, s2.reshape(-1)])
    args.append(w_uk)
    if rotated:
        args.append(jnp.zeros((1,), dtype=jnp.int32))

    outs = fn(*args)
    assert f"fused_qb_absorb_t{t}_h{heads}" in called_names

    q_q, q_s = quantize_tensor(q, jnp.float8_e4m3fn)
    want_nope, want_pe = absorb_q_head(
        xla_prequantized_matmul(q_q, q_s, w_qb, s_qb, jnp.bfloat16), w_uk
    )
    np.testing.assert_array_equal(
        np.asarray(outs[0]).view(np.uint16), np.asarray(want_nope).view(np.uint16)
    )
    np.testing.assert_array_equal(
        np.asarray(outs[1]).view(np.uint16), np.asarray(want_pe).view(np.uint16)
    )
    np.testing.assert_array_equal(
        np.asarray(outs[-1]).view(np.uint16), np.asarray(rest).view(np.uint16)
    )
    if projections == 2:
        want_idx = xla_prequantized_matmul(q_q, q_s, w2, s2.reshape(-1), jnp.bfloat16)
        np.testing.assert_array_equal(
            np.asarray(outs[2]).view(np.uint16), np.asarray(want_idx).view(np.uint16)
        )


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("projections", [1, 2])
def test_quantized_gather_absorb_op_signature_and_fake(
    monkeypatch, rotated, projections
):
    """`_quantized_gather_absorb_op` registers explicit typed functions (no
    varargs) and its fake returns bfloat16 outputs even for float32 inputs."""
    recorded: dict = {}

    class _FakeOp:
        def register_fake(self, fn):
            recorded["fake"] = fn

    def _capture_jax_op(name, fn, **kw):
        recorded["name"] = name
        recorded["fn"] = fn
        return _FakeOp()

    monkeypatch.setattr(prefill_token_split.pallas, "jax_op", _capture_jax_op)
    mesh = Mesh(np.array([jax.devices("cpu")[0]]), ("tp",))
    places = _PLACES_16 if rotated else None
    prefill_token_split._quantized_gather_absorb_op(mesh, places, projections)

    sig = inspect.signature(recorded["fn"])
    assert all(
        p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        for p in sig.parameters.values()
    )
    assert len(sig.parameters) == 3 + 2 * projections + int(rotated)

    q = torch.empty(16, 128, dtype=torch.float32)
    rest = torch.empty(16, 64, dtype=torch.bfloat16)
    w1 = torch.empty(128, 8 * 256, dtype=torch.float8_e4m3fn)
    s1 = torch.empty(8 * 256, dtype=torch.float32)
    w_uk = torch.empty(8, 192, 128, dtype=torch.float32)
    args = [q, rest, w1, s1]
    if projections == 2:
        args.extend([torch.empty(128, 64, dtype=torch.float8_e4m3fn), torch.empty(64)])
    args.append(w_uk)
    if rotated:
        args.append(torch.zeros(1, dtype=torch.int32))
    outs = recorded["fake"](*args)
    assert len(outs) == projections + 2
    assert outs[0].shape == (16, 8, 128) and outs[0].dtype == torch.bfloat16
    assert outs[1].shape == (16, 8, HEAD_TAIL_LANES) and outs[1].dtype == torch.bfloat16
    if projections == 2:
        assert outs[2].shape == (16, 64) and outs[2].dtype == torch.bfloat16
    assert outs[-1].shape == (16, 64) and outs[-1].dtype == torch.bfloat16


def test_mla_backend_forward_uses_ql_nope_absorbed(monkeypatch):
    """`PallasMLAttentionBackendImpl.forward` consumes `ql_nope_absorbed`
    directly without calling `torch.bmm` or `_absorb_q*`."""
    t, h, g, nope, rope, kv_lora, v_dim = 16, 4, 4, 192, 64, 512, 128
    layer = MagicMock()
    layer.num_heads = h
    layer.kv_lora_rank = kv_lora
    layer.qk_rope_head_dim = rope
    layer.v_head_dim = v_dim
    layer.kv_cache_quantized_dtype = None
    layer.W_UK_T_dcp_qrep = torch.randn(h * g, nope, kv_lora, dtype=torch.bfloat16)
    layer.W_UK_T_dcp_qrep_scale = None
    layer.W_UV = torch.randn(h, kv_lora, v_dim, dtype=torch.bfloat16)
    del layer.W_UV_scale
    layer.W_UV_dcp_qrep = None
    layer.sparse_mla_dcp_rope_op = MagicMock(
        return_value=(
            torch.zeros(g * t, h * g, kv_lora, dtype=torch.bfloat16),
            torch.zeros(g * t, h * g),
        )
    )
    impl = attn_mod.PallasMLAttentionBackendImpl.__new__(
        attn_mod.PallasMLAttentionBackendImpl
    )
    impl.dcp_size = g
    monkeypatch.setattr(
        attn_mod,
        "merge_lse_partials_scatter_heads",
        lambda partial, lse, **kw: partial[:t, :h],
    )
    monkeypatch.setattr(
        impl, "_get_kv_scales", lambda layer: (None, None, None), raising=False
    )
    bmm_calls: list = []
    orig_bmm = torch.bmm
    monkeypatch.setattr(
        torch,
        "bmm",
        lambda a, b: (bmm_calls.append((a.shape, b.shape)), orig_bmm(a, b))[1],
    )

    ql_nope = torch.randn(t, h * g, kv_lora, dtype=torch.bfloat16)
    q_tail = torch.randn(t, h * g, HEAD_TAIL_LANES, dtype=torch.bfloat16)
    tab = torch.randn(t, 2, 128)
    impl.forward(
        layer=layer,
        q=(q_tail, q_tail),
        kv_c_normed=torch.randn(t, kv_lora, dtype=torch.bfloat16),
        k_pe=torch.randn(t, 1, rope, dtype=torch.bfloat16),
        kv_cache=(torch.zeros(4, 4), torch.zeros(4, 4)),
        attn_metadata=MagicMock(),
        topk_indices=torch.zeros(g * t, 8, dtype=torch.int32),
        q_dcp_replicated=(q_tail, q_tail, tab),
        ql_nope_absorbed=ql_nope,
    )
    rope_args = layer.sparse_mla_dcp_rope_op.call_args.args
    assert torch.equal(rope_args[1], ql_nope)
    assert rope_args[2].shape == (t, h * g, HEAD_TAIL_LANES)
    assert torch.equal(rope_args[2], q_tail)
    # Only the output W_UV bmm runs; no q_nope absorption bmm.
    assert len(bmm_calls) == 1 and bmm_calls[0][1] == (h, kv_lora, v_dim)
