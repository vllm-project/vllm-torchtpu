# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""TPU_PREFILL_FUSED_QB_ABSORB: adapter routing in mla_attention_op and attention."""

from types import SimpleNamespace

import pytest
import torch
from vllm.compilation import backends as vllm_compilation_backends

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmMultiHeadLatentAttentionWrapper,
)
from vllm_torchtpu.layers.adapter.prefill_token_split import TokenSplit


@pytest.mark.parametrize("count", [1, 2])
def test_norm_and_gather_latents_fused_qb_absorb_routing(monkeypatch, count):
    """_norm_and_gather_latents routes to gather_quantized_absorb_columns only
    when token_split.fused_qb_absorb and all prologue/backbone/token gates hold,
    and falls back to gather_quantized_columns otherwise."""
    monkeypatch.setattr(envs, "TPU_MLA_ABSORB_Q_FROM_HEAD", True)
    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "backbone")

    tokens, rows = 512, 32
    q_lora, kv_lora, rope_dim, heads = 1536, 512, 64, 64
    w_uk_t = torch.randn(heads, 192, kv_lora, dtype=torch.bfloat16)

    wrapper = object.__new__(VllmMultiHeadLatentAttentionWrapper)
    wrapper.q_lora_rank = q_lora
    wrapper.kv_lora_rank = kv_lora
    wrapper.qk_rope_head_dim = rope_dim
    wrapper.qk_head_dim = 256
    wrapper.q_a_layernorm = lambda x: x * 2
    wrapper.kv_a_layernorm = lambda x: x * 3
    wrapper.fp8_q_latent_projections = count
    wrapper.dcp_q_replicate = True
    wrapper.decode_prologue = True
    wrapper._rope_neox_permuted = True
    wrapper.mla_attn = SimpleNamespace(
        W_UK_T_dcp_qrep=w_uk_t, W_UK_T_dcp_qrep_scale=None
    )
    q_b_proj = SimpleNamespace(name="q_b")
    wq_b = SimpleNamespace(name="wq_b")
    wrapper._q_latent_projection_modules = lambda: (
        (q_b_proj,) if count == 1 else (q_b_proj, wq_b)
    )
    wrapper.indexer = (
        SimpleNamespace(
            wk_weights_proj=lambda h: (torch.ones(rows, 128, dtype=h.dtype),)
        )
        if count == 2
        else None
    )

    calls = []

    def fake_absorb(tok, projs, w_uk, q_part, *rest):
        calls.append(("absorb", tok, len(projs), w_uk is w_uk_t))
        ql_nope = torch.zeros(tok, heads, kv_lora, dtype=q_part.dtype)
        q_pe = torch.zeros(tok, heads, 128, dtype=q_part.dtype)
        extra = (torch.zeros(tok, 4096, dtype=q_part.dtype),) if len(projs) == 2 else ()
        return (
            ql_nope,
            q_pe,
            *extra,
            *(torch.zeros(tok, r.shape[-1], dtype=r.dtype) for r in rest),
        )

    def fake_plain(tok, projs, q_part, *rest):
        calls.append(("plain", tok, len(projs)))
        q_out = torch.zeros(tok, heads * 256, dtype=q_part.dtype)
        extra = (torch.zeros(tok, 4096, dtype=q_part.dtype),) if len(projs) == 2 else ()
        return (
            q_out,
            *extra,
            *(torch.zeros(tok, r.shape[-1], dtype=r.dtype) for r in rest),
        )

    qkv_lora = torch.ones(rows, q_lora + kv_lora + rope_dim, dtype=torch.bfloat16)
    hidden = torch.ones(rows, 6144, dtype=torch.bfloat16)

    # 1. fused_qb_absorb=True -> routes to gather_quantized_absorb_columns
    ts_on = SimpleNamespace(
        quantized_gather=True,
        fused_qb_absorb=True,
        gather_quantized_absorb_columns=fake_absorb,
        gather_quantized_columns=fake_plain,
    )
    q_c, kv_n, k_pe, idx_kw, q, ql_nope = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, tokens, ts_on
    )
    assert calls == [("absorb", tokens, count, True)]
    assert q_c is None
    assert q.shape == (tokens, heads, 128)
    assert ql_nope is not None and ql_nope.shape == (tokens, heads, kv_lora)
    assert (set(idx_kw.keys()) == {"kw", "q_index"}) if count == 2 else (idx_kw == {})

    # 2. fused_qb_absorb=False -> routes to gather_quantized_columns
    calls.clear()
    ts_off = SimpleNamespace(
        quantized_gather=True,
        fused_qb_absorb=False,
        gather_quantized_absorb_columns=fake_absorb,
        gather_quantized_columns=fake_plain,
    )
    q_c2, _, _, idx_kw2, q2, ql_nope2 = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, tokens, ts_off
    )
    assert calls == [("plain", tokens, count)]
    assert q_c2 is None and ql_nope2 is None
    assert q2.shape == (tokens, heads * 256)
    assert (set(idx_kw2.keys()) == {"kw", "q_index"}) if count == 2 else (idx_kw2 == {})

    # 3. MTP drafter (model_tag != 'backbone') -> falls back to plain even
    # with fused_qb_absorb=True.
    calls.clear()
    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "eagle")
    _, _, _, _, q3, ql_nope3 = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, tokens, ts_on
    )
    assert calls == [("plain", tokens, count)]
    assert ql_nope3 is None and q3.shape == (tokens, heads * 256)


def test_token_split_gather_quantized_absorb_columns_narrows_and_splits():
    """TokenSplit.gather_quantized_absorb_columns unpacks
    `(ql_nope, q_pe, [q_index,] *parts)` and narrows padded rows to `tokens`."""
    ts = object.__new__(TokenSplit)
    calls = []

    def fake_op(q, rest_cat, w1, s1, w_uk, rank):
        calls.append((q.shape, rest_cat.shape, w1.shape, s1.shape, w_uk.shape))
        padded_t = 544
        return (
            torch.ones(padded_t, 64, 512, dtype=q.dtype),
            torch.full((padded_t, 64, 128), 2.0, dtype=q.dtype),
            torch.cat(
                [
                    torch.full((padded_t, 512), 3.0, dtype=q.dtype),
                    torch.full((padded_t, 64), 4.0, dtype=q.dtype),
                ],
                dim=-1,
            ),
        )

    ts._quantized_gather_absorb = {1: fake_op}
    proj = SimpleNamespace(
        weight=torch.zeros(1536, 64 * 256, dtype=torch.float8_e4m3fn),
        weight_scale=torch.ones(64 * 256, dtype=torch.float32),
    )
    w_uk = torch.zeros(64, 192, 512, dtype=torch.bfloat16)
    q = torch.ones(34, 1536, dtype=torch.bfloat16)
    kv = torch.ones(34, 512, dtype=torch.bfloat16)
    k_pe = torch.ones(34, 64, dtype=torch.bfloat16)

    ql_nope, q_pe, kv_out, k_pe_out = ts.gather_quantized_absorb_columns(
        512, (proj,), w_uk, q, kv, k_pe
    )
    assert len(calls) == 1
    assert ql_nope.shape == (512, 64, 512)
    assert q_pe.shape == (512, 64, 128)
    assert kv_out.shape == (512, 512) and float(kv_out[0, 0]) == 3.0
    assert k_pe_out.shape == (512, 64) and float(k_pe_out[0, 0]) == 4.0


@pytest.mark.parametrize("absorb_full_q", [False, True])
@pytest.mark.parametrize("count", [1, 2])
def test_decoupled_fused_qb_absorb_without_quantized_gather(
    monkeypatch, absorb_full_q, count
):
    """When TPU_PREFILL_FUSED_QB_ABSORB=1 and TPU_PREFILL_LATENT_GATHER_FP8=0
    (quantized_gather=False), backbone prefill buckets still route through
    gather_quantized_absorb_columns (under either ABSORB_Q_FROM_HEAD or
    ABSORB_FULL_Q), while the MTP drafter falls back cleanly to gather_columns."""
    monkeypatch.setattr(envs, "TPU_MLA_ABSORB_Q_FROM_HEAD", not absorb_full_q)
    monkeypatch.setattr(envs, "TPU_MLA_ABSORB_FULL_Q", absorb_full_q)
    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "backbone")

    tokens, rows = 2048, 256
    q_lora, kv_lora, rope_dim, heads = 1536, 512, 64, 64
    w_uk_t = torch.randn(heads, 192, kv_lora, dtype=torch.bfloat16)

    wrapper = object.__new__(VllmMultiHeadLatentAttentionWrapper)
    wrapper.q_lora_rank = q_lora
    wrapper.kv_lora_rank = kv_lora
    wrapper.qk_rope_head_dim = rope_dim
    wrapper.qk_head_dim = 256
    wrapper.is_sparse = count == 2
    wrapper.skip_topk = count == 1
    wrapper.q_a_layernorm = lambda x: x * 2
    wrapper.kv_a_layernorm = lambda x: x * 3
    wrapper.fp8_q_latent_projections = count
    wrapper.dcp_q_replicate = True
    wrapper.decode_prologue = True
    wrapper._rope_neox_permuted = True
    wrapper.mla_attn = SimpleNamespace(
        W_UK_T_dcp_qrep=w_uk_t, W_UK_T_dcp_qrep_scale=None
    )
    q_b_proj = SimpleNamespace(name="q_b")
    wq_b = SimpleNamespace(name="wq_b")
    wrapper._q_latent_projection_modules = lambda: (
        (q_b_proj,) if count == 1 else (q_b_proj, wq_b)
    )
    wrapper.indexer = (
        SimpleNamespace(
            wk_weights_proj=lambda h: (torch.ones(rows, 128, dtype=h.dtype),)
        )
        if count == 2
        else None
    )

    calls = []

    def fake_absorb(tok, projs, w_uk, q_part, *rest):
        calls.append(("absorb", tok, len(projs), w_uk is w_uk_t))
        ql_nope = torch.zeros(tok, heads, kv_lora, dtype=q_part.dtype)
        q_pe = torch.zeros(tok, heads, 128, dtype=q_part.dtype)
        extra = (torch.zeros(tok, 4096, dtype=q_part.dtype),) if len(projs) == 2 else ()
        return (
            ql_nope,
            q_pe,
            *extra,
            *(torch.zeros(tok, r.shape[-1], dtype=r.dtype) for r in rest),
        )

    def fake_columns(tok, *parts):
        calls.append(("columns", tok, len(parts)))
        return tuple(torch.zeros(tok, p.shape[-1], dtype=p.dtype) for p in parts)

    ts = SimpleNamespace(
        quantized_gather=False,
        fused_qb_absorb=True,
        gather_quantized_absorb_columns=fake_absorb,
        gather_columns=fake_columns,
    )
    qkv_lora = torch.ones(rows, q_lora + kv_lora + rope_dim, dtype=torch.bfloat16)
    hidden = torch.ones(rows, 6144, dtype=torch.bfloat16)

    q_c, _, _, idx_kw, q, ql_nope = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, tokens, ts
    )
    assert calls == [("absorb", tokens, count, True)]
    assert q_c is None
    assert q.shape == (tokens, heads, 128)
    assert ql_nope is not None and ql_nope.shape == (tokens, heads, kv_lora)
    assert (set(idx_kw.keys()) == {"kw", "q_index"}) if count == 2 else (idx_kw == {})

    calls.clear()
    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "eagle")
    q_c_e, _, _, idx_kw_e, q_e, ql_nope_e = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, tokens, ts
    )
    assert calls == [("columns", tokens, 4 if count == 2 else 3)]
    assert q_c_e is not None and q_e is None and ql_nope_e is None
    assert (set(idx_kw_e.keys()) == {"kw"}) if count == 2 else (idx_kw_e == {})


def test_token_split_gather_quantized_absorb_columns_without_rotated_places():
    """When TokenSplit.rotated is False (places=None), gather_quantized_absorb_columns
    omits the trailing rank operand."""
    ts = object.__new__(TokenSplit)
    ts.rotated = False
    calls = []

    def fake_op(q, rest_cat, w1, s1, w_uk):
        calls.append((q.shape, rest_cat.shape, w1.shape, s1.shape, w_uk.shape))
        return (
            torch.ones(512, 64, 512, dtype=q.dtype),
            torch.full((512, 64, 128), 2.0, dtype=q.dtype),
            torch.full((512, 576), 3.0, dtype=q.dtype),
        )

    ts._quantized_gather_absorb = {1: fake_op}
    proj = SimpleNamespace(
        weight=torch.zeros(1536, 64 * 256, dtype=torch.float8_e4m3fn),
        weight_scale=torch.ones(64 * 256, dtype=torch.float32),
    )
    w_uk = torch.zeros(64, 192, 512, dtype=torch.bfloat16)
    q = torch.ones(64, 1536, dtype=torch.bfloat16)
    kv = torch.ones(64, 512, dtype=torch.bfloat16)
    k_pe = torch.ones(64, 64, dtype=torch.bfloat16)

    ql_nope, q_pe, kv_out, k_pe_out = ts.gather_quantized_absorb_columns(
        512, (proj,), w_uk, q, kv, k_pe
    )
    assert len(calls) == 1
    assert ql_nope.shape == (512, 64, 512)
    assert q_pe.shape == (512, 64, 128)
    assert kv_out.shape == (512, 512) and k_pe_out.shape == (512, 64)


def test_standalone_fused_qb_absorb_jax_matches_reference(monkeypatch):
    """_standalone_fused_qb_absorb_jax (for non-split prefill layers like dense
    MLP layers 1..2) matches xla_quantized_matmul + absorb_q_head bit-for-bit
    in Pallas interpret mode with race detection."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.mla import absorb_q as aq
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        quantize_tensor,
        xla_quantized_matmul,
    )
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        _standalone_fused_qb_absorb_jax,
    )

    pallas_call = pl.pallas_call
    monkeypatch.setattr(
        pl,
        "pallas_call",
        lambda *a, **kw: pallas_call(
            *a, **kw, interpret=pltpu.InterpretParams(detect_races=True)
        ),
    )
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )

    tokens, q_dim, heads, head_dim, nope, rank_dim = 512, 384, 16, 256, 192, 128
    ks = jax.random.split(jax.random.key(42), 3)
    q_c = jax.random.normal(ks[0], (tokens, q_dim), dtype=jnp.bfloat16)
    w_qb, s_qb = quantize_tensor(
        jax.random.normal(ks[1], (q_dim, heads * head_dim)) * 0.05,
        jnp.float8_e4m3fn,
        dim=0,
    )
    s_qb = s_qb.reshape(-1)
    w_uk = (jax.random.normal(ks[2], (heads, nope, rank_dim)) * 0.05).astype(
        jnp.bfloat16
    )

    pltpu.reset_tpu_interpret_mode_state()
    got_nope, got_pe = jax.block_until_ready(
        jax.jit(_standalone_fused_qb_absorb_jax)(q_c, w_qb, s_qb, w_uk)
    )
    if jax.device_count() == 1:
        assert not interpret_pallas_call.races.races_found

    want_nope, want_pe = aq.absorb_q_head(
        xla_quantized_matmul(q_c, w_qb, s_qb), w_uk
    )
    np.testing.assert_array_equal(
        np.asarray(got_nope).view(np.uint16), np.asarray(want_nope).view(np.uint16)
    )
    np.testing.assert_array_equal(
        np.asarray(got_pe).view(np.uint16), np.asarray(want_pe).view(np.uint16)
    )


def test_standalone_prequant_fused_qb_absorb_jax_and_env(monkeypatch):
    """_standalone_prequant_fused_qb_absorb_jax matches prequant matmul +
    absorb_q_head at T=80 with race detection, and env flag is registered."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.mla import absorb_q as aq
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        quantize_tensor,
        xla_prequantized_matmul,
    )
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        _standalone_prequant_fused_qb_absorb_jax,
    )

    assert envs.TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS >= 0
    monkeypatch.setenv("TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS", "64")
    assert envs.TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS == 64

    pallas_call = pl.pallas_call
    monkeypatch.setattr(
        pl,
        "pallas_call",
        lambda *a, **kw: pallas_call(
            *a, **kw, interpret=pltpu.InterpretParams(detect_races=True)
        ),
    )
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )

    tokens, q_dim, heads, head_dim, nope, rank_dim = 80, 256, 16, 256, 192, 128
    ks = jax.random.split(jax.random.key(99), 3)
    q_c = jax.random.normal(ks[0], (tokens, q_dim), dtype=jnp.bfloat16)
    q_q, q_s = quantize_tensor(q_c, jnp.float8_e4m3fn)
    w_qb, s_qb = quantize_tensor(
        jax.random.normal(ks[1], (q_dim, heads * head_dim)) * 0.05,
        jnp.float8_e4m3fn,
        dim=0,
    )
    s_qb = s_qb.reshape(-1)
    w_uk = (jax.random.normal(ks[2], (heads, nope, rank_dim)) * 0.05).astype(
        jnp.bfloat16
    )

    pltpu.reset_tpu_interpret_mode_state()
    got_nope, got_pe = jax.block_until_ready(
        jax.jit(_standalone_prequant_fused_qb_absorb_jax)(q_q, q_s, w_qb, s_qb, w_uk)
    )
    if jax.device_count() == 1:
        assert not interpret_pallas_call.races.races_found

    q_proj = xla_prequantized_matmul(q_q, q_s, w_qb, s_qb, jnp.bfloat16)
    want_nope_pad, want_pe_pad = aq.absorb_q_head(
        jnp.pad(q_proj, ((0, 256 - tokens), (0, 0))), w_uk
    )
    np.testing.assert_array_equal(
        np.asarray(got_nope).view(np.uint16),
        np.asarray(want_nope_pad[:tokens]).view(np.uint16),
    )
    np.testing.assert_array_equal(
        np.asarray(got_pe).view(np.uint16),
        np.asarray(want_pe_pad[:tokens]).view(np.uint16),
    )


@pytest.mark.parametrize(
    ("min_tokens", "tokens", "expect_path"),
    [
        (64, 96, "standalone_decode_fused"),
        (64, 32, "plain_qb"),
        (0, 96, "plain_qb"),
    ],
)
def test_decode_fused_qb_absorb_wrapper_routing(
    monkeypatch, min_tokens, tokens, expect_path
):
    """TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS routes prequantized decode buckets
    > min_tokens to _STANDALONE_PREQUANT_FUSED_QB_ABSORB_OP without touching
    _nq_qb_slot, and leaves <= min_tokens or min_tokens=0 on q_b_proj."""
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as mao

    monkeypatch.setattr(envs, "TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS", min_tokens)
    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "backbone")

    calls = []
    heads, nope, kv_lora = 64, 192, 512
    w_uk_t = torch.zeros(heads, nope, kv_lora, dtype=torch.bfloat16)
    qb_w = torch.zeros(1536, heads * 256, dtype=torch.float8_e4m3fn)
    qb_s = torch.ones(heads * 256, dtype=torch.float32)

    monkeypatch.setattr(
        mao, "_w_uk_t_for_absorb", lambda mla_attn, dcp_q_replicate: w_uk_t
    )
    monkeypatch.setattr(
        mao,
        "_qb_absorb_operands",
        lambda q_b_layer, use_prequant=False: (qb_w, qb_s, "prequant"),
    )
    monkeypatch.setattr(
        mao,
        "_STANDALONE_PREQUANT_FUSED_QB_ABSORB_OP",
        lambda xq, xs, w, s, uk: (
            calls.append("standalone_decode_fused"),
            (
                torch.zeros(xq.shape[0], heads, kv_lora),
                torch.zeros(xq.shape[0], heads, 128),
            ),
        )[1],
    )

    class _PlainQB:
        weight = qb_w
        weight_scale = qb_s
        side = None

        def __call__(self, x):
            calls.append("plain_qb")
            return (torch.zeros(x.shape[0], heads * 256),)

    q_c = torch.zeros(tokens, 1536, dtype=torch.bfloat16)
    q_xq = SimpleNamespace(
        device=SimpleNamespace(type="tpu"),
        dim=lambda: 2,
        shape=(tokens, 1536),
    )
    q_xs = torch.ones(tokens, 1, dtype=torch.float32)
    q_c_fp8 = (q_xq, q_xs)

    w = object.__new__(VllmMultiHeadLatentAttentionWrapper)
    w.dcp_q_replicate = True
    w.decode_prologue = True
    w._rope_neox_permuted = True
    w.qk_head_dim = 256
    w.mla_attn = SimpleNamespace(W_UK_T_dcp_qrep=w_uk_t, W_UK_T_dcp_qrep_scale=None)
    w._nq_qb_slot = SimpleNamespace(value=None)
    w.q_b_proj = _PlainQB()

    ql_nope_absorbed, q = w._project_standalone_prequant_q_b(q_c, q_c_fp8, None)

    assert calls == [expect_path]
    if expect_path == "standalone_decode_fused":
        assert ql_nope_absorbed is not None and q.dim() == 3
        assert w._nq_qb_slot.value is None
    else:
        assert ql_nope_absorbed is None and q.shape == (tokens, heads * 256)
        assert w._nq_qb_slot.value == q_c_fp8

