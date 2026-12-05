# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference operations against the stock TPU code (numerics, bit for bit where
the stock code has a CPU form) and against the DeepSeek release (semantics)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.megakernel.deepseek_v41.kernels import caches, numerics
from vllm_torchtpu.megakernel.deepseek_v41.kernels.config import Config

from . import oracle
from .references import step as reference

pytestmark = pytest.mark.cpu_test


def _np(array):
    return np.asarray(array.astype(jnp.float32))


def _t(array):
    return torch.from_numpy(_np(array))


def _bf16(key, shape, scale=1.0):
    return numerics.bf16(jax.random.normal(jax.random.PRNGKey(key), shape) * scale)


def _equal(a, b):
    assert np.array_equal(_np(a), _np(b))


def _strict(fn, *args):
    """``fn`` compiled with every BF16 rounding kept (no excess precision)."""
    compiled = jax.jit(fn).lower(*args).compile({"xla_allow_excess_precision": False})
    return compiled(*args)


def test_fp8_linear_matches_the_stock_matmul(stock):
    from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul

    x = _bf16(0, (12, 512), 0.4)
    w, s = (
        stock["layers.2.attn.fused_wqa_wkv.weight"],
        stock["layers.2.attn.fused_wqa_wkv.weight_scale"],
    )
    _equal(
        jax.jit(numerics.fp8_linear)(x, w, s), jax.jit(xla_quantized_matmul)(x, w, s)
    )


def test_routed_expert_matches_the_fused_ep_kernel_math(cfg, stock):
    from vllm_torchtpu.kernels.fused_moe.v2 import kernel

    p, e = "layers.5.ffn.experts.", 2
    w13, s13 = stock[p + "w13.weight"][e], stock[p + "w13.weight_scale"][e][:, 0]
    w2, s2 = stock[p + "w2.weight"][e], stock[p + "w2.weight_scale"][e][:, 0]
    x = _bf16(1, (16, cfg.hidden), 0.3)
    block = cfg.fp4_block

    def stock_expert(x):
        q, scale = kernel.rowquant_fp8(x)

        def reader(weight):
            def read(b, start, end, block_rows=block):
                rows = weight[b * block : b * block + block_rows, start:end]
                return rows.astype(jnp.float8_e4m3fn)

            return read

        acc2, mid_scale = kernel.expert_ffn_blockscale(
            q,
            scale,
            reader(w13),
            reader(w2),
            s13,
            s2,
            qb=block,
            act_fn="silu_and_mul_with_clamp",
            logical_intermediate_size=cfg.expert_hidden,
        )
        down, _ = kernel.wire_row_and_scale(acc2, mid_scale, wire_dtype=jnp.bfloat16)
        return down

    ours = jax.jit(functools.partial(reference.routed_expert, cfg))
    _equal(
        ours(
            x,
            w13,
            stock[p + "w13.weight_scale"][e],
            w2,
            stock[p + "w2.weight_scale"][e],
        ),
        jax.jit(stock_expert)(x),
    )


def test_shared_expert_matches_the_stock_mlp(cfg, stock):
    from vllm_torchtpu.kernels.quantized_matmul.shared_expert import fp8_swiglu_mlp

    p = "layers.7.ffn.shared_experts."
    x = _bf16(2, (12, cfg.hidden), 0.3)
    ours = jax.jit(lambda x: reference.shared_expert(cfg, stock, p, x, None))
    expected = _strict(
        functools.partial(fp8_swiglu_mlp, limit=cfg.swiglu_limit),
        x,
        stock[p + "gate_up.weight"],
        stock[p + "gate_up.weight_scale"],
        stock[p + "down.weight"],
        stock[p + "down.weight_scale"],
    )
    _equal(ours(x), expected)


def test_router_matches_the_stock_selector():
    from vllm_torchtpu.kernels.fused_moe.v2.layer import _apply_scoring_fn
    from vllm_torchtpu.kernels.fused_moe.v2.router_ops import (
        select_finalize_normalized_router,
    )

    logits = numerics.bf16(jax.random.normal(jax.random.PRNGKey(3), (288, 384)) * 2)
    logits = logits.astype(jnp.float32)
    bias = jax.random.normal(jax.random.PRNGKey(4), (384,)) * 0.05 + 10
    scores = jax.jit(numerics.sqrt_softplus)(logits)
    _equal(
        scores,
        jax.jit(
            lambda v: _apply_scoring_fn(v, "sqrtsoftplus", specialize_softplus=True)
        )(logits),
    )
    ids, picked = reference.select_experts(scores, bias, 6)
    stock_weights, stock_ids, _ = select_finalize_normalized_router(
        scores + bias, scores, logits, scale=1.0, invalid_id=384, interpret=True
    )
    assert np.array_equal(np.asarray(ids), np.asarray(stock_ids))
    np.testing.assert_allclose(_np(picked), _np(stock_weights), rtol=2e-7, atol=0)


def test_attention_matches_the_stock_csa2_reference():
    from vllm_torchtpu.kernels.attention_preprocessing import rope_gather
    from vllm_torchtpu.kernels.deepseek_v41.csa2.reference import prefill_reference

    heads, tokens, selected = 4, 6, 512
    positions = jnp.arange(200, 200 + tokens)
    q = _bf16(5, (tokens, heads, 512))
    swa_pages = _bf16(6, (5, 64, 512))
    table = jnp.asarray([[0, 0, 1, 2, 3, 4]])
    lengths = jnp.asarray([0, 1, 37, 300, 511, 512])
    latents = _bf16(7, (tokens, selected, 512), 2.0)
    words, scales = caches.encode_record(latents)
    sink = jax.random.normal(jax.random.PRNGKey(8), (heads,)) * 0.3
    angles = jax.random.uniform(jax.random.PRNGKey(9), (tokens, 32)) * 6
    rope_rows = jnp.concatenate((jnp.cos(angles), jnp.sin(angles)), -1)
    cos, sin = rope_gather.coefficients(rope_rows.at[:, 32:].multiply(-1))
    expected = prefill_reference(
        q,
        words,
        scales,
        swa_pages,
        jnp.asarray([0, tokens]),
        positions,
        sink,
        jnp.stack((cos, sin), 1),
        swa_metadata=table,
        main_lengths=lengths,
    )
    window = positions[:, None] - 127 + jnp.arange(128)
    swa = swa_pages[table[0, 2 + window // 64], window % 64]
    out = reference.sparse_attention(
        q,
        swa,
        jnp.ones(window.shape, bool),
        caches.record_values(words),
        scales,
        jnp.arange(selected) < lengths[:, None],
        sink,
        512**-0.5,
    )
    _equal(
        numerics.bf16(numerics.rotate(out, rope_rows[:, None], inverse=True)), expected
    )


def test_layer0_boundary_matches_the_stock_pre(cfg, checkpoint, stock):
    from vllm_torchtpu.models.vllm.deepseek_v41.common import mhc

    x = _bf16(10, (8, cfg.hidden), 0.12)
    fn = stock["layers.0.hc_attn_fn_broadcast"]
    scale, base = stock["layers.0.hc_attn_scale"], stock["layers.0.hc_attn_base"]
    residual = jnp.broadcast_to(x[:, None], (8, cfg.hc, cfg.hidden))
    _, _, collapsed, pre = mhc.delayed_pre_jax(
        residual,
        x,
        fn,
        scale,
        base,
        jnp.zeros((8, cfg.hc)).at[:, 0].set(1.0),
        cfg.eps,
        cfg.hc_eps,
        cfg.hc_eps,
        2.0,
        cfg.sinkhorn_iters,
    )
    mix = jnp.einsum("tk,mk->tm", x.astype(jnp.float32), fn, precision=numerics.HIGHEST)
    values = x.astype(jnp.float32)
    square_sum = jnp.mean(values * values, -1, keepdims=True) * (cfg.hc * cfg.hidden)
    mixer = reference.hc_gates(cfg, mix, square_sum, scale, base)
    np.testing.assert_allclose(_np(mixer.pre), _np(pre), rtol=1e-6)
    _equal(collapsed, x)
    packed = mhc._pack_mix_weight(checkpoint["layers.3.hc_ffn_fn"])
    from vllm_torchtpu.megakernel.deepseek_v41.kernels.weights import pack_mix

    _equal(pack_mix(checkpoint["layers.3.hc_ffn_fn"]), packed)


def test_post_and_collapse_match_the_stock_twins(cfg):
    from vllm_torchtpu.models.vllm.deepseek_v41.common import mhc

    t, hc, h = 8, cfg.hc, cfg.hidden
    y = _bf16(11, (t, h))
    residual = _bf16(12, (t, hc, h))
    post = jax.random.uniform(jax.random.PRNGKey(13), (t, hc)) * 2
    comb = jax.random.uniform(jax.random.PRNGKey(14), (t, hc, hc))
    pre = jax.random.uniform(jax.random.PRNGKey(15), (t, hc))
    mixer = reference.Mixer(pre, post, comb)
    flat = residual.reshape(t, -1)
    stock_post = mhc._post_jax(y, flat, post, comb).reshape(t, hc, h)
    _equal(reference.sequential_post(y, residual, mixer), stock_post)
    exact = reference.fused_post(y, residual, mixer)
    np.testing.assert_allclose(_np(exact), _np(stock_post), rtol=8e-3, atol=1e-6)
    _equal(
        reference.collapse(residual, pre, balanced=True),
        numerics.bf16(mhc._collapse_flat(flat, pre)),
    )


def test_rope_matches_vllm_and_the_release():
    from types import SimpleNamespace

    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
        DeepseekScalingRotaryEmbedding,
    )

    cfg = Config()
    for compressed in (False, True):
        theta = cfg.compress_rope_theta if compressed else cfg.rope_theta
        original = cfg.rope_original if compressed else cfg.max_position
        factor = cfg.rope_factor if compressed else 1.0
        vllm_rope = SimpleNamespace(
            base=theta,
            rotary_dim=cfg.rope_dim,
            beta_fast=cfg.beta_fast,
            beta_slow=cfg.beta_slow,
            max_position_embeddings=original,
        )
        vllm_inv_freq = DeepseekScalingRotaryEmbedding._compute_inv_freq(
            vllm_rope, factor
        )
        assert np.array_equal(
            numerics.rope_inv_freq_formula(cfg, compressed), vllm_inv_freq.numpy()
        )
        # The stock bits (vLLM's formula evaluated on the TPU) are within 8 ulp.
        inv_freq = numerics.rope_inv_freq(cfg, compressed)
        ulps = inv_freq.view(np.int32) - vllm_inv_freq.numpy().view(np.int32)
        assert np.abs(ulps).max() <= 8
        table = numerics.rope_table(cfg, compressed, 70000)
        positions = [0, 1, 4095, 65535, 69999]
        angles = torch.einsum(
            "i,j -> ij",
            torch.tensor(positions, dtype=torch.float32),
            torch.from_numpy(inv_freq),
        )
        vllm_rows = torch.cat((angles.cos(), angles.sin()), -1)
        np.testing.assert_allclose(table[positions], vllm_rows.numpy(), atol=2e-7)
        freqs = oracle.precompute_freqs_cis(
            cfg.rope_dim,
            8192,
            cfg.rope_original if compressed else 0,
            theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        )
        np.testing.assert_allclose(
            table[:8192, : cfg.rope_dim // 2], freqs.real.numpy(), atol=2e-3
        )
        x = _bf16(16, (5, 3, 128))
        positions = [3, 99, 1000, 4000, 8000]
        rows = jnp.concatenate(
            (jnp.asarray(freqs.real.numpy()), jnp.asarray(freqs.imag.numpy())), -1
        )[jnp.asarray(positions)]
        got = numerics.rotate(x, rows[:, None])
        expected = oracle.apply_rotary_emb(_t(x), freqs[positions])
        np.testing.assert_allclose(_np(got), expected.numpy(), atol=1e-5)
        back = numerics.rotate(got, rows[:, None], inverse=True)
        np.testing.assert_allclose(_np(back), _np(x), atol=1e-5)


def test_mhc_gates_match_the_release(cfg):
    mix = jax.random.normal(jax.random.PRNGKey(17), (8, cfg.mix)) * 20
    square_sum = jnp.full((8, 1), float(cfg.hc * cfg.hidden))
    scale = jnp.asarray([0.1, 0.05, 0.2])
    base = jax.random.normal(jax.random.PRNGKey(18), (cfg.mix,)) * 3
    mixer = reference.hc_gates(cfg, mix, square_sum, scale, base)
    pre, post, comb = oracle.hc_split_sinkhorn(
        _t(mix), _t(scale), _t(base), cfg.hc, cfg.sinkhorn_iters, cfg.hc_eps
    )
    for a, b in zip(mixer, (pre, post, comb)):
        np.testing.assert_allclose(_np(a), b.numpy(), rtol=1e-5, atol=1e-6)


def test_selection_matches_the_release(cfg):
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(6, 300)).astype(np.float32)
    lengths = np.asarray([0, 1, 31, 32, 130, 300])
    masked = np.where(np.arange(300) < lengths[:, None], scores, -np.inf)
    published = reference.candidate_blocks(
        cfg, jnp.asarray(masked), jnp.asarray(lengths)
    )
    for row in range(6):
        keep = oracle.select_candidate_blocks(
            torch.from_numpy(masked[row]), int(lengths[row]), cfg.candidate_blocks, 8
        )
        blocks = np.repeat(np.asarray(published[row]), 8)[:300]
        assert np.array_equal(blocks, keep.numpy())
        restricted = np.where(blocks, masked[row], -np.inf)
        ids = np.asarray(
            reference.top_k_ids(jnp.asarray(restricted[None]), cfg.index_topk)
        )[0]
        expected = oracle.topk_indices(
            torch.from_numpy(restricted), int(lengths[row]), cfg.index_topk
        ).numpy()
        expected = np.sort(expected[expected >= 0])
        assert np.array_equal(ids[ids >= 0], expected)
        assert (ids[len(expected) :] == -1).all()


def test_index_scores_match_the_release():
    rng = np.random.default_rng(1)
    q8 = numerics.e4m3(jnp.asarray(rng.normal(size=(3, 32, 128)) * 50))
    keys = numerics.e4m3(jnp.asarray(rng.normal(size=(200, 128)) * 50))
    key_scale = jnp.exp2(jnp.asarray(rng.integers(-12, -6, 200), jnp.float32))
    w = numerics.bf16(jnp.asarray(rng.normal(size=(3, 32)) * 1e-3)).astype(jnp.float32)
    got = reference.index_scores(q8, w, keys, key_scale)
    expected = oracle.index_scores(_t(q8), _t(keys * key_scale[:, None]), _t(w))
    scale = float(np.abs(expected.numpy()).max())
    np.testing.assert_allclose(_np(got), expected.numpy(), rtol=0, atol=2e-2 * scale)


def test_engram_hashes_match_the_release(cfg, token_map):
    rng = np.random.default_rng(2)
    history = rng.integers(0, cfg.vocab, (3, 12))
    for start in (0, 1, 2, 3, 9):
        rows = 12 - start if start < 9 else 3
        tokens = history[:, start : start + rows]
        before = np.full((3, 3), -1)
        for s in range(1, 4):
            if start - s >= 0:
                before[:, 3 - s] = history[:, start - s]
        got = reference.engram_hashes(
            cfg,
            token_map,
            jnp.asarray(tokens, jnp.int32),
            jnp.asarray(before, jnp.int32),
        )
        compressed = torch.from_numpy(np.asarray(token_map))[
            torch.from_numpy(history[:, : start + rows])
        ]
        expected = oracle.ngram_hashes(
            compressed,
            start,
            oracle.engram_primes(
                cfg.engram_layers, cfg.engram_ngram, cfg.engram_heads, cfg.engram_vocab
            ),
            oracle.hash_multipliers(
                cfg.engram_layers, cfg.engram_ngram, cfg.engram_compressed_vocab
            ),
            int(token_map[cfg.engram_pad_token]),
            cfg.engram_ngram,
        )
        assert np.array_equal(
            np.asarray(got), expected.permute(2, 0, 1, 3).reshape(2, -1, 24).numpy()
        )


def test_engram_gate_matches_the_release(cfg, stock):
    p = "layers.14.engram."
    ids = jax.random.randint(jax.random.PRNGKey(19), (6, cfg.engram_columns), 0, 100)
    residual = _bf16(20, (6, cfg.hc, cfg.hidden), 0.5)
    got, gate = reference.engram(cfg, stock, p, residual, ids)
    rows = numerics.dequant_fp8_rows(
        stock[p + "embed.weight"][ids], stock[p + "embed.scale"][ids]
    )
    kv = numerics.fp8_linear(
        rows.reshape(6, -1), stock[p + "wkv.weight"], stock[p + "wkv.weight_scale"]
    )
    expected, expected_gate = oracle.engram_gate(
        _t(residual),
        _t(kv),
        torch.eye(kv.shape[-1]),
        _t(stock[p + "q_weight"]),
        _t(stock[p + "k_weight"]),
        cfg.eps,
        cfg.hc,
        cfg.hidden,
    )
    np.testing.assert_allclose(_np(gate), expected_gate.numpy(), rtol=1e-5)
    np.testing.assert_allclose(_np(got), expected.float().numpy(), rtol=1e-2, atol=1e-2)


def test_compressor_matches_the_release(cfg):
    rows = jax.random.normal(jax.random.PRNGKey(21), (10, 1024))
    norm = _bf16(22, (512,), 0.1) + 0.5
    got = caches.compress(rows[1::2], rows[0::2], norm, cfg.eps)
    for round_pooled, tolerance in ((False, 0), (True, 1e-2)):
        expected = oracle.compress_prefill(_t(rows), _t(norm), cfg.eps, 2, round_pooled)
        np.testing.assert_allclose(
            _np(got), expected.float().numpy(), rtol=tolerance, atol=tolerance
        )


def test_attention_matches_the_release():
    heads = 4
    q = _bf16(23, (3, heads, 512))
    kv = _bf16(24, (40, 512))
    sink = jax.random.normal(jax.random.PRNGKey(25), (heads,)) * 0.3
    ids = jnp.asarray([[0, 1, 2, 3, -1], [5, 6, 39, -1, -1], [-1, -1, -1, -1, -1]])
    valid = ids >= 0
    got = reference.sparse_attention(
        q, kv[jnp.maximum(ids, 0)], valid, None, None, None, sink, 512**-0.5
    )
    expected = oracle.sparse_attn(
        _t(q), _t(kv), _t(sink), torch.from_numpy(np.asarray(ids)), 512**-0.5
    )
    np.testing.assert_allclose(_np(got), expected.float().numpy(), rtol=2e-2, atol=5e-3)
    assert not np.any(_np(got[2]))


def test_router_and_expert_semantics_match_the_release(cfg, checkpoint):
    p = "layers.9.ffn."
    x = _bf16(26, (8, cfg.hidden), 0.2)
    weight, bias = checkpoint[p + "gate.weight"], checkpoint[p + "gate.bias"]
    logits = numerics.linear(x, weight)
    ids, picked = reference.select_experts(
        numerics.sqrt_softplus(logits), bias, cfg.top_k
    )
    expected_weights, expected_ids = oracle.gate(
        _t(x), _t(weight), _t(bias), cfg.top_k, 1.0
    )
    assert np.array_equal(np.asarray(ids), expected_ids.numpy())
    np.testing.assert_allclose(_np(picked), expected_weights.numpy(), rtol=1e-6)
