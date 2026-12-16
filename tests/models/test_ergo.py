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
"""CPU-runnable unit tests for Amazon Ergo onboarding on TPU."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_torchtpu.model_loader_patches import (
    _contiguous_expert_slice,
    _stacked_expert_byte_slice,
)


def test_contiguous_expert_slice() -> None:
    assert _contiguous_expert_slice(set()) is None
    assert _contiguous_expert_slice({0, 1, 2, 3}) == (0, 4)
    assert _contiguous_expert_slice({16, 17, 18, 19}) == (16, 20)
    assert _contiguous_expert_slice({0, 2, 3}) is None


def test_stacked_expert_byte_slice_ep16_and_ep32() -> None:
    # Ergo-mxfp8 up_proj: [256, 4096, 8192] F8_E4M3 (1 byte/elem = 8,589,934,592 B)
    full_bytes = 256 * 4096 * 8192
    meta = SimpleNamespace(
        name="layers.1.feed_forward.up_proj",
        shape=[256, 4096, 8192],
    )
    # EP=16 rank 3 -> experts [48, 64)
    res = _stacked_expert_byte_slice(meta, full_bytes, (48, 64))
    assert res is not None
    lead, kept, trail, sliced = res
    row_bytes = 4096 * 8192
    assert lead == 48 * row_bytes
    assert kept == 16 * row_bytes
    assert trail == (256 - 64) * row_bytes
    assert lead + kept + trail == full_bytes
    assert sliced.shape == [16, 4096, 8192]
    # Original metadata is not mutated.
    assert meta.shape == [256, 4096, 8192]

    # EP=32 rank 0 -> experts [0, 8) on expert_output_norm.scale [256, 8192] F32
    norm_meta = SimpleNamespace(
        name="layers.1.feed_forward.expert_output_norm.scale",
        shape=(256, 8192),
    )
    norm_bytes = 256 * 8192 * 4
    res2 = _stacked_expert_byte_slice(norm_meta, norm_bytes, (0, 8))
    assert res2 is not None
    lead2, kept2, trail2, sliced2 = res2
    assert lead2 == 0
    assert kept2 == 8 * 8192 * 4
    assert trail2 == 248 * 8192 * 4
    assert sliced2.shape == (8, 8192)

    # Non-Ergo tensor and full-range slice are untouched.
    dense_meta = SimpleNamespace(
        name="layers.1.attention.wqkv.weight",
        shape=[10240, 8192],
    )
    assert _stacked_expert_byte_slice(dense_meta, 10240 * 8192 * 2, (0, 16)) is None
    assert _stacked_expert_byte_slice(meta, full_bytes, (0, 256)) is None


def test_ergo_hf_config_predicates() -> None:
    pytest.importorskip("transformers")
    from vllm_torchtpu.models.ergo.hf_config import ErgoConfig

    cfg = ErgoConfig(
        hidden_size=8192,
        num_hidden_layers=64,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        global_attention_every_n_layers=4,
        local_attention_window=512,
        num_experts=256,
        num_experts_per_tok=8,
        num_dense_blocks=1,
    )
    assert cfg.model_type == "ergo"
    assert cfg.head_dtype == "float32"
    # Every 4th layer (1-indexed: 3, 7, ..., 63) is global NoPE; others local SWA.
    global_layers = [i for i in range(64) if not cfg.is_local_layer(i)]
    assert global_layers == list(range(3, 64, 4))
    assert not cfg.is_moe_layer(0)
    assert all(cfg.is_moe_layer(i) for i in range(1, 64))


def test_ergo_residual_norm_preserving_stability() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo.layers import ErgoResidual

    scales = torch.tensor(
        [-50.0, -10.0, -1.0, 0.0, 0.5, 0.999, 1.0, 5.0, 20.0, 50.0],
        dtype=torch.float32,
    )
    res = ErgoResidual(len(scales))
    res.scale.data.copy_(scales)
    res.process_weights_after_loading()

    assert torch.isfinite(res.branch_coefficient).all()
    assert torch.isfinite(res.residual_coefficient).all()
    norm_sq = res.branch_coefficient.square() + res.residual_coefficient.square()
    torch.testing.assert_close(norm_sq, torch.ones_like(norm_sq), atol=1e-6, rtol=1e-6)


def test_ergo_residual_norm_matches_upstream_bf16_rounding() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo.layers import ergo_residual_norm

    torch.default_generator.manual_seed(0)
    t, h = 4, 128
    eps = 1e-12
    branch = torch.randn(t, h, dtype=torch.bfloat16)
    shared = torch.randn(t, h, dtype=torch.bfloat16)
    shared_scale = torch.randn(h, dtype=torch.float32)
    residual = torch.randn(t, h, dtype=torch.float32)
    post_w = torch.randn(h, dtype=torch.float32)
    b_coef = torch.full((h,), 0.6, dtype=torch.float32)
    r_coef = torch.full((h,), 0.8, dtype=torch.float32)
    next_w = torch.randn(h, dtype=torch.float32)

    res_out, next_in = ergo_residual_norm(
        branch,
        residual,
        post_w,
        b_coef,
        r_coef,
        next_w,
        eps,
        shared=shared,
        shared_scale=shared_scale,
    )

    # Step-by-step reference matching vllm/models/ergo/nvidia/ops/norm.py
    s = shared.float()
    s_rms = torch.sqrt((s * s).sum(dim=-1, keepdim=True) / h + eps)
    s_norm = (s / s_rms * shared_scale).to(torch.bfloat16).float()
    b = (branch.float() + s_norm).to(torch.bfloat16).float()
    b_rstd = torch.rsqrt((b * b).sum(dim=-1, keepdim=True) / h + eps)
    b_post = b * b_rstd * post_w
    ref_res = b_coef * b_post + r_coef * residual
    ref_rstd = torch.rsqrt((ref_res * ref_res).sum(dim=-1, keepdim=True) / h + eps)
    ref_next = (ref_res * ref_rstd * next_w).to(torch.bfloat16)

    torch.testing.assert_close(res_out, ref_res, atol=1e-6, rtol=1e-6)
    assert torch.equal(next_in, ref_next)


def test_ergo_post_expert_finalize_and_ep_equivalence() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo.layers import ergo_post_expert_finalize

    torch.default_generator.manual_seed(42)
    tokens, topk, hidden, num_experts = 5, 4, 64, 16
    eps = 1e-12
    rows = torch.randn(tokens, topk, hidden, dtype=torch.bfloat16)
    scales = torch.randn(num_experts, hidden, dtype=torch.float32)
    topk_ids = torch.randint(0, num_experts, (tokens, topk), dtype=torch.int32)
    topk_weights = torch.rand(tokens, topk, dtype=torch.float32)

    # Full non-EP output.
    full = ergo_post_expert_finalize(
        rows, scales, topk_weights, topk_ids, eps, round_routes=True
    )

    # Reference scalar loop matching upstream _post_expert_finalize_loop_kernel.
    ref = torch.zeros(tokens, hidden, dtype=torch.float32)
    for t in range(tokens):
        for k in range(topk):
            e = int(topk_ids[t, k])
            x = rows[t, k].float()
            y = x * torch.rsqrt((x * x).mean() + eps) * scales[e]
            y = y.to(torch.bfloat16).float()
            ref[t] += y * topk_weights[t, k]
    torch.testing.assert_close(full, ref, atol=1e-5, rtol=1e-5)

    # EP=4 equivalence: sum of 4 disjoint rank partials equals non-EP output.
    ep_size = 4
    per_rank = num_experts // ep_size
    ep_sum = torch.zeros_like(full)
    for rank in range(ep_size):
        start = rank * per_rank
        local_scales = scales[start : start + per_rank]
        owned = (topk_ids >= start) & (topk_ids < start + per_rank)
        masked_rows = rows.masked_fill(~owned.unsqueeze(-1), 0)
        partial = ergo_post_expert_finalize(
            masked_rows,
            local_scales,
            topk_weights,
            topk_ids,
            eps,
            experts_start=torch.tensor(start, dtype=torch.int32),
            round_routes=True,
        )
        ep_sum += partial
    torch.testing.assert_close(ep_sum, full, atol=1e-5, rtol=1e-5)


def test_ergo_cpu_reference_relu2_mxfp8_and_requant() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.layers.adapter.quantization.mxfp8 import (
        _requantize_mxfp8_weight,
        _to_gmm_scale,
    )
    from vllm_torchtpu.layers.core.quantization import (
        dequantize_tensor,
        e8m0_to_fp32_bits,
        quantize_tensor,
    )
    from vllm_torchtpu.models.ergo.layers import selected_ergo_expert_outputs_cpu

    torch.default_generator.manual_seed(7)
    # Verify UE8M0 bit decoding edge cases.
    u8 = torch.tensor([0, 126, 127, 128, 254], dtype=torch.uint8)
    decoded = e8m0_to_fp32_bits(u8)
    expected = torch.tensor([2.0**-127, 0.5, 1.0, 2.0, 2.0**127], dtype=torch.float32)
    torch.testing.assert_close(decoded, expected, atol=0.0, rtol=0.0)

    # Verify MXFP8 block-32 CPU expert rows against explicit BF16 dequant.
    num_experts, hidden, inter, tokens, topk = 4, 128, 64, 3, 2
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2], [1, 3], [2, 0]], dtype=torch.int32)
    w1_f = torch.randn(num_experts, inter, hidden, dtype=torch.float32)
    w2_f = torch.randn(num_experts, hidden, inter, dtype=torch.float32)
    w1_q, w1_s_u8 = quantize_tensor(
        w1_f, torch.float8_e4m3fn, axis=-1, block_size=32, use_ue8m0=True
    )
    w2_q, w2_s_u8 = quantize_tensor(
        w2_f, torch.float8_e4m3fn, axis=-1, block_size=32, use_ue8m0=True
    )

    # Checkpoint layout vs K-major processed layout must match.
    rows_ckpt = selected_ergo_expert_outputs_cpu(x, ids, w1_q, w2_q, w1_s_u8, w2_s_u8)
    w1_kmajor = w1_q.transpose(1, 2).contiguous()
    w2_kmajor = w2_q.transpose(1, 2).contiguous()
    w1_s_4d = _to_gmm_scale(e8m0_to_fp32_bits(w1_s_u8))
    w2_s_4d = _to_gmm_scale(e8m0_to_fp32_bits(w2_s_u8))
    rows_kmajor = selected_ergo_expert_outputs_cpu(
        x, ids, w1_kmajor, w2_kmajor, w1_s_4d, w2_s_4d
    )
    torch.testing.assert_close(rows_ckpt, rows_kmajor, atol=0.0, rtol=0.0)

    # Requantize block-32 -> block-128 preserves shape and stays close.
    w1_req, s1_req = _requantize_mxfp8_weight(w1_q, e8m0_to_fp32_bits(w1_s_u8), 128)
    assert w1_req.shape == (num_experts, hidden, inter)
    assert s1_req.shape == (num_experts, hidden // 128, 1, inter)
    w1_orig_deq = dequantize_tensor(
        w1_q, e8m0_to_fp32_bits(w1_s_u8), axis=-1, out_dtype=torch.float32
    ).transpose(1, 2)
    w1_req_deq = dequantize_tensor(
        w1_req, s1_req.squeeze(2), axis=1, out_dtype=torch.float32
    )
    cos = torch.nn.functional.cosine_similarity(
        w1_orig_deq.flatten(), w1_req_deq.flatten(), dim=0
    )
    assert float(cos) > 0.99


def test_ergo_weights_mapper_and_transpose_in_out() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from vllm_torchtpu.models.ergo.model import ErgoForCausalLM

    mapper = ErgoForCausalLM.hf_to_vllm_mapper
    cases = {
        "tok_embeddings.weight": "model.embed_tokens.weight",
        "norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
        "layers.0.attention.wqkv.weight": "model.layers.0.attention.wqkv.weight",
        "layers.1.feed_forward.gate_kernel": "model.layers.1.feed_forward.gate.weight",
        "layers.1.feed_forward.shared_up_proj": (
            "model.layers.1.feed_forward.shared_up_proj.weight"
        ),
        "layers.1.feed_forward.shared_down_proj": (
            "model.layers.1.feed_forward.shared_down_proj.weight"
        ),
        "layers.1.feed_forward.expert_output_norm.scale": (
            "model.layers.1.feed_forward.expert_output_norm.scale"
        ),
        "layers.1.feed_forward.up_proj": "model.layers.1.feed_forward.up_proj",
        "layers.1.feed_forward.up_proj_scale": (
            "model.layers.1.feed_forward.up_proj_scale"
        ),
    }
    for src, expected in cases.items():
        assert mapper._map_name(src) == expected

    sample = [
        ("layers.1.feed_forward.gate_kernel", torch.zeros(8, 4)),
        ("layers.1.feed_forward.shared_up_proj", torch.zeros(8, 16)),
        ("layers.1.feed_forward.shared_down_proj", torch.zeros(16, 8)),
        ("layers.1.attention.wo.weight", torch.zeros(8, 8)),
    ]
    out = dict(ErgoForCausalLM._transpose_in_out(sample))
    assert out["layers.1.feed_forward.gate_kernel"].shape == (4, 8)
    assert out["layers.1.feed_forward.shared_up_proj"].shape == (16, 8)
    assert out["layers.1.feed_forward.shared_down_proj"].shape == (8, 16)
    assert out["layers.1.attention.wo.weight"].shape == (8, 8)


def test_pack_unpack_ergo_dp_moe_inputs() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo.layers import (
        pack_ergo_dp_moe_inputs,
        unpack_ergo_dp_moe_inputs,
    )

    torch.default_generator.manual_seed(123)
    dp_size, t_local, hidden, top_k = 4, 7, 256, 8
    xs = [torch.randn(t_local, hidden, dtype=torch.bfloat16) for _ in range(dp_size)]
    ws = [torch.rand(t_local, top_k, dtype=torch.float32) * 2.5 for _ in range(dp_size)]
    # Zero out a padded token row to verify exact zero preservation.
    ws[2][-1].zero_()
    ws[0][0, 0] = 1e-5
    ids_list = [
        torch.randint(0, 256, (t_local, top_k), dtype=torch.int32)
        for _ in range(dp_size)
    ]
    # Also exercise wider signed 16-bit IDs (up to 32767 and -1).
    ids_list[1][0, 0] = 0
    ids_list[1][0, 1] = 255
    ids_list[1][0, 2] = 256
    ids_list[1][0, 3] = 32767
    ids_list[1][0, 4] = -1

    packed_ranks = [
        pack_ergo_dp_moe_inputs(x, w, i) for x, w, i in zip(xs, ws, ids_list)
    ]
    # Simulate DP all_gather along dim=0.
    gathered = torch.cat(packed_ranks, dim=0)
    assert gathered.dtype == torch.bfloat16
    assert gathered.shape == (dp_size * t_local, hidden + 5 * top_k)

    got_x, got_w, got_ids = unpack_ergo_dp_moe_inputs(gathered, hidden, top_k)
    ref_x = torch.cat(xs, dim=0)
    ref_w = torch.cat(ws, dim=0)
    ref_ids = torch.cat(ids_list, dim=0)

    assert torch.equal(got_x, ref_x)
    assert torch.equal(got_ids, ref_ids)
    assert torch.equal(got_w[2 * t_local + t_local - 1], torch.zeros(top_k))
    torch.testing.assert_close(got_w, ref_w, atol=1e-6, rtol=1e-6)


def test_ergo_bf16_combine_and_packed_tp_all_reduce_equivalence() -> None:
    torch = pytest.importorskip("torch")

    torch.default_generator.manual_seed(99)
    dp_size, tp_size, t_local, hidden = 4, 8, 6, 128
    t_global = dp_size * t_local

    # Per-(dp, tp) routed partial outputs [T_global, H] and shared partials [T_local, H].
    routed_partials = torch.randn(
        dp_size, tp_size, t_global, hidden, dtype=torch.bfloat16
    )
    shared_partials = torch.randn(
        dp_size, tp_size, t_local, hidden, dtype=torch.bfloat16
    )

    # Baseline: FP32 DP reduce_scatter + separate FP32 routed TP AR + separate BF16 shared TP AR.
    base_routed_dp = routed_partials.float().sum(dim=0)  # [tp, t_global, H]
    base_routed_dp = base_routed_dp.reshape(tp_size, dp_size, t_local, hidden)
    base_routed = base_routed_dp.sum(dim=0).to(torch.bfloat16)  # [dp, t_local, H]
    base_shared = shared_partials.sum(dim=1)  # [dp, t_local, H]

    # N2.3: BF16 DP reduce_scatter + packed cat([routed, shared], dim=0) single TP AR.
    rs_bf16 = routed_partials.sum(dim=0).reshape(tp_size, dp_size, t_local, hidden)
    packed_out = []
    for d in range(dp_size):
        per_tp = [
            torch.cat([rs_bf16[r, d], shared_partials[d, r]], dim=0)
            for r in range(tp_size)
        ]
        reduced = torch.stack(per_tp, dim=0).sum(dim=0)
        r_out, s_out = reduced.split(t_local, dim=0)
        packed_out.append((r_out, s_out))
    got_routed = torch.stack([p[0] for p in packed_out], dim=0)
    got_shared = torch.stack([p[1] for p in packed_out], dim=0)

    assert torch.equal(got_shared, base_shared)
    cos = torch.nn.functional.cosine_similarity(
        got_routed.float().flatten(), base_routed.float().flatten(), dim=0
    )
    assert float(cos) > 0.9999


def test_expert_major_rms_norm_parity_ep1_ep32_empty_and_padded() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        _expert_major_rms_norm_jax,
        _prefix_relu2,
        prepare_routed_gmm_inputs,
    )
    from vllm_torchtpu.models.ergo.layers import ergo_post_expert_finalize

    def _run_sorted_expert_pipeline(
        x_jnp,
        w1_jnp,
        w2_jnp,
        scale_jnp,
        weights_jnp,
        ids_jnp,
        *,
        experts_start: int | None,
        skip_padded_tokens: bool,
        eps: float,
    ):
        num_tokens, topk = ids_jnp.shape
        local_e = w1_jnp.shape[0]
        if experts_start is not None:
            local_ids = ids_jnp - experts_start
            valid = (local_ids >= 0) & (local_ids < local_e)
            w_masked = jnp.where(valid, weights_jnp, 0.0)
            ids_masked = jnp.where(valid, local_ids, -1)
            use_ep = True
        else:
            w_masked = weights_jnp
            ids_masked = ids_jnp
            use_ep = False

        (
            x_sorted,
            group_sizes,
            argsort_revert,
            topk_weights_flat,
            valid_mask,
            _,
        ) = prepare_routed_gmm_inputs(
            x_jnp,
            ids_masked,
            w_masked,
            local_num_experts=local_e,
            topk=topk,
            use_ep=use_ep,
            use_sparse_core=False,
            skip_padded_tokens=skip_padded_tokens,
        )
        # Simulate grouped GEMM1 -> ReLU^2 -> grouped GEMM2 on valid prefix,
        # injecting NaNs in the uninitialized tail rows past valid_count.
        m = x_sorted.shape[0]
        group_ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
        valid_count = int(group_ends[-1])
        row_idx = jnp.arange(m, dtype=jnp.int32)
        e_of_row = jnp.clip(
            jnp.searchsorted(group_ends, row_idx, side="right"), 0, local_e - 1
        )

        # Row-wise matmul matching gmm1 / gmm2 for valid prefix, NaN tail.
        gmm1 = jnp.einsum("mh,mhi->mi", x_sorted.astype(jnp.float32), w1_jnp[e_of_row].astype(jnp.float32)).astype(jnp.bfloat16)
        if valid_count < m:
            gmm1 = gmm1.at[valid_count:].set(jnp.nan)
        act = _prefix_relu2(gmm1, group_sizes)
        gmm2 = jnp.einsum("mi,mih->mh", act.astype(jnp.float32), w2_jnp[e_of_row].astype(jnp.float32)).astype(jnp.bfloat16)
        if valid_count < m:
            gmm2 = gmm2.at[valid_count:].set(jnp.nan)

        normed = _expert_major_rms_norm_jax(gmm2, scale_jnp, group_sizes, eps)
        token_hidden = normed[argsort_revert].reshape((num_tokens, topk, -1))
        token_hidden = token_hidden * topk_weights_flat.reshape((num_tokens, topk, 1))
        token_hidden = jnp.where(
            valid_mask.reshape((num_tokens, topk, 1)), token_hidden, 0.0
        )
        return token_hidden.sum(axis=1).astype(jnp.bfloat16)

    torch.default_generator.manual_seed(2026)
    eps = 1e-12

    # Case 1: EP=1 small decode (T=1, T=4) and prefill (T=32) + padded tokens.
    for num_tokens, pad_tail in [(1, 0), (4, 1), (32, 5)]:
        num_experts, topk, hidden, inter = 16, 4, 64, 32
        x_t = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
        w1_t = torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.1
        w2_t = torch.randn(num_experts, inter, hidden, dtype=torch.bfloat16) * 0.1
        scales_t = torch.randn(num_experts, hidden, dtype=torch.float32)
        ids_t = torch.randint(0, num_experts, (num_tokens, topk), dtype=torch.int32)
        # Force some empty experts (never selected).
        ids_t = torch.where(ids_t == 3, torch.zeros_like(ids_t), ids_t)
        weights_t = torch.rand(num_tokens, topk, dtype=torch.float32) + 0.05
        if pad_tail > 0:
            weights_t[-pad_tail:].zero_()

        # Reference: return_rows + ergo_post_expert_finalize.
        up_ref = torch.einsum(
            "th,tkhi->tki", x_t.float(), w1_t[ids_t.long()].float()
        ).to(torch.bfloat16)
        act_ref = torch.relu(up_ref.float()).square().to(torch.bfloat16)
        rows_ref = torch.einsum(
            "tki,tkih->tkh", act_ref.float(), w2_t[ids_t.long()].float()
        ).to(torch.bfloat16)
        ref_out = ergo_post_expert_finalize(
            rows_ref, scales_t, weights_t, ids_t, eps, round_routes=True, out_dtype=torch.bfloat16
        )

        got_jnp = _run_sorted_expert_pipeline(
            jnp.asarray(x_t.float().numpy(), dtype=jnp.bfloat16),
            jnp.asarray(w1_t.float().numpy(), dtype=jnp.bfloat16),
            jnp.asarray(w2_t.float().numpy(), dtype=jnp.bfloat16),
            jnp.asarray(scales_t.numpy(), dtype=jnp.float32),
            jnp.asarray(weights_t.numpy(), dtype=jnp.float32),
            jnp.asarray(ids_t.numpy(), dtype=jnp.int32),
            experts_start=None,
            skip_padded_tokens=pad_tail > 0,
            eps=eps,
        )
        got_t = torch.from_numpy(
            jax.device_get(got_jnp.astype(jnp.float32)).copy()
        ).to(torch.bfloat16)
        assert torch.isfinite(got_t).all()
        if pad_tail > 0:
            assert torch.equal(got_t[-pad_tail:], torch.zeros_like(got_t[-pad_tail:]))
        torch.testing.assert_close(got_t, ref_out, atol=2e-2, rtol=2e-2)

    # Case 2: EP=32 (256 experts, 8 local experts/rank, topk=8) with empty ranks & experts.
    ep_size, local_e, topk, num_tokens, hidden, inter = 32, 8, 8, 12, 64, 32
    num_experts = ep_size * local_e
    x_t = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
    w1_t = torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.1
    w2_t = torch.randn(num_experts, inter, hidden, dtype=torch.bfloat16) * 0.1
    scales_t = torch.randn(num_experts, hidden, dtype=torch.float32)
    # Route only into a subset of experts so several EP ranks have valid_count == 0.
    ids_t = torch.randint(0, 128, (num_tokens, topk), dtype=torch.int32)
    weights_t = torch.rand(num_tokens, topk, dtype=torch.float32) + 0.05
    weights_t[-2:].zero_()  # padded tail tokens

    up_ref = torch.einsum(
        "th,tkhi->tki", x_t.float(), w1_t[ids_t.long()].float()
    ).to(torch.bfloat16)
    act_ref = torch.relu(up_ref.float()).square().to(torch.bfloat16)
    rows_ref = torch.einsum(
        "tki,tkih->tkh", act_ref.float(), w2_t[ids_t.long()].float()
    ).to(torch.bfloat16)
    ref_ep = ergo_post_expert_finalize(
        rows_ref, scales_t, weights_t, ids_t, eps, round_routes=True, out_dtype=torch.float32
    )

    x_jnp = jnp.asarray(x_t.float().numpy(), dtype=jnp.bfloat16)
    w_jnp = jnp.asarray(weights_t.numpy(), dtype=jnp.float32)
    ids_jnp = jnp.asarray(ids_t.numpy(), dtype=jnp.int32)
    ep_sum = jnp.zeros((num_tokens, hidden), dtype=jnp.float32)
    for rank in range(ep_size):
        start = rank * local_e
        partial = _run_sorted_expert_pipeline(
            x_jnp,
            jnp.asarray(w1_t[start : start + local_e].float().numpy(), dtype=jnp.bfloat16),
            jnp.asarray(w2_t[start : start + local_e].float().numpy(), dtype=jnp.bfloat16),
            jnp.asarray(scales_t[start : start + local_e].numpy(), dtype=jnp.float32),
            w_jnp,
            ids_jnp,
            experts_start=start,
            skip_padded_tokens=True,
            eps=eps,
        )
        ep_sum = ep_sum + partial.astype(jnp.float32)

    got_ep = torch.from_numpy(jax.device_get(ep_sum).copy())
    assert torch.isfinite(got_ep).all()
    assert torch.equal(got_ep[-2:], torch.zeros_like(got_ep[-2:]))
    cos = torch.nn.functional.cosine_similarity(
        got_ep[:-2].flatten(), ref_ep[:-2].flatten(), dim=0
    )
    assert float(cos) > 0.9999


def test_expert_major_rms_norm_pallas_body_and_tpu7x_lowering() -> None:
    import functools

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        _expert_major_rms_norm_jax,
        _prefix_relu2,
        _prefix_relu2_pipeline_body,
        _rms_norm_pipeline_body,
        expert_major_rms_norm,
    )

    # 1. Execute Pallas kernel bodies directly via interpret=True on CPU and
    #    prove bit-exact parity with pure-JAX reference across edge cases.
    key = jax.random.PRNGKey(7)
    cases = [
        ("all_empty", 32, 256, [0, 0, 0, 0], 16, 128),
        ("single_expert_multi_block", 64, 256, [48, 0, 0, 0], 16, 128),
        ("mixed_empty_and_partial", 64, 256, [0, 5, 0, 0, 13, 0, 1, 0], 16, 128),
        ("exact_boundaries", 64, 256, [16, 16, 0, 16], 16, 128),
        ("ergo_8x8192", 128, 8192, [0, 19, 64, 0, 1, 11, 0, 7], 64, 1024),
    ]
    for name, m, h, gs, block_m, h_tile in cases:
        k1, k2, key = jax.random.split(key, 3)
        gs_arr = jnp.array(gs, dtype=jnp.int32)
        vc = int(gs_arr.sum())
        num_blocks = max(1, (vc + block_m - 1) // block_m)
        x = jax.random.normal(k1, (m, h), dtype=jnp.bfloat16)
        if vc < m:
            x = x.at[vc:].set(jnp.nan)
        scale = jax.random.normal(k2, (len(gs), h), dtype=jnp.float32)
        group_bounds = jnp.concatenate(
            [jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(gs_arr, dtype=jnp.int32)]
        )
        scale_3d = scale[:, None, :]

        def _norm_step(gb_ref, sc_ref, x_ref, y_ref):
            _rms_norm_pipeline_body(
                x_ref,
                y_ref,
                group_bounds_ref=gb_ref,
                scale_vmem_ref=sc_ref,
                num_experts=len(gs),
                hidden_size=h,
                block_m=block_m,
                h_tile=h_tile,
                eps=1e-12,
            )

        got = pl.pallas_call(
            _norm_step,
            out_shape=jax.ShapeDtypeStruct((num_blocks * block_m, h), jnp.bfloat16),
            grid=(num_blocks,),
            in_specs=[
                pl.BlockSpec(group_bounds.shape, lambda _: (0,)),
                pl.BlockSpec(scale_3d.shape, lambda _: (0, 0, 0)),
                pl.BlockSpec((block_m, h), lambda b: (b, 0)),
            ],
            out_specs=pl.BlockSpec((block_m, h), lambda b: (b, 0)),
            interpret=True,
        )(group_bounds, scale_3d, x[: num_blocks * block_m])

        ref = _expert_major_rms_norm_jax(x, scale, gs_arr, 1e-12)
        if vc > 0:
            assert jnp.all(jnp.isfinite(got[:vc])), f"{name}: non-finite in prefix"
            # Allow at most 1 BF16 ULP from FP32 tiled-vs-flat sum-of-squares order.
            got_bits = jax.lax.bitcast_convert_type(got[:vc], jnp.uint16).astype(jnp.int32)
            ref_bits = jax.lax.bitcast_convert_type(ref[:vc], jnp.uint16).astype(jnp.int32)
            assert int(jnp.max(jnp.abs(got_bits - ref_bits))) <= 1, (
                f"{name}: >1 BF16 ULP mismatch vs JAX ref"
            )

        # Also verify _prefix_relu2_pipeline_body via interpret=True.
        def _relu2_step(x_ref, y_ref):
            _prefix_relu2_pipeline_body(x_ref, y_ref, hidden_size=h, h_tile=h_tile)

        got_r2 = pl.pallas_call(
            _relu2_step,
            out_shape=jax.ShapeDtypeStruct((num_blocks * block_m, h), jnp.bfloat16),
            grid=(num_blocks,),
            in_specs=[pl.BlockSpec((block_m, h), lambda b: (b, 0))],
            out_specs=pl.BlockSpec((block_m, h), lambda b: (b, 0)),
            interpret=True,
        )(x[: num_blocks * block_m])
        if vc > 0:
            ref_r2 = jnp.square(jax.nn.relu(x[:vc].astype(jnp.float32))).astype(
                jnp.bfloat16
            )
            assert jnp.array_equal(got_r2[:vc], ref_r2), f"{name}: relu2 mismatch"

    # 2. Verify Mosaic TPU7x lowering for decode & prefill Ergo shapes.
    mesh = AbstractMesh(
        (1,),
        ("x",),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    norm_jit = jax.jit(functools.partial(expert_major_rms_norm, eps=1e-12))
    relu2_jit = jax.jit(_prefix_relu2)
    with use_abstract_mesh(mesh):
        for m in (16, 32, 2048, 262144):
            x_s = jax.ShapeDtypeStruct((m, 8192), jnp.bfloat16)
            sc_s = jax.ShapeDtypeStruct((8, 8192), jnp.float32)
            gs_s = jax.ShapeDtypeStruct((8,), jnp.int32)
            hlo = norm_jit.trace(x_s, sc_s, gs_s).lower(lowering_platforms=("tpu",)).as_text()
            assert "ergo_expert_major_rms_norm" in hlo

            r_s = jax.ShapeDtypeStruct((m, 4096), jnp.bfloat16)
            hlo_r2 = relu2_jit.trace(r_s, gs_s).lower(lowering_platforms=("tpu",)).as_text()
            assert "ergo_prefix_relu2" in hlo_r2


def test_ergo_quantize_on_load_prefixes_non_expert_only(monkeypatch) -> None:
    pytest.importorskip("torch")
    from vllm_torchtpu.layers.adapter.quantization.configs import (
        should_quantize_on_load,
    )

    monkeypatch.setenv(
        "QUANTIZE_ON_LOAD_PREFIXES",
        "wqkv,wo,shared_up_proj,shared_down_proj,feed_forward.up,feed_forward.down",
    )
    should_match = [
        "model.layers.0.attention.wqkv",
        "model.layers.0.attention.wo",
        "model.layers.0.feed_forward.up",
        "model.layers.0.feed_forward.down",
        "model.layers.1.attention.wqkv",
        "model.layers.1.attention.wo",
        "model.layers.1.feed_forward.shared_up_proj",
        "model.layers.1.feed_forward.shared_down_proj",
    ]
    should_skip = [
        "model.embed_tokens",
        "lm_head",
        "model.layers.1.feed_forward.gate",
        "model.layers.1.feed_forward.experts",
    ]
    for p in should_match:
        assert should_quantize_on_load(p), f"Expected FP8 quantize-on-load for {p}"
    for p in should_skip:
        assert not should_quantize_on_load(p), f"Must NOT quantize-on-load {p}"


def test_gmm_v2_compact_ue8m0_scale_tpu7x_lowering_and_decode() -> None:
    import functools

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2
    from vllm_torchtpu.layers.core.quantization import e8m0_to_fp32_bits

    # Verify all 256 UE8M0 byte values decode identically to e8m0_to_fp32_bits.
    u8_t = torch.arange(256, dtype=torch.uint8)
    ref_f32 = e8m0_to_fp32_bits(u8_t)

    u8_j = jnp.arange(256, dtype=jnp.uint8)
    u32_j = u8_j.astype(jnp.uint32)
    bits_j = jnp.where(
        u32_j == 0,
        jnp.uint32(1 << 22),
        jax.lax.shift_left(u32_j, jnp.uint32(23)),
    )
    got_f32 = torch.from_numpy(
        jax.device_get(jax.lax.bitcast_convert_type(bits_j, jnp.float32)).copy()
    )
    assert torch.equal(got_f32.view(torch.int32), ref_f32.view(torch.int32))

    # Verify TPU7x Mosaic lowering for Ergo w13 & w2 compact 3D uint8 UE8M0 scales.
    mesh = AbstractMesh(
        (1,),
        ("x",),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    fn = jax.jit(
        functools.partial(
            gmm_v2,
            rhs_bias=None,
            zero_initialize=False,
            fuse_act=None,
            preferred_element_type=jnp.bfloat16,
            maybe_quantize_lhs=True,
        )
    )
    with use_abstract_mesh(mesh):
        for k, n in ((8192, 4096), (4096, 8192)):
            for m in (8, 32, 2048, 262144):
                lhs = jax.ShapeDtypeStruct((m, k), jnp.bfloat16)
                rhs = jax.ShapeDtypeStruct((8, k, n), jnp.float8_e4m3fn)
                rhs_scale = jax.ShapeDtypeStruct((8, k // 32, n), jnp.uint8)
                gs = jax.ShapeDtypeStruct((8,), jnp.int32)
                go = jax.ShapeDtypeStruct((), jnp.int32)
                hlo = fn.trace(
                    lhs=lhs, rhs=rhs, group_sizes=gs, rhs_scale=rhs_scale, group_offset=go
                ).lower(lowering_platforms=("tpu",)).as_text()
                assert "gmm_v2" in hlo or len(hlo) > 10000

    # Also verify bit-exact fused relu2_no_mul VMEM epilogue + TPU7x Mosaic lowering.
    from vllm_torchtpu.kernels.megablox.gmm_v2 import apply_act_fn

    acc = jax.random.normal(jax.random.PRNGKey(1), (64, 256), dtype=jnp.float32) * 3.0
    got_r2 = apply_act_fn(acc, "relu2_no_mul").astype(jnp.bfloat16)
    ref_r2 = jnp.square(
        jax.nn.relu(acc.astype(jnp.bfloat16).astype(jnp.float32))
    ).astype(jnp.bfloat16)
    assert jnp.array_equal(got_r2, ref_r2)

    fn_relu2 = jax.jit(
        functools.partial(
            gmm_v2,
            rhs_bias=None,
            zero_initialize=False,
            fuse_act="relu2_no_mul",
            preferred_element_type=jnp.bfloat16,
            maybe_quantize_lhs=True,
        )
    )
    with use_abstract_mesh(mesh):
        for m in (8, 32, 2048, 262144):
            lhs = jax.ShapeDtypeStruct((m, 8192), jnp.bfloat16)
            rhs = jax.ShapeDtypeStruct((8, 8192, 4096), jnp.float8_e4m3fn)
            rhs_scale = jax.ShapeDtypeStruct((8, 256, 4096), jnp.uint8)
            gs = jax.ShapeDtypeStruct((8,), jnp.int32)
            go = jax.ShapeDtypeStruct((), jnp.int32)
            hlo = fn_relu2.trace(
                lhs=lhs, rhs=rhs, group_sizes=gs, rhs_scale=rhs_scale, group_offset=go
            ).lower(lowering_platforms=("tpu",)).as_text()
            assert "act_relu2_no_mul" in hlo


def test_fp8_online_quant_replaces_oversized_storage() -> None:
    """Online BF16->FP8 linear quantization must not alias into 2x BF16 storage."""
    import torch
    from vllm_torchtpu.layers.adapter.quantization.fp8 import (
        VllmFp8Config,
        VllmFp8LinearMethodTPU,
    )

    cfg = VllmFp8Config(
        is_checkpoint_fp8_serialized=False,
        activation_scheme="dynamic",
    )
    method = VllmFp8LinearMethodTPU(cfg, linear_config=None, prefix="test.linear")

    class _DummyLinear(torch.nn.Module):
        pass

    layer = _DummyLinear()
    sentinel_loader = lambda p, w: None  # noqa: E731
    param = torch.nn.Parameter(
        torch.randn(128, 256, dtype=torch.bfloat16), requires_grad=False
    )
    param.weight_loader = sentinel_loader  # type: ignore[attr-defined]
    layer.register_parameter("weight", param)

    method.process_weights_after_loading(layer)

    assert layer.weight.dtype == torch.float8_e4m3fn
    assert tuple(layer.weight.shape) == (256, 128)
    assert layer.weight._base is None
    assert layer.weight.untyped_storage().nbytes() == layer.weight.nbytes
    assert getattr(layer.weight, "weight_loader", None) is sentinel_loader
    assert layer.weight_scale.dtype == torch.float32
    assert layer.weight_scale._base is None
    assert layer.weight_scale.untyped_storage().nbytes() == layer.weight_scale.nbytes


def test_sparse_core_ragged_kernels_guard_zero_grid_tpu7x_lowering() -> None:
    """SparseCore ragged_gather_v2 & ragged_gather_reduce_v3 must guard grid=(0,)."""
    import inspect

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    from vllm_torchtpu.kernels.sparse_core import (
        ragged_gather_reduce_v3,
        ragged_gather_v2,
    )

    assert "@pl.when(num_blocks > 0)" in inspect.getsource(
        ragged_gather_v2.main_kernel_v2
    )
    assert "@pl.when(num_route_chunks > 0)" in inspect.getsource(
        ragged_gather_reduce_v3._main_kernel
    )

    mesh = AbstractMesh(
        (1,),
        ("x",),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    with use_abstract_mesh(mesh):
        for num_tokens in (64, 128, 2048):
            m = num_tokens * 8
            x_in = jax.ShapeDtypeStruct((num_tokens, 8192), jnp.bfloat16)
            idx = jax.ShapeDtypeStruct((m,), jnp.int32)
            start = jax.ShapeDtypeStruct((1,), jnp.int32)
            end = jax.ShapeDtypeStruct((1,), jnp.int32)
            hlo_g = (
                ragged_gather_v2.ragged_gather_v2.trace(x_in, idx, start, end)
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )
            assert "sc_ragged_gather_v2" in hlo_g

        # v3 triggers when 2 * M * H * 2B >= 0.6 * 64MB -> M >= 1229 (e.g. 2048 tokens)
        m_v3 = 2048 * 8
        x_v3 = jax.ShapeDtypeStruct((m_v3, 8192), jnp.bfloat16)
        idx_v3 = jax.ShapeDtypeStruct((m_v3,), jnp.int32)
        w_v3 = jax.ShapeDtypeStruct((m_v3,), jnp.float32)
        mask_v3 = jax.ShapeDtypeStruct((m_v3,), jnp.bool_)
        hlo_r = (
            ragged_gather_reduce_v3.ragged_gather_reduce.trace(
                x_v3, idx_v3, w_v3, mask_v3, reduce_group_size=8
            )
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        assert "sc_ragged_gather_reduce_v3" in hlo_r


def test_pack_unpack_ergo_dp_moe_inputs_fp8() -> None:
    """Block-128 FP8 DP all-gather packing cuts wire bytes ~49% with exact routing."""
    import torch
    from vllm_torchtpu.models.ergo.layers import (
        pack_ergo_dp_moe_inputs,
        pack_ergo_dp_moe_inputs_fp8,
        unpack_ergo_dp_moe_inputs_fp8,
    )

    torch.default_generator.manual_seed(17)
    t_local, hidden, top_k = 32, 8192, 8
    x = torch.randn(t_local, hidden, dtype=torch.bfloat16)
    # Inject 50x outlier channels in two blocks to verify block-128 isolation.
    x[:, 7] *= 50.0
    x[:, 4099] *= -40.0
    weights = torch.rand(t_local, top_k, dtype=torch.float32) * 2.5
    weights[-3:].zero_()
    ids = torch.randint(0, 256, (t_local, top_k), dtype=torch.int32)
    ids[-1, 0] = -1

    bf16_packed = pack_ergo_dp_moe_inputs(x, weights, ids)
    x_i8, meta_bf16 = pack_ergo_dp_moe_inputs_fp8(x, weights, ids, block_size=128)
    fp8_bytes = x_i8.nbytes + meta_bf16.nbytes
    assert fp8_bytes < bf16_packed.nbytes * 0.52

    # Simulate DP=4 all-gather along dim 0.
    x_out, w_out, ids_out = unpack_ergo_dp_moe_inputs_fp8(
        x_i8.repeat(4, 1),
        meta_bf16.repeat(4, 1),
        hidden,
        top_k,
        x.dtype,
        block_size=128,
    )
    assert x_out.shape == (t_local * 4, hidden)
    assert x_out.dtype == torch.bfloat16
    assert torch.equal(w_out[:t_local], weights)
    assert torch.equal(ids_out[:t_local], ids)
    cos = torch.nn.functional.cosine_similarity(
        x_out[:t_local].float().flatten(), x.float().flatten(), dim=0
    )
    assert float(cos) > 0.998


def test_gmm_v2_mxfp4_compact_ue8m0_tpu7x_lowering() -> None:
    """MXFP4 native float4_e2m1fn + compact 3D uint8 UE8M0 lowers on TPU7x."""
    import functools

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    from vllm_torchtpu.kernels.megablox.gmm_v2 import (
        TileSizes,
        gmm_v2,
        make_gmm_configs,
    )

    mesh = AbstractMesh(
        (1,),
        ("x",),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    with use_abstract_mesh(mesh):
        # Verify discriminator: MXFP4 (block-32, no global_scale) -> e8m0=True,
        # NVFP4 (block-16, with global_scale) -> e8m0=False.
        lhs_s = jax.ShapeDtypeStruct((32, 8192), jnp.bfloat16)
        rhs_s = jax.ShapeDtypeStruct((8, 8192, 4096), jnp.float4_e2m1fn)
        gs_s = jax.ShapeDtypeStruct((8,), jnp.int32)
        go_s = jax.ShapeDtypeStruct((1,), jnp.int32)
        mxfp4_scale = jax.ShapeDtypeStruct((8, 256, 4096), jnp.uint8)
        nvfp4_scale = jax.ShapeDtypeStruct((8, 512, 4096), jnp.uint8)
        nvfp4_gscale = jax.ShapeDtypeStruct((8, 1, 4096), jnp.float32)
        tiles = TileSizes(tile_m=32, tile_k=1024, tile_n=1024, bucket_base=32)

        cfg_mx = make_gmm_configs(
            lhs_s,
            rhs_s,
            mxfp4_scale,
            None,
            gs_s,
            go_s,
            tile_info=tiles,
            vmem_limit_bytes=32 * 1024 * 1024,
            out_dtype=jnp.bfloat16,
            acc_dtype=jnp.float32,
            maybe_quantize_lhs=False,
            zero_initialize=False,
        )
        assert cfg_mx.rhs_cfgs.has_compact_scale is True
        assert cfg_mx.rhs_cfgs.compact_scale_is_e8m0 is True

        cfg_nv = make_gmm_configs(
            lhs_s,
            rhs_s,
            nvfp4_scale,
            None,
            gs_s,
            go_s,
            tile_info=tiles,
            vmem_limit_bytes=32 * 1024 * 1024,
            out_dtype=jnp.bfloat16,
            acc_dtype=jnp.float32,
            maybe_quantize_lhs=False,
            zero_initialize=False,
            rhs_global_scale=nvfp4_gscale,
        )
        assert cfg_nv.rhs_cfgs.has_compact_scale is True
        assert cfg_nv.rhs_cfgs.compact_scale_is_e8m0 is False

        # Verify TPU7x Mosaic lowering for Ergo MXFP4 w13 (fused relu2_no_mul) & w2.
        for k, n, act in ((8192, 4096, "relu2_no_mul"), (4096, 8192, None)):
            fn = jax.jit(
                functools.partial(
                    gmm_v2,
                    rhs_bias=None,
                    zero_initialize=False,
                    fuse_act=act,
                    preferred_element_type=jnp.bfloat16,
                    maybe_quantize_lhs=False,
                )
            )
            for m in (8, 32, 2048, 262144):
                lhs = jax.ShapeDtypeStruct((m, k), jnp.bfloat16)
                rhs = jax.ShapeDtypeStruct((8, k, n), jnp.float4_e2m1fn)
                rhs_scale = jax.ShapeDtypeStruct((8, k // 32, n), jnp.uint8)
                gs = jax.ShapeDtypeStruct((8,), jnp.int32)
                go = jax.ShapeDtypeStruct((), jnp.int32)
                hlo = fn.trace(
                    lhs=lhs,
                    rhs=rhs,
                    group_sizes=gs,
                    rhs_scale=rhs_scale,
                    group_offset=go,
                ).lower(lowering_platforms=("tpu",)).as_text()
                assert "gmm_v2" in hlo or len(hlo) > 10000
                if act is not None:
                    assert f"act_{act}" in hlo


def test_ergo_non_ep_tp_packed_rows_shared_ar_equivalence() -> None:
    """Non-EP TP=32 packed [rows_flat, shared] AR is bit-exact with separate ARs."""
    import torch

    torch.default_generator.manual_seed(23)
    tp, tokens, top_k, hidden = 4, 8, 8, 128
    rows_partials = [
        torch.randn(tokens, top_k, hidden, dtype=torch.bfloat16) for _ in range(tp)
    ]
    shared_partials = [
        torch.randn(tokens, hidden, dtype=torch.bfloat16) for _ in range(tp)
    ]

    # Reference: separate TP all-reduce on rows and shared.
    ref_rows = torch.stack(rows_partials, dim=0).sum(dim=0)
    ref_shared = torch.stack(shared_partials, dim=0).sum(dim=0)

    # Packed: single TP all-reduce on cat([rows_flat, shared], dim=0).
    packed_partials = [
        torch.cat([r.reshape(-1, hidden), s], dim=0).contiguous()
        for r, s in zip(rows_partials, shared_partials)
    ]
    packed_sum = torch.stack(packed_partials, dim=0).sum(dim=0)
    got_rows_flat, got_shared = packed_sum.split([tokens * top_k, tokens], dim=0)
    got_rows = got_rows_flat.reshape(tokens, top_k, hidden)

    assert torch.equal(got_rows, ref_rows)
    assert torch.equal(got_shared, ref_shared)


def test_ergo_small_batch_vmem_moe_parity_and_tpu7x_lowering() -> None:
    """Ergo small-batch VMEM MoE matches reference and lowers on TPU7x for MXFP8 & MXFP4."""
    import functools

    import torch

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    from vllm_torchtpu.layers.core.fused_moe_gmm import ergo_small_batch_vmem_moe
    from vllm_torchtpu.layers.core.quantization import e8m0_to_fp32_bits
    from vllm_torchtpu.models.ergo.layers import (
        ergo_post_expert_finalize,
        selected_ergo_expert_outputs_cpu,
    )

    # 1. Numerical parity via interpret=True on CPU (including empty experts,
    #    non-local -1 IDs, padded zero-weight tail tokens, and inter=2048 so
    #    n_blocks=2 exercises cross-expert double-buffered prefetching).
    torch.default_generator.manual_seed(31)
    t_tokens, h, inter, e_local, top_k = 9, 1024, 2048, 4, 4
    eps = 1e-12
    x_t = torch.randn(t_tokens, h, dtype=torch.bfloat16) * 0.5
    w1_fp8_t = (torch.randn(e_local, h, inter) * 0.2).to(torch.float8_e4m3fn)
    w2_fp8_t = (torch.randn(e_local, inter, h) * 0.2).to(torch.float8_e4m3fn)
    s1_u8_t = torch.randint(122, 129, (e_local, h // 32, inter), dtype=torch.uint8)
    s2_u8_t = torch.randint(122, 129, (e_local, inter // 32, h), dtype=torch.uint8)
    norm_s_t = torch.randn(e_local, h, dtype=torch.float32) * 0.3 + 1.0

    # Mix local [0, e_local) and non-local (-1) IDs; expert 2 unused; last 2 padded.
    ids_t = torch.tensor(
        [
            [0, -1, 3, -1],
            [-1, -1, -1, -1],
            [1, 0, -1, 3],
            [3, -1, -1, 1],
            [0, 1, -1, -1],
            [-1, 3, -1, -1],
            [1, -1, 0, -1],
            [0, 1, 3, -1],
            [0, 1, 3, -1],
        ],
        dtype=torch.int32,
    )
    w_t = torch.rand(t_tokens, top_k, dtype=torch.float32)
    w_t = w_t * (ids_t >= 0).float()
    w_t[-2:].zero_()

    # CPU reference using selected_ergo_expert_outputs_cpu + ergo_post_expert_finalize.
    owned = ids_t >= 0
    safe_ids = ids_t.clamp(0, e_local - 1)
    rows_ref = selected_ergo_expert_outputs_cpu(
        x_t, safe_ids, w1_fp8_t, w2_fp8_t, s1_u8_t, s2_u8_t
    ).masked_fill(~owned[..., None], 0)
    ref_out = ergo_post_expert_finalize(
        rows_ref, norm_s_t, w_t, ids_t, eps, round_routes=True, out_dtype=torch.bfloat16
    )

    got_j = ergo_small_batch_vmem_moe(
        jnp.asarray(x_t.float().numpy(), dtype=jnp.bfloat16),
        jnp.asarray(w1_fp8_t.float().numpy(), dtype=jnp.float8_e4m3fn),
        jnp.asarray(w2_fp8_t.float().numpy(), dtype=jnp.float8_e4m3fn),
        jnp.asarray(s1_u8_t.numpy(), dtype=jnp.uint8),
        jnp.asarray(s2_u8_t.numpy(), dtype=jnp.uint8),
        jnp.asarray(w_t.numpy(), dtype=jnp.float32),
        jnp.asarray(ids_t.numpy(), dtype=jnp.int32),
        jnp.asarray(norm_s_t.numpy(), dtype=jnp.float32),
        eps,
        interpret=True,
    )
    got_t = torch.from_numpy(jax.device_get(got_j.astype(jnp.float32)).copy()).to(
        torch.bfloat16
    )
    assert torch.isfinite(got_t).all()
    assert torch.equal(got_t[-2:], torch.zeros_like(got_t[-2:]))
    assert torch.equal(got_t[1], torch.zeros_like(got_t[1]))
    cos = float(
        torch.nn.functional.cosine_similarity(
            got_t[:-2].float().flatten(), ref_out[:-2].float().flatten(), dim=0
        )
    )
    assert cos > 0.9999

    # 2. Verify TPU7x Mosaic lowering for full Ergo shapes (H=8192, I=4096, E=8)
    #    on BOTH MXFP8 (float8_e4m3fn) and MXFP4 (float4_e2m1fn) for T=1, 8, 9, 16.
    mesh = AbstractMesh(
        (1,),
        ("x",),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    fn = jax.jit(functools.partial(ergo_small_batch_vmem_moe, eps=1e-12))
    with use_abstract_mesh(mesh):
        for w_dtype in (jnp.float8_e4m3fn, jnp.float4_e2m1fn):
            for t in (1, 8, 9, 16):
                hlo = (
                    fn.trace(
                        jax.ShapeDtypeStruct((t, 8192), jnp.bfloat16),
                        jax.ShapeDtypeStruct((8, 8192, 4096), w_dtype),
                        jax.ShapeDtypeStruct((8, 4096, 8192), w_dtype),
                        jax.ShapeDtypeStruct((8, 256, 4096), jnp.uint8),
                        jax.ShapeDtypeStruct((8, 128, 8192), jnp.uint8),
                        jax.ShapeDtypeStruct((t, 8), jnp.float32),
                        jax.ShapeDtypeStruct((t, 8), jnp.int32),
                        jax.ShapeDtypeStruct((8, 8192), jnp.float32),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .as_text()
                )
                assert "ergo_small_batch_vmem_moe_e8_h8192_i4096" in hlo


def test_ergo_expert_placement_strided_and_json_parity(tmp_path) -> None:
    """Strided & JSON ERGO_EXPERT_PLACEMENT match linear EP output identically."""
    import json

    import torch

    from vllm_torchtpu.models.ergo.layers import (
        ergo_post_expert_finalize,
        resolve_ergo_expert_placement,
        selected_ergo_expert_outputs_cpu,
    )

    torch.default_generator.manual_seed(41)
    num_experts, ep_size, local_n = 16, 4, 4
    tokens, hidden, inter, top_k = 6, 64, 32, 4
    eps = 1e-12

    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    gate_w = torch.randn(num_experts, hidden, dtype=torch.bfloat16) * 0.5
    router_bias = torch.randn(num_experts, dtype=torch.float32) * 0.1
    w1 = torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.2
    w2 = torch.randn(num_experts, inter, hidden, dtype=torch.bfloat16) * 0.2
    norm_s = torch.randn(num_experts, hidden, dtype=torch.float32) * 0.3 + 1.0

    def _run_ep(slot_order: tuple[int, ...] | None) -> torch.Tensor:
        if slot_order is None:
            perm = list(range(num_experts))
        else:
            perm = list(slot_order)
        perm_t = torch.tensor(perm, dtype=torch.long)
        gw = gate_w.index_select(0, perm_t)
        rb = router_bias.index_select(0, perm_t)

        logits = torch.matmul(x.float(), gw.float().t())
        scores = torch.sigmoid(logits)
        _, top_ids = torch.topk(scores + rb, k=top_k, dim=-1)
        top_w = scores.gather(1, top_ids)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True) * 2.0

        total = torch.zeros(tokens, hidden, dtype=torch.float32)
        for r in range(ep_size):
            start = r * local_n
            local_orig = perm_t[start : start + local_n]
            local_ids = top_ids - start
            owned = (local_ids >= 0) & (local_ids < local_n)
            rows = selected_ergo_expert_outputs_cpu(
                x,
                local_ids.clamp(0, local_n - 1),
                w1.index_select(0, local_orig),
                w2.index_select(0, local_orig),
            ).masked_fill(~owned[..., None], 0)
            total += ergo_post_expert_finalize(
                rows,
                norm_s.index_select(0, local_orig),
                top_w,
                top_ids.to(torch.int32),
                eps,
                experts_start=start,
                round_routes=True,
                out_dtype=torch.float32,
            )
        return total

    ref = _run_ep(None)

    strided = resolve_ergo_expert_placement(num_experts, ep_size, 1, spec="strided")
    assert strided is not None and len(strided) == num_experts
    assert set(strided) == set(range(num_experts))
    # Rank 0 gets [0, 4, 8, 12]
    assert strided[:local_n] == (0, 4, 8, 12)
    got_strided = _run_ep(strided)
    assert torch.allclose(got_strided, ref, atol=1e-5, rtol=1e-5)

    # Custom JSON placement table
    ranks_table = [
        [15, 2, 9, 4],
        [1, 14, 7, 10],
        [13, 0, 11, 6],
        [3, 12, 5, 8],
    ]
    json_path = tmp_path / "placement.json"
    json_path.write_text(
        json.dumps({"experts": num_experts, "shards": ep_size, "layers": {"3": ranks_table}})
    )
    assert resolve_ergo_expert_placement(num_experts, ep_size, 1, spec=str(json_path)) is None
    custom = resolve_ergo_expert_placement(num_experts, ep_size, 3, spec=str(json_path))
    assert custom == tuple(e for r in ranks_table for e in r)
    got_custom = _run_ep(custom)
    assert torch.allclose(got_custom, ref, atol=1e-5, rtol=1e-5)


def test_ergo_direct_tp_ar_spec_and_fold_geometry() -> None:
    """Row-folded direct TP AR supports Ergo H=8192 at TP=8 & TP=32 on TPU7x."""
    jax = pytest.importorskip("jax")
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce

    mesh = AbstractMesh(
        (1,),
        ("x",),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    with use_abstract_mesh(mesh):
        for n_ranks, expected_fold_rows in ((8, 2), (32, 8)):
            for m in (16, 32):
                spec = all_reduce.make_spec(n_ranks, m, 8192)
                assert spec.fold is True
                assert spec.fold_rows == expected_fold_rows
                assert spec.chunk == 8192 // n_ranks
                assert all_reduce.standalone(spec) is not None


def test_ergo_orthogonal_replica_tables_and_assignment() -> None:
    """Orthogonal replica shifts form bijections and 2-pass assignment partitions exactly."""
    import random

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        assign_replicated_experts_jax,
        build_ergo_replica_owners,
        build_ergo_replica_shifts,
    )

    for e_tot, ep, r_cnt in (
        (256, 32, 2),
        (256, 32, 3),
        (256, 64, 2),
        (256, 64, 3),
        (16, 4, 2),
        (12, 4, 3),
    ):
        n_prim = e_tot // ep
        shifts = build_ergo_replica_shifts(e_tot, ep, r_cnt)
        owners = build_ergo_replica_owners(e_tot, ep, r_cnt)
        assert len(shifts) == r_cnt and all(len(row) == n_prim for row in shifts)
        assert shifts[0] == (0,) * n_prim
        for e in range(e_tot):
            assert len(set(owners[e])) == r_cnt
            assert owners[e][0] == e // n_prim
        # Every rank holds n_prim * r_cnt distinct global experts matching the inverse formula.
        for r in range(ep):
            expected = [
                ((r - shifts[k][j]) % ep) * n_prim + j
                for k in range(r_cnt)
                for j in range(n_prim)
            ]
            assert len(set(expected)) == n_prim * r_cnt
            for k in range(r_cnt):
                for j in range(n_prim):
                    e = expected[k * n_prim + j]
                    assert owners[e][k] == r
        # Zero 2-cycles for R=2 on EP=32 and EP=64 (no pair of experts shares the same 2 ranks).
        if r_cnt == 2 and ep in (32, 64):
            edge_sets = [frozenset(owners[e]) for e in range(e_tot)]
            assert len(set(edge_sets)) == e_tot

    # Exact partition invariant + load-balance check on EP=32, R=2 (act=39 & empty).
    ep, e_tot, r_cnt = 32, 256, 2
    n_prim = e_tot // ep
    shifts = build_ergo_replica_shifts(e_tot, ep, r_cnt)
    owners = jnp.asarray(build_ergo_replica_owners(e_tot, ep, r_cnt), dtype=jnp.int32)
    assign_all = jax.jit(
        jax.vmap(
            lambda r, ga: assign_replicated_experts_jax(
                ga, owners, r, ep_size=ep, n_prim=n_prim
            ),
            in_axes=(0, None),
        )
    )
    ranks = jnp.arange(ep, dtype=jnp.int32)

    # Empty batch -> zero assigned slots on every rank.
    la_zero = jax.device_get(assign_all(ranks, jnp.zeros((e_tot,), dtype=jnp.int32)))
    assert int(la_zero.sum()) == 0

    # Skewed batch where primary ranks 0..4 hold 30 of 39 active experts!
    rng = random.Random(19)
    act_list = list(range(30)) + sorted(rng.sample(range(30, e_tot), 9))
    ga = jnp.zeros((e_tot,), dtype=jnp.int32).at[jnp.asarray(act_list)].set(1)
    la = jax.device_get(assign_all(ranks, ga))
    seen_counts = [0] * e_tot
    for r in range(ep):
        for k in range(r_cnt):
            for j in range(n_prim):
                if la[r, k * n_prim + j]:
                    e = ((r - shifts[k][j]) % ep) * n_prim + j
                    seen_counts[e] += 1
    for e in range(e_tot):
        assert seen_counts[e] == (1 if e in act_list else 0)
    assert int(la.sum(axis=1).max()) <= 3  # primary baseline had max_load = 8!


def test_ergo_replicated_vmem_moe_interpret_parity() -> None:
    """In-kernel 2-pass SMEM replicated VMEM MoE matches R=1 across all EP ranks."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        build_ergo_replica_shifts,
        ergo_small_batch_vmem_moe,
    )

    ep, n_prim, h, inter, t_tok, top_k = 4, 2, 128, 128, 9, 2
    e_tot = ep * n_prim
    key = jax.random.PRNGKey(101)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    x = (jax.random.normal(k1, (t_tok, h)) * 0.5).astype(jnp.bfloat16)
    w1 = jax.random.normal(k2, (e_tot, h, inter)).astype(jnp.float8_e4m3fn)
    w2 = jax.random.normal(k3, (e_tot, inter, h)).astype(jnp.float8_e4m3fn)
    s1 = jax.random.randint(k4, (e_tot, h // 32, inter), 124, 129, dtype=jnp.uint8)
    s2 = jax.random.randint(k5, (e_tot, inter // 32, h), 124, 129, dtype=jnp.uint8)
    ns = (jax.random.normal(k6, (e_tot, h)) * 0.2 + 1.0).astype(jnp.float32)

    # Skewed ids + padded tail tokens + invalid id.
    ids = jnp.array(
        [[0, 1], [0, 2], [1, 3], [0, 1], [4, 5], [1, 7], [6, 0], [2, 3], [-1, 0]],
        dtype=jnp.int32,
    )
    weights = jnp.array(
        [
            [0.6, 0.4],
            [0.7, 0.3],
            [0.5, 0.5],
            [0.8, 0.2],
            [0.4, 0.6],
            [0.3, 0.7],
            [0.9, 0.1],
            [0.0, 0.0],  # padded token
            [0.5, 0.5],  # slot 0 invalid -1
        ],
        dtype=jnp.float32,
    )

    # R=1 reference summed across all EP ranks (in fp32 for exact cross-rank comparison).
    ref_sum = jnp.zeros((t_tok, h), dtype=jnp.float32)
    for r in range(ep):
        sl = slice(r * n_prim, (r + 1) * n_prim)
        local_ids = ids - r * n_prim
        part = ergo_small_batch_vmem_moe(
            x, w1[sl], w2[sl], s1[sl], s2[sl], weights, local_ids, ns[sl], 1e-12,
            interpret=True,
        )
        ref_sum = ref_sum + part.astype(jnp.float32)

    for r_cnt in (2, 3):  # R=3 has E_local=6 (tests norm_scale_2d sublane padding to 8!)
        shifts = build_ergo_replica_shifts(e_tot, ep, r_cnt)
        got_sum = jnp.zeros((t_tok, h), dtype=jnp.float32)
        for r in range(ep):
            idx = jnp.asarray(
                [
                    ((r - shifts[k][j]) % ep) * n_prim + j
                    for k in range(r_cnt)
                    for j in range(n_prim)
                ],
                dtype=jnp.int32,
            )
            part = ergo_small_batch_vmem_moe(
                x,
                w1[idx],
                w2[idx],
                s1[idx],
                s2[idx],
                weights,
                ids,
                ns[idx],
                1e-12,
                interpret=True,
                ep_num_replicas=r_cnt,
                ep_size=ep,
                my_ep_rank=jnp.int32(r),
            )
            got_sum = got_sum + part.astype(jnp.float32)
        assert bool(jnp.all(jnp.isfinite(got_sum)))
        assert float(jnp.max(jnp.abs(got_sum[7]))) == 0.0
        rel = float(
            jnp.linalg.norm(got_sum - ref_sum)
            / jnp.maximum(jnp.linalg.norm(ref_sum), 1e-6)
        )
        assert rel < 1e-2, f"R={r_cnt} rel_diff={rel:.4e}"

    # All-padded empty batch under R=2 returns exact zeros.
    zero_w = jnp.zeros_like(weights)
    shifts2 = build_ergo_replica_shifts(e_tot, ep, 2)
    idx0 = jnp.asarray(
        [((0 - shifts2[k][j]) % ep) * n_prim + j for k in range(2) for j in range(n_prim)],
        dtype=jnp.int32,
    )
    out_zero = ergo_small_batch_vmem_moe(
        x, w1[idx0], w2[idx0], s1[idx0], s2[idx0], zero_w, ids, ns[idx0], 1e-12,
        interpret=True, ep_num_replicas=2, ep_size=ep, my_ep_rank=jnp.int32(0),
    )
    assert float(jnp.max(jnp.abs(out_zero))) == 0.0


def test_ergo_mxfp4_promote_to_kmajor_fp8_bit_exact_and_w8a8_lowering() -> None:
    """MXFP4 -> E4M3 FP8 promotion is bit-exact for UE8M0 spread <= 13 & triggers W8A8."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    from vllm_torchtpu.kernels.megablox.gmm_v2 import make_gmm_configs
    from vllm_torchtpu.layers.core.fused_moe_gmm import promote_mxfp4_to_kmajor_fp8

    k1, k2 = jax.random.split(jax.random.PRNGKey(7))
    e, n, k = 2, 128, 1024
    w_u8 = jax.random.randint(k1, (e, n, k // 2), 0, 256, dtype=jnp.uint8)
    # Realistic + extreme exponent spread up to 13 (Ergo real max is <= 8).
    s_u8 = jax.random.randint(k2, (e, n, k // 32), 116, 130, dtype=jnp.uint8)
    # Include an all-zero-exponent row (UE8M0=0 -> 2^-127).
    s_u8 = s_u8.at[0, 0, :].set(0)

    fp4 = jax.lax.bitcast_convert_type(w_u8, jnp.float4_e2m1fn).reshape(e, n, k).astype(jnp.float32)
    s_f32 = jnp.ldexp(jnp.float32(1.0), s_u8.astype(jnp.int32) - 127)
    ref = jnp.swapaxes((fp4.reshape(e, n, k // 32, 32) * s_f32[..., None]).reshape(e, n, k), -1, -2)

    for blk in (-1, 512, 256):
        w_fp8, sc = promote_mxfp4_to_kmajor_fp8(w_u8, s_u8, block=blk)
        expected_nb = 1 if blk <= 0 else k // blk
        assert w_fp8.dtype == jnp.float8_e4m3fn
        assert w_fp8.shape == (e, k, n)
        assert sc.dtype == jnp.float32
        assert sc.shape == (e, expected_nb, 1, n)
        rec = (
            w_fp8.astype(jnp.float32).reshape(e, expected_nb, k // expected_nb, n) * sc
        ).reshape(e, k, n)
        assert bool(jnp.array_equal(rec, ref)), f"Not bit-exact for block={blk}"

    # Verify gmm_v2 selects native W8A8 (E4M3 LHS quant + dequantize_after_matmul) on TPU7x!
    mesh = AbstractMesh(
        (1,), ("x",), abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu")
    )
    with use_abstract_mesh(mesh):
        lhs = jax.ShapeDtypeStruct((2048, 8192), jnp.bfloat16)
        rhs = jax.ShapeDtypeStruct((8, 8192, 4096), jnp.float8_e4m3fn)
        sc_pc = jax.ShapeDtypeStruct((8, 1, 1, 4096), jnp.float32)
        gs = jax.ShapeDtypeStruct((8,), jnp.int32)
        go = jax.ShapeDtypeStruct((1,), jnp.int32)
        cfg = make_gmm_configs(
            lhs, rhs, sc_pc, None, gs, go,
            vmem_limit_bytes=int(64 * 1024 * 1024 * 0.9),
            out_dtype=jnp.bfloat16,
            acc_dtype=None,
            maybe_quantize_lhs=True,
            zero_initialize=False,
            fuse_act="relu2_no_mul",
            tile_info=__import__(
                "vllm_torchtpu.kernels.megablox.gmm_v2", fromlist=["calculate_tiling"]
            ).calculate_tiling,
        )
        assert cfg.rhs_cfgs.should_dequantize_after_matmul is True
        assert cfg.lhs_cfgs.quant_dtype == jnp.float8_e4m3fn


def test_ergo_mxfp4_promote_layer_selector(monkeypatch) -> None:
    """ERGO_MXFP4_PROMOTE_FP8_LAYERS supports all/off/even/odd/N/ranges/lists."""
    from vllm_torchtpu.layers.adapter.quantization.mxfp4 import (
        _should_promote_layer_fp8,
    )

    cases = [
        ("", "model.layers.1.mlp.experts", True),
        ("all", "model.layers.63.mlp.experts", True),
        ("0", "model.layers.1.mlp.experts", False),
        ("off", "model.layers.1.mlp.experts", False),
        ("none", "model.layers.1.mlp.experts", False),
        ("32", "model.layers.1.mlp.experts", True),
        ("32", "model.layers.32.mlp.experts", True),
        ("32", "model.layers.33.mlp.experts", False),
        ("even", "model.layers.2.mlp.experts", True),
        ("even", "model.layers.3.mlp.experts", False),
        ("odd", "model.layers.3.mlp.experts", True),
        ("1-4,10,60:63", "model.layers.4.mlp.experts", True),
        ("1-4,10,60:63", "model.layers.5.mlp.experts", False),
        ("1-4,10,60:63", "model.layers.10.mlp.experts", True),
        ("1-4,10,60:63", "model.layers.62.mlp.experts", True),
    ]
    for spec, prefix, expected in cases:
        monkeypatch.setenv("ERGO_MXFP4_PROMOTE_FP8_LAYERS", spec)
        assert _should_promote_layer_fp8(prefix) is expected, (spec, prefix)


def test_ergo_gmm_v2_expected_m_eff_m_stream_dequant() -> None:
    """expected_m sets Dimensions.eff_m for avg_g heuristics without clipping size_m."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    from vllm_torchtpu.kernels.megablox.gmm_v2 import (
        _stream_dequant_config,
        calculate_tiling,
        make_gmm_configs,
    )

    mesh = AbstractMesh(
        (1,), ("x",), abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu")
    )
    with use_abstract_mesh(mesh):
        # Simulate RAGGED_A2A cap_factor=3: physical m=768, true expected_m=256 (avg_g=16 @ E=16).
        lhs = jax.ShapeDtypeStruct((768, 8192), jnp.bfloat16)
        rhs = jax.ShapeDtypeStruct((16, 8192, 4096), jnp.float4_e2m1fn)
        sc = jax.ShapeDtypeStruct((16, 256, 4096), jnp.uint8)
        gs = jax.ShapeDtypeStruct((16,), jnp.int32)
        go = jax.ShapeDtypeStruct((1,), jnp.int32)
        cfg = make_gmm_configs(
            lhs, rhs, sc, None, gs, go,
            vmem_limit_bytes=int(64 * 1024 * 1024 * 0.9),
            out_dtype=jnp.bfloat16,
            acc_dtype=None,
            maybe_quantize_lhs=False,
            zero_initialize=False,
            fuse_act="relu2_no_mul",
            tile_info=calculate_tiling,
            expected_m=256,
        )
        assert cfg.dims.size_m == 768
        assert cfg.dims.eff_m == 256
        assert cfg.tiles.bucket_base == 16
        stream = _stream_dequant_config(
            cfg.dims.eff_m,
            cfg.dims.size_group,
            cfg.dims.size_k,
            cfg.tiles.tile_k,
            cfg.tiles.tile_n,
            cfg.rhs_cfgs.quant_block_size,
            128,
            lhs_should_quantize=cfg.lhs_cfgs.should_quantize,
            rhs_dequant_before_matmul=cfg.rhs_cfgs.should_dequantize_before_matmul,
            has_compact_scale=cfg.rhs_cfgs.has_compact_scale,
        )
        assert stream is not None and stream[:2] == (2048, 512)


def test_ergo_no_local_e_ra2a_searchsorted_bit_exact() -> None:
    """searchsorted local_e reconstruction matches explicit ragged_all_to_all bit-for-bit."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    for grp_size, local_e, m_local, cap_factor in [(8, 16, 64, 3), (16, 16, 128, 2), (4, 8, 32, 1)]:
        cap = grp_size * m_local if cap_factor * m_local > grp_size * m_local else cap_factor * m_local
        key = jax.random.PRNGKey(grp_size * 100 + local_e + cap_factor)
        k1, k2, k3 = jax.random.split(key, 3)
        dst_slots = jax.random.randint(k1, (grp_size, m_local), 0, grp_size, dtype=jnp.int32)
        dst_es = jax.random.randint(k2, (grp_size, m_local), 0, local_e, dtype=jnp.int32)
        valids = jax.random.uniform(k3, (grp_size, m_local)) > 0.25
        # Make rank 0 completely idle (SKIP_PADDED=1 edge case).
        valids = valids.at[0, :].set(False)

        all_e_counts = []
        sorted_es_per_rank = []
        for r in range(grp_size):
            v = valids[r]
            pair_key = dst_slots[r] * local_e + dst_es[r]
            perm = jnp.argsort(jnp.where(v, pair_key, grp_size * local_e), stable=False)
            sorted_es_per_rank.append(dst_es[r][perm])
            c = (
                jnp.zeros((grp_size * local_e,), dtype=jnp.int32)
                .at[jnp.where(v, pair_key, 0)]
                .add(v.astype(jnp.int32))
                .reshape(grp_size, local_e)
            )
            all_e_counts.append(c)
        all_e_counts = jnp.stack(all_e_counts, axis=0)  # [grp, grp, local_e]
        all_send = jnp.sum(all_e_counts, axis=2, dtype=jnp.int32)
        all_in_off = jnp.cumsum(all_send, axis=1, dtype=jnp.int32) - all_send
        all_recv_off = jnp.minimum(
            jnp.cumsum(all_send, axis=0, dtype=jnp.int32) - all_send, jnp.int32(cap)
        )
        all_safe = jnp.maximum(jnp.int32(0), jnp.minimum(all_send, jnp.int32(cap) - all_recv_off))
        cap_iota = jnp.arange(cap, dtype=jnp.int32)

        for me in range(grp_size):
            # Reference explicit gather from each sender's sorted local_e buffer.
            ref = jnp.full((cap,), local_e, dtype=jnp.int32)
            for s in range(grp_size):
                sz = int(all_safe[s, me])
                if sz > 0:
                    io = int(all_in_off[s, me])
                    oo = int(all_recv_off[s, me])
                    ref = ref.at[oo : oo + sz].set(sorted_es_per_rank[s][io : io + sz])
            total_recv = jnp.sum(all_safe[:, me], dtype=jnp.int32)
            recv_valid = cap_iota < total_recv

            # New searchsorted reconstruction (exact expression from fused_moe_gmm.py).
            my_in_e = all_e_counts[:, me, :]
            in_e_start = jnp.cumsum(my_in_e, axis=1, dtype=jnp.int32) - my_in_e
            safe_in_e = jnp.maximum(
                jnp.int32(0), jnp.minimum(my_in_e, all_safe[:, me][:, None] - in_e_start)
            )
            ends_flat = jnp.cumsum(safe_in_e.reshape(-1), dtype=jnp.int32)
            got = jnp.where(
                recv_valid,
                jnp.searchsorted(ends_flat, cap_iota, side="right") % jnp.int32(local_e),
                local_e,
            )
            assert bool(jnp.array_equal(got, ref)), f"Mismatch on rank {me}"


def test_ergo_compute_logits_passthrough_with_greedy_top_tokens(monkeypatch) -> None:
    """compute_logits passes _verify_passthrough_compute_logits when TPU_GREEDY_TOP_TOKENS=1."""
    import torch
    from vllm_torchtpu.models.ergo.model import ErgoForCausalLM
    from vllm_torchtpu.runner.greedy_top_tokens import _verify_passthrough_compute_logits

    class _DummyModel(torch.nn.Module):
        def __init__(self, bf16_ag: bool):
            super().__init__()
            self.lm_head = torch.nn.Linear(16, 32, bias=False)
            self.logits_processor = torch.nn.Identity()
            self._bf16_lm_head_ag = bf16_ag
            self._tp_size = 16
            self._vocab_size = 32

        compute_logits = ErgoForCausalLM.compute_logits

    # Disabled (matches TPU_GREEDY_TOP_TOKENS=1 or tpu_vocab_parallel_sampling!=off) -> PASS.
    m_pass = _DummyModel(bf16_ag=False)
    assert _verify_passthrough_compute_logits(m_pass, m_pass) is True
    # Enabled (ERGO_BF16_LM_HEAD_AG=1 without greedy/vps guard) -> correctly rejected.
    m_custom = _DummyModel(bf16_ag=True)
    assert _verify_passthrough_compute_logits(m_custom, m_custom) is False


def test_ergo_dropless_while_loop_adversarial_skew() -> None:
    """Dropless multi-wave overflow logic drops 0 pairs under 100% adversarial skew."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    for grp_size, local_e, m_local, cap_factor, mode in [
        (16, 16, 64, 3, "all_to_rank0_expert0"),
        (16, 16, 64, 2, "mid_expert_boundary_split"),
        (8, 16, 32, 1, "skew_with_idle_ranks"),
        (8, 16, 32, 3, "all_empty"),
    ]:
        cap = cap_factor * m_local
        key = jax.random.PRNGKey(grp_size * 1000 + cap_factor)
        k1, k2, k3 = jax.random.split(key, 3)
        if mode == "all_to_rank0_expert0":
            dst_slots = jnp.zeros((grp_size, m_local), dtype=jnp.int32)
            dst_es = jnp.zeros((grp_size, m_local), dtype=jnp.int32)
            valids = jnp.ones((grp_size, m_local), dtype=jnp.bool_)
        elif mode == "mid_expert_boundary_split":
            dst_slots = jnp.zeros((grp_size, m_local), dtype=jnp.int32)
            dst_es = jax.random.randint(k2, (grp_size, m_local), 0, local_e, dtype=jnp.int32)
            valids = jnp.ones((grp_size, m_local), dtype=jnp.bool_)
        elif mode == "skew_with_idle_ranks":
            dst_slots = jnp.where(
                jax.random.uniform(k1, (grp_size, m_local)) < 0.85,
                jnp.int32(0),
                jax.random.randint(k1, (grp_size, m_local), 0, grp_size, dtype=jnp.int32),
            )
            dst_es = jax.random.randint(k2, (grp_size, m_local), 0, local_e, dtype=jnp.int32)
            valids = jax.random.uniform(k3, (grp_size, m_local)) > 0.2
            valids = valids.at[0, :].set(False).at[3, :].set(False)
        else:
            dst_slots = jnp.zeros((grp_size, m_local), dtype=jnp.int32)
            dst_es = jnp.zeros((grp_size, m_local), dtype=jnp.int32)
            valids = jnp.zeros((grp_size, m_local), dtype=jnp.bool_)

        # Unique payload per (sender, sorted_pos) to verify 0 dropped/corrupted pairs
        all_e_counts = []
        sorted_payloads = []
        sorted_es = []
        for s in range(grp_size):
            v = valids[s]
            pair_key = dst_slots[s] * local_e + dst_es[s]
            perm = jnp.argsort(jnp.where(v, pair_key, grp_size * local_e), stable=False)
            sorted_es.append(dst_es[s][perm])
            # Encode (sender, orig_idx, dst_e) uniquely
            raw_pay = (s * m_local + jnp.arange(m_local, dtype=jnp.int32)) * 1000 + dst_es[s] + 1
            sorted_payloads.append(jnp.where(v[perm], raw_pay[perm], 0))
            c = (
                jnp.zeros((grp_size * local_e,), dtype=jnp.int32)
                .at[jnp.where(v, pair_key, 0)]
                .add(v.astype(jnp.int32))
                .reshape(grp_size, local_e)
            )
            all_e_counts.append(c)
        all_e_counts = jnp.stack(all_e_counts, axis=0)
        all_send = jnp.sum(all_e_counts, axis=2, dtype=jnp.int32)
        all_in_off = jnp.cumsum(all_send, axis=1, dtype=jnp.int32) - all_send

        # Simulate lockstep while_loop across all grp_size ranks
        rem_in_off = all_in_off
        rem_send = all_send
        returned = [jnp.zeros((m_local,), dtype=jnp.int32) for _ in range(grp_size)]
        cap_iota = jnp.arange(cap, dtype=jnp.int32)
        waves = 0
        while bool(jnp.any(rem_send > 0)):
            waves += 1
            assert waves <= grp_size, "while_loop exceeded grp_size waves"
            step_recv_off_raw = jnp.cumsum(rem_send, axis=0, dtype=jnp.int32) - rem_send
            step_recv_off = jnp.minimum(step_recv_off_raw, jnp.int32(cap))
            step_safe = jnp.maximum(
                jnp.int32(0), jnp.minimum(rem_send, jnp.int32(cap) - step_recv_off)
            )
            for me in range(grp_size):
                step_recv_sizes = step_safe[:, me]
                step_total_recv = int(jnp.sum(step_recv_sizes))
                # Reconstruct recv_local_e via exact wave-overlap formula
                my_in_e = all_e_counts[:, me, :]
                in_e_end = jnp.cumsum(my_in_e, axis=1, dtype=jnp.int32)
                in_e_start = in_e_end - my_in_e
                lo = all_send[:, me] - rem_send[:, me]
                hi = lo + step_recv_sizes
                step_in_e = jnp.maximum(
                    jnp.int32(0),
                    jnp.minimum(in_e_end, hi[:, None]) - jnp.maximum(in_e_start, lo[:, None]),
                )
                ends_flat = jnp.cumsum(step_in_e.reshape(-1), dtype=jnp.int32)
                recv_e = jnp.searchsorted(ends_flat, cap_iota, side="right") % jnp.int32(local_e)

                # Dispatch into cap buffer & verify reconstructed expert id matches payload!
                buf = jnp.zeros((cap,), dtype=jnp.int32)
                for s in range(grp_size):
                    sz = int(step_safe[s, me])
                    if sz > 0:
                        io = int(rem_in_off[s, me])
                        oo = int(step_recv_off[s, me])
                        buf = buf.at[oo : oo + sz].set(sorted_payloads[s][io : io + sz])
                        assert bool(
                            jnp.array_equal(recv_e[oo : oo + sz], sorted_es[s][io : io + sz])
                        ), f"Expert ID mismatch on wave {waves}, rank {me}, sender {s}"
                # Combine back into sender's disjoint slice
                for s in range(grp_size):
                    sz = int(step_safe[s, me])
                    if sz > 0:
                        oo = int(step_recv_off[s, me])
                        co = int(rem_in_off[s, me])
                        returned[s] = returned[s].at[co : co + sz].set(buf[oo : oo + sz])
            rem_in_off = rem_in_off + step_safe
            rem_send = rem_send - step_safe

        # Verify 0 dropped pairs: every valid sorted payload returned bit-for-bit!
        for s in range(grp_size):
            assert bool(jnp.array_equal(returned[s], sorted_payloads[s])), (
                f"Dropped/corrupted pair on sender {s} ({mode})"
            )
        if mode == "all_to_rank0_expert0":
            assert waves == -(-grp_size // cap_factor)
        elif mode == "all_empty":
            assert waves == 0


def test_ergo_sp_residual_layer_math_parity() -> None:
    """Verify A5 sequence-parallel residual stream (slice -> RS -> sharded
    ergo_residual_norm + route + pad_mask -> AG) is bit-exact against the
    replicated full-batch ErgoDecoderLayer path, including aux_hidden_states."""
    import torch

    from vllm_torchtpu.layers.adapter import dense_sequence_parallel, token_padding
    from vllm_torchtpu.models.ergo.layers import ErgoRMSNorm, ergo_residual_norm

    g = torch.Generator().manual_seed(42)
    tp_size = 4
    num_tokens = 16
    valid_tokens = 11
    hidden = 32
    eps = 1e-6

    inputs_embeds = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, generator=g)
    attn_partials = [
        torch.randn(num_tokens, hidden, dtype=torch.bfloat16, generator=g) * 0.2
        for _ in range(tp_size)
    ]
    shared_partials = [
        torch.randn(num_tokens, hidden, dtype=torch.bfloat16, generator=g) * 0.2
        for _ in range(tp_size)
    ]
    routed_full = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, generator=g) * 0.2

    norm0 = ErgoRMSNorm(hidden, eps)
    post_attn_w = torch.randn(hidden, dtype=torch.float32, generator=g) * 0.1 + 1.0
    ffn_norm_w = torch.randn(hidden, dtype=torch.float32, generator=g) * 0.1 + 1.0
    post_ffn_w = torch.randn(hidden, dtype=torch.float32, generator=g) * 0.1 + 1.0
    next_norm_w = torch.randn(hidden, dtype=torch.float32, generator=g) * 0.1 + 1.0
    b_c1 = torch.randn(hidden, dtype=torch.float32, generator=g) * 0.1
    r_c1 = torch.randn(hidden, dtype=torch.float32, generator=g) * 0.1
    b_c2 = torch.randn(hidden, dtype=torch.float32, generator=g) * 0.1
    r_c2 = torch.randn(hidden, dtype=torch.float32, generator=g) * 0.1
    shared_scale = torch.randn(hidden, dtype=torch.float32, generator=g) * 0.1 + 1.0

    # Replicated reference (exact sum of partials in float32 -> bf16, matching AR)
    attn_ref = sum(p.float() for p in attn_partials).to(torch.bfloat16)
    shared_ref = sum(p.float() for p in shared_partials).to(torch.bfloat16)
    res_ref = inputs_embeds.float()
    h0_ref = norm0(res_ref, out_dtype=torch.bfloat16)
    res_ref, ffn_in_ref = ergo_residual_norm(
        attn_ref, res_ref, post_attn_w, b_c1, r_c1, ffn_norm_w, eps
    )
    res_ref, h_out_ref = ergo_residual_norm(
        routed_full,
        res_ref,
        post_ffn_w,
        b_c2,
        r_c2,
        next_norm_w,
        eps,
        shared=shared_ref,
        shared_scale=shared_scale,
    )

    # Sequence-parallel simulation across tp_size ranks
    pad_state = token_padding.TokenPaddingState.create(num_tokens, torch.device("cpu"))
    pad_state.update(valid_tokens, num_tokens)
    t_sp = num_tokens // tp_size
    h0_shards, h_out_shards, aux_shards, pad_shards = [], [], [], []
    for r in range(tp_size):
        rank_buf = torch.tensor([r], dtype=torch.int32)
        res_sp = dense_sequence_parallel.slice_token_shard(
            inputs_embeds.float(), num_tokens, rank_buf, tp_size
        )
        h0_shards.append(norm0(res_sp, out_dtype=torch.bfloat16))
        # Reduce-scatter attn_partials to rank r
        attn_sp = sum(
            p[r * t_sp : (r + 1) * t_sp].float() for p in attn_partials
        ).to(torch.bfloat16)
        res_sp, ffn_in_sp = ergo_residual_norm(
            attn_sp, res_sp, post_attn_w, b_c1, r_c1, ffn_norm_w, eps
        )
        assert torch.equal(ffn_in_sp, ffn_in_ref[r * t_sp : (r + 1) * t_sp])
        pad_sp = dense_sequence_parallel.slice_token_shard(
            pad_state.get_local_padding_mask(num_tokens), num_tokens, rank_buf, tp_size
        )
        pad_shards.append(pad_sp)
        routed_sp = routed_full[r * t_sp : (r + 1) * t_sp]
        shared_sp = sum(
            p[r * t_sp : (r + 1) * t_sp].float() for p in shared_partials
        ).to(torch.bfloat16)
        res_sp, next_sp = ergo_residual_norm(
            routed_sp,
            res_sp,
            post_ffn_w,
            b_c2,
            r_c2,
            next_norm_w,
            eps,
            shared=shared_sp,
            shared_scale=shared_scale,
        )
        h_out_shards.append(next_sp)
        aux_shards.append(res_sp.to(torch.bfloat16))

    assert torch.equal(torch.cat(h0_shards, dim=0), h0_ref)
    assert torch.equal(torch.cat(h_out_shards, dim=0), h_out_ref)
    assert torch.equal(torch.cat(aux_shards, dim=0), res_ref.to(torch.bfloat16))
    assert torch.equal(
        torch.cat(pad_shards, dim=0), pad_state.get_local_padding_mask(num_tokens)
    )


def test_ergo_small_bucket_pack_dp_ag_and_shared_ar_parity() -> None:
    """Bit-exact parity for packed DP all-gather (3->1) and fused routed+shared TP AR."""
    import torch

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    # 1. Verify JAX 3-part BF16 weight + 2-byte signed int16 ID packing roundtrip.
    g = torch.Generator().manual_seed(99)
    t_orig, hidden, top_k = 16, 64, 8
    x_t = torch.randn((t_orig, hidden), generator=g, dtype=torch.bfloat16)
    w_t = torch.rand((t_orig, top_k), generator=g, dtype=torch.float32)
    w_t[0, 0] = 0.0
    w_t[1, 3] = 1e-7
    ids_t = torch.randint(0, 256, (t_orig, top_k), generator=g, dtype=torch.int32)
    ids_t[2, :] = -1  # padding sentinel

    x = jnp.asarray(x_t.float().numpy()).astype(jnp.bfloat16)
    w = jnp.asarray(w_t.numpy(), dtype=jnp.float32)
    ids = jnp.asarray(ids_t.numpy(), dtype=jnp.int32)

    w_f32 = w.astype(jnp.float32)
    w0 = w_f32.astype(jnp.bfloat16)
    rem1 = w_f32 - w0.astype(jnp.float32)
    w1 = rem1.astype(jnp.bfloat16)
    w2 = (rem1 - w1.astype(jnp.float32)).astype(jnp.bfloat16)
    id_lo = (ids & 255).astype(jnp.bfloat16)
    id_hi = ((ids >> 8) & 255).astype(jnp.bfloat16)
    packed = jnp.concatenate([x, w0, w1, w2, id_lo, id_hi], axis=1)

    x_out = packed[:, :hidden]
    w_out = (
        packed[:, hidden : hidden + top_k].astype(jnp.float32)
        + packed[:, hidden + top_k : hidden + 2 * top_k].astype(jnp.float32)
        + packed[:, hidden + 2 * top_k : hidden + 3 * top_k].astype(jnp.float32)
    )
    glo = packed[:, hidden + 3 * top_k : hidden + 4 * top_k].astype(jnp.int32)
    ghi = packed[:, hidden + 4 * top_k : hidden + 5 * top_k].astype(jnp.int32)
    ids_out = ((ghi * 256 + glo) << 16) >> 16

    assert bool(jnp.array_equal(x_out, x))
    assert bool(jnp.array_equal(ids_out, ids))
    assert float(jnp.max(jnp.abs(w_out - w))) < 1e-6

    # 2. Verify fused cat([routed, shared]) TP sum equals separate TP sums.
    tp_size = 4
    r_parts = [
        torch.randn((t_orig, hidden), generator=g, dtype=torch.bfloat16)
        for _ in range(tp_size)
    ]
    s_parts = [
        torch.randn((t_orig, hidden), generator=g, dtype=torch.bfloat16)
        for _ in range(tp_size)
    ]
    packed_sum = sum(
        torch.cat([r, s], dim=0).float() for r, s in zip(r_parts, s_parts)
    ).to(torch.bfloat16)
    r_got, s_got = packed_sum.split(t_orig, dim=0)
    r_ref = sum(r.float() for r in r_parts).to(torch.bfloat16)
    s_ref = sum(s.float() for s in s_parts).to(torch.bfloat16)
    assert torch.equal(r_got, r_ref)
    assert torch.equal(s_got, s_ref)


def test_ergo_sparse_row_vmem_moe_parity(monkeypatch) -> None:
    """K1 100%-dropless sparse-row VMEM MoE matches dense VMEM MoE bit-for-bit.

    Covers: (1) normal R=1 routing, (2) 100%-skew multi-chunk overflow (36
    tokens all hitting expert 0 -> 3 chunks of 16, zero drops), (3) all-empty
    routing, and (4) R=2 replicated load-balanced routing summed across EP ranks.
    """
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    import os
    import vllm_torchtpu.layers.core.fused_moe_gmm as fm

    if not os.environ.get("ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS"):
        assert fm._ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS == 17
    if not os.environ.get("ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS"):
        assert fm._ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS >= 160

    h, inter, e_local, top_k, m_tokens = 1024, 1024, 8, 2, 36
    eps = 1e-12
    key = jax.random.PRNGKey(123)
    k1, k2, k3 = jax.random.split(key, 3)
    w1 = jax.random.uniform(
        k1, (e_local, h, inter), minval=-4.0, maxval=4.0, dtype=jnp.bfloat16
    ).astype(jnp.float4_e2m1fn)
    w2 = jax.random.uniform(
        k2, (e_local, inter, h), minval=-4.0, maxval=4.0, dtype=jnp.bfloat16
    ).astype(jnp.float4_e2m1fn)
    w1_s = jax.random.randint(k1, (e_local, h // 32, inter), 122, 127, dtype=jnp.uint8)
    w2_s = jax.random.randint(k2, (e_local, inter // 32, h), 122, 127, dtype=jnp.uint8)
    ns = jnp.ones((e_local, h), dtype=jnp.float32) * 1.15
    x = jax.random.normal(k3, (m_tokens, h), dtype=jnp.bfloat16) * jnp.bfloat16(0.25)

    monkeypatch.setattr(fm, "_ERGO_SMALL_BATCH_VMEM_MOE", True)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_MAX_TOKENS", 128)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_IB", 1024)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SUBTILE", 1024)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS", 24)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS", 128)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE", 16)

    # Verify vectorized _build_sparse_vmem_chunks matches searchsorted across zeros & overflow.
    for ce_case in (
        jnp.zeros((18, 12), dtype=jnp.float32).at[:18, 2].set(1.0).at[:5, 7].set(0.5),
        jnp.zeros((36, 8), dtype=jnp.float32).at[:, 0].set(1.0),
        jnp.zeros((18, 8), dtype=jnp.float32),
    ):
        e_k, p_k, n_k = fm._build_sparse_vmem_chunks(ce_case, top_k=2, m_pad=48, m_tile=16)
        act_et = ce_case.T != 0.0
        n_chk = (jnp.sum(act_et.astype(jnp.int32), axis=1) + 15) // 16
        chk_ends = jnp.cumsum(n_chk, dtype=jnp.int32)
        k_iota = jnp.arange(e_k.shape[0], dtype=jnp.int32)
        ref_ek = jnp.clip(jnp.searchsorted(chk_ends, k_iota, side="right"), 0, ce_case.shape[1] - 1)
        assert bool(jnp.array_equal(e_k, ref_ek))
        assert int(n_k[0]) == int(chk_ends[-1])
        assert p_k.shape[0] == e_k.shape[0]

    # Case 1 (normal R=1), Case 2 (36-token overflow into expert 0 -> 3 chunks), Case 3 (empty).
    ids_norm = jnp.stack(
        [
            jnp.arange(m_tokens, dtype=jnp.int32) % e_local,
            (jnp.arange(m_tokens, dtype=jnp.int32) * 3 + 1) % e_local,
        ],
        axis=1,
    )
    w_norm = jnp.full((m_tokens, top_k), 0.35, dtype=jnp.float32)

    ids_ovf = jnp.concatenate(
        [
            jnp.zeros((m_tokens, 1), dtype=jnp.int32),
            jnp.full((m_tokens, 1), -1, dtype=jnp.int32),
        ],
        axis=1,
    )
    w_ovf = jnp.concatenate(
        [
            jnp.linspace(0.1, 0.9, m_tokens, dtype=jnp.float32)[:, None],
            jnp.zeros((m_tokens, 1), dtype=jnp.float32),
        ],
        axis=1,
    )

    ids_empty = jnp.full((m_tokens, top_k), -1, dtype=jnp.int32)
    w_empty = jnp.zeros((m_tokens, top_k), dtype=jnp.float32)

    for label, ids_c, w_c in [
        ("normal_r1", ids_norm, w_norm),
        ("overflow_3chunks_r1", ids_ovf, w_ovf),
        ("empty_r1", ids_empty, w_empty),
    ]:
        monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW", False)
        ref = fm.ergo_small_batch_vmem_moe(
            x, w1, w2, w1_s, w2_s, w_c, ids_c, ns, eps, interpret=True
        )
        monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW", True)
        got = fm.ergo_small_batch_vmem_moe(
            x, w1, w2, w1_s, w2_s, w_c, ids_c, ns, eps, interpret=True
        )
        diff = float(jnp.max(jnp.abs(ref.astype(jnp.float32) - got.astype(jnp.float32))))
        if label == "empty_r1":
            assert diff == 0.0
            assert float(jnp.max(jnp.abs(got.astype(jnp.float32)))) == 0.0
        else:
            r32, g32 = ref.astype(jnp.float32), got.astype(jnp.float32)
            cos = float(jnp.sum(r32 * g32) / (jnp.linalg.norm(r32) * jnp.linalg.norm(g32) + 1e-12))
            assert cos > 0.999999 and diff <= 1e-2, f"{label}: cos={cos}, max_diff={diff}"

    # Case 4: R=2 replicated load-balanced routing (ep_size=4, n_prim=2, E_tot=8).
    ep_size, n_prim, r_cnt = 4, 2, 2
    shifts = fm.build_ergo_replica_shifts(e_local, ep_size, r_cnt)
    w1_rep_ranks, w2_rep_ranks, s1_rep_ranks, s2_rep_ranks, ns_rep_ranks = [], [], [], [], []
    for r in range(ep_size):
        g_ids = [
            ((r + ep_size - shifts[k][j]) % ep_size) * n_prim + j
            for k in range(r_cnt)
            for j in range(n_prim)
        ]
        idx = jnp.asarray(g_ids, dtype=jnp.int32)
        w1_rep_ranks.append(w1[idx])
        w2_rep_ranks.append(w2[idx])
        s1_rep_ranks.append(w1_s[idx])
        s2_rep_ranks.append(w2_s[idx])
        ns_rep_ranks.append(ns[idx])

    ref_sum = jnp.zeros((m_tokens, h), dtype=jnp.float32)
    got_sum = jnp.zeros((m_tokens, h), dtype=jnp.float32)
    for r in range(ep_size):
        monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW", False)
        ref_r = fm.ergo_small_batch_vmem_moe(
            x,
            w1_rep_ranks[r],
            w2_rep_ranks[r],
            s1_rep_ranks[r],
            s2_rep_ranks[r],
            w_norm,
            ids_norm,
            ns_rep_ranks[r],
            eps,
            interpret=True,
            ep_num_replicas=r_cnt,
            ep_size=ep_size,
            my_ep_rank=jnp.int32(r),
        )
        monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW", True)
        got_r = fm.ergo_small_batch_vmem_moe(
            x,
            w1_rep_ranks[r],
            w2_rep_ranks[r],
            s1_rep_ranks[r],
            s2_rep_ranks[r],
            w_norm,
            ids_norm,
            ns_rep_ranks[r],
            eps,
            interpret=True,
            ep_num_replicas=r_cnt,
            ep_size=ep_size,
            my_ep_rank=jnp.int32(r),
        )
        diff_r = float(
            jnp.max(jnp.abs(ref_r.astype(jnp.float32) - got_r.astype(jnp.float32)))
        )
        assert diff_r <= 1e-2, f"r2_rank{r}: max_diff={diff_r}"
        ref_sum = ref_sum + ref_r.astype(jnp.float32)
        got_sum = got_sum + got_r.astype(jnp.float32)
    cos_sum = float(
        jnp.sum(ref_sum * got_sum)
        / (jnp.linalg.norm(ref_sum) * jnp.linalg.norm(got_sum) + 1e-12)
    )
    assert cos_sum > 0.999999 and float(jnp.max(jnp.abs(ref_sum - got_sum))) <= 1e-2

    # Case 5: TPU7x min/max thresholds (17 vs 24 for T=18; T=32/144 -> rep_sparse with no while) & T=288 -> gmm_v2.
    from jax.sharding import AbstractDevice, AbstractMesh

    mesh = AbstractMesh(
        (1,), ("d",), abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu")
    )
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_MAX_TOKENS", 160)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS", 160)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_IB", 1024)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SUBTILE", 1024)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW", True)
    with jax.sharding.use_abstract_mesh(mesh):
        h_p, inter_p, e_p = 8192, 4096, 32
        assert fm.can_use_ergo_small_batch_vmem_moe(
            jax.ShapeDtypeStruct((144, h_p), jnp.bfloat16),
            jax.ShapeDtypeStruct((e_p, h_p, inter_p), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_p, inter_p, h_p), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_p, h_p // 32, inter_p), jnp.uint8),
            jax.ShapeDtypeStruct((e_p, inter_p // 32, h_p), jnp.uint8),
            None,
            None,
            jax.ShapeDtypeStruct((e_p, h_p), jnp.float32),
            activation="relu2_no_mul",
            rhs_quant_dtype=None,
        )
        assert not fm.can_use_ergo_small_batch_vmem_moe(
            jax.ShapeDtypeStruct((288, h_p), jnp.bfloat16),
            jax.ShapeDtypeStruct((e_p, h_p, inter_p), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_p, inter_p, h_p), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_p, h_p // 32, inter_p), jnp.uint8),
            jax.ShapeDtypeStruct((e_p, inter_p // 32, h_p), jnp.uint8),
            None,
            None,
            jax.ShapeDtypeStruct((e_p, h_p), jnp.float32),
            activation="relu2_no_mul",
            rhs_quant_dtype=None,
        )
        # Verify default min_tokens=17 routes T=18 to rep_sparse with zero while_loop,
        # and raising min_tokens=24 switches T=18 cleanly back to rep_vmem.
        for min_tok, cases in (
            (17, [(18, True)]),
            (24, [(18, False), (32, True), (144, True)]),
        ):
            monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS", min_tok)
            fn_rep = lambda x_, w1_, w2_, s1_, s2_, tw_, ids_, ns_, rk_: fm.ergo_small_batch_vmem_moe(
                x_,
                w1_,
                w2_,
                s1_,
                s2_,
                tw_,
                ids_,
                ns_,
                1e-12,
                interpret=False,
                ep_num_replicas=2,
                ep_size=16,
                my_ep_rank=rk_,
            )
            for m_tok, expect_sparse in cases:
                args_m = (
                    jax.ShapeDtypeStruct((m_tok, h_p), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_p, h_p, inter_p), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_p, inter_p, h_p), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_p, h_p // 32, inter_p), jnp.uint8),
                    jax.ShapeDtypeStruct((e_p, inter_p // 32, h_p), jnp.uint8),
                    jax.ShapeDtypeStruct((m_tok, 8), jnp.float32),
                    jax.ShapeDtypeStruct((m_tok, 8), jnp.int32),
                    jax.ShapeDtypeStruct((e_p, h_p), jnp.float32),
                    jax.ShapeDtypeStruct((), jnp.int32),
                )
                jaxpr_m = str(jax.make_jaxpr(fn_rep)(*args_m))
                if expect_sparse:
                    assert "ergo_rep_sparse_vmem_moe" in jaxpr_m
                else:
                    assert "ergo_rep_vmem_moe" in jaxpr_m and "ergo_rep_sparse_vmem_moe" not in jaxpr_m
                hlo_m = jax.jit(fn_rep).trace(*args_m).lower(lowering_platforms=("tpu",)).as_text()
                assert "tpu_custom_call" in hlo_m
                assert "stablehlo.while" not in hlo_m and "while(" not in hlo_m

        assert fm._ERGO_VMEM_MOE_SCALE_STRIDE0 is True
        monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS", 17)
        for m_r1 in (16, 72):
            fn_r1 = lambda x_, w1_, w2_, s1_, s2_, tw_, ids_, ns_: fm.ergo_small_batch_vmem_moe(
                x_, w1_, w2_, s1_, s2_, tw_, ids_, ns_, 1e-12, interpret=False
            )
            args_r1 = (
                jax.ShapeDtypeStruct((m_r1, h_p), jnp.bfloat16),
                jax.ShapeDtypeStruct((16, h_p, inter_p), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((16, inter_p, h_p), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((16, h_p // 32, inter_p), jnp.uint8),
                jax.ShapeDtypeStruct((16, inter_p // 32, h_p), jnp.uint8),
                jax.ShapeDtypeStruct((m_r1, 8), jnp.float32),
                jax.ShapeDtypeStruct((m_r1, 8), jnp.int32),
                jax.ShapeDtypeStruct((16, h_p), jnp.float32),
            )
            hlo_r1 = jax.jit(fn_r1).trace(*args_r1).lower(lowering_platforms=("tpu",)).as_text()
            assert "tpu_custom_call" in hlo_r1
            assert "stablehlo.while" not in hlo_r1 and "while(" not in hlo_r1

    # Verify stride-0 UE8M0 u32 pair decoder matches _decode_ue8m0_bf16 across all 256 byte values.
    u8_all = jnp.arange(256, dtype=jnp.uint8).reshape(2, 128)
    ref_bf16_u16 = jax.lax.bitcast_convert_type(
        fm._decode_ue8m0_bf16(u8_all)[:, 0, :], jnp.uint16
    ).astype(jnp.uint32)
    got_pairs = fm._decode_ue8m0_u16_pairs_u32(u8_all)
    assert bool(jnp.array_equal(got_pairs & jnp.uint32(0xFFFF), ref_bf16_u16))
    assert bool(jnp.array_equal(got_pairs >> jnp.uint32(16), ref_bf16_u16))


def test_ergo_split_shared_ar_and_sp_l_r1_parity(monkeypatch) -> None:
    """Verify (P1) split shared AR and (P2) L_R1 forward_sp match packed baseline."""
    import torch
    from vllm.distributed import parallel_state

    import vllm_torchtpu.models.ergo.model as ergo_mod
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel
    from vllm_torchtpu.models.ergo.layers import (
        ErgoNormScale,
        ergo_post_expert_finalize,
        selected_ergo_expert_outputs_cpu,
    )

    # 1. Verify split shared AR (P1) threshold & exact TP sum parity for T > 288.
    g = torch.Generator().manual_seed(101)
    tp_size, hidden = 4, 64
    for num_tokens in (288, 432, 512):
        r_parts = [
            torch.randn((num_tokens, hidden), generator=g, dtype=torch.bfloat16)
            for _ in range(tp_size)
        ]
        s_parts = [
            torch.randn((num_tokens, hidden), generator=g, dtype=torch.bfloat16)
            for _ in range(tp_size)
        ]
        packed_sum = sum(
            torch.cat([r, s], dim=0).float() for r, s in zip(r_parts, s_parts)
        ).to(torch.bfloat16)
        r_pack, s_pack = packed_sum.split(num_tokens, dim=0)
        r_split = sum(r.float() for r in r_parts).to(torch.bfloat16)
        s_split = sum(s.float() for s in s_parts).to(torch.bfloat16)
        assert torch.equal(r_split, r_pack)
        assert torch.equal(s_split, s_pack)

    # 2. Verify (P2) L_R1 forward_sp reduces identical token shards vs forward.
    num_tokens, ep_size, num_experts, top_k, inter = 16, 4, 16, 4, 32
    x_full = torch.randn((num_tokens, hidden), generator=g, dtype=torch.bfloat16)
    gate_w = torch.randn((num_experts, hidden), generator=g, dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, hidden, inter), generator=g, dtype=torch.bfloat16) * 0.2
    w2 = torch.randn((num_experts, inter, hidden), generator=g, dtype=torch.bfloat16) * 0.2
    norm_s = torch.randn((num_experts, hidden), generator=g, dtype=torch.float32) * 0.1 + 1.0
    shared_partials = [
        torch.randn((num_tokens, hidden), generator=g, dtype=torch.bfloat16) * 0.2
        for _ in range(ep_size)
    ]

    scores = torch.sigmoid(torch.matmul(x_full.float(), gate_w.float().t()))
    _, top_ids = torch.topk(scores, k=top_k, dim=-1)
    top_w = scores.gather(1, top_ids)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)

    routed_partials = []
    local_n = num_experts // ep_size
    for r in range(ep_size):
        start = r * local_n
        local_ids = top_ids - start
        owned = (local_ids >= 0) & (local_ids < local_n)
        rows = selected_ergo_expert_outputs_cpu(
            x_full,
            local_ids.clamp(0, local_n - 1),
            w1[start : start + local_n],
            w2[start : start + local_n],
        ).masked_fill(~owned[..., None], 0)
        routed_partials.append(
            ergo_post_expert_finalize(
                rows,
                norm_s[start : start + local_n],
                top_w,
                top_ids.to(torch.int32),
                1e-6,
                experts_start=start,
                round_routes=True,
                out_dtype=torch.bfloat16,
            )
        )

    routed_ar = sum(p.float() for p in routed_partials).to(torch.bfloat16)
    shared_ar = sum(p.float() for p in shared_partials).to(torch.bfloat16)
    t_sp = num_tokens // ep_size
    routed_rs = torch.cat(
        [
            sum(p[r * t_sp : (r + 1) * t_sp].float() for p in routed_partials).to(
                torch.bfloat16
            )
            for r in range(ep_size)
        ],
        dim=0,
    )
    shared_rs = torch.cat(
        [
            sum(p[r * t_sp : (r + 1) * t_sp].float() for p in shared_partials).to(
                torch.bfloat16
            )
            for r in range(ep_size)
        ],
        dim=0,
    )
    assert torch.equal(routed_rs, routed_ar)
    assert torch.equal(shared_rs, shared_ar)

    # 3. Smoke-test ErgoMoE.forward_sp with mocked TP/EP collectives.
    class _StubMoe(ergo_mod.ErgoMoE):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self._direct_tp_ar = None
            self._layer_id = 1
            self.tp_rank = 0
            self.tp_size = ep_size
            self.eps = 1e-6
            self.use_ep = True
            self.ep_size = ep_size
            self.ep_num_replicas = 1
            self.dp_group = None
            self.dp_size = 1
            self.top_k = top_k
            self.n_logical_experts = num_experts
            self._ergo_slot_order = None
            self.skip_padded_tokens = False
            self.use_bf16_combine = True
            self.use_pack_collectives = True
            self._pack_tp_ar = True
            self._pack_tp_ar_max_tokens = 288
            self._hist_counts = None
            self._hist_slot_map = None
            self.expert_output_norm = ErgoNormScale(local_n, hidden)
            self.expert_output_norm.scale.data.copy_(norm_s[:local_n])

            class _Experts:
                _experts_start = 0
                w13_weight = w1[:local_n]
                w2_weight = w2[:local_n]

            self.experts = _Experts()  # type: ignore[assignment]

        def route(self, x):
            sc = torch.sigmoid(torch.matmul(x.float(), gate_w.float().t()))
            _, ids = torch.topk(sc, k=top_k, dim=-1)
            w = sc.gather(1, ids)
            return w / w.sum(dim=-1, keepdim=True), ids.to(torch.int32)

        def _shared_expert(self, x):
            return x * 0.25

    stub = _StubMoe()
    monkeypatch.setattr(
        dense_sequence_parallel,
        "all_gather_tokens",
        lambda x_shard, _n: x_full,
    )
    monkeypatch.setattr(
        ergo_mod,
        "tensor_model_parallel_reduce_scatter",
        lambda tensor, dim=0: tensor[:t_sp] * float(ep_size),
    )
    sp_routed, sp_shared = stub.forward_sp(
        x_full[:t_sp], num_tokens, torch.tensor([0], dtype=torch.int32)
    )
    assert sp_routed.shape == (t_sp, hidden)
    assert sp_shared.shape == (t_sp, hidden)
    assert torch.equal(sp_shared, ((x_full * 0.25)[:t_sp].float() * ep_size).to(torch.bfloat16))
    assert isinstance(parallel_state.get_dp_group, object)

    # 4. Verify ErgoAttention keeps small_all_reduce_op._RANK retained when
    # sp_reduce_scatter=True so SP and non-SP shape_variants traces share the
    # exact same lifted placeholder signature.
    from vllm_torchtpu.distributed import small_all_reduce_op

    rank_sentinel = torch.tensor([0], dtype=torch.int32)
    monkeypatch.setattr(small_all_reduce_op, "_RANK", rank_sentinel)
    monkeypatch.setattr(
        small_all_reduce_op.shape_variants, "aot_cache_tag", lambda: "trace0"
    )
    monkeypatch.setattr(
        ergo_mod,
        "tensor_model_parallel_reduce_scatter",
        lambda tensor, dim=0: tensor[:1],
    )
    attn_stub = ergo_mod.ErgoAttention.__new__(ergo_mod.ErgoAttention)
    torch.nn.Module.__init__(attn_stub)
    attn_stub.head_dim = 4
    attn_stub.num_heads = 1
    attn_stub.num_kv_heads = 1
    attn_stub.q_size = 4
    attn_stub.kv_size = 4
    attn_stub._direct_tp_ar = None
    attn_stub._sp_capable = True
    attn_stub.rotary_emb = None
    attn_stub.q_norm = lambda q, out_dtype=None: q.to(out_dtype or q.dtype)
    attn_stub.k_norm = lambda k, out_dtype=None: k.to(out_dtype or k.dtype)
    attn_stub.wqkv = lambda x: (torch.ones((x.shape[0], 12), dtype=x.dtype), None)
    attn_stub.attn = lambda q, k, v: q
    attn_stub.wo = lambda x: (torch.ones((x.shape[0], 8), dtype=x.dtype), None)

    captured_sp = attn_stub.forward(
        torch.zeros((2,), dtype=torch.int32),
        torch.ones((2, 8), dtype=torch.bfloat16),
        sp_reduce_scatter=True,
    )
    assert captured_sp.shape == (1, 8)
    # Verify retain actually reads _RANK during warmup by poisoning with NaN.
    monkeypatch.setattr(
        small_all_reduce_op, "_RANK", torch.tensor([float("nan")])
    )
    poisoned_sp = attn_stub.forward(
        torch.zeros((2,), dtype=torch.int32),
        torch.ones((2, 8), dtype=torch.bfloat16),
        sp_reduce_scatter=True,
    )
    assert torch.isnan(poisoned_sp).all()


def test_ergo_pytorch_hist_collector_and_reset(tmp_path) -> None:
    """Verify buffer expert histogram counting, padding masking, RESET & JSON flush."""
    import json

    import torch

    import vllm_torchtpu.models.ergo.model as ergo_mod

    hist_dir = tmp_path / "hist"
    num_experts = 8
    moe = ergo_mod.ErgoMoE.__new__(ergo_mod.ErgoMoE)
    torch.nn.Module.__init__(moe)
    moe._layer_id = 3
    moe.n_logical_experts = num_experts
    moe.register_buffer(
        "_hist_counts", torch.zeros(num_experts, dtype=torch.int32), persistent=False
    )
    moe.register_buffer(
        "_hist_slot_map",
        torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.int64),
        persistent=False,
    )

    weights = torch.tensor([[0.6, 0.4], [0.0, 0.0]], dtype=torch.float32)
    ids = torch.tensor([[0, 2], [-1, 3]], dtype=torch.int32)
    moe._record_expert_hist(weights, ids)
    # Physical slots 0 and 2 reverse-map to logical 7 and 5; padded row ignored.
    assert moe._hist_counts.tolist() == [0, 0, 0, 0, 0, 1, 0, 1]

    lm = ergo_mod.ErgoForCausalLM.__new__(ergo_mod.ErgoForCausalLM)
    torch.nn.Module.__init__(lm)
    lm._moe_ffns = [moe]
    lm.num_logical_experts = num_experts
    lm._hist_log_dir = str(hist_dir)
    lm._hist_flush_steps = 2
    lm._hist_steps = 0

    lm._maybe_flush_expert_hist()
    out_json = hist_dir / "hist_rank0.json"
    assert out_json.exists()
    data = json.loads(out_json.read_text())
    assert data["num_experts"] == num_experts
    assert data["steps"] == 1
    assert data["layers"]["3"] == [0, 0, 0, 0, 0, 1, 0, 1]

    # Trigger RESET flag before next forward step.
    hist_dir.mkdir(parents=True, exist_ok=True)
    (hist_dir / "RESET").write_text("")
    lm._maybe_reset_expert_hist()
    assert not (hist_dir / "RESET").exists()
    assert lm._hist_steps == 0
    assert moe._hist_counts.tolist() == [0] * num_experts


def test_ergo_vmem_moe_auto_ib_and_vmem_bounds(monkeypatch) -> None:
    """Verify auto IB (<=256->1024, >256->512), VMEM capacity bounds, and stride0 guards."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import AbstractDevice, AbstractMesh

    import vllm_torchtpu.layers.core.fused_moe_gmm as fm

    # 1. Auto-IB helper & explicit override behavior.
    monkeypatch.setenv("ERGO_VMEM_MOE_IKC_UNROLLED_BF16_OUT", "0")
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_IB", 0)
    assert [fm._resolve_ergo_vmem_moe_ib(t, 4096) for t in (1, 16, 144, 256)] == [1024] * 4
    assert [fm._resolve_ergo_vmem_moe_ib(t, 4096) for t in (257, 288, 432, 512)] == [512] * 4
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_IB", 512)
    assert fm._resolve_ergo_vmem_moe_ib(144, 4096) == 512

    # 2. Stride-0 subtile divisibility guard (% min(256, subtile) == 0).
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SCALE_STRIDE0", True)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SUBTILE", 1024)
    assert fm._ergo_vmem_stride0_eligible(32, 1024, 1024, 1024)[3] is True
    assert fm._ergo_vmem_stride0_eligible(32, 512, 1024, 1024)[3] is True
    assert fm._ergo_vmem_stride0_eligible(32, 384, 1024, 1024)[3] is False
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SUBTILE", 384)
    assert fm._ergo_vmem_stride0_eligible(32, 1024, 1024, 1024)[3] is False

    # 3. TPU7x 64 MiB VMEM bounds match silicon OOM boundaries (with 2.5 MiB headroom
    #    and pair_s2_32 required for ib=512 uint8 s2_hbm DMAs).
    mesh = AbstractMesh(
        (1,), ("d",), abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu")
    )
    h, inter = 8192, 4096
    monkeypatch.setattr(fm, "_ERGO_SMALL_BATCH_VMEM_MOE", True)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW", True)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS", 17)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_MAX_TOKENS", 640)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS", 640)
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT_RAW", "auto")
    monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_SUBTILE", 0)
    monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "1")

    def _can(e_cnt: int, m_tok: int) -> bool:
        return fm.can_use_ergo_small_batch_vmem_moe(
            jax.ShapeDtypeStruct((m_tok, h), jnp.bfloat16),
            jax.ShapeDtypeStruct((e_cnt, h, inter), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_cnt, inter, h), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_cnt, h // 32, inter), jnp.uint8),
            jax.ShapeDtypeStruct((e_cnt, inter // 32, h), jnp.uint8),
            None,
            None,
            jax.ShapeDtypeStruct((e_cnt, h), jnp.float32),
            activation="relu2_no_mul",
            rhs_quant_dtype=None,
            topk=8,
        )

    with jax.sharding.use_abstract_mesh(mesh):
        monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_IB", 0)
        for e_cnt in (16, 32):
            for m_tok in (16, 144, 256, 288, 432, 512, 576):
                assert _can(e_cnt, m_tok) is True
            assert _can(e_cnt, 640) is False

        monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_IB", 1024)
        assert _can(16, 256) is True
        for m_tok in (288, 432, 576):
            assert _can(16, m_tok) is False

        # Sub-32-row uint8 s2_hbm DMA guard: without IKC pair_s2_32, ib=512 is rejected.
        monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_IB", 0)
        monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "0")
        for m_tok in (288, 432, 512):
            assert _can(16, m_tok) is False
        monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "1")

        monkeypatch.setattr(fm, "_ERGO_VMEM_MOE_IB", 0)
        for m_tok in (256, 288, 432, 512):
            hlo = (
                jax.jit(
                    lambda x_, w1_, w2_, s1_, s2_, tw_, ids_, ns_: fm.ergo_small_batch_vmem_moe(
                        x_, w1_, w2_, s1_, s2_, tw_, ids_, ns_, 1e-12, interpret=False
                    )
                )
                .trace(
                    jax.ShapeDtypeStruct((m_tok, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((16, h, inter), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((16, inter, h), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((16, h // 32, inter), jnp.uint8),
                    jax.ShapeDtypeStruct((16, inter // 32, h), jnp.uint8),
                    jax.ShapeDtypeStruct((m_tok, 8), jnp.float32),
                    jax.ShapeDtypeStruct((m_tok, 8), jnp.int32),
                    jax.ShapeDtypeStruct((16, h), jnp.float32),
                )
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )
            assert "tpu_custom_call" in hlo


def test_ergo_sp_hierrs_tc_eligibility_dispatch_and_lowering(monkeypatch) -> None:
    """Verify ERGO_SP_HIERRS_TC gating, >=1024 eligibility, module dispatch, and TPU7x split-H lowering."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    import torch
    from jax.sharding import AbstractDevice, AbstractMesh
    from jax.sharding import PartitionSpec as P

    import vllm_torchtpu.models.ergo.layers as ergo_layers
    import vllm_torchtpu.models.ergo.model as ergo_mod
    from vllm_torchtpu.distributed import small_all_reduce_op

    # 1. Static eligibility checks (T >= 1024 and % 1024 == 0, H=8192 split-H or H=4096 direct).
    for bad_t in (1, 16, 144, 288, 512, 1536):
        assert not ergo_layers.ErgoSPHierReduceScatter.is_eligible(
            torch.empty((bad_t, 8192), dtype=torch.bfloat16)
        )
    for good_t in (1024, 2048, 4096):
        assert ergo_layers.ErgoSPHierReduceScatter.is_eligible(
            torch.empty((good_t, 8192), dtype=torch.bfloat16)
        )
        assert ergo_layers.ErgoSPHierReduceScatter.is_eligible(
            torch.empty((good_t, 4096), dtype=torch.bfloat16)
        )
    assert not ergo_layers.ErgoSPHierReduceScatter.is_eligible(
        torch.empty((2048, 8192), dtype=torch.float32)
    )
    assert not ergo_layers.ErgoSPHierReduceScatter.is_eligible(
        torch.empty((2048, 16384), dtype=torch.bfloat16)
    )

    # 2. _sp_reduce_scatter dispatch + ErgoAttention retain + ErgoMLP routing.
    op_calls: list[tuple[int, int]] = []
    rs_calls: list[tuple[int, int]] = []

    class _FakeHier(ergo_layers.ErgoSPHierReduceScatter):
        def __init__(self) -> None:
            super().__init__()
            self.armed = True
            self._op = (
                lambda x: op_calls.append((x.shape[0], x.shape[1])) or x[: x.shape[0] // 8]
            )

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            x_c = x.contiguous()
            if not self.is_eligible(x_c):
                return ergo_mod.tensor_model_parallel_reduce_scatter(x_c, 0)
            return self._op(x_c)

    monkeypatch.setattr(
        ergo_mod,
        "tensor_model_parallel_reduce_scatter",
        lambda tensor, dim=0: (
            rs_calls.append((tensor.shape[0], tensor.shape[1])) or tensor[: tensor.shape[0] // 8]
        ),
    )
    hier = _FakeHier()
    monkeypatch.setattr(small_all_reduce_op, "_RANK", torch.tensor([0], dtype=torch.int32))
    monkeypatch.setattr(small_all_reduce_op.shape_variants, "aot_cache_tag", lambda: "trace0")

    attn_stub = ergo_mod.ErgoAttention.__new__(ergo_mod.ErgoAttention)
    torch.nn.Module.__init__(attn_stub)
    attn_stub.head_dim = 4
    attn_stub.num_heads = 1
    attn_stub.num_kv_heads = 1
    attn_stub.q_size = 4
    attn_stub.kv_size = 4
    attn_stub._direct_tp_ar = None
    attn_stub._sp_capable = True
    attn_stub._sp_hierrs_tc = hier
    attn_stub.rotary_emb = None
    attn_stub.q_norm = lambda q, out_dtype=None: q.to(out_dtype or q.dtype)
    attn_stub.k_norm = lambda k, out_dtype=None: k.to(out_dtype or k.dtype)
    attn_stub.wqkv = lambda x: (torch.ones((x.shape[0], 12), dtype=x.dtype), None)
    attn_stub.attn = lambda q, k, v: q
    attn_stub.wo = lambda x: (torch.ones((x.shape[0], 8192), dtype=x.dtype), None)

    out_512 = attn_stub.forward(
        torch.zeros((512,), dtype=torch.int32),
        torch.ones((512, 8192), dtype=torch.bfloat16),
        sp_reduce_scatter=True,
    )
    out_2048 = attn_stub.forward(
        torch.zeros((2048,), dtype=torch.int32),
        torch.ones((2048, 8192), dtype=torch.bfloat16),
        sp_reduce_scatter=True,
    )
    assert out_512.shape == (64, 8192) and out_2048.shape == (256, 8192)
    assert rs_calls == [(512, 8192)]
    assert op_calls == [(2048, 8192)]

    mlp_stub = ergo_mod.ErgoMLP.__new__(ergo_mod.ErgoMLP)
    torch.nn.Module.__init__(mlp_stub)
    mlp_stub._sp_capable = True
    mlp_stub._sp_hierrs_tc = hier
    mlp_stub.up = lambda x: (x, None)
    mlp_stub.down = lambda x: (torch.ones((x.shape[0], 8192), dtype=x.dtype), None)
    mlp_1024 = mlp_stub.forward(
        torch.ones((1024, 8192), dtype=torch.bfloat16), sp_reduce_scatter=True
    )
    assert mlp_1024.shape == (128, 8192)
    assert op_calls == [(2048, 8192), (1024, 8192)]

    # Unarmed / off -> pure fallback even at 2048.
    off_res = ergo_mod._sp_reduce_scatter(
        torch.ones((2048, 8192), dtype=torch.bfloat16), None
    )
    assert off_res.shape == (256, 8192)
    assert rs_calls[-1] == (2048, 8192)

    # 3. SymInt shape_variants branching: T=512 vs T=1024/2048 record distinct guards.
    from torch._dynamo.testing import CompileCounter
    from vllm_torchtpu.compilation import shape_variants

    def _branch_fn(x: torch.Tensor) -> torch.Tensor:
        if ergo_layers.ErgoSPHierReduceScatter.is_eligible(x):
            return x[: x.shape[0] // 8] * 2.0
        return x[: x.shape[0] // 8]

    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
    torch._dynamo.reset()
    seen_envs: dict[int, object] = {}

    def _capture_backend(gm, example_inputs):
        tensor_in = next(v for v in example_inputs if isinstance(v, torch.Tensor))
        size = int(tensor_in.shape[0])
        seen_envs[size] = shape_variants.trace_shape_env(gm)
        return CompileCounter()(gm, example_inputs)

    compiled = torch.compile(_branch_fn, backend=_capture_backend)
    with shape_variants.warmup():
        t_512 = torch.ones((512, 8192), dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(t_512, 0)
        compiled(t_512)
        assert shape_variants.unsupported_reason(seen_envs[512], 1024) is not None
        assert shape_variants.unsupported_reason(seen_envs[512], 2048) is not None
        t_1024 = torch.ones((1024, 8192), dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(t_1024, 0)
        compiled(t_1024)
        assert shape_variants.unsupported_reason(seen_envs[1024], 512) is not None
        assert shape_variants.unsupported_reason(seen_envs[1024], 2048) is None

    # 4. Real TPU7x 8-core Mosaic lowering of split-H=4096x2 stream kernel at T=1024 & T=2048.
    from jax.sharding import NamedSharding

    mesh = AbstractMesh(
        (8,), ("d",), abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu")
    )
    order = (0, 1, 6, 7, 2, 3, 4, 5)
    local_fn = ergo_layers.ErgoSPHierReduceScatter.make_local_fn(order, "d")
    spec = P("d", None)
    sharding = NamedSharding(mesh, spec)
    with jax.sharding.use_abstract_mesh(mesh):
        for m_tok in (1024, 2048):
            hlo = (
                jax.jit(
                    jax.shard_map(
                        local_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
                    )
                )
                .trace(jax.ShapeDtypeStruct((8 * m_tok, 8192), jnp.bfloat16, sharding=sharding))
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )
            assert hlo.count("tpu_custom_call") >= 2


def test_ergo_sp_hierrs_tc_16_eligibility_and_lowering(monkeypatch) -> None:
    """Verify ERGO_SP_HIERRS_TC_16 opt-in gating, eligibility, and 16c zero-pad lowering."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    import torch
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    import vllm_torchtpu.models.ergo.layers as ergo_layers

    # Default OFF; opt-in via ERGO_SP_HIERRS_TC_16=1.
    monkeypatch.delenv("ERGO_SP_HIERRS_TC_16", raising=False)
    assert not ergo_layers._sp_hierrs_16_enabled()
    monkeypatch.setenv("ERGO_SP_HIERRS_TC_16", "1")
    assert ergo_layers._sp_hierrs_16_enabled()

    # Eligibility for 16-core 3D kernel_stream_16: BF16, T >= 512 and % 128 == 0, H=8192.
    for bad_t in (1, 16, 144, 256, 384, 576, 648):
        assert not ergo_layers.ErgoSPHierReduceScatter.is_eligible(
            torch.empty((bad_t, 8192), dtype=torch.bfloat16), num_devices=16
        )
    for good_t in (512, 1024, 2048, 4096):
        assert ergo_layers.ErgoSPHierReduceScatter.is_eligible(
            torch.empty((good_t, 8192), dtype=torch.bfloat16), num_devices=16
        )
    assert not ergo_layers.ErgoSPHierReduceScatter.is_eligible(
        torch.empty((4096, 8192), dtype=torch.float32), num_devices=16
    )

    # Real TPU7x 16-core Mosaic lowering on DCP=2 Gray-code mesh with zero pad ops.
    mesh = AbstractMesh(
        (16,), ("d",), abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu")
    )
    order = tuple(range(16))
    m2p = (0, 2, 3, 1, 4, 6, 7, 5)
    local_fn = ergo_layers.ErgoSPHierReduceScatter.make_local_fn(
        order, "d", mesh_to_phys_chip=m2p
    )
    spec = P("d", None)
    sharding = NamedSharding(mesh, spec)
    with jax.sharding.use_abstract_mesh(mesh):
        for m_tok in (1024, 4096):
            jaxpr = jax.make_jaxpr(
                jax.shard_map(
                    local_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
                )
            )(jax.ShapeDtypeStruct((16 * m_tok, 8192), jnp.bfloat16, sharding=sharding))
            assert "pad[" not in str(jaxpr)
            hlo = (
                jax.jit(
                    jax.shard_map(
                        local_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
                    )
                )
                .trace(jax.ShapeDtypeStruct((16 * m_tok, 8192), jnp.bfloat16, sharding=sharding))
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )
            assert hlo.count("tpu_custom_call") >= 1


def test_ergo_custom_placement_accepts_preselected_and_full_tensors() -> None:
    """ErgoRoutedExperts._select_local_experts and ErgoMoE._load_expert_output_norm_scale
    must accept both pre-selected [local_n, ...] tensors (from EP-filtered Run:AI
    scatter-gather) and full [global_n, ...] tensors (unfiltered / DefaultModelLoader)."""
    import torch

    from vllm_torchtpu.models.ergo import model as ergo_model

    fake_experts = ergo_model.ErgoRoutedExperts.__new__(ergo_model.ErgoRoutedExperts)
    fake_experts.layer_name = "layers.1.feed_forward.experts"
    fake_experts.local_num_experts = 4
    fake_experts.global_num_experts = 16
    fake_experts._ergo_local_expert_ids = (11, 2, 3, 14)

    full_w = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
    preselected_w = full_w[[11, 2, 3, 14]].clone()

    assert torch.equal(fake_experts._select_local_experts(full_w), preselected_w)
    assert torch.equal(fake_experts._select_local_experts(preselected_w), preselected_w)
    with pytest.raises(ValueError, match="ERGO_EXPERT_PLACEMENT requires stacked"):
        fake_experts._select_local_experts(torch.zeros(7, 8))

    fake_moe = ergo_model.ErgoMoE.__new__(ergo_model.ErgoMoE)
    fake_moe.n_local_physical_experts = 4
    fake_moe.n_logical_experts = 16
    fake_moe._ergo_local_expert_ids = (11, 2, 3, 14)

    param = torch.nn.Parameter(torch.zeros(4, 8, dtype=torch.bfloat16), requires_grad=False)
    full_s = torch.arange(16 * 8, dtype=torch.bfloat16).reshape(16, 8)
    preselected_s = full_s[[11, 2, 3, 14]].clone()

    fake_moe._load_expert_output_norm_scale(param, full_s)
    assert torch.equal(param.data, preselected_s)
    param.data.zero_()
    fake_moe._load_expert_output_norm_scale(param, preselected_s)
    assert torch.equal(param.data, preselected_s)
    with pytest.raises(ValueError, match="ERGO_EXPERT_PLACEMENT requires expert_output_norm.scale"):
        fake_moe._load_expert_output_norm_scale(param, torch.zeros(7, 8, dtype=torch.bfloat16))


def test_ergo_sp_fp8_attn_ag_eligibility_and_dispatch(monkeypatch) -> None:
    """Verify ERGO_SP_FP8_ATTN_AG eligibility checks, bit-exact JAX pre-AG FP8
    contraction, multi-layer SP collective elimination, and decode-path invariance."""
    from types import SimpleNamespace

    import torch

    from vllm_torchtpu.layers.adapter import dense_sequence_parallel
    from vllm_torchtpu.layers.adapter.quantization.fp8 import (
        KEEP_VLLM_LAYOUT_ATTR,
        VllmFp8LinearMethodTPU,
    )
    from vllm_torchtpu.models.ergo import layers as ergo_layers
    from vllm_torchtpu.models.ergo import model as ergo_model

    # 1. Eligibility checks (including W8A16 < sp_min_tokens allowance).
    def _make_linear(
        *,
        w8a16_max_rows: int = 0,
        online_fp8: bool = False,
        weight_scheme: str = "per_channel",
        requant_dtype: torch.dtype = torch.float8_e4m3fn,
        requant_block_size: int | None = None,
        blockwise_kernel: bool = False,
        bias: torch.Tensor | None = None,
        keep_layout: bool = False,
    ) -> torch.nn.Module:
        qm = VllmFp8LinearMethodTPU.__new__(VllmFp8LinearMethodTPU)
        qm.w8a16_max_rows = w8a16_max_rows
        qm.online_fp8 = online_fp8
        qm.online_fp8_policy = SimpleNamespace(weight_scheme=weight_scheme)
        qm._linear_quant_config = (
            "float8_e4m3fn",
            requant_dtype,
            requant_block_size,
            blockwise_kernel,
        )
        lin = torch.nn.Module()
        lin.quant_method = qm
        lin.bias = bias
        if keep_layout:
            setattr(lin, KEEP_VLLM_LAYOUT_ATTR, True)
        return lin

    assert ergo_model._supports_sp_prequantized_fp8(_make_linear(w8a16_max_rows=0), 512)
    assert ergo_model._supports_sp_prequantized_fp8(_make_linear(w8a16_max_rows=216), 512)
    assert not ergo_model._supports_sp_prequantized_fp8(_make_linear(w8a16_max_rows=512), 512)
    assert not ergo_model._supports_sp_prequantized_fp8(_make_linear(w8a16_max_rows=1024), 512)
    assert ergo_model._supports_sp_prequantized_fp8(
        _make_linear(online_fp8=True, weight_scheme="per_channel"), 512
    )
    assert not ergo_model._supports_sp_prequantized_fp8(
        _make_linear(online_fp8=True, weight_scheme="per_block"), 512
    )
    assert not ergo_model._supports_sp_prequantized_fp8(
        _make_linear(requant_block_size=128), 512
    )
    assert not ergo_model._supports_sp_prequantized_fp8(
        _make_linear(blockwise_kernel=True), 512
    )
    assert not ergo_model._supports_sp_prequantized_fp8(
        _make_linear(requant_dtype=torch.int8), 512
    )
    assert not ergo_model._supports_sp_prequantized_fp8(
        _make_linear(bias=torch.zeros(8)), 512
    )
    assert not ergo_model._supports_sp_prequantized_fp8(
        _make_linear(keep_layout=True), 512
    )
    unq = torch.nn.Module()
    unq.quant_method = object()
    assert not ergo_model._supports_sp_prequantized_fp8(unq, 512)

    # 2. Bit-exact JAX parity: per-shard quantize -> AG -> prequantized_fp8_matmul
    #    matches full-tensor BF16 AG -> xla_quantized_matmul bit-for-bit.
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        quantize_tensor,
        xla_quantized_matmul,
    )
    from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op

    key = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(key)
    tp = 8
    t_full, h_dim, n_out = 64, 256, 128
    x_full = jax.random.normal(k1, (t_full, h_dim), dtype=jnp.float32).astype(jnp.bfloat16)
    w_bf16 = jax.random.normal(k2, (n_out, h_dim), dtype=jnp.float32) * 0.1
    w_q_nk, w_scale = quantize_tensor(w_bf16, jnp.float8_e4m3fn, dim=-1)
    w_q_kn = jnp.swapaxes(w_q_nk, 0, 1)
    w_scale_1d = w_scale.reshape(-1)

    ref_out = xla_quantized_matmul(x_full, w_q_kn, w_scale_1d)
    shards = jnp.split(x_full, tp, axis=0)
    q_shards, s_shards = zip(
        *(fp8_linear_op._quantize_fp8_activations_jax(s) for s in shards)
    )
    x_q_ag = jnp.concatenate(q_shards, axis=0)
    x_s_ag = jnp.concatenate(s_shards, axis=0)
    sp_out = fp8_linear_op._prequantized_fp8_matmul_jax(
        x_q_ag, x_s_ag, w_q_kn, w_scale_1d
    )
    assert bool(jnp.array_equal(ref_out, sp_out)), (
        f"max diff={float(jnp.max(jnp.abs(ref_out.astype(jnp.float32) - sp_out.astype(jnp.float32))))}"
    )

    # 3. Multi-layer ErgoDecoderLayer SP dispatch & bit-exact parity + decode invariance.
    tp_size = 4
    num_tokens = 16
    shard_t = num_tokens // tp_size
    hidden = 8
    gen = torch.Generator().manual_seed(7)

    def _make_stub_layer(is_dense_mlp: bool) -> ergo_model.ErgoDecoderLayer:
        layer = ergo_model.ErgoDecoderLayer.__new__(ergo_model.ErgoDecoderLayer)
        torch.nn.Module.__init__(layer)
        w_qkv = torch.randn(hidden, 12, generator=gen, dtype=torch.bfloat16) * 0.25
        w_o = torch.randn(4, hidden, generator=gen, dtype=torch.bfloat16) * 0.25

        attn = ergo_model.ErgoAttention.__new__(ergo_model.ErgoAttention)
        torch.nn.Module.__init__(attn)
        attn.head_dim = 4
        attn.num_heads = 1
        attn.num_kv_heads = 1
        attn.q_size = 4
        attn.kv_size = 4
        attn._direct_tp_ar = None
        attn._sp_capable = True
        attn._sp_hierrs_tc = None
        attn.rotary_emb = None
        attn.q_norm = ergo_layers.ErgoRMSNorm(4, 1e-6)
        attn.k_norm = ergo_layers.ErgoRMSNorm(4, 1e-6)
        wqkv_mod = torch.nn.Module()
        wqkv_mod.weight = torch.nn.Parameter(w_qkv, requires_grad=False)
        wqkv_mod.forward = lambda x, w=w_qkv: (x @ w, None)  # type: ignore[method-assign]
        attn.wqkv = wqkv_mod
        attn.attn = lambda q, k, v: q
        attn.wo = lambda x, w=w_o: (x @ w, None)

        layer.attention_norm = ergo_layers.ErgoRMSNorm(hidden, 1e-6)
        layer.attention = attn
        layer.post_attention_norm = ergo_layers.ErgoRMSNorm(hidden, 1e-6)
        layer.post_attention_residual = ergo_layers.ErgoResidual(hidden)
        layer.ffn_norm = ergo_layers.ErgoRMSNorm(hidden, 1e-6)

        w_up = torch.randn(hidden, hidden, generator=gen, dtype=torch.bfloat16) * 0.25
        w_down = torch.randn(hidden, hidden, generator=gen, dtype=torch.bfloat16) * 0.25
        mlp = ergo_model.ErgoMLP.__new__(ergo_model.ErgoMLP)
        torch.nn.Module.__init__(mlp)
        mlp._sp_capable = True
        mlp._sp_fp8_up_ag = is_dense_mlp
        mlp._sp_hierrs_tc = None
        up_mod = torch.nn.Module()
        up_mod.weight = torch.nn.Parameter(w_up, requires_grad=False)
        up_mod.forward = lambda x, w=w_up: (x @ w, None)  # type: ignore[method-assign]
        mlp.up = up_mod
        mlp.down = lambda x, w=w_down: (x @ w, None)
        layer.feed_forward = mlp

        layer.post_ffn_norm = ergo_layers.ErgoRMSNorm(hidden, 1e-6)
        layer.post_ffn_residual = ergo_layers.ErgoResidual(hidden)
        return layer

    layer0 = _make_stub_layer(is_dense_mlp=True)
    layer1 = _make_stub_layer(is_dense_mlp=False)
    final_norm = ergo_layers.ErgoRMSNorm(hidden, 1e-6)

    bf16_ag_calls: list[tuple[int, int]] = []
    fp8_ag_calls: list[tuple[int, int]] = []

    def _run_two_layers(sp_fp8_attn_ag: bool, sp_active: bool = True):
        bf16_ag_calls.clear()
        fp8_ag_calls.clear()
        layer0.feed_forward._sp_fp8_up_ag = sp_fp8_attn_ag
        x0_full = torch.randn(
            num_tokens, hidden, generator=torch.Generator().manual_seed(123), dtype=torch.float32
        )
        positions = torch.arange(num_tokens, dtype=torch.int32)
        if not sp_active:
            monkeypatch.setattr(
                ergo_model,
                "tensor_model_parallel_all_reduce",
                lambda t: t * tp_size,
            )
            h = layer0.attention_norm(x0_full, out_dtype=torch.bfloat16)
            r, h = layer0(
                positions,
                x0_full,
                h,
                layer1.attention_norm,
                sp_active=False,
                num_tokens=num_tokens,
                sp_fp8_attn_ag=sp_fp8_attn_ag,
                gather_next=False,
            )
            r, h = layer1(
                positions,
                r,
                h,
                final_norm,
                sp_active=False,
                num_tokens=num_tokens,
                sp_fp8_attn_ag=sp_fp8_attn_ag,
                gather_next=True,
            )
            return r, h

        # Single-rank equivalent: tile shard `tp_size` times on AG and slice on RS.
        # Every shard is identical here so tiled AG == exact multi-rank AG.
        x0_rep = x0_full[:shard_t].repeat(tp_size, 1)
        r_sp = x0_rep[:shard_t].clone()
        h_sp = layer0.attention_norm(r_sp, out_dtype=torch.bfloat16)

        monkeypatch.setattr(
            dense_sequence_parallel,
            "all_gather_tokens",
            lambda t, nt: (
                bf16_ag_calls.append((t.shape[0], t.shape[1]))
                or t.repeat(tp_size, 1)[:nt]
            ),
        )
        monkeypatch.setattr(
            dense_sequence_parallel,
            "quantize_all_gather_linear",
            lambda lin, t, nt: (
                fp8_ag_calls.append((t.shape[0], t.shape[1]))
                or (t.repeat(tp_size, 1)[:nt] @ lin.weight)
            ),
        )
        monkeypatch.setattr(
            ergo_model,
            "tensor_model_parallel_reduce_scatter",
            lambda t, dim=0: (t * tp_size)[:shard_t],
        )
        monkeypatch.setattr(
            ergo_model.small_all_reduce_op,
            "_RANK",
            torch.tensor([0], dtype=torch.int32),
        )
        monkeypatch.setattr(
            ergo_model.small_all_reduce_op.shape_variants,
            "aot_cache_tag",
            lambda: "trace0",
        )

        h_in = (
            h_sp
            if sp_fp8_attn_ag
            else dense_sequence_parallel.all_gather_tokens(h_sp.contiguous(), num_tokens)
        )
        r_sp, h_mid = layer0(
            positions,
            r_sp,
            h_in,
            layer1.attention_norm,
            sp_active=True,
            num_tokens=num_tokens,
            tp_rank_buf=torch.tensor([0], dtype=torch.int32),
            sp_fp8_attn_ag=sp_fp8_attn_ag,
            gather_next=not sp_fp8_attn_ag,
        )
        r_sp, h_out = layer1(
            positions,
            r_sp,
            h_mid,
            final_norm,
            sp_active=True,
            num_tokens=num_tokens,
            tp_rank_buf=torch.tensor([0], dtype=torch.int32),
            sp_fp8_attn_ag=sp_fp8_attn_ag,
            gather_next=True,
        )
        return r_sp, h_out, list(bf16_ag_calls), list(fp8_ag_calls)

    r_ref, h_ref, bf16_ref, fp8_ref = _run_two_layers(sp_fp8_attn_ag=False)
    r_fp8, h_fp8, bf16_fp8, fp8_fp8 = _run_two_layers(sp_fp8_attn_ag=True)

    assert torch.equal(r_ref, r_fp8)
    assert torch.equal(h_ref, h_fp8)
    # Without P1: 5 BF16 AGs (l0 attn, l0 mlp, l1 attn, l1 mlp, final norm); 0 FP8 AGs.
    assert len(bf16_ref) == 5 and len(fp8_ref) == 0
    # With P1: l0 attn, l0 mlp.up, and l1 attn move to FP8 AG (3 calls); only l1 mlp + final norm stay BF16 AG (2 calls).
    assert len(fp8_fp8) == 3 and all(s == (shard_t, hidden) for s in fp8_fp8)
    assert len(bf16_fp8) == 2

    # Non-SP decode path never triggers quantize_all_gather_linear even with sp_fp8_attn_ag=True.
    r_dec_off, h_dec_off = _run_two_layers(sp_fp8_attn_ag=False, sp_active=False)
    r_dec_on, h_dec_on = _run_two_layers(sp_fp8_attn_ag=True, sp_active=False)
    assert torch.equal(r_dec_off, r_dec_on)
    assert torch.equal(h_dec_off, h_dec_on)
    assert len(fp8_ag_calls) == 0


def test_ergo_sparse_row_auto_tile_and_subtile(monkeypatch):
    """Per-bucket auto m_tile/subtile selection matches TPU v7x empirical law."""
    from vllm_torchtpu.layers.core import fused_moe_gmm as gmm

    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW", True)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS", 17)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS", 432)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_IB", 0)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE", 0)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SUBTILE", 0)

    expected = {
        1: (False, 16, 1024),
        16: (False, 16, 1024),
        18: (True, 16, 1024),
        72: (True, 16, 1024),
        128: (True, 32, 256),
        144: (True, 32, 256),
        180: (True, 32, 256),
        216: (True, 32, 256),
        256: (True, 32, 256),
        288: (True, 64, 512),
        432: (True, 64, 512),
    }
    for t, (exp_sr, exp_tile, exp_sub) in expected.items():
        ib = gmm._resolve_ergo_vmem_moe_ib(t, 4096)
        use_sr = gmm._should_use_ergo_sparse_row(t)
        m_tile = gmm._resolve_ergo_sparse_row_tile(t)
        sub = gmm._resolve_ergo_vmem_moe_subtile(
            ib, use_sparse_row=use_sr, m_tile=m_tile
        )
        assert (use_sr, m_tile, sub) == (exp_sr, exp_tile, exp_sub), (
            f"T={t}: got {(use_sr, m_tile, sub)}, expected {(exp_sr, exp_tile, exp_sub)}"
        )
        tib, tk_sub, tn2_sub, _ = gmm._ergo_vmem_stride0_eligible(
            32, ib, 1024, 1024, interpret=False, subtile=sub
        )
        assert ib % tib == 0 and 1024 % tk_sub == 0 and 1024 % tn2_sub == 0

    # Explicit int overrides take precedence over auto.
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE", 32)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SUBTILE", 512)
    assert gmm._resolve_ergo_sparse_row_tile(18) == 32
    assert gmm._should_use_ergo_sparse_row(18) is False
    assert gmm._should_use_ergo_sparse_row(72) is True
    assert gmm._resolve_ergo_vmem_moe_subtile(1024, use_sparse_row=True, m_tile=32) == 512


def test_ergo_split_shared_async_ar_and_sp_shared_async_rs(monkeypatch):
    """Verify ERGO_SPLIT_SHARED_ASYNC_AR=1 bypasses synchronous Pallas small_all_reduce
    for split shared AR (via 3D [1, T, H] view + retain) while keeping routed on
    _tp_all_reduce, and ERGO_SP_SHARED_ASYNC_RS=1 routes shared_partial to async XLA
    reduce_scatter while keeping routed_full on sp_hierrs_tc (both 0-ULP exact)."""
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.distributed import small_all_reduce_op
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel
    from vllm_torchtpu.models.ergo import model as ergo_model

    hidden = 64
    tp_size = 4
    t_decode = 16
    t_prefill = 16
    shard_t = t_prefill // tp_size
    gen = torch.Generator().manual_seed(77)

    def _make_stub_moe(*, split_async_ar: bool, sp_async_rs: bool, hierrs_calls: list, direct_calls: list):
        moe = ergo_model.ErgoMoE.__new__(ergo_model.ErgoMoE)
        torch.nn.Module.__init__(moe)
        moe.use_ep = True
        moe.tp_size = tp_size
        moe.dp_size = 1
        moe.dp_group = None
        moe.use_pack_collectives = True
        moe.use_bf16_combine = True
        moe.use_fused_expert_norm = True
        moe.skip_padded_tokens = False
        moe._pack_tp_ar = True
        moe._pack_tp_ar_max_tokens = 8
        moe._split_shared_async_ar = split_async_ar
        moe._sp_shared_async_rs = sp_async_rs
        moe._hist_counts = None
        moe._hist_slot_map = None
        moe.ep_num_replicas = 1
        moe.ep_size = tp_size
        moe.eps = 1e-6
        moe.experts = torch.nn.Identity()
        moe.expert_output_norm = torch.nn.Module()
        moe.expert_output_norm.scale = torch.nn.Parameter(torch.ones(2, hidden), requires_grad=False)

        class _DirectAR:
            def __call__(self, t: torch.Tensor) -> torch.Tensor:
                direct_calls.append(tuple(t.shape))
                return t * tp_size

        class _HierRS:
            armed = True

            def __call__(self, t: torch.Tensor) -> torch.Tensor:
                hierrs_calls.append(tuple(t.shape))
                return (t * tp_size)[: t.shape[0] // tp_size]

        moe._direct_tp_ar = _DirectAR()
        moe._sp_hierrs_tc = _HierRS()
        moe.route = lambda x: (  # type: ignore[method-assign]
            torch.ones(x.shape[0], 2, dtype=torch.float32),
            torch.zeros(x.shape[0], 2, dtype=torch.int32),
        )
        moe._shared_expert = lambda x: (x * 0.5).to(x.dtype)  # type: ignore[method-assign]
        return moe

    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
    monkeypatch.setattr(
        ergo_model,
        "_fused_expert_output",
        lambda experts, x, w, ids, scale, eps, **kw: (x * 0.25).to(x.dtype),
    )

    ar_shapes: list[tuple[int, ...]] = []
    retain_calls: list[tuple[int, ...]] = []
    rs_shapes: list[tuple[int, ...]] = []

    monkeypatch.setattr(
        ergo_model,
        "tensor_model_parallel_all_reduce",
        lambda t: (ar_shapes.append(tuple(t.shape)) or (t * tp_size)),
    )
    monkeypatch.setattr(
        small_all_reduce_op,
        "retain",
        lambda t: (retain_calls.append(tuple(t.shape)) or t),
    )
    monkeypatch.setattr(
        ergo_model,
        "tensor_model_parallel_reduce_scatter",
        lambda t, dim=0: (rs_shapes.append(tuple(t.shape)) or (t * tp_size)[: t.shape[0] // tp_size]),
    )
    monkeypatch.setattr(
        dense_sequence_parallel,
        "all_gather_tokens",
        lambda t, nt: t.repeat(tp_size, 1)[:nt],
    )

    # 1. Decode ERGO_SPLIT_SHARED_ASYNC_AR=0 vs 1
    x_dec = torch.randn(t_decode, hidden, generator=gen, dtype=torch.bfloat16)
    direct_off: list = []
    moe_off = _make_stub_moe(split_async_ar=False, sp_async_rs=False, hierrs_calls=[], direct_calls=direct_off)
    r_off, s_off = moe_off(x_dec)
    assert direct_off == [(t_decode, hidden), (t_decode, hidden)]
    assert ar_shapes == []

    direct_on: list = []
    moe_on = _make_stub_moe(split_async_ar=True, sp_async_rs=False, hierrs_calls=[], direct_calls=direct_on)
    r_on, s_on = moe_on(x_dec)
    assert torch.equal(r_off, r_on)
    assert torch.equal(s_off, s_on)
    # Shared bypassed _direct_tp_ar via 3D [1, T, H] tensor_model_parallel_all_reduce + retain;
    # routed stayed on 2D _direct_tp_ar.
    assert ar_shapes == [(1, t_decode, hidden)]
    assert retain_calls == [(t_decode, hidden)]
    assert direct_on == [(t_decode, hidden)]
    # Verify 3D view explicitly fails small_all_reduce_op._fits (dim == 2 gate).
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(small_all_reduce_op, "_in_warmup", lambda: True)
    assert small_all_reduce_op._fits(x_dec, 64) is True
    assert small_all_reduce_op._fits(x_dec.unsqueeze(0), 64) is False

    # 2. Prefill SP ERGO_SP_SHARED_ASYNC_RS=0 vs 1
    x_sp = torch.randn(shard_t, hidden, generator=gen, dtype=torch.bfloat16)
    tp_rank_buf = torch.tensor([0], dtype=torch.int32)
    hierrs_off: list = []
    moe_sp_off = _make_stub_moe(split_async_ar=False, sp_async_rs=False, hierrs_calls=hierrs_off, direct_calls=[])
    rsp_off, ssp_off = moe_sp_off.forward_sp(x_sp, t_prefill, tp_rank_buf)
    assert hierrs_off == [(t_prefill, hidden), (t_prefill, hidden)]
    assert rs_shapes == []

    hierrs_on: list = []
    moe_sp_on = _make_stub_moe(split_async_ar=False, sp_async_rs=True, hierrs_calls=hierrs_on, direct_calls=[])
    rsp_on, ssp_on = moe_sp_on.forward_sp(x_sp, t_prefill, tp_rank_buf)
    assert torch.equal(rsp_off, rsp_on)
    assert torch.equal(ssp_off, ssp_on)
    # Shared routed to async XLA reduce_scatter; routed_full kept on sp_hierrs_tc.
    assert rs_shapes == [(t_prefill, hidden)]
    assert hierrs_on == [(t_prefill, hidden)]

    # 3. Prefill SP ERGO_SP_SHARED_ASYNC_RS=fp32 passes float32 to async RS and returns bf16.
    rs_dtypes: list = []
    monkeypatch.setattr(
        ergo_model,
        "tensor_model_parallel_reduce_scatter",
        lambda t, dim=0: (
            rs_dtypes.append(t.dtype) or (t * tp_size)[: t.shape[0] // tp_size]
        ),
    )
    hierrs_fp32: list = []
    moe_sp_fp32 = _make_stub_moe(split_async_ar=False, sp_async_rs=True, hierrs_calls=hierrs_fp32, direct_calls=[])
    moe_sp_fp32._sp_shared_async_rs_mode = "fp32"
    rsp_f32, ssp_f32 = moe_sp_fp32.forward_sp(x_sp, t_prefill, tp_rank_buf)
    assert rs_dtypes == [torch.float32]
    assert ssp_f32.dtype == x_sp.dtype
    assert hierrs_fp32 == [(t_prefill, hidden)]
    assert torch.allclose(ssp_f32.float(), ssp_off.float(), atol=1e-2, rtol=1e-2)

    # 4. Decode ERGO_SPLIT_SHARED_ASYNC_AR=fp32 promotes 3D async AR to float32 and returns bf16.
    ar_calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    monkeypatch.setattr(
        ergo_model,
        "tensor_model_parallel_all_reduce",
        lambda t: ar_calls.append((tuple(t.shape), t.dtype)) or (t * tp_size),
    )
    moe_ar_fp32 = _make_stub_moe(split_async_ar=True, sp_async_rs=False, hierrs_calls=[], direct_calls=[])
    moe_ar_fp32._split_shared_async_ar_mode = "fp32"
    x_dec = torch.randn(180, hidden, generator=gen, dtype=torch.bfloat16)
    ar_out = moe_ar_fp32._tp_all_reduce_async(x_dec)
    assert ar_calls == [((1, 180, hidden), torch.float32)]
    assert ar_out.shape == x_dec.shape and ar_out.dtype == torch.bfloat16
    assert torch.allclose(ar_out.float(), (x_dec.float() * tp_size), atol=1e-2, rtol=1e-2)


def test_ergo_sparse_row_hbm_out_budget_and_bit_exact(monkeypatch):
    """Verify ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT fits T=512..720 in 54.4 MiB VMEM
    on TP=16 (E_local=16) and is 0-ULP bit-identical to VMEM-resident sparse-row."""
    import types

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.layers.core import fused_moe_gmm as gmm

    # 1. VMEM eligibility check on TPU v7x (64 MiB VMEM, 85% = 54.4 MiB, E_local=16).
    fake_tpu_info = types.SimpleNamespace(vmem_capacity_bytes=64 * 1024 * 1024)
    monkeypatch.setattr(gmm.pltpu, "get_tpu_info", lambda: fake_tpu_info)
    monkeypatch.setattr(gmm, "_ERGO_SMALL_BATCH_VMEM_MOE", True)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_MAX_TOKENS", 720)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW", True)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS", 17)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS", 720)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE", 0)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SUBTILE", 0)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_IB", 0)

    e, h, inter = 16, 8192, 4096
    w1_s = jax.ShapeDtypeStruct((e, h, inter), jnp.float4_e2m1fn)
    w2_s = jax.ShapeDtypeStruct((e, inter, h), jnp.float4_e2m1fn)
    s1_s = jax.ShapeDtypeStruct((e, h // 32, inter), jnp.uint8)
    s2_s = jax.ShapeDtypeStruct((e, inter // 32, h), jnp.uint8)
    ns_s = jax.ShapeDtypeStruct((e, h), jnp.float32)

    def _can(t: int) -> bool:
        x_s = jax.ShapeDtypeStruct((t, h), jnp.bfloat16)
        return gmm.can_use_ergo_small_batch_vmem_moe(
            x_s, w1_s, w2_s, s1_s, s2_s, None, None, ns_s,
            activation="relu2_no_mul", rhs_quant_dtype=None, topk=8,
        )

    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT_RAW", "0")
    assert _can(432) is True
    assert _can(512) is False
    assert _can(576) is False
    assert _can(648) is False

    for mode in ("auto", "1"):
        monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT_RAW", mode)
        for t in (432, 512, 540, 576, 640, 648):
            assert _can(t) is True, f"mode={mode} T={t} should fit VMEM"
        # T=720 hits CompileTimeScopedVmemOom on TPU v7x silicon -> must fall back.
        assert _can(720) is False

    # 2. 0-ULP bit-exact CPU interpret parity on non-m_tile-multiple T=40 (m=48, m_tile=32 -> tail 16)
    #    and empty-routing batch (_run_empty).
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE", 32)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SUBTILE", 1024)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_IB", 1024)
    key = jax.random.PRNGKey(20261206)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    t_small, e_small, h_small, i_small, topk_s = 40, 4, 1024, 1024, 2
    x = jax.random.normal(k1, (t_small, h_small), dtype=jnp.bfloat16)
    w1 = jax.random.normal(k2, (e_small, h_small, i_small)).astype(jnp.float8_e4m3fn)
    w2 = jax.random.normal(k3, (e_small, i_small, h_small)).astype(jnp.float8_e4m3fn)
    s1 = jnp.full((e_small, h_small // 32, i_small), 127, dtype=jnp.uint8)
    s2 = jnp.full((e_small, i_small // 32, h_small), 127, dtype=jnp.uint8)
    ns = (jax.random.normal(k4, (e_small, h_small)) * 0.1 + 1.0).astype(jnp.float32)
    ids = jax.random.randint(k5, (t_small, topk_s), 0, e_small, dtype=jnp.int32)
    w_act = jax.nn.softmax(jax.random.normal(k1, (t_small, topk_s)), axis=-1).astype(jnp.float32)
    w_empty = jnp.zeros_like(w_act)

    for w_in in (w_act, w_empty):
        monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT_RAW", "0")
        out_res = gmm.ergo_small_batch_vmem_moe(
            x, w1, w2, s1, s2, w_in, ids, ns, 1e-6, interpret=True
        )
        monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT_RAW", "1")
        out_hbm = gmm.ergo_small_batch_vmem_moe(
            x, w1, w2, s1, s2, w_in, ids, ns, 1e-6, interpret=True
        )
        assert bool(jnp.array_equal(out_res, out_hbm)), "HBM-out sparse-row must be 0-ULP bit-exact!"


def test_ergo_shared_expert_w8a16_opt_in(monkeypatch):
    """ERGO_SHARED_EXPERT_W8A16 is strictly default-OFF, gated on N_local <= 512,
    and raises only shared_up_proj / shared_down_proj w8a16_max_rows."""
    import types

    from vllm_torchtpu.models.ergo.layers import maybe_enable_shared_expert_w8a16

    def _mk_proj(rows: int = 216):
        return types.SimpleNamespace(
            quant_method=types.SimpleNamespace(w8a16_max_rows=rows)
        )

    # 1. Default OFF (unset or "0") leaves w8a16_max_rows untouched.
    monkeypatch.delenv("ERGO_SHARED_EXPERT_W8A16", raising=False)
    up, dn = _mk_proj(216), _mk_proj(216)
    assert maybe_enable_shared_expert_w8a16(up, dn, local_intermediate_size=512) == 0
    assert up.quant_method.w8a16_max_rows == 216
    assert dn.quant_method.w8a16_max_rows == 216

    # 2. Enabled ("1") with N_local=512 (8c TP=16) raises both to 4096.
    monkeypatch.setenv("ERGO_SHARED_EXPERT_W8A16", "1")
    up, dn, other = _mk_proj(216), _mk_proj(216), _mk_proj(216)
    assert maybe_enable_shared_expert_w8a16(up, dn, local_intermediate_size=512) == 4096
    assert up.quant_method.w8a16_max_rows == 4096
    assert dn.quant_method.w8a16_max_rows == 4096
    assert other.quant_method.w8a16_max_rows == 216

    # 3. Gated OFF on 4C TP=8 (N_local=1024 > 512).
    up, dn = _mk_proj(216), _mk_proj(216)
    assert maybe_enable_shared_expert_w8a16(up, dn, local_intermediate_size=1024) == 0
    assert up.quant_method.w8a16_max_rows == 216
    assert dn.quant_method.w8a16_max_rows == 216

    # 4. Explicit positive integer overrides default 4096 and never lowers higher existing value.
    up, dn = _mk_proj(8192), _mk_proj(216)
    assert (
        maybe_enable_shared_expert_w8a16(
            up, dn, local_intermediate_size=256, env_val="4096"
        )
        == 8192
    )
    assert up.quant_method.w8a16_max_rows == 8192
    assert dn.quant_method.w8a16_max_rows == 4096

    # 5. Gracefully skips unquantized layers (quant_method=None).
    no_qm = types.SimpleNamespace(quant_method=None)
    assert maybe_enable_shared_expert_w8a16(no_qm, no_qm, local_intermediate_size=512) == 0


def test_ergo_sp_hierag_tc_16_eligibility_and_tpu7x_lowering(monkeypatch):
    """Verify ErgoSPHierAllGather eligibility guards and 16-core TPU7x lowering
    for both bf16 (MoE SP AG) and uint8 (FP8 Attn/MLP0 SP AG) with zero pad ops."""
    import torch

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import AbstractDevice, AbstractMesh, PartitionSpec as P, use_abstract_mesh

    from vllm_torchtpu.models.ergo.layers import ErgoSPHierAllGather

    # 1. Eligibility guards across dtypes, chunk_rows, hidden dims, and compiling branch.
    for dt in (torch.bfloat16, torch.uint8, torch.float8_e4m3fn):
        for chunk_rows in (32, 64, 128, 256):
            assert ErgoSPHierAllGather.is_eligible(torch.empty((chunk_rows, 8192), dtype=dt))
        assert not ErgoSPHierAllGather.is_eligible(torch.empty((16, 8192), dtype=dt))
        assert not ErgoSPHierAllGather.is_eligible(torch.empty((256, 1), dtype=dt))
        assert not ErgoSPHierAllGather.is_eligible(torch.empty((256, 256), dtype=dt))
    assert not ErgoSPHierAllGather.is_eligible(torch.empty((256, 8192), dtype=torch.float32))
    assert not ErgoSPHierAllGather.is_eligible(torch.empty((2, 128, 8192), dtype=torch.bfloat16))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not ErgoSPHierAllGather.is_eligible(torch.empty((256, 8192), dtype=torch.bfloat16))

    # 2. TPU7x 16-core Mosaic lowering with hanu Gray-code m2p (zero pad ops).
    mesh16 = AbstractMesh(
        (16,),
        ("ep",),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    order = tuple(range(16))
    m2p = (4, 6, 7, 5, 0, 2, 3, 1)
    local_fn = ErgoSPHierAllGather.make_local_fn(order, "ep", mesh_to_phys_chip=m2p)
    spec = P("ep", None)
    fn = jax.jit(
        jax.shard_map(
            local_fn, mesh=mesh16, in_specs=spec, out_specs=spec, check_vma=False
        )
    )
    sh16 = jax.sharding.NamedSharding(mesh16, spec)
    with use_abstract_mesh(mesh16):
        for dt in (jnp.bfloat16, jnp.uint8, jnp.float8_e4m3fn):
            for total_t in (512, 1024, 2048, 4096):
                hlo = (
                    fn.trace(
                        jax.ShapeDtypeStruct((total_t, 8192), dt, sharding=sh16)
                    )
                    .lower(lowering_platforms=("tpu",))
                    .as_text()
                )
                assert "custom_call" in hlo
                assert "stablehlo.pad" not in hlo, f"Unexpected pad in HLO for {dt} T={total_t}"


def test_ergo_r2_prefill_balance_partition_and_skew() -> None:
    """Replicated prefill routing partitions every (token, slot) exactly once and crushes skew."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    np = pytest.importorskip("numpy")

    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        build_ergo_replica_shifts,
        route_replicated_prefill_experts,
    )

    rng = np.random.default_rng(20261208)

    for ep, e_tot, r_cnt, mode, min_tok in (
        (16, 256, 2, "load", 64),
        (16, 256, 2, "load", 0),
        (16, 256, 2, "parity", 64),
        (32, 256, 2, "load", 32),
        (8, 64, 3, "load", 16),
    ):
        n_prim = e_tot // ep
        shifts = build_ergo_replica_shifts(e_tot, ep, r_cnt)
        # Inverse table: (rank, local_slot) -> global expert id.
        inv_e = np.empty((ep, n_prim * r_cnt), dtype=np.int32)
        for r in range(ep):
            for k in range(r_cnt):
                for j in range(n_prim):
                    inv_e[r, k * n_prim + j] = ((r - shifts[k][j]) % ep) * n_prim + j

        t_tok, top_k = 1024, 8
        # Build heavily skewed batch: ranks 0..2 get ~3x average tokens, plus cold experts + padded tail.
        probs = np.ones(e_tot, dtype=np.float64)
        probs[: 3 * n_prim] = 6.0
        probs[-n_prim:] = 0.08  # cold experts (< min_tok)
        probs /= probs.sum()
        ids_np = np.empty((t_tok, top_k), dtype=np.int32)
        for t in range(t_tok):
            ids_np[t] = rng.choice(e_tot, size=top_k, replace=False, p=probs)
        w_np = rng.uniform(0.05, 0.25, size=(t_tok, top_k)).astype(np.float32)
        # Zero out final 32 padded tokens + inject -1 on final 8.
        w_np[-32:] = 0.0
        ids_np[-8:] = -1

        ids_j = jnp.asarray(ids_np)
        w_j = jnp.asarray(w_np)
        ranks_j = jnp.arange(ep, dtype=jnp.int32)
        route_all = jax.jit(
            jax.vmap(
                lambda r: route_replicated_prefill_experts(
                    ids_j,
                    w_j,
                    r,
                    ep_size=ep,
                    n_prim=n_prim,
                    ep_num_replicas=r_cnt,
                    mode=mode,
                    min_tok=min_tok,
                )
            )
        )
        out_ids, out_w = jax.device_get(route_all(ranks_j))

        # 1. Exact partition invariant: every valid (t, k) assigned to exactly ONE rank
        #    at a local slot whose global expert matches ids_np[t, k], with identical weight.
        owned = out_ids >= 0
        valid_gt = (ids_np >= 0) & (ids_np < e_tot) & (w_np != 0)
        assert np.array_equal(owned.sum(axis=0), valid_gt.astype(np.int32))
        assert np.all(out_w[~owned] == 0.0)
        assert np.allclose(out_w.sum(axis=0), np.where(valid_gt, w_np, 0.0), atol=0.0, rtol=0.0)
        # Verify global expert identity at assigned (rank, local_slot).
        r_idx, t_idx, k_idx = np.nonzero(owned)
        slot_idx = out_ids[r_idx, t_idx, k_idx]
        assert np.all((slot_idx >= 0) & (slot_idx < n_prim * r_cnt))
        assert np.array_equal(inv_e[r_idx, slot_idx], ids_np[t_idx, k_idx])

        # 2. Cold experts (cnt < min_tok) must never touch replica slots [n_prim..n_prim*R).
        if min_tok > 0:
            cnt = np.bincount(ids_np[valid_gt], minlength=e_tot)
            cold_experts = set(np.nonzero(cnt < min_tok)[0].tolist())
            replica_mask = owned & (out_ids >= n_prim)
            rr, rt, rk = np.nonzero(replica_mask)
            for r_v, s_v in zip(rr.tolist(), out_ids[rr, rt, rk].tolist()):
                assert int(inv_e[r_v, s_v]) not in cold_experts

        # 3. Empty/all-padded batch -> zero owned pairs across all ranks.
        z_ids, z_w = jax.device_get(
            jax.vmap(
                lambda r: route_replicated_prefill_experts(
                    ids_j,
                    jnp.zeros_like(w_j),
                    r,
                    ep_size=ep,
                    n_prim=n_prim,
                    ep_num_replicas=r_cnt,
                    mode=mode,
                    min_tok=min_tok,
                )
            )(ranks_j)
        )
        assert int((z_ids >= 0).sum()) == 0
        assert float(np.abs(z_w).max()) == 0.0

    # 4. Skewed T=4096 EP=16 R=2 load-balance verification: mode="load" crushes primary skew.
    ep, e_tot, r_cnt = 16, 256, 2
    n_prim = e_tot // ep
    t_tok, top_k = 4096, 8
    probs = np.ones(e_tot, dtype=np.float64)
    probs[: 3 * n_prim] = 4.5  # ranks 0..2 get ~2.6x average load!
    probs /= probs.sum()
    ids_np = np.empty((t_tok, top_k), dtype=np.int32)
    for t in range(t_tok):
        ids_np[t] = rng.choice(e_tot, size=top_k, replace=False, p=probs)
    w_np = np.full((t_tok, top_k), 0.125, dtype=np.float32)

    prim_loads = np.bincount(ids_np.reshape(-1) // n_prim, minlength=ep)
    mean_load = prim_loads.mean()
    prim_ratio = prim_loads.max() / mean_load
    assert prim_ratio > 2.2

    ranks_j = jnp.arange(ep, dtype=jnp.int32)
    load_ids, _ = jax.device_get(
        jax.vmap(
            lambda r: route_replicated_prefill_experts(
                jnp.asarray(ids_np),
                jnp.asarray(w_np),
                r,
                ep_size=ep,
                n_prim=n_prim,
                ep_num_replicas=r_cnt,
                mode="load",
                min_tok=64,
            )
        )(ranks_j)
    )
    par_ids, _ = jax.device_get(
        jax.vmap(
            lambda r: route_replicated_prefill_experts(
                jnp.asarray(ids_np),
                jnp.asarray(w_np),
                r,
                ep_size=ep,
                n_prim=n_prim,
                ep_num_replicas=r_cnt,
                mode="parity",
                min_tok=64,
            )
        )(ranks_j)
    )
    load_ratio = (load_ids >= 0).sum(axis=(1, 2)).max() / mean_load
    par_ratio = (par_ids >= 0).sum(axis=(1, 2)).max() / mean_load
    assert load_ratio < 1.15, f"Expected load_ratio < 1.15, got {load_ratio:.4f}"
    assert load_ratio < par_ratio - 0.30, (
        f"Expected damped diffusion ({load_ratio:.4f}) to beat parity ({par_ratio:.4f})"
    )


def test_ergo_r2_prefill_balance_fused_moe_func_parity(monkeypatch) -> None:
    """End-to-end fused_moe_func parity: ERGO_R2_PREFILL_BALANCE matches primary-only EP sum."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    np = pytest.importorskip("numpy")

    import vllm_torchtpu.layers.core.fused_moe_gmm as fm
    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        build_ergo_replica_shifts,
        fused_moe_func,
    )

    def _cpu_gmm_wrapper(
        lhs,
        rhs,
        rhs_scale,
        rhs_bias,
        group_sizes,
        group_offset,
        zero_initialize=False,
        fuse_act=None,
        preferred_element_type=None,
        rhs_quant_dtype=None,
        expected_m=None,
    ):
        del rhs_scale, rhs_bias, group_offset, zero_initialize, rhs_quant_dtype, expected_m
        m = lhs.shape[0]
        local_e = rhs.shape[0]
        ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
        valid_count = ends[-1]
        row_idx = jnp.arange(m, dtype=jnp.int32)
        e_of_row = jnp.clip(jnp.searchsorted(ends, row_idx, side="right"), 0, local_e - 1)
        out = jnp.einsum(
            "mk,mkn->mn",
            lhs.astype(jnp.float32),
            rhs[e_of_row].astype(jnp.float32),
        )
        if fuse_act == "relu2_no_mul":
            r = jnp.maximum(out, 0.0)
            out = r * r
        out_dt = preferred_element_type or lhs.dtype
        out = out.astype(out_dt)
        # Inject NaN past valid_count to verify prefix-only safety on TPU/CPU.
        return jnp.where((row_idx < valid_count)[:, None], out, jnp.asarray(jnp.nan, dtype=out_dt))

    monkeypatch.setattr(fm, "gmm_wrapper", _cpu_gmm_wrapper)

    ep, n_prim, r_cnt = 4, 4, 2
    e_tot = ep * n_prim
    t_tok, h, inter, top_k = 256, 128, 128, 4
    rng = np.random.default_rng(77)

    x_bf16 = jnp.asarray(rng.normal(0.0, 0.5, size=(t_tok, h)), dtype=jnp.bfloat16)
    w1_full = jnp.asarray(rng.normal(0.0, 0.08, size=(e_tot, h, inter)), dtype=jnp.bfloat16)
    w2_full = jnp.asarray(rng.normal(0.0, 0.08, size=(e_tot, inter, h)), dtype=jnp.bfloat16)
    norm_full = jnp.asarray(rng.uniform(0.7, 1.3, size=(e_tot, h)), dtype=jnp.float32)

    # Skewed routing with hot experts (>= 32 tok) + cold experts (< 32 tok) + padded tail.
    probs = np.ones(e_tot, dtype=np.float64)
    probs[:n_prim] = 6.0
    probs[-n_prim:] = 0.2
    probs /= probs.sum()
    ids_np = np.empty((t_tok, top_k), dtype=np.int32)
    for t in range(t_tok):
        ids_np[t] = rng.choice(e_tot, size=top_k, replace=False, p=probs)
    w_np = rng.uniform(0.1, 0.4, size=(t_tok, top_k)).astype(np.float32)
    w_np[-16:] = 0.0  # padded tail tokens
    ids_j = jnp.asarray(ids_np)
    w_j = jnp.asarray(w_np)

    shifts = build_ergo_replica_shifts(e_tot, ep, r_cnt)

    def _run_all_ranks(balance_mode: str, min_tok: int) -> np.ndarray:
        monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE", balance_mode)
        monkeypatch.setenv("ERGO_R2_PREFILL_MIN_TOK", str(min_tok))
        monkeypatch.setattr(fm, "_ERGO_SMALL_BATCH_VMEM_MOE", False)
        total = np.zeros((t_tok, h), dtype=np.float32)
        for r in range(ep):
            slot_e = [
                ((r - shifts[k][j]) % ep) * n_prim + j
                for k in range(r_cnt)
                for j in range(n_prim)
            ]
            idx = jnp.asarray(slot_e, dtype=jnp.int32)
            out_r = fused_moe_func(
                x_bf16,
                w1_full[idx],
                w2_full[idx],
                None,
                None,
                None,
                None,
                w_j,
                ids_j,
                jnp.int32(r * n_prim),
                topk=top_k,
                activation="relu2_no_mul",
                use_ep=True,
                use_sparse_core=False,
                skip_padded_tokens=True,
                expert_output_norm_scale=norm_full[idx],
                expert_output_norm_eps=1e-6,
                ep_num_replicas=r_cnt,
                ep_size=ep,
            )
            total += np.asarray(out_r, dtype=np.float32)
        return total

    ref = _run_all_ranks("0", 32)
    # Padded tail must stay strictly zero and non-NaN.
    assert np.all(np.isfinite(ref))
    assert float(np.abs(ref[-16:]).max()) == 0.0

    for mode in ("load", "parity"):
        cand = _run_all_ranks(mode, 32)
        assert np.all(np.isfinite(cand))
        assert float(np.abs(cand[-16:]).max()) == 0.0
        max_abs = float(np.abs(cand - ref).max())
        denom = float(np.linalg.norm(ref) * np.linalg.norm(cand)) + 1e-12
        cos = float(np.sum(ref * cand) / denom)
        assert max_abs < 1.5e-2, f"mode={mode} max_abs={max_abs}"
        assert cos > 0.99999, f"mode={mode} cos={cos}"


def test_ergo_r2_prefill_balance_tpu7x_lowering(monkeypatch) -> None:
    """Production T=4096 EP=16 R=2 fused_moe_func lowers cleanly to TPU7x with zero collectives."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

    from vllm_torchtpu.layers.core.fused_moe_gmm import fused_moe_func

    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE", "1")
    monkeypatch.setenv("ERGO_R2_PREFILL_MIN_TOK", "64")

    mesh1 = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    t_tok, h, inter, top_k = 4096, 8192, 4096, 8
    ep_size, r_cnt, local_e = 16, 2, 32
    with use_abstract_mesh(mesh1):
        fn = jax.jit(
            lambda x, w1, w2, w, ids, ns, es: fused_moe_func(
                x,
                w1,
                w2,
                None,
                None,
                None,
                None,
                w,
                ids,
                es,
                topk=top_k,
                activation="relu2_no_mul",
                use_ep=True,
                use_sparse_core=True,
                skip_padded_tokens=True,
                expert_output_norm_scale=ns,
                expert_output_norm_eps=1e-6,
                ep_num_replicas=r_cnt,
                ep_size=ep_size,
            )
        )
        hlo = (
            fn.trace(
                jax.ShapeDtypeStruct((t_tok, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((local_e, h, inter), jnp.bfloat16),
                jax.ShapeDtypeStruct((local_e, inter, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((t_tok, top_k), jnp.float32),
                jax.ShapeDtypeStruct((t_tok, top_k), jnp.int32),
                jax.ShapeDtypeStruct((local_e, h), jnp.float32),
                jax.ShapeDtypeStruct((), jnp.int32),
            )
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
    assert "gmm_v2" in hlo
    assert "ergo_expert_major_rms_norm_e32_h8192" in hlo
    assert "all-gather" not in hlo and "all-reduce" not in hlo and "all-to-all" not in hlo


def test_ergo_sparse_row_tile64_min_t(monkeypatch):
    """ERGO_VMEM_MOE_SPARSE_ROW_TILE64_MIN_T moves the auto m_tile=64 threshold
    down (default 257 keeps the 16 / 32 / 64 law); explicit tiles still win."""
    from vllm_torchtpu.layers.core import fused_moe_gmm as gmm

    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE", 0)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE16_MAX_T", 72)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE64_MIN_T", 257)
    assert [gmm._resolve_ergo_sparse_row_tile(t) for t in (72, 108, 144, 216, 256, 288)] == [
        16,
        32,
        32,
        32,
        32,
        64,
    ]
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE16_MAX_T", 144)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE64_MIN_T", 180)
    assert [gmm._resolve_ergo_sparse_row_tile(t) for t in (72, 108, 144, 145, 179, 180, 216)] == [
        16,
        16,
        16,
        32,
        32,
        64,
        64,
    ]
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE", 32)
    assert gmm._resolve_ergo_sparse_row_tile(216) == 32


def test_ergo_r2_prefill_balance_smem_bit_exact_and_hlo_reduction(monkeypatch) -> None:
    """ERGO_R2_PREFILL_BALANCE_SMEM=1 is 0-diff bit-exact with the JAX loop and
    replaces ~600 unrolled HLO ops/layer with a single TPU7x SMEM custom-call."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    np = pytest.importorskip("numpy")
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        fused_moe_func,
        route_replicated_prefill_experts,
    )

    rng = np.random.default_rng(1234)
    for ep, n_prim, t_tok, top_k, min_tok in [
        (4, 4, 256, 4, 32),
        (16, 16, 1024, 8, 64),
    ]:
        e_tot = ep * n_prim
        probs = np.ones(e_tot, dtype=np.float64)
        probs[: 2 * n_prim] = 5.0
        probs[-n_prim:] = 0.2
        probs /= probs.sum()
        ids_np = np.empty((t_tok, top_k), dtype=np.int32)
        for t in range(t_tok):
            ids_np[t] = rng.choice(e_tot, size=top_k, replace=False, p=probs)
        w_np = rng.uniform(0.05, 0.3, size=(t_tok, top_k)).astype(np.float32)
        w_np[-17:] = 0.0
        ids_j = jnp.asarray(ids_np)
        w_j = jnp.asarray(w_np)
        # Call per-rank (as in real SPMD serving) rather than jax.vmap so TPU
        # Mosaic SMEM keeps a scalar (1,) rank buffer instead of a 2D vmapped window.
        monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE_SMEM", "0")
        ref_fn = jax.jit(
            lambda r: route_replicated_prefill_experts(
                ids_j, w_j, r, ep_size=ep, n_prim=n_prim, ep_num_replicas=2, mode="load", min_tok=min_tok
            )
        )
        ref_pairs = [jax.device_get(ref_fn(jnp.int32(r))) for r in range(ep)]

        monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE_SMEM", "1")
        got_fn = jax.jit(
            lambda r: route_replicated_prefill_experts(
                ids_j, w_j, r, ep_size=ep, n_prim=n_prim, ep_num_replicas=2, mode="load", min_tok=min_tok
            )
        )
        got_pairs = [jax.device_get(got_fn(jnp.int32(r))) for r in range(ep)]

        for r, ((got_ids, got_w), (ref_ids, ref_w)) in enumerate(zip(got_pairs, ref_pairs)):
            np.testing.assert_array_equal(got_ids, ref_ids, err_msg=f"ep={ep} rank={r} ids")
            np.testing.assert_array_equal(got_w, ref_w, err_msg=f"ep={ep} rank={r} weights")

    # TPU7x lowering comparison on production T=4096 EP=16 R=2: SMEM cuts HLO
    # ops by >400/layer and emits the single ergo_r2_prefill_diffusion custom-call.
    mesh1 = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    t_tok, h, inter, top_k = 4096, 8192, 4096, 8
    ep_size, r_cnt, local_e = 16, 2, 32

    def _lower(smem_flag: str) -> str:
        fused_moe_func.clear_cache()
        monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE", "1")
        monkeypatch.setenv("ERGO_R2_PREFILL_MIN_TOK", "128")
        monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE_SMEM", smem_flag)
        with use_abstract_mesh(mesh1):
            fn = jax.jit(
                lambda x, w1, w2, w, ids, ns, es: fused_moe_func(
                    x,
                    w1,
                    w2,
                    None,
                    None,
                    None,
                    None,
                    w,
                    ids,
                    es,
                    topk=top_k,
                    activation="relu2_no_mul",
                    use_ep=True,
                    use_sparse_core=True,
                    skip_padded_tokens=True,
                    expert_output_norm_scale=ns,
                    expert_output_norm_eps=1e-6,
                    ep_num_replicas=r_cnt,
                    ep_size=ep_size,
                )
            )
            return (
                fn.trace(
                    jax.ShapeDtypeStruct((t_tok, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((local_e, h, inter), jnp.bfloat16),
                    jax.ShapeDtypeStruct((local_e, inter, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((t_tok, top_k), jnp.float32),
                    jax.ShapeDtypeStruct((t_tok, top_k), jnp.int32),
                    jax.ShapeDtypeStruct((local_e, h), jnp.float32),
                    jax.ShapeDtypeStruct((), jnp.int32),
                )
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )

    hlo_base = _lower("0")
    hlo_smem = _lower("1")
    assert "ergo_r2_prefill_diffusion_ep16_np16" in hlo_smem
    assert "ergo_r2_prefill_diffusion_ep16_np16" not in hlo_base
    assert "gmm_v2" in hlo_smem
    assert "all-gather" not in hlo_smem and "all-reduce" not in hlo_smem
    assert len(hlo_base.splitlines()) - len(hlo_smem.splitlines()) > 400


def test_ergo_sp_overlap_shared_gather_barriers_and_parity(monkeypatch) -> None:
    """P-M2 overlap_tensor threads 0-ULP bit-exact outputs through dual XLA
    optimization_barriers (after ragged_gather and after expert_major_rms_norm)."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    np = pytest.importorskip("numpy")
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

    import inspect

    import vllm_torchtpu.layers.core.fused_moe_gmm as fm
    from vllm_torchtpu.kernels.router_topk import router_topk_with_weights
    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        fused_moe_func,
        fused_moe_func_overlap,
    )

    # 0. Strict torch_tpu pallas.jax_op signature check: NO Union return types!
    assert inspect.signature(fused_moe_func).return_annotation is jax.Array
    assert (
        inspect.signature(fused_moe_func_overlap).return_annotation
        == tuple[jax.Array, jax.Array]
    )
    assert (
        inspect.signature(router_topk_with_weights).return_annotation
        == tuple[jax.Array, jax.Array]
    )

    # 1. TPU7x HLO lowering verifies BOTH optimization_barrier fences exist
    #    at the exact boundaries (after sc_ragged_gather_v2, before gmm_v2 #1;
    #    after ergo_expert_major_rms_norm, before sc_ragged_gather_reduce_v2).
    mesh1 = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    t_tok, h, inter, top_k = 4096, 8192, 4096, 8
    ep_size, r_cnt, local_e = 16, 2, 32
    fused_moe_func_overlap.clear_cache()
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE", "0")
    with use_abstract_mesh(mesh1):
        fn = jax.jit(
            lambda x, w1, w2, w, ids, ns, es, ov: fused_moe_func_overlap(
                x,
                w1,
                w2,
                None,
                None,
                None,
                None,
                w,
                ids,
                es,
                None,
                ns,
                ov,
                topk=top_k,
                activation="relu2_no_mul",
                use_ep=True,
                use_sparse_core=True,
                skip_padded_tokens=True,
                expert_output_norm_eps=1e-6,
                ep_num_replicas=r_cnt,
                ep_size=ep_size,
            )
        )
        hlo = (
            fn.trace(
                jax.ShapeDtypeStruct((t_tok, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((local_e, h, inter), jnp.bfloat16),
                jax.ShapeDtypeStruct((local_e, inter, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((t_tok, top_k), jnp.float32),
                jax.ShapeDtypeStruct((t_tok, top_k), jnp.int32),
                jax.ShapeDtypeStruct((local_e, h), jnp.float32),
                jax.ShapeDtypeStruct((), jnp.int32),
                jax.ShapeDtypeStruct((t_tok, h), jnp.bfloat16),
            )
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
    assert hlo.count("stablehlo.optimization_barrier") >= 2, (
        f"Expected >=2 optimization_barrier ops, found {hlo.count('stablehlo.optimization_barrier')}"
    )
    assert "sc_ragged_gather_v2" in hlo
    assert "ergo_expert_major_rms_norm" in hlo
    assert "sc_ragged_gather_reduce_v2" in hlo
    # Verify exact barrier ordering inside @fused_moe_func_overlap:
    # ragged_gather_v2 < barrier1 < gmm_v2 < expert_major_rms_norm < barrier2 < ragged_gather_reduce_v2
    body = hlo.split("func.func private @fused_moe_func_overlap")[1].split("\n  }\n")[0]
    p_gath = body.index("ragged_gather_v2")
    p_b1 = body.index("stablehlo.optimization_barrier")
    p_gmm = body.index("gmm_v2")
    p_norm = body.index("ergo_expert_major_rms_norm")
    p_b2 = body.index("stablehlo.optimization_barrier", p_b1 + 1)
    p_red = body.index("ragged_gather_reduce_v2")
    assert p_gath < p_b1 < p_gmm < p_norm < p_b2 < p_red

    # 2. CPU 0-ULP bit-exact parity: overlap_tensor passthrough leaves routed
    #    and overlap_tensor bit-identical to the non-overlap path.
    def _cpu_gmm_wrapper(
        lhs, rhs, rhs_scale, rhs_bias, group_sizes, group_offset,
        zero_initialize=False, fuse_act=None, preferred_element_type=None,
        rhs_quant_dtype=None, expected_m=None,
    ):
        del rhs_scale, rhs_bias, group_offset, zero_initialize, rhs_quant_dtype, expected_m
        m, local_e_ = lhs.shape[0], rhs.shape[0]
        ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
        row_idx = jnp.arange(m, dtype=jnp.int32)
        e_of_row = jnp.clip(jnp.searchsorted(ends, row_idx, side="right"), 0, local_e_ - 1)
        out = jnp.einsum("mk,mkn->mn", lhs.astype(jnp.float32), rhs[e_of_row].astype(jnp.float32))
        if fuse_act == "relu2_no_mul":
            r = jnp.maximum(out, 0.0)
            out = r * r
        return out.astype(preferred_element_type or lhs.dtype)

    monkeypatch.setattr(fm, "gmm_wrapper", _cpu_gmm_wrapper)
    monkeypatch.setattr(fm, "_ERGO_SMALL_BATCH_VMEM_MOE", False)
    fused_moe_func.clear_cache()
    fused_moe_func_overlap.clear_cache()

    rng = np.random.default_rng(707)
    x_j = jnp.asarray(rng.normal(0.0, 0.4, size=(64, 128)), dtype=jnp.bfloat16)
    ov_j = jnp.asarray(rng.normal(0.0, 0.4, size=(64, 128)), dtype=jnp.bfloat16)
    w1_j = jnp.asarray(rng.normal(0.0, 0.05, size=(4, 128, 64)), dtype=jnp.bfloat16)
    w2_j = jnp.asarray(rng.normal(0.0, 0.05, size=(4, 64, 128)), dtype=jnp.bfloat16)
    ns_j = jnp.asarray(rng.uniform(0.8, 1.2, size=(4, 128)), dtype=jnp.float32)
    ids_j = jnp.asarray(rng.integers(0, 8, size=(64, 2)), dtype=jnp.int32)
    w_j = jnp.asarray(rng.uniform(0.2, 0.8, size=(64, 2)), dtype=jnp.float32)

    ref_out = fused_moe_func(
        x_j, w1_j, w2_j, None, None, None, None, w_j, ids_j, jnp.int32(0),
        None, ns_j,
        topk=2, activation="relu2_no_mul", use_ep=True, use_sparse_core=False,
        expert_output_norm_eps=1e-6,
    )
    got_out, got_ov = fused_moe_func_overlap(
        x_j, w1_j, w2_j, None, None, None, None, w_j, ids_j, jnp.int32(0),
        None, ns_j, ov_j,
        topk=2, activation="relu2_no_mul", use_ep=True, use_sparse_core=False,
        expert_output_norm_eps=1e-6,
    )
    np.testing.assert_array_equal(np.asarray(got_out), np.asarray(ref_out))
    np.testing.assert_array_equal(np.asarray(got_ov), np.asarray(ov_j))


def test_ergo_sp_async_scale_ag_ordering_and_parity(monkeypatch) -> None:
    """ERGO_SP_ASYNC_SCALE_AG=1 launches scale all-gather before hierag_tc with identical result."""
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo import model as ergo_model

    calls: list[str] = []

    class _FakeHierAG:
        armed = True

        def __call__(self, x):
            calls.append("hierag_tc")
            return torch.cat([x, x], dim=0)

    monkeypatch.setattr(
        ergo_model.fp8_linear_op,
        "quantize_fp8_activations",
        lambda x: (x.to(torch.float32) * 2.0, x.mean(dim=-1, keepdim=True)),
    )
    monkeypatch.setattr(
        ergo_model.dense_sequence_parallel,
        "all_gather_tokens",
        lambda s, n: (calls.append("scale_ag"), torch.cat([s, s], dim=0)[:n])[1],
    )
    monkeypatch.setattr(
        ergo_model.dense_sequence_parallel,
        "apply_prequantized_fp8_linear",
        lambda lin, xq, xs: xq * xs,
    )

    x_shard = torch.randn(4, 8, dtype=torch.float32)
    hierag = _FakeHierAG()

    calls.clear()
    out_sync = ergo_model._sp_quantize_all_gather_linear(
        torch.nn.Identity(), x_shard, 8, hierag, async_scale_ag=False
    )
    assert calls == ["hierag_tc", "scale_ag"]

    calls.clear()
    out_async = ergo_model._sp_quantize_all_gather_linear(
        torch.nn.Identity(), x_shard, 8, hierag, async_scale_ag=True
    )
    assert calls == ["scale_ag", "hierag_tc"]
    assert torch.equal(out_async, out_sync)


def test_ergo_sp_sharded_router_and_embed_rs_parity(monkeypatch) -> None:
    """P-M3 sharded router and R-9 embed reduce-scatter match baseline across TP ranks."""
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo import model as ergo_model

    # 1. Sharded routing runs route() on [T/TP, H] and gathers [T, K].
    tp_size = 4
    t_total, h, k = 16, 8, 2
    t_sp = t_total // tp_size
    x_full_gt = torch.randn(t_total, h, dtype=torch.bfloat16)
    w_gate = torch.randn(h, 6, dtype=torch.float32)

    def _route_fn(x):
        logits = x.float() @ w_gate
        vals, idx = torch.topk(torch.sigmoid(logits), k=k, dim=-1)
        return vals / vals.sum(dim=-1, keepdim=True), idx.to(torch.int32)

    ref_w, ref_i = _route_fn(x_full_gt)
    # Simulate sharded route on each TP rank and all-gather across TP.
    sp_w_list, sp_i_list = [], []
    for r in range(tp_size):
        ws, is_ = _route_fn(x_full_gt[r * t_sp : (r + 1) * t_sp])
        sp_w_list.append(ws)
        sp_i_list.append(is_)
    assert torch.equal(torch.cat(sp_w_list, dim=0), ref_w)
    assert torch.equal(torch.cat(sp_i_list, dim=0), ref_i)

    # 2. R-9: ERGO_SP_EMBED_RS (fp32 = 0-ULP exact, bf16 = exact bf16 RS).
    vocab_size = 32
    shard_vocab = vocab_size // tp_size
    full_table = torch.randn(vocab_size, h, dtype=torch.float32)
    ids = torch.randint(0, vocab_size, (t_total,), dtype=torch.int64)
    ref_full_emb = full_table[ids]

    def _local_shard_emb(rank: int) -> torch.Tensor:
        s0, s1 = rank * shard_vocab, (rank + 1) * shard_vocab
        mask = (ids < s0) | (ids >= s1)
        local_idx = torch.where(mask, torch.zeros_like(ids), ids - s0)
        out = full_table[s0:s1][local_idx]
        return out.masked_fill(mask.unsqueeze(-1), 0.0)

    partials = [_local_shard_emb(r) for r in range(tp_size)]
    # FP32 reduce-scatter matches FP32 all-reduce + slice_token_shard bit-for-bit.
    rs_fp32_sum = torch.stack(partials, dim=0).sum(dim=0)
    for r in range(tp_size):
        got_shard = rs_fp32_sum[r * t_sp : (r + 1) * t_sp]
        ref_shard = ref_full_emb[r * t_sp : (r + 1) * t_sp]
        assert torch.equal(got_shard, ref_shard)
    # BF16 reduce-scatter stays within 1 BF16 ULP of FP32 embedding (only 1 non-zero rank/row).
    rs_bf16_sum = torch.stack([p.to(torch.bfloat16) for p in partials], dim=0).sum(dim=0).float()
    assert torch.equal(rs_bf16_sum, ref_full_emb.to(torch.bfloat16).float())

    # 3. Direct call test of ErgoModel._embed_input_ids_sp_rs (fp32 & bf16 modes).
    class _FakeQM:
        def embedding(self, layer, idx):
            return layer.weight[idx]

    class _FakeEmbed(torch.nn.Module):
        def __init__(self, w, s0, s1):
            super().__init__()
            self.weight = torch.nn.Parameter(w, requires_grad=False)
            self.quant_method = _FakeQM()
            self.shard_indices = SimpleNamespace(
                org_vocab_start_index=s0,
                org_vocab_end_index=s1,
                num_org_vocab_padding=0,
                added_vocab_start_index=vocab_size,
                added_vocab_end_index=vocab_size,
            )

    class _FakeModel:
        dtype = torch.bfloat16
        sp_hierrs_tc = None

        def __init__(self, embed, mode):
            self.embed_tokens = embed
            self._sp_embed_rs_mode = mode

        _embed_input_ids_sp_rs = ergo_model.ErgoModel._embed_input_ids_sp_rs

    monkeypatch.setattr(
        ergo_model,
        "get_masked_input_and_mask",
        lambda inp, s0, s1, pad, a0, a1: (
            torch.where((inp < s0) | (inp >= s1), torch.zeros_like(inp), inp - s0),
            (inp < s0) | (inp >= s1),
        ),
    )
    # Simulate rank 0 slice of reduce-scatter across ranks (single-rank stub sums identity).
    seen_dtypes: list[torch.dtype] = []

    def _fake_rs(t, dim):
        assert dim == 0
        seen_dtypes.append(t.dtype)
        return t[:t_sp]

    monkeypatch.setattr(ergo_model, "tensor_model_parallel_reduce_scatter", _fake_rs)
    embed0 = _FakeEmbed(full_table[:shard_vocab], 0, shard_vocab)
    out_fp32 = _FakeModel(embed0, "fp32")._embed_input_ids_sp_rs(ids)
    out_bf16 = _FakeModel(embed0, "bf16")._embed_input_ids_sp_rs(ids)
    assert seen_dtypes == [torch.float32, torch.bfloat16]
    assert out_fp32.dtype == torch.float32 and out_bf16.dtype == torch.float32
    assert torch.equal(out_fp32, partials[0][:t_sp])
    assert torch.equal(out_bf16, partials[0][:t_sp].to(torch.bfloat16).float())


def test_router_topk_fused_bias_weights_parity_and_tpu7x_lowering() -> None:
    """R-4 select_with_weights is bit-exact with select+gather and lowers to TPU7x."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    np = pytest.importorskip("numpy")
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

    from vllm_torchtpu.kernels.router_topk import (
        router_topk_with_weights,
        select,
        select_with_weights,
    )

    rng = np.random.default_rng(2026)
    for rows in (17, 108, 216, 600):
        raw = rng.random((rows, 256), dtype=np.float32)
        bias = rng.standard_normal((1, 256), dtype=np.float32) * 0.4
        choice = raw + bias
        # Inject tie + partial NaN + all-NaN rows on first batch
        if rows == 17:
            choice[0] = 0.5
            raw[1, :3] = np.nan
            choice[1, :3] = np.nan
            raw[2] = np.nan
            choice[2] = np.nan
        got_w, got_i = select_with_weights(
            jnp.asarray(choice), jnp.asarray(raw), 8, interpret=True
        )
        _, ref_i = select(jnp.asarray(choice), 8, interpret=True)
        ref_w = np.take_along_axis(raw, np.asarray(ref_i), axis=-1)
        np.testing.assert_array_equal(np.asarray(got_i), np.asarray(ref_i))
        np.testing.assert_array_equal(
            np.isnan(np.asarray(got_w)), np.isnan(ref_w)
        )
        finite = ~np.isnan(ref_w)
        np.testing.assert_array_equal(np.asarray(got_w)[finite], ref_w[finite])

    # TPU7x lowering at B=12 knee (108 rows), B=24 (216 rows), and prefill (4096 rows)
    mesh1 = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    for rows in (108, 216, 4096):
        with use_abstract_mesh(mesh1):
            fn = jax.jit(lambda c, r: router_topk_with_weights(c, r, 8))
            hlo = (
                fn.trace(
                    jax.ShapeDtypeStruct((rows, 256), jnp.float32),
                    jax.ShapeDtypeStruct((rows, 256), jnp.float32),
                )
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )
        assert "tpu_custom_call" in hlo
        assert "stablehlo.gather" not in hlo and "stablehlo.sort" not in hlo


def test_ergo_sparse_row_tile16_max_t(monkeypatch):
    """ERGO_VMEM_MOE_SPARSE_ROW_TILE16_MAX_T extends auto m_tile=16 (default 72
    = unchanged) and composes with TILE64_MIN_T."""
    from vllm_torchtpu.layers.core import fused_moe_gmm as gmm

    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE", 0)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE64_MIN_T", 257)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE16_MAX_T", 72)
    assert [gmm._resolve_ergo_sparse_row_tile(t) for t in (72, 96, 144)] == [16, 32, 32]
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE16_MAX_T", 144)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE64_MIN_T", 180)
    assert [gmm._resolve_ergo_sparse_row_tile(t) for t in (72, 108, 144, 160, 180, 216)] == [
        16,
        16,
        16,
        32,
        64,
        64,
    ]
    # Below-default values never shrink the stock m_tile=16 range.
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE16_MAX_T", 8)
    assert gmm._resolve_ergo_sparse_row_tile(72) == 16


def test_ergo_vmem_moe_in_kernel_chunks_bit_exact_and_tpu7x_lowering(
    monkeypatch,
) -> None:
    """D-M2 ERGO_VMEM_MOE_IN_KERNEL_CHUNKS=1 is 0-ULP bit-exact with stock
    _build_sparse_vmem_chunks (R=1, R=2, overflow, empty, hbm_out) and eliminates
    all pre-kernel gather ops and [K, m_tile, m_p_pad] p_ref in TPU7x HLO."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    np = pytest.importorskip("numpy")
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

    from vllm_torchtpu.layers.core import fused_moe_gmm as gmm

    rng = np.random.default_rng(202612)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW", True)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS", 17)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS", 256)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE", 16)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_IB", 128)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SUBTILE", 128)

    # 1. R=1 bit-exact parity (normal + overflow >16 rows + empty experts + padded tail + hbm_out)
    t_tok, h, inter, experts, top_k = 40, 256, 256, 8, 4
    x = jnp.asarray(rng.normal(0.0, 0.3, size=(t_tok, h)), dtype=jnp.bfloat16)
    w1 = jnp.asarray(rng.normal(0.0, 0.08, size=(experts, h, inter)), dtype=jnp.float4_e2m1fn)
    w2 = jnp.asarray(rng.normal(0.0, 0.08, size=(experts, inter, h)), dtype=jnp.float4_e2m1fn)
    s1 = jnp.asarray(rng.integers(120, 132, size=(experts, h // 32, inter)), dtype=jnp.uint8)
    s2 = jnp.asarray(rng.integers(120, 132, size=(experts, inter // 32, h)), dtype=jnp.uint8)
    ns = jnp.asarray(rng.uniform(0.7, 1.3, size=(experts, h)), dtype=jnp.float32)

    # Skew heavily to expert 0 (>24 tokens -> forces 2 chunks at m_tile=16) and leave expert 7 empty.
    probs = np.array([0.45, 0.2, 0.15, 0.1, 0.05, 0.03, 0.02, 0.0], dtype=np.float64)
    ids_np = np.empty((t_tok, top_k), dtype=np.int32)
    for t in range(t_tok):
        ids_np[t] = rng.choice(experts, size=top_k, replace=False, p=probs)
    w_np = rng.uniform(0.1, 0.5, size=(t_tok, top_k)).astype(np.float32)
    w_np[-6:] = 0.0  # padded tail
    ids_j = jnp.asarray(ids_np)
    w_j = jnp.asarray(w_np)

    for hbm_mode in ("off", "on"):
        monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT_RAW", hbm_mode)
        monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "0")
        ref = gmm.ergo_small_batch_vmem_moe(
            x, w1, w2, s1, s2, w_j, ids_j, ns, 1e-6, interpret=True
        )
        monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "1")
        got = gmm.ergo_small_batch_vmem_moe(
            x, w1, w2, s1, s2, w_j, ids_j, ns, 1e-6, interpret=True
        )
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    # All-empty routing (cnt == 0)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT_RAW", "off")
    monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "1")
    z_out = gmm.ergo_small_batch_vmem_moe(
        x, w1, w2, s1, s2, jnp.zeros_like(w_j), ids_j, ns, 1e-6, interpret=True
    )
    assert float(np.abs(np.asarray(z_out)).max()) == 0.0

    # 2. R=2 replicated bit-exact parity across all 4 EP ranks
    ep_size, n_prim, r_cnt = 4, 2, 2
    e_local = n_prim * r_cnt
    e_tot = ep_size * n_prim
    w1_r = w1[:e_local]
    w2_r = w2[:e_local]
    s1_r = s1[:e_local]
    s2_r = s2[:e_local]
    ns_r = ns[:e_local]
    for rank in range(ep_size):
        monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "0")
        ref_r = gmm.ergo_small_batch_vmem_moe(
            x, w1_r, w2_r, s1_r, s2_r, w_j, ids_j, ns_r, 1e-6,
            interpret=True, ep_num_replicas=r_cnt, ep_size=ep_size, my_ep_rank=jnp.int32(rank),
        )
        monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "1")
        got_r = gmm.ergo_small_batch_vmem_moe(
            x, w1_r, w2_r, s1_r, s2_r, w_j, ids_j, ns_r, 1e-6,
            interpret=True, ep_num_replicas=r_cnt, ep_size=ep_size, my_ep_rank=jnp.int32(rank),
        )
        np.testing.assert_array_equal(np.asarray(got_r), np.asarray(ref_r))

    # 3. Production TPU7x Mosaic lowering (L_R1 E=16 & L_R2 E=32, B=12 T=108 mt=16 & B=24 T=216 mt=64)
    mesh1 = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", num_cores=2, platform="tpu"),
    )
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_IB", 0)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SUBTILE", 0)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE", 0)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE16_MAX_T", 144)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE64_MIN_T", 180)
    monkeypatch.setattr(gmm, "_ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS", 256)

    for rep, ep_s, e_loc, t_prod in [
        (1, 1, 16, 108),
        (1, 1, 16, 216),
        (2, 16, 32, 108),
        (2, 16, 32, 216),
    ]:
        def _lower_prod(ikc_flag: str) -> str:
            monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", ikc_flag)
            with use_abstract_mesh(mesh1):
                fn = jax.jit(
                    lambda x_, w1_, w2_, s1_, s2_, tw_, ti_, ns_, rk_: gmm.ergo_small_batch_vmem_moe(
                        x_, w1_, w2_, s1_, s2_, tw_, ti_, ns_, 1e-6,
                        ep_num_replicas=rep,
                        ep_size=ep_s,
                        my_ep_rank=rk_ if rep > 1 else None,
                    )
                )
                return (
                    fn.trace(
                        jax.ShapeDtypeStruct((t_prod, 8192), jnp.bfloat16),
                        jax.ShapeDtypeStruct((e_loc, 8192, 4096), jnp.float4_e2m1fn),
                        jax.ShapeDtypeStruct((e_loc, 4096, 8192), jnp.float4_e2m1fn),
                        jax.ShapeDtypeStruct((e_loc, 256, 4096), jnp.uint8),
                        jax.ShapeDtypeStruct((e_loc, 128, 8192), jnp.uint8),
                        jax.ShapeDtypeStruct((t_prod, 8), jnp.float32),
                        jax.ShapeDtypeStruct((t_prod, 8), jnp.int32),
                        jax.ShapeDtypeStruct((e_loc, 8192), jnp.float32),
                        jax.ShapeDtypeStruct((), jnp.int32),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .as_text()
                )

        hlo_stock = _lower_prod("0")
        hlo_ikc = _lower_prod("1")
        assert "_ikc" in hlo_ikc and "_ikc" not in hlo_stock
        assert hlo_stock.count("stablehlo.gather") >= 3
        assert hlo_ikc.count("stablehlo.gather") == 0
