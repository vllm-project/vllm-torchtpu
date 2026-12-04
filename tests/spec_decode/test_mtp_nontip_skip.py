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
"""CPU & TPU tests for S2b single-layer MTP non-tip skip and in-place KV update."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackendImpl,
    PallasMLAttentionBackendImpl,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.spec_decode.mtp_kv_fill import (
    is_qwen35_single_layer_mtp_eligible,
    mtp_kv_fill_step0,
    mtp_tip_step0_forward,
    project_kv_only,
)


def _has_tpu() -> bool:
    try:
        import jax

        return any(d.platform == "tpu" for d in jax.devices())
    except Exception:
        return False


def test_tpu_mtp_nontip_skip_default_off():
    assert envs.TPU_MTP_NONTIP_SKIP is False


def _make_mock_draft(
    *,
    num_mtp_layers: int = 1,
    layer_type: str = "full_attention",
    use_sp: bool = False,
    layer_scale: bool = False,
    sliding_window: int | None = None,
    dcp_world_size: int = 1,
    bm_kernel: bool = False,
    kv_layout=batched_rpa_configs.KVLayout.HEAD_ALONG_SUBLANE,
    mla: bool = False,
):
    impl_cls = PallasMLAttentionBackendImpl if mla else PallasAttentionBackendImpl
    impl = impl_cls.__new__(impl_cls)
    impl.kv_layout = kv_layout
    impl.dcp_world_size = dcp_world_size
    impl.sinks = None
    impl._bm_kernel = bm_kernel
    impl._pcp_streaming = False
    impl._subpage_split = 1
    impl.sliding_window = sliding_window

    attn_layer = SimpleNamespace(impl=impl)
    self_attn = SimpleNamespace(
        attn=attn_layer, _project_qkv_gate=lambda qkv, pos: None
    )
    mtp_layer = SimpleNamespace(
        layer_type=layer_type,
        use_attn_reduce_scatter_for_moe=use_sp,
        layer_scale=layer_scale,
        self_attn=self_attn,
    )
    predictor = SimpleNamespace(num_mtp_layers=num_mtp_layers, layers=[mtp_layer])
    return SimpleNamespace(model=predictor)


def test_is_qwen35_single_layer_mtp_eligible_guards():
    assert is_qwen35_single_layer_mtp_eligible(_make_mock_draft()) is True
    assert (
        is_qwen35_single_layer_mtp_eligible(_make_mock_draft(num_mtp_layers=2)) is False
    )
    assert (
        is_qwen35_single_layer_mtp_eligible(
            _make_mock_draft(layer_type="linear_attention")
        )
        is False
    )
    assert is_qwen35_single_layer_mtp_eligible(_make_mock_draft(use_sp=True)) is False
    assert (
        is_qwen35_single_layer_mtp_eligible(_make_mock_draft(layer_scale=True)) is False
    )
    assert (
        is_qwen35_single_layer_mtp_eligible(_make_mock_draft(sliding_window=4096))
        is False
    )
    assert (
        is_qwen35_single_layer_mtp_eligible(_make_mock_draft(dcp_world_size=2)) is False
    )
    assert (
        is_qwen35_single_layer_mtp_eligible(_make_mock_draft(bm_kernel=True)) is False
    )
    assert (
        is_qwen35_single_layer_mtp_eligible(
            _make_mock_draft(kv_layout=batched_rpa_configs.KVLayout.SEQ_ALONG_LANE)
        )
        is False
    )
    assert is_qwen35_single_layer_mtp_eligible(_make_mock_draft(mla=True)) is False


def test_project_kv_only_unquantized_matches_full_qkv():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    gen = torch.Generator().manual_seed(7)
    H, q_sz, kv_sz = 16, 12, 8
    for gated in (True, False):
        q_total = q_sz * (2 if gated else 1)
        out_dim = q_total + 2 * kv_sz
        qkv_proj = nn.Linear(H, out_dim, bias=True, dtype=torch.bfloat16)
        with torch.no_grad():
            qkv_proj.weight.copy_(
                torch.randn(out_dim, H, generator=gen, dtype=torch.bfloat16)
            )
            qkv_proj.bias.copy_(
                torch.randn(out_dim, generator=gen, dtype=torch.bfloat16)
            )
        qkv_proj.quant_method = UnquantizedLinearMethod()
        qkv_proj.skip_bias_add = False
        attn = SimpleNamespace(attn_output_gate=gated, q_size=q_sz, kv_size=kv_sz)
        x = torch.randn(5, H, generator=gen, dtype=torch.bfloat16)

        full_kv = qkv_proj(x)[..., q_total : q_total + 2 * kv_sz]
        got_kv = project_kv_only(qkv_proj, x, attn)
        assert torch.equal(got_kv, full_kv)


def test_project_kv_only_vllm_unquantized_respects_keep_vllm_layout():
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedLinearMethod,
    )

    gen = torch.Generator().manual_seed(17)
    H, q_sz, kv_sz = 16, 12, 8
    for keep_layout in (False, True):
        for gated in (True, False):
            for use_bias in (False, True):
                q_total = q_sz * (2 if gated else 1)
                out_dim = q_total + 2 * kv_sz
                qkv_proj = nn.Linear(H, out_dim, bias=use_bias, dtype=torch.bfloat16)
                with torch.no_grad():
                    qkv_proj.weight.copy_(
                        torch.randn(out_dim, H, generator=gen, dtype=torch.bfloat16)
                    )
                    if use_bias:
                        qkv_proj.bias.copy_(
                            torch.randn(out_dim, generator=gen, dtype=torch.bfloat16)
                        )
                qm = VllmUnquantizedLinearMethod()
                qkv_proj.quant_method = qm
                qkv_proj.skip_bias_add = False
                if keep_layout:
                    setattr(qkv_proj, KEEP_VLLM_LAYOUT_ATTR, True)
                qm.process_weights_after_loading(qkv_proj)
                if keep_layout:
                    assert qkv_proj.weight.shape == (out_dim, H)
                else:
                    assert qkv_proj.weight.shape == (H, out_dim)

                attn = SimpleNamespace(
                    attn_output_gate=gated, q_size=q_sz, kv_size=kv_sz
                )
                for shape in ((5, H), (2, 3, H)):
                    x = torch.randn(shape, generator=gen, dtype=torch.bfloat16)
                    full_kv = qm.apply(qkv_proj, x, qkv_proj.bias)[
                        ..., q_total : q_total + 2 * kv_sz
                    ]
                    got_kv = project_kv_only(qkv_proj, x, attn)
                    assert torch.equal(got_kv, full_kv)

    # Verify WEIGHT_FLIPPED_ATTR handles K-major weights when KEEP_VLLM_LAYOUT is off.
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    w_nk = torch.randn(16 + 2 * 8, H, generator=gen, dtype=torch.bfloat16)
    bias_v = torch.randn(16 + 2 * 8, generator=gen, dtype=torch.bfloat16)
    w_kn = w_nk.t().contiguous()
    flipped_ns = SimpleNamespace(
        weight=w_kn,
        bias=bias_v,
        quant_method=UnquantizedLinearMethod(),
        skip_bias_add=False,
    )
    setattr(flipped_ns, WEIGHT_FLIPPED_ATTR, True)
    attn_flipped = SimpleNamespace(attn_output_gate=False, q_size=16, kv_size=8)
    x_f = torch.randn(4, H, generator=gen, dtype=torch.bfloat16)
    ref_f = torch.addmm(bias_v[16:], x_f, w_kn[:, 16:])
    assert torch.equal(project_kv_only(flipped_ns, x_f, attn_flipped), ref_f)


def test_project_kv_only_fp8_slices_weights_and_scales(monkeypatch):
    import vllm_torchtpu.spec_decode.mtp_kv_fill as kv_fill_mod

    recorded = []

    def fake_qmm(x, w, s, w8a16_max_rows=0):
        recorded.append((w.clone(), s.clone(), w8a16_max_rows))
        return torch.zeros(x.shape[0], w.shape[1], dtype=x.dtype)

    monkeypatch.setattr(kv_fill_mod, "quantized_matmul", fake_qmm)
    qm = VllmFp8LinearMethodTPU.__new__(VllmFp8LinearMethodTPU)
    qm.w8a16_max_rows = 8

    H, q_sz, kv_sz = 128, 64, 32
    q_total = 2 * q_sz
    out_dim = q_total + 2 * kv_sz

    # Case 1: K-major weight + 4D blockwise scale
    w_kn = (
        torch.arange(H * out_dim, dtype=torch.float32)
        .reshape(H, out_dim)
        .to(torch.float8_e4m3fn)
    )
    s_4d = torch.arange(2 * out_dim, dtype=torch.float32).reshape(1, 2, 1, out_dim)
    layer1 = SimpleNamespace(
        weight=w_kn,
        weight_scale=s_4d,
        bias=None,
        quant_method=qm,
        skip_bias_add=False,
    )
    attn = SimpleNamespace(attn_output_gate=True, q_size=q_sz, kv_size=kv_sz)
    out1 = project_kv_only(layer1, torch.randn(4, H, dtype=torch.bfloat16), attn)
    assert out1.shape == (4, 2 * kv_sz)
    assert torch.equal(
        recorded[0][0].to(torch.float32), w_kn[:, q_total:].to(torch.float32)
    )
    assert torch.equal(recorded[0][1], s_4d[..., q_total:])
    assert recorded[0][2] == 8

    # Case 2: KEEP_VLLM_LAYOUT N-major weight + 1D scale + bias
    w_nk = (
        torch.arange(out_dim * H, dtype=torch.float32)
        .reshape(out_dim, H)
        .to(torch.float8_e4m3fn)
    )
    s_1d = torch.arange(out_dim, dtype=torch.float32)
    bias = torch.ones(out_dim, dtype=torch.bfloat16)
    layer2 = SimpleNamespace(
        weight=w_nk,
        weight_scale=s_1d,
        bias=bias,
        quant_method=qm,
        skip_bias_add=False,
    )
    setattr(layer2, KEEP_VLLM_LAYOUT_ATTR, True)
    out2 = project_kv_only(layer2, torch.randn(4, H, dtype=torch.bfloat16), attn)
    assert torch.equal(out2, torch.ones(4, 2 * kv_sz, dtype=torch.bfloat16))
    assert torch.equal(
        recorded[1][0].to(torch.float32), w_nk[q_total:, :].T.to(torch.float32)
    )
    assert torch.equal(recorded[1][1], s_1d[q_total:])


def test_mtp_kv_fill_and_tip_step0_equivalence_cpu(monkeypatch):
    """Exact CPU functional parity vs full Qwen3.5 MTP step 0 + K=3 loop."""
    import vllm_torchtpu.spec_decode.mtp_kv_fill as kv_fill_mod

    H, num_q, num_kv, D, vocab = 16, 4, 2, 8, 32
    kv_store: dict[str, torch.Tensor] = {}

    class TinyRMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(dim))

        def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
            if residual is not None:
                x = x + residual
                res_out = x
            else:
                res_out = None
            normed = (
                x
                * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
                * (1.0 + self.weight)
            )
            return (normed, res_out) if residual is not None else normed

    def tiny_rope(positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
        # Supports both [M] and [3, M] positions deterministically.
        pos = positions[0] if positions.ndim == 2 else positions
        phase = (pos.float()[:, None, None] + 1.0) * 0.1
        c, s = torch.cos(phase), torch.sin(phase)

        def rot(t):
            orig = t.shape
            t3 = t.view(orig[0], -1, D)
            half = D // 2
            t1, t2 = t3[..., :half], t3[..., half:]
            return torch.cat([t1 * c - t2 * s, t2 * c + t1 * s], dim=-1).reshape(orig)

        return rot(q), rot(k)

    # Mock KV cache scatter & skip-KV attention cleanly on CPU
    def fake_kv_update(attn_layer, k, v):
        del attn_layer
        kv_store["k"] = k.clone()
        kv_store["v"] = v.clone()

    def fake_attn_skip_kv(attn_layer, q):
        del attn_layer
        k = kv_store["k"]
        v = kv_store["v"]
        # Read-only attention reading from seq_lens positions (here last matching tip)
        q4 = q.view(q.shape[0], num_q, D)
        k4 = k.view(k.shape[0], num_kv, D).repeat_interleave(num_q // num_kv, dim=1)
        v4 = v.view(v.shape[0], num_kv, D).repeat_interleave(num_q // num_kv, dim=1)
        # Tip attends over [0 .. tip_end] where kv_store holds all M tokens
        seq_len_end = kv_store["tip_kv_len"]
        scores = torch.einsum("qhd,khd->hqk", q4, k4[:seq_len_end]) / (D**0.5)
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("hqk,khd->qhd", probs, v4[:seq_len_end]).reshape(
            q.shape[0], -1
        )

    monkeypatch.setattr(kv_fill_mod, "pallas_kv_cache_update_for_layer", fake_kv_update)
    monkeypatch.setattr(
        kv_fill_mod, "attention_skip_kv_update_for_layer", fake_attn_skip_kv
    )
    monkeypatch.setattr(
        kv_fill_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_last_rank=True),
    )

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class TupleLinear(nn.Module):
        def __init__(self, in_f: int, out_f: int):
            super().__init__()
            self.lin = nn.Linear(in_f, out_f, bias=False)
            self.weight = self.lin.weight
            self.bias = self.lin.bias
            self.quant_method = UnquantizedLinearMethod()
            self.skip_bias_add = False

        def forward(self, x: torch.Tensor):
            return self.lin(x), None

    qkv_proj = TupleLinear(H, 2 * num_q * D + 2 * num_kv * D)
    o_proj = TupleLinear(num_q * D, H)

    class ToyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = num_q
            self.num_kv_heads = num_kv
            self.head_dim = D
            self.q_size = num_q * D
            self.kv_size = num_kv * D
            self.attn_output_gate = True
            self.qkv_proj = qkv_proj
            self.o_proj = o_proj
            self.q_norm = TinyRMSNorm(D)
            self.k_norm = TinyRMSNorm(D)
            self.rotary_emb = tiny_rope
            self.attn = SimpleNamespace(layer_name="fa.16")

        def _project_qkv_gate(self, qkv, positions):
            qg, k, v = qkv.split([2 * self.q_size, self.kv_size, self.kv_size], dim=-1)
            q, gate = qg.view(-1, self.num_heads, 2 * D).chunk(2, dim=-1)
            q = self.q_norm(q).view(-1, self.q_size)
            k = self.k_norm(k.view(-1, self.num_kv_heads, D)).view(-1, self.kv_size)
            q, k = self.rotary_emb(positions, q, k)
            return q, k, v, gate.reshape(-1, self.q_size)

        def forward(self, positions, hidden_states):
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            kv_store["ref_k"] = k
            kv_store["ref_v"] = v
            M = q.shape[0]
            q4 = q.view(M, num_q, D)
            k4 = k.view(M, num_kv, D).repeat_interleave(num_q // num_kv, dim=1)
            v4 = v.view(M, num_kv, D).repeat_interleave(num_q // num_kv, dim=1)
            scores = torch.einsum("qhd,khd->hqk", q4, k4) / (D**0.5)
            mask = torch.tril(torch.ones(M, M, dtype=torch.bool))
            scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
            out = torch.einsum(
                "hqk,khd->qhd", torch.softmax(scores, dim=-1), v4
            ).reshape(M, -1)
            out = out * torch.sigmoid(gate)
            res, _ = self.o_proj(out)
            return res

    attn_mod = ToyAttn()
    in_norm = TinyRMSNorm(H)
    post_norm = TinyRMSNorm(H)
    mlp = nn.Sequential(nn.Linear(H, H * 2), nn.SiLU(), nn.Linear(H * 2, H))

    class ToyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = in_norm
            self.self_attn = attn_mod
            self.post_attention_layernorm = post_norm
            self.mlp = mlp

        def forward(self, positions, hidden_states, residual=None):
            if residual is None:
                residual = hidden_states
                h = self.input_layernorm(hidden_states)
            else:
                h, residual = self.input_layernorm(hidden_states, residual)
            h = self.self_attn(positions=positions, hidden_states=h)
            h, residual = self.post_attention_layernorm(h, residual)
            return self.mlp(h), residual

    embed = nn.Embedding(vocab, H)
    pre_e = TinyRMSNorm(H)
    pre_h = TinyRMSNorm(H)
    fc = nn.Linear(2 * H, H, bias=False)
    final_norm = TinyRMSNorm(H)
    predictor = SimpleNamespace(
        embed_input_ids=embed,
        pre_fc_norm_embedding=pre_e,
        pre_fc_norm_hidden=pre_h,
        fc=fc,
        layers=[ToyLayer()],
        norm=final_norm,
    )
    mtp = SimpleNamespace(model=predictor)

    # Test both 1D [M] and 2D MRoPE [3, M] positions, plus num_rejected=2 out of M=6!
    M = 6
    ids = torch.randint(0, vocab, (M,))
    target_h = torch.randn(M, H)
    for pos in (torch.arange(M), torch.arange(M).unsqueeze(0).repeat(3, 1)):
        for num_rej in (0, 2, 3):
            tip_idx = M - 1 - num_rej
            # Reference full pass on [M]
            e_ref = pre_e(embed(ids))
            h_ref = pre_h(target_h)
            fc_ref = fc(torch.cat([e_ref, h_ref], dim=-1))
            mlp_ref, res_ref = predictor.layers[0](
                positions=pos, hidden_states=fc_ref, residual=None
            )
            out_ref, _ = final_norm(mlp_ref, res_ref)
            tip_ref = out_ref[tip_idx : tip_idx + 1]

            # S2b split: kv_fill on [M], gather tip, tip_step0 on [1]
            h_fc_got = mtp_kv_fill_step0(mtp, ids, pos, target_h)
            assert torch.allclose(kv_store["k"], kv_store["ref_k"], atol=1e-6)
            assert torch.allclose(kv_store["v"], kv_store["ref_v"], atol=1e-6)

            kv_store["tip_kv_len"] = tip_idx + 1
            tip_pos = (
                pos[:, tip_idx : tip_idx + 1]
                if pos.ndim == 2
                else pos[tip_idx : tip_idx + 1]
            )
            tip_got = mtp_tip_step0_forward(
                mtp, tip_pos, h_fc_got[tip_idx : tip_idx + 1]
            )
            assert torch.allclose(tip_got, tip_ref, atol=1e-5)


def test_propose_mtp_nontip_skip_all_discard_and_fused_loop(monkeypatch):
    """Verify chunk discard skips tip/loop/lm_head while keeping KV fill fenced."""
    import vllm_torchtpu.spec_decode.eagle3 as eagle_mod

    synced = []
    monkeypatch.setattr(
        eagle_mod,
        "synchronize_tensors",
        lambda t, wait=False: synced.append((list(t), wait)),
    )

    from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

    p = Eagle3Proposer.__new__(Eagle3Proposer)
    p.speculative_config = SimpleNamespace(num_speculative_tokens=3, method="mtp")
    p._draft_kv_shared = False
    p._share_mtp_indices = False
    p._cached_dummy_ids = {}
    p._cached_loop_qsl = {}
    p._cached_loop_reqdist = {}
    p._mtp_fused_loop_includes_step0 = True

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        uses_mrope=False,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=8,
        _mtp_prefill_only=False,
        _dp_lockstep_enabled=lambda: False,
    )
    p.runner = runner
    p._loop_bucket = lambda nr: 8
    p._prepare_draft_inputs = lambda c, *a, **kw: (
        c.input_ids,
        c.position_ids,
        torch.arange(8, dtype=torch.int64),
        None,
    )

    kv_fill_calls = []
    fused_calls = []
    p._forward_mtp_kv_fill = lambda **kw: (
        kv_fill_calls.append(kw["input_ids"].shape[0])
        or torch.ones(kw["input_ids"].shape[0], 16)
    )
    p._draft_gather_fc_and_pos = lambda h, pos, idx: (h[idx], pos[idx])
    p._run_mtp_fused_loop = lambda **kw: (
        fused_calls.append((kw["step_idx"], kw["seq_lens_delta"]))
        or (
            torch.full((8,), 11, dtype=torch.int32),
            torch.full((8,), 22, dtype=torch.int32),
            torch.full((8,), 33, dtype=torch.int32),
        )
    )
    p._mtp_fused_loop = object()
    p._draft_propose_token = MagicMock(
        side_effect=AssertionError("must not call separate lm_head")
    )
    p._forward_mtp_tip_step0 = MagicMock(
        side_effect=AssertionError("must not call fallback tip")
    )

    c0 = SimpleNamespace(
        num_reqs=2,
        start_index=0,
        input_ids=torch.zeros(16, dtype=torch.int32),
        position_ids=torch.arange(16, dtype=torch.int32),
        hidden_states=torch.ones(16, 16),
        attn_ctx=SimpleNamespace(use_max_model_len=False),
    )
    c1 = SimpleNamespace(
        num_reqs=1,
        start_index=2,
        input_ids=torch.zeros(8, dtype=torch.int32),
        position_ids=torch.arange(8, dtype=torch.int32),
        hidden_states=torch.ones(8, 16),
        attn_ctx=SimpleNamespace(use_max_model_len=False),
    )
    # Chunk 0 has all reqs [0, 1] in discard_sampled_tokens_req_indices -> KV fill ONLY!
    # Chunk 1 emits req 2 -> KV fill + 1 fused [0..2] call!
    out = p._propose_mtp_nontip_skip(
        chunks=[c0, c1],
        sampled_token_ids=[[1], [2], [3]],
        discard_sampled_tokens_req_indices=[0, 1],
        num_rejected_tokens_np=None,
        scheduler_output=None,
        return_device=False,
        next_tokens_per_chunk=None,
        device_seed=None,
    )
    assert kv_fill_calls == [16, 8]
    assert len(synced) == 1 and synced[0][1] is False
    assert fused_calls == [(0, 0)]
    assert out == [[0, 0, 0], [0, 0, 0], [11, 22, 33]]


def test_mtp_fused_loop_include_step0_tip_advances_seq_lens(monkeypatch):
    """Verify _MtpFusedLoop(include_step0_tip=True) keeps step 0 at delta=0
    and bumps positions/seq_lens by +1 on steps 1..K-1."""
    import vllm_torchtpu.spec_decode.mtp_fused_loop as fused_mod

    trace_calls = []

    def fake_tip0(mtp, positions, h_fc):
        del mtp
        trace_calls.append(("tip0", positions.clone(), h_fc.clone()))
        return h_fc + 1.0

    monkeypatch.setattr(fused_mod, "mtp_tip_step0_forward", fake_tip0)

    class DummyMtp(nn.Module):
        def forward(
            self,
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors=None,
            inputs_embeds=None,
            spec_step_idx=0,
        ):
            del intermediate_tensors, inputs_embeds
            trace_calls.append(
                (
                    f"step{spec_step_idx}",
                    input_ids.clone(),
                    positions.clone(),
                    hidden_states.clone(),
                )
            )
            return hidden_states + 1.0

        def compute_logits(self, hidden):
            # Pick vocab id == round(hidden[:, 0])
            logits = torch.zeros(hidden.shape[0], 32)
            for r in range(hidden.shape[0]):
                logits[r, int(hidden[r, 0].item()) % 32] = 10.0
            return logits

    mtp = DummyMtp()
    loop = fused_mod._MtpFusedLoop(
        vllm_config=SimpleNamespace(),
        prefix="test",
        mtp=mtp,
        num_steps=3,
        include_step0_tip=True,
    )
    seq_lens = torch.tensor([10, 20], dtype=torch.int32)
    pos0 = torch.tensor([9, 19], dtype=torch.int32)
    h_fc = torch.full((2, 8), 5.0)
    toks = loop(torch.zeros(2, dtype=torch.int32), pos0, h_fc, seq_lens)

    assert len(toks) == 3
    assert [t.tolist() for t in toks] == [[6, 6], [7, 7], [8, 8]]
    assert seq_lens.tolist() == [12, 22]
    assert trace_calls[0][0] == "tip0"
    assert trace_calls[0][1].tolist() == [9, 19]
    assert trace_calls[1][0] == "step1"
    assert trace_calls[1][1].tolist() == [6, 6]
    assert trace_calls[1][2].tolist() == [10, 20]
    assert trace_calls[2][0] == "step2"
    assert trace_calls[2][1].tolist() == [7, 7]
    assert trace_calls[2][2].tolist() == [11, 21]


@pytest.mark.tpu_test
def test_tpu_pallas_kv_cache_update_bit_exact_and_zero_pool_copy():
    if not _has_tpu():
        pytest.skip("Requires TPU runtime")
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import (
        merge_kv,
        ragged_paged_attention,
    )
    from vllm_torchtpu.kernels.ragged_paged_attention.v3.kv_update import (
        pallas_kv_cache_update,
    )

    def ref_update(kv_cache, k, v, kv_lens, pi, cu_q, dist):
        merged = merge_kv(k, v)
        npages, psz = kv_cache.shape[0], kv_cache.shape[1]
        pps = pi.shape[0] // kv_lens.shape[0]
        flat = kv_cache.reshape(npages * psz, *kv_cache.shape[2:])
        for s in range(int(dist[2])):
            qs, qe = int(cu_q[s]), int(cu_q[s + 1])
            ql = qe - qs
            kvs = int(kv_lens[s]) - ql
            for t in range(ql):
                pos = kvs + t
                pid = int(pi[s * pps + (pos // psz)])
                flat = flat.at[pid * psz + (pos % psz)].set(merged[qs + t])
        return flat.reshape(kv_cache.shape)

    upd_jit = jax.jit(pallas_kv_cache_update, donate_argnums=(0,))
    key = jax.random.PRNGKey(0)

    # Case 1: FP8 verify B=128 q_len=4 crossing page_size=1792
    num_pages, psz, B, M = 512, 1792, 128, 512
    kv_init = jax.random.normal(key, (num_pages, psz, 1, 4, 256), jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    kq = jax.random.normal(jax.random.PRNGKey(1), (M, 2, 256), jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    vq = jax.random.normal(jax.random.PRNGKey(2), (M, 2, 256), jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    q = jax.random.normal(jax.random.PRNGKey(3), (M, 12, 256), jnp.bfloat16)
    cu_q = jnp.array([4 * i for i in range(B + 1)], jnp.int32)
    kvl = jnp.array([1790 + (i % 7) for i in range(B)], jnp.int32)
    pi = jnp.arange(B * 2, dtype=jnp.int32)
    dist = jnp.array([0, 0, B], jnp.int32)

    _, kv_rpa = jax.jit(
        lambda kv, q, k, v, kl, p, c, d: ragged_paged_attention(
            q, k, v, kv, kl, p, c, d, sm_scale=256.0**-0.5, k_scale=1.0, v_scale=1.0
        ),
        donate_argnums=(0,),
    )(jnp.array(kv_init, copy=True), q, kq, vq, kvl, pi, cu_q, dist)
    kv_upd = upd_jit(jnp.array(kv_init, copy=True), kq, vq, kvl, pi, cu_q, dist)
    assert bool(jnp.array_equal(kv_upd.view(jnp.uint8), kv_rpa.view(jnp.uint8)))

    # Case 2: Empty batch distribution[2]==0 leaves kv_cache untouched
    kv_empty = upd_jit(
        jnp.array(kv_init, copy=True),
        kq,
        vq,
        kvl,
        pi,
        cu_q,
        jnp.array([0, 0, 0], jnp.int32),
    )
    assert bool(jnp.array_equal(kv_empty.view(jnp.uint8), kv_init.view(jnp.uint8)))

    # Case 3: HLO zero full-pool copy on M=16384 prefill
    M_pf = 16384
    kq_pf = jax.random.normal(
        jax.random.PRNGKey(4), (M_pf, 2, 256), jnp.float32
    ).astype(jnp.float8_e4m3fn)
    vq_pf = jax.random.normal(
        jax.random.PRNGKey(5), (M_pf, 2, 256), jnp.float32
    ).astype(jnp.float8_e4m3fn)
    cu_pf = jnp.array([0, 8192, 16384] + [16384] * 126, jnp.int32)
    kvl_pf = jnp.array([16384, 8192] + [0] * 126, jnp.int32)
    pi_pf = jnp.arange(128 * 10, dtype=jnp.int32) % num_pages
    compiled = upd_jit.lower(
        jnp.array(kv_init, copy=True),
        kq_pf,
        vq_pf,
        kvl_pf,
        pi_pf,
        cu_pf,
        jnp.array([0, 0, 2], jnp.int32),
    ).compile()
    temp_mb = compiled.memory_analysis().temp_size_in_bytes / (1024 * 1024)
    assert temp_mb < 20.0, f"Unexpected full-pool temp copy: {temp_mb:.2f} MiB"

    # Case 4: BF16 mixed prefill + decode exact parity vs reference
    kv_bf16 = jax.random.normal(
        jax.random.PRNGKey(6), (32, 1024, 2, 2, 256), jnp.bfloat16
    )
    k_bf16 = jax.random.normal(jax.random.PRNGKey(7), (512, 2, 256), jnp.bfloat16)
    v_bf16 = jax.random.normal(jax.random.PRNGKey(8), (512, 2, 256), jnp.bfloat16)
    cu_m = jnp.array([0, 1, 5, 255, 512] + [512] * 4, jnp.int32)
    kvl_m = jnp.array([1025, 2050, 300, 1280] + [0] * 4, jnp.int32)
    pi_m = jnp.arange(8 * 4, dtype=jnp.int32)
    dist_m = jnp.array([1, 1, 4], jnp.int32)
    got_bf16 = upd_jit(
        jnp.array(kv_bf16, copy=True), k_bf16, v_bf16, kvl_m, pi_m, cu_m, dist_m
    )
    ref_bf16 = ref_update(kv_bf16, k_bf16, v_bf16, kvl_m, pi_m, cu_m, dist_m)
    assert bool(jnp.array_equal(got_bf16.view(jnp.uint16), ref_bf16.view(jnp.uint16)))


def test_init_s2b_layer_kernels_avoids_config_cache_collision():
    """Calling init_s2b_layer_kernels after skip_kv_update=False warmup must still
    build a skip_kv_update=True kernel even though config_key omits skip_kv_update.
    """
    from vllm_torchtpu.layers.adapter.kv_cache_update import init_s2b_layer_kernels

    class FakeImpl:
        def __init__(self):
            self.kv_cache_quantized_dtype = None
            self._bm_kernel = False
            self._kernel_config_cache = {}
            self._kernel_registry = {}

        def _build_rpa_kernel(
            self,
            q_scale,
            k_scale,
            v_scale,
            skip_kv_update=False,
            use_pcp_streaming=False,
            cp_kv_cache_interleave_size=0,
            block_major=False,
        ):
            config_key = (q_scale, k_scale, v_scale, use_pcp_streaming, block_major)
            if config_key in self._kernel_config_cache:
                return self._kernel_config_cache[config_key]
            reg_key = (*config_key, skip_kv_update)
            if reg_key in self._kernel_registry:
                fn = self._kernel_registry[reg_key]
            else:
                fn = f"rpa_kernel(skip_kv={skip_kv_update})"
                self._kernel_registry[reg_key] = fn
            self._kernel_config_cache[config_key] = fn
            return fn

    impl = FakeImpl()
    layer = SimpleNamespace(impl=impl, _k_scale_float=1.0, _v_scale_float=1.0)
    write_kernel = impl._build_rpa_kernel(None, None, None, skip_kv_update=False)
    init_s2b_layer_kernels(layer)
    assert write_kernel == "rpa_kernel(skip_kv=False)"
    assert impl._s2b_skip_kv_rpa_kernel == "rpa_kernel(skip_kv=True)"
    # Original config_cache entry must be preserved for skip_kv_update=False steps.
    assert (
        impl._build_rpa_kernel(None, None, None, skip_kv_update=False) == write_kernel
    )


@pytest.mark.tpu_test
def test_tpu_skip_kv_preserves_cache_after_write_kernel_warmup():
    if not _has_tpu():
        pytest.skip("Requires TPU runtime")
    import jax
    import numpy as np
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.forward_context import set_forward_context

    from vllm_torchtpu.layers.adapter.attention import (
        PallasAttentionBackend,
        PallasAttentionBackendImpl,
    )
    from vllm_torchtpu.layers.adapter.kv_cache_update import (
        attention_skip_kv_update_for_layer,
        init_s2b_layer_kernels,
        pallas_kv_cache_update_for_layer,
    )
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    device = torch.device("tpu")
    num_pages, page_size, num_kv_heads, head_size = 32, 1024, 2, 256
    kv_shape = PallasAttentionBackend.get_kv_cache_shape(
        num_pages, page_size, num_kv_heads, head_size, torch.bfloat16
    )
    kv_cache = torch.zeros(kv_shape, dtype=torch.bfloat16, device=device)
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:1]).reshape(1, 1), ("data", "model")
    )
    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config):
        impl = PallasAttentionBackendImpl(
            num_heads=12,
            head_size=head_size,
            scale=head_size**-0.5,
            num_kv_heads=num_kv_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="bfloat16",
            logits_soft_cap=None,
            attn_type="decoder",
            kv_sharing_target_layer_name=None,
        )
        impl.sinks = None
        layer = SimpleNamespace(
            layer_name="mtp.layers.0.self_attn.attn",
            impl=impl,
            _k_scale_float=1.0,
            _v_scale_float=1.0,
            kv_cache=kv_cache,
        )
        vllm_config.compilation_config.static_forward_context[layer.layer_name] = layer

    with set_vllm_model_wrapper_context(
        kv_caches=[kv_cache],
        mesh=mesh,
        layer_name_to_kvcache_index={layer.layer_name: 0},
        vllm_config=vllm_config,
    ):
        # Warm skip_kv_update=False FIRST (mirrors Eagle3Proposer.precompile order).
        write_kernel = impl._build_rpa_kernel(None, None, None, skip_kv_update=False)
        init_s2b_layer_kernels(layer)
        assert impl._s2b_skip_kv_rpa_kernel is not write_kernel

        k_all = torch.randn(
            16, num_kv_heads, head_size, dtype=torch.bfloat16, device=device
        )
        v_all = torch.randn(
            16, num_kv_heads, head_size, dtype=torch.bfloat16, device=device
        )
        q_tip = torch.randn(8, 12, head_size, dtype=torch.bfloat16, device=device)
        block_tables = torch.arange(16, dtype=torch.int32, device=device)

        md_fill = AttentionMetadata(
            input_positions=None,
            block_tables=block_tables,
            seq_lens=torch.full((8,), 2, dtype=torch.int32, device=device),
            query_start_loc=torch.arange(0, 17, 2, dtype=torch.int32, device=device),
            request_distribution=torch.tensor(
                [0, 0, 8], dtype=torch.int32, device=device
            ),
        )
        with set_forward_context({layer.layer_name: md_fill}, vllm_config):
            pallas_kv_cache_update_for_layer(layer, k_all, v_all)

        kv_snapshot = kv_cache.cpu().view(torch.uint16).clone()
        md_tip = AttentionMetadata(
            input_positions=None,
            block_tables=block_tables,
            seq_lens=torch.full((8,), 2, dtype=torch.int32, device=device),
            query_start_loc=torch.arange(9, dtype=torch.int32, device=device),
            request_distribution=torch.tensor(
                [8, 8, 8], dtype=torch.int32, device=device
            ),
        )
        compiled_tip = torch.compile(
            lambda q: attention_skip_kv_update_for_layer(layer, q),
            backend="tpu",
            fullgraph=True,
        )
        with set_forward_context({layer.layer_name: md_tip}, vllm_config):
            out = compiled_tip(q_tip)
        assert out.shape == (8, 12, head_size)
        assert torch.isfinite(out).all().item()
        assert torch.equal(kv_cache.cpu().view(torch.uint16), kv_snapshot)
