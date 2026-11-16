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
"""Unit tests for MiniMax-H3 Pallas kernels, TPU compile hook, and denoise patches."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from tests_omni.omni_test_utils import assert_parity

pytestmark = pytest.mark.omni


def test_diffusion_adaln_pallas_interpret_parity():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.kernels.diffusion_adaln.kernel import (
        indexed_gate_pallas,
        indexed_gate_rms_norm_scale_shift_pallas,
        indexed_scale_shift_pallas,
        rms_norm_indexed_scale_shift_pallas,
    )

    eps = 1e-6
    rng = np.random.default_rng(0)
    # Exercise non-multiple-of-8 R (e.g. 6 and 9) and non-power-of-2 S (e.g. 17).
    for s, r, d in ((17, 6, 256), (256, 9, 256)):
        x_np = rng.standard_normal((s, d)).astype(np.float32)
        br_np = rng.standard_normal((s, d)).astype(np.float32)
        w_np = rng.standard_normal((d,)).astype(np.float32)
        shift_np = rng.standard_normal((r, d)).astype(np.float32)
        scale_np = rng.standard_normal((r, d)).astype(np.float32)
        gate_np = rng.standard_normal((r, d)).astype(np.float32)
        idx_np = rng.integers(0, r, size=(s,), dtype=np.int32)

        x_t = torch.from_numpy(x_np).to(torch.bfloat16)
        br_t = torch.from_numpy(br_np).to(torch.bfloat16)
        w_t = torch.from_numpy(w_np).to(torch.bfloat16)
        shift_t = torch.from_numpy(shift_np).to(torch.bfloat16)
        scale_t = torch.from_numpy(scale_np).to(torch.bfloat16)
        gate_t = torch.from_numpy(gate_np).to(torch.bfloat16)
        idx_t = torch.from_numpy(idx_np).to(torch.long)

        x_j = jnp.asarray(x_t.float().numpy(), dtype=jnp.bfloat16)
        br_j = jnp.asarray(br_t.float().numpy(), dtype=jnp.bfloat16)
        w_j = jnp.asarray(w_t.float().numpy(), dtype=jnp.bfloat16)
        shift_j = jnp.asarray(shift_t.float().numpy(), dtype=jnp.bfloat16)
        scale_j = jnp.asarray(scale_t.float().numpy(), dtype=jnp.bfloat16)
        gate_j = jnp.asarray(gate_t.float().numpy(), dtype=jnp.bfloat16)
        idx_j = jnp.asarray(idx_np, dtype=jnp.int32)

        # 1. rms_norm_indexed_scale_shift
        got_rms = rms_norm_indexed_scale_shift_pallas(
            x_j, w_j, shift_j, scale_j, idx_j, eps=eps, interpret=True
        )
        got_rms_t = torch.from_numpy(np.asarray(got_rms, dtype=np.float32)).to(
            torch.bfloat16
        )
        norm_ref = (
            x_t.float()
            * torch.rsqrt(x_t.float().pow(2).mean(-1, keepdim=True) + eps)
            * w_t.float()
        )
        want_rms = (
            norm_ref * (1.0 + scale_t[idx_t].float()) + shift_t[idx_t].float()
        ).to(torch.bfloat16)
        assert_parity(
            got_rms_t,
            want_rms,
            name=f"adaln_rms_s{s}_r{r}",
            max_rel_l2=5e-3,
            max_abs=2e-2,
        )

        # 2. indexed_gate_rms_norm_scale_shift
        got_res, got_mod = indexed_gate_rms_norm_scale_shift_pallas(
            x_j, gate_j, br_j, w_j, shift_j, scale_j, idx_j, eps=eps, interpret=True
        )
        got_res_t = torch.from_numpy(np.asarray(got_res, dtype=np.float32)).to(
            torch.bfloat16
        )
        got_mod_t = torch.from_numpy(np.asarray(got_mod, dtype=np.float32)).to(
            torch.bfloat16
        )
        want_res = (x_t.float() + gate_t[idx_t].float() * br_t.float()).to(
            torch.bfloat16
        )
        upd = want_res.float()
        want_mod = (
            upd
            * torch.rsqrt(upd.pow(2).mean(-1, keepdim=True) + eps)
            * w_t.float()
            * (1.0 + scale_t[idx_t].float())
            + shift_t[idx_t].float()
        ).to(torch.bfloat16)
        assert_parity(
            got_res_t,
            want_res,
            name=f"adaln_res_s{s}_r{r}",
            max_rel_l2=5e-3,
            max_abs=2e-2,
        )
        assert_parity(
            got_mod_t,
            want_mod,
            name=f"adaln_mod_s{s}_r{r}",
            max_rel_l2=5e-3,
            max_abs=2e-2,
        )

        # 3. indexed_gate & indexed_scale_shift
        got_gate = indexed_gate_pallas(x_j, gate_j, br_j, idx_j, interpret=True)
        got_gate_t = torch.from_numpy(np.asarray(got_gate, dtype=np.float32)).to(
            torch.bfloat16
        )
        assert_parity(
            got_gate_t,
            want_res,
            name=f"adaln_gate_s{s}_r{r}",
            max_rel_l2=5e-3,
            max_abs=2e-2,
        )

        got_ss = indexed_scale_shift_pallas(
            x_j, shift_j, scale_j, idx_j, interpret=True
        )
        got_ss_t = torch.from_numpy(np.asarray(got_ss, dtype=np.float32)).to(
            torch.bfloat16
        )
        want_ss = (
            x_t.float() * (1.0 + scale_t[idx_t].float()) + shift_t[idx_t].float()
        ).to(torch.bfloat16)
        assert_parity(
            got_ss_t,
            want_ss,
            name=f"adaln_ss_s{s}_r{r}",
            max_rel_l2=5e-3,
            max_abs=2e-2,
        )
    del jax


def test_minimax_qk_norm_rope_pallas_interpret_parity():
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from vllm_omni.diffusion.layers.fused_qk_norm_rope import _eager_qk_norm_rope

    from vllm_torchtpu.kernels.diffusion_attention.minimax_qk_norm_rope import (
        fused_minimax_qk_norm_rope,
    )

    eps = 1e-6
    rng = np.random.default_rng(42)
    # Test non-multiple-of-8 heads (e.g. H=7, H=56) and unaligned token counts (T=17).
    for t, h in ((17, 7), (32, 14)):
        q_t = torch.from_numpy(rng.standard_normal((t, h, 128)).astype(np.float32)).to(
            torch.bfloat16
        )
        k_t = torch.from_numpy(rng.standard_normal((t, h, 128)).astype(np.float32)).to(
            torch.bfloat16
        )
        qw_t = torch.from_numpy(rng.standard_normal((128,)).astype(np.float32)).to(
            torch.bfloat16
        )
        kw_t = torch.from_numpy(rng.standard_normal((128,)).astype(np.float32)).to(
            torch.bfloat16
        )
        angles = torch.from_numpy(rng.standard_normal((t, 48)).astype(np.float32))
        rope_t = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).to(
            torch.bfloat16
        )

        want_q, want_k = _eager_qk_norm_rope(
            q_t, k_t, qw_t, kw_t, rope_t, eps, 128, 96, interleaved=False
        )

        qo_j, ko_j = fused_minimax_qk_norm_rope(
            jnp.asarray(q_t.float().numpy(), dtype=jnp.bfloat16),
            jnp.asarray(k_t.float().numpy(), dtype=jnp.bfloat16),
            jnp.asarray(qw_t.float().numpy(), dtype=jnp.bfloat16),
            jnp.asarray(kw_t.float().numpy(), dtype=jnp.bfloat16),
            jnp.asarray(rope_t.float().numpy(), dtype=jnp.bfloat16),
            rot_dim=96,
            eps=eps,
            interpret=True,
        )
        got_q = torch.from_numpy(np.asarray(qo_j, dtype=np.float32)).to(torch.bfloat16)
        got_k = torch.from_numpy(np.asarray(ko_j, dtype=np.float32)).to(torch.bfloat16)
        # Products of unit-normal activations and weights reach |x| ~ 4-6 where
        # 1 BF16 ULP is 0.03125; keep rel_l2 tight at 5e-3 and allow <= 2 ULPs.
        assert_parity(
            got_q,
            want_q,
            name=f"qknorm_rope_q_t{t}_h{h}",
            max_rel_l2=5e-3,
            max_abs=6.5e-2,
        )
        assert_parity(
            got_k,
            want_k,
            name=f"qknorm_rope_k_t{t}_h{h}",
            max_rel_l2=5e-3,
            max_abs=6.5e-2,
        )


def test_diffusion_tpu_compile_patch(monkeypatch):
    from vllm_omni.diffusion.worker import diffusion_model_runner as dmr

    from vllm_torchtpu.omni import patches

    compiled_calls: list[tuple[Any, dict]] = []

    def fake_regionally_compile(model, *args, **kwargs):
        compiled_calls.append((model, kwargs))
        return model

    monkeypatch.setattr(
        "vllm_omni.diffusion.compile.regionally_compile", fake_regionally_compile
    )

    class DummyBlock(nn.Module):
        def forward(self, x):
            return x

    class DummyDiT(nn.Module):
        _repeated_blocks = ["DummyBlock"]

        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([DummyBlock()])

    orig_load = lambda self, *a, **kw: None  # noqa: E731
    orig_comp = lambda self, attr: compiled_calls.append(("orig", {"attr": attr}))  # noqa: E731
    monkeypatch.setattr(dmr.DiffusionModelRunner, "load_model", orig_load)
    monkeypatch.setattr(dmr.DiffusionModelRunner, "_compile_transformer", orig_comp)

    patches._patch_diffusion_tpu_compile()
    patched_load = dmr.DiffusionModelRunner.load_model
    patched_compile = dmr.DiffusionModelRunner._compile_transformer
    # Re-installing the patch (e.g. from set_device) must be a no-op and must
    # not double-wrap load_model.
    patches._patch_diffusion_tpu_compile()
    assert dmr.DiffusionModelRunner.load_model is patched_load
    assert dmr.DiffusionModelRunner._compile_transformer is patched_compile

    class ValidatedPipeline:
        _dit_modules = ("transformer",)

        def __init__(self, transformer):
            self.transformer = transformer

    setattr(ValidatedPipeline, patches.TPU_COMPILE_VALIDATED_ATTR, True)

    class UnvalidatedPipeline(ValidatedPipeline):
        pass

    setattr(UnvalidatedPipeline, patches.TPU_COMPILE_VALIDATED_ATTR, False)

    def make_runner(pipeline):
        runner = SimpleNamespace(
            device=SimpleNamespace(type="tpu"),
            pipeline=pipeline,
            od_config=SimpleNamespace(
                enforce_eager=False,
                diffusion_compile_dynamic=True,
                diffusion_compile_granularity="regional",
            ),
        )
        runner._compile_transformer = (
            dmr.DiffusionModelRunner._compile_transformer.__get__(runner)
        )
        return runner

    # Pipelines that have not opted in keep the eager path.
    dmr.DiffusionModelRunner.load_model(make_runner(UnvalidatedPipeline(DummyDiT())))
    assert compiled_calls == []

    # Opted-in pipelines compile regionally with backend="tpu", dynamic=False.
    dit = DummyDiT()
    dmr.DiffusionModelRunner.load_model(make_runner(ValidatedPipeline(dit)))
    assert len(compiled_calls) == 1
    assert compiled_calls[0][0] is dit
    assert compiled_calls[0][1] == {"backend": "tpu", "dynamic": False}


def test_minimax_h3_static_timestep_classes_equivalence():
    """Verify the static 4-class unique_timesteps + inverse_indices maps every
    packed token to the exact same timestep value as fill_timesteps + torch.unique,
    both when step 0 has t_video == t_audio == 0 and when step > 0 differs."""
    seq_len = 24
    img_pos = torch.tensor([4, 5, 6, 7, 8, 9], dtype=torch.long)
    upd_mask = torch.tensor([False, False, True, True, True, True], dtype=torch.bool)
    aud_pos = torch.tensor([10, 11, 12, 13], dtype=torch.long)
    aud_upd_mask = torch.tensor([True, True, True, False], dtype=torch.bool)

    cls = torch.zeros(seq_len, dtype=torch.long)
    cls[img_pos[upd_mask]] = 0
    cls[img_pos[~upd_mask]] = 1
    cls[aud_pos[aud_upd_mask]] = 2
    cls[aud_pos[~aud_upd_mask]] = 3
    present_classes, static_inv = torch.unique(cls, sorted=True, return_inverse=True)
    present_tuple = tuple(int(c) for c in present_classes.tolist())
    assert present_tuple == (0, 1, 2, 3)

    for t_v, t_a, cond_v, cond_a in (
        (0.0, 0.0, 0.05, 0.02),  # Step 0 where t_v == t_a == 0.0!
        (0.25, 0.60, 0.25, 0.60),  # Step > 0 where cond == target!
        (0.12, 0.45, 0.20, 0.50),  # All 4 distinct!
    ):
        # Reference upstream fill_timesteps + torch.unique
        ref_ts = torch.full((seq_len,), float(t_v), dtype=torch.float32)
        ref_ts[img_pos[upd_mask]] = float(t_v)
        ref_ts[img_pos[~upd_mask]] = float(cond_v)
        ref_ts[aud_pos[aud_upd_mask]] = float(t_a)
        ref_ts[aud_pos[~aud_upd_mask]] = float(cond_a)
        ref_u, ref_inv = torch.unique(ref_ts, sorted=True, return_inverse=True)

        # Static fixed-M path
        vals = (float(t_v), float(cond_v), float(t_a), float(cond_a))
        stat_u = torch.tensor([vals[c] for c in present_tuple], dtype=torch.float32)

        assert stat_u.shape == (4,)  # Constant M across all steps!
        torch.testing.assert_close(stat_u[static_inv], ref_u[ref_inv], rtol=0, atol=0)


def test_block_sparse_attention_pallas_interpret_parity():
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.kernels.diffusion_attention.block_sparse import (
        block_sparse_attention_bshd,
        sol_routing_stats,
    )

    rng = np.random.default_rng(7)
    bsz, seq_len, heads, dim = 1, 512, 2, 128
    valid_len = 480
    prefix_tokens = 140
    block = 128
    scale = dim**-0.5

    q_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    k_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    v_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)

    # PyTorch exact masked reference over valid_len tokens
    qf = q_t.float().permute(0, 2, 1, 3)  # [B, H, S, D]
    kf = k_t.float().permute(0, 2, 1, 3)
    vf = v_t.float().permute(0, 2, 1, 3)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    valid_k = torch.arange(seq_len) < valid_len
    scores = scores.masked_fill(~valid_k[None, None, None, :], -1e30)
    probs = torch.softmax(scores, dim=-1)
    ref_out = torch.matmul(probs, vf).permute(0, 2, 1, 3).to(torch.bfloat16)

    q_j = jnp.asarray(q_t.float().numpy(), dtype=jnp.bfloat16)
    k_j = jnp.asarray(k_t.float().numpy(), dtype=jnp.bfloat16)
    v_j = jnp.asarray(v_t.float().numpy(), dtype=jnp.bfloat16)

    # 1. Dense parity (max_density=1.0) against exact masked softmax over valid_len
    got_dense_j = block_sparse_attention_bshd(
        q_j,
        k_j,
        v_j,
        scale=scale,
        valid_len=valid_len,
        prefix_tokens=prefix_tokens,
        block=block,
        max_density=1.0,
        sink_stride=4,
        interpret=True,
    )
    got_dense = torch.from_numpy(np.asarray(got_dense_j, dtype=np.float32)).to(
        torch.bfloat16
    )
    assert_parity(
        got_dense[:, :valid_len],
        ref_out[:, :valid_len],
        name="block_sparse_dense_parity",
        max_rel_l2=1e-2,
        max_abs=2e-2,
    )

    # 2. Sparse routing (max_density=0.5, prefix=140 -> 2 prefix blocks = 256 rows):
    #    Prefix query blocks [0:256] MUST match exact dense attention!
    got_sparse_j = block_sparse_attention_bshd(
        q_j,
        k_j,
        v_j,
        scale=scale,
        valid_len=valid_len,
        prefix_tokens=prefix_tokens,
        block=block,
        max_density=0.5,
        sink_stride=4,
        interpret=True,
    )
    got_sparse = torch.from_numpy(np.asarray(got_sparse_j, dtype=np.float32)).to(
        torch.bfloat16
    )
    assert torch.isfinite(got_sparse.float()).all()
    assert_parity(
        got_sparse[:, :256],
        ref_out[:, :256],
        name="block_sparse_prefix_parity",
        max_rel_l2=1e-2,
        max_abs=2e-2,
    )

    # 3. Verify 768p 5s T2VA routing density at S=37,760 with block=1024, sink_stride=8
    seg_c1 = (jnp.arange(37760, dtype=jnp.int32) >= 37719).astype(jnp.int32)
    q_c1 = jnp.ones((1, 37760, 128), dtype=jnp.bfloat16) * 0.1
    stats = sol_routing_stats(
        q_c1,
        q_c1,
        seg_c1,
        block=1024,
        prefix_tokens=412,
        max_density=0.25,
        sink_stride=8,
    )
    assert stats["n_b"] == 37
    assert stats["k_cap"] == 10
    assert 0.20 <= float(stats["density"]) <= 0.30


def test_block_sparse_attention_rejects_vsa_gate_compress():
    from vllm_torchtpu.omni.attention import TpuBlockSparseAttentionImpl

    impl = object.__new__(TpuBlockSparseAttentionImpl)
    q = torch.zeros(1, 8, 2, 128, dtype=torch.bfloat16)
    meta = SimpleNamespace(
        attn_mask=None, extra={"gate_compress": torch.zeros(1, 8, 2, 128)}
    )
    with pytest.raises(NotImplementedError, match="gate_compress"):
        impl.forward(q, q, q, meta)


def test_block_sparse_attention_pallas_interpret_batched_gqa_parity():
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.kernels.diffusion_attention.block_sparse import (
        block_sparse_attention_bshd,
    )

    rng = np.random.default_rng(11)
    bsz, seq_len, heads, kv_heads, dim = 2, 512, 4, 2, 128
    valid_len = 448
    block = 128
    scale = dim**-0.5

    def rand(shape):
        return torch.from_numpy(rng.standard_normal(shape).astype(np.float32) * 0.5).to(
            torch.bfloat16
        )

    q_t = rand((bsz, seq_len, heads, dim))
    k_t = rand((bsz, seq_len, kv_heads, dim))
    v_t = rand((bsz, seq_len, kv_heads, dim))

    def reference(valid: int) -> torch.Tensor:
        rep = heads // kv_heads
        qf = q_t.float().permute(0, 2, 1, 3)
        kf = k_t.float().repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
        vf = v_t.float().repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
        scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
        valid_k = torch.arange(seq_len) < valid
        scores = scores.masked_fill(~valid_k[None, None, None, :], -1e30)
        out = torch.matmul(torch.softmax(scores, dim=-1), vf)
        return out.permute(0, 2, 1, 3).to(torch.bfloat16)

    got_j = block_sparse_attention_bshd(
        jnp.asarray(q_t.float().numpy(), dtype=jnp.bfloat16),
        jnp.asarray(k_t.float().numpy(), dtype=jnp.bfloat16),
        jnp.asarray(v_t.float().numpy(), dtype=jnp.bfloat16),
        scale=scale,
        valid_len=valid_len,
        prefix_tokens=0,
        block=block,
        max_density=1.0,
        sink_stride=4,
        interpret=True,
    )
    got = torch.from_numpy(np.asarray(got_j, dtype=np.float32)).to(torch.bfloat16)
    assert got.shape == (bsz, seq_len, heads, dim)
    assert_parity(
        got[:, :valid_len],
        reference(valid_len)[:, :valid_len],
        name="block_sparse_batched_gqa_parity",
        max_rel_l2=1e-2,
        max_abs=2e-2,
    )

    # Must-fail control: the same tolerance rejects a reference that attends
    # to the padded tail, so the parity check can detect a masking bug.
    wrong = reference(seq_len)[:, :valid_len].float()
    diff = (got[:, :valid_len].float() - wrong).norm() / wrong.norm()
    assert float(diff) > 1e-2


def _m0_outlier_case(jnp, interpret: bool):
    """Head 1 has two keys ~200 log2 units above the self-block row max.

    bf16 rounds 39.6 to 39.5, so their true softmax weights are about 5.9:1
    (2.55 log2 units apart); a clamp at M0_SHIFT + M0_CLAMP flattens them to 1:1.
    """
    from vllm_torchtpu.kernels.diffusion_attention import block_sparse as bs

    rng = np.random.default_rng(3)
    h, s, d, blk = 2, 512, 128, 128
    scale = d**-0.5
    q = rng.standard_normal((h, s, d)).astype(np.float32) * 0.5
    k = rng.standard_normal((h, s, d)).astype(np.float32) * 0.5
    v = rng.standard_normal((h, s, d)).astype(np.float32)
    q[1, 300] = 0.0
    q[1, 300, 0] = 40.0
    k[1, 10] = 0.0
    k[1, 10, 0] = 40.0
    k[1, 20] = 0.0
    k[1, 20, 0] = 39.6
    qj, kj, vj = (jnp.asarray(x, dtype=jnp.bfloat16) for x in (q, k, v))
    seg = jnp.zeros((s,), jnp.int32)

    qf, kf, vf = (np.asarray(x, dtype=np.float32) for x in (qj, kj, vj))
    sc = np.einsum("hsd,htd->hst", qf, kf) * scale
    sc -= sc.max(-1, keepdims=True)
    p = np.exp(sc)
    ref = np.einsum("hst,htd->hsd", p / p.sum(-1, keepdims=True), vf)

    def run():
        return np.asarray(
            bs.sol_block_sparse_attention_hsd(
                qj,
                kj,
                vj,
                seg,
                scale=scale,
                block=blk,
                max_density=1.0,
                sink_stride=4,
                interpret=interpret,
            ),
            dtype=np.float32,
        )

    safe = bs.m0_safe_heads(qj, kj, seg, seg, score_scale=scale * bs.LOG2_E, block=blk)
    return bs, run, ref, np.asarray(safe), h


def test_block_sparse_m0_online_fallback_for_outlier_heads(monkeypatch):
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    bs, run, ref, safe, h = _m0_outlier_case(jnp, interpret=True)

    # The bound keeps the ordinary head on the fixed reference and moves the
    # outlier head to online softmax.
    assert safe.tolist() == [1, 0]
    out = run()
    np.testing.assert_allclose(out, ref, atol=1e-2, rtol=0)

    # Must-fail control: forcing every head onto the fixed reference clamps the
    # two outlier keys to equal weight and the row is visibly wrong.
    monkeypatch.setattr(bs, "m0_safe_heads", lambda *a, **kw: jnp.ones((h,), jnp.int32))
    forced = run()
    assert float(np.abs(forced[1, 300] - ref[1, 300]).max()) > 0.5
    np.testing.assert_allclose(forced[0], ref[0], atol=1e-2, rtol=0)


def _m0_routed_reference(
    bs, q, k, v, seg, *, scale, block, max_density, sink_stride, prefix_tokens=0
):
    """Exact float64 softmax restricted to the kernel's routed key blocks."""
    import jax.numpy as jnp

    h, s0, _ = q.shape
    b = min(block, -(-s0 // 128) * 128)
    s = -(-s0 // b) * b
    seg_i32 = jnp.asarray(seg, jnp.int32)
    qp, kp, vp = q, k, v
    if s != s0:
        pad = ((0, 0), (0, s - s0), (0, 0))
        qp, kp, vp = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)
        seg_i32 = jnp.concatenate(
            [seg_i32, jnp.broadcast_to(seg_i32[-1] + 1, (s - s0,))]
        )
    r = bs._route_core(
        qp,
        kp,
        seg_i32,
        scale=scale,
        block=b,
        tau=1.0,
        thresh_type="diag",
        prefix_tokens=prefix_tokens,
        max_density=max_density,
        sink_stride=sink_stride,
        seg_k=seg_i32,
    )
    idx = np.asarray(r["active_k_indices"])
    cnt = np.asarray(r["active_k_count"])
    n_q = s // b
    blk_mask = np.zeros((h, n_q, n_q), bool)
    for hh in range(h):
        for qi in range(n_q):
            blk_mask[hh, qi, idx[hh, qi, : cnt[hh, qi]]] = True
    if prefix_tokens > 0 and not r["is_dense"]:
        n_pre_q = min(n_q, (prefix_tokens + b - 1) // b)
        valid_kb = np.asarray(seg_i32).reshape(n_q, b).min(axis=1) == 0
        blk_mask[:, :n_pre_q, :] = valid_kb[None, None, :]
    tok = np.repeat(np.repeat(blk_mask, b, axis=1), b, axis=2)
    segn = np.asarray(seg_i32)
    tok &= segn[None, :, None] == segn[None, None, :]
    qf, kf, vf = (np.asarray(x, dtype=np.float64) for x in (qp, kp, vp))
    sc = np.where(tok, np.einsum("hsd,htd->hst", qf, kf) * scale, -np.inf)
    sc -= sc.max(-1, keepdims=True)
    p = np.exp(sc)
    out = np.einsum("hst,htd->hsd", p / p.sum(-1, keepdims=True), vf)
    return out[:, :s0]


def _m0_sparse_padded_case(prefix_tokens: int, interpret: bool):
    """Sparse routing, padded tail and masked blocks with an outlier head.

    Head 1 has query rows ~200 log2 units above their own block; huge padding
    keys/rows on both heads must be ignored by the kernel and by the gate.
    """
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.diffusion_attention import block_sparse as bs

    rng = np.random.default_rng(11)
    h, s0, d, blk = 2, 2000, 128, 128
    scale = d**-0.5
    q = rng.standard_normal((h, s0, d)).astype(np.float32) * 0.5
    k = rng.standard_normal((h, s0, d)).astype(np.float32) * 0.5
    v = rng.standard_normal((h, s0, d)).astype(np.float32)
    seg = (np.arange(s0) >= 1950).astype(np.int32)
    for row in (1900, 1940):
        q[1, row] = 0.0
        q[1, row, 0] = 40.0
    k[1, 10] = 0.0
    k[1, 10, 0] = 40.0
    k[1, 20] = 0.0
    k[1, 20, 0] = 39.6
    k[1, 1990] = 0.0
    k[1, 1990, 0] = 400.0
    q[0, 1995] = 0.0
    q[0, 1995, 0] = 400.0
    k[0, 1996] = 0.0
    k[0, 1996, 0] = 400.0
    qj, kj, vj = (jnp.asarray(x, dtype=jnp.bfloat16) for x in (q, k, v))
    segj = jnp.asarray(seg)
    kw = dict(scale=scale, block=blk, max_density=0.25, sink_stride=4)
    ref = _m0_routed_reference(bs, qj, kj, vj, segj, prefix_tokens=prefix_tokens, **kw)
    out = np.asarray(
        bs.sol_block_sparse_attention_hsd(
            qj, kj, vj, segj, prefix_tokens=prefix_tokens, interpret=interpret, **kw
        ),
        dtype=np.float32,
    )
    pad_seg = np.concatenate([seg, np.ones(2048 - s0, np.int32)])
    pad = ((0, 0), (0, 2048 - s0), (0, 0))
    safe = np.asarray(
        bs.m0_safe_heads(
            jnp.pad(qj, pad),
            jnp.pad(kj, pad),
            jnp.asarray(pad_seg),
            jnp.asarray(pad_seg),
            score_scale=scale * bs.LOG2_E,
            block=blk,
        )
    )
    return out, ref, seg == 0, safe


def _check_sparse_padded(out, ref, valid, safe):
    # Padding outliers must not flip head 0; the real outlier flips head 1.
    assert safe.tolist() == [1, 0]
    diff = (out - ref)[:, valid]
    assert np.isfinite(out[:, valid]).all()
    rel = np.linalg.norm(diff, axis=-1) / np.maximum(
        np.linalg.norm(ref[:, valid], axis=-1), 1e-6
    )
    assert float(np.abs(diff).max()) <= 1e-2
    assert float(rel.max()) <= 2e-2


@pytest.mark.parametrize("prefix_tokens", [0, 300])
def test_block_sparse_m0_online_sparse_padded_tail(prefix_tokens):
    pytest.importorskip("jax")
    _check_sparse_padded(*_m0_sparse_padded_case(prefix_tokens, interpret=True))


def _m0_anchor_case(interpret: bool):
    """True excess ~200 while |q|*kc is only ~105: only the anchor term of the
    gate bound flags this head."""
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.diffusion_attention import block_sparse as bs

    rng = np.random.default_rng(4)
    h, s, d, blk = 1, 512, 128, 128
    scale = d**-0.5
    u = scale * bs.LOG2_E
    q = rng.standard_normal((h, s, d)).astype(np.float32) * 0.01
    k = rng.standard_normal((h, s, d)).astype(np.float32) * 0.01
    v = rng.standard_normal((h, s, d)).astype(np.float32)
    c = 10.0
    a = 100.0 / (c * u)
    k[0, :, 0] = a
    k[0, 256:512, 0] = -a
    k[0, 1:256, 0] = 0.9 * a
    q[0, 384:512, 0] = c
    qj, kj, vj = (jnp.asarray(x, dtype=jnp.bfloat16) for x in (q, k, v))
    seg = jnp.zeros((s,), jnp.int32)
    qf, kf, vf = (np.asarray(x, dtype=np.float64) for x in (qj, kj, vj))
    sc = np.einsum("hsd,htd->hst", qf, kf) * scale
    sc -= sc.max(-1, keepdims=True)
    p = np.exp(sc)
    ref = np.einsum("hst,htd->hsd", p / p.sum(-1, keepdims=True), vf)
    safe = np.asarray(bs.m0_safe_heads(qj, kj, seg, seg, score_scale=u, block=blk))
    out = np.asarray(
        bs.sol_block_sparse_attention_hsd(
            qj,
            kj,
            vj,
            seg,
            scale=scale,
            block=blk,
            max_density=1.0,
            sink_stride=4,
            interpret=interpret,
        ),
        dtype=np.float32,
    )
    return out, ref, safe


def test_block_sparse_m0_gate_anchor_term():
    pytest.importorskip("jax")
    out, ref, safe = _m0_anchor_case(interpret=True)
    assert safe.tolist() == [0]
    np.testing.assert_allclose(out, ref, atol=2e-2, rtol=0)


def test_block_sparse_m0_gate_reuses_routing_block_means():
    pytest.importorskip("jax")
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.diffusion_attention import block_sparse as bs

    rng = np.random.default_rng(5)
    h, s, d, blk = 3, 1024, 128, 128
    scale = d**-0.5
    q = jnp.asarray(rng.standard_normal((h, s, d)) * 2.0, dtype=jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((h, s, d)) * 2.0, dtype=jnp.bfloat16)
    seg = (jnp.arange(s) >= 1000).astype(jnp.int32)
    r = bs._route_core(
        q,
        k,
        seg,
        scale=scale,
        block=blk,
        tau=1.0,
        thresh_type="diag",
        prefix_tokens=0,
        max_density=0.25,
        sink_stride=4,
        seg_k=seg,
    )
    u = scale * bs.LOG2_E
    own = bs.m0_safe_heads(q, k, seg, seg, score_scale=u, block=blk)
    reused = bs.m0_safe_heads(
        q, k, seg, seg, score_scale=u, block=blk, k_bar=r["k_bar"]
    )
    assert np.asarray(own).tolist() == np.asarray(reused).tolist()
    # Ordinary heads (bound ~80 log2 units) must stay on the fixed path.
    assert np.asarray(own).tolist() == [1, 1, 1]


def test_block_sparse_m0_gate_w_err_weighted_kmean_and_empty_block():
    pytest.importorskip("jax")
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.diffusion_attention import block_sparse as bs

    # 1. w_err term: kmean - k_bar_0 = -10084.83 rounds in bf16 to -10112 (-27.2).
    # Without w_err, the bound drops to ~127 <= 140 while true excess is 148 > 144.
    s3, d, blk = 384, 128, 128
    k1 = np.zeros((1, s3, d), dtype=np.float32)
    k1[0, 0:128, 0] = 10048.0
    k1[0, 128, 0] = 10240.0
    k1[0, 129:256, 0] = -192.0
    k1[0, 256:384, 0] = -10048.0
    q1 = np.zeros((1, s3, d), dtype=np.float32)
    q1[0, 0, 0] = 1.0
    seg3 = jnp.zeros(s3, dtype=jnp.int32)
    u1 = 148.0 / (10240.0 - 10048.0)
    safe1 = bs.m0_safe_heads(
        jnp.asarray(q1, jnp.bfloat16),
        jnp.asarray(k1, jnp.bfloat16),
        seg3,
        seg3,
        score_scale=u1,
        block=blk,
    )
    assert np.asarray(safe1).tolist() == [0]

    # 2. counts-weighted kmean: block 0 has 128 keys at 0, block 1 has 1 valid key
    # at +200 and 127 padded tokens. Weighted kmean is ~1.55 (bound ~148 > 140 for
    # q=-0.75), whereas unweighted mean(k_bar)=100 collapses the bound to 0.
    s2 = 256
    k2 = np.zeros((1, s2, d), dtype=np.float32)
    k2[0, 128, 0] = 200.0
    q2 = np.zeros((1, s2, d), dtype=np.float32)
    q2[0, 0, 0] = -0.75
    seg2 = (jnp.arange(s2) >= 129).astype(jnp.int32)
    safe2 = bs.m0_safe_heads(
        jnp.asarray(q2, jnp.bfloat16),
        jnp.asarray(k2, jnp.bfloat16),
        seg2,
        seg2,
        score_scale=1.0,
        block=blk,
    )
    assert np.asarray(safe2).tolist() == [0]

    # 3. seg_q != seg_k with an empty key block: slot 0 drops M0_SHIFT, so the
    # gate must mark that head unsafe rather than trusting the 140 threshold.
    seg_q = jnp.zeros(s2, dtype=jnp.int32)
    seg_k = jnp.concatenate(
        [jnp.ones(blk, dtype=jnp.int32), jnp.zeros(blk, dtype=jnp.int32)]
    )
    q3 = jnp.zeros((1, s2, d), dtype=jnp.bfloat16).at[0, 0, 0].set(10.0)
    k3 = jnp.zeros((1, s2, d), dtype=jnp.bfloat16).at[0, blk:, 0].set(10.0)
    safe3 = bs.m0_safe_heads(q3, k3, seg_q, seg_k, score_scale=1.0, block=blk)
    assert np.asarray(safe3).tolist() == [0]


def test_tpu_omni_fp8_config_layer_policy():
    from vllm.model_executor.layers.linear import LinearBase
    from vllm_omni.quantization.factory import build_quant_config

    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedLinearMethod,
    )
    from vllm_torchtpu.omni.quantization import (
        TpuOmniFp8Config,
        register_omni_tpu_quantization,
    )

    register_omni_tpu_quantization()
    cfg = build_quant_config(
        {
            "method": "fp8",
            "ignored_layers": ["blocks.0.*", "blocks.1.*", "blocks.49.*"],
        }
    )
    assert isinstance(cfg, TpuOmniFp8Config)
    assert not cfg.is_checkpoint_fp8_serialized
    # FP8 Ulysses all-to-all changes numerics (unscaled e4m3 cast), so it is
    # opt-in and stays off by default.
    assert cfg.fp8_ulysses_a2a is False
    assert cfg.fp8_ulysses_a2a_mode == "all"
    assert TpuOmniFp8Config().fp8_ulysses_a2a is False

    cfg_on = build_quant_config({"method": "fp8", "fp8_ulysses_a2a": True})
    assert isinstance(cfg_on, TpuOmniFp8Config)
    assert cfg_on.fp8_ulysses_a2a is True

    cfg_out = build_quant_config(
        {"method": "fp8", "fp8_ulysses_a2a": True, "fp8_ulysses_a2a_mode": "out"}
    )
    assert isinstance(cfg_out, TpuOmniFp8Config)
    assert cfg_out.fp8_ulysses_a2a is True
    assert cfg_out.fp8_ulysses_a2a_mode == "out"

    cfg_off = build_quant_config(
        {"method": "fp8", "fp8_ulysses_a2a": True, "fp8_ulysses_a2a_mode": "off"}
    )
    assert isinstance(cfg_off, TpuOmniFp8Config)
    assert cfg_off.fp8_ulysses_a2a is False

    with pytest.raises(ValueError, match="fp8_ulysses_a2a_mode"):
        build_quant_config({"method": "fp8", "fp8_ulysses_a2a_mode": "invalid"})

    dummy = LinearBase(128, 128, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1)
    for skipped_prefix in (
        "blocks.0.attn.qkv_proj",
        "blocks.1.mlp.fc1",
        "blocks.49.attn.out_proj",
        "blocks.5.adaln_proj.linear",
        "condition_proj",
        "token_refiner.blocks.0.attn.qkv_proj",
        "final_layer.adaln_proj.linear",
        "text_encoder.model.layers.0.self_attn.qkv_proj",
    ):
        m = cfg.get_quant_method(dummy, skipped_prefix)
        assert isinstance(m, VllmUnquantizedLinearMethod), skipped_prefix

    for quant_prefix in (
        "blocks.2.attn.qkv_proj",
        "blocks.2.attn.out_proj",
        "blocks.25.mlp.fc1",
        "blocks.46.mlp.fc2",
    ):
        m = cfg.get_quant_method(dummy, quant_prefix)
        assert isinstance(m, VllmFp8LinearMethodTPU), quant_prefix


def test_tpu_block_sparse_step_gate_and_skip_layers(monkeypatch):
    from vllm_omni.diffusion import forward_context as fc
    from vllm_omni.diffusion.data import AttentionSpec
    from vllm_omni.diffusion.forward_context import (
        ForwardContext,
        override_forward_context,
    )

    from vllm_torchtpu.omni import patches
    from vllm_torchtpu.omni.attention import (
        TpuBlockSparseAttentionBackend,
        TpuBlockSparseAttentionImpl,
    )
    from vllm_torchtpu.omni.platform import OmniTpuPlatform

    monkeypatch.setattr(patches, "apply_omni_model_specific_patches", lambda: None)
    patches._patch_block_sparse_attention_registry()
    for name in ("RAINFUSION_ATTN", "FASTVIDEO_VSA", "TPU_BLOCK_SPARSE"):
        assert (
            OmniTpuPlatform.get_diffusion_attn_backend_cls(name, 128)
            == "vllm_torchtpu.omni.attention.TpuBlockSparseAttentionBackend"
        )
    assert TpuBlockSparseAttentionBackend.get_name() == "TPU_BLOCK_SPARSE"

    spec = AttentionSpec(
        backend="FASTVIDEO_VSA",
        block_sparse={"sparsity": 0.75, "start_step": 10, "skip_layers": "0-1"},
    )
    bkw = spec.backend_kwargs()
    assert bkw is not None
    # block_size above 2048 cannot fit the kernel's score tiles in VMEM.
    with pytest.raises(ValueError, match="<= 2048"):
        TpuBlockSparseAttentionImpl(
            7,
            128,
            128**-0.5,
            prefix="blocks.2.attn",
            backend_kwargs={**bkw, "block_size": 4096},
            role="self",
        )

    imp_skip = TpuBlockSparseAttentionImpl(
        7, 128, 128**-0.5, prefix="blocks.0.attn", backend_kwargs=bkw, role="self"
    )
    imp_refiner = TpuBlockSparseAttentionImpl(
        7,
        128,
        128**-0.5,
        prefix="token_refiner.blocks.0.attn",
        backend_kwargs=bkw,
        role="minimax_h3.token_refiner",
    )
    imp_active = TpuBlockSparseAttentionImpl(
        7, 128, 128**-0.5, prefix="blocks.2.attn", backend_kwargs=bkw, role="self"
    )
    assert not imp_skip._sparse_step_active
    assert not imp_refiner._sparse_step_active
    assert not imp_active._sparse_step_active  # start_step=10 -> starts False

    with override_forward_context(ForwardContext()):
        fc.set_forward_context_denoise_total_steps(50)
        fc.set_forward_context_denoise_step_idx(9)
        assert not imp_active._sparse_step_active
        fc.set_forward_context_denoise_step_idx(10)
        assert imp_active._sparse_step_active
        assert not imp_skip._sparse_step_active
        assert not imp_refiner._sparse_step_active
        fc.set_forward_context_denoise_step_idx(None)
        assert not imp_active._sparse_step_active

    # Also verify step-gate updates work when ForwardContext is NOT active
    # (matching MiniMaxH3Pipeline's minimax_h3_publish_denoise_progress) AND
    # that TorchDynamo guards on _sparse_step_active across dense->sparse transition.
    fc.set_forward_context_denoise_total_steps(50)
    fc.set_forward_context_denoise_step_idx(9)
    assert not imp_active._sparse_step_active
    fc.set_forward_context_denoise_step_idx(10)
    assert imp_active._sparse_step_active

    calls: list[str] = []
    imp_dyn = TpuBlockSparseAttentionImpl(
        2,
        128,
        128**-0.5,
        prefix="blocks.5.attn",
        backend_kwargs={**bkw, "block_size": 128},
        role="self",
    )
    imp_dyn._op = lambda q, k, v, sc: (calls.append("dense"), q)[1]
    imp_dyn._sparse_op = lambda q, k, v, *a: (calls.append("sparse"), q * 2)[1]

    class Wrap(nn.Module):
        def __init__(self, impl):
            super().__init__()
            self.impl = impl

        def forward(self, q):
            return self.impl.forward(q, q, q, None)

    c_wrap = torch.compile(Wrap(imp_dyn), backend="eager", dynamic=False)
    q_in = torch.ones(1, 512, 2, 128, dtype=torch.bfloat16)
    fc.set_forward_context_denoise_step_idx(2)
    out_d = c_wrap(q_in)
    fc.set_forward_context_denoise_step_idx(12)
    out_s = c_wrap(q_in)
    fc.set_forward_context_denoise_step_idx(None)
    assert calls == ["dense", "sparse"]
    assert float(out_d[0, 0, 0, 0]) == 1.0
    assert float(out_s[0, 0, 0, 0]) == 2.0


def test_minimax_h3_tpu_helpers_and_lora_compile_ordering(monkeypatch):
    from vllm_omni.diffusion.worker import diffusion_model_runner as dmr

    from vllm_torchtpu.omni import patches
    from vllm_torchtpu.omni.minimax_h3 import (
        disable_tpu_adaln_cache,
        tpu_rf_v_to_x0_nosync,
        tpu_solver_step_nosync,
        wrap_condition_proj_cache,
    )

    # 1. disable_tpu_adaln_cache clears adaln_cache across transformer and submodules
    cache_obj = SimpleNamespace(sidecar=None)
    b0 = SimpleNamespace(_adaln_cache=cache_obj)
    tr = SimpleNamespace(
        adaln_cache=cache_obj,
        _adaln_offload=False,
        modules=lambda: [b0],
    )
    disable_tpu_adaln_cache(tr)
    assert tr.adaln_cache is None
    assert b0._adaln_cache is None

    # 2. wrap_condition_proj_cache caches across steps and invalidates on new req
    proj_calls = 0

    class FakeTPUTensor(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return SimpleNamespace(type="tpu")

    class FakeCondProj:
        def forward(self, x):
            nonlocal proj_calls
            proj_calls += 1
            return x * 2.0

    class FakeDiT:
        def __init__(self):
            self.condition_proj = FakeCondProj()
            self._tpu_active_denoise_req_id = "req-1"

    tr_cond = FakeDiT()
    wrap_condition_proj_cache(tr_cond)
    cond1 = torch.ones(1, 8, 16).as_subclass(FakeTPUTensor)
    out1 = tr_cond.condition_proj.forward(cond1)
    out1_repeat = tr_cond.condition_proj.forward(cond1)
    tr_cond._tpu_active_denoise_req_id = "req-2"
    out2 = tr_cond.condition_proj.forward(cond1)
    assert proj_calls == 2
    torch.testing.assert_close(out1, out1_repeat)
    torch.testing.assert_close(out1, out2)

    # 3. tpu_rf_v_to_x0_nosync & tpu_solver_step_nosync match exact scalar equations
    xt = torch.tensor([[2.0, 4.0]], dtype=torch.bfloat16)
    v = torch.tensor([[1.0, -1.0]], dtype=torch.bfloat16)
    x0 = tpu_rf_v_to_x0_nosync(xt, v, 0.25)
    # xt + (1 - 0.25) * v = [2 + 0.75, 4 - 0.75] = [2.75, 3.25]
    torch.testing.assert_close(
        x0, torch.tensor([[2.75, 3.25]], dtype=torch.bfloat16), rtol=1e-3, atol=1e-3
    )
    solver = SimpleNamespace(
        name="euler",
        step_index=0,
        coeffs=[None],
        sigmas=[0.75, 0.50],
        old_denoised=None,
    )
    x_next = tpu_solver_step_nosync(solver, xt, x0, 0)
    # sigma_ratio = 0.50 / 0.75 = 2/3
    want_next = torch.tensor(
        [
            [
                2.0 * (2.0 / 3.0) + 2.75 * (1.0 / 3.0),
                4.0 * (2.0 / 3.0) + 3.25 * (1.0 / 3.0),
            ]
        ],
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(x_next, want_next, rtol=1e-2, atol=1e-2)
    assert solver.step_index == 1

    # 4. _tpu_load_model calls initialize_lora before _compile_transformer
    order: list[str] = []
    monkeypatch.setattr(
        dmr.DiffusionModelRunner,
        "load_model",
        lambda self, *a, **kw: order.append("orig_load"),
    )
    patches._patch_diffusion_tpu_compile()
    patched_load = dmr.DiffusionModelRunner.load_model
    patched_compile = dmr.DiffusionModelRunner._compile_transformer
    # Re-installing the patch (e.g. from set_device) must be a no-op and must
    # not double-wrap load_model.
    patches._patch_diffusion_tpu_compile()
    assert dmr.DiffusionModelRunner.load_model is patched_load
    assert dmr.DiffusionModelRunner._compile_transformer is patched_compile

    class DummyDiT(nn.Module):
        _repeated_blocks = ["DummyBlock"]

    class CompileValidatedPipeline:
        _dit_modules = ("transformer",)

        def __init__(self):
            self.transformer = DummyDiT()

    setattr(CompileValidatedPipeline, patches.TPU_COMPILE_VALIDATED_ATTR, True)

    runner = SimpleNamespace(
        device=SimpleNamespace(type="tpu"),
        pipeline=CompileValidatedPipeline(),
        od_config=SimpleNamespace(
            enforce_eager=False,
            lora_path="/tmp/fake_lora.safetensors",
            diffusion_compile_dynamic=False,
            diffusion_compile_granularity="regional",
        ),
        _compile_transformer=lambda attr: order.append(f"compile:{attr}"),
    )
    dmr.DiffusionModelRunner.load_model(
        runner,
        load_format="default",
        custom_pipeline_name=None,
        initialize_lora=lambda: order.append("init_lora"),
    )
    assert order == ["orig_load", "init_lora", "compile:transformer"]


def test_extract_prefix_tokens_ref2va_text_cap(monkeypatch):
    from dataclasses import dataclass

    from vllm_torchtpu.omni import minimax_h3 as mh3
    from vllm_torchtpu.omni.minimax_h3 import _extract_prefix_tokens

    layout_fl2va = SimpleNamespace(
        video_spans=(SimpleNamespace(role="target", start=4602),),
        _tpu_text_len=1528,
    )
    assert _extract_prefix_tokens(layout_fl2va, valid_kv_length=105984) == 4602

    @dataclass(frozen=True, slots=True)
    class _FrozenLayout:
        video_spans: tuple[Any, ...]

    monkeypatch.setattr(mh3, "_LAST_BRANCH_TEXT_LEN", 43306)
    layout_ref2va = _FrozenLayout(
        video_spans=(
            SimpleNamespace(role="reference", start=44458),
            SimpleNamespace(role="target", start=177130),
        ),
    )
    assert _extract_prefix_tokens(layout_ref2va, valid_kv_length=314218) == 43306

    # Explicit _tpu_text_len=0 must NOT fall back to stale _LAST_BRANCH_TEXT_LEN.
    layout_zero_text = SimpleNamespace(
        video_spans=(SimpleNamespace(role="target", start=177130),),
        _tpu_text_len=0,
    )
    assert _extract_prefix_tokens(layout_zero_text, valid_kv_length=314218) == 177130


def test_minimax_h3_lora_is_fused_keeps_upstream_regenerate_check():
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3p

    from vllm_torchtpu.omni.minimax_h3 import install_minimax_h3_tpu_execution_patches

    install_minimax_h3_tpu_execution_patches()

    def make(**attrs):
        pipe = object.__new__(h3p.MiniMaxH3Pipeline)
        pipe._fasth3 = None
        pipe._vdn = None
        pipe._regenerate = None
        pipe.od_config = None
        for name, value in attrs.items():
            setattr(pipe, name, value)
        return pipe

    assert make().lora_is_fused is False
    assert make(_regenerate=object()).lora_is_fused is True
    assert make(_fasth3=object()).lora_is_fused is True
    explicit = make()
    explicit.lora_is_fused = True
    assert explicit.lora_is_fused is True


def test_minimax_h3_pipeline_opts_into_tpu_compile():
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3p

    from vllm_torchtpu.omni import patches
    from vllm_torchtpu.omni.minimax_h3 import install_minimax_h3_tpu_execution_patches

    install_minimax_h3_tpu_execution_patches()
    assert getattr(h3p.MiniMaxH3Pipeline, patches.TPU_COMPILE_VALIDATED_ATTR) is True


def _simulate_round_robin_gather(num_tiles: int, sp_size: int) -> list[torch.Tensor]:
    from vllm_torchtpu.omni.minimax_h3 import _gather_round_robin_tiles

    # Every tile is a (2,) tensor filled with its global tile index.
    rank_tasks = [
        [torch.full((2,), float(i)) for i in range(rank, num_tiles, sp_size)]
        for rank in range(sp_size)
    ]
    max_tasks = -(-num_tiles // sp_size)
    payloads = []
    for rank in range(sp_size):
        tasks = rank_tasks[rank]
        padded = torch.zeros((max_tasks, 2))
        padded[: len(tasks)] = torch.stack(tasks)
        payloads.append(padded)

    def fake_all_gather(buffer, stacked):
        # Rank 0's view: its own payload must match what the helper sends.
        torch.testing.assert_close(stacked, payloads[0])
        buffer.copy_(torch.stack(payloads))

    return _gather_round_robin_tiles(
        rank_tasks[0], num_tiles, sp_size, 0, fake_all_gather
    )


@pytest.mark.parametrize(
    ("num_tiles", "sp_size"), [(8, 8), (10, 4), (9, 8), (3, 2), (5, 1)]
)
def test_gather_round_robin_tiles_restores_global_order(num_tiles, sp_size):
    results = _simulate_round_robin_gather(num_tiles, sp_size)
    assert len(results) == num_tiles
    for i, tile in enumerate(results):
        torch.testing.assert_close(tile, torch.full((2,), float(i)))


def test_gather_round_robin_tiles_rejects_bad_ownership():
    from vllm_torchtpu.omni.minimax_h3 import _gather_round_robin_tiles

    def never_called(buffer, stacked):
        raise AssertionError("all_gather must not run on invalid input")

    with pytest.raises(ValueError, match="empty tasks on sp rank 3"):
        _gather_round_robin_tiles([], 4, 8, 3, never_called)
    too_many = [torch.zeros(2) for _ in range(3)]
    with pytest.raises(ValueError, match="allows at most 2"):
        _gather_round_robin_tiles(too_many, 4, 2, 0, never_called)


class _FakeTile:
    """Records the host->device copy chain used by _run_tile_tasks_on_tpu."""

    def __init__(self, value, log):
        self.value = value
        self.log = log

    def cpu(self):
        self.log.append(("cpu", self.value))
        return self

    def contiguous(self):
        return self

    def to(self, device):
        self.log.append(("to", self.value, device.type))
        return self


def _fake_model(device_type):
    return SimpleNamespace(
        parameters=lambda: iter(
            [SimpleNamespace(device=SimpleNamespace(type=device_type))]
        )
    )


def test_run_tile_tasks_on_tpu_paths():
    from vllm_torchtpu.omni.minimax_h3 import _run_tile_tasks_on_tpu

    log: list = []
    orig_calls: list = []

    def orig(tiles, tile_indices, forward_fn, stack_tiling, cls_agg):
        orig_calls.append((tiles, list(tile_indices), stack_tiling))
        return ["orig"]

    def sync():
        log.append("sync")

    def forward_fn(tile):
        log.append(("fwd", tile.value))
        return tile.value * 10

    tiles = [_FakeTile(v, log) for v in range(4)]

    # Non-TPU parameters delegate to the original implementation untouched.
    out = _run_tile_tasks_on_tpu(
        _fake_model("cpu"), orig, None, sync, tiles, [0, 1], forward_fn, False
    )
    assert out == ["orig"] and orig_calls[-1][0] is tiles and log == []

    # Per-tile path: copy each owned tile to TPU, sync around its forward, and
    # collect the CLS aggregator once per tile.
    collected: list = []
    cls_agg = SimpleNamespace(collect=lambda: collected.append(1))
    out = _run_tile_tasks_on_tpu(
        _fake_model("tpu"), orig, None, sync, tiles, [1, 3], forward_fn, False, cls_agg
    )
    assert out == [10, 30]
    assert collected == [1, 1]
    assert log == [
        ("cpu", 1),
        ("to", 1, "tpu"),
        "sync",
        ("fwd", 1),
        "sync",
        ("cpu", 3),
        ("to", 3, "tpu"),
        "sync",
        ("fwd", 3),
        "sync",
    ]

    # Stacked path: copy every tile to TPU, then run the original once.
    log.clear()
    out = _run_tile_tasks_on_tpu(
        _fake_model("tpu"), orig, None, sync, tiles, [0, 2], forward_fn, True
    )
    assert out == ["orig"]
    assert [t.value for t in orig_calls[-1][0]] == [0, 1, 2, 3]
    assert log.count("sync") == 2

    # Parameter-less models use the VAE device target.
    empty_model = SimpleNamespace(parameters=lambda: iter([]))
    out = _run_tile_tasks_on_tpu(
        empty_model,
        orig,
        SimpleNamespace(type="cpu"),
        sync,
        tiles,
        [0],
        forward_fn,
        False,
    )
    assert out == ["orig"]


def test_resolve_tpu_turbo_fusion_guards(monkeypatch, tmp_path):
    from vllm_omni.diffusion.models.minimax_h3 import lora as h3_lora

    from vllm_torchtpu.omni.minimax_h3 import _resolve_tpu_turbo_fusion

    def cfg(**kw):
        base = dict(lora_backend="distill", lora_path=str(tmp_path), lora_scale=1.0)
        base.update(kw)
        return SimpleNamespace(**base)

    pipe = SimpleNamespace(partition="fl2va", transformer=object())

    # Non-distill backends and ambiguous / missing paths opt out.
    assert _resolve_tpu_turbo_fusion(cfg(lora_backend="peft"), pipe) is None
    assert _resolve_tpu_turbo_fusion(cfg(lora_backend=None), pipe) is None
    assert _resolve_tpu_turbo_fusion(cfg(lora_path=["a", "b"]), pipe) is None
    assert _resolve_tpu_turbo_fusion(cfg(lora_path=""), pipe) is None

    # No Turbo artifact, or an unparsable name, opts out.
    monkeypatch.setattr(h3_lora, "_select_turbo_file", lambda path: None)
    assert _resolve_tpu_turbo_fusion(cfg(), pipe) is None
    fake_file = tmp_path / "turbo.safetensors"
    monkeypatch.setattr(h3_lora, "_select_turbo_file", lambda path: fake_file)
    monkeypatch.setattr(h3_lora, "parse_turbo_filename", lambda name: None)
    assert _resolve_tpu_turbo_fusion(cfg(), pipe) is None

    def spec(task_family):
        return SimpleNamespace(
            task_family=task_family, filename=fake_file.name, rank=8, alpha=8.0
        )

    # Partition / artifact mismatches fail loudly before any weights are read.
    monkeypatch.setattr(h3_lora, "parse_turbo_filename", lambda name: spec("ref2v"))
    with pytest.raises(ValueError, match="no Ref2VA transformer"):
        _resolve_tpu_turbo_fusion(cfg(), pipe)
    monkeypatch.setattr(h3_lora, "parse_turbo_filename", lambda name: spec("fl2v"))
    with pytest.raises(ValueError, match="loads only Ref2VA"):
        _resolve_tpu_turbo_fusion(
            cfg(), SimpleNamespace(partition="ref2va", transformer=object())
        )

    # A matching artifact with no loaded target DiT opts out.
    assert (
        _resolve_tpu_turbo_fusion(
            cfg(), SimpleNamespace(partition="fl2va", transformer=None)
        )
        is None
    )


def test_tpu_load_model_tags_fp8_ulysses_a2a_per_block(monkeypatch):
    from vllm_omni.diffusion.worker import diffusion_model_runner as dmr

    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
    from vllm_torchtpu.omni import patches
    from vllm_torchtpu.omni.quantization import TpuOmniFp8Config

    monkeypatch.setattr(
        dmr.DiffusionModelRunner, "load_model", lambda self, *a, **kw: None
    )
    patches._patch_diffusion_tpu_compile()

    cfg = TpuOmniFp8Config(fp8_ulysses_a2a=True, fp8_ulysses_a2a_mode="out")
    fp8_method = object.__new__(VllmFp8LinearMethodTPU)
    fp8_method.quant_config = cfg

    class FakeLinear(nn.Module):
        def __init__(self, qm=None):
            super().__init__()
            self.quant_method = qm

    class FakeBlock(nn.Module):
        def __init__(self, quantized: bool):
            super().__init__()
            self.attention = SimpleNamespace(parallel_strategy=SimpleNamespace())
            self.proj = FakeLinear(fp8_method if quantized else None)

    class FakeDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(
                [FakeBlock(False), FakeBlock(True), FakeBlock(False)]
            )

    dit = FakeDiT()
    runner = SimpleNamespace(
        device=SimpleNamespace(type="tpu"),
        pipeline=SimpleNamespace(_dit_modules=("transformer",), transformer=dit),
        od_config=SimpleNamespace(enforce_eager=True),
    )
    dmr.DiffusionModelRunner.load_model(runner)

    assert dit.blocks[0].attention.parallel_strategy._tpu_fp8_a2a is False
    assert dit.blocks[1].attention.parallel_strategy._tpu_fp8_a2a is True
    assert dit.blocks[1].attention.parallel_strategy._tpu_fp8_a2a_mode == "out"
    assert dit.blocks[2].attention.parallel_strategy._tpu_fp8_a2a is False


@pytest.mark.tpu_test
def test_diffusion_adaln_pallas_tpu_hardware_parity():
    from vllm_torchtpu.omni.adaln import (
        MIN_PALLAS_ADALN_TOKENS,
        register_adaln_pallas_ops,
        tpu_indexed_gate,
        tpu_indexed_gate_rms_norm_scale_shift,
        tpu_indexed_scale_shift_,
        tpu_rms_norm_indexed_scale_shift,
    )

    register_adaln_pallas_ops()
    dev = torch.device("tpu")
    eps = 1e-6
    s, r, d = MIN_PALLAS_ADALN_TOKENS, 4, 256
    torch.manual_seed(0)
    x_cpu = torch.randn(s, d, dtype=torch.bfloat16)
    br_cpu = torch.randn(s, d, dtype=torch.bfloat16)
    w_cpu = torch.randn(d, dtype=torch.bfloat16)
    shift_cpu = torch.randn(r, d, dtype=torch.bfloat16)
    scale_cpu = torch.randn(r, d, dtype=torch.bfloat16)
    gate_cpu = torch.randn(r, d, dtype=torch.bfloat16)
    idx_cpu = torch.randint(0, r, (s,), dtype=torch.int32)

    x_tpu = x_cpu.to(dev)
    br_tpu = br_cpu.to(dev)
    w_tpu = w_cpu.to(dev)
    shift_tpu = shift_cpu.to(dev)
    scale_tpu = scale_cpu.to(dev)
    gate_tpu = gate_cpu.to(dev)
    idx_tpu = idx_cpu.to(dev)

    got_rms = tpu_rms_norm_indexed_scale_shift(
        x_tpu, w_tpu, shift_tpu, scale_tpu, idx_tpu, eps
    )
    got_res, got_mod = tpu_indexed_gate_rms_norm_scale_shift(
        x_tpu, gate_tpu, br_tpu, w_tpu, shift_tpu, scale_tpu, idx_tpu, eps
    )
    got_gate = tpu_indexed_gate(x_tpu, gate_tpu, br_tpu, idx_tpu)
    got_ss = tpu_indexed_scale_shift_(x_tpu.clone(), shift_tpu, scale_tpu, idx_tpu)
    torch.accelerator.synchronize()

    idx_l = idx_cpu.long()
    norm_ref = (
        x_cpu.float()
        * torch.rsqrt(x_cpu.float().pow(2).mean(-1, keepdim=True) + eps)
        * w_cpu.float()
    )
    want_rms = (
        norm_ref * (1.0 + scale_cpu[idx_l].float()) + shift_cpu[idx_l].float()
    ).to(torch.bfloat16)
    want_res = (x_cpu.float() + gate_cpu[idx_l].float() * br_cpu.float()).to(
        torch.bfloat16
    )
    upd = want_res.float()
    want_mod = (
        upd
        * torch.rsqrt(upd.pow(2).mean(-1, keepdim=True) + eps)
        * w_cpu.float()
        * (1.0 + scale_cpu[idx_l].float())
        + shift_cpu[idx_l].float()
    ).to(torch.bfloat16)
    want_ss = (
        x_cpu.float() * (1.0 + scale_cpu[idx_l].float()) + shift_cpu[idx_l].float()
    ).to(torch.bfloat16)

    # Over 4.2M normal-product elements (S=16,384, D=256), tail magnitudes reach
    # ~16 where 1 BF16 ULP is 0.125; keep global rel_l2 tight at 5e-3.
    assert_parity(
        got_rms, want_rms, name="tpu_adaln_rms", max_rel_l2=5e-3, max_abs=1.5e-1
    )
    assert_parity(
        got_res, want_res, name="tpu_adaln_res", max_rel_l2=5e-3, max_abs=1.5e-1
    )
    assert_parity(
        got_mod, want_mod, name="tpu_adaln_mod", max_rel_l2=5e-3, max_abs=1.5e-1
    )
    assert_parity(
        got_gate, want_res, name="tpu_adaln_gate", max_rel_l2=5e-3, max_abs=1.5e-1
    )
    assert_parity(got_ss, want_ss, name="tpu_adaln_ss", max_rel_l2=5e-3, max_abs=1.5e-1)


@pytest.mark.tpu_test
def test_minimax_qk_norm_rope_pallas_tpu_hardware_parity():
    from vllm_omni.diffusion.layers.fused_qk_norm_rope import _eager_qk_norm_rope

    from vllm_torchtpu.omni.rope import (
        minimax_fused_qk_norm_rope,
        register_minimax_qk_norm_rope_op,
    )

    register_minimax_qk_norm_rope_op()
    dev = torch.device("tpu")
    eps = 1e-6
    t, h = 128, 7
    torch.manual_seed(42)
    q_cpu = torch.randn(t, h, 128, dtype=torch.bfloat16)
    k_cpu = torch.randn(t, h, 128, dtype=torch.bfloat16)
    qw_cpu = torch.randn(128, dtype=torch.bfloat16)
    kw_cpu = torch.randn(128, dtype=torch.bfloat16)
    angles = torch.randn(t, 48, dtype=torch.float32)
    rope_cpu = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).to(
        torch.bfloat16
    )

    want_q, want_k = _eager_qk_norm_rope(
        q_cpu, k_cpu, qw_cpu, kw_cpu, rope_cpu, eps, 128, 96, interleaved=False
    )
    got_q, got_k = minimax_fused_qk_norm_rope(
        q_cpu.to(dev),
        k_cpu.to(dev),
        qw_cpu.to(dev),
        kw_cpu.to(dev),
        rope_cpu.to(dev),
        eps=eps,
        rotary_dim=96,
    )
    torch.accelerator.synchronize()

    assert_parity(
        got_q, want_q, name="tpu_qknorm_rope_q", max_rel_l2=5e-3, max_abs=6.5e-2
    )
    assert_parity(
        got_k, want_k, name="tpu_qknorm_rope_k", max_rel_l2=5e-3, max_abs=6.5e-2
    )


@pytest.mark.tpu_test
def test_block_sparse_attention_pallas_tpu_hardware_parity():
    from vllm_torchtpu.omni.attention import (
        TpuBlockSparseAttentionImpl,
        _block_sparse_attention_op,
    )

    dev = torch.device("tpu")
    bsz, seq_len, heads, dim = 1, 512, 2, 128
    valid_len = 480
    prefix_tokens = 140
    block = 128
    scale = dim**-0.5

    torch.manual_seed(7)
    q_cpu = (torch.randn(bsz, seq_len, heads, dim) * 0.5).to(torch.bfloat16)
    k_cpu = (torch.randn(bsz, seq_len, heads, dim) * 0.5).to(torch.bfloat16)
    v_cpu = (torch.randn(bsz, seq_len, heads, dim) * 0.5).to(torch.bfloat16)

    qf = q_cpu.float().permute(0, 2, 1, 3)
    kf = k_cpu.float().permute(0, 2, 1, 3)
    vf = v_cpu.float().permute(0, 2, 1, 3)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    valid_k = torch.arange(seq_len) < valid_len
    scores = scores.masked_fill(~valid_k[None, None, None, :], -1e30)
    ref_out = (
        torch.matmul(torch.softmax(scores, dim=-1), vf)
        .permute(0, 2, 1, 3)
        .to(torch.bfloat16)
    )

    q_tpu, k_tpu, v_tpu = q_cpu.to(dev), k_cpu.to(dev), v_cpu.to(dev)
    op = _block_sparse_attention_op()
    got_dense = op(
        q_tpu, k_tpu, v_tpu, scale, valid_len, prefix_tokens, block, 1.0, 1.0, 4
    )

    impl = TpuBlockSparseAttentionImpl(
        num_heads=heads,
        head_size=dim,
        softmax_scale=scale,
        prefix="blocks.2.attn",
        backend_kwargs={
            "sparsity": 0.5,
            "start_step": 0,
            "block_size": block,
            "sink_stride": 4,
        },
        role="self",
    )
    meta = SimpleNamespace(
        attn_mask=None,
        extra={"valid_kv_length": valid_len, "prefix_tokens": prefix_tokens},
    )
    got_sparse = impl.forward(q_tpu, k_tpu, v_tpu, attn_metadata=meta)
    torch.accelerator.synchronize()

    assert_parity(
        got_dense[:, :valid_len],
        ref_out[:, :valid_len],
        name="tpu_block_sparse_dense_parity",
        max_rel_l2=1e-2,
        max_abs=2e-2,
    )
    assert torch.isfinite(got_sparse.cpu().float()).all()
    assert_parity(
        got_sparse[:, :256],
        ref_out[:, :256],
        name="tpu_block_sparse_prefix_parity",
        max_rel_l2=1e-2,
        max_abs=2e-2,
    )


@pytest.mark.tpu_test
def test_block_sparse_m0_online_fallback_tpu_hardware():
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    _, run, ref, safe, _ = _m0_outlier_case(jnp, interpret=False)
    assert safe.tolist() == [1, 0]
    np.testing.assert_allclose(run(), ref, atol=1e-2, rtol=0)


@pytest.mark.tpu_test
@pytest.mark.parametrize("prefix_tokens", [0, 300])
def test_block_sparse_m0_online_sparse_padded_tail_tpu_hardware(prefix_tokens):
    pytest.importorskip("jax")
    _check_sparse_padded(*_m0_sparse_padded_case(prefix_tokens, interpret=False))


@pytest.mark.tpu_test
def test_block_sparse_m0_gate_anchor_term_tpu_hardware():
    pytest.importorskip("jax")
    out, ref, safe = _m0_anchor_case(interpret=False)
    assert safe.tolist() == [0]
    np.testing.assert_allclose(out, ref, atol=2e-2, rtol=0)
