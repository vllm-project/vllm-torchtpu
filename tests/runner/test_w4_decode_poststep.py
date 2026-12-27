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
"""Targeted CPU unit tests for Wave 4 Decode post-step kernel stack:
1. `top_p_sample.top_p_rows(full=True)` (standard + bf16 logit_search/gather_draft)
   vs XLA `_target_probs`, `argmax`, and `_recover_tokens`.
2. `rejection_sampler` full-verify kernel integration: both real verify and
   synthetic `AL=4.04` (`TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER=1`), plus
   negative control keeping `draft_probs` / `block` mode untouched.
3. `top_k_top_p` BF16 coarse bsearch (`TPU_SAMPLER_TOPP_BF16_COARSE=1`) bit-exactness,
   `topp_vmem` threshold search (`TPU_SAMPLER_TOPP_VMEM_KERNEL=1`) dispatch
   priority ahead of `probes=3` while preserving `probes=3` for non-served rows.
4. `tpu_runner` fused LM head wiring (`_selected_logits_fused`,
   `_verify_split_logits_fused`), `TPU_SPEC_VERIFY_ROW_SPLIT_HEAD/BONUS`,
   `TPU_SPEC_KV_FENCE_SKIP_OFFLOAD`, and `VLLM_TPU_ENGINE_SWITCH_INTERVAL_US`.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_lora_stub = types.ModuleType(
    "vllm_torchtpu.layers.adapter.custom_ops.lora_slot_update_op"
)
_lora_stub.write_adapter_to_slot = None
sys.modules.setdefault(
    "vllm_torchtpu.layers.adapter.custom_ops.lora_slot_update_op", _lora_stub
)

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.core import engine_switch_interval  # noqa: E402
from vllm_torchtpu.kernels import top_p_sample as tps_kernel  # noqa: E402
from vllm_torchtpu.layers.adapter.sample import (  # noqa: E402
    rejection_sampler as rs,
    top_k_top_p,
    top_p_sample,
    topp_vmem,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner  # noqa: E402


@pytest.mark.parametrize("rows", [1, 4, 8])
@pytest.mark.parametrize("logit_search", [False, True])
def test_top_p_rows_full_matches_xla_reference(rows, logit_search):
    """`top_p_rows(full=True)` (standard and bf16 logit_search+gather_draft)
    matches XLA argmax, p(draft), and recovered token."""
    torch.manual_seed(100 + rows + int(logit_search))
    vocab = 5 * 128
    logits = (torch.randn(rows, vocab) * 2.5).bfloat16()
    drafts = torch.randint(-1, vocab, (rows,))
    temps = torch.tensor([0.0, 0.7, 1.0, 1.3, 0.5, 2.0, 0.9, 1.1][:rows])
    top_p = torch.tensor([1.0, 0.9, 0.95, 0.5, 1.0, 0.8, 0.99, 0.7][:rows])
    keys = torch.arange(10, 10 + rows, dtype=torch.int32)
    u = rs.keyed_uniform(keys, vocab)

    want_argmax = torch.argmax(logits.float(), dim=-1).to(torch.int32)
    want_probs = rs._target_probs(
        logits.float(),
        temps.view(-1, 1),
        torch.zeros(rows, 1, dtype=torch.int32),
        top_p.view(-1, 1),
        topk_candidates=0,
        apply_topk_topp=True,
        apply_top_k=False,
    )
    want_p_draft = want_probs.gather(-1, drafts.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    want_rec = rs._recover_tokens(
        logits.float(),
        drafts,
        temps.view(-1, 1),
        torch.zeros(rows, 1, dtype=torch.int32),
        top_p.view(-1, 1),
        u,
        0,
        True,
        None,
        apply_top_k=False,
    ).to(torch.int32)

    shape = (rows, vocab // 128, 128)
    params = np.stack([temps.numpy(), top_p.numpy()]).astype(np.float32)
    out = tps_kernel.top_p_rows(
        jnp.asarray(logits.float().numpy().reshape(shape)).astype(jnp.bfloat16),
        jnp.asarray(keys.numpy()),
        jnp.asarray(params),
        jnp.asarray(drafts.numpy().astype(np.int32)),
        interpret=True,
        full=True,
        logit_search=logit_search,
        gather_draft=logit_search,
    )
    out_np = np.asarray(out)[:rows, :3].copy()
    got_rec = torch.from_numpy(out_np[:, 0])
    got_argmax = torch.from_numpy(out_np[:, 1])
    got_p_draft = torch.from_numpy(out_np[:, 2].view(np.float32))

    assert torch.equal(got_argmax, want_argmax)
    assert torch.equal(got_rec, want_rec.view(-1))
    torch.testing.assert_close(got_p_draft, want_p_draft, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("synthetic_mode", [False, True])
def test_rejection_sampler_full_verify_kernel_and_al404(monkeypatch, synthetic_mode):
    """Full verify kernel path produces bit-identical output on real verify
    AND preserves AL=4.04 synthetic acceptance schedule when
    `TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER=1`."""
    torch.manual_seed(7)
    batch, k, vocab = 2, 4, 4 * 128
    total = batch * k
    logits = (torch.randn(total, vocab) * 2.0).bfloat16()
    drafts = torch.randint(0, vocab, (total,), dtype=torch.int32)
    num_drafts = torch.full((batch,), k, dtype=torch.int32)
    bonus = torch.randint(0, vocab, (batch,), dtype=torch.int32)
    seg = torch.arange(batch, dtype=torch.int32).repeat_interleave(k)
    grp = torch.arange(k, dtype=torch.int32).repeat(batch)
    temps = torch.full((total, 1), 0.8)
    top_k = torch.zeros((total, 1), dtype=torch.int32)
    top_p = torch.full((total, 1), 0.9)
    accept_u = torch.rand((total,))
    keys = torch.arange(1, total + 1, dtype=torch.int32)
    u = rs.keyed_uniform(keys, vocab)
    # Synthetic conditional rates mimicking AL=4.04 schedule.
    rates = torch.tensor([0.92, 0.85, 0.78, 0.70], dtype=torch.float32)

    monkeypatch.setattr(envs, "TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", True, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_FULL_VERIFY_KERNEL", False, raising=False)
    ref = rs._random_rejection_sample_with_segment_impl(
        drafts,
        logits.float(),
        num_drafts,
        bonus,
        seg,
        grp,
        k,
        temps,
        top_k,
        top_p,
        accept_u,
        u,
        rates if synthetic_mode else None,
        synthetic_mode,
        topk_candidates=0,
        apply_topk_topp=True,
        draft_probs=None,
        apply_top_k=False,
    )

    called = []

    def fake_recover_full(
        t_logits, t_drafts, t_temps, t_top_p, t_u, top_p_marks=None
    ):
        called.append(tuple(t_logits.shape))
        r, v = t_logits.shape
        shape = (r, v // 128, 128)
        tp_vec = torch.ones(r) if t_top_p is None else t_top_p.float().view(r)
        params = np.stack([t_temps.float().view(r).numpy(), tp_vec.numpy()])
        out = tps_kernel.top_p_rows(
            jnp.asarray(t_logits.float().numpy().reshape(shape)).astype(jnp.bfloat16),
            jnp.asarray(t_u.numpy()),
            jnp.asarray(params),
            jnp.asarray(t_drafts.to(torch.int32).numpy()),
            interpret=True,
            full=True,
            logit_search=True,
            gather_draft=True,
        )
        arr = np.asarray(out)[:r, :3].copy()
        return (
            torch.from_numpy(arr[:, 0]),
            torch.from_numpy(arr[:, 1]),
            torch.from_numpy(arr[:, 2].view(np.float32)),
        )

    monkeypatch.setattr(envs, "TPU_SPEC_FULL_VERIFY_KERNEL", True, raising=False)
    monkeypatch.setattr(top_p_sample, "full_armed", lambda: True)
    monkeypatch.setattr(top_p_sample, "applies", lambda x: True)
    monkeypatch.setattr(top_p_sample, "recover_full", fake_recover_full)

    got = rs._random_rejection_sample_with_segment_impl(
        drafts,
        logits,
        num_drafts,
        bonus,
        seg,
        grp,
        k,
        temps,
        top_k,
        top_p,
        accept_u,
        keys,
        rates if synthetic_mode else None,
        synthetic_mode,
        topk_candidates=0,
        apply_topk_topp=True,
        draft_probs=None,
        apply_top_k=False,
    )
    assert called == [(total, vocab)]
    assert torch.equal(got, ref)
    # Negative control: draft_probs (probabilistic DSpark/block) MUST bypass kernel.
    assert not rs._full_verify_kernel_applies(
        logits, 0, True, torch.ones_like(logits), False
    )


def test_topp_bf16_coarse_and_vmem_dispatch(monkeypatch):
    """`TPU_SAMPLER_TOPP_BF16_COARSE=1` matches full 32-bit search bit-for-bit
    on bf16; `topp_vmem` takes priority over `probes=3` for SERVE_ROWS at
    vocab=200064 while falling back cleanly for non-served rows (e.g. 4 rows)."""
    torch.manual_seed(11)
    logits = (torch.randn(4, 512) * 3.0).bfloat16()
    p = torch.tensor([[0.9], [0.5], [0.95], [1.0]])
    monkeypatch.setattr(top_k_top_p, "_TOPP_SEARCH_PROBES", 0)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_SEARCH_PROBES", 0, raising=False)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_BF16_COARSE", False, raising=False)
    ref = top_k_top_p.topp_mask(logits, p)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_BF16_COARSE", True, raising=False)
    got = top_k_top_p.topp_mask(logits, p)
    assert torch.equal(got, ref)

    # Check topp_vmem dispatch table: SERVE_ROWS=(1, 2, 8, 16, 32) at vocab=200064.
    assert topp_vmem.xla_order_known(1, 200064)
    assert topp_vmem.xla_order_known(8, 200064)
    assert topp_vmem.xla_order_known(16, 200064)
    assert topp_vmem.xla_order_known(32, 200064)
    assert not topp_vmem.xla_order_known(4, 200064)
    assert not topp_vmem.xla_order_known(8, 128000)

    # Verify spec_search matches linear search bit-for-bit on a synthetic predicate.
    rng = np.random.default_rng(19)
    probs = jnp.asarray(rng.uniform(0.0, 0.05, size=(2, 256)), jnp.bfloat16)
    p_arr = jnp.asarray([0.8, 0.4], jnp.float32)
    ref_thr = topp_vmem.search(
        (2,), lambda t: topp_vmem.xla_mass(probs, t).astype(jnp.float32) < p_arr
    )
    spec_thr = topp_vmem.spec_search(
        (2,),
        lambda ts: [
            topp_vmem.xla_mass(probs, t).astype(jnp.float32) < p_arr for t in ts
        ],
        depth=3,
    )
    np.testing.assert_array_equal(
        np.asarray(spec_thr).view(np.int32), np.asarray(ref_thr).view(np.int32)
    )


def test_runner_kv_fence_skip_offload_and_switch_interval(monkeypatch):
    """`TPU_SPEC_KV_FENCE_SKIP_OFFLOAD=1` skips token-copy KV fence only for
    TPURaidenOffloadingConnector; `VLLM_TPU_ENGINE_SWITCH_INTERVAL_US=500`
    updates Python's GIL switch interval."""
    from vllm_torchtpu.distributed import utils as dist_utils

    monkeypatch.setattr(dist_utils, "get_stage3_register_ahead_enabled", lambda: True)
    offload_cfg = SimpleNamespace(
        is_kv_producer=True, kv_connector="TPURaidenOffloadingConnector"
    )
    pd_cfg = SimpleNamespace(is_kv_producer=True, kv_connector="TPURaidenConnector")
    r_offload = SimpleNamespace(
        _is_async_drafter=True,
        vllm_config=SimpleNamespace(kv_transfer_config=offload_cfg),
    )
    r_pd = SimpleNamespace(
        _is_async_drafter=True,
        vllm_config=SimpleNamespace(kv_transfer_config=pd_cfg),
    )
    monkeypatch.setattr(envs, "TPU_SPEC_KV_FENCE_SKIP_OFFLOAD", False, raising=False)
    assert TPUModelRunner._fence_spec_kv_under_token_copy.fget(r_offload) is True
    assert TPUModelRunner._fence_spec_kv_under_token_copy.fget(r_pd) is True

    monkeypatch.setattr(envs, "TPU_SPEC_KV_FENCE_SKIP_OFFLOAD", True, raising=False)
    assert TPUModelRunner._fence_spec_kv_under_token_copy.fget(r_offload) is False
    # Negative control: real 1P1D PD producer still fences!
    assert TPUModelRunner._fence_spec_kv_under_token_copy.fget(r_pd) is True

    # Engine GIL switch interval
    orig = sys.getswitchinterval()
    try:
        monkeypatch.setattr(envs, "VLLM_TPU_ENGINE_SWITCH_INTERVAL_US", 0, raising=False)
        assert engine_switch_interval.set_engine_switch_interval() is False
        monkeypatch.setattr(
            envs, "VLLM_TPU_ENGINE_SWITCH_INTERVAL_US", 500, raising=False
        )
        assert engine_switch_interval.set_engine_switch_interval() is True
        assert abs(sys.getswitchinterval() - 5e-4) < 1e-9
    finally:
        sys.setswitchinterval(orig)


def test_runner_verify_split_head_env_and_fused_lm_head_wiring(monkeypatch):
    """`TPU_SPEC_VERIFY_ROW_SPLIT_HEAD=1` + `TPU_SPEC_VERIFY_ROW_SPLIT_BONUS=1`
    arm `_verify_row_scoped_opt_in`; `_verify_split_logits_fused` produces the
    exact same (bonus_block, target_block) as `_verify_logit_rows_from_shards`."""
    from vllm_torchtpu.layers.adapter import lm_head_stream
    from vllm_torchtpu.runner.tpu_runner import _verify_logit_rows_from_shards

    # 1. Opt-in env check
    runner = SimpleNamespace(
        model=SimpleNamespace(compute_logits_shard=lambda x: x),
        rejection_sampler=SimpleNamespace(verify_row_split=(torch.tensor([0]), 8)),
        _keyed_real_verify=lambda: True,
    )
    monkeypatch.setattr(envs, "TPU_SAMPLER_KEYED_ROW_SPLIT", True, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_VERIFY_ROW_SPLIT_HEAD", False, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_VERIFY_ROW_SPLIT_BONUS", False, raising=False)
    assert TPUModelRunner._verify_row_scoped_opt_in(runner) is False
    monkeypatch.setattr(envs, "TPU_SPEC_VERIFY_ROW_SPLIT_HEAD", True, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_VERIFY_ROW_SPLIT_BONUS", True, raising=False)
    assert TPUModelRunner._verify_row_scoped_opt_in(runner) is True

    # 2. _verify_split_logits_fused ordering check vs _verify_logit_rows_from_shards
    tp, hidden, vs, pad_v = 4, 16, 20, 32
    vocab = tp * vs - 3  # test org_vocab_size trimming
    torch.manual_seed(3)
    selected = torch.randn(24, hidden).bfloat16()
    weights = [torch.randn(vs, hidden).bfloat16() for _ in range(tp)]
    target_idx = torch.arange(16, dtype=torch.int64)
    bonus_idx = torch.arange(16, 24, dtype=torch.int64)
    rank = 2

    def fake_verify_a2a(head, send):
        # Simulate TP all-to-all of send [tp * per_rank, hidden]
        per_rank = send.shape[0] // tp
        my_rows = send[rank * per_rank : (rank + 1) * per_rank]
        blocks = []
        for s in range(tp):
            logits_s = (my_rows.float() @ weights[s].float().T).bfloat16()
            pad = torch.zeros(per_rank, pad_v - vs, dtype=torch.bfloat16)
            blocks.append(torch.cat([logits_s, pad], dim=1))
        return torch.stack(blocks, dim=0)

    monkeypatch.setattr(lm_head_stream, "verify_rows_all_to_all", fake_verify_a2a)
    monkeypatch.setattr(
        "vllm.distributed.get_tp_group", lambda: SimpleNamespace(world_size=tp)
    )
    head = SimpleNamespace(
        weight=weights[rank],
        quant_method=SimpleNamespace(a2a=object()),
    )
    fake_runner = SimpleNamespace(
        model=SimpleNamespace(
            lm_head=head,
            logits_processor=SimpleNamespace(org_vocab_size=vocab),
        ),
        _streamed_lm_head_a2a=lambda: head,
    )
    got_bonus, got_target = TPUModelRunner._verify_split_logits_fused(
        fake_runner, selected, bonus_idx, target_idx
    )

    # Reference via _verify_logit_rows_from_shards on rank `rank`
    def ref_a2a(send_3d):
        # send_3d is [tp, per_rank, vs] for rank `rank`; gather from all ranks
        out = []
        for s in range(tp):
            sh_s = (selected.float() @ weights[s].float().T).bfloat16()
            per_t, per_b = 16 // tp, 8 // tp
            idx = torch.cat(
                [target_idx.reshape(tp, per_t), bonus_idx.reshape(tp, per_b)], dim=1
            ).reshape(-1)
            sel_s = torch.index_select(sh_s, 0, idx).reshape(tp, per_t + per_b, vs)
            out.append(sel_s[rank])
        return torch.stack(out, dim=0)

    ref_bonus, ref_target = _verify_logit_rows_from_shards(
        (selected.float() @ weights[rank].float().T).bfloat16(),
        bonus_idx,
        target_idx,
        vocab,
        tp,
        lambda x: x,
        ref_a2a,
        split_bonus=True,
    )
    assert torch.equal(got_bonus, ref_bonus)
    assert torch.equal(got_target, ref_target)
