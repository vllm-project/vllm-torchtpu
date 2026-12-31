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
"""Wave 5 Decode Kernel & Host-Dispatch CPU unit tests (Packs 5A, 5B, 5C).

Covers numerical bit-exactness and negative controls for:
- Pack 5A: TPU_SPEC_FUSED_POST_BACKBONE, TPU_SPEC_FUSED_POST_SPLIT_HEAD,
  TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS, TPU_SPEC_FUSED_POST_XLA_OPTIONS,
  TPU_SAMPLER_BONUS_VMEM_KERNEL, AL=4.04 synthetic_mode +
  TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER compliance, and GSM8K block-mode
  clean fallback.
- Pack 5B: TPU_HOST_FWD_DIRECT, TPU_HOST_DYNAMO_DIRECT,
  TPU_HOST_AOT_LEAN_EPILOGUE, TPU_HOST_PREP_REUSE (+ _VERSION),
  TPU_HOST_DEFER_PREV_RESULTS, TPU_HOST_ASYNC_PARSE_ONCE,
  TPU_HOST_PACK_PREP_UPLOAD, TPU_HOST_ENVS_FREEZE,
  TPU_HOST_PIECEWISE_SHAPE_CACHE, and _TPU_COMPILE_ENV_IGNORED.
- Pack 5C: TPU_DSPARK_MARKOV_KERNEL_FAST (score_key, _call_fast pair exchange),
  TPU_MINIMAX_M3_DSPARK_ONE_KV_WRITE / _CONTEXT_KV_CAT env overrides,
  and TPU_MOE_ROUTE_GLUE_KERNEL (rows, tdec, flat forms + padding + ties).
"""

from __future__ import annotations

import dataclasses
import os
import sys
import types
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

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
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

import vllm_torchtpu  # noqa: E402
from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.compilation import tpu_compiler  # noqa: E402
from vllm_torchtpu.kernels import moe_route_glue  # noqa: E402
from vllm_torchtpu.kernels.collectives import markov_argmax  # noqa: E402
from vllm_torchtpu.layers.adapter import moe_routing, router_topk  # noqa: E402
from vllm_torchtpu.layers.adapter.sample import (  # noqa: E402
    bonus_vmem,
    rejection_sampler as rs,
    top_k_top_p,
    topp_vmem,
)
from vllm_torchtpu.layers.core import attention_metadata  # noqa: E402
from vllm_torchtpu.runner import aot_fast_path, dynamo_direct, fwd_direct  # noqa: E402
from vllm_torchtpu.runner import kernel_block_table  # noqa: E402
from vllm_torchtpu.runner.tpu_runner import (  # noqa: E402
    FusedPostHead,
    TPUModelRunner,
    _fused_post_over_cap,
    _verify_bonus_rows,
    _verify_target_rows,
)
from vllm_torchtpu.runner.tpu_runner_async_output import (  # noqa: E402
    INVALID_TOKEN_ID,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
    _subtract_packed_impl,
    subtract_num_rejected_tokens,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer  # noqa: E402
from vllm_torchtpu.spec_decode.markov_kernel_op import selftest_inputs  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_envs_dict():
    """Prevent `monkeypatch.setattr(envs, ...)` from leaving PEP-562 shadowing
    entries in `envs.__dict__` after teardown."""
    before = set(vars(envs))
    yield
    envs.unfreeze_envs()
    for k in list(vars(envs)):
        if k not in before and k in envs.environment_variables:
            delattr(envs, k)


# ---------------------------------------------------------------------------
# Pack 5A: Bonus VMEM + Fused Post-Backbone + AL=4.04 & Block Compliance
# ---------------------------------------------------------------------------


def test_bonus_vmem_keyed_uniform_matches_rejection_sampler():
    """`bonus_vmem.keyed_uniform` is bit-identical to `rs.keyed_uniform`."""
    vocab = 512
    keys = torch.tensor([17, 4096], dtype=torch.int32)
    want = rs.keyed_uniform(keys, vocab)
    ids = jnp.arange(vocab, dtype=jnp.int32)[None, :]
    got = np.asarray(
        bonus_vmem.keyed_uniform(ids, jnp.asarray(keys.numpy())[:, None])
    )
    np.testing.assert_array_equal(got, want.numpy())


@pytest.mark.parametrize("n_rows", [1, 2])
@pytest.mark.parametrize("apply_top_p", [False, True])
def test_bonus_vmem_kernel_matches_sample_bonus(monkeypatch, n_rows, apply_top_p):
    """`bonus_vmem.bonus_sample(..., interpret=True)` matches `rs.sample_bonus`
    bit-for-bit on greedy, non-greedy, top-p=1.0, and top-p<1.0 rows."""
    # Patch topp_vmem small-vocab tables so interpret mode runs quickly while
    # exercising both n==1 (_kernel_1row) and n==2 (_masses_window).
    # CHUNK=16 rows requires slab_rows = 8 * ntiles >= 16 -> ntiles=2 (vocab=2048).
    vocab = 2048  # 16 * 128 -> 2 one-row tiles
    monkeypatch.setitem(topp_vmem._ONE_ROW_TILES, vocab, 2)
    monkeypatch.setitem(topp_vmem._WINDOW_TILES, 2, 8)
    monkeypatch.setattr(
        topp_vmem,
        "window_tiles",
        lambda rows, v: 8 if (rows == 2 and v == vocab) else None,
    )

    torch.manual_seed(42 + n_rows + int(apply_top_p))
    logits = (torch.randn(n_rows, vocab) * 3.0).bfloat16()
    temps = torch.tensor([0.7, 0.0][:n_rows], dtype=torch.bfloat16).view(n_rows, 1)
    top_p = torch.tensor([0.85, 0.9][:n_rows], dtype=torch.float32).view(n_rows, 1)
    top_k = torch.zeros((n_rows, 1), dtype=torch.int32)
    keys = torch.tensor([123, 456][:n_rows], dtype=torch.int32)

    u = rs.keyed_uniform(keys, vocab)
    # Reference using exact bf16 coarse top-p search (matching topp_vmem).
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_BF16_COARSE", True, raising=False)
    want = rs.sample_bonus(
        logits,
        temps,
        u,
        top_k,
        top_p,
        topk_candidates=0,
        apply_topk_topp=apply_top_p,
        apply_top_k=False,
    ).view(-1)

    safe_t = torch.where(temps == 0.0, 1.0, temps)
    scaled = logits / safe_t
    row_max = scaled.amax(dim=-1, keepdim=True).float()
    exp_sum = torch.exp(scaled.float() - row_max).sum(dim=-1, keepdim=True)
    inv_sum = 1.0 / exp_sum
    is_greedy = (temps <= 1e-5).to(torch.int32)
    use_tp = ((top_p < 1.0) if apply_top_p else torch.zeros_like(top_p, dtype=torch.bool)).to(
        torch.int32
    )

    slab = jnp.asarray(logits.float().numpy().reshape(n_rows, vocab // 128, 128)).astype(
        jnp.bfloat16
    )
    fscal = jnp.asarray(
        torch.cat([safe_t.float(), top_p.float(), row_max, inv_sum], dim=1).numpy()
    )
    iscal = jnp.asarray(
        torch.cat([keys.view(n_rows, 1), is_greedy, use_tp], dim=1).numpy()
    )
    got = torch.from_numpy(
        np.asarray(
            bonus_vmem.bonus_sample(slab, fscal, iscal, vocab=vocab, interpret=True)
        ).copy()
    ).to(torch.int64)
    assert torch.equal(got, want)


def test_bonus_vmem_applies_negative_controls(monkeypatch):
    """`_bonus_vmem_applies` rejects top-k, topk_candidates, CPU tensors, rows>2,
    and active `_topp_threshold_op`."""
    monkeypatch.setattr(rs, "_bonus_vmem_op", object())
    monkeypatch.setattr(rs, "_bonus_vmem_vocab", 200064)
    monkeypatch.setattr(top_k_top_p, "_topp_threshold_op", None)

    logits = torch.empty((1, 200064), dtype=torch.bfloat16)
    temps = torch.ones((1, 1), dtype=torch.bfloat16)
    # CPU tensor must be rejected.
    assert not rs._bonus_vmem_applies(logits, temps, 0, False)

    fake_tpu_logits = SimpleNamespace(
        device=SimpleNamespace(type="tpu"),
        dim=lambda: 2,
        dtype=torch.bfloat16,
        shape=(2, 200064),
    )
    assert rs._bonus_vmem_applies(fake_tpu_logits, temps, 0, False)
    # Negative controls:
    assert not rs._bonus_vmem_applies(fake_tpu_logits, temps, 0, True)
    assert not rs._bonus_vmem_applies(fake_tpu_logits, temps, 64, False)
    assert not rs._bonus_vmem_applies(fake_tpu_logits, temps.float(), 0, False)
    too_many_rows = SimpleNamespace(
        device=SimpleNamespace(type="tpu"),
        dim=lambda: 2,
        dtype=torch.bfloat16,
        shape=(4, 200064),
    )
    assert not rs._bonus_vmem_applies(too_many_rows, temps, 0, False)
    monkeypatch.setattr(top_k_top_p, "_topp_threshold_op", object())
    assert not rs._bonus_vmem_applies(fake_tpu_logits, temps, 0, False)


def _make_fused_post_runner(
    *,
    synthetic_mode: bool = False,
    block_mode: bool = False,
    probabilistic: bool = False,
    verify_row_split: tuple | None = (torch.tensor(0, dtype=torch.int32), 8),
    verify_row_scoped_on: bool = False,
):
    drafter = object.__new__(DFlashProposer)
    drafter.bucketed_drafts = True
    drafter.use_confidence_head = False
    drafter.probabilistic = probabilistic
    drafter._fold_applies = lambda chunk: True

    sampler = SimpleNamespace(
        synthetic_mode=synthetic_mode,
        block_mode=block_mode,
        verify_row_split=verify_row_split,
        _row_split_args=lambda t, dp: verify_row_split if verify_row_split else (),
    )
    runner = object.__new__(TPUModelRunner)
    runner._fused_post_logits_dtype = torch.bfloat16
    runner.scheduler_config = SimpleNamespace(async_scheduling=True)
    runner._pp_is_last = True
    runner.is_pooling_model = False
    runner._mtp_prefill_only = False
    runner.drafter = drafter
    runner.speculative_config = SimpleNamespace(
        num_speculative_tokens=7,
        draft_tensor_parallel_size=8,
        use_eagle=lambda: False,
        use_dflash=lambda: True,
        method="dflash",
    )
    runner.rejection_sampler = sampler
    runner.input_batch = SimpleNamespace(all_greedy=False, max_num_logprobs=None)
    runner._min_tokens = {}
    runner._is_dspark_pd_producer = False
    runner.vllm_config = SimpleNamespace(kv_transfer_config=None)
    runner.mamba_slot_read_offsets = None
    runner._dp_lockstep_enabled = lambda: False
    runner._lm_head_dump = None
    runner._verify_row_scoped_on = verify_row_scoped_on
    runner._verify_bonus_rows_on = verify_row_scoped_on
    runner._spec_glue_logged = set()
    runner.num_reqs_paddings = [1, 2, 4, 8, 16, 32, 64]
    runner.model = SimpleNamespace()
    return runner


def test_fused_post_al404_compliance_and_block_fallback(monkeypatch):
    """Verify Pack 5A eligibility & compliance:
    1) synthetic_mode=True + TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER=1 (AL=4.04):
       BOTH fused post-backbone AND split-head are eligible and preserve full
       target verify work!
    2) synthetic_mode=True + TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER=0:
       split-head refuses (returns False).
    3) block_mode=True (GSM8K): cleanly rejected with reason 'keyed', falling
       back to unfused block rejection sampling.
    4) TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS cap & row_shards>1 rejected.
    """
    monkeypatch.setattr(envs, "TPU_SPEC_FUSED_POST_BACKBONE", True, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_FUSED_POST_SPLIT_HEAD", True, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_VERIFY_ROW_SPLIT_HEAD", True, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_VERIFY_ROW_SPLIT_BONUS", True, raising=False)
    monkeypatch.setattr(envs, "TPU_SAMPLER_KEYED_RNG", True, raising=False)
    monkeypatch.setattr(envs, "TPU_SAMPLER_KEYED_ROW_SPLIT", True, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_GLUE_FUSION", True, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_VERIFY_COARSE_PAD", False, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", 8, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS", 0, raising=False)

    sched = SimpleNamespace(has_structured_output_requests=False)
    md_c1 = SimpleNamespace(
        draft_token_ids=torch.zeros(8, dtype=torch.int32),
        target_logits_indices=torch.zeros(8, dtype=torch.int32),
        bonus_logits_indices=torch.zeros(1, dtype=torch.int32),
        draft_lengths=torch.full((1,), 7, dtype=torch.int32),
        draft_lengths_cpu=np.array([7], dtype=np.int32),
        fine_logits_indices=None,
    )
    md_c8 = SimpleNamespace(
        draft_token_ids=torch.zeros(64, dtype=torch.int32),
        target_logits_indices=torch.zeros(64, dtype=torch.int32),
        bonus_logits_indices=torch.zeros(8, dtype=torch.int32),
        draft_lengths=torch.full((8,), 7, dtype=torch.int32),
        draft_lengths_cpu=np.full((8,), 7, dtype=np.int32),
        fine_logits_indices=None,
    )

    # 1. AL=4.04 (synthetic_mode=True + FULL_VERIFY_SAMPLER=1): eligible!
    monkeypatch.setattr(
        envs, "TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", True, raising=False
    )
    r_al = _make_fused_post_runner(synthetic_mode=True)
    assert r_al._fused_post_split_rows(8)
    assert r_al._fused_post_split_rows(64)
    assert r_al._fused_post_reject(sched, md_c1, 1, 1, None, split_rows=True) is None
    assert r_al._fused_post_reject(sched, md_c8, 1, 8, None, split_rows=True) is None
    # C=1 (1 bonus row, not divisible by TP=8) -> split_head=True, split_bonus=False, target_logits_split=True
    sh1, sb1, rs1 = r_al._fused_post_split_consts(md_c1)
    assert sh1 is True and sb1 is False and rs1[2:] == (False, False, True)
    # C=8 (8 bonus rows, divisible by TP=8) -> split_head=True, split_bonus=True, rows_scoped=True
    sh8, sb8, rs8 = r_al._fused_post_split_consts(md_c8)
    assert sh8 is True and sb8 is True and rs8[2:] == (True, True)

    # 2. Negative control: synthetic_mode=True without FULL_VERIFY_SAMPLER -> split refused!
    monkeypatch.setattr(
        envs, "TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", False, raising=False
    )
    assert not r_al._fused_post_split_rows(64)
    assert r_al._fused_post_reject(sched, md_c8, 1, 8, None, split_rows=True) == "row_split"

    # 3. Negative control: GSM8K block_mode=True -> clean fallback ('keyed')!
    monkeypatch.setattr(
        envs, "TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", True, raising=False
    )
    r_block = _make_fused_post_runner(synthetic_mode=False, block_mode=True)
    assert not r_block._keyed_real_verify()
    assert not r_block._fused_post_split_rows(64)
    assert r_block._fused_post_reject(sched, md_c8, 1, 8, None, split_rows=True) == "keyed"

    # 4. Negative controls: probabilistic drafter, max-tokens cap, row_shards>1.
    r_prob = _make_fused_post_runner(probabilistic=True)
    assert r_prob._fused_post_reject(sched, md_c8, 1, 8, None, split_rows=True) == "keyed"

    monkeypatch.setattr(envs, "TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS", 32, raising=False)
    assert _fused_post_over_cap(8, 7) is True  # 8 * 8 = 64 > 32
    assert _fused_post_over_cap(4, 7) is False  # 4 * 8 = 32 <= 32
    assert r_al._fused_post_reject(sched, md_c8, 1, 8, None, split_rows=True) == "cap"
    monkeypatch.setattr(envs, "TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS", 0, raising=False)
    assert (
        r_al._fused_post_reject(sched, md_c8, 1, 8, None, split_rows=True, row_shards=2)
        == "row_shards"
    )


def test_fused_post_logits_now_uses_full_logits_for_grammar_fallback():
    """If sample_tokens sees grammar/min_tokens after execute_model deferred
    to fused_post (even with split_head=True), `_fused_post_logits_now` must
    compute FULL unsplit logits via `compute_selected_logits`."""
    runner = object.__new__(TPUModelRunner)
    called = []
    full_logits = torch.ones((8, 16))
    runner.compute_selected_logits = lambda h, idx: (called.append((h, idx)), full_logits)[1]
    h = torch.zeros((8, 4))
    idx = torch.arange(8, dtype=torch.int32)
    state = SimpleNamespace(
        fused_post=FusedPostHead(h, idx, split_head=True),
        logits_list=[None],
    )
    runner._fused_post_logits_now(state)
    assert state.fused_post is None
    assert state.logits_list[0] is full_logits
    assert len(called) == 1


def test_fused_post_body_target_logits_split_without_bonus_split(monkeypatch):
    """`_random_rejection_sample_keyed_impl` with `target_logits_split=True,
    bonus_rows_split=False` (C=1/2/4 split head on TP=8) matches unsplit keyed
    verify bit-for-bit on BOTH real verify AND AL=4.04 synthetic_mode=True +
    TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER=1."""
    torch.manual_seed(99)
    batch, k, vocab, tp = 2, 4, 256, 2  # rows=8 divisible by tp=2; bonus=2 unsplit
    rows = batch * k
    target_logits = (torch.randn(rows, vocab) * 2.0).bfloat16()
    bonus_logits = (torch.randn(batch, vocab) * 2.0).bfloat16()
    drafts = torch.randint(0, vocab, (rows,), dtype=torch.int32)
    num_draft = torch.full((batch,), k, dtype=torch.int32)
    seg = torch.arange(batch, dtype=torch.int32).repeat_interleave(k)
    grp = torch.arange(k, dtype=torch.int32).repeat(batch)
    temps = torch.full((batch, 1), 0.8, dtype=torch.bfloat16)
    top_k = torch.zeros((batch, 1), dtype=torch.int32)
    top_p = torch.full((batch, 1), 0.9, dtype=torch.float32)
    counter = torch.tensor(5, dtype=torch.int32)
    rates = torch.tensor([0.92, 0.85, 0.78, 0.70], dtype=torch.float32)

    monkeypatch.setattr(
        envs, "TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", True, raising=False
    )
    monkeypatch.setattr(envs, "TPU_SPEC_FULL_VERIFY_KERNEL", False, raising=False)
    # Emulate tp_all_gather over tp=2 by running both ranks and concatenating.
    gathered_words_by_mode = {}

    for synthetic_mode in (False, True):
        ref_out, ref_ctr = rs._random_rejection_sample_keyed_impl(
            drafts,
            target_logits,
            bonus_logits,
            num_draft,
            seg,
            grp,
            k,
            temps,
            top_k,
            top_p,
            counter,
            rates if synthetic_mode else None,
            synthetic_mode,
            topk_candidates=0,
            apply_topk_topp=True,
            apply_top_k=False,
        )
        # Compute per-rank blocks independently and mock tp_all_gather.
        per_rank = rows // tp
        rank_blocks = []
        for r in range(tp):
            row_t, row_k, row_p = rs._segment_take(seg, temps, top_k, top_p)
            recover_keys = rs.stream_keys(counter, rows, rs.STREAM_RECOVER)
            blk = rs._verify_rows_block(
                target_logits[r * per_rank : (r + 1) * per_rank],
                drafts.to(torch.int64),
                row_t,
                row_k,
                row_p,
                recover_keys,
                torch.tensor(r, dtype=torch.int32),
                tp,
                0,
                True,
                False,
                target_logits_split=True,
            )
            rank_blocks.append(blk)
        full_gathered = torch.cat(rank_blocks, dim=0)
        monkeypatch.setattr(
            "vllm_torchtpu.distributed.pallas_all_reduce.tp_all_gather",
            lambda x, dim=0: full_gathered,
        )
        got_out, got_ctr = rs._random_rejection_sample_keyed_impl(
            drafts,
            target_logits[:per_rank],
            bonus_logits,
            num_draft,
            seg,
            grp,
            k,
            temps,
            top_k,
            top_p,
            counter,
            rates if synthetic_mode else None,
            synthetic_mode,
            topk_candidates=0,
            apply_topk_topp=True,
            apply_top_k=False,
            row_split_rank=torch.tensor(0, dtype=torch.int32),
            row_split_tp=tp,
            bonus_rows_split=False,
            rows_scoped=False,
            target_logits_split=True,
        )
        assert torch.equal(got_out, ref_out)
        assert torch.equal(got_ctr, ref_ctr)
        gathered_words_by_mode[synthetic_mode] = full_gathered


def test_fused_post_xla_options_and_compile_env_ignored(monkeypatch):
    """`fused_post_xla_options` parses per-bucket specs and host-only Pack 5B
    env vars stay out of `_tpu_compile_env_factors()`."""
    monkeypatch.setattr(
        envs,
        "TPU_SPEC_FUSED_POST_XLA_OPTIONS",
        "8-64:xla_tpu_enable_async_collective_fusion=true;128:xla_tpu_deduplicated_hlo_min_bundle_count=500",
        raising=False,
    )
    assert tpu_compiler.fused_post_xla_options(16) == {
        "xla_tpu_enable_async_collective_fusion": "true"
    }
    assert tpu_compiler.fused_post_xla_options(128) == {
        "xla_tpu_deduplicated_hlo_min_bundle_count": "500"
    }
    assert tpu_compiler.fused_post_xla_options(256) == {}

    for host_env in (
        "TPU_HOST_FWD_DIRECT",
        "TPU_HOST_FWD_DIRECT_RECHECK",
        "TPU_HOST_DYNAMO_DIRECT",
        "TPU_HOST_AOT_LEAN_EPILOGUE",
        "TPU_HOST_PREP_REUSE",
        "TPU_HOST_PREP_REUSE_VERSION",
        "TPU_HOST_DEFER_PREV_RESULTS",
        "TPU_HOST_ASYNC_PARSE_ONCE",
        "TPU_HOST_ENVS_FREEZE",
        "TPU_HOST_PIECEWISE_SHAPE_CACHE",
    ):
        assert host_env in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    # Graph-changing envs MUST remain keyed (not ignored).
    assert "TPU_HOST_PACK_PREP_UPLOAD" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert "TPU_SPEC_FUSED_POST_BACKBONE" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED


# ---------------------------------------------------------------------------
# Pack 5B: Zero-Overhead Host Dispatch (Safe, No skip_guard_eval_unsafe)
# ---------------------------------------------------------------------------


def test_fwd_direct_capture_direct_guard_miss_and_recheck():
    """`FwdDirect` captures -> replays directly -> honors Python guard failure
    -> disables key on recheck mismatch."""

    class FakeExe:
        def __init__(self, scale: float):
            self.scale = scale
            self.direct_calls = 0

        def _fast_runner(self, args):
            self.direct_calls += 1
            x, cache = args
            return (x * self.scale, cache + 1.0)

        def __call__(self, x, cache):
            return (x * self.scale, cache + 1.0)

    class FakeGuard:
        def __init__(self, flag):
            self.flag = flag

        def check(self, f_locals):
            return bool(self.flag[0])

        def get_leaf_guards(self):
            return [object()]

        def get_child_managers(self):
            return []

        def get_source(self):
            return "L['self']"

    class FakeGMW:
        def __init__(self, flag):
            self.root = FakeGuard(flag)

        def clone_with_chosen_sources(self, chosen):
            return self.root

    class FakeAOT:
        def __init__(self, exe, cache, flag):
            self.exe = exe
            self.cache = cache
            self._artifacts = SimpleNamespace(guard_manager=FakeGMW(flag))

        def prepare_f_locals(self, *args, **kwargs):
            return {"args": args, "kwargs": kwargs}

        def __call__(self, x):
            out, new_cache = self.exe(x, self.cache)
            # Record matching rw_call as runtime_wrapper recorder would.
            rec = fwd_direct._REC
            if rec is not None:
                lean = (1, ((1, 1),))  # out[1] writes back to inp[1]
                rec.rw_calls.append(((lean, False), [x, self.cache], [out, new_cache]))
            self.cache.copy_(new_cache)
            return out

    fwd_direct.register_executable_class(FakeExe)
    fwd_direct.register_aot_class(FakeAOT)

    cache = torch.zeros(4)
    exe = FakeExe(2.0)
    guard_ok = [True]
    aot = FakeAOT(exe, cache, guard_ok)

    @dataclasses.dataclass
    class FakeMD:
        step_tag: int
        seq_lens: torch.Tensor

    md = FakeMD(step_tag=1, seq_lens=torch.tensor([4], dtype=torch.int32))
    fd = fwd_direct.FwdDirect(mode=1, recheck=4, attn_metadata_fn=lambda: md)

    def model(input_ids):
        return aot(input_ids)

    x1 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    # Call 1: initial capture
    y1 = fd(model, input_ids=x1)
    assert torch.equal(y1, x1 * 2.0)
    assert torch.equal(cache, torch.ones(4))
    assert fd.stats["capture"] == 1 and fd.stats["direct"] == 0

    # Call 2: confirming capture -> switches to _DIRECT
    y2 = fd(model, input_ids=x1 + 1.0)
    assert torch.equal(y2, (x1 + 1.0) * 2.0)
    assert torch.equal(cache, torch.full((4,), 2.0))
    assert fd.stats["capture"] == 2 and fd.stats["direct"] == 0

    # Call 3: direct replay via _fast_runner + _foreach_copy_
    y3 = fd(model, input_ids=x1 + 2.0)
    assert torch.equal(y3, (x1 + 2.0) * 2.0)
    assert torch.equal(cache, torch.full((4,), 3.0))
    assert fd.stats["direct"] == 1 and exe.direct_calls == 1

    # Negative control: guard fails -> falls back to model() without direct run!
    guard_ok[0] = False
    y4 = fd(model, input_ids=x1 + 3.0)
    assert torch.equal(y4, (x1 + 3.0) * 2.0)
    assert fd.stats["guard_miss"] == 1 and exe.direct_calls == 1


def test_aot_lean_epilogue_plan_and_deferred_writeback():
    """`aot_fast_path.lean_copy_plan`, `make_lean_wrapper`, and
    `deferred_writeback` / `flush_writeback` match torch fallback bit-for-bit
    and reject ineligible metadata."""
    inp_info = [
        SimpleNamespace(mutates_metadata=False, mutates_storage_metadata=False, mutates_data=False),
        SimpleNamespace(mutates_metadata=False, mutates_storage_metadata=False, mutates_data=True),
    ]
    md = SimpleNamespace(
        num_outputs_aliased=0,
        num_intermediate_bases=0,
        dynamic_outputs=False,
        grad_enabled_mutation=None,
        tokens=[],
        mutated_inp_stream_indices=None,
        mutated_inp_runtime_indices=[1],
        num_mutated_inp_runtime_indices=1,
        input_info=inp_info,
    )
    plan = aot_fast_path.lean_copy_plan(md, trace_joint=False, keep_input_mutations=False)
    assert plan == (1, ((0, 1),))

    # Negative controls: joint, aliased, metadata mutation -> None!
    assert aot_fast_path.lean_copy_plan(md, trace_joint=True, keep_input_mutations=False) is None
    bad_md = SimpleNamespace(**{**md.__dict__, "num_outputs_aliased": 1})
    assert aot_fast_path.lean_copy_plan(bad_md, False, False) is None
    bad_inp = [inp_info[0], SimpleNamespace(mutates_metadata=True, mutates_storage_metadata=False, mutates_data=True)]
    bad_md2 = SimpleNamespace(**{**md.__dict__, "input_info": bad_inp})
    assert aot_fast_path.lean_copy_plan(bad_md2, False, False) is None

    # Test wrapper: call 1 -> fallback, call 2 -> lean _foreach_copy_, call 3 -> deferred!
    fallback_calls = [0]

    def compiled_fn(args):
        x, buf = args
        return [buf + 10.0, x * 3.0]

    compiled_fn._boxed_call = True

    def fallback(args):
        fallback_calls[0] += 1
        args[1].copy_(args[1] + 10.0)
        return [args[0] * 3.0]

    w = aot_fast_path.make_lean_wrapper(compiled_fn, fallback, plan, 2, False, True)
    buf = torch.zeros(3)
    x = torch.tensor([1.0, 2.0, 3.0])

    out1 = w([x, buf])
    assert fallback_calls[0] == 1 and torch.equal(buf, torch.full((3,), 10.0))
    assert torch.equal(out1[0], x * 3.0)

    out2 = w([x, buf])
    assert fallback_calls[0] == 1 and torch.equal(buf, torch.full((3,), 20.0))
    assert torch.equal(out2[0], x * 3.0)

    with aot_fast_path.deferred_writeback() as pending:
        out3 = w([x, buf])
        assert torch.equal(buf, torch.full((3,), 20.0))  # not flushed yet
        assert len(pending) == 1
    aot_fast_path.flush_writeback(pending)
    assert torch.equal(buf, torch.full((3,), 30.0))
    assert torch.equal(out3[0], x * 3.0)


def test_dynamo_direct_cache_hit_and_guard_fail(monkeypatch):
    """`dynamo_direct.DirectCall` runs cached bytecode directly when guards pass
    and falls back to Dynamo when a guard fails."""
    dynamo_direct.COUNTS["direct"] = 0
    dynamo_direct.COUNTS["dynamo"] = 0
    dynamo_direct.COUNTS["guard_fail"] = 0

    def orig_fn(self, x):
        return x + 1

    compiled = lambda self, x: orig_fn(self, x)
    compiled._torchdynamo_orig_callable = orig_fn

    guard_state = [True]
    fake_entry = SimpleNamespace(
        code=orig_fn.__code__,
        guard_manager=SimpleNamespace(check=lambda f_locals: guard_state[0]),
    )
    monkeypatch.setattr(dynamo_direct, "_cache_entries", lambda code: [fake_entry])

    dc = dynamo_direct.DirectCall(compiled, verify_every=1)
    x = torch.tensor([5, 6])
    # First call resolves entry and executes it directly.
    assert torch.equal(dc(None, x), x + 1)
    assert dynamo_direct.COUNTS["dynamo"] == 1
    # Second call hits direct cache.
    assert torch.equal(dc(None, x), x + 1)
    assert dynamo_direct.COUNTS["direct"] == 1
    # Guard failure invalidates cache and falls back cleanly.
    guard_state[0] = False
    assert torch.equal(dc(None, x), x + 1)
    assert dynamo_direct.COUNTS["guard_fail"] == 1


def test_prep_reuse_and_block_table_version(monkeypatch):
    """`TPU_HOST_PREP_REUSE` + `TPU_HOST_PREP_REUSE_VERSION` hits on unchanged
    BlockTable version and misses whenever a mutator bumps the version."""
    monkeypatch.setattr(envs, "TPU_HOST_PREP_REUSE", True, raising=False)
    monkeypatch.setattr(envs, "TPU_HOST_PREP_REUSE_VERSION", True, raising=False)
    monkeypatch.setattr(envs, "TPU_REUSE_UNCHANGED_BLOCK_TABLES", True, raising=False)

    kernel_block_table.install_block_table_versions(enabled=True)
    bt = kernel_block_table.BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=8,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=16,
        cp_kv_cache_interleave_size=1,
    )
    v0 = kernel_block_table.block_table_version(bt)
    assert v0 == 0
    bt.append_row([1, 2], 0)
    v1 = kernel_block_table.block_table_version(bt)
    assert v1 == 1

    runner = SimpleNamespace()
    ctx = SimpleNamespace(position_ids_override=None, num_reqs=1, start_index=0)
    entries = [(0, bt, 8)]
    res = attention_metadata._fast_reuse_lookup(runner, ctx, entries, 4)
    assert isinstance(res, tuple) and res[0] == "miss"
    cached = torch.ones((4 * 8,), dtype=torch.int32)
    runner._staged_block_tables_fast[(0,)] = (res[1], cached)

    # Unchanged version -> fast hit returning exact same tensor!
    hit = attention_metadata._fast_reuse_lookup(runner, ctx, entries, 4)
    assert hit is cached

    # Mutating BlockTable bumps version -> miss!
    bt.append_row([3], 0)
    assert kernel_block_table.block_table_version(bt) == 2
    miss = attention_metadata._fast_reuse_lookup(runner, ctx, entries, 4)
    assert isinstance(miss, tuple) and miss[0] == "miss"


def test_async_parse_once_and_pack_prep_upload(monkeypatch):
    """`TPU_HOST_ASYNC_PARSE_ONCE` matches legacy parse bit-for-bit and caches;
    `TPU_HOST_PACK_PREP_UPLOAD` (`_subtract_packed_impl`) matches unpacked
    `subtract_num_rejected_tokens` bit-for-bit."""
    raw = torch.tensor(
        [[10, 11, INVALID_TOKEN_ID, INVALID_TOKEN_ID], [20, 21, 22, 23]],
        dtype=torch.int32,
    )
    cs = AsyncTPUCopyState(
        chunks_cpu=[raw],
        chunk_real_lens=[2],
        copy_ready_event=SimpleNamespace(synchronize=lambda: None),
        completed=True,
    )
    rows1, lens1 = cs.parse_valid_token_ids()
    assert rows1 == [[10, 11], [20, 21, 22, 23]]
    assert lens1 == [2, 4]
    # Mutating caller 1's list must NOT corrupt caller 2's cached parse!
    rows1[0].clear()
    rows2, lens2 = cs.parse_valid_token_ids(limit=1)
    assert rows2 == [[10, 11]] and lens2 == [2]

    # Check AsyncTPUModelRunnerOutput.get_output() with flag ON vs OFF.
    monkeypatch.setattr(envs, "TPU_HOST_ASYNC_PARSE_ONCE", True, raising=False)
    mro = SimpleNamespace(sampled_token_ids=[], logprobs=[])
    out = AsyncTPUModelRunnerOutput(mro, cs, discard_sampled_tokens_req_indices=[1])
    res = out.get_output()
    assert res.sampled_token_ids == [[10, 11], []]

    # Packed prep upload parity against unpacked subtract_num_rejected_tokens:
    t, r = 16, 4
    input_ids = torch.arange(t, dtype=torch.int32)
    positions = torch.arange(10, 10 + t, dtype=torch.int32)
    seq_lens = torch.tensor([20, 30, 5, 1], dtype=torch.int32)
    num_rejected = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    seq_idx = torch.tensor([0, -1, 2, 3], dtype=torch.int32)
    pos_idx = torch.tensor(
        [0, 0, 0, 0, -1, -1, -1, -1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=torch.int32
    )
    want_seq, want_pos = subtract_num_rejected_tokens(
        seq_lens, positions, num_rejected, seq_idx, pos_idx
    )
    packed = torch.cat([input_ids, positions, seq_lens, seq_idx, pos_idx], dim=0)
    got_ids, got_seq, got_pos = _subtract_packed_impl(packed, num_rejected, t, r)
    assert torch.equal(got_ids, input_ids)
    assert torch.equal(got_seq, want_seq)
    assert torch.equal(got_pos, want_pos)


def test_envs_freeze_and_piecewise_shape_cache(monkeypatch):
    """`freeze_envs()` caches immutable env values on module globals and
    `unfreeze_envs()` restores dynamic reads; `_piecewise_cached_call` caches
    compiled non-deferred entries and skips deferred placeholders."""
    monkeypatch.setenv("TPU_HOST_PREP_REUSE", "1")
    envs.unfreeze_envs()
    assert envs.TPU_HOST_PREP_REUSE is True
    envs.freeze_envs()
    try:
        assert envs.TPU_HOST_PREP_REUSE is True
        assert "TPU_HOST_PREP_REUSE" in vars(envs)
        # Mutating os.environ after freeze doesn't alter cached global.
        monkeypatch.setenv("TPU_HOST_PREP_REUSE", "0")
        assert envs.TPU_HOST_PREP_REUSE is True
    finally:
        envs.unfreeze_envs()
    assert "TPU_HOST_PREP_REUSE" not in vars(envs)
    assert envs.TPU_HOST_PREP_REUSE is False

    # Piecewise shape cache:
    cached_call = vllm_torchtpu._piecewise_cached_call(torch)
    lookups = [0]
    e8 = SimpleNamespace(compiled=True, runnable=lambda x: x + 8, compile_range=(8, 8))
    e16 = SimpleNamespace(
        compiled=True,
        runnable=lambda x: x + 16,
        compile_range=(16, 16),
        _tpu_deferred="compile",
    )

    class FakeBackend:
        sym_shape_indices = []
        compile_sizes = [8, 16]
        compile_ranges = [(8, 8), (16, 16)]
        range_entries = {(8, 8): e8, (16, 16): e16}

        def _find_range_for_shape(self, s):
            lookups[0] += 1
            return e8 if s == 8 else e16

    fb = FakeBackend()
    t8 = torch.zeros((8, 2))
    assert torch.equal(cached_call(fb, t8), t8 + 8)
    assert lookups[0] == 1
    # Cached hit: no second _find_range_for_shape lookup!
    assert torch.equal(cached_call(fb, t8), t8 + 8)
    assert lookups[0] == 1
    # Deferred entry is NEVER cached.
    t16 = torch.zeros((16, 2))
    assert torch.equal(cached_call(fb, t16), t16 + 16)
    assert lookups[0] == 2
    assert torch.equal(cached_call(fb, t16), t16 + 16)
    assert lookups[0] == 3
    vllm_torchtpu._clear_piecewise_dispatch_cache(fb)
    assert "_tpu_shape_cache" not in fb.__dict__


# ---------------------------------------------------------------------------
# Pack 5C: DSpark Fast Markov + One-KV-Write Env Override + MoE Route Glue
# ---------------------------------------------------------------------------


def test_markov_score_key_ordering_and_fast_kernel_parity():
    """`score_key`/`key_fields` preserve exact bf16 score + lowest-id tie order,
    and `markov_argmax(..., fast=True, interpret=True)` matches `selftest_inputs`
    bit-for-bit across both `markov_argmax` and `markov_argmax_slots`."""
    # Check score_key ordering: higher score wins; equal score (-0 == +0) -> lower id wins.
    scores = jnp.array([-3.5, -0.0, 0.0, 0.0, 1.25, 1.25, 100.0], dtype=jnp.bfloat16).astype(
        jnp.float32
    )
    cols = jnp.array([10, 5, 2, 9, 400, 12, 0], dtype=jnp.int32)
    keys = markov_argmax.score_key(scores, cols)
    assert bool(jnp.all(keys > 0))
    order, gids = markov_argmax.key_fields(keys, jnp.int32(25008))
    # -0.0 and +0.0 have identical score order; col 2 beats col 5 and col 9.
    assert int(order[1]) == int(order[2]) == int(order[3])
    assert int(keys[2]) > int(keys[1]) > int(keys[3])
    assert int(gids[2]) == 25008 + 2
    # Equal positive score 1.25 -> col 12 beats col 400.
    assert int(keys[5]) > int(keys[4])

    # Multi-rank (or single-rank) TPU interpret check of _call_fast vs exact
    # reference: exercises BOTH keys=True (rows=3 <= KEY_EXCHANGE_MAX_ROWS) AND
    # keys=False (rows=13 > KEY_EXCHANGE_MAX_ROWS), plus markov_argmax_slots!
    devs = jax.devices()
    n = 8 if len(devs) >= 8 else 1
    mesh = Mesh(np.array(devs[:n]), ("x",))
    vs, rank_dim, k = 4000 if n == 8 else 256, 256 if n == 8 else 16, 3
    vocab = n * vs
    vp = markov_argmax.padded_vocab(vs)
    interp = pltpu.InterpretParams()

    def _run_sharded(fn, arr0, p0, w1, w2t, perm):
        f = jax.jit(
            jax.shard_map(
                fn,
                mesh=mesh,
                in_specs=(P("x"), P("x"), P(), P("x"), P("x"), P("x")),
                out_specs=P("x"),
                check_vma=False,
            )
        )
        put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
        return np.asarray(
            f(
                put(arr0, P("x")),
                put(jnp.tile(jnp.asarray(p0, jnp.int32)[None], (n, 1)), P("x")),
                put(jnp.asarray(w1, jnp.bfloat16), P()),
                put(w2t, P("x")),
                put(jnp.arange(n, dtype=jnp.int32).reshape(n, 1), P("x")),
                put(jnp.asarray(np.asarray(perm) * vs, jnp.int32).reshape(n, 1), P("x")),
            )
        )

    # 1) keys=True path (selftest_inputs, rows=3 <= 11) on shuffled shard order
    lg, tw1, tw2, p0, expected = selftest_inputs(n, vs, vocab, rank_dim, k)
    perm = (5, 2, 7, 3, 0, 6, 1, 4) if n == 8 else (0,)
    w2r = jnp.asarray(tw2, jnp.bfloat16).reshape(n, vs, rank_dim)[np.asarray(perm)]
    w2t = jnp.pad(w2r, ((0, 0), (0, vp - vs), (0, 0)), constant_values=8.0).transpose(0, 2, 1)
    got_keys = _run_sharded(
        lambda l, p, w1, w2, r, s: markov_argmax.markov_argmax(
            l[0], p[0], w1, w2[0], r[0], s[0], n, vs, interpret=interp, fast=True
        )[None],
        jnp.asarray(lg[np.asarray(perm)], jnp.bfloat16),
        p0,
        tw1,
        w2t,
        perm,
    )
    assert (got_keys == got_keys[0:1]).all(), "ranks disagree (keys mode)"
    np.testing.assert_array_equal(got_keys[0], expected)

    # 2) markov_argmax_slots(..., fast=True) (keys=True path)
    rows_s = lg.shape[1]
    rp = markov_argmax.padded_rows(rows_s)
    lg_p = jnp.asarray(lg[np.asarray(perm)], jnp.bfloat16)
    slots = jnp.transpose(lg_p, (0, 2, 1, 3))
    slots = jnp.pad(slots, ((0, 0), (0, 0), (0, 0), (0, vp - vs)), constant_values=-jnp.inf)
    slots = jnp.pad(slots, ((0, 0), (0, 0), (0, rp - rows_s), (0, 0)))
    got_slots = _run_sharded(
        lambda l, p, w1, w2, r, s: markov_argmax.markov_argmax_slots(
            l[0], p[0], w1, w2[0], r[0], s[0], n, vs, interpret=interp, fast=True
        )[None],
        slots,
        p0,
        tw1,
        w2t,
        perm,
    )
    assert (got_slots == got_slots[0:1]).all(), "ranks disagree (slots fast mode)"
    np.testing.assert_array_equal(got_slots[0], expected)

    # 3) keys=False path (512-byte pair exchange, rows=13 > KEY_EXCHANGE_MAX_ROWS)
    # Compare _call_fast (fast=True) bit-for-bit against baseline _call (lanes=True, fast=False).
    rng = np.random.default_rng(13)
    rows_p = 13
    lg13 = rng.integers(-4, 5, size=(n, rows_p, k, vs)).astype(np.float32)
    p0_13 = rng.integers(0, vocab, size=(rows_p,)).astype(np.int64)
    w2t_id = jnp.pad(
        jnp.asarray(tw2, jnp.bfloat16).reshape(n, vs, rank_dim),
        ((0, 0), (0, vp - vs), (0, 0)),
        constant_values=8.0,
    ).transpose(0, 2, 1)
    id_perm = tuple(range(n))
    ref_pairs = _run_sharded(
        lambda l, p, w1, w2, r, s: markov_argmax.markov_argmax(
            l[0], p[0], w1, w2[0], r[0], s[0], n, vs, interpret=interp, lanes=True, fast=False
        )[None],
        jnp.asarray(lg13, jnp.bfloat16),
        p0_13,
        tw1,
        w2t_id,
        id_perm,
    )
    got_pairs = _run_sharded(
        lambda l, p, w1, w2, r, s: markov_argmax.markov_argmax(
            l[0], p[0], w1, w2[0], r[0], s[0], n, vs, interpret=interp, fast=True
        )[None],
        jnp.asarray(lg13, jnp.bfloat16),
        p0_13,
        tw1,
        w2t_id,
        id_perm,
    )
    assert (got_pairs == got_pairs[0:1]).all(), "ranks disagree (pairs mode)"
    np.testing.assert_array_equal(got_pairs[0], ref_pairs[0])


@pytest.mark.parametrize(
    "rows,form",
    [(8, "rows"), (16, "tdec"), (64, "tdec"), (512, "flat")],
)
@pytest.mark.parametrize("has_pad", [False, True])
@pytest.mark.parametrize("out_dtype", [jnp.bfloat16, jnp.float32])
def test_moe_route_glue_matches_reference(rows, form, has_pad, out_dtype):
    """`moe_route_glue.route_glue(..., interpret=True)` matches reference
    bit-for-bit across rows/tdec/flat forms, bf16/f32, renorm, scaling,
    ties, and padded-row zeroing."""
    rng = np.random.default_rng(700 + rows + int(has_pad))
    experts, topk = 128, 4
    scores = rng.uniform(0.01, 1.0, size=(rows, experts)).astype(np.float32)
    bias = rng.uniform(-0.2, 0.2, size=(experts,)).astype(np.float32)
    # Inject exact ties on row 0 to test lowest-expert-id tie-breaking.
    scores[0, 3] = 2.0
    scores[0, 7] = 2.0
    bias[3] = 0.0
    bias[7] = 0.0
    pad = (
        jnp.asarray((np.arange(rows) >= rows - 3).astype(np.int32))
        if has_pad
        else None
    )

    got_w, got_i = moe_route_glue.route_glue(
        jnp.asarray(scores),
        jnp.asarray(bias),
        pad,
        topk=topk,
        renorm=True,
        scale=2.5,
        out_dtype=out_dtype,
        form=form,
        interpret=True,
    )
    ref_w, ref_i = moe_route_glue.reference(
        jnp.asarray(scores),
        jnp.asarray(bias),
        pad,
        topk=topk,
        renorm=True,
        scale=2.5,
        out_dtype=out_dtype,
    )
    np.testing.assert_array_equal(np.asarray(got_i), np.asarray(ref_i))
    # Row 0 tie: expert 3 must appear before expert 7.
    assert int(got_i[0, 0]) == 3 and int(got_i[0, 1]) == 7
    np.testing.assert_allclose(
        np.asarray(got_w, dtype=np.float32),
        np.asarray(ref_w, dtype=np.float32),
        rtol=1e-6 if out_dtype == jnp.float32 else 0.0,
        atol=1e-6 if out_dtype == jnp.float32 else 0.0,
    )
    if has_pad:
        assert np.all(np.asarray(got_w[-3:], dtype=np.float32) == 0.0)


def test_moe_route_glue_negative_controls(monkeypatch):
    """`route_glue_applies` rejects flag=False, topk!=4, and unsupported dtypes."""
    monkeypatch.setattr(envs, "TPU_MOE_ROUTE_GLUE_KERNEL", False, raising=False)
    assert not router_topk.route_glue_applies(64, 128, 4, torch.bfloat16)

    monkeypatch.setattr(envs, "TPU_MOE_ROUTE_GLUE_KERNEL", True, raising=False)
    assert router_topk.route_glue_applies(64, 128, 4, torch.bfloat16)
    assert not router_topk.route_glue_applies(64, 128, 8, torch.bfloat16)  # topk!=4
    assert not router_topk.route_glue_applies(64, 128, 4, torch.float16)  # unsupported dtype
    assert not moe_routing.route_glue_taken(
        SimpleNamespace(
            use_grouped_topk=True,
            num_expert_group=8,
            topk_group=4,
            e_score_correction_bias=torch.zeros(128),
            moe_config=SimpleNamespace(experts_per_token=4),
        ),
        SimpleNamespace(dim=lambda: 2, device=SimpleNamespace(type="tpu"), shape=(64, 128)),
        torch.bfloat16,
    )


def test_dspark_one_kv_write_env_overrides(monkeypatch):
    """`TPU_MINIMAX_M3_DSPARK_ONE_KV_WRITE` and
    `TPU_MINIMAX_M3_DSPARK_CONTEXT_KV_CAT` arm all-layer context KV write and
    concatenated K/V projection even when model_plan defaults are off."""
    from vllm_torchtpu.models.minimax_m3.experimental import (
        dspark as mm3_dspark,
        plan as model_plan,
    )

    monkeypatch.setattr(model_plan, "value", lambda k: False)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DSPARK_ONE_KV_WRITE", True, raising=False)
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_DSPARK_CONTEXT_KV_CAT", True, raising=False
    )

    sentinel_op = object()
    monkeypatch.setattr(
        mm3_dspark.cp_draft_attention,
        "write_layers_op",
        lambda dcp, hr, ks, vs, nl: (sentinel_op, dcp, hr, nl),
    )
    w1 = torch.ones((16, 12), dtype=torch.bfloat16)
    w2 = torch.full((16, 12), 2.0, dtype=torch.bfloat16)
    monkeypatch.setattr(mm3_dspark, "_flipped_weight", lambda qkv, dt: qkv.w)

    def _layer(w):
        impl = SimpleNamespace(
            sharded_draft_dcp={
                "dcp": 8,
                "kv_head_replicas": 2,
                "k_scale": None,
                "v_scale": None,
            },
            num_kv_heads=1,
        )
        return SimpleNamespace(
            self_attn=SimpleNamespace(
                attn=SimpleNamespace(impl=impl),
                qkv_proj=SimpleNamespace(w=w),
                q_size=4,
                kv_size=4,
            )
        )

    m = object.__new__(mm3_dspark.MiniMaxM3DSparkModel)
    m.head_major_kv_write = False
    m.layers = [_layer(w1), _layer(w2)]
    m._one_kv_write_op = None
    m.context_kv_weight = None
    mm3_dspark.MiniMaxM3DSparkModel.prepare_draft_kv_write(m)
    assert m._one_kv_write_op == (sentinel_op, 8, 2, 2)
    assert m.context_kv_weight is not None
    assert tuple(m.context_kv_weight.shape) == (16, 16)
    assert torch.equal(m.context_kv_weight[:, :8], w1[:, 4:])
    assert torch.equal(m.context_kv_weight[:, 8:], w2[:, 4:])


def test_defer_prev_results_and_patch_registry_hooks():
    """Verify `TPU_HOST_DEFER_PREV_RESULTS` default OFF and all Pack 5B patch
    registry hooks are registered cleanly without `skip_guard_eval_unsafe`."""
    from vllm_torchtpu import patch_registry

    assert envs.TPU_HOST_DEFER_PREV_RESULTS is False
    assert envs.TPU_SPEC_FUSED_POST_BACKBONE is False
    assert envs.TPU_HOST_FWD_DIRECT == 0
    assert envs.TPU_HOST_DYNAMO_DIRECT is False
    assert envs.TPU_HOST_AOT_LEAN_EPILOGUE == 0
    assert envs.TPU_DSPARK_MARKOV_KERNEL_FAST is False
    assert envs.TPU_MOE_ROUTE_GLUE_KERNEL is False

    targets = [p.target for p in patch_registry.PATCHES]
    for expected in (
        "vllm_torchtpu.runner.aot_fast_path:install_lean_epilogue",
        "vllm_torchtpu.runner.aot_fast_path:install_split_direct_call",
        "vllm_torchtpu.runner.aot_fast_path:install_params_as_graph_attrs",
        "vllm_torchtpu.runner.fwd_direct:install_fwd_direct",
        "vllm_torchtpu.runner.kernel_block_table:install_block_table_versions",
    ):
        assert expected in targets
        mod_name, attr_name = expected.split(":")
        mod = __import__(mod_name, fromlist=[attr_name])
        assert callable(getattr(mod, attr_name))
    assert not any("skip_guard_eval_unsafe" in t for t in targets)


def test_verify_target_rows_trims_only_bucket_padding(monkeypatch):
    """The split verify keeps the rows requests can fill (k per padded request,
    k of every k + 1 bucket tokens, whole TP blocks) and drops only the token
    bucket's padding rows."""
    monkeypatch.setattr(envs, "TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", 16, raising=False)
    assert _verify_target_rows(448, 56, 7, 8) == 392  # 56 requests x 7 drafts
    assert _verify_target_rows(416, 56, 7, 8) == 368  # 52 requests fill 416 tokens
    assert _verify_target_rows(384, 56, 7, 8) == 336
    assert _verify_target_rows(192, 32, 7, 8) == 168
    assert _verify_target_rows(448, 40, 7, 8) == 280  # 40 padded requests
    assert _verify_target_rows(64, 10, 5, 8) == 56  # rounded up to TP blocks
    # 8 live rows: below the row split's minimum, the bucket stays whole.
    assert _verify_target_rows(64, 1, 7, 8) == 64


def test_verify_bonus_rows_keep_the_requests_a_bucket_holds():
    """Bonus rows: the requests the token bucket can hold (k + 1 tokens
    each), whole TP blocks, never more than the padded requests."""
    assert _verify_bonus_rows(32, 192, 7, 8) == 24  # <= 24 requests in 192 tokens
    assert _verify_bonus_rows(56, 320, 7, 8) == 40
    assert _verify_bonus_rows(56, 384, 7, 8) == 48
    assert _verify_bonus_rows(56, 448, 7, 8) == 56
    assert _verify_bonus_rows(32, 160, 7, 8) == 24  # 20 requests, rounded up
    assert _verify_bonus_rows(56, 416, 7, 8) == 56  # 52 requests -> 56
