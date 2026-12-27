# SPDX-License-Identifier: Apache-2.0
"""TPU_SPEC_FUSED_POST_BACKBONE on CPU.

The fused post-backbone program traces, in one Dynamo graph, the uncompiled
bodies of the verify head, the bonus/target row gather, the keyed verify, the
draft context-KV write, the folded draft step and the substitution glue. On
CPU the keyed verify, the row gather and the glue are the real bodies; the
head, the context-KV write (a cache ``copy_``) and the folded draft step (a
``seq_lens_buffer.copy_`` and a read of the cache) are small stand-ins with
the same side effects, since their Pallas/jax_op pieces need a TPU.

Checked: the flag and TPU_DRAFT_PAIR_COLLECTIVE_ID are declared and off by
default, and today's path is untouched when off; the eligibility truth table;
the fused body (eager and compiled, one graph) equals today's call sequence;
the host bookkeeping and its order under the flag equal today's; the warm-up
keys cover every request count; the pair kernels' collective id follows the
env. Each with a fault control.
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import tpu_runner as T
from vllm_torchtpu.runner.tpu_runner import (
    ExecuteModelState,
    FusedPostHead,
    TPUModelRunner,
)
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncTPUCopyState,
    _spec_substitution_glue_impl,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer

torch._dynamo.config.recompile_limit = 64

K = 3
BLOCK = K + 1
NUM_REQS = 3  # live requests of the step
RP = 4  # padded requests
TOKENS = 16  # token bucket of NUM_REQS * (1 + K) = 12
TARGET_ROWS = 4
HIDDEN = 8
VOCAB = 5 * 128
MAX_NUM_REQS = 8
SRC_LEN = MAX_NUM_REQS * (1 + K)
REJECTED_LEN = 8
ENV = {
    "TPU_SPEC_FUSED_POST_BACKBONE": "1",
    "TPU_SAMPLER_KEYED_RNG": "1",
    "TPU_SPEC_GLUE_FUSION": "1",
    "TPU_DSPARK_DRAFT_GLUE_FOLD": "1",
}


@pytest.fixture
def env(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    yield monkeypatch


# --- stand-ins ---------------------------------------------------------------


def _head(self, hidden_states, indices):
    """The verify head's stand-in: row select + a projection."""
    return torch.index_select(hidden_states, 0, indices) @ self.head_w


class _Drafter(DFlashProposer):
    """A DFlash proposer whose context-KV write and folded draft step are
    plain functions with the real programs' side effects: the write copies
    into the draft cache, the draft step writes ``seq_lens_buffer`` and its
    drafts read both the buffer and the cache."""

    skip_seq_copy = False

    def _tpu_precompute_and_update_kv_cache(self, hidden_states, positions, md):
        self.calls.append("ctx_kv")
        new = torch.stack(list(hidden_states)).sum(0).sum(-1) + positions
        # The attention-kernel write reads the layer metadata's query start
        # locs, seq_lens and request distribution (values unchanged here).
        m = md[0]
        reads = (m.query_start_loc, m.seq_lens, m.request_distribution)
        new = new + sum(t.sum() for t in reads) * 0
        self.cache.copy_(new)

    def _dflash_folded_forward_and_sample(
        self,
        next_tokens,
        query_start_loc,
        target_seq_lens,
        draft_lengths,
        request_distribution,
        seq_lens_buffer,
        block_size,
        padded_len,
        mask_token_id,
        invalid_token_id,
    ):
        self.calls.append("draft")
        rows = padded_len // block_size
        accepted = (next_tokens[:rows] != invalid_token_id).sum(-1).to(torch.int32)
        if not self.skip_seq_copy:
            seq_lens_buffer.copy_(target_seq_lens[:rows] + accepted)
        anchor = next_tokens[:rows, :1].to(torch.int64)
        # The real step reads the query start locs and the live count
        # (``request_distribution[2]``); values unchanged here.
        reads = (query_start_loc.sum() + request_distribution[2]) * 0
        drafts = (
            anchor * 7
            + seq_lens_buffer.view(-1, 1).to(torch.int64)
            + torch.round(self.cache.sum()).to(torch.int64)
            + torch.arange(K)
            + mask_token_id
            + reads.to(torch.int64)
        ) % 600
        return drafts, drafts.to(torch.float32)

    def _get_padded_len(self, n):
        return 16 if n <= 16 else 32

    def _build_draft_layer_metadata(self, attn_metadata):
        return (attn_metadata, attn_metadata)

    def _build_draft_attn_metadata(self, chunk, padded_len, seq_lens):
        return {"seq_lens": seq_lens}

    @contextlib.contextmanager
    def fold_contexts(self, draft_attn_metadata, padded_len):
        self.calls.append("contexts")
        yield


def _drafter(runner, calls):
    d = object.__new__(_Drafter)
    d.runner = runner
    d.mask_token_id = 1
    d.speculative_config = SimpleNamespace(num_speculative_tokens=K)
    d.vllm_config = None
    d.use_confidence_head = False
    d._draft_replicated = False
    d._fold_seq_lens = {}
    d.cache = torch.zeros(TOKENS)
    d.calls = calls
    d.draft_chunks = []
    return d


def _step_inputs(seed=0):
    """One c16-like decode step at small shapes: verify metadata, the head's
    inputs and the drafter's chunk."""
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(TOKENS, HIDDEN, generator=g)
    rows = NUM_REQS * (1 + K)
    logits_indices = torch.zeros(TOKENS, dtype=torch.int32)
    logits_indices[:rows] = torch.arange(rows, dtype=torch.int32)
    target = torch.zeros(TOKENS, dtype=torch.int32)
    seg = torch.zeros(TOKENS, dtype=torch.int64)
    grp = torch.zeros(TOKENS, dtype=torch.int32)
    for r in range(NUM_REQS):
        for j in range(K):
            target[r * K + j] = r * (1 + K) + j
            seg[r * K + j] = r
            grp[r * K + j] = j
    bonus = torch.zeros(RP, dtype=torch.int32)
    bonus[:NUM_REQS] = torch.arange(NUM_REQS, dtype=torch.int32) * (1 + K) + K
    draft_lengths = torch.tensor([K] * NUM_REQS + [0] * (RP - NUM_REQS), dtype=torch.int32)
    draft_ids = torch.randint(0, VOCAB, (TOKENS,), generator=g, dtype=torch.int32)
    md = SimpleNamespace(
        draft_token_ids=draft_ids,
        draft_lengths=draft_lengths,
        draft_lengths_cpu=np.array([K] * NUM_REQS),
        target_logits_indices=target,
        bonus_logits_indices=bonus,
        final_logits_indices=logits_indices,
        segment_ids=seg,
        group_indices=grp,
        synthetic_output=None,
        synthetic_verify=None,
        fine_logits_indices=None,
        rng_rows=None,
    )
    attn_ctx = SimpleNamespace(
        position_ids_override=None,
        seq_lens=torch.tensor([40, 77, 123, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 8, 12, 12], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, NUM_REQS], dtype=torch.int32),
    )
    aux = [torch.randn(TOKENS, 6, generator=g) for _ in range(2)]
    # As `AttentionMetadataBuilder.build`: the target step's per-layer
    # metadata holds the chunk context's query start locs, seq_lens and
    # request distribution.
    target_md = SimpleNamespace(
        query_start_loc=attn_ctx.query_start_loc,
        seq_lens=attn_ctx.seq_lens,
        request_distribution=attn_ctx.request_distribution,
    )
    chunk = SimpleNamespace(
        aux_hidden_states=aux,
        position_ids=torch.arange(64, dtype=torch.int32),
        attn_metadata=target_md,
        num_reqs=NUM_REQS,
        attn_ctx=attn_ctx,
        draft_lengths=draft_lengths,
    )
    return hidden, logits_indices, md, chunk


def _params():
    temps = torch.tensor([[0.8], [1.0], [1.2], [1.0]])
    top_k = torch.zeros(RP, 1, dtype=torch.int32)
    top_p = torch.tensor([[0.9], [1.0], [0.95], [1.0]])
    return temps, top_k, top_p


def _runner(calls, seed=0):
    """The runner state `_sample_tokens` and `_sample_tokens_fused_post`
    read for one async spec decode step, every compiled call run eagerly."""
    r = SimpleNamespace()
    g = torch.Generator().manual_seed(100 + seed)
    r.head_w = torch.randn(HIDDEN, VOCAB, generator=g) * 3
    r.device = torch.device("cpu")
    r.drafter = _drafter(r, calls)
    r._async_drafter = r.drafter
    r._is_async_drafter = True
    r._is_dspark_pd_producer = False
    r._fence_spec_kv_under_token_copy = False
    r._token_copy_handoff = None
    r._pre_async_results = None
    r._synthetic_rng_counter = None
    r._fused_post_logits_dtype = torch.float32
    r._dp_step_other_decode = False
    r._stage_timing = MagicMock()
    r.mesh = None
    r.is_pooling_model = False
    r.max_num_reqs = MAX_NUM_REQS
    r.num_reqs_paddings = [1, 2, 4, 8]
    r.model_config = SimpleNamespace(seed=0)
    r.scheduler_config = SimpleNamespace(async_scheduling=True)
    r.speculative_config = SimpleNamespace(
        num_speculative_tokens=K, draft_tensor_parallel_size=8, method="dspark"
    )
    r.rejection_sampler = SimpleNamespace(
        synthetic_mode=False, synthetic_conditional_rates=None, verify_row_split=None
    )
    req_ids = [f"r{i}" for i in range(NUM_REQS)]
    r.input_batch = SimpleNamespace(
        max_num_logprobs=None,
        num_reqs=NUM_REQS,
        req_ids=list(req_ids),
        req_id_to_index={q: i for i, q in enumerate(req_ids)},
        all_greedy=False,
        generators={},
        num_tokens_no_spec=[10, 20, 30],
    )
    # r2 is a partial request: its sampled token is discarded.
    r.requests = {
        q: SimpleNamespace(
            req_id=q,
            num_computed_tokens=100 * (i + 1),
            num_tokens=100 * (i + 1) + (1 + K) + (5 if i == 2 else 0),
            output_token_ids=[],
        )
        for i, q in enumerate(req_ids)
    }
    r._min_tokens_batch_state = lambda: {}
    r._get_sampling_generator = lambda: None
    r._update_mamba_slot_read_offsets = lambda *a: calls.append("mamba")
    r._update_num_xla_graphs = lambda *a: None
    r._log_spec_glue_once = lambda name: None
    r._padded_sampling_params = lambda *a: _params()
    r._sampler_topk_candidates = lambda *a: 0
    r._sampler_applies_topk_topp = lambda: True
    r._sampler_applies_top_k = lambda: False
    r._note_real_verify_variant = lambda *a: None  # the warm-up variant record (TPU_SPEC_PRECOMPILE_REAL_VERIFY_VARIANTS)
    r._modify_prev_results = lambda: calls.append("modify_prev")
    r.maybe_wait_for_kv_save = lambda nan_check: calls.append("kv_save")

    def finished(scheduler_output):
        calls.append("kv_finished")
        return None, None, set(), None, set(), None, None

    r.get_finished_kv_transfers = finished

    def compiled_call(name, fn, *args):
        calls.append(f"compiled:{name}")
        return fn(*args)

    r._compiled_call = compiled_call
    r._sample_compiled_call = compiled_call

    def propose(**kw):
        calls.append("propose")
        return r.drafter.propose(
            None,
            kw["discard_sampled_tokens_req_indices"],
            None,
            kw["scheduler_output"],
            return_device=kw["return_device"],
            next_tokens_per_chunk=kw["next_tokens_per_chunk"],
        )

    r.spec_decode_manager = SimpleNamespace(propose_draft_token_ids=propose)
    r._dp_lockstep_enabled = lambda: False
    r._dp_num_tokens_across_dp = lambda n: None
    for name in (
        "_sample_tokens",
        "_sample_spec_verify_chunk",
        "_keyed_real_verify",
        "_sample_real_verify_keyed",
        "_get_synthetic_rng_counter",
        "_keyed_row_split_args",
        "_sync_replicated_drafts_across_tp",
        "_sync_one_replicated_draft",
        "_assemble_async_spec_substitution",
        "_fused_spec_substitution",
        "_spec_glue_rejected_len",
        "_sample_tokens_fused_post",
        "_fused_post_launch",
        "_fused_post_body_fns",
        "_fused_post_logits_now",
        "spec_gather_bonus_and_target_logits",
    ):
        setattr(r, name, getattr(TPUModelRunner, name).__get__(r))
    r._drafts_per_chunk = TPUModelRunner._drafts_per_chunk
    real_placeholder = TPUModelRunner._update_placeholder.__get__(r)

    def placeholder(*a):
        calls.append("placeholder")
        return real_placeholder(*a)

    r._update_placeholder = placeholder
    r._fused_post_bodies = (
        _head,
        T._uncompiled(TPUModelRunner.spec_gather_bonus_and_target_logits),
        *r.drafter.fused_post_bodies(),
    )
    r._fused_post_backbone = T._uncompiled(TPUModelRunner._fused_post_backbone).__get__(r)
    return r


def _state(r, fused, seed=0):
    hidden, logits_indices, md, chunk = _step_inputs(seed)
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={q: 1 + K for q in r.input_batch.req_ids},
        has_structured_output_requests=False,
        finished_req_ids=set(),
        scheduled_spec_decode_tokens={},
    )
    return ExecuteModelState(
        scheduler_output=scheduler_output,
        logits_list=[None if fused else _head(r, hidden, logits_indices)],
        pooler_output_list=[],
        num_reqs_list=[NUM_REQS],
        spec_decode_metadata_list=[md],
        draft_chunks=[chunk],
        mamba_state_indices_list=[None],
        fused_post=FusedPostHead(hidden, logits_indices) if fused else None,
    )


def _host_copy(calls):
    def host_copy(chunks, lengths, spec_logprobs=None, handoff=None):
        calls.append("d2h")
        return AsyncTPUCopyState(
            chunks_cpu=[c.clone() for c in chunks],
            chunk_real_lens=lengths,
            copy_ready_event=MagicMock(),
            spec_logprobs=spec_logprobs or None,
        )

    return host_copy


def _run(r, state, calls):
    r.execute_model_state = state
    with (
        patch.object(T, "has_kv_transfer_group", return_value=False),
        patch.object(AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy(calls)),
        torch.compiler.set_stance("force_eager"),
    ):
        return TPUModelRunner._sample_tokens(r, None)


def _snapshot(r, out):
    pre = r._pre_async_results
    return {
        "tokens": pre.copy_state.chunks_cpu[0],
        "src": pre.next_tokens_tpu,
        "rejected": pre.spec_decode_num_rejected_tokens,
        "num_draft": pre.num_draft_per_req,
        "index_copy": pre.req_id_to_index_copy,
        "seq_lens": [(i, s, q) for i, _, s, q in pre.request_seq_lens],
        "discard": pre.discard_sampled_tokens_req_indices,
        "counter": r._synthetic_rng_counter,
        "cache": r.drafter.cache.clone(),
        "buffer": r.drafter._fold_seq_lens[RP].clone(),
        "no_spec": list(r.input_batch.num_tokens_no_spec),
        "outputs": {q: list(s.output_token_ids) for q, s in r.requests.items()},
        "req_ids": out._model_runner_output.req_ids,
        "out_discard": out.discard_sampled_tokens_req_indices,
        "kv_out": out._model_runner_output.kv_connector_output,
    }


def _equal(a, b):
    assert a.keys() == b.keys()
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, torch.Tensor):
            assert x.dtype == y.dtype and torch.equal(x, y), key
        else:
            assert x == y, key


# --- (1) flag declared, off by default, today's path untouched -----------------


def test_flags_declared_and_off_by_default(monkeypatch):
    monkeypatch.delenv("TPU_SPEC_FUSED_POST_BACKBONE", raising=False)
    monkeypatch.delenv("TPU_DRAFT_PAIR_COLLECTIVE_ID", raising=False)
    assert "TPU_SPEC_FUSED_POST_BACKBONE" in envs.environment_variables
    assert "TPU_DRAFT_PAIR_COLLECTIVE_ID" in envs.environment_variables
    assert envs.TPU_SPEC_FUSED_POST_BACKBONE is False
    assert envs.TPU_DRAFT_PAIR_COLLECTIVE_ID == 0
    monkeypatch.setenv("TPU_SPEC_FUSED_POST_BACKBONE", "1")
    assert envs.TPU_SPEC_FUSED_POST_BACKBONE is True
    assert ExecuteModelState.__dataclass_fields__["fused_post"].default is None


def test_flag_off_keeps_todays_path(monkeypatch):
    """Flag off: a step without the fused head never reaches the fused
    sample path, and today's six programs run (verify through the keyed
    program, then the drafter, then the glue)."""
    for k, v in ENV.items():
        if k != "TPU_SPEC_FUSED_POST_BACKBONE":
            monkeypatch.setenv(k, v)
    monkeypatch.delenv("TPU_SPEC_FUSED_POST_BACKBONE", raising=False)
    calls = []
    r = _runner(calls)

    def boom(*a):
        raise AssertionError("fused path taken with the flag off")

    r._sample_tokens_fused_post = boom
    r._fused_post_backbone = boom
    r._fused_post_logits_now = boom
    _run(r, _state(r, fused=False), calls)
    assert "compiled:random_rejection_sample_keyed" in calls
    assert not any("fused_post" in c for c in calls)
    # And the eligibility gate is closed whatever the step.
    hidden, logits_indices, md, chunk = _step_inputs()
    assert not TPUModelRunner._fused_post_eligible(
        _eligible_runner(), SimpleNamespace(has_structured_output_requests=False),
        md, 1, NUM_REQS, chunk.attn_ctx,
    )


def test_flag_off_warmup_builds_nothing(monkeypatch):
    monkeypatch.delenv("TPU_SPEC_FUSED_POST_BACKBONE", raising=False)
    r = MagicMock()
    TPUModelRunner._precompile_fused_post_backbone(r)
    assert r.method_calls == [] and r.mock_calls == []


def test_flag_on_without_prerequisites_warns_and_builds_nothing(monkeypatch):
    monkeypatch.setenv("TPU_SPEC_FUSED_POST_BACKBONE", "1")
    monkeypatch.delenv("TPU_SAMPLER_KEYED_RNG", raising=False)
    r = MagicMock()
    r.drafter = object.__new__(_Drafter)
    r._mtp_prefill_only = False
    with patch.object(T, "logger") as log:
        TPUModelRunner._precompile_fused_post_backbone(r)
    assert log.warning.called
    assert not r.compute_selected_logits.called
    assert not r._fused_post_backbone.called


def _warmup_runner(captured):
    """A runner whose `_precompile_fused_post_backbone` runs on CPU over one
    warm key and records each `_fused_post_backbone` call's arguments."""
    r = MagicMock()
    d = object.__new__(_Drafter)
    d.draft_model = SimpleNamespace(model=SimpleNamespace(layers=[0, 1]))
    d.speculative_config = SimpleNamespace(num_speculative_tokens=K)
    d.mask_token_id = 1
    d._dp_lockstep_sharded = lambda: False
    d._draft_step_body = lambda: None
    d.calls = []
    kv_md = SimpleNamespace(input_positions=torch.zeros(TOKENS, dtype=torch.int32))
    d._dummy_kv_update_inputs = lambda *a: (
        [torch.zeros(TOKENS, 6) for _ in range(2)],
        kv_md,
    )
    d.dummy_fold_inputs = lambda *a: (
        None,
        None,
        torch.zeros(RP, dtype=torch.int32),
        None,
        torch.zeros(RP, dtype=torch.int32),
        {},
    )
    r.drafter = d
    r._mtp_prefill_only = False
    r.scheduler_config = SimpleNamespace(async_scheduling=True)
    r._is_async_drafter = True
    r.speculative_config = SimpleNamespace(num_speculative_tokens=K)
    r.device = torch.device("cpu")
    r._hidden_states_dtype = torch.float32
    r.model_config.get_hidden_size.return_value = HIDDEN
    r.model_config.get_diff_sampling_param.return_value = {"top_p": 0.95}
    r.vocab_size = VOCAB
    r.num_tokens_paddings = [TOKENS]
    r.num_reqs_paddings = [RP]
    r.compute_selected_logits.return_value = torch.zeros(1, dtype=torch.float32)
    r.num_reqs_max_model_len = RP
    r.max_num_blocks_per_req = 4
    r.most_model_len = None
    r.max_num_reqs = MAX_NUM_REQS
    r._fused_post_warm_keys.return_value = [(TOKENS, TOKENS, RP, 16)]
    r._fused_post_split_rows.return_value = False
    r._fused_post_warm_aux = lambda aux: aux
    r._spec_glue_rejected_len.return_value = REJECTED_LEN
    r._topk_candidate_blocks.return_value = 0
    r._precompile_timed.return_value = contextlib.nullcontext()
    r._fused_post_backbone = lambda *a: captured.append(a) or ()
    for name in (
        "_fused_post_warm_verify_args",
        "_real_verify_variants",
        "_warm_sampler_variant_names",
    ):
        setattr(r, name, getattr(TPUModelRunner, name).__get__(r))
    r._warm_sampler_variant_names_cache = None
    return r


ALL_VARIANTS = [(0, True, True), (0, False, True), (0, True, False)]


@pytest.mark.parametrize(
    "follow, want", [("1", [(0, True, False)]), ("0", ALL_VARIANTS)]
)
def test_warmup_passes_each_tensor_once_in_the_configured_variants(env, follow, want):
    """The fused warm-up compiles the sampler variants the full-row verify
    warms (`_real_verify_variants`: with
    TPU_SPEC_PRECOMPILE_REAL_VERIFY_VARIANTS, the default params' one under
    TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS=auto) and passes no tensor as two
    arguments (a served step passes none twice:
    `test_fused_launch_passes_no_tensor_twice`)."""
    env.setenv("TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS", "auto")
    env.setenv("TPU_SPEC_PRECOMPILE_REAL_VERIFY_VARIANTS", follow)
    captured = []
    r = _warmup_runner(captured)
    with patch.object(T, "synchronize_tensors"):
        TPUModelRunner._precompile_fused_post_backbone(r)
    assert [a[19:22] for a in captured] == want
    for args in captured:
        flat = [a for a in args if isinstance(a, torch.Tensor)]
        flat += [t for a in args if isinstance(a, list) for t in a]
        assert len({id(t) for t in flat}) == len(flat)
    # Fault control: the old warm-up's call shape is caught by the same count.
    idx = captured[0][1]
    old = list(captured[0])
    old[3] = old[4] = old[7] = idx
    flat = [a for a in old if isinstance(a, torch.Tensor)]
    assert len({id(t) for t in flat}) < len(flat)


# --- (2) eligibility truth table ----------------------------------------------


def _eligible_runner():
    r = SimpleNamespace(
        _fused_post_logits_dtype=torch.bfloat16,
        scheduler_config=SimpleNamespace(async_scheduling=True),
        _pp_is_last=True,
        is_pooling_model=False,
        _is_async_drafter=True,
        _mtp_prefill_only=False,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=K, draft_tensor_parallel_size=8
        ),
        input_batch=SimpleNamespace(all_greedy=False, max_num_logprobs=None),
        rejection_sampler=SimpleNamespace(verify_row_split=None),
        num_reqs_paddings=[1, 2, 4, 8],
        _min_tokens={},
        _is_dspark_pd_producer=False,
        _fence_spec_kv_under_token_copy=False,
        mamba_slot_read_offsets=None,
        _lm_head_dump=None,
    )
    r.drafter = _drafter(r, [])
    r._dp_lockstep_enabled = lambda: False
    for name in ("_keyed_real_verify", "_verify_rows_split", "_spec_glue_rejected_len"):
        setattr(r, name, getattr(TPUModelRunner, name).__get__(r))
    return r


def _flip(name):
    """One disqualifier: (runner, md, args) -> mutated in place / new args."""

    def run(monkeypatch, r, md, kw):
        if name == "async_off":
            r.scheduler_config.async_scheduling = False
        elif name == "not_warmed":
            r._fused_post_logits_dtype = None
        elif name == "not_last_pp_stage":
            r._pp_is_last = False
        elif name == "pooling":
            r.is_pooling_model = True
        elif name == "no_async_drafter":
            r._is_async_drafter = False
        elif name == "mtp_prefill_only":
            r._mtp_prefill_only = True
        elif name == "not_dflash":
            r.drafter = SimpleNamespace(bucketed_drafts=True)
        elif name == "confidence_head":
            r.drafter.use_confidence_head = True
        elif name == "replicated_drafter":
            r.speculative_config.draft_tensor_parallel_size = 1
        elif name == "two_chunks":
            kw["num_chunks"] = 2
        elif name == "no_spec_md":
            kw["md"] = None
        elif name == "top_tokens":
            kw["top_tokens"] = True
        elif name == "synthetic_verify_step":
            kw["synthetic_verify"] = True
        elif name == "split_head":
            kw["split_head"] = True
        elif name == "fine_indices":
            md.fine_logits_indices = torch.zeros(1)
        elif name == "synthetic_output":
            md.synthetic_output = torch.zeros(1)
        elif name == "md_synthetic_verify":
            md.synthetic_verify = object()
        elif name == "drafts_not_filled":
            md.draft_token_ids = None
        elif name == "short_draft":
            md.draft_lengths_cpu = np.array([K, K - 1, K])
        elif name == "all_greedy":
            r.input_batch.all_greedy = True
        elif name == "keyed_off":
            monkeypatch.delenv("TPU_SAMPLER_KEYED_RNG")
        elif name == "no_sampler":
            r.rejection_sampler = None
        elif name == "keyed_row_split":
            monkeypatch.setenv("TPU_SAMPLER_KEYED_ROW_SPLIT", "1")
            monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "8")
            r.rejection_sampler.verify_row_split = (0, 8)
        elif name == "glue_fusion_off":
            monkeypatch.delenv("TPU_SPEC_GLUE_FUSION")
        elif name == "rows_past_rejected_len":
            r.num_reqs_paddings = [1, 2]
        elif name == "fold_off":
            monkeypatch.delenv("TPU_DSPARK_DRAFT_GLUE_FOLD")
        elif name == "position_override":
            kw["attn_ctx"] = SimpleNamespace(
                position_ids_override=torch.zeros(1), seq_lens=torch.zeros(1)
            )
        elif name == "structured_output":
            kw["scheduler_output"].has_structured_output_requests = True
        elif name == "logprobs":
            r.input_batch.max_num_logprobs = 0
        elif name == "min_tokens":
            r._min_tokens = {"r0": 1}
        elif name == "pd_producer":
            r._is_dspark_pd_producer = True
        elif name == "stage3_fence":
            r._fence_spec_kv_under_token_copy = True
        elif name == "mamba":
            r.mamba_slot_read_offsets = torch.zeros(1)
        elif name == "dp_lockstep":
            r._dp_lockstep_enabled = lambda: True
        elif name == "head_dump":
            r._lm_head_dump = object()
        elif name == "flag_off":
            monkeypatch.delenv("TPU_SPEC_FUSED_POST_BACKBONE")
        else:
            raise KeyError(name)

    return run


DISQUALIFIERS = [
    "flag_off", "not_warmed", "async_off", "not_last_pp_stage", "pooling",
    "no_async_drafter", "mtp_prefill_only", "not_dflash", "confidence_head",
    "replicated_drafter", "two_chunks", "no_spec_md", "top_tokens",
    "synthetic_verify_step", "split_head", "fine_indices", "synthetic_output",
    "md_synthetic_verify", "drafts_not_filled", "short_draft", "all_greedy",
    "keyed_off", "no_sampler", "keyed_row_split", "glue_fusion_off",
    "rows_past_rejected_len", "fold_off", "position_override",
    "structured_output", "logprobs", "min_tokens", "pd_producer",
    "stage3_fence", "mamba", "dp_lockstep", "head_dump",
]


def _eligible(r, kw):
    return TPUModelRunner._fused_post_eligible(
        r,
        kw["scheduler_output"],
        kw["md"],
        kw["num_chunks"],
        NUM_REQS,
        kw["attn_ctx"],
        kw.get("top_tokens", False),
        kw.get("synthetic_verify", False),
        kw.get("split_head", False),
    )


def _base_kw(md, chunk):
    return {
        "scheduler_output": SimpleNamespace(has_structured_output_requests=False),
        "md": md,
        "num_chunks": 1,
        "attn_ctx": chunk.attn_ctx,
    }


def test_eligible_at_the_c16_decode_step(env):
    _, _, md, chunk = _step_inputs()
    assert _eligible(_eligible_runner(), _base_kw(md, chunk))


@pytest.mark.parametrize("name", DISQUALIFIERS)
def test_each_disqualifier_falls_back(env, name):
    _, _, md, chunk = _step_inputs()
    r = _eligible_runner()
    kw = _base_kw(md, chunk)
    _flip(name)(env, r, md, kw)
    assert not _eligible(r, kw)


# --- (4) the fused body equals today's call sequence --------------------------


def _fused_args(r, hidden, logits_indices, md, chunk, counter):
    d = r.drafter
    aux, positions, md_tuple = d.fused_context_kv_args(chunk)
    padded_len, buf, _ = d.fused_draft_host_prep(chunk, BLOCK)
    temps, top_k, top_p = _params()
    ctx = chunk.attn_ctx
    return (
        hidden, logits_indices, md.bonus_logits_indices, md.target_logits_indices,
        md.draft_token_ids, md.draft_lengths, md.segment_ids, md.group_indices,
        temps, top_k, top_p, counter, None, aux, positions, md_tuple,
        buf,
        K, False, 0, True, False, BLOCK, padded_len, d.mask_token_id,
        INVALID_TOKEN_ID, md.draft_lengths.shape[0], SRC_LEN, REJECTED_LEN,
    )


def _sequence(r, hidden, logits_indices, md, chunk, counter):
    """Today's six calls, in order, through their compiled entry points
    (run eagerly on CPU)."""
    d = r.drafter
    temps, top_k, top_p = _params()
    with torch.compiler.set_stance("force_eager"):
        logits = _head(r, hidden, logits_indices)
        bonus_logits, target_logits = TPUModelRunner.spec_gather_bonus_and_target_logits(
            r, logits, md.bonus_logits_indices, md.target_logits_indices
        )
        out, counter = rs.random_rejection_sample_keyed(
            md.draft_token_ids, target_logits, bonus_logits, md.draft_lengths,
            md.segment_ids, md.group_indices, K, temps, top_k, top_p, counter,
            None, False, 0, True, False,
        )
        d._update_draft_kv_cache_from_target(chunk)
        drafts, _ = d._folded_draft_step(chunk, out, chunk.draft_lengths, BLOCK)
        from vllm_torchtpu.runner.tpu_runner_async_output import spec_substitution_glue

        src, rej = spec_substitution_glue(
            out, drafts, md.draft_lengths, out.shape[0], None, SRC_LEN, REJECTED_LEN
        )
    return out, counter, drafts, src, rej


def _without_drafts(seq):
    """`_sequence`'s outputs as the fused program returns them: its drafts
    reach the host inside the substitution source only."""
    out, counter, _, src, rej = seq
    return out, counter, src, rej


def _compare(got, want, buf_got, buf_want, cache_got, cache_want):
    names = ("out", "counter", "src", "rejected")
    assert len(got) == len(want) == len(names)
    for name, a, b in zip(names, got, want):
        assert a.dtype == b.dtype and torch.equal(a, b), name
    assert torch.equal(buf_got, buf_want)
    assert torch.equal(cache_got, cache_want)


@pytest.mark.parametrize("mode", ["eager", "aot_eager"])
@pytest.mark.parametrize("seed", [0, 1])
def test_fused_body_equals_the_sequence(env, mode, seed):
    hidden, logits_indices, md, chunk = _step_inputs(seed)
    ref = _runner([], seed)
    want = _without_drafts(
        _sequence(ref, hidden, logits_indices, md, chunk, torch.tensor(5, dtype=torch.int32))
    )
    assert ref.drafter.calls == ["ctx_kv", "contexts", "draft"]

    r = _runner([], seed)
    fn = T._uncompiled(TPUModelRunner._fused_post_backbone)
    if mode == "aot_eager":
        torch._dynamo.reset()
        fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
    args = _fused_args(r, hidden, logits_indices, md, chunk, torch.tensor(5, dtype=torch.int32))
    got = fn(r, *args)
    assert int(got[1]) == 6  # counter + 1, as the keyed program
    _compare(
        got, want, r.drafter._fold_seq_lens[RP], ref.drafter._fold_seq_lens[RP],
        r.drafter.cache, ref.drafter.cache,
    )
    torch._dynamo.reset()


def test_fused_body_is_one_graph(env):
    from torch._dynamo.testing import CompileCounterWithBackend

    hidden, logits_indices, md, chunk = _step_inputs()
    r = _runner([])
    counter = CompileCounterWithBackend("aot_eager")
    torch._dynamo.reset()
    fn = torch.compile(
        T._uncompiled(TPUModelRunner._fused_post_backbone), backend=counter, fullgraph=True
    )
    args = _fused_args(r, hidden, logits_indices, md, chunk, torch.tensor(5, dtype=torch.int32))
    fn(r, *args)
    assert counter.frame_count == 1 and counter.op_count > 0
    torch._dynamo.reset()


@pytest.mark.parametrize("fault", ["skip_seq_copy", "draft_before_write", "stale_counter"])
def test_fused_body_fault_controls(env, fault):
    """Each fault is caught by the comparison: the seq_lens buffer write
    skipped, the draft reading the cache before the context write, the
    keyed verify fed the counter before the previous step's rebind."""
    hidden, logits_indices, md, chunk = _step_inputs(3)
    ref = _runner([], 3)
    want = _without_drafts(
        _sequence(ref, hidden, logits_indices, md, chunk, torch.tensor(5, dtype=torch.int32))
    )
    r = _runner([], 3)
    counter = torch.tensor(5, dtype=torch.int32)
    if fault == "skip_seq_copy":
        r.drafter.skip_seq_copy = True
    elif fault == "draft_before_write":
        head, gather, kv, fold = r._fused_post_bodies
        pending = []

        def kv_later(d, *a):
            pending.append(a)

        def fold_then_kv(d, *a):
            res = fold(d, *a)
            kv(d, *pending.pop())
            return res

        r._fused_post_bodies = (head, gather, kv_later, fold_then_kv)
    else:
        counter = torch.tensor(4, dtype=torch.int32)
    args = _fused_args(r, hidden, logits_indices, md, chunk, counter)
    got = T._uncompiled(TPUModelRunner._fused_post_backbone)(r, *args)
    with pytest.raises(AssertionError):
        _compare(
            got, want, r.drafter._fold_seq_lens[RP], ref.drafter._fold_seq_lens[RP],
            r.drafter.cache, ref.drafter.cache,
        )


def test_output_swap_is_caught(env):
    """Negative control on the glue's inputs: drafts and tokens swapped."""
    hidden, logits_indices, md, chunk = _step_inputs(2)
    ref = _runner([], 2)
    out, _, drafts, src, rej = _sequence(
        ref, hidden, logits_indices, md, chunk, torch.tensor(5, dtype=torch.int32)
    )
    bad_src, _ = _spec_substitution_glue_impl(
        drafts.to(out.dtype), out[:, :K].to(drafts.dtype), md.draft_lengths,
        out.shape[0], None, SRC_LEN, REJECTED_LEN,
    )
    assert not torch.equal(bad_src, src)


# --- (3) host bookkeeping under the flag equals today's -----------------------


def _two_steps(fused, env, stale_counter=False):
    calls = []
    r = _runner(calls)
    snaps = []
    for step in range(2):
        before = r._synthetic_rng_counter
        out = _run(r, _state(r, fused, seed=step), calls)
        if stale_counter and step == 0:
            r._synthetic_rng_counter = before  # the rebind skipped
        snaps.append(_snapshot(r, out))
        calls.append("|")
    return snaps, calls


def test_host_bookkeeping_equals_todays(env):
    want, calls_off = _two_steps(False, env)
    got, calls_on = _two_steps(True, env)
    for a, b in zip(got, want):
        _equal(a, b)
    step_on = calls_on[: calls_on.index("|")]
    step_off = calls_off[: calls_off.index("|")]
    # Today: keyed program, D2H, rollback, drafter, KV connector, placeholders.
    assert step_off == [
        "compiled:random_rejection_sample_keyed", "mamba", "d2h", "modify_prev",
        "propose", "ctx_kv", "contexts", "draft", "kv_save", "kv_finished",
        "placeholder",
    ]
    # Fused: one launch (the drafter inside it, after the host prep), then
    # the host steps in their order.
    assert step_on == [
        "contexts", "compiled:fused_post_backbone", "ctx_kv", "draft", "mamba",
        "d2h", "modify_prev", "kv_save", "kv_finished", "placeholder",
    ]
    assert sum(c.startswith("compiled:") for c in step_on) == 1


def test_host_bookkeeping_catches_a_skipped_counter_rebind(env):
    want, _ = _two_steps(False, env)
    got, _ = _two_steps(True, env, stale_counter=True)
    _equal(got[0], {**want[0], "counter": got[0]["counter"]})
    with pytest.raises(AssertionError):
        _equal(got[1], want[1])


def test_grammar_or_min_tokens_step_falls_back_to_the_head(env):
    """A fused-head state that sample_tokens cannot take (grammar output)
    runs the head now and today's path: the same tokens."""
    want, _ = _two_steps(False, env)
    calls = []
    r = _runner(calls)
    st = _state(r, True)
    seen = []

    def head_now(hidden, indices):
        seen.append(1)
        return _head(r, hidden, indices)

    r.compute_selected_logits = head_now
    r.execute_model_state = st
    r.structured_decoding_manager = SimpleNamespace(
        mask_spec_logits=lambda target, bonus, *a: (target, bonus)
    )
    with (
        patch.object(T, "has_kv_transfer_group", return_value=False),
        patch.object(AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy(calls)),
        torch.compiler.set_stance("force_eager"),
    ):
        out = TPUModelRunner._sample_tokens(r, SimpleNamespace())
    assert seen == [1]
    assert "compiled:fused_post_backbone" not in calls
    assert st.fused_post is None
    _equal(_snapshot(r, out), want[0])


# --- warm-up keys --------------------------------------------------------------


def test_warm_keys_cover_every_request_count(env):
    calls = []
    r = _runner(calls)
    r.num_tokens_paddings = [16, 32, 64, 128]
    r.num_reqs_paddings = [1, 2, 4, 8, 16]
    r.max_num_reqs = 16
    r._spec_verify_coarse_pad = False
    r._verify_rows_split = lambda rows: False
    r.drafter._max_chunk_reqs = lambda: 16
    r.drafter._get_padded_len = lambda n: max(16, 1 << (n - 1).bit_length())
    keys = TPUModelRunner._fused_post_warm_keys(r)
    assert len(set(keys)) == len(keys)
    for n in range(1, 17):
        tokens = T._get_padded_token_len(r.num_tokens_paddings, n * (1 + K))
        rp = T._get_padded_num_reqs_with_upper_limit(n, r.max_num_reqs)
        assert (tokens, tokens, rp, r.drafter._get_padded_len(n * BLOCK)) in keys, n
    # Fault control: rows past the glue's rejected length are not warmed.
    r.num_reqs_paddings = [1, 2, 4, 8]
    assert all(rp <= 8 for _, _, rp, _ in TPUModelRunner._fused_post_warm_keys(r))


# --- (5) TPU_DRAFT_PAIR_COLLECTIVE_ID -------------------------------------------


def _pallas_collective_ids(fn, *args):
    import jax

    jaxpr = jax.make_jaxpr(fn)(*args)
    ids = []
    for eqn in jaxpr.jaxpr.eqns:
        if eqn.primitive.name == "pallas_call":
            params = eqn.params["compiler_params"]
            ids.append(
                params["mosaic_tpu"]["collective_id"]
                if isinstance(params, dict)
                else params.collective_id
            )
    return ids


@pytest.mark.parametrize("value,want", [(None, 0), ("0", 0), ("6", 6)])
def test_pair_collective_id_env(monkeypatch, value, want):
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.collectives import pair_lse_merge as plm

    if value is None:
        monkeypatch.delenv("TPU_DRAFT_PAIR_COLLECTIVE_ID", raising=False)
    else:
        monkeypatch.setenv("TPU_DRAFT_PAIR_COLLECTIVE_ID", value)
    assert plm.collective_id() == want
    out = jnp.zeros((8, 16, 128), jnp.bfloat16)
    lse = jnp.zeros((8, 16), jnp.float32)
    meta = jnp.zeros((2,), jnp.int32)
    # A fresh function per trace: jax caches a function's traces, and the
    # id is read when the kernel is built.
    assert _pallas_collective_ids(
        lambda *a: plm.exchange(*a), out, lse, meta
    ) == [want]

    # exchange_block: 2 requests x 4-row query blocks.
    q_block, reqs = 4, 2
    t = q_block * reqs
    blk_lse = jnp.zeros((reqs, 1, q_block * 16), jnp.float32)
    q = jnp.zeros((t, 8, 128), jnp.bfloat16)
    kv = jnp.zeros((t, 1, 128), jnp.bfloat16)

    def block(o, ls, m, qq, k, v):
        return plm.exchange_block(
            o, ls, m, qq, k, v, q_block=q_block, sm_scale=1.0, causal=True
        )

    assert _pallas_collective_ids(block, out, blk_lse, meta, q, kv, kv) == [want]
    # Fault control: the default id is not the configured one.
    if want != 0:
        assert plm.COLLECTIVE_ID != want


def test_fused_post_tally_counts_and_logs(caplog):
    """The fused / fallback tally: counts every decision, returns it unchanged, logs the split periodically."""
    import logging

    from vllm_torchtpu.runner import tpu_runner as tr

    r = tr.TPUModelRunner.__new__(tr.TPUModelRunner)
    r._FUSED_POST_TALLY_EVERY = 4
    with caplog.at_level(logging.INFO):
        out = [r._fused_post_tally(v) for v in (True, False, True, True)]
    assert out == [True, False, True, True]
    assert r._fused_post_counts == [4, 3]
    assert any("fused 3 / 4" in m and "fallback 25.0%" in m for m in caplog.messages)


# --- (6) warm-up and served calls key one compiled program ---------------------
#
# A served step's draft metadata carries the chunk context's query start locs
# and seq_lens (`AttentionMetadataBuilder.build`). When `_fused_post_launch`
# also passed those context tensors, the program received one tensor twice;
# the warm-up's dummies were distinct tensors, so Dynamo's no-aliasing guard
# failed on the first served step of each token bucket and recompiled
# `_fused_post_backbone` mid-serving (c16 perf: 3 recompiles, ~18 s each).


def _tensor_ids(obj, out):
    """Ids of every tensor in ``obj``: tensors, lists/tuples of them and the
    tensor attributes of metadata objects (what Dynamo guards on)."""
    if isinstance(obj, torch.Tensor):
        out.append(id(obj))
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            _tensor_ids(x, out)
    elif hasattr(obj, "__dict__") and not callable(obj):
        for x in vars(obj).values():
            if isinstance(x, torch.Tensor):
                out.append(id(x))
    return out


def _launch_args(r, state):
    captured = []

    def compiled_call(name, fn, *args):
        captured.append(args)
        return fn(*args)

    r._compiled_call = compiled_call
    r._sample_compiled_call = compiled_call
    with torch.compiler.set_stance("force_eager"):
        TPUModelRunner._fused_post_launch(r, state)
    (args,) = captured
    return args


def test_fused_launch_passes_no_tensor_twice(env):
    r = _runner([])
    state = _state(r, fused=True)
    args = _launch_args(r, state)
    ids = _tensor_ids(list(args), [])
    assert len(ids) > 0
    # Each served metadata object is passed once per layer (the same object);
    # count distinct objects' tensors, then demand no tensor arrives twice.
    seen, dup = set(), []
    for a in args:
        group = []
        if isinstance(a, tuple) and a and not isinstance(a[0], torch.Tensor):
            for md in dict.fromkeys(id(m) for m in a):
                obj = next(m for m in a if id(m) == md)
                group.extend(_tensor_ids(obj, []))
        else:
            group.extend(_tensor_ids(a, []))
        for t in group:
            if t in seen:
                dup.append(t)
            seen.add(t)
    assert dup == []
    # Fault control: the old call, which passed the context's query start
    # locs and seq_lens next to the draft metadata, is caught.
    ctx = state.draft_chunks[0].attn_ctx
    md_ids = set(_tensor_ids(state.draft_chunks[0].attn_metadata, []))
    assert id(ctx.query_start_loc) in md_ids and id(ctx.seq_lens) in md_ids
    assert id(ctx.request_distribution) in md_ids


def test_fused_launch_notes_its_sampler_variant(env):
    """`_fused_post_launch` records the step's sampler variant, which logs a
    variant the fused warm-up did not compile (`_real_verify_variants`)."""
    r = _runner([])
    noted = []
    r._note_real_verify_variant = lambda *a: noted.append(a)
    args = _launch_args(r, _state(r, fused=True))
    assert noted == [(0, True, False)] and tuple(args[19:22]) == noted[0]


def test_fused_launch_compiles_under_its_xla_options(env, monkeypatch):
    """TPU_SPEC_FUSED_POST_XLA_OPTIONS: the fused launch runs inside the XLA
    options of its step's token count (a compile it triggers takes them)."""
    import contextlib

    active, seen = [], []

    @contextlib.contextmanager
    def options_ctx(options):
        active.append(options)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(T, "xla_options_context", options_ctx)
    r = _runner([])
    state = _state(r, fused=True)
    tokens = state.fused_post.hidden_states.shape[0]
    monkeypatch.setenv("TPU_SPEC_FUSED_POST_XLA_OPTIONS", f"{tokens}:xla_a=false")

    def compiled_call(name, fn, *args):
        seen.append(list(active))
        return fn(*args)

    r._compiled_call = compiled_call
    with torch.compiler.set_stance("force_eager"):
        TPUModelRunner._fused_post_launch(r, state)
    assert seen == [[{"xla_a": "false"}]]


def _warm_style(md_tuple):
    """The warm-up's draft metadata: the same shapes, its own tensors (as
    `DFlashProposer._dummy_kv_update_inputs` builds)."""
    md = md_tuple[0]
    fresh = SimpleNamespace(
        query_start_loc=torch.zeros_like(md.query_start_loc),
        seq_lens=torch.zeros_like(md.seq_lens),
        request_distribution=torch.zeros_like(md.request_distribution),
    )
    return tuple([fresh] * len(md_tuple))


def test_warm_and_served_inputs_share_one_graph(env):
    from torch._dynamo.testing import CompileCounterWithBackend

    hidden, logits_indices, md, chunk = _step_inputs()
    r = _runner([])
    counter = CompileCounterWithBackend("aot_eager")
    torch._dynamo.reset()
    fn = torch.compile(
        T._uncompiled(TPUModelRunner._fused_post_backbone),
        backend=counter,
        fullgraph=True,
    )
    served = _fused_args(
        r, hidden, logits_indices, md, chunk, torch.tensor(5, dtype=torch.int32)
    )
    md_pos = next(
        i
        for i, a in enumerate(served)
        if isinstance(a, tuple) and a and isinstance(a[0], SimpleNamespace)
    )
    warm = list(served)
    warm[md_pos] = _warm_style(served[md_pos])
    fn(r, *warm)
    r.drafter.calls.clear()  # the stand-ins' call log is guarded state
    fn(r, *served)
    assert counter.frame_count == 1
    torch._dynamo.reset()


def test_aliased_extra_argument_recompiles():
    """Fault control of the test above: a program that also takes the
    metadata's query start locs as an argument compiles once on distinct
    warm-up tensors and again on the served (aliased) call."""
    from torch._dynamo.testing import CompileCounterWithBackend

    def body(md_tuple, qsl, seq_lens):
        return md_tuple[0].query_start_loc.sum() + qsl.sum() + seq_lens.sum()

    counter = CompileCounterWithBackend("aot_eager")
    torch._dynamo.reset()
    fn = torch.compile(body, backend=counter, fullgraph=True)
    qsl = torch.tensor([0, 4, 8], dtype=torch.int32)
    sl = torch.tensor([4, 4], dtype=torch.int32)
    md = SimpleNamespace(query_start_loc=qsl, seq_lens=sl)
    fn((SimpleNamespace(query_start_loc=qsl.clone(), seq_lens=sl.clone()),), qsl, sl)
    fn((md,), qsl, sl)
    assert counter.frame_count == 2
    torch._dynamo.reset()


def _warm_verify_call(r, served, verify):
    """``served`` with the warm-up's verify arguments and draft metadata."""
    md_pos = next(
        i
        for i, a in enumerate(served)
        if isinstance(a, tuple) and a and isinstance(a[0], SimpleNamespace)
    )
    warm = list(served)
    warm[md_pos] = _warm_style(served[md_pos])
    warm[:5] = [
        verify.hidden_states,
        verify.logits_indices,
        verify.bonus_logits_indices,
        verify.target_logits_indices,
        verify.draft_token_ids,
    ]
    warm[5] = torch.zeros_like(served[5])  # dummy_fold_inputs' draft_lengths
    warm[6:11] = [
        verify.segment_ids,
        verify.group_indices,
        verify.req_temperatures,
        verify.req_top_k,
        verify.req_top_p,
    ]
    return warm


@pytest.mark.parametrize("aliased", [False, True])
def test_warm_verify_args_share_the_served_graph(env, aliased):
    """The warm-up's verify arguments (`_fused_post_warm_verify_args`) key
    the program a served step runs. Fault control: the old warm-up, which
    passed one index tensor as logits, target and group indices and draft
    ids, compiles a second program on the served call."""
    from torch._dynamo.testing import CompileCounterWithBackend

    hidden, logits_indices, md, chunk = _step_inputs()
    r = _runner([])
    r._hidden_states_dtype = hidden.dtype
    counter = CompileCounterWithBackend("aot_eager")
    torch._dynamo.reset()
    fn = torch.compile(
        T._uncompiled(TPUModelRunner._fused_post_backbone),
        backend=counter,
        fullgraph=True,
    )
    served = _fused_args(
        r, hidden, logits_indices, md, chunk, torch.tensor(5, dtype=torch.int32)
    )
    verify = TPUModelRunner._fused_post_warm_verify_args(
        r, TOKENS, TOKENS, RP, HIDDEN, torch.float32
    )
    if aliased:
        idx = verify.logits_indices
        verify.target_logits_indices = verify.draft_token_ids = idx
        verify.group_indices = idx
    fn(r, *_warm_verify_call(r, served, verify))
    r.drafter.calls.clear()  # the stand-ins' call log is guarded state
    fn(r, *served)
    assert counter.frame_count == (2 if aliased else 1)
    torch._dynamo.reset()


# --- (7) the warm-up's draft block-table geometry covers the served one -------


C16_K = 7
C16_WIDTH = 4096  # rank-local draft block-table width per request (mocked)


def _c16_runner():
    """The c16 served shapes the fused path keys on: K=7 (draft block 8),
    16 requests, the token buckets of the served argv, the split-head verify
    from 32 rows (TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS=32), max-model-len
    geometry only (no VLLM_TPU_MOST_MODEL_LEN)."""
    r = _runner([])
    r.speculative_config = SimpleNamespace(
        num_speculative_tokens=C16_K, draft_tensor_parallel_size=8, method="dspark"
    )
    r.num_tokens_paddings = [4, 8, 16, 24, 32, 40, 48, 64, 80, 96, 128, 256, 384, 512]
    r.num_reqs_paddings = [8, 16]
    r.max_num_reqs = 16
    r.num_reqs_max_model_len = 16
    r.num_reqs_most_model_len = None
    r.most_model_len = None
    r.seq_lens_cpu = torch.zeros(1, dtype=torch.int32)
    r._spec_verify_coarse_pad = False
    r._verify_rows_split = lambda rows: rows >= 32
    r.input_batch.block_table = {0: SimpleNamespace(max_num_blocks_per_req=C16_WIDTH)}
    d = object.__new__(DFlashProposer)
    d.runner = r
    d.speculative_config = r.speculative_config
    d._fold_seq_lens = {}
    d._static_attn_tensors_cache = {}
    r.drafter = r._async_drafter = d
    return r, d


def _record_geometries(d):
    from vllm_torchtpu.layers.core.attention_metadata import (
        AttentionMetadataBuilder,
    )

    seen = []

    def build(**kw):
        ctx = SimpleNamespace(use_max_model_len=kw["use_max_model_len"])
        builder = SimpleNamespace(runner=d.runner, kv_cache_group_id=0)
        _, width = AttentionMetadataBuilder._block_table_geometry(builder, ctx)
        seen.append(kw["padded_num_reqs"] * width)
        return {}

    d._build_attn_metadata_for_draft = build
    return seen


def test_warm_geometry_covers_c16_served_geometry(env):
    env.setenv("TPU_SAMPLER_KEYED_ROW_SPLIT", "1")
    r, d = _c16_runner()
    assert d.block_size == C16_K + 1
    keys = TPUModelRunner._fused_post_warm_keys(r)
    # The fused buckets at c16: 1..3 requests (T8/16/24); 4+ take the
    # split-head verify (32+ rows).
    assert [k[0] for k in keys] == [8, 16, 24]

    warm = _record_geometries(d)
    for _, _, padded_num_reqs, padded_len in keys:
        with patch.object(T.token_padding, "mark_padding"):
            d.dummy_fold_inputs(padded_len, padded_num_reqs, True)

    def served_sizes(num_reqs_list):
        served = _record_geometries(d)
        for n in num_reqs_list:
            chunk = SimpleNamespace(
                num_reqs=n,
                start_index=0,
                attn_ctx=SimpleNamespace(
                    use_max_model_len=True, position_ids_override=None
                ),
            )
            padded_len = d._get_padded_len(n * d.block_size)
            d._build_draft_attn_metadata(chunk, padded_len, torch.zeros(1))
        return served

    served = served_sizes([1, 2, 3])
    assert served == [4096, 8192, 12288]
    assert set(served) <= set(warm)
    # Fault control: a 4-request step (not fused, not warmed here) is caught.
    assert not set(served_sizes([4])) <= set(warm)


# --- TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS ------------------------------------


def test_max_tokens_declared_and_off_by_default(monkeypatch):
    monkeypatch.delenv("TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS", raising=False)
    assert "TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS" in envs.environment_variables
    assert envs.TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS == 0
    # 0: no cap at any step size.
    assert not T._fused_post_over_cap(10_000, C16_K)


@pytest.mark.parametrize(
    "cap,num_reqs,over",
    [(16, 1, False), (16, 2, False), (16, 3, True), (24, 3, False), (24, 4, True)],
)
def test_max_tokens_cap_at_c16_k(monkeypatch, cap, num_reqs, over):
    # K = 7: T = 8 x requests; cap 16 keeps T8 / T16 fused, T24+ unfused.
    monkeypatch.setenv("TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS", str(cap))
    assert T._fused_post_over_cap(num_reqs, C16_K) is over


@pytest.mark.parametrize("cap,want", [(0, True), (NUM_REQS * BLOCK, True),
                                      (NUM_REQS * BLOCK - 1, False)])
def test_max_tokens_gates_eligibility(env, cap, want):
    env.setenv("TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS", str(cap))
    _, _, md, chunk = _step_inputs()
    assert _eligible(_eligible_runner(), _base_kw(md, chunk)) is want


def test_max_tokens_trims_warm_keys(env):
    calls = []
    r = _runner(calls)
    r.num_tokens_paddings = [16, 32, 64, 128]
    r.num_reqs_paddings = [1, 2, 4, 8, 16]
    r.max_num_reqs = 16
    r._spec_verify_coarse_pad = False
    r._verify_rows_split = lambda rows: False
    r.drafter._max_chunk_reqs = lambda: 16
    r.drafter._get_padded_len = lambda n: max(16, 1 << (n - 1).bit_length())
    full = TPUModelRunner._fused_post_warm_keys(r)
    env.setenv("TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS", str(4 * BLOCK))
    capped = TPUModelRunner._fused_post_warm_keys(r)
    want = []
    for n in range(1, 5):
        tokens = T._get_padded_token_len(r.num_tokens_paddings, n * BLOCK)
        rp = T._get_padded_num_reqs_with_upper_limit(n, r.max_num_reqs)
        key = (tokens, tokens, rp, r.drafter._get_padded_len(n * BLOCK))
        if key not in want:
            want.append(key)
    assert capped == want
    # Fault control: the cap removed keys that the uncapped warm-up has.
    assert len(capped) < len(full) and set(capped) < set(full)


# --- (7) fallback reasons: the tally names the check that held each step ------

REASONS = {
    "flag_off": "off", "not_warmed": "unwarmed",
    **dict.fromkeys(["async_off", "not_last_pp_stage", "pooling", "no_async_drafter",
                     "mtp_prefill_only"], "sched"),
    **dict.fromkeys(["not_dflash", "confidence_head", "replicated_drafter"], "drafter"),
    **dict.fromkeys(["two_chunks", "no_spec_md"], "chunks"),
    **dict.fromkeys(["top_tokens", "synthetic_verify_step", "split_head"], "mode"),
    **dict.fromkeys(["fine_indices", "synthetic_output", "md_synthetic_verify",
                     "drafts_not_filled"], "md"),
    "short_draft": "draft_len", "all_greedy": "greedy",
    **dict.fromkeys(["keyed_off", "no_sampler"], "keyed"),
    "keyed_row_split": "row_split",
    **dict.fromkeys(["glue_fusion_off", "rows_past_rejected_len"], "glue"),
    # dp_lockstep also stops the drafter's fold, the earlier check.
    **dict.fromkeys(["fold_off", "position_override", "dp_lockstep"], "fold"),
    **dict.fromkeys(["structured_output", "logprobs", "min_tokens"], "features"),
    **dict.fromkeys(["pd_producer", "stage3_fence", "mamba", "head_dump"],
                    "misc"),
}


def test_reason_table_covers_every_disqualifier():
    assert set(REASONS) == set(DISQUALIFIERS)


@pytest.mark.parametrize("name", DISQUALIFIERS)
def test_each_disqualifier_names_its_reason(env, name):
    _, _, md, chunk = _step_inputs()
    r = _eligible_runner()
    kw = _base_kw(md, chunk)
    _flip(name)(env, r, md, kw)
    assert not _eligible(r, kw)
    assert r._fused_post_last_reason == REASONS[name]


def test_eligible_step_has_no_reason(env):
    _, _, md, chunk = _step_inputs()
    r = _eligible_runner()
    assert _eligible(r, _base_kw(md, chunk))
    assert r._fused_post_last_reason is None


def test_fused_post_tally_logs_reasons(caplog):
    """Fallbacks are counted per reason (the last `_fused_post_eligible`
    verdict, or a split-head step) and the periodic line lists them, most
    frequent first; fused steps add no reason."""
    import logging

    from vllm_torchtpu.runner import tpu_runner as tr

    r = tr.TPUModelRunner.__new__(tr.TPUModelRunner)
    r._FUSED_POST_TALLY_EVERY = 5
    seq = [
        ("split_head", False),
        ("greedy", False),
        (None, True),
        ("split_head", False),
        ("split_head", False),
    ]
    with caplog.at_level(logging.INFO):
        for reason, fused in seq:
            r._fused_post_last_reason = reason
            r._fused_post_tally(fused)
    assert r._fused_post_reasons == {"split_head": 3, "greedy": 1}
    assert any("fused 1 / 5" in m and "reasons {'split_head': 3, 'greedy': 1}" in m
               for m in caplog.messages)


# --- (9) TPU_SPEC_FUSED_POST_SPLIT_HEAD: row-split verify steps ----------

SPLIT_TP = 4  # TOKENS=16 verify rows -> 4 per rank; RP=4 bonus rows -> 1
SPLIT_ENV = {
    "TPU_SPEC_FUSED_POST_SPLIT_HEAD": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT_HEAD": "1",
    "TPU_SAMPLER_KEYED_ROW_SPLIT": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS": "8",
}
_SPLIT_RUNNER_FNS = (
    "_fused_post_split_rows",
    "_fused_post_split_consts",
    "_verify_rows_split",
    "_verify_bonus_split",
    "_sample_split_verify",
    "_verify_split_logits",
)


@pytest.fixture
def split_env(env):
    for k, v in SPLIT_ENV.items():
        env.setenv(k, v)
    yield env


def _split_sampler(rank):
    sampler = SimpleNamespace(
        synthetic_mode=False,
        synthetic_conditional_rates=None,
        verify_row_split=(torch.tensor([rank], dtype=torch.int32), SPLIT_TP),
    )
    sampler._row_split_args = rs.RejectionSampler._row_split_args.__get__(sampler)
    return sampler


def _split_head_standin(rank_of):
    """`compute_verify_logits_split`'s stand-in (its all-to-all needs a TP
    group): the gathered head's rows, then this rank's block of the target
    rows (and of the bonus rows under ``split_bonus``)."""

    def split_head(self, hidden, logits_indices, bonus_idx, target_idx, split_bonus):
        rank = rank_of()
        logits = _head(self, hidden, logits_indices)
        bonus = torch.index_select(logits, 0, bonus_idx)
        target = torch.index_select(logits, 0, target_idx)
        per = target.shape[0] // SPLIT_TP
        block = target[rank * per : (rank + 1) * per]
        if split_bonus:
            b = bonus.shape[0] // SPLIT_TP
            bonus = bonus[rank * b : (rank + 1) * b]
        return bonus, block

    return split_head


def _split_runner(rank, rank_of, seed=0):
    r = _runner([], seed)
    r.rejection_sampler = _split_sampler(rank)
    r._spec_glue_logged = set()
    for name in _SPLIT_RUNNER_FNS:
        setattr(r, name, getattr(TPUModelRunner, name).__get__(r))
    r._fused_post_split_head = _split_head_standin(rank_of)

    def compute_verify_logits_split(hidden, li, bi, ti, split_bonus):
        return r._fused_post_split_head(r, hidden, li, bi, ti, split_bonus)

    r.compute_verify_logits_split = compute_verify_logits_split
    return r


def _tp_emulated(run_rank):
    """Every rank's result of ``run_rank(rank, rank_of)`` with
    `tp_all_gather` emulated in two passes (record each rank's words, then
    hand every rank their rank-ordered concatenation), as tests/spec_decode
    do."""
    from vllm_torchtpu.distributed import pallas_all_reduce

    words, current = {}, {}

    def record(x, dim=0):
        words.setdefault(current["rank"], []).append(x.clone())
        current["n"] += 1
        return torch.cat([x] * SPLIT_TP, dim=dim)

    def gather(x, dim=0):
        i = current["n"]
        current["n"] += 1
        return torch.cat([words[r][i] for r in range(SPLIT_TP)], dim=dim)

    outs = []
    for stub in (record, gather):
        outs = []
        with patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for rank in range(SPLIT_TP):
                current["rank"], current["n"] = rank, 0
                outs.append(run_rank(rank, lambda: current["rank"]))
    return outs


def test_split_flag_declared_and_off_by_default(monkeypatch):
    monkeypatch.delenv("TPU_SPEC_FUSED_POST_SPLIT_HEAD", raising=False)
    assert "TPU_SPEC_FUSED_POST_SPLIT_HEAD" in envs.environment_variables
    assert envs.TPU_SPEC_FUSED_POST_SPLIT_HEAD is False


def _split_eligible_runner():
    r = _eligible_runner()
    r.rejection_sampler = _split_sampler(0)
    r.rejection_sampler.verify_row_split = (0, 8)
    r._fused_post_split_rows = TPUModelRunner._fused_post_split_rows.__get__(r)
    return r


def _split_eligible(r, kw):
    return TPUModelRunner._fused_post_eligible(
        r,
        kw["scheduler_output"],
        kw["md"],
        kw["num_chunks"],
        NUM_REQS,
        kw["attn_ctx"],
        split_rows=True,
    )


def test_split_rows_step_is_eligible_with_the_flag(split_env):
    _, _, md, chunk = _step_inputs()
    kw = _base_kw(md, chunk)
    r = _split_eligible_runner()
    assert _split_eligible(r, kw)
    # Without split_rows (a gathered head) the row-split verify is refused.
    assert not _eligible(r, kw)


@pytest.mark.parametrize(
    "off", ["flag", "split_head_env", "keyed_row_split", "coarse_pad", "rows"]
)
def test_split_rows_step_is_refused_without_its_prerequisites(split_env, off):
    _, _, md, chunk = _step_inputs()
    kw = _base_kw(md, chunk)
    r = _split_eligible_runner()
    if off == "flag":
        split_env.setenv("TPU_SPEC_FUSED_POST_SPLIT_HEAD", "0")
    elif off == "split_head_env":
        split_env.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_HEAD", "0")
    elif off == "keyed_row_split":
        split_env.setenv("TPU_SAMPLER_KEYED_ROW_SPLIT", "0")
    elif off == "coarse_pad":
        split_env.setenv("TPU_SPEC_VERIFY_COARSE_PAD", "1")
    else:
        split_env.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "32")
    assert not _split_eligible(r, kw)


def _split_warm_runner():
    r = _runner([])
    r.num_tokens_paddings = [16, 32, 64, 128]
    r.num_reqs_paddings = [1, 2, 4, 8, 16]
    r.max_num_reqs = 16
    r._spec_verify_coarse_pad = False
    r.rejection_sampler = _split_sampler(0)
    r.rejection_sampler.verify_row_split = (0, 8)
    r._verify_rows_split = TPUModelRunner._verify_rows_split.__get__(r)
    r._fused_post_split_rows = TPUModelRunner._fused_post_split_rows.__get__(r)
    r.drafter._max_chunk_reqs = lambda: 16
    r.drafter._get_padded_len = lambda n: max(16, 1 << (n - 1).bit_length())
    return r


def test_split_warm_keys_include_row_split_shapes(split_env):
    split_env.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "32")
    r = _split_warm_runner()
    on = TPUModelRunner._fused_post_warm_keys(r)
    assert {k[0] for k in on} == {16, 32, 64}
    assert all(r._fused_post_split_rows(k[1]) == (k[1] >= 32) for k in on)
    # Flag off: today's keys, the row-split buckets left out.
    split_env.setenv("TPU_SPEC_FUSED_POST_SPLIT_HEAD", "0")
    off = TPUModelRunner._fused_post_warm_keys(r)
    assert {k[0] for k in off} == {16}
    assert off == [k for k in on if k[1] < 32]


def test_split_consts_are_todays_split_path(split_env):
    _, _, md, _ = _step_inputs()
    r = _split_runner(2, lambda: 2)
    split_head, split_bonus, row_split = r._fused_post_split_consts(md)
    assert split_head is True and split_bonus is False
    rank, tp = row_split
    assert int(rank) == 2 and tp == SPLIT_TP
    assert rank is r.rejection_sampler.verify_row_split[0]
    split_env.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_BONUS", "1")
    assert r._fused_post_split_consts(md)[1] is True


def _todays_split_tokens(seed):
    """Today's split path per rank: `_verify_split_logits` then
    `_sample_split_verify` (the keyed program with the row split)."""
    hidden, logits_indices, md, _ = _step_inputs(seed)

    def run(rank, rank_of):
        r = _split_runner(rank, rank_of, seed)
        r._synthetic_rng_counter = torch.tensor(5, dtype=torch.int32)
        with torch.compiler.set_stance("force_eager"):
            logits = r._verify_split_logits(hidden, logits_indices, md)
            out = r._sample_split_verify(logits, md, 0, NUM_REQS, None)
        return out, r._synthetic_rng_counter

    return _tp_emulated(run)


def _fused_split_outputs(seed, fn=None):
    hidden, logits_indices, md, chunk = _step_inputs(seed)

    def run(rank, rank_of):
        r = _split_runner(rank, rank_of, seed)
        args = _fused_args(
            r, hidden, logits_indices, md, chunk, torch.tensor(5, dtype=torch.int32)
        )
        body = fn or T._uncompiled(TPUModelRunner._fused_post_backbone)
        got = body(r, *args, *r._fused_post_split_consts(md))
        return got, r.drafter.cache.clone(), r.drafter._fold_seq_lens[RP].clone()

    return _tp_emulated(run)


@pytest.mark.parametrize(
    "split_bonus", [False, True], ids=["bonus_gathered", "bonus_split"]
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fused_split_equals_todays_split_path(split_env, split_bonus, seed):
    if split_bonus:
        split_env.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_BONUS", "1")
    want = _todays_split_tokens(seed)
    got = _fused_split_outputs(seed)
    # And the unsplit fused program (the keyed row split is token-identical).
    hidden, logits_indices, md, chunk = _step_inputs(seed)
    ref = _runner([], seed)
    unsplit = T._uncompiled(TPUModelRunner._fused_post_backbone)(
        ref,
        *_fused_args(
            ref, hidden, logits_indices, md, chunk, torch.tensor(5, dtype=torch.int32)
        ),
    )
    for rank in range(SPLIT_TP):
        (out, counter, src, rej), cache, buf = got[rank]
        w_out, w_counter = want[rank]
        assert torch.equal(out, w_out), rank
        assert int(counter) == int(w_counter) == 6
        _compare(
            (out, counter, src, rej), unsplit, buf,
            ref.drafter._fold_seq_lens[RP], cache, ref.drafter.cache,
        )


def test_fused_split_is_one_graph(split_env):
    from torch._dynamo.testing import CompileCounterWithBackend

    counter = CompileCounterWithBackend("aot_eager")
    torch._dynamo.reset()
    fn = torch.compile(
        T._uncompiled(TPUModelRunner._fused_post_backbone),
        backend=counter,
        fullgraph=True,
    )
    want = _todays_split_tokens(0)
    got = _fused_split_outputs(0, fn)
    for rank in range(SPLIT_TP):
        assert torch.equal(got[rank][0][0], want[rank][0])
    assert counter.frame_count >= 1 and counter.op_count > 0
    torch._dynamo.reset()


def test_fused_split_wrong_block_is_caught(split_env):
    """Fault control: the split head handing each rank its neighbour's
    block changes the tokens."""
    want = _todays_split_tokens(1)
    hidden, logits_indices, md, chunk = _step_inputs(1)

    def run(rank, rank_of):
        r = _split_runner(rank, lambda: (rank_of() + 1) % SPLIT_TP, 1)
        args = _fused_args(
            r, hidden, logits_indices, md, chunk, torch.tensor(5, dtype=torch.int32)
        )
        return T._uncompiled(TPUModelRunner._fused_post_backbone)(
            r, *args, *r._fused_post_split_consts(md)
        )

    got = _tp_emulated(run)
    assert any(
        not torch.equal(got[rank][0], want[rank][0]) for rank in range(SPLIT_TP)
    )


def test_split_head_without_row_split_raises(split_env):
    hidden, logits_indices, md, chunk = _step_inputs(0)
    r = _split_runner(0, lambda: 0)
    args = _fused_args(
        r, hidden, logits_indices, md, chunk, torch.tensor(5, dtype=torch.int32)
    )
    with pytest.raises(ValueError, match="row split"):
        T._uncompiled(TPUModelRunner._fused_post_backbone)(r, *args, True, False, ())


def _repeat_gather(x, dim=0):
    return torch.cat([x] * SPLIT_TP, dim=dim)


def test_split_fused_launch_passes_the_split_consts(split_env):
    """`_fused_post_launch` on a split-head state appends today's split
    consts; a plain state passes none (the call is unchanged)."""
    from vllm_torchtpu.distributed import pallas_all_reduce

    r = _split_runner(1, lambda: 1)
    plain = _launch_args(r, _state(r, fused=True))
    r = _split_runner(1, lambda: 1)
    state = _state(r, fused=True)
    head = state.fused_post
    state.fused_post = FusedPostHead(head.hidden_states, head.logits_indices, True)
    with patch.object(pallas_all_reduce, "tp_all_gather", _repeat_gather):
        split = _launch_args(r, state)
    assert len(split) == len(plain) + 3
    assert split[-3] is True and split[-2] is False
    assert split[-1][0] is r.rejection_sampler.verify_row_split[0]
    assert split[-1][1] == SPLIT_TP


def test_split_logits_now_takes_todays_split_head(split_env):
    """A split-head fused state sample_tokens cannot take runs today's split
    head (`_verify_split_logits`), not the gathered one."""
    r = _split_runner(0, lambda: 0)
    state = _state(r, fused=True)
    head = state.fused_post
    state.fused_post = FusedPostHead(head.hidden_states, head.logits_indices, True)
    r.compute_selected_logits = MagicMock(side_effect=AssertionError("gathered"))
    TPUModelRunner._fused_post_logits_now(r, state)
    assert isinstance(state.logits_list[0], T._SplitVerifyLogits)
    assert state.logits_list[0].target_block.shape[0] == TOKENS // SPLIT_TP
    assert state.fused_post is None


# --- (10) warm-up aux hidden states laid out as the target returns them -------


def test_warm_aux_takes_the_targets_stacked_layout():
    """A whole-step backbone returns its trailing aux states as views into one
    [A, T, H] output; the warm-up's dummies must have their storage offsets
    (the compiled program guards on them)."""
    r = TPUModelRunner.__new__(TPUModelRunner)
    tokens, hidden = 16, 8
    aux = [torch.zeros((tokens, hidden)) for _ in range(5)]
    r.model = SimpleNamespace(stacked_aux_hidden_states=lambda t: 4 if t == 16 else 0)
    got = TPUModelRunner._fused_post_warm_aux(r, aux)
    assert [a.shape for a in got] == [a.shape for a in aux]
    assert got[0] is aux[0]
    offsets = [a.storage_offset() for a in got[1:]]
    assert offsets == [k * tokens * hidden for k in range(4)]
    base = got[1].untyped_storage().data_ptr()
    assert all(a.untyped_storage().data_ptr() == base for a in got[1:])
    # Another token count, or a model without the hook: unchanged.
    other = TPUModelRunner._fused_post_warm_aux(r, [a[:8] for a in aux])
    assert other[1].storage_offset() == 0
    r.model = SimpleNamespace()
    assert TPUModelRunner._fused_post_warm_aux(r, aux) is aux
