# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_WHOLE_STEP=all (WS10 W3) on CPU.

"all" is "post" plus the step's input fix-ups inside the one program: the
rejected-count subtraction (`subtract_num_rejected_tokens`, P1: seq_lens and
positions), the async token substitution (`_substitute_placeholder_token`,
P2) and the draft-id extraction (`extract_draft_token_ids`). `_prepare_inputs`
and execute_model record their inputs (`whole_step.DeferredSteps`) instead of
launching them; the region writes seq_lens, positions and input_ids in place
(the tensors the step's metadata and draft chunk hold) before the backbone.

The W2 harness of tests/runner/test_whole_step_region.py is reused. Its
backbone stand-in here also reads the target metadata's seq_lens and the
positions; the drafter stand-in reads the target seq_lens (draft seq_lens
buffer) and the positions (context-KV write), so a stale P1 or P2 value
reaches the outputs.

Checked: "all" equals "post" fed today's eager P1/P2 values (tokens, counter,
drafts, glue, caches, buffers, verify drafts, and the seq_lens / positions /
input_ids buffers) over several steps, with a full and a partial
substitution (an unmapped request, padding rows); the key carries the
program run; the gate sees the drafts' shape and, under "all", sends a step
with no deferred inputs to today's path; the deferral refusals run P1 on the
spot; the fallback (gate refusal or warm-key miss) gives today's values;
the region is one graph with the in-place writes as input mutations. Each
with a fault control.
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import test_whole_step_region as R  # as pytest imports it (it registers an op)
import torch
from vllm.forward_context import get_forward_context

from tests.runner import test_fused_post_backbone as F
from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.runner import tpu_runner as T
from vllm_torchtpu.runner import whole_step as W
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    AsyncTPUCopyState,
    extract_draft_token_ids,
    subtract_num_rejected_tokens,
)

torch._dynamo.config.recompile_limit = 64

K, TOKENS, NUM_REQS, RP = F.K, F.TOKENS, F.NUM_REQS, F.RP
SRC_LEN = F.MAX_NUM_REQS * (1 + K)
REJ_LEN = F.MAX_NUM_REQS
_substitute = T._uncompiled(T._substitute_placeholder_token)


@pytest.fixture
def env(monkeypatch):
    for k, v in F.ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TPU_MINIMAX_M3_WHOLE_STEP", "all")
    yield monkeypatch


def test_flag_accepts_all(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_WHOLE_STEP", "all")
    assert W.mode() == "all" and W.enabled()
    assert envs.TPU_MINIMAX_M3_WHOLE_STEP == "all"
    assert TPUModelRunner._whole_step_p1 is None


# --- one async spec decode step's P1/P2 inputs --------------------------------

# req -> position in the previous step's results. "full": every live request
# maps, out of order; "partial": request 1 is not mapped (a new request: its
# rows keep the host tokens and its seq_lens / positions are not touched).
MAPPINGS = {"full": {0: 2, 1: 0, 2: 1}, "partial": {0: 1, 2: 0}}


def _step_tensors(seed, mapping):
    """The optimistic seq_lens / positions uploads, the placeholder input
    ids, the parked source and rejected count, and the host index arrays
    `_prepare_inputs` / `_prepare_async_token_substitution_indices` build."""
    g = torch.Generator().manual_seed(500 + seed)
    seq_lens = torch.tensor([40, 77, 123, 0], dtype=torch.int32) + K + 1
    positions = torch.arange(TOKENS, dtype=torch.int32) + 30 + seed
    input_ids = torch.randint(0, 64, (TOKENS,), generator=g, dtype=torch.int32)
    src = torch.randint(0, 64, (SRC_LEN,), generator=g, dtype=torch.int32)
    num_rejected = torch.randint(0, K + 1, (REJ_LEN,), generator=g, dtype=torch.int32)
    seq_idx = np.full(RP, -1, dtype=np.int32)
    pos_idx = np.full(TOKENS, -1, dtype=np.int32)
    cur, pre = [], []
    for i in range(NUM_REQS):
        pos = mapping.get(i)
        if pos is None:
            continue
        seq_idx[i] = pos
        pos_idx[i * (1 + K) : (i + 1) * (1 + K)] = pos
        for j in range(1 + K):
            cur.append(i * (1 + K) + j)
            pre.append(pos * (1 + K) + j)
    return SimpleNamespace(
        seq_lens=seq_lens,
        positions=positions,
        input_ids=input_ids,
        src=src,
        num_rejected=num_rejected,
        seq_idx=torch.from_numpy(seq_idx),
        pos_idx=torch.from_numpy(pos_idx),
        cur=np.array(cur, dtype=np.int32),
        pre=np.array(pre, dtype=np.int32),
    )


def _todays_values(st, md):
    """Today's P1 and P2 on the step: (seq_lens, positions, input_ids,
    drafts), on copies."""
    seq_lens, positions = subtract_num_rejected_tokens(
        st.seq_lens.clone(),
        st.positions.clone(),
        st.num_rejected,
        st.seq_idx,
        st.pos_idx,
    )
    n = TOKENS
    missing = np.ones(n, dtype=bool)
    missing[st.cur] = False
    cur = np.concatenate((st.cur, np.flatnonzero(missing).astype(np.int32)))
    pre = np.pad(st.pre, (0, n - st.cur.shape[0]), constant_values=-1)
    ids = _substitute(
        st.input_ids.clone(), torch.from_numpy(cur), torch.from_numpy(pre), st.src
    )
    drafts = extract_draft_token_ids(
        ids, md.final_logits_indices, md.target_logits_indices
    )
    return seq_lens, positions, ids, drafts


def _p1p2_reading_backbone(base):
    """The W2 stand-in backbone, plus reads of the target metadata's
    seq_lens and of the positions, as the attention does."""

    def backbone(self, input_ids, positions):
        hidden, aux = base(self, input_ids, positions)
        m = get_forward_context().attn_metadata["target_layer"]
        bump = m.seq_lens.sum() * 0.03 + m.input_positions.sum() * 0.001
        return hidden + bump.to(hidden.dtype), aux

    return backbone


def _bind(r, regions=None):
    for name in (
        "_whole_step_defer",
        "_whole_step_run_p1",
        "_whole_step_refuse",
        "_whole_step_undefer",
        "_upload_unless_unchanged",
    ):
        setattr(r, name, getattr(TPUModelRunner, name).__get__(r))
    r._whole_step_all = T._uncompiled(TPUModelRunner._whole_step_all).__get__(r)
    for name, fn in (regions or {}).items():
        setattr(r, name, lambda *a, _fn=fn: _fn(r, *a))
    r._h2d_reuse = {}
    r.max_num_reqs = F.MAX_NUM_REQS
    if not hasattr(r, "speculative_config"):
        r.speculative_config = SimpleNamespace(num_speculative_tokens=K)
    if not hasattr(r, "_spec_glue_rejected_len"):
        r._spec_glue_rejected_len = lambda: REJ_LEN


def _launch(env, seed, mapping, run, regions=None, skip_write=False, split=None):
    """One step. ``run``: "all" (deferred P1/P2, mode all) or "post"
    (today's P1/P2 values, mode post). ``split``: (rank, rank_of) of a
    TPU_MINIMAX_M3_WHOLE_STEP_SPLIT_HEAD step on an emulated TP rank.
    Returns (runner, launch, step values, md, calls)."""
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP", "post" if run == "post" else "all")
    hidden, logits_indices, md, chunk = F._step_inputs(seed)
    st = _step_tensors(seed, MAPPINGS[mapping])
    calls = []
    r = R._ws_runner(calls, seed, aux=chunk.aux_hidden_states)
    base, fused = r._whole_step_bodies
    r._whole_step_bodies = (_p1p2_reading_backbone(base), fused)
    _bind(r, regions)
    if split is not None:
        r.rejection_sampler = F._split_sampler(split[0])
        r._spec_glue_logged = set()
        for name in F._SPLIT_RUNNER_FNS:
            setattr(r, name, getattr(TPUModelRunner, name).__get__(r))
        r._fused_post_split_head = F._split_head_standin(split[1])
    r._pre_async_results = SimpleNamespace(next_tokens_tpu=st.src)
    if run == "all":
        seq_lens, positions, ids = st.seq_lens, st.positions, st.input_ids
        md.draft_token_ids = None
    else:
        seq_lens, positions, ids, md.draft_token_ids = _todays_values(st, md)
    # One seq_lens tensor for the builder context, the target metadata (the
    # backbone's and the drafter's chunk) and one positions tensor for the
    # runner, the metadata and the chunk, as `_prepare_inputs` builds them.
    chunk.attn_ctx.seq_lens = seq_lens
    target_md = SimpleNamespace(
        query_start_loc=chunk.attn_ctx.query_start_loc,
        seq_lens=seq_lens,
        request_distribution=chunk.attn_ctx.request_distribution,
        input_positions=positions,
    )
    chunk.attn_metadata = target_md
    chunk.position_ids = positions
    r.position_ids = positions
    r.input_ids = ids
    deferred = None
    if run == "all":
        p1 = W.DeferredP1(seq_lens, positions, st.num_rejected, st.seq_idx, st.pos_idx)
        deferred = r._whole_step_defer(p1, md, st.cur, st.pre)
        assert deferred is not None
        if skip_write:
            deferred = deferred._replace(
                p1=p1._replace(num_rejected=torch.zeros_like(st.num_rejected))
            )
    target = R._TargetStep(scale=1.5 + seed)
    target.ctx.attn_metadata["target_layer"] = target_md
    prep = W.WholeStepPrep(
        md, NUM_REQS, chunk, logits_indices, deferred, split is not None
    )
    with (
        target(),
        patch.object(T, "synchronize_tensors", lambda *a, **k: None),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=F._host_copy(calls)
        ),
    ):
        launched = r._whole_step_launch(ids, prep)
        assert get_forward_context() is target.ctx
        assert token_padding._padding_state is target.padding
    return r, launched, (seq_lens, positions, ids), md, calls


def _outputs(r, launched, bufs, md):
    seq_lens, positions, ids = bufs
    return {
        "out": launched.out,
        "drafts": launched.drafts,
        "src": launched.src,
        "rejected": launched.num_rejected,
        "counter": r._synthetic_rng_counter,
        "cache": r.drafter.cache,
        "buffer": r.drafter._fold_seq_lens[RP],
        "verify_drafts": md.draft_token_ids,
        "seq_lens": seq_lens,
        "positions": positions,
        "input_ids": ids,
        "d2h": launched.copy_state.chunks_cpu[0],
    }


def _assert_equal(a, b):
    for name in a:
        assert a[name].dtype == b[name].dtype, name
        assert torch.equal(a[name], b[name]), name


# --- (1) "all" equals "post" on today's P1/P2 values --------------------------


@pytest.mark.parametrize("mapping", ["full", "partial"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_all_equals_post_on_todays_values(env, mapping, seed):
    ref = _outputs(*_pick(_launch(env, seed, mapping, "post")))
    r, launched, bufs, md, calls = _launch(env, seed, mapping, "all")
    _assert_equal(_outputs(r, launched, bufs, md), ref)
    # One program, then the D2H of its tokens.
    assert calls[: calls.index("d2h") + 1] == [
        "contexts",
        "compiled:whole_step_all",
        "backbone",
        "ctx_kv",
        "draft",
        "d2h",
    ]


def _pick(t):
    r, launched, bufs, md, _ = t
    return r, launched, bufs, md


def test_partial_substitution_keeps_unmapped_rows(env):
    """Request 1 (unmapped) keeps its host tokens, seq_lens and positions;
    the mapped rows change."""
    st = _step_tensors(0, MAPPINGS["partial"])
    r, _, (seq_lens, positions, ids), _, _ = _launch(env, 0, "partial", "all")
    rows = slice(1 + K, 2 * (1 + K))
    assert torch.equal(ids[rows], st.input_ids[rows])
    assert torch.equal(positions[rows], st.positions[rows])
    assert seq_lens[1] == st.seq_lens[1]
    assert not torch.equal(ids[: 1 + K], st.input_ids[: 1 + K])


def test_all_fault_control_a_stale_subtraction_differs(env):
    """Fault control: a region whose subtraction subtracts nothing (stale
    seq_lens / positions) gives other caches / buffers / tokens."""
    ref = _outputs(*_pick(_launch(env, 0, "full", "post")))
    got = _outputs(*_pick(_launch(env, 0, "full", "all", skip_write=True)))
    assert not torch.equal(got["seq_lens"], ref["seq_lens"])
    assert not torch.equal(got["buffer"], ref["buffer"])
    assert not torch.equal(got["cache"], ref["cache"])


def test_all_fault_control_unsubstituted_tokens_differ(env):
    """Fault control: the same step with the placeholder ids left in place
    (no substitution) gives other verify drafts and hidden states."""
    ref = _outputs(*_pick(_launch(env, 0, "full", "post")))
    with patch.object(T, "_substitute_placeholder_token", lambda ids, *a: ids):
        got = _outputs(*_pick(_launch(env, 0, "full", "all")))
    assert not torch.equal(got["verify_drafts"], ref["verify_drafts"])
    assert not torch.equal(got["input_ids"], ref["input_ids"])


def test_key_carries_the_program_run(env):
    r, *_ = _launch(env, 0, "full", "all")
    (key,) = r._whole_step_keys
    assert key[0] == "all"


# --- (2) host side: the gate, the deferral, the fallback ----------------------


def _defer_runner(env, mapping="full", seed=0, src_dim=1, src_len=SRC_LEN):
    _, _, md, _ = F._step_inputs(seed)
    st = _step_tensors(seed, MAPPINGS[mapping])
    r = SimpleNamespace(
        input_ids=st.input_ids.clone(), device=torch.device("cpu"), calls=[]
    )
    src = st.src[:src_len] if src_dim == 1 else st.src.view(-1, 1 + K)
    r._pre_async_results = SimpleNamespace(next_tokens_tpu=src)
    _bind(r)
    positions = st.positions.clone()
    seq_lens = st.seq_lens.clone()
    p1 = W.DeferredP1(seq_lens, positions, st.num_rejected, st.seq_idx, st.pos_idx)
    return r, st, md, p1


def test_deferral_refusals_run_p1_on_the_spot(env, caplog):
    """No drafts, nothing substituted, a 2-D source or repeated rows: no
    deferral, the subtraction runs at once into the metadata's tensors
    (today's values), each reason logged once."""
    env.setenv("TPU_SPEC_GLUE_FUSION", "0")  # the eager subtraction on CPU
    cases = [
        ("no verify metadata", dict(), lambda st, md: (None, st.cur, st.pre)),
        ("nothing substituted", dict(), lambda st, md: (md, st.cur[:0], st.pre[:0])),
        ("no 1-D parked source", dict(src_dim=2), lambda st, md: (md, st.cur, st.pre)),
        (
            "repeated substitution rows",
            dict(),
            lambda st, md: (md, np.concatenate((st.cur, st.cur[:1])), st.pre),
        ),
        (
            "parked source / count not at the glue's padded lengths",
            dict(src_len=SRC_LEN - 1 - K),
            lambda st, md: (md, st.cur, st.pre),
        ),
    ]
    with caplog.at_level("INFO"):
        for reason, kw, args in cases:
            r, st, md, p1 = _defer_runner(env, **kw)
            want_seq, want_pos = subtract_num_rejected_tokens(
                st.seq_lens.clone(), st.positions.clone(), *p1[2:]
            )
            seq_obj, pos_obj = p1.seq_lens, p1.positions
            assert r._whole_step_defer(p1, *args(st, md)) is None
            assert p1.seq_lens is seq_obj and p1.positions is pos_obj
            assert torch.equal(p1.seq_lens, want_seq), reason
            assert torch.equal(p1.positions, want_pos), reason
            # Logged once per reason.
            r._whole_step_defer(
                W.DeferredP1(st.seq_lens.clone(), st.positions.clone(), *p1[2:]),
                *args(st, md),
            )
            assert caplog.text.count(f"({reason})") == 1, reason


def test_deferral_uploads_the_padded_index_pair(env):
    r, st, md, p1 = _defer_runner(env, "partial")
    d = r._whole_step_defer(p1, md, st.cur, st.pre)
    assert d.p1 is p1 and d.input_ids is r.input_ids
    assert d.src is r._pre_async_results.next_tokens_tpu
    n = TOKENS
    assert d.cur_idx.shape == (n,) and d.pre_idx.shape == (n,)
    assert sorted(d.cur_idx.tolist()) == list(range(n))
    assert d.pre_idx.tolist()[: len(st.pre)] == st.pre.tolist()
    assert set(d.pre_idx.tolist()[len(st.pre) :]) == {-1}
    assert d.final_logits_indices is md.final_logits_indices
    assert d.target_logits_indices is md.target_logits_indices
    # Nothing ran: the metadata's tensors still hold the optimistic values.
    assert torch.equal(p1.seq_lens, st.seq_lens)
    # The same pair next step reuses the uploads.
    d2 = r._whole_step_defer(p1, md, st.cur, st.pre)
    assert d2.cur_idx is d.cur_idx and d2.pre_idx is d.pre_idx


@pytest.mark.parametrize("mapping", ["full", "partial"])
def test_undefer_gives_todays_values(env, mapping):
    """The fallback (gate refusal, warm-key miss): P1 into the metadata's
    tensors, then today's substitution and extraction."""
    env.setenv("TPU_SPEC_GLUE_FUSION", "0")
    r, st, md, p1 = _defer_runner(env, mapping)
    want_seq, want_pos, want_ids, want_drafts = _todays_values(st, md)
    d = r._whole_step_defer(p1, md, st.cur, st.pre)
    md.draft_token_ids = None
    r.scheduler_config = SimpleNamespace(async_scheduling=True)
    r._fast_token_substitution = False
    for name in ("_substitute_async_tokens", "_apply_async_token_substitution"):
        setattr(r, name, getattr(TPUModelRunner, name).__get__(r))
    r._log_spec_glue_once = lambda name: None
    with patch.object(T, "_substitute_placeholder_token", _substitute):
        ids = r._whole_step_undefer(d, md, st.cur, st.pre)
    assert torch.equal(p1.seq_lens, want_seq)
    assert torch.equal(p1.positions, want_pos)
    assert torch.equal(ids, want_ids)
    assert torch.equal(md.draft_token_ids, want_drafts)


def test_gate_sees_the_drafts_shape(env):
    """With deferred inputs the verify metadata has no drafts yet; the gate
    (`_fused_post_eligible`) sees a tensor of their shape, the prep keeps
    the real metadata and carries the deferral."""
    hidden, logits_indices, md, chunk = F._step_inputs(0)
    md.draft_token_ids = None
    r = R._gate_runner()
    r._attn_metadata_builder_ctx = chunk.attn_ctx
    seen = []
    r._fused_post_eligible = lambda so, m, *a: seen.append(m) or True
    kw = R._gate_kw(md, chunk)
    deferred = object()
    prep = TPUModelRunner._whole_step_prep(r, **kw, deferred=deferred)
    assert prep is not None and prep.deferred is deferred and prep.md is md
    assert md.draft_token_ids is None
    (gate_md,) = seen
    assert gate_md is not md
    assert gate_md.draft_token_ids.shape == md.target_logits_indices.shape
    # Under "post" the gate sees the metadata itself.
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP", "post")
    seen.clear()
    md.draft_token_ids = torch.zeros(3)
    prep = TPUModelRunner._whole_step_prep(r, **kw)
    assert prep.deferred is None and seen == [md]


def test_gate_refuses_a_step_without_deferral_under_all(env, caplog):
    """Under "all" a step whose input fix-ups already ran (e.g. the first
    decode step after a prefill: no parked rejected count) takes today's
    warm path, not a "post" program (never warmed under "all"), untallied
    by the fused post-backbone tally (its own branch tallies it)."""
    hidden, logits_indices, md, chunk = F._step_inputs(0)
    r = R._gate_runner()
    r._attn_metadata_builder_ctx = chunk.attn_ctx
    r._whole_step_refuse = TPUModelRunner._whole_step_refuse.__get__(r)
    with caplog.at_level("INFO"):
        assert TPUModelRunner._whole_step_prep(r, **R._gate_kw(md, chunk)) is None
    assert getattr(r, "_fused_post_counts", [0, 0]) == [0, 0]
    assert "takes today's path (input fix-ups not deferred)" in caplog.text
    # Fault control: the same step under "post" is taken.
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP", "post")
    assert TPUModelRunner._whole_step_prep(r, **R._gate_kw(md, chunk)) is not None


def test_defers_inputs_only_under_all_when_ready(env):
    base = dict(
        _whole_step_ready=True,
        uses_mrope=False,
        supports_mm_inputs=False,
        _has_mamba_state=False,
        mamba_slot_read_offsets=None,
        _pp_is_first=True,
        _pp_is_last=True,
        _pp_wave=None,
    )
    f = TPUModelRunner._whole_step_defers_inputs
    assert f(SimpleNamespace(**base))
    for name, bad in (
        ("_whole_step_ready", False),
        ("uses_mrope", True),
        ("supports_mm_inputs", True),
        ("_has_mamba_state", True),
        ("mamba_slot_read_offsets", torch.zeros(1)),
        ("_pp_is_last", False),
        ("_pp_wave", object()),
    ):
        assert not f(SimpleNamespace(**{**base, name: bad})), name
    for mode in ("0", "post", "post_split"):
        env.setenv("TPU_MINIMAX_M3_WHOLE_STEP", mode)
        assert not f(SimpleNamespace(**base)), mode


# --- (3) the compiled region --------------------------------------------------


def _all_region(backend):
    return torch.compile(
        T._uncompiled(TPUModelRunner._whole_step_all),
        backend=backend,
        fullgraph=True,
        options={"guard_filter_fn": W.guard_filter},
    )


def test_region_is_one_graph_and_does_not_recompile(env):
    from torch._dynamo.testing import CompileCounterWithBackend

    torch._dynamo.reset()
    counter = CompileCounterWithBackend("aot_eager")
    region = _all_region(counter)
    for seed, mapping in ((0, "full"), (1, "partial"), (2, "full")):
        ref = _outputs(*_pick(_launch(env, seed, mapping, "post")))
        got = _launch(env, seed, mapping, "all", {"_whole_step_all": region})
        _assert_equal(_outputs(*_pick(got)), ref)
    assert counter.frame_count == 1, counter.frame_count
    torch._dynamo.reset()


def test_region_writes_stay_input_mutations(env):
    """Under aot_autograd with keep_inference_input_mutations=False (as
    torch_tpu's backend): the region's mutated inputs are seq_lens,
    positions, input_ids (the fix-ups), the draft cache and the draft
    seq_lens buffer; the extra outputs are their new values only."""
    from torch._dynamo.backends.common import aot_autograd
    from torch._guards import TracingContext

    metas, outs = [], []

    def fw(gm, example_inputs):
        metas.append(TracingContext.get().fw_metadata)
        outs.append(next(n for n in gm.graph.nodes if n.op == "output").args[0])
        return gm

    torch._dynamo.reset()
    region = _all_region(
        aot_autograd(fw_compiler=fw, keep_inference_input_mutations=False)
    )
    _launch(env, 0, "partial", "all", {"_whole_step_all": region})
    (meta,) = metas
    mutated = [i for i, info in enumerate(meta.input_info) if info.mutates_data]
    assert len(mutated) == 5, mutated
    # 6 user outputs (tokens, counter, drafts, src, rejected, verify drafts)
    # + 5 write-backs.
    assert len(outs[0]) == 6 + 5, len(outs[0])
    torch._dynamo.reset()


def test_warm_key_miss_runs_nothing(env, caplog):
    """A warm "all" key whose lookup misses runs nothing (seq_lens,
    positions and input_ids keep the optimistic values, so the fallback's
    fix-ups apply once) and returns None."""
    from torch._dynamo.testing import CompileCounterWithBackend

    torch._dynamo.reset()
    counter = CompileCounterWithBackend("aot_eager")
    region = _all_region(counter)
    r, launched, *_ = _launch(env, 0, "full", "all", {"_whole_step_all": region})
    assert launched is not None
    # Same runner, next step at the same key, with a kept guard failing (the
    # parked source's dtype).
    hidden, logits_indices, md, chunk = F._step_inputs(0)
    st = _step_tensors(1, MAPPINGS["full"])
    src = st.src.to(torch.int64)
    r._pre_async_results = SimpleNamespace(next_tokens_tpu=src)
    md.draft_token_ids = None
    seq_lens, positions, ids = st.seq_lens.clone(), st.positions.clone(), st.input_ids
    chunk.attn_ctx.seq_lens = seq_lens
    target_md = SimpleNamespace(
        query_start_loc=chunk.attn_ctx.query_start_loc,
        seq_lens=seq_lens,
        request_distribution=chunk.attn_ctx.request_distribution,
        input_positions=positions,
    )
    chunk.attn_metadata, chunk.position_ids = target_md, positions
    r.position_ids, r.input_ids = positions, ids.clone()
    r._compiled_call = lambda name, fn, *a: fn(*a)
    r._fused_post_counts = [1, 1]
    r.drafter.calls.clear()
    p1 = W.DeferredP1(seq_lens, positions, st.num_rejected, st.seq_idx, st.pos_idx)
    deferred = r._whole_step_defer(p1, md, st.cur, st.pre)
    target = R._TargetStep(scale=1.5)
    target.ctx.attn_metadata["target_layer"] = target_md
    prep = W.WholeStepPrep(md, NUM_REQS, chunk, logits_indices, deferred)
    with (
        target(),
        patch.object(T, "synchronize_tensors", lambda *a, **k: None),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=F._host_copy([])
        ),
        caplog.at_level("WARNING"),
    ):
        assert r._whole_step_launch(r.input_ids, prep) is None
    assert counter.frame_count == 1
    assert torch.equal(seq_lens, st.seq_lens)
    assert torch.equal(positions, st.positions)
    assert torch.equal(r.input_ids, st.input_ids)
    assert md.draft_token_ids is None
    assert "missed its programs at warm key" in caplog.text
    torch._dynamo.reset()


def test_whole_step_skip_reasons_are_counted_by_class():
    from types import SimpleNamespace as NS

    import numpy as np

    from vllm_torchtpu.runner import tpu_runner as tr

    r = NS(speculative_config=NS(num_speculative_tokens=7), input_batch=NS(all_greedy=False))
    md_k = NS(draft_lengths_cpu=np.array([7, 7]))
    md_short = NS(draft_lengths_cpu=np.array([7, 3]))
    assert tr._whole_step_ineligible_reason(r, md_k, 2, 2).startswith("fused_post: chunks!=1")
    assert tr._whole_step_ineligible_reason(r, md_short, 1, 2) == "fused_post: drafts<K"
    assert tr._whole_step_ineligible_reason(r, md_k, 1, 2) == "fused_post: other"
    r.input_batch.all_greedy = True
    assert tr._whole_step_ineligible_reason(r, md_k, 1, 2) == "fused_post: all_greedy"
    assert tr._whole_step_skip(r, md_k, "layout") is None
    assert tr._whole_step_skip(r, None, "layout") is None  # not a spec decode step: not counted
    tr._whole_step_skip(r, md_k, "layout")
    assert r._whole_step_skips == {"layout": 2}


# --- TPU_MINIMAX_M3_WHOLE_STEP_SPLIT_HEAD: row-split verify steps -------------


@pytest.mark.parametrize("mapping", ["full", "partial"])
def test_all_split_equals_post_split_and_unsplit(env, mapping):
    """On every emulated TP rank a split-head step's "all" program gives the
    "post" program's outputs on today's P1/P2 values, and the unsplit "all"
    program's (the keyed row split is token-identical)."""
    unsplit = _outputs(*_pick(_launch(env, 0, mapping, "all")))
    for k, v in F.SPLIT_ENV.items():
        env.setenv(k, v)

    def run(kind):
        def one(rank, rank_of):
            return _outputs(
                *_pick(_launch(env, 0, mapping, kind, split=(rank, rank_of)))
            )

        return F._tp_emulated(one)

    want = run("post")
    got = run("all")
    for rank in range(F.SPLIT_TP):
        _assert_equal(got[rank], want[rank])
        _assert_equal(got[rank], unsplit)


def test_gate_takes_a_deferred_split_head_step(env):
    """Under "all" the gate sees the drafts' shape (the target rows), so a
    split-head step whose rows divide over TP is taken, split."""
    for k, v in F.SPLIT_ENV.items():
        env.setenv(k, v)
    hidden, logits_indices, md, chunk = F._step_inputs(0)
    md.draft_token_ids = None
    r = R._split_gate_runner()
    r._attn_metadata_builder_ctx = chunk.attn_ctx
    kw = {**R._gate_kw(md, chunk), "split_head": True}
    prep = TPUModelRunner._whole_step_prep(r, **kw, deferred=object())
    assert prep is not None and prep.split_head is True
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP_SPLIT_HEAD", "0")
    r = R._split_gate_runner()
    r._attn_metadata_builder_ctx = chunk.attn_ctx
    assert TPUModelRunner._whole_step_prep(r, **kw, deferred=object()) is None
    assert r._whole_step_skips == {"split_head": 1}
