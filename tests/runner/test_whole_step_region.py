# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_WHOLE_STEP (WS9 W2) on CPU.

On a step the fused post-backbone path (TPU_SPEC_FUSED_POST_BACKBONE) takes,
the backbone forward and that program run as one runner region launched in
execute_model ("post"), or as two back-to-back launches with the verified
tokens' D2H between them ("post_split"); sample_tokens keeps the host tail.

The S6a harness of tests/runner/test_fused_post_backbone.py is reused: the
keyed verify, the row gather and the glue are the real bodies; the verify
head, the draft context-KV write and the folded draft step are stand-ins
with the real programs' side effects. The backbone is a stand-in that reads
the target step's forward context and token padding mask, as the MiniMax-M3
attention and MoE do.

Checked: the flag is declared, off by default and validated; the pre-forward
gate takes exactly the S6a-eligible steps of the post-forward branch chain
(split head first) and tallies them; sample_tokens runs only the host tail
of a launched step; both modes give the S6a launch's tokens, counter,
drafts, glue, caches and buffer, with the D2H started right after the
launch that produces the tokens; the region is one Dynamo graph with no
break, switches the forward context to the drafter's and back, refuses a
drafter that reads the token padding mask, does not recompile across steps,
and leaves only input mutations (the caches, the seq_lens buffer) as extra
outputs under aot_autograd's keep_inference_input_mutations=False. Each with
a fault control.
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.forward_context import get_forward_context, override_forward_context

from tests.runner import test_fused_post_backbone as F
from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.core.sequence_layout import AllSequenceLayoutPlanner
from vllm_torchtpu.runner import tpu_runner as T
from vllm_torchtpu.runner import whole_step as W
from vllm_torchtpu.runner.tpu_runner import ExecuteModelState, TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState

torch._dynamo.config.recompile_limit = 64

K, BLOCK, TOKENS, NUM_REQS, RP = F.K, F.BLOCK, F.TOKENS, F.NUM_REQS, F.RP


@pytest.fixture
def env(monkeypatch):
    for k, v in F.ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TPU_MINIMAX_M3_WHOLE_STEP", "post")
    yield monkeypatch


# --- (1) flag ---------------------------------------------------------------


def test_flag_declared_off_by_default_and_validated(monkeypatch):
    monkeypatch.delenv("TPU_MINIMAX_M3_WHOLE_STEP", raising=False)
    assert "TPU_MINIMAX_M3_WHOLE_STEP" in envs.environment_variables
    assert envs.TPU_MINIMAX_M3_WHOLE_STEP == "0"
    assert not W.enabled()
    for value in ("post", "post_split"):
        monkeypatch.setenv("TPU_MINIMAX_M3_WHOLE_STEP", value)
        assert W.mode() == value and W.enabled()
    monkeypatch.setenv("TPU_MINIMAX_M3_WHOLE_STEP", "0")
    assert not W.enabled()
    monkeypatch.setenv("TPU_MINIMAX_M3_WHOLE_STEP", "1")
    with pytest.raises(ValueError):
        W.mode()
    assert ExecuteModelState.__dataclass_fields__["whole_step"].default is None
    assert TPUModelRunner._whole_step_ready is False


def test_flag_off_arms_nothing(monkeypatch):
    monkeypatch.delenv("TPU_MINIMAX_M3_WHOLE_STEP", raising=False)
    r = MagicMock()
    TPUModelRunner._precompile_whole_step(r)
    assert r.mock_calls == []


def test_flag_on_without_s6a_warns_and_stays_disarmed(monkeypatch, caplog):
    monkeypatch.setenv("TPU_MINIMAX_M3_WHOLE_STEP", "post")
    r = SimpleNamespace(_fused_post_logits_dtype=None, _whole_step_ready=False)
    TPUModelRunner._precompile_whole_step(r)
    assert r._whole_step_ready is False


def test_flag_on_arms_after_s6a(env):
    r = TPUModelRunner.__new__(TPUModelRunner)
    r._fused_post_logits_dtype = torch.float32
    r._fused_post_bodies = F._runner([])._fused_post_bodies
    r._fused_post_warm_keys = lambda: [(TOKENS, TOKENS, RP, 16)]
    assert r._whole_step_ready is False and r._whole_step_bodies is None
    r._precompile_whole_step()
    assert r._whole_step_ready is True
    forward, fused = r._whole_step_bodies
    assert forward is TPUModelRunner.forward_model
    assert fused is T._uncompiled(TPUModelRunner._fused_post_backbone)


# --- (2) the pre-forward gate -------------------------------------------------


def _gate_runner(split_head_applies=False):
    r = F._eligible_runner()
    r._whole_step_ready = True
    r._FUSED_POST_TALLY_EVERY = TPUModelRunner._FUSED_POST_TALLY_EVERY
    r._pp_wave = None
    r.sequence_layout_planner = AllSequenceLayoutPlanner()
    for name in (
        "_fused_post_eligible",
        "_fused_post_tally",
        "_whole_step_tally",
        "_whole_step_key",
        "_whole_step_unwarmed",
    ):
        setattr(r, name, getattr(TPUModelRunner, name).__get__(r))
    # The temperature-only variant (`_whole_step_sampler_consts`).
    r._whole_step_sampler_consts = lambda num_reqs: (0, False, True)
    r._verify_split_head_applies = lambda md, t, rows: split_head_applies
    return r


def _gate_kw(md, chunk):
    return dict(
        scheduler_output=SimpleNamespace(has_structured_output_requests=False),
        md=md,
        num_chunks=1,
        num_reqs=NUM_REQS,
        top_tokens=False,
        synthetic_verify=False,
        split_head=False,
        num_tokens_padded=TOKENS,
        logits_indices=torch.zeros(TOKENS, dtype=torch.int32),
        nan_check=None,
        input_ids=torch.zeros(TOKENS, dtype=torch.int32),
        inputs_embeds=None,
        intermediate_tensors=None,
        chunk=chunk,
    )


def _gate(r, kw, chunk):
    r._attn_metadata_builder_ctx = chunk.attn_ctx
    return TPUModelRunner._whole_step_prep(r, **kw)


def test_gate_takes_the_s6a_step_and_tallies_it(env):
    _, _, md, chunk = F._step_inputs()
    r = _gate_runner()
    kw = _gate_kw(md, chunk)
    prep = _gate(r, kw, chunk)
    assert prep is not None and prep.chunk is chunk and prep.md is md
    assert prep.num_reqs == NUM_REQS and prep.logits_indices is kw["logits_indices"]
    assert r._fused_post_counts == [1, 1]


def test_gate_split_head_flag_alone_does_not_refuse(env):
    """The branch chain tries the split head first and falls through to the
    fused branch when it does not apply: so does the gate."""
    _, _, md, chunk = F._step_inputs()
    r = _gate_runner(split_head_applies=False)
    kw = {**_gate_kw(md, chunk), "split_head": True}
    assert _gate(r, kw, chunk) is not None


@pytest.mark.parametrize("max_tokens,taken", [(0, True), (16, True), (8, False)])
def test_gate_max_tokens_keeps_larger_steps_on_todays_path(env, max_tokens, taken):
    """TPU_MINIMAX_M3_WHOLE_STEP_MAX_TOKENS: only host-bound small steps take
    the one program (0 = no limit); a refused step is not tallied here."""
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP_MAX_TOKENS", str(max_tokens))
    _, _, md, chunk = F._step_inputs()
    r = _gate_runner()
    kw = {**_gate_kw(md, chunk), "num_tokens_padded": 16}
    prep = _gate(r, kw, chunk)
    assert (prep is not None) is taken
    assert getattr(r, "_fused_post_counts", [0, 0]) == ([1, 1] if taken else [0, 0])


GATE_REFUSALS = [
    "not_ready",
    "not_draft_model",
    "no_md",
    "no_logits_indices",
    "nan_check",
    "no_input_ids",
    "inputs_embeds",
    "intermediate_tensors",
    "pp_wave",
    "not_last_pp_stage",
    "pooling",
    "pcp_layout",
    "fine_indices",
    "top_tokens",
    "synthetic_verify",
    "split_head_applies",
]


@pytest.mark.parametrize("name", GATE_REFUSALS)
def test_gate_refusals_keep_todays_path_untallied(env, name):
    """A step the gate refuses before the S6a eligibility is not tallied
    here: the post-forward branch tallies it as today."""
    _, _, md, chunk = F._step_inputs()
    r = _gate_runner(split_head_applies=name == "split_head_applies")
    kw = _gate_kw(md, chunk)
    if name == "not_ready":
        r._whole_step_ready = False
    elif name == "not_draft_model":
        kw["chunk"] = None
    elif name == "no_md":
        kw["md"] = None
    elif name == "no_logits_indices":
        kw["logits_indices"] = None
    elif name == "nan_check":
        kw["nan_check"] = object()
    elif name == "no_input_ids":
        kw["input_ids"] = None
    elif name == "inputs_embeds":
        kw["inputs_embeds"] = torch.zeros(1)
    elif name == "intermediate_tensors":
        kw["intermediate_tensors"] = object()
    elif name == "pp_wave":
        r._pp_wave = object()
    elif name == "not_last_pp_stage":
        r._pp_is_last = False
    elif name == "pooling":
        r.is_pooling_model = True
    elif name == "pcp_layout":
        r.sequence_layout_planner = object()
    elif name == "fine_indices":
        md.fine_logits_indices = torch.zeros(1)
    elif name == "top_tokens":
        kw["top_tokens"] = True
    elif name == "synthetic_verify":
        kw["synthetic_verify"] = True
    elif name == "split_head_applies":
        kw["split_head"] = True
    assert _gate(r, kw, chunk) is None
    assert getattr(r, "_fused_post_counts", None) is None


@pytest.mark.parametrize(
    "name", ["all_greedy", "structured_output", "min_tokens", "flag_off"]
)
def test_gate_follows_s6a_eligibility(env, name):
    _, _, md, chunk = F._step_inputs()
    r = _gate_runner()
    kw = _gate_kw(md, chunk)
    F._flip(name)(env, r, md, {"scheduler_output": kw["scheduler_output"]})
    assert _gate(r, kw, chunk) is None
    assert getattr(r, "_fused_post_counts", None) is None


# --- (3) the launch: both modes equal the S6a launch --------------------------


class _CtxDrafter(F._Drafter):
    """The S6a stand-in drafter, plus what the region must get right: its
    contexts set a vLLM forward context holding the draft md, and its draft
    step reads that context (a KeyError under the target's)."""

    read_padding = False
    block_size = BLOCK

    @contextlib.contextmanager
    def fold_contexts(self, draft_attn_metadata, padded_len):
        self.calls.append("contexts")
        ctx = SimpleNamespace(attn_metadata=draft_attn_metadata)
        with override_forward_context(ctx):
            yield

    def _build_draft_attn_metadata(self, chunk, padded_len, seq_lens):
        # As the real draft metadata: per draft layer, on the one buffer.
        return {"draft_layer": SimpleNamespace(seq_lens=seq_lens)}

    def _dflash_folded_forward_and_sample(self, next_tokens, *args):
        md = get_forward_context().attn_metadata
        drafts, aux = super()._dflash_folded_forward_and_sample(next_tokens, *args)
        bump = md["draft_layer"].seq_lens.sum().to(torch.int64) % 3
        if self.read_padding:
            bump = bump + token_padding._padding_state.get_local_padding_mask(2).sum()
        return drafts + bump, aux


def _drafter_of(r, cls):
    d = object.__new__(cls)
    d.__dict__.update(r.drafter.__dict__)
    d.runner = r
    r.drafter = r._async_drafter = d
    r._fused_post_bodies = (
        F._head,
        T._uncompiled(TPUModelRunner.spec_gather_bonus_and_target_logits),
        *d.fused_post_bodies(),
    )
    return d


def _ws_runner(calls, seed=0, aux=None):
    """The S6a harness plus the whole-step methods and a stand-in backbone:
    hidden rows from a table indexed by the token ids, plus the target
    forward context's ``scale`` and the padding mask's row count."""
    r = F._runner(calls, seed)
    _drafter_of(r, _CtxDrafter)
    g = torch.Generator().manual_seed(200 + seed)
    r.embed = torch.randn(64, F.HIDDEN, generator=g)
    r.position_ids = torch.arange(TOKENS, dtype=torch.int32)
    r._FUSED_POST_TALLY_EVERY = TPUModelRunner._FUSED_POST_TALLY_EVERY
    for name in (
        "_whole_step_launch",
        "_whole_step_sampler_consts",
        "_whole_step_key",
        "_whole_step_call",
        "_whole_step_tally",
        "_whole_step_token_d2h",
        "_whole_step_body_fns",
        "_whole_step_verify_body",
    ):
        setattr(r, name, getattr(TPUModelRunner, name).__get__(r))
    for name in ("_whole_step_post", "_whole_step_verify", "_whole_step_draft"):
        setattr(r, name, T._uncompiled(getattr(TPUModelRunner, name)).__get__(r))

    def backbone(self, input_ids, positions):
        calls.append("backbone")
        scale = get_forward_context().attn_metadata["scale"]
        pad = token_padding._padding_state.get_local_padding_mask(input_ids.shape[0])
        hidden = self.embed[input_ids.long()] * scale + positions[:, None] * 0.01
        hidden = hidden + pad.sum().to(hidden.dtype)
        return hidden, list(aux)

    r._whole_step_bodies = (
        backbone,
        T._uncompiled(TPUModelRunner._fused_post_backbone),
    )
    return r


def _input_ids(seed):
    g = torch.Generator().manual_seed(300 + seed)
    return torch.randint(0, 64, (TOKENS,), generator=g, dtype=torch.int32)


class _TargetStep:
    """The target step's contexts around the launch, as execute_model sets
    them: a forward context with the backbone's md, a token padding state."""

    def __init__(self, scale=1.5, valid=TOKENS - 2):
        self.ctx = SimpleNamespace(attn_metadata={"scale": torch.tensor(scale)})
        self.padding = token_padding.TokenPaddingState(
            local_padding_mask=torch.zeros(TOKENS + 8, dtype=torch.bool)
        )
        self.padding.update(valid, TOKENS)

    @contextlib.contextmanager
    def __call__(self):
        saved = token_padding._padding_state
        token_padding.set_padding_state(self.padding)
        try:
            with override_forward_context(self.ctx):
                yield
        finally:
            token_padding.set_padding_state(saved)


def _s6a_reference(seed, input_ids, target):
    """The S6a launch on the same backbone output: the target's hidden
    states from the stand-in under the target contexts, then
    `_fused_post_launch`."""
    calls = []
    hidden, logits_indices, md, chunk = F._step_inputs(seed)
    r = _ws_runner(calls, seed, aux=chunk.aux_hidden_states)
    with target():
        h, _ = r._whole_step_bodies[0](r, input_ids, r.position_ids)
    st = F._state(r, True, seed)
    st.fused_post = T.FusedPostHead(h, logits_indices)
    out = r._fused_post_launch(st)
    return r, out, calls


def _whole_step(seed, mode, input_ids, target, monkeypatch, read_padding=False):
    monkeypatch.setenv("TPU_MINIMAX_M3_WHOLE_STEP", mode)
    calls = []
    hidden, logits_indices, md, chunk = F._step_inputs(seed)
    r = _ws_runner(calls, seed, aux=chunk.aux_hidden_states)
    r.drafter.read_padding = read_padding
    prep = W.WholeStepPrep(md, NUM_REQS, chunk, logits_indices)
    with (
        target(),
        patch.object(T, "synchronize_tensors", lambda *a, **k: calls.append("sync")),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=F._host_copy(calls)
        ),
    ):
        launched = r._whole_step_launch(input_ids, prep)
        assert get_forward_context() is target.ctx
        assert token_padding._padding_state is target.padding
    return r, launched, calls


@pytest.mark.parametrize("mode", ["post", "post_split"])
@pytest.mark.parametrize("seed", [0, 1])
def test_launch_equals_the_s6a_launch(env, mode, seed):
    target = _TargetStep()
    ids = _input_ids(seed)
    ref, (out, drafts, src, rej), _ = _s6a_reference(seed, ids, target)
    r, launched, calls = _whole_step(seed, mode, ids, target, env)
    for name, a, b in (
        ("out", launched.out, out),
        ("drafts", launched.drafts, drafts),
        ("src", launched.src, src),
        ("rejected", launched.num_rejected, rej),
        ("counter", r._synthetic_rng_counter, ref._synthetic_rng_counter),
        ("cache", r.drafter.cache, ref.drafter.cache),
        ("buffer", r.drafter._fold_seq_lens[RP], ref.drafter._fold_seq_lens[RP]),
    ):
        assert a.dtype == b.dtype and torch.equal(a, b), name
    # The verified tokens' D2H was started, on the launch's tokens.
    assert torch.equal(launched.copy_state.chunks_cpu[0], out)
    if mode == "post":
        assert calls[: calls.index("sync")] == [
            "contexts",
            "compiled:whole_step_post",
            "backbone",
            "ctx_kv",
            "draft",
            "d2h",
        ]
    else:
        assert calls[: calls.index("sync")] == [
            "compiled:whole_step_verify",
            "backbone",
            "d2h",
            "contexts",
            "compiled:whole_step_draft",
            "ctx_kv",
            "draft",
        ]


def test_launch_fault_control_target_md_matters(env):
    """The backbone's forward-context md reaches the tokens: a different
    target scale gives different hidden states and tokens."""
    ids = _input_ids(0)
    _, (out, *_), _ = _s6a_reference(0, ids, _TargetStep(scale=1.5))
    _, launched, _ = _whole_step(0, "post", ids, _TargetStep(scale=-2.0), env)
    assert not torch.equal(launched.out, out)


def test_launch_first_key_is_timed_once(env, caplog):
    import logging

    ids = _input_ids(0)
    target = _TargetStep()
    with caplog.at_level(logging.INFO):
        r, _, calls = _whole_step(0, "post", ids, target, env)
        assert calls.count("sync") == 1
        hidden, logits_indices, md, chunk = F._step_inputs(0)
        prep = W.WholeStepPrep(md, NUM_REQS, chunk, logits_indices)
        with (
            target(),
            patch.object(T, "synchronize_tensors", lambda *a, **k: calls.append("s")),
            patch.object(
                AsyncTPUCopyState, "from_device_chunks", side_effect=F._host_copy(calls)
            ),
        ):
            r._whole_step_launch(ids, prep)
        calls = ["sync" if c == "s" else c for c in calls]
    assert calls.count("sync") == 1
    assert sum("first launch at key" in m for m in caplog.messages) == 1


def test_post_refuses_a_drafter_that_reads_the_padding_mask(env):
    with pytest.raises(RuntimeError, match="padding mask"):
        _whole_step(0, "post", _input_ids(0), _TargetStep(), env, read_padding=True)
    # post_split keeps the drafter's own mask (marked before its launch).
    _whole_step(0, "post_split", _input_ids(0), _TargetStep(), env, read_padding=True)


# --- (4) sample_tokens: the host tail only ------------------------------------


def _launched_state(r, seed, launched):
    st = F._state(r, True, seed)
    st.fused_post = None
    st.whole_step = launched
    return st


def _tail(r, st, calls, grammar=None):
    r.execute_model_state = st
    with (
        patch.object(T, "has_kv_transfer_group", return_value=False),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=F._host_copy(calls)
        ),
        torch.compiler.set_stance("force_eager"),
    ):
        return TPUModelRunner._sample_tokens(r, grammar)


def test_sample_tokens_runs_the_host_tail_of_a_launched_step(env):
    ids, target = _input_ids(0), _TargetStep()
    # Today's S6a step on the same backbone output.
    calls_ref = []
    hidden, logits_indices, md, chunk = F._step_inputs(0)
    ref = _ws_runner(calls_ref, 0, aux=chunk.aux_hidden_states)
    with target():
        h, _ = ref._whole_step_bodies[0](ref, ids, ref.position_ids)
    st = F._state(ref, True, 0)
    st.fused_post = T.FusedPostHead(h, logits_indices)
    want = F._snapshot(ref, _tail(ref, st, calls_ref))

    r, launched, calls = _whole_step(0, "post", ids, target, env)

    def boom(*a):
        raise AssertionError("the step's program launched again")

    r._fused_post_launch = boom
    r._fused_post_backbone = boom
    calls.clear()
    got = F._snapshot(r, _tail(r, _launched_state(r, 0, launched), calls))
    F._equal(got, want)
    # Host steps only, in S6a's order; the D2H was started at the launch.
    assert calls == ["mamba", "modify_prev", "kv_save", "kv_finished", "placeholder"]
    assert r._pre_async_results.copy_state is launched.copy_state


def test_sample_tokens_refuses_grammar_after_a_launch(env):
    r, launched, calls = _whole_step(0, "post", _input_ids(0), _TargetStep(), env)
    with pytest.raises(RuntimeError, match="whole-step"):
        _tail(r, _launched_state(r, 0, launched), calls, grammar=SimpleNamespace())


# --- (5) the region compiled: one graph, contexts, no recompile, aliasing -----


def test_region_is_one_graph_without_break_and_does_not_recompile(env):
    from torch._dynamo.testing import CompileCounterWithBackend

    counter = CompileCounterWithBackend("aot_eager")
    torch._dynamo.reset()
    region = torch.compile(
        T._uncompiled(TPUModelRunner._whole_step_post), backend=counter, fullgraph=True
    )
    for step, scale in enumerate((1.5, 0.5)):
        ids, target = _input_ids(step), _TargetStep(scale=scale)
        _, (out, drafts, src, rej), _ = _s6a_reference(0, ids, target)
        hidden, logits_indices, md, chunk = F._step_inputs(0)
        calls = []
        r = _ws_runner(calls, 0, aux=chunk.aux_hidden_states)
        r._whole_step_post = lambda *a, _r=r: region(_r, *a)
        prep = W.WholeStepPrep(md, NUM_REQS, chunk, logits_indices)
        with (
            target(),
            patch.object(T, "synchronize_tensors", lambda *a, **k: None),
            patch.object(
                AsyncTPUCopyState, "from_device_chunks", side_effect=F._host_copy(calls)
            ),
        ):
            launched = r._whole_step_launch(ids, prep)
            # The stores replayed: the target's globals are back.
            assert get_forward_context() is target.ctx
            assert token_padding._padding_state is target.padding
        assert torch.equal(launched.out, out) and torch.equal(launched.src, src)
        assert torch.equal(launched.drafts, drafts)
    # One graph for both steps (fresh contexts, same shapes): no break, no
    # recompile.
    assert counter.frame_count == 1, counter.frame_count
    assert counter.op_count > 0
    torch._dynamo.reset()


def test_region_without_the_context_swap_fails(env):
    """Fault control: a region that does not switch to the drafter's forward
    context runs the draft step under the target md (KeyError)."""
    hidden, logits_indices, md, chunk = F._step_inputs(0)
    calls = []
    r = _ws_runner(calls, 0, aux=chunk.aux_hidden_states)
    r._whole_step_post = T._uncompiled(TPUModelRunner._whole_step_post).__get__(r)
    prep = W.WholeStepPrep(md, NUM_REQS, chunk, logits_indices)
    with (
        _TargetStep()(),
        patch.object(W, "swap_step_globals", lambda values: values),
        patch.object(T, "synchronize_tensors", lambda *a, **k: None),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=F._host_copy(calls)
        ),
        pytest.raises(KeyError),
    ):
        r._whole_step_launch(_input_ids(0), prep)


_lib = torch.library.Library("ws9_w2_region_test", "FRAGMENT")
_lib.define("write_cache(Tensor(a!) cache, Tensor rows) -> ()")


def _write_cache(cache, rows):
    cache[: rows.shape[0]].copy_(rows)


_lib.impl("write_cache", _write_cache, "CPU")
_lib.impl("write_cache", _write_cache, "Meta")


def test_region_mutations_stay_input_mutations(env):
    """Under aot_autograd with keep_inference_input_mutations=False (as
    torch_tpu's TpuBackend, and as vLLM's compiled backbone gets it), the
    target KV cache written by the backbone (a mutating op, as the served
    attention's donated write), the draft cache (``copy_``) and the
    seq_lens buffer are the region's mutated inputs, and the graph's only
    extra outputs are their new values: no other cache-sized output. The
    HLO input/output aliasing of those writes is torch_tpu's, shared with
    the served backbone; checking it needs a TPU AOT dump."""
    from torch._dynamo.backends.common import aot_autograd
    from torch._guards import TracingContext

    hidden, logits_indices, md, chunk = F._step_inputs(0)
    calls = []
    r = _ws_runner(calls, 0, aux=chunk.aux_hidden_states)
    kv_cache = torch.zeros(64, F.HIDDEN)
    forward, fused = r._whole_step_bodies

    def backbone_writing_kv(self, input_ids, positions):
        h, aux = forward(self, input_ids, positions)
        torch.ops.ws9_w2_region_test.write_cache(kv_cache, h)
        return h, aux

    r._whole_step_bodies = (backbone_writing_kv, fused)
    metas, outs = [], []

    def fw(gm, example_inputs):
        metas.append(TracingContext.get().fw_metadata)
        outs.append(next(n for n in gm.graph.nodes if n.op == "output").args[0])
        return gm

    torch._dynamo.reset()
    region = torch.compile(
        T._uncompiled(TPUModelRunner._whole_step_post),
        backend=aot_autograd(fw_compiler=fw, keep_inference_input_mutations=False),
        fullgraph=True,
    )
    r._whole_step_post = lambda *a: region(r, *a)
    prep = W.WholeStepPrep(md, NUM_REQS, chunk, logits_indices)
    with (
        _TargetStep()(),
        patch.object(T, "synchronize_tensors", lambda *a, **k: None),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=F._host_copy(calls)
        ),
    ):
        r._whole_step_launch(_input_ids(0), prep)
    assert kv_cache.abs().sum() > 0  # the write reached the real cache
    (meta,) = metas
    mutated = [i for i, info in enumerate(meta.input_info) if info.mutates_data]
    # target KV cache, draft cache, seq_lens buffer.
    assert len(mutated) == 3, mutated
    # 5 user outputs (tokens, counter, drafts, src, rejected) + 3 write-backs.
    assert len(outs[0]) == 5 + 3, len(outs[0])
    torch._dynamo.reset()


def test_split_regions_are_one_graph_each(env):
    from torch._dynamo.testing import CompileCounterWithBackend

    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP", "post_split")
    ids, target = _input_ids(0), _TargetStep()
    _, (out, drafts, src, rej), _ = _s6a_reference(0, ids, target)
    hidden, logits_indices, md, chunk = F._step_inputs(0)
    calls = []
    r = _ws_runner(calls, 0, aux=chunk.aux_hidden_states)
    counters = {}
    torch._dynamo.reset()
    for name in ("_whole_step_verify", "_whole_step_draft"):
        counters[name] = CompileCounterWithBackend("aot_eager")
        fn = torch.compile(
            T._uncompiled(getattr(TPUModelRunner, name)),
            backend=counters[name],
            fullgraph=True,
        )
        setattr(r, name, lambda *a, _fn=fn: _fn(r, *a))
    prep = W.WholeStepPrep(md, NUM_REQS, chunk, logits_indices)
    with (
        target(),
        patch.object(T, "synchronize_tensors", lambda *a, **k: None),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=F._host_copy(calls)
        ),
    ):
        launched = r._whole_step_launch(ids, prep)
    assert torch.equal(launched.out, out) and torch.equal(launched.src, src)
    assert torch.equal(launched.drafts, drafts)
    assert torch.equal(launched.num_rejected, rej)
    assert all(c.frame_count == 1 for c in counters.values()), counters
    torch._dynamo.reset()


# --- (6) aliasing: one compile per key, however the metadata shares tensors ---
#
# A served step's draft metadata holds the chunk context's query start locs,
# seq_lens and request distribution (`AttentionMetadataBuilder.build`), and
# the drafter's forward-context metadata holds the seq_lens buffer. A region
# that also took any of those as a separate argument would get one tensor by
# two routes: Dynamo then guards on the aliasing (no-aliasing on distinct
# tensors, `is` on shared ones), and a step whose metadata shares tensors
# differently from the one that traced the key recompiles mid-serving (the
# S6a program's 3 x ~18 s recompiles). Each step below is a fresh harness;
# the warm-up step's metadata holds its own tensors (as the dummies of
# `DFlashProposer._dummy_kv_update_inputs`), the served steps' the context's.
# The target step's forward context holds the same per-layer metadata object
# as the drafter's chunk (one dict in execute_model), read by the backbone.


def _md_reading_backbone(base):
    def backbone(self, input_ids, positions):
        hidden, aux = base(self, input_ids, positions)
        m = get_forward_context().attn_metadata["target_layer"]
        reads = m.query_start_loc.sum() + m.seq_lens.sum()
        reads = reads + m.request_distribution.sum()
        return hidden + reads.to(hidden.dtype) * 0, aux

    return backbone


def _aliasing_step(env, mode, seed, shared, regions, apply_top_k=False, extra=None):
    """One whole-step launch through the compiled ``regions`` (name ->
    compiled fn). ``extra(chunk)`` -> (region name, extra argument) feeds
    one region an extra tensor (the fault control)."""
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP", mode)
    hidden, logits_indices, md, chunk = F._step_inputs(seed)
    ctx = chunk.attn_ctx
    if not shared:
        chunk.attn_metadata = SimpleNamespace(
            query_start_loc=ctx.query_start_loc.clone(),
            seq_lens=ctx.seq_lens.clone(),
            request_distribution=ctx.request_distribution.clone(),
        )
    calls = []
    r = _ws_runner(calls, seed, aux=chunk.aux_hidden_states)
    base, fused = r._whole_step_bodies
    r._whole_step_bodies = (_md_reading_backbone(base), fused)
    r._sampler_applies_top_k = lambda: apply_top_k
    fault_name, fault_arg = extra(chunk) if extra is not None else (None, None)
    for name, fn in regions.items():
        more = (fault_arg,) if name == fault_name else ()
        setattr(r, name, lambda *a, _fn=fn, _more=more: _fn(r, *a, *_more))
    target = _TargetStep(scale=1.5 + seed)
    target.ctx.attn_metadata["target_layer"] = chunk.attn_metadata
    prep = W.WholeStepPrep(md, NUM_REQS, chunk, logits_indices)
    with (
        target(),
        patch.object(T, "synchronize_tensors", lambda *a, **k: None),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=F._host_copy(calls)
        ),
    ):
        return r._whole_step_launch(_input_ids(seed), prep)


_REGIONS = {
    "post": ("_whole_step_post",),
    "post_split": ("_whole_step_verify", "_whole_step_draft"),
}


def _compiled_regions(mode, bodies=None):
    from torch._dynamo.testing import CompileCounterWithBackend

    counters, regions = {}, {}
    for name in _REGIONS[mode]:
        counters[name] = CompileCounterWithBackend("aot_eager")
        body = (bodies or {}).get(name) or T._uncompiled(getattr(TPUModelRunner, name))
        regions[name] = torch.compile(body, backend=counters[name], fullgraph=True)
    return counters, regions


def _warm_then_served(env, mode, regions, extra=None):
    """Two keys (apply_top_k off / on), each warmed then served twice."""
    for apply_top_k in (False, True):
        for seed, shared in ((0, False), (0, True), (1, True)):
            _aliasing_step(env, mode, seed, shared, regions, apply_top_k, extra)


@pytest.mark.parametrize("mode", ["post", "post_split"])
def test_one_compile_per_key_warm_and_served(env, mode):
    torch._dynamo.reset()
    counters, regions = _compiled_regions(mode)
    _warm_then_served(env, mode, regions)
    frames = {name: c.frame_count for name, c in counters.items()}
    # Two keys for the programs holding the verify (apply_top_k is a
    # constant of the keyed verify), one for the draft launch, which has no
    # sampler constant.
    expected = {
        "_whole_step_post": 2,
        "_whole_step_verify": 2,
        "_whole_step_draft": 1,
    }
    assert frames == {name: expected[name] for name in frames}, frames
    torch._dynamo.reset()


def _with_extra(name):
    """``name``'s body with one more tensor argument that it reads (the
    pre-fix call shape: a context tensor next to the metadata holding it)."""
    body = T._uncompiled(getattr(TPUModelRunner, name))

    def faulty(self, *args):
        *args, extra = args
        out = body(self, *args)
        return (out[0] + (extra.sum() * 0).to(out[0].dtype), *out[1:])

    return faulty


@pytest.mark.parametrize(
    "mode,name,field",
    [
        ("post", "_whole_step_post", "request_distribution"),
        ("post", "_whole_step_post", "query_start_loc"),
        ("post_split", "_whole_step_draft", "seq_lens"),
    ],
)
def test_one_compile_per_key_fault_control_double_route(env, mode, name, field):
    """Fault control of the test above: a region that also takes a context
    tensor its metadata holds compiles once more per key (the warm-up's
    metadata did not alias it, the served step's does)."""
    torch._dynamo.reset()
    counters, regions = _compiled_regions(mode, {name: _with_extra(name)})
    _warm_then_served(
        env, mode, regions, extra=lambda chunk: (name, getattr(chunk.attn_ctx, field))
    )
    keys = 2 if name != "_whole_step_draft" else 1
    assert counters[name].frame_count == 2 * keys, counters[name].frame_count
    torch._dynamo.reset()


def test_post_reads_the_seq_lens_buffer_off_the_draft_metadata_only(env):
    """The "post" launch passes no tensor the drafter's forward context or
    the draft metadata already holds; the seq_lens buffer it asserts on is
    the one in the drafter's metadata."""
    captured = []
    hidden, logits_indices, md, chunk = F._step_inputs(0)
    calls = []
    r = _ws_runner(calls, 0, aux=chunk.aux_hidden_states)

    def region(*args):
        captured.append(args)
        return T._uncompiled(TPUModelRunner._whole_step_post)(r, *args)

    r._whole_step_post = region
    prep = W.WholeStepPrep(md, NUM_REQS, chunk, logits_indices)
    with (
        _TargetStep()(),
        patch.object(T, "synchronize_tensors", lambda *a, **k: None),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=F._host_copy(calls)
        ),
    ):
        r._whole_step_launch(_input_ids(0), prep)
    ((input_ids, positions, draft_globals, verify_args, md_tuple, consts),) = captured
    assert all(not isinstance(c, torch.Tensor) for c in consts)
    held = {id(t) for m in md_tuple for t in vars(m).values()}
    buf = W.draft_seq_lens_buffer(draft_globals)
    assert buf is r.drafter._fold_seq_lens[RP]
    args = [input_ids, positions, *verify_args]
    passed = [id(a) for a in args if isinstance(a, torch.Tensor)]
    assert len(passed) == len(set(passed))
    assert not (set(passed) & (held | {id(buf)}))


# --- (6) guards on the target step's metadata values ------------------------
# vLLM compiles the backbone from one guard-free trace, so the Python values it
# reads off the forward context are constants of today's program. A region that
# kept their guards recompiled on served steps whenever one changed (a served
# run recompiled the "post" program about every 40 s at one key).


def _entry(name, guard_type):
    return SimpleNamespace(name=name, guard_type=guard_type)


def test_guard_filter_drops_only_target_context_value_guards():
    src = W.TARGET_CONTEXT_SOURCE
    entries = [
        _entry(src + "attn_metadata['n']", "CONSTANT_MATCH"),
        _entry(src + "attn_metadata['n']", "EQUALS_MATCH"),
        _entry(src + "attn_metadata", "TYPE_MATCH"),
        _entry(src + "attn_metadata['scale']", "TENSOR_MATCH"),
        _entry("G['__import_vllm_dot_forward_context']._forward_context", "TYPE_MATCH"),
        _entry("L['draft_globals'].forward_context.attn_metadata['k']", "EQUALS_MATCH"),
        _entry("L['input_ids']", "TENSOR_MATCH"),
        _entry("", "GLOBAL_STATE"),
    ]
    assert W.guard_filter(entries) == [False, False, False, True, True, True, True, True]


def test_backbone_regions_compile_with_the_guard_filter():
    import inspect

    for name in ("_whole_step_post", "_whole_step_verify"):
        ctx = inspect.getclosurevars(getattr(TPUModelRunner, name)).nonlocals["self"]
        assert ctx._hooks.guard_filter_fn is W.guard_filter, name
    ctx = inspect.getclosurevars(TPUModelRunner._whole_step_draft).nonlocals["self"]
    assert ctx._hooks.guard_filter_fn is None


def _swap_body(x, draft_globals):
    """A backbone read of the target's metadata int, then a drafter read of
    its own after the region's global swap."""
    n = get_forward_context().attn_metadata["n"]
    y = x * get_forward_context().attn_metadata["scale"] + n
    saved = W.swap_step_globals(draft_globals)
    k = get_forward_context().attn_metadata["k"]
    W.swap_step_globals(saved)
    return y + k


def _swap_frames(filtered, steps):
    from torch._dynamo.testing import CompileCounterWithBackend

    torch._dynamo.reset()
    counter = CompileCounterWithBackend("aot_eager")
    opts = {"guard_filter_fn": W.guard_filter} if filtered else None
    fn = torch.compile(_swap_body, backend=counter, fullgraph=True, options=opts)
    outs = []
    for n, k in steps:
        ctx = SimpleNamespace(attn_metadata={"scale": torch.tensor(2.0), "n": n})
        draft = W.StepGlobals(
            SimpleNamespace(attn_metadata={"k": k}), None, None, None
        )
        with override_forward_context(ctx):
            outs.append(fn(torch.ones(2), draft))
    torch._dynamo.reset()
    return counter.frame_count, outs


def test_guard_filter_target_ints_do_not_recompile():
    frames, outs = _swap_frames(True, [(3, 5), (4, 5), (9, 5)])
    assert frames == 1
    # The first trace's value is the program's constant, as in vLLM's
    # guard-free backbone trace.
    assert all(torch.equal(o, outs[0]) for o in outs)


def test_guard_filter_fault_control_unfiltered_recompiles_per_value():
    frames, outs = _swap_frames(False, [(3, 5), (4, 5), (9, 5)])
    assert frames == 3
    assert not torch.equal(outs[0], outs[1])


def test_guard_filter_keeps_the_drafter_metadata_guards():
    frames, outs = _swap_frames(True, [(3, 5), (3, 6)])
    assert frames == 2
    assert not torch.equal(outs[0], outs[1])


def _int_reading_backbone(base):
    def backbone(self, input_ids, positions):
        hidden, aux = base(self, input_ids, positions)
        n = get_forward_context().attn_metadata["max_seq_len"]
        return hidden + n * 0, aux

    return backbone


@pytest.mark.parametrize("mode", ["post", "post_split"])
@pytest.mark.parametrize("filtered", [True, False])
def test_served_metadata_ints_one_compile_per_key(env, mode, filtered):
    """The real region bodies over steps whose target metadata carries a
    Python int that changes every step (as a served step's max length does):
    one compile per key with the filter; the fault control (no filter)
    compiles once per value."""
    from torch._dynamo.testing import CompileCounterWithBackend

    torch._dynamo.reset()
    name = _REGIONS[mode][0]
    counter = CompileCounterWithBackend("aot_eager")
    opts = {"guard_filter_fn": W.guard_filter} if filtered else None
    body = T._uncompiled(getattr(TPUModelRunner, name))
    region = torch.compile(body, backend=counter, fullgraph=True, options=opts)
    other = {
        n: T._uncompiled(getattr(TPUModelRunner, n)) for n in _REGIONS[mode][1:]
    }
    steps = (100, 104, 108)
    for max_seq_len in steps:
        env.setenv("TPU_MINIMAX_M3_WHOLE_STEP", mode)
        hidden, logits_indices, md, chunk = F._step_inputs(0)
        calls = []
        r = _ws_runner(calls, 0, aux=chunk.aux_hidden_states)
        base, fused = r._whole_step_bodies
        r._whole_step_bodies = (_int_reading_backbone(base), fused)
        setattr(r, name, lambda *a: region(r, *a))
        for n, fn in other.items():
            setattr(r, n, lambda *a, _fn=fn: _fn(r, *a))
        target = _TargetStep()
        target.ctx.attn_metadata["max_seq_len"] = max_seq_len
        prep = W.WholeStepPrep(md, NUM_REQS, chunk, logits_indices)
        with (
            target(),
            patch.object(T, "synchronize_tensors", lambda *a, **k: None),
            patch.object(
                AsyncTPUCopyState,
                "from_device_chunks",
                side_effect=F._host_copy(calls),
            ),
        ):
            r._whole_step_launch(_input_ids(0), prep)
    assert counter.frame_count == (1 if filtered else len(steps))
    torch._dynamo.reset()


# --- (7) a warm key's cache miss takes today's path -------------------------


def _miss_runner(env, region):
    hidden, logits_indices, md, chunk = F._step_inputs(0)
    calls = []
    r = _ws_runner(calls, 0, aux=chunk.aux_hidden_states)
    r._whole_step_post = lambda *a: region(r, *a)
    # The harness's compiled-call stand-in logs into the call list.
    r._compiled_call = lambda name, fn, *a: fn(*a)
    r._fused_post_counts = [0, 0]
    aux = chunk.aux_hidden_states

    def backbone(self, input_ids, positions):
        # The stand-in's body without its call log (a guarded list length).
        scale = get_forward_context().attn_metadata["scale"]
        pad = token_padding._padding_state.get_local_padding_mask(input_ids.shape[0])
        hidden = self.embed[input_ids.long()] * scale + positions[:, None] * 0.01
        return hidden + pad.sum().to(hidden.dtype), list(aux)

    r._whole_step_bodies = (backbone, r._whole_step_bodies[1])
    prep = W.WholeStepPrep(md, NUM_REQS, chunk, logits_indices)

    def launch(scale_dtype=torch.float32):
        # The stand-ins log into these lists and the trace guards their
        # lengths: each launch starts them alike.
        calls.clear()
        r.drafter.calls.clear()
        r._fused_post_counts[0] += 1  # as `_whole_step_prep` tallies
        r._fused_post_counts[1] += 1
        target = _TargetStep()
        target.ctx.attn_metadata["scale"] = torch.tensor(1.5, dtype=scale_dtype)
        with (
            target(),
            patch.object(T, "synchronize_tensors", lambda *a, **k: None),
            patch.object(
                AsyncTPUCopyState,
                "from_device_chunks",
                side_effect=F._host_copy(calls),
            ),
        ):
            return r._whole_step_launch(_input_ids(0), prep)

    return r, launch


def _post_region():
    from torch._dynamo.testing import CompileCounterWithBackend

    counter = CompileCounterWithBackend("aot_eager")
    body = T._uncompiled(TPUModelRunner._whole_step_post)
    region = torch.compile(
        body,
        backend=counter,
        fullgraph=True,
        options={"guard_filter_fn": W.guard_filter},
    )
    return counter, region


@pytest.mark.parametrize("skip_stance", [False, True])
def test_warm_key_miss_runs_nothing_and_takes_todays_path(env, caplog, skip_stance):
    """A warm key whose lookup misses (a kept guard fails: the target md
    tensor's dtype) runs nothing, compiles nothing, logs Dynamo's guard
    failure and returns None, with the prep's tally taken back; under the
    skip-guard stance too."""
    torch._dynamo.reset()
    counter, region = _post_region()
    r, launch = _miss_runner(env, region)
    assert launch() is not None
    assert launch() is not None
    assert counter.frame_count == 1
    counter_before = r._synthetic_rng_counter
    stance = (
        torch.compiler.set_stance("default", skip_guard_eval_unsafe=True)
        if skip_stance
        else contextlib.nullcontext()
    )
    with stance, caplog.at_level("WARNING"):
        assert launch(torch.float64) is None
    assert counter.frame_count == 1
    assert r._synthetic_rng_counter is counter_before
    assert r._fused_post_counts == [2, 2]
    assert "missed its programs at warm key" in caplog.text
    assert "float64" in caplog.text or "dtype" in caplog.text
    torch._dynamo.reset()


def test_warm_key_miss_fault_control_a_new_key_compiles(env):
    """Fault control: the same step at a key not launched before compiles
    and launches."""
    torch._dynamo.reset()
    counter, region = _post_region()
    r, launch = _miss_runner(env, region)
    assert launch() is not None
    frames = counter.frame_count
    r._whole_step_keys.clear()
    assert launch(torch.float64) is not None
    assert counter.frame_count > frames
    torch._dynamo.reset()


def test_guard_filter_logs_the_dropped_guards(caplog):
    src = W.TARGET_CONTEXT_SOURCE
    entries = [
        SimpleNamespace(
            name=src + "attn_metadata['n']",
            guard_type="CONSTANT_MATCH",
            has_value=True,
            value=7,
        ),
        SimpleNamespace(name="L['x']", guard_type="TENSOR_MATCH", has_value=False),
    ]
    with caplog.at_level("INFO"):
        assert W.guard_filter(entries) == [False, True]
    assert "dropped 1 value guards" in caplog.text
    assert "attn_metadata['n'] CONSTANT_MATCH=7" in caplog.text


def test_guard_filter_log_survives_an_unreprable_value(caplog):
    """A guard can hold the target AttentionMetadata itself; its dataclass
    repr raises on the unset init=False fields. The log must not (the served
    perf run died in Dynamo's guard build on it)."""
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

    md = AttentionMetadata(input_positions=None)
    with pytest.raises(AttributeError):
        repr(md)
    src = W.TARGET_CONTEXT_SOURCE
    entries = [
        SimpleNamespace(
            name=src + "attn_metadata['layer.0']",
            guard_type="ID_MATCH",
            has_value=True,
            value=md,
        ),
        SimpleNamespace(
            name=src + "attn_metadata['k']",
            guard_type="CONSTANT_MATCH",
            has_value=True,
            value=(1, 2),
        ),
        SimpleNamespace(name="L['x']", guard_type="TENSOR_MATCH", has_value=False),
    ]
    with caplog.at_level("INFO"):
        assert W.guard_filter(entries) == [False, False, True]
    assert "ID_MATCH=<AttentionMetadata>" in caplog.text
    assert "attn_metadata['k'] CONSTANT_MATCH=(1, 2)" in caplog.text


def test_whole_step_tally_logs_the_split(caplog):
    r = SimpleNamespace(_FUSED_POST_TALLY_EVERY=4, _whole_step_misses={("k",): 1})
    tally = TPUModelRunner._whole_step_tally.__get__(r)
    with caplog.at_level("INFO"):
        for _ in range(3):
            tally(0)
            tally(1)
        tally(2)
        tally(0)
    assert r._whole_step_counts == [4, 3, 1]
    assert "whole-step 3 / 4 spec decode steps (75.0%), warm-key misses 1" in (
        caplog.text
    )


# --- (8) the warm set: every sampler variant; no compile after the warm-up ---


VOCAB = T.CANDIDATE_BLOCK * 64


def _set_batch(batch, sampling_list, vocab=VOCAB):
    """vLLM InputBatch's sampling state for requests with these
    SamplingParams overrides (gpu_input_batch.add_request: top-p below 1 and
    0 < top-k < vocab count; another top-k is stored as the vocab size)."""
    top_k = [s.get("top_k", 0) for s in sampling_list]
    batch.no_top_p = all(s.get("top_p", 1.0) >= 1.0 for s in sampling_list)
    batch.no_top_k = not any(0 < k < vocab for k in top_k)
    batch.top_k_cpu_tensor = torch.tensor(
        [k if 0 < k < vocab else vocab for k in top_k], dtype=torch.int32
    )
    return batch


SAMPLER_METHODS = (
    "_topk_candidate_blocks",
    "_keyed_sampler_variants",
    "_sampler_variant_sampling",
    "_sampler_topk_candidates",
    "_sampler_applies_topk_topp",
    "_sampler_applies_top_k",
    "_whole_step_sampler_consts",
    "_whole_step_key",
)


def _bind_sampler(r):
    for name in SAMPLER_METHODS:
        setattr(r, name, getattr(TPUModelRunner, name).__get__(r))
    return r


@pytest.mark.parametrize("blocks", [0, 8])
def test_sampler_variants_are_the_key_selector_values(env, blocks):
    """The warmed variants are exactly the (topk candidates, top-k/top-p,
    top-k) values the key's selectors give on served batches, and each
    variant's warm-up sampling params reach it."""
    env.setenv("TPU_SAMPLER_TOPK_CANDIDATES", str(blocks))
    r = _bind_sampler(
        SimpleNamespace(
            vocab_size=VOCAB,
            speculative_config=SimpleNamespace(num_speculative_tokens=7),
            input_batch=SimpleNamespace(),
        )
    )
    variants = r._keyed_sampler_variants()
    assert len(variants) == len(set(variants)) == 3 + bool(blocks)
    for v in variants:
        _set_batch(r.input_batch, [r._sampler_variant_sampling(v)] * 3)
        assert r._whole_step_sampler_consts(3) == v, v
    reached = set()
    grid = [
        {"top_p": p, "top_k": k}
        for p in (1.0, 0.95)
        for k in (0, 1, 4, 5, 20, VOCAB - 1, VOCAB)
    ]
    for sampling in grid:
        _set_batch(r.input_batch, [sampling] * 2)
        reached.add(r._whole_step_sampler_consts(2))
        _set_batch(r.input_batch, [sampling, {}])  # mixed with a plain request
        reached.add(r._whole_step_sampler_consts(2))
    assert reached == set(variants)
    assert {(0, False, True), (0, True, False), (0, True, True)} <= set(variants)
    assert any(v[0] for v in variants) == bool(blocks)


C16_PADDED_REQS = 8


def _c16_key(tokens, variant):
    return ("all", tokens, C16_PADDED_REQS, tokens, *variant, True)


def _warm_runner(env, traces=True, ready=True):
    """The c16 served shapes (`F._c16_runner`: K=7, keys T8/16/24 at 8
    padded reqs) and a warm-up batch stand-in whose decode steps record the
    whole-step key a served step of that batch launches."""
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP", "all")
    env.setenv("TPU_SAMPLER_KEYED_ROW_SPLIT", "1")
    env.delenv("TPU_SAMPLER_TOPK_CANDIDATES", raising=False)
    r, _ = F._c16_runner()
    r.vocab_size = VOCAB
    r._whole_step_ready = ready
    _bind_sampler(r)
    for name in ("_whole_step_warm_counts", "_warmup_whole_step_sampler_variants"):
        setattr(r, name, getattr(TPUModelRunner, name).__get__(r))
    r.batches = []

    def batch(R, P, greedy=True, *, short=False, sampling=None, **kw):
        assert not greedy and short
        r.batches.append((R, sampling))
        if not traces:
            return
        _set_batch(r.input_batch, [sampling or {}] * R)
        tokens = T._get_padded_token_len(r.num_tokens_paddings, R * (1 + F.C16_K))
        rp = T._get_padded_num_reqs_with_upper_limit(R, r.max_num_reqs)
        r.__dict__.setdefault("_whole_step_keys", set()).add(
            r._whole_step_key(
                tokens,
                rp,
                tokens,
                r._whole_step_sampler_consts(R),
                SimpleNamespace(use_max_model_len=True),
            )
        )

    r._warmup_spec_batch = batch
    return r


def test_warmup_traces_every_sampler_variant_of_each_whole_step_bucket(env):
    """c16: the grid's temperature-only batches trace (0, False, True) at
    T8/16/24; the whole-step warm-up adds the top-p and top-k+top-p variants
    (the served top-p key ('all', T, 8, T, 0, True, False, True) included)
    and skips what is traced already."""
    r = _warm_runner(env)
    assert r._whole_step_warm_counts() == [(1, 8, 8), (2, 16, 8), (3, 24, 8)]
    r._whole_step_keys = {_c16_key(t, (0, False, True)) for t in (8, 16, 24)}
    before = set(r._whole_step_keys)
    r._warmup_whole_step_sampler_variants(16)
    assert r.batches == [
        (R, s)
        for R in (1, 2, 3)
        for s in ({"top_p": 0.95, "top_k": 20}, {"top_p": 0.95})
    ]
    assert r._whole_step_keys - before == {
        _c16_key(t, v) for t in (8, 16, 24) for v in ((0, True, True), (0, True, False))
    }
    assert _c16_key(8, (0, True, False)) == ("all", 8, 8, 8, 0, True, False, True)
    # A second warm-up traces nothing new.
    r.batches.clear()
    r._warmup_whole_step_sampler_variants(16)
    assert r.batches == []


def test_warmup_sampler_variants_from_nothing(env):
    r = _warm_runner(env)
    r._warmup_whole_step_sampler_variants(16)
    assert len(r.batches) == 9
    assert r._whole_step_keys == {
        _c16_key(t, v) for t in (8, 16, 24) for v in r._keyed_sampler_variants()
    }


def test_warmup_logs_shapes_it_did_not_trace(env, caplog):
    r = _warm_runner(env, traces=False)
    with caplog.at_level("WARNING"):
        r._warmup_whole_step_sampler_variants(16)
    assert len(r.batches) == 9
    assert "the warm-up did not trace 9" in caplog.text


def test_warmup_warms_only_the_allowed_token_buckets(env):
    r = _warm_runner(env)
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP_TOKENS", "16,24")
    assert r._whole_step_warm_counts() == [(2, 16, 8), (3, 24, 8)]
    r._warmup_whole_step_sampler_variants(16)
    assert sorted({R for R, _ in r.batches}) == [2, 3]
    assert {key[1] for key in r._whole_step_keys} == {16, 24}


@pytest.mark.parametrize("flag,ready", [("0", True), ("all", False)])
def test_warmup_sampler_variants_off_without_the_whole_step(env, flag, ready):
    r = _warm_runner(env, ready=ready)
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP", flag)
    r._warmup_whole_step_sampler_variants(16)
    assert r.batches == []


def test_warmup_end_marks_the_whole_step_warm():
    import inspect

    src = inspect.getsource(TPUModelRunner._warmup_spec_decode)
    # Both warm-up branches (bucket grid and count sweep) reach the variant
    # warm-up, and the warm-up's end arms the no-compile gate.
    assert src.count("_warmup_whole_step_sampler_variants(") == 1
    assert src.index("_warmup_whole_step_sampler_variants(") > src.index(
        "elif self.scheduler_config.max_num_seqs > 1:"
    )
    assert "self._whole_step_warm_done = True" in src
    assert TPUModelRunner._whole_step_warm_done is False


@pytest.mark.parametrize(
    "tokens,taken",
    [("", True), ("16", True), (" 16 , 24 ", True), ("8,24", False), ("8", False), ("16/24", True), ("8/24", False)],
)
def test_gate_tokens_keeps_unlisted_buckets_on_todays_path(env, tokens, taken):
    """TPU_MINIMAX_M3_WHOLE_STEP_TOKENS: only listed token buckets take the
    whole step (unset: all); a refused step is tallied as "tokens gate" and
    not by the fused post-backbone tally here."""
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP_TOKENS", tokens)
    _, _, md, chunk = F._step_inputs()
    r = _gate_runner()
    kw = {**_gate_kw(md, chunk), "num_tokens_padded": 16}
    prep = _gate(r, kw, chunk)
    assert (prep is not None) is taken
    if not taken:
        assert r._whole_step_skips == {"tokens gate": 1}
        assert getattr(r, "_fused_post_counts", None) is None


def test_tokens_gate_rejects_a_malformed_list(env):
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP_TOKENS", "8,x")
    with pytest.raises(ValueError, match="TPU_MINIMAX_M3_WHOLE_STEP_TOKENS"):
        W.allowed_tokens()
    env.delenv("TPU_MINIMAX_M3_WHOLE_STEP_TOKENS")
    assert W.allowed_tokens() is None and W.tokens_allowed(512)


def test_gate_after_warmup_sends_an_unwarmed_key_to_todays_path(env, caplog):
    """Once the warm-up finished, a step at a key it did not trace takes
    today's path (nothing launches, so nothing compiles), tallied as
    "unwarmed key" with per-key counts logged at 1 and 10; a warmed key is
    taken. Fault controls: before the warm-up's end, or with
    TPU_MINIMAX_M3_WHOLE_STEP_SERVE_COMPILE=1, the new key is taken (its
    launch compiles, today's behaviour)."""
    _, _, md, chunk = F._step_inputs()
    r = _gate_runner()
    kw = _gate_kw(md, chunk)
    key = r._whole_step_key(
        TOKENS, md.draft_lengths.shape[0], TOKENS, (0, False, True), chunk.attn_ctx
    )
    assert _gate(r, kw, chunk) is not None  # warm-up: taken
    r._whole_step_warm_done = True
    r._fused_post_counts = [0, 0]
    with caplog.at_level("WARNING"):
        for _ in range(10):
            assert _gate(r, kw, chunk) is None
    assert r._whole_step_unwarmed_keys == {key: 10}
    assert r._whole_step_skips == {"unwarmed key": 10}
    assert r._fused_post_counts == [0, 0]
    assert sum("was not warmed (" in m for m in caplog.messages) == 2
    r._whole_step_keys = {key}
    assert _gate(r, kw, chunk) is not None
    r._whole_step_keys = set()
    env.setenv("TPU_MINIMAX_M3_WHOLE_STEP_SERVE_COMPILE", "1")
    assert _gate(r, kw, chunk) is not None


def test_gate_key_is_the_launch_key(env):
    """The key the gate checks is the key `_whole_step_launch` records."""
    ids = _input_ids(0)
    r, launched, _ = _whole_step(0, "post", ids, _TargetStep(), env)
    assert launched is not None
    _, logits_indices, md, chunk = F._step_inputs(0)
    key = r._whole_step_key(
        ids.shape[0],
        md.draft_lengths.shape[0],
        logits_indices.shape[0],
        r._whole_step_sampler_consts(NUM_REQS),
        chunk.attn_ctx,
    )
    assert r._whole_step_keys == {key}


def test_whole_step_tally_logs_unwarmed_keys(caplog):
    r = SimpleNamespace(
        _FUSED_POST_TALLY_EVERY=1, _whole_step_unwarmed_keys={("k",): 3}
    )
    with caplog.at_level("INFO"):
        TPUModelRunner._whole_step_tally(r, 0)
    assert "unwarmed by key {('k',): 3}" in caplog.text


def _padding_mask_frames(monkeypatch, splits, dedupe_mask=False):
    """The real MKB anchor operand list (`mkb_backbone._anchor_operands`) read
    in a guarded region trace over steps whose row split points the reused
    token padding mask at another tensor (the least recent freed).
    ``dedupe_mask`` (fault control) runs the mask through the id() dedupe as
    the anchor did."""
    import gc
    import types

    import vllm.distributed
    from torch._dynamo.testing import CompileCounterWithBackend

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import token_padding
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone

    rank = torch.zeros((1, 1), dtype=torch.int32)
    monkeypatch.setattr(pallas_all_reduce, "armed_rank", lambda ranks: rank)
    group = types.SimpleNamespace(ranks=[0])
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: group)
    plan = types.SimpleNamespace(sites=[], norm_keys={})
    if dedupe_mask:
        real = mkb_backbone._anchor_operands

        def operands(inner, plan):
            out = real(inner, plan)
            seen = {id(t) for t in out[:-1]}
            return out[:-1] + [t for t in out[-1:] if id(t) not in seen]

        monkeypatch.setattr(mkb_backbone, "_anchor_operands", operands)

    torch._dynamo.reset()
    state = token_padding.TokenPaddingState(
        local_padding_mask=torch.zeros(16, dtype=torch.bool), reuse=True
    )
    state.REUSED_MASKS = 2
    monkeypatch.setattr(token_padding, "_padding_state", state)
    counter = CompileCounterWithBackend("aot_eager")

    def body(x):
        ops = mkb_backbone._anchor_operands(None, plan)
        return x + ops[0][0, 0] * 0 + ops[-1][:8].float()

    fn = torch.compile(
        body, backend=counter, fullgraph=True,
        options={"guard_filter_fn": W.guard_filter},
    )
    outs = []
    for valid in splits:
        state.update(valid, 8)
        gc.collect()
        outs.append(fn(torch.zeros(8)))
    return counter.frame_count, outs


def test_anchor_padding_mask_switch_does_not_drop_the_region_program(monkeypatch):
    splits = [3, 5, 6, 2, 3]
    frames, outs = _padding_mask_frames(monkeypatch, splits)
    assert frames == 1
    # The mask is a graph input: each step reads its own split's mask.
    for valid, out in zip(splits, outs):
        want = torch.zeros(8)
        want[valid:] = 1.0
        assert torch.equal(out, want), (valid, out)


def test_anchor_padding_mask_fault_control_id_dedupe_recompiles(monkeypatch):
    frames, _ = _padding_mask_frames(monkeypatch, [3, 5, 6, 2, 3], dedupe_mask=True)
    assert frames > 1
