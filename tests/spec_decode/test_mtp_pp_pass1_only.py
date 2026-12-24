# SPDX-License-Identifier: Apache-2.0
"""MTP draft step 0 as the KV-only pass alone under a pipeline
(TPU_PP_MTP_PASS1_ONLY with TPU_PP_MTP_PREFILL_KV).

CPU tests of the proposer side: which workers take the mode, what the load
step builds and logs (and that the switch off, or a worker the mode does not
fit, builds what the base builds), that a propose writes the same draft
caches as the single full pass without running the full layer, materializes
the writes, logs its serving evidence once and returns placeholders, that
precompile skips what never runs, that pass 1 follows the draft's compile
sizes, and that the switch is registered and stays out of the compile key.
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm_torchtpu.spec_decode.eagle3 as e3
from tests.spec_decode.test_mtp_kv_only import (
    _COMPILED_DRAFT_HELPERS,
    DRAFT_LAYER,
    KNR,
    _build_proposer,
    _chunk,
    _eager_body,
    _make_proposer,
    _patch_builder,
    _record_logs,
    _Req,
    _ReqSpec,
    _ToyDraft,
    _ToyKvOnly,
    _ToyWorld,
)
from vllm_torchtpu import envs

P1_LOAD_LINE = (
    "MTP draft step 0 runs only its KV-only pass: no draft token is read on "
    "this worker, so the full draft layer never runs."
)
P1_FALLBACK = "cannot run its KV-only pass alone"
P5_PREFIX = "MTP pass-1-only draft step 0 ran: "


@pytest.fixture(autouse=True)
def _switch_on(monkeypatch):
    # The default; set here so the environment of the run cannot change it.
    monkeypatch.setattr(envs, "TPU_PP_MTP_PASS1_ONLY", True)


# ---------------------------------------------------------------------------
# Which workers take the mode
# ---------------------------------------------------------------------------


def _gate_proposer(case):
    proposer = _make_proposer()
    if case == "mock_runner":
        proposer.runner = MagicMock()
    else:
        proposer.runner = SimpleNamespace(
            _pp_mtp_kv_only=case != "not_pp_mtp",
            _dp_lockstep_enabled=lambda: case == "lockstep",
        )
    proposer.speculative_config.num_speculative_tokens = (
        2 if case == "two_drafts" else 1
    )
    proposer.vllm_config.kv_transfer_config = (
        None
        if case == "no_kv_transfer"
        else SimpleNamespace(
            is_kv_producer=case != "kv_consumer",
            is_kv_consumer=case in ("kv_consumer", "kv_both"),
        )
    )
    proposer.vllm_config.scheduler_config = SimpleNamespace(
        async_scheduling=case == "async_scheduling"
    )
    return proposer


@pytest.mark.parametrize(
    "case, expected",
    [
        ("pp_producer", True),
        ("switch_off", False),
        # No TPU_PP_MTP_PREFILL_KV, or not a pipeline (runner flag off).
        ("not_pp_mtp", False),
        # A flag that is not a real runner's bool.
        ("mock_runner", False),
        # What pp_validation enforces under PP today, checked here as well.
        ("two_drafts", False),
        ("no_kv_transfer", False),
        ("kv_consumer", False),
        # kv_both may decode a request itself.
        ("kv_both", False),
        ("async_scheduling", False),
        # EP-DP idle ranks replay the full layer.
        ("lockstep", False),
    ],
)
def test_pass1_only_requested(monkeypatch, case, expected):
    if case == "switch_off":
        monkeypatch.setattr(envs, "TPU_PP_MTP_PASS1_ONLY", False)
    proposer = _gate_proposer(case)
    logs = _record_logs(monkeypatch)
    assert proposer._pass1_only_requested() is expected
    if case == "lockstep":
        ((lvl, msg),) = logs
        assert lvl == "warning" and "EP-DP lockstep" in msg
    else:
        assert logs == []


# ---------------------------------------------------------------------------
# The load step
# ---------------------------------------------------------------------------


def _with_return_hidden(monkeypatch):
    """Gives the fake pass 1 the attribute the pass-2 eh-reuse build keys
    on, so that build would run if it were reached; records its calls."""
    import vllm_torchtpu.spec_decode.mtp_kv_only as kv_only

    fake = kv_only.MtpKvOnlyModel
    monkeypatch.setattr(
        kv_only,
        "MtpKvOnlyModel",
        type("_FakeWithHidden", (fake,), {"_return_hidden": False}),
    )
    pass2_builds = []

    def build_mtp_pass2_model(**kwargs):
        pass2_builds.append(kwargs)
        raise AssertionError("pass 2 must not be built on a pass-1-only worker")

    monkeypatch.setattr(kv_only, "build_mtp_pass2_model", build_mtp_pass2_model)
    return pass2_builds


@pytest.mark.parametrize("min_tokens", [0, 1024])
def test_build_pass1_only_ignores_min_tokens_and_builds_no_pass_2(
    monkeypatch, min_tokens
):
    """Pass 1 is all of draft step 0 here: built whatever
    TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS says, under its own compile prefix and
    the draft's config, with no gate and no pass-2 program."""
    proposer = _build_proposer(monkeypatch, min_tokens=min_tokens)
    proposer.draft_vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=[16, 32])
    )
    proposer.runner.num_reqs_paddings = [8, 16, 32]
    built = _patch_builder(monkeypatch)
    pass2_builds = _with_return_hidden(monkeypatch)
    proposer._pass1_only_requested = lambda: True
    logs = _record_logs(monkeypatch)

    proposer._build_mtp_kv_only_model()

    assert proposer._pass1_only is True
    assert proposer._mtp_kv_only_model is not None
    assert proposer._mtp_pass2_model is None and pass2_builds == []
    assert proposer._mtp_kv_only_min_tokens == 0
    (kwargs,) = built
    assert kwargs["prefix"] == "mtp_pass1_only"
    assert kwargs["vllm_config"] is proposer.draft_vllm_config
    assert kwargs["mtp"] is proposer.draft_model
    assert logs == [("info", P1_LOAD_LINE)]


@pytest.mark.parametrize(
    "setup", ["unsupported", "build_fails", "not_draft_layers", "pcp", "kv_shared"]
)
def test_build_pass1_only_keeps_the_full_layer_for_a_draft_it_cannot_serve(
    monkeypatch, setup
):
    """A draft pass 1 cannot serve keeps the full layer, and the warning says
    so with the reason; it never claims the mode, nor that
    TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS is set."""
    proposer = _build_proposer(monkeypatch, min_tokens=0)
    _patch_builder(
        monkeypatch,
        reason="not DSA" if setup == "unsupported" else None,
        raises=setup == "build_fails",
    )
    proposer._pass1_only_requested = lambda: True
    if setup == "not_draft_layers":
        proposer._draft_attn_layer_names = {"mtp.attn"}
    if setup == "pcp":
        proposer.runner._pcp_enabled = True
    if setup == "kv_shared":
        proposer._draft_kv_shared = True
    logs = _record_logs(monkeypatch)

    proposer._build_mtp_kv_only_model()

    assert proposer._pass1_only is False
    assert proposer._mtp_kv_only_model is None
    lvl, msg = logs[-1]
    assert lvl == "warning" and P1_FALLBACK in msg
    assert "keeps its weights and programs in HBM" in msg
    if setup == "unsupported":
        assert "(not DSA)" in msg
    assert not any("is set, but" in m for _, m in logs)
    assert not any(lvl == "info" for lvl, _ in logs)


@pytest.mark.parametrize("worker", ["switch_off", "kv_both"])
@pytest.mark.parametrize("min_tokens", [0, 1024])
def test_build_without_the_mode_matches_the_base(monkeypatch, worker, min_tokens):
    """With the switch off, or on a worker the mode does not fit, the load
    step builds and logs what it builds without this change: nothing with
    the flag off, the two-pass program under its own prefix with it on."""
    if worker == "switch_off":
        monkeypatch.setattr(envs, "TPU_PP_MTP_PASS1_ONLY", False)
    proposer = _build_proposer(monkeypatch, min_tokens=min_tokens)
    proposer.runner._pp_mtp_kv_only = True
    proposer.speculative_config.num_speculative_tokens = 1
    proposer.vllm_config.kv_transfer_config = SimpleNamespace(
        is_kv_producer=True, is_kv_consumer=worker == "kv_both"
    )
    proposer.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=False)
    built = _patch_builder(monkeypatch)
    logs = _record_logs(monkeypatch)

    proposer._build_mtp_kv_only_model()

    assert proposer._pass1_only is False
    if min_tokens == 0:
        assert proposer._mtp_kv_only_model is None
        assert built == [] and logs == []
        return
    assert proposer._mtp_kv_only_min_tokens == 1024
    (kwargs,) = built
    assert kwargs["prefix"] == "mtp_prefill_kv_only"
    ((lvl, msg),) = logs
    assert lvl == "info" and ">= 1024 tokens" in msg


def test_set_draft_compile_sizes_reaches_pass_1(monkeypatch):
    """Pipeline-chunk buckets added after load reach the draft's config, and
    pass 1, built on that config, sees them."""
    proposer = _build_proposer(monkeypatch, min_tokens=0)
    compilation_config = SimpleNamespace(compile_sizes=[16, 32, 64])
    proposer.draft_vllm_config = SimpleNamespace(compilation_config=compilation_config)
    built = _patch_builder(monkeypatch)
    proposer._pass1_only_requested = lambda: True
    proposer._build_mtp_kv_only_model()
    (kwargs,) = built

    chunk_buckets = [16, 24, 32, 48, 64]
    proposer.set_draft_compile_sizes(tuple(chunk_buckets))

    assert compilation_config.compile_sizes == chunk_buckets
    pass1_config = kwargs["vllm_config"].compilation_config
    assert pass1_config.compile_sizes == chunk_buckets


# ---------------------------------------------------------------------------
# A propose on a toy draft
# ---------------------------------------------------------------------------

# Prefill-only steps (K = 1), seeded from the just-sampled tokens on the
# device as the runner does under the pipeline. Chunk 0 (16 padded tokens):
# a prompt that completes, and an intermediate prefill chunk (discarded).
_PREFILL0 = [
    _ReqSpec("p0", 0, 6, 0, (13,), (13, -1)),
    _ReqSpec("p1", 3, 5, discard=True),
]
# Chunk 1 (8 padded tokens): a prompt's last chunk and a short prompt.
_PREFILL1 = [
    _ReqSpec("p2", 2, 4, 0, (21,), (21, -1)),
    _ReqSpec("p3", 0, 3, 0, (31,), (31, -1)),
]


def _prefill_run(
    monkeypatch,
    *,
    pass1_only,
    num_chunks,
    return_device,
    two_pass_gate=0,
    fence_kv=False,
):
    import torch._dynamo

    torch._dynamo.reset()
    # propose() runs its small helpers in @torch.compile(backend="tpu")
    # regions, which need a TPU device; on the CPU lane run their bodies.
    for name in _COMPILED_DRAFT_HELPERS:
        monkeypatch.setattr(
            e3.Eagle3Proposer, name, _eager_body(getattr(e3.Eagle3Proposer, name))
        )
    chunk_specs = [_PREFILL0, _PREFILL1][:num_chunks]
    specs = [sp for cs in chunk_specs for sp in cs]
    chunks, start = [], 0
    for cs, padded in zip(chunk_specs, (16, 8)):
        chunks.append(_chunk(cs, start, padded))
        start += len(cs)
    world = _ToyWorld(len(specs), 24, [sp.context for sp in specs])

    proposer = _make_proposer()
    proposer.speculative_config.num_speculative_tokens = 1
    proposer.draft_vllm_config = object()
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=len(specs), req_ids=[sp.rid for sp in specs]
        ),
        requests={
            sp.rid: _Req(list(range(100, 120)), sp.context)
            for sp in specs
            if sp.discard
        },
        device=torch.device("cpu"),
        num_tokens_paddings=[4, 8, 16, 32],
        max_num_reqs=4,
        num_reqs_max_model_len=KNR,
        num_reqs_most_model_len=None,
        uses_mrope=False,
        mesh=object(),
        _dp_lockstep_enabled=lambda: False,
        _dp_num_tokens_across_dp=lambda n: n,
        _has_mamba_state=False,
        _unified_kv_layout=False,
        # TPU_H2D_REUSE_STEADY's upload on the two-pass path (a plain copy).
        _upload_unless_unchanged=lambda slot, host, device=None: host.to("cpu"),
        # stage_h2d_upload's bookkeeping (the device_seed path's uploads).
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        # The runner fences the step's sampled-token copy behind the drafter.
        _fence_spec_kv_under_token_copy=fence_kv,
    )
    proposer._draft_attn_layer_names = {DRAFT_LAYER}
    proposer.draft_model = _ToyDraft(world)
    proposer.draft_chunks = chunks
    kv_only = _ToyKvOnly(world)
    proposer._mtp_kv_only_model = kv_only if pass1_only or two_pass_gate else None
    proposer._pass1_only = pass1_only
    # TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS: the two-pass step 0's gate.
    monkeypatch.setattr(envs, "TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS", two_pass_gate)
    proposer._mtp_kv_only_min_tokens = two_pass_gate

    @contextlib.contextmanager
    def fake_forward_context(attn_metadata, *_a, **_k):
        world.md = attn_metadata
        yield

    monkeypatch.setattr(e3, "set_forward_context", fake_forward_context)
    for name in ("set_model_tag", "set_vllm_model_wrapper_context"):
        monkeypatch.setattr(e3, name, lambda *a, **k: contextlib.nullcontext())
    syncs = []
    monkeypatch.setattr(
        e3,
        "synchronize_tensors",
        lambda *a, **k: syncs.append((a, k, kv_only.calls)),
    )
    logs = _record_logs(monkeypatch)
    kwargs = dict(
        sampled_token_ids=[],
        discard_sampled_tokens_req_indices=[
            i for i, sp in enumerate(specs) if sp.discard
        ],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(
            num_scheduled_tokens={sp.rid: sp.q_len for sp in specs},
            scheduled_spec_decode_tokens={},
        ),
        return_device=return_device,
        device_seed=torch.tensor(
            [sp.sampled[0] if sp.sampled else 0 for sp in specs], dtype=torch.int32
        ),
    )
    drafts = proposer.propose(**kwargs)
    return SimpleNamespace(
        proposer=proposer,
        kwargs=kwargs,
        drafts=drafts,
        world=world,
        kv_only=kv_only,
        syncs=syncs,
        logs=logs,
        num_reqs=len(specs),
    )


@pytest.mark.parametrize("return_device", [True, False], ids=["device", "host"])
@pytest.mark.parametrize("num_chunks", [1, 2])
def test_pass1_only_writes_every_row_like_the_single_pass(
    monkeypatch, num_chunks, return_device
):
    """Pass 1 alone leaves the draft caches the single full pass leaves,
    the full layer never runs, the writes are materialized once before
    propose returns (nothing else roots them), and the drafts are
    placeholders of the usual shape."""
    opts = dict(num_chunks=num_chunks, return_device=return_device)
    ref = _prefill_run(monkeypatch, pass1_only=False, **opts)
    new = _prefill_run(monkeypatch, pass1_only=True, **opts)

    assert ref.world.step0_rows_seen == [16, 8][:num_chunks]
    assert new.world.step0_rows_seen == []
    assert new.kv_only.calls == num_chunks
    # Every real row of every chunk.
    assert new.world.kv_only_rows_seen == [11, 7][:num_chunks]
    assert torch.equal(new.world.kv, ref.world.kv)
    assert torch.equal(new.world.idx, ref.world.idx)
    # One full materialization, with no tensors named, after every chunk.
    assert new.syncs == [((), {"wait": True}, num_chunks)]
    if return_device:
        assert isinstance(new.drafts, torch.Tensor)
        assert new.drafts.dtype == torch.int32
        assert new.drafts.tolist() == [[0]] * new.num_reqs
        assert tuple(new.drafts.shape) == tuple(ref.drafts.shape)
    else:
        assert new.drafts == [[0]] * new.num_reqs
        assert len(ref.drafts) == new.num_reqs


@pytest.mark.parametrize("num_chunks", [1, 2])
def test_pass1_only_holds_with_the_two_pass_gate_set(monkeypatch, num_chunks):
    """No other step-0 mode brings the full layer back on a pass-1-only
    worker: with a two-pass gate every chunk clears, which without the mode
    runs the full layer on one row per request after pass 1, the mode still
    runs pass 1 alone."""
    opts = dict(num_chunks=num_chunks, return_device=True, two_pass_gate=1)
    # The setup does take the two passes without the mode: pass 2 runs the
    # full layer over each chunk's loop bucket p = 4 of rows.
    control = _prefill_run(monkeypatch, pass1_only=False, **opts)
    assert control.kv_only.calls == num_chunks
    assert control.world.step0_rows_seen == [4] * num_chunks

    new = _prefill_run(monkeypatch, pass1_only=True, **opts)

    assert new.kv_only.calls == num_chunks
    assert new.world.step0_rows_seen == []
    assert torch.equal(new.world.kv, control.world.kv)
    assert torch.equal(new.world.idx, control.world.idx)
    assert new.syncs == [((), {"wait": True}, num_chunks)]


@pytest.mark.parametrize("num_chunks", [1, 2])
def test_pass1_only_only_enqueues_when_the_token_copy_is_fenced(
    monkeypatch, num_chunks
):
    """With the sampled-token copy fenced behind the drafter, pass 1's writes
    are enqueued, not waited for: the tokens reach the host only after
    them. The caches it leaves are the same."""
    opts = dict(num_chunks=num_chunks, return_device=True)
    waited = _prefill_run(monkeypatch, pass1_only=True, **opts)
    fenced = _prefill_run(monkeypatch, pass1_only=True, fence_kv=True, **opts)

    assert fenced.syncs == [((), {"wait": False}, num_chunks)]
    assert torch.equal(fenced.world.kv, waited.world.kv)
    assert torch.equal(fenced.world.idx, waited.world.idx)


def test_pass1_only_logs_its_serving_evidence_once(monkeypatch):
    run = _prefill_run(monkeypatch, pass1_only=True, num_chunks=2, return_device=True)
    run.proposer.propose(**run.kwargs)

    assert run.kv_only.calls == 4
    assert run.logs == [
        ("info", P5_PREFIX + "2 chunk(s), 24 padded tokens."),
    ]


def test_full_pass_logs_no_pass1_only_evidence(monkeypatch):
    run = _prefill_run(monkeypatch, pass1_only=False, num_chunks=1, return_device=True)
    assert not any(P5_PREFIX in msg for _, msg in run.logs)
    assert run.syncs == []


# ---------------------------------------------------------------------------
# Precompile
# ---------------------------------------------------------------------------

_PRECOMPILES = (
    "_precompile_combine_hidden_states",
    "_precompile_draft_seed",
    "_precompile_compute_logits",
    "_precompile_topk_restore",
    "_precompile_draft_gather_rows",
    "_precompile_draft_gather_carries",
)


@pytest.mark.parametrize("pass1_only", [True, False])
def test_precompile_pass1_only_skips_the_lm_head_and_the_gathers(
    monkeypatch, pass1_only
):
    proposer = _make_proposer()
    proposer.runner = SimpleNamespace(enforce_eager=False)
    calls = []
    for name in _PRECOMPILES:
        monkeypatch.setattr(proposer, name, lambda name=name: calls.append(name))
    proposer._pass1_only = pass1_only

    proposer.precompile()

    if pass1_only:
        assert calls == list(_PRECOMPILES[:2])
    else:
        assert calls == list(_PRECOMPILES)


# ---------------------------------------------------------------------------
# The switch
# ---------------------------------------------------------------------------


def test_pass1_only_switch_defaults_on_and_stays_out_of_the_compile_key(monkeypatch):
    from vllm_torchtpu.compilation.tpu_compiler import (
        _TPU_COMPILE_ENV_IGNORED,
        _tpu_compile_env_factors,
    )

    getter = envs.environment_variables["TPU_PP_MTP_PASS1_ONLY"]
    monkeypatch.delenv("TPU_PP_MTP_PASS1_ONLY", raising=False)
    assert getter() is True
    monkeypatch.setenv("TPU_PP_MTP_PASS1_ONLY", "0")
    assert getter() is False
    assert "TPU_PP_MTP_PASS1_ONLY" in _TPU_COMPILE_ENV_IGNORED
    assert "TPU_PP_MTP_PASS1_ONLY" not in _tpu_compile_env_factors()
