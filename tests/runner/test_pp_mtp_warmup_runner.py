# SPDX-License-Identifier: Apache-2.0
"""The MTP prefill warmup under a pipeline (TPU_PP_MTP_PREFILL_KV).

Every stage runs the same synthetic prefills through the hand-off, one per
token bucket, so the last stage compiles the draft's programs (pass 1 alone
under TPU_PP_MTP_PASS1_ONLY) at startup while the other stages send it what
it receives. After the warmup, capture_model checks the draft's buckets.

CPU tests. The multi-stage tests run one thread per stage on the real
hand-off classes, the lockstep wave (pp_wave) and the buffered hand-off
(pp_buffered), over fake transports that behave like the runtime's: a launch
or a receive without its counterpart on the neighbouring stage times out and
fails the test instead of hanging it. Each stage runs the runner's own warmup
methods and pp_settle; its execute_model and sample_tokens are stand-ins that
call the hand-off and the draft as the runner's do. Env values are set with
setenv, never by patching the envs module.
"""

import contextlib
import functools
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm_torchtpu.runner.tpu_runner as tr
from vllm_torchtpu.distributed import pp_buffered, pp_wave
from vllm_torchtpu.distributed.pp_buffered import PPBuffered
from vllm_torchtpu.distributed.pp_wave import PPWave
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

HIDDEN = 4
PADDINGS = [16, 32, 48, 64]
MAX_ROWS = PADDINGS[-1]
# A model shorter than the larger buckets: their steps take two requests.
SHORT_MODEL_LEN = 41
SHORT_MODEL_STEPS = [[16], [32], [40, 8], [40, 24]]
TIMEOUT = 10.0
WARMUP_LINE = "MTP prefill warmup at P=%s compiled %d graphs"


@pytest.fixture(autouse=True)
def _spec_warmup_on(monkeypatch):
    monkeypatch.setenv("SPEC_WARMUP", "1")


@pytest.fixture
def log(monkeypatch):
    """The runner module's logger (vLLM's loggers do not propagate to
    caplog)."""
    logger = MagicMock()
    monkeypatch.setattr(tr, "logger", logger)
    return logger


def _warmup_lines(log):
    return [c.args[1:] for c in log.info.call_args_list if c.args[0] == WARMUP_LINE]


# ---------------------------------------------------------------------------
# Fake transports
# ---------------------------------------------------------------------------


def _template():
    return {
        "hidden_states": ((HIDDEN,), torch.float32),
        "residual": ((HIDDEN,), torch.float32),
    }


class _Ring:
    """The wave's collective-permute between threads: a launch returns only
    once every stage has issued the same launch number, with what the
    previous stage sent on it."""

    def __init__(self, size, timeout):
        self.size = size
        self.timeout = timeout
        self.count = [0] * size
        self.slots = {}
        self.cv = threading.Condition()

    def launch(self, rank, carried):
        with self.cv:
            pos = self.count[rank]
            self.slots[(rank, pos)] = tuple(x.clone() for x in carried)
            self.count[rank] += 1
            self.cv.notify_all()
            if not self.cv.wait_for(
                lambda: all(c > pos for c in self.count), timeout=self.timeout
            ):
                raise TimeoutError(f"stage {rank}: launch {pos} has no partner")
            return tuple(x.clone() for x in self.slots[((rank - 1) % self.size, pos)])


def _waves(monkeypatch, stages, timeout):
    from vllm.distributed import parallel_state

    ring = _Ring(stages, timeout)
    current = {}
    monkeypatch.setattr(pp_wave, "get_or_create_pp_mesh", lambda: None)
    monkeypatch.setattr(
        pp_wave,
        "pp_permute_op",
        lambda mesh, num_tensors=1: (
            lambda *xs, rank=current["rank"]: ring.launch(rank, xs)
        ),
    )
    monkeypatch.setattr(pp_wave, "_launch_now", lambda op, carried: op(*carried))
    monkeypatch.setattr(
        parallel_state,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=current["rank"], world_size=stages),
    )
    waves = []
    for rank in range(stages):
        current["rank"] = rank
        waves.append(PPWave(torch.device("cpu"), MAX_ROWS, _template()))
    # A wave's received buffers are ready once the launch returns.
    return waves, lambda tensor: None


class _Work:
    def wait(self):
        return True


class _Fence:
    def synchronize(self):
        pass


class _Transport:
    """isend / irecv between threads: a send waits for its receive to be
    posted and copies into it; a device reads a received tensor only once
    its data has landed."""

    def __init__(self, timeout):
        self.timeout = timeout
        self.cv = threading.Condition()
        self.posted = {}
        self.landed = {}

    def irecv(self, tensor, src, tag):
        with self.cv:
            assert (src, tag) not in self.posted, f"receive {(src, tag)} posted twice"
            self.posted[(src, tag)] = tensor
            self.cv.notify_all()
        return _Work()

    def isend(self, tensor, dst, tag):
        key = (dst - 1, tag)
        with self.cv:
            if not self.cv.wait_for(lambda: key in self.posted, timeout=self.timeout):
                raise TimeoutError(f"send {key} to {dst} has no posted receive")
            target = self.posted.pop(key)
            assert target.shape == tensor.shape, (target.shape, tensor.shape)
            target.copy_(tensor)
            self.landed[id(target)] = target
            self.cv.notify_all()
        return _Work()

    def wait_landed(self, tensor):
        with self.cv:
            if not self.cv.wait_for(
                lambda: self.landed.get(id(tensor)) is tensor, timeout=self.timeout
            ):
                raise TimeoutError("a posted receive got no send")


def _buffered(monkeypatch, stages, timeout):
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import pcp

    transport = _Transport(timeout)
    monkeypatch.setattr(torch.distributed, "isend", transport.isend)
    monkeypatch.setattr(torch.distributed, "irecv", transport.irecv)
    monkeypatch.setattr(pp_buffered, "_flush", lambda tensors: None)
    monkeypatch.setattr(pp_buffered, "_fence", _Fence)
    read = pp_buffered._first_and_last

    def first_and_last(x):
        transport.wait_landed(x)
        return read(x)

    monkeypatch.setattr(pp_buffered, "_first_and_last", first_and_last)
    current = {}
    monkeypatch.setattr(
        parallel_state,
        "get_pp_group",
        lambda: SimpleNamespace(
            rank_in_group=current["stage"],
            world_size=stages,
            ranks=list(range(stages)),
        ),
    )
    monkeypatch.setattr(
        pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1)
    )
    handoffs = []
    for stage in range(stages):
        current["stage"] = stage
        handoffs.append(PPBuffered(torch.device("cpu"), MAX_ROWS, _template(), depth=2))
    return handoffs, transport.wait_landed


def _handoffs(monkeypatch, kind, stages, timeout=TIMEOUT):
    build = {"lockstep": _waves, "buffered": _buffered}[kind]
    return build(monkeypatch, stages, timeout)


# ---------------------------------------------------------------------------
# A pipeline of stage runners
# ---------------------------------------------------------------------------


def _pad(tokens):
    return next(bucket for bucket in PADDINGS if bucket >= tokens)


def _execute_model(st, wait_landed, scheduler_output):
    """The hand-off calls of TPUModelRunner.execute_model for a step of one
    forward: on a later stage the buffered hand-off's receives are posted
    first, then start_forward and end_forward go around the forward. The
    first stage seeds the forward with its step number plus a residual of
    0.5, which later stages pass on; the last stage keeps what it got."""
    assert st.pending is None, "execute_model before the last step was sampled"
    requests = scheduler_output.scheduled_new_reqs
    if scheduler_output.total_num_scheduled_tokens == 0:
        st.requests.difference_update(scheduler_output.finished_req_ids)
        return None
    lens = [len(r.prompt_token_ids) for r in requests]
    assert lens == [scheduler_output.num_scheduled_tokens[r.req_id] for r in requests]
    assert sum(lens) == scheduler_output.total_num_scheduled_tokens
    st.requests.update(r.req_id for r in requests)
    st.steps.append(lens)
    rows = _pad(sum(lens))
    if rows not in st.forwards:
        st.num_xla_graphs += 1
    handoff = st._pp_handoff
    if isinstance(handoff, PPBuffered) and not st._pp_is_first:
        handoff.begin_step([rows])
    received = handoff.start_forward(rows)
    if st._pp_is_first:
        assert received is None
        hidden = torch.full((rows, HIDDEN), float(len(st.steps)))
        residual = torch.full((rows, HIDDEN), 0.5)
    else:
        wait_landed(received["hidden_states"])
        hidden = received["hidden_states"].clone()
        residual = received["residual"]
    st.forwards.append(rows)
    if st._pp_is_last:
        handoff.end_forward(None, rows)
        st.received.append(hidden + residual)
    else:
        handoff.end_forward({"hidden_states": hidden, "residual": residual}, rows)
    st.pending = rows
    return None


def _sample_tokens(st, grammar_output):
    """The last stage drafts from the step's padded hidden states, and a
    pass-1-only draft logs its evidence line the first time, as
    Eagle3Proposer._propose_pass1_only does."""
    assert grammar_output is None
    rows, st.pending = st.pending, None
    assert rows is not None, "sample_tokens without execute_model"
    drafter = st.drafter
    if st._pp_is_last and isinstance(drafter, Eagle3Proposer):
        st.drafted.append(rows)
        if drafter._pass1_only and not drafter._pass1_only_logged:
            drafter._pass1_only_logged = True
            st.evidence_lines.append(rows)
    return None


def _cleanup(st, rids):
    st.cleaned.append(list(rids))
    st.requests.difference_update(rids)
    return True


def _stage(rank, stages, handoff, wait_landed, drafter=None, max_model_len=4096):
    st = SimpleNamespace(
        rank=rank,
        _pp_handoff=handoff,
        _pp_is_first=rank == 0,
        _pp_is_last=rank == stages - 1,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=stages, prefill_context_parallel_size=1
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=MAX_ROWS, max_num_seqs=8
        ),
        max_model_len=max_model_len,
        num_tokens_paddings=list(PADDINGS),
        kv_cache_config=SimpleNamespace(
            num_blocks=1000,
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16))
            ],
        ),
        num_xla_graphs=0,
        drafter=drafter,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        take_draft_token_ids=lambda: None,
        steps=[],
        forwards=[],
        received=[],
        drafted=[],
        evidence_lines=[],
        cleaned=[],
        requests=set(),
        pending=None,
    )
    for name in (
        "_warmup_pp_mtp_prefill",
        "_pp_mtp_warmup_prompts",
        "_warmup_one_pp_mtp_prefill",
        "pp_settle",
    ):
        setattr(st, name, getattr(TPUModelRunner, name).__get__(st))
    st.execute_model = functools.partial(_execute_model, st, wait_landed)
    st.sample_tokens = functools.partial(_sample_tokens, st)
    st._warmup_spec_decode_cleanup = functools.partial(_cleanup, st)
    return st


def _drafter(pass1_only=True):
    drafter = MagicMock(spec=Eagle3Proposer)
    drafter._pass1_only = pass1_only
    drafter._pass1_only_logged = False if pass1_only else "untouched"
    return drafter


def _pipeline(monkeypatch, kind, stages, drafter, timeout=TIMEOUT, **kwargs):
    monkeypatch.setattr(tr, "_suspend_kv_transfer_group", contextlib.nullcontext)
    handoffs, wait_landed = _handoffs(monkeypatch, kind, stages, timeout)
    runners = [
        _stage(
            rank,
            stages,
            handoffs[rank],
            wait_landed,
            drafter=drafter if rank == stages - 1 else None,
            **kwargs,
        )
        for rank in range(stages)
    ]
    return handoffs, runners


def _run_stages(runners, handoffs, run, timeout=60):
    """Each stage in its own thread: the hand-off's self-test, as
    capture_model runs it on every stage, then ``run``."""
    errors = []

    def body(st, handoff):
        try:
            handoff.warmup()
            run(st)
        except BaseException as exc:  # reported by the test thread
            errors.append((st.rank, exc))
        finally:
            if isinstance(handoff, PPBuffered):
                try:
                    handoff.close()
                except BaseException as exc:
                    errors.append((st.rank, exc))

    threads = [
        threading.Thread(target=body, args=(st, handoff), daemon=True)
        for st, handoff in zip(runners, handoffs)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)
    assert not any(t.is_alive() for t in threads), "a stage never finished"
    return errors


# ---------------------------------------------------------------------------
# The warmup on every stage, through both hand-offs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pass1_only", [True, False], ids=["pass1_only", "full"])
@pytest.mark.parametrize("stages", [2, 4])
@pytest.mark.parametrize("kind", ["lockstep", "buffered"])
def test_every_stage_warms_every_bucket_through_the_handoff(
    monkeypatch, log, kind, stages, pass1_only
):
    drafter = _drafter(pass1_only)
    handoffs, runners = _pipeline(
        monkeypatch, kind, stages, drafter, max_model_len=SHORT_MODEL_LEN
    )

    errors = _run_stages(runners, handoffs, lambda st: st._warmup_pp_mtp_prefill())

    assert errors == []
    for st in runners:
        # The same steps on every stage, one per bucket, each torn down.
        assert st.steps == SHORT_MODEL_STEPS
        assert st.forwards == PADDINGS
        assert st.requests == set()
        assert st.pending is None
        assert [len(rids) for rids in st.cleaned] == [len(s) for s in SHORT_MODEL_STEPS]
    last = runners[-1]
    # What the first stage sent each step is what the last stage received.
    assert len(last.received) == len(PADDINGS)
    for step, (rows, got) in enumerate(zip(PADDINGS, last.received), 1):
        assert torch.equal(got, torch.full((rows, HIDDEN), step + 0.5))
    # The draft ran at every bucket, on the last stage only.
    assert last.drafted == PADDINGS
    assert all(st.drafted == [] for st in runners[:-1])
    if kind == "lockstep":
        # Every launch paired, and each step's burst was closed.
        assert len({w.launches for w in handoffs}) == 1
        assert not any(w.burst_open for w in handoffs)
    else:
        assert len({h.transfers for h in handoffs}) == 1
        assert [h.sent for h in handoffs] == [len(PADDINGS)] * (stages - 1) + [0]
    # The warmup line on every stage, with the bucket count as N here.
    assert _warmup_lines(log) == [([16, 32, 48, 64], len(PADDINGS))] * stages
    if pass1_only:
        # Quiet during the warmup and reset after it, so the evidence line
        # marks the first live step.
        assert last.evidence_lines == []
        assert drafter._pass1_only_logged is False
    else:
        assert drafter._pass1_only_logged == "untouched"


@pytest.mark.parametrize("kind", ["lockstep", "buffered"])
def test_a_last_stage_warming_alone_is_caught(monkeypatch, log, kind):
    """The hang the warmup avoids by running on every stage: the last stage
    alone waits on a hand-off no other stage sends. Here the fake times out
    and the warmup refuses to start."""
    stages = 3
    handoffs, runners = _pipeline(monkeypatch, kind, stages, _drafter(), timeout=2.0)

    def last_stage_only(st):
        if st._pp_is_last:
            st._warmup_pp_mtp_prefill()

    errors = _run_stages(runners, handoffs, last_stage_only)

    assert [rank for rank, _ in errors] == [stages - 1]
    (_, exc), *_ = errors
    assert isinstance(exc, RuntimeError)
    assert "MTP prefill warmup failed at P=16" in str(exc)
    log.exception.assert_called_once_with("MTP prefill warmup P=%d failed", 16)


# ---------------------------------------------------------------------------
# The warmup steps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "paddings, budget, max_model_len, max_num_seqs, pcp, expected",
    [
        # A long model: one request per bucket.
        (
            [16, 2048, 4096, 6144, 8192],
            8192,
            131072,
            256,
            1,
            [[16], [2048], [4096], [6144], [8192]],
        ),
        # A step budget below the top bucket: the capped step pads to it.
        (
            [16, 4096, 8192, 16384],
            12000,
            131072,
            256,
            1,
            [[16], [4096], [8192], [12000]],
        ),
        # Buckets count one rank's rows under context parallelism.
        ([512, 1024, 2048], 8192, 131072, 256, 4, [[2048], [4096], [8192]]),
        # A model shorter than a step: the step takes several requests.
        ([16, 32, 64], 64, 21, 256, 1, [[16], [20, 12], [20, 20, 20, 4]]),
        # No more requests than the scheduler runs at once.
        ([16, 32, 64], 64, 21, 2, 1, [[16], [20, 12], [20, 20]]),
    ],
)
def test_warmup_steps_reach_every_bucket_a_step_can(
    paddings, budget, max_model_len, max_num_seqs, pcp, expected
):
    runner = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=budget, max_num_seqs=max_num_seqs
        ),
        max_model_len=max_model_len,
        num_tokens_paddings=paddings,
    )

    steps = TPUModelRunner._pp_mtp_warmup_prompts(runner)

    assert steps == expected
    assert all(max(step) <= max_model_len - 1 for step in steps)
    cap = min(budget, max_num_seqs * (max_model_len - 1))

    def pad(tokens):
        return next(bucket for bucket in paddings if bucket >= tokens)

    # A bucket is reachable when a step of at most `cap` tokens spreads more
    # rows over each rank than the bucket below it holds.
    below = [0, *paddings[:-1]]
    reachable = {b for b, lower in zip(paddings, below) if lower * pcp < cap}
    assert {pad(-(-sum(step) // pcp)) for step in steps} == reachable


def test_one_warmup_step_gives_each_request_its_own_blocks():
    calls = MagicMock()
    calls._warmup_spec_decode_cleanup.return_value = True
    runner = SimpleNamespace(
        max_model_len=21,
        kv_cache_config=SimpleNamespace(
            num_blocks=100,
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16)),
                SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=8)),
            ],
        ),
        execute_model=calls.execute_model,
        sample_tokens=calls.sample_tokens,
        pp_settle=calls.pp_settle,
        take_draft_token_ids=calls.take_draft_token_ids,
        _warmup_spec_decode_cleanup=calls._warmup_spec_decode_cleanup,
    )

    assert TPUModelRunner._warmup_one_pp_mtp_prefill(runner, [20, 12]) is True

    rids = ["__pp_mtp_prefill_warmup_0__", "__pp_mtp_prefill_warmup_1__"]
    # The step, then the settle that carries it to the last stage, then the
    # teardown of every synthetic request.
    assert [c[0] for c in calls.mock_calls] == [
        "execute_model",
        "sample_tokens",
        "pp_settle",
        "take_draft_token_ids",
        "_warmup_spec_decode_cleanup",
    ]
    calls.sample_tokens.assert_called_once_with(None)
    calls._warmup_spec_decode_cleanup.assert_called_once_with(rids)
    (scheduler_output,) = calls.execute_model.call_args.args
    assert scheduler_output.total_num_scheduled_tokens == 32
    assert scheduler_output.num_scheduled_tokens == dict(zip(rids, [20, 12]))
    assert scheduler_output.scheduled_cached_reqs.req_ids == []
    first, second = scheduler_output.scheduled_new_reqs
    assert [first.req_id, second.req_id] == rids
    assert [len(first.prompt_token_ids), len(second.prompt_token_ids)] == [20, 12]
    # 21 and 13 positions: disjoint blocks from the top of each group's pool.
    assert first.block_ids == ([98, 99], [97, 98, 99])
    assert second.block_ids == ([97], [95, 96])


def test_one_warmup_step_refuses_without_enough_blocks():
    runner = SimpleNamespace(
        max_model_len=4096,
        kv_cache_config=SimpleNamespace(
            num_blocks=3,
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16))
            ],
        ),
        execute_model=MagicMock(),
    )
    # 33 positions take 3 blocks of 16, plus the null block.
    with pytest.raises(RuntimeError, match=r"not enough KV blocks.*required>4"):
        TPUModelRunner._warmup_one_pp_mtp_prefill(runner, [32])
    runner.execute_model.assert_not_called()


def _warmup_runner(attempt, drafter=None):
    runner = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=8),
        max_model_len=4096,
        num_tokens_paddings=[16, 32, 64],
        num_xla_graphs=3,
        drafter=drafter,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        _warmup_one_pp_mtp_prefill=attempt,
    )
    runner._pp_mtp_warmup_prompts = TPUModelRunner._pp_mtp_warmup_prompts.__get__(
        runner
    )
    return runner


def test_a_failed_step_stops_the_warmup_without_a_retry(monkeypatch, log):
    """A stage retrying alone would leave the others waiting."""
    monkeypatch.setattr(tr, "_suspend_kv_transfer_group", contextlib.nullcontext)
    attempt = MagicMock(side_effect=[True, False, True])
    drafter = _drafter()
    runner = _warmup_runner(attempt, drafter)

    with pytest.raises(RuntimeError, match="MTP prefill warmup failed at P=32;"):
        TPUModelRunner._warmup_pp_mtp_prefill(runner)

    assert attempt.call_args_list == [(([16],), {}), (([32],), {})]
    assert drafter._pass1_only_logged is False
    assert _warmup_lines(log) == []


def test_spec_warmup_off_skips_the_warmup(monkeypatch, log):
    monkeypatch.setenv("SPEC_WARMUP", "0")
    attempt = MagicMock(return_value=True)
    runner = _warmup_runner(attempt, _drafter())

    TPUModelRunner._warmup_pp_mtp_prefill(runner)

    attempt.assert_not_called()
    assert _warmup_lines(log) == []


# ---------------------------------------------------------------------------
# capture_model
# ---------------------------------------------------------------------------


def _capture_runner(monkeypatch, *, pp_mtp, drafter, pcp_mtp=False):
    monkeypatch.setattr(tr, "maybe_create_mm_encoder_manager", lambda *_args: None)
    runner = MagicMock(spec=TPUModelRunner)
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.enforce_eager = False
    runner.lora_config = None
    runner.vllm_config = runner.device = runner.model = None
    runner._pp_mtp_kv_only = pp_mtp
    runner._pcp_enabled = runner._mtp_enabled = pcp_mtp
    runner._is_async_drafter = drafter
    runner._async_drafter = MagicMock()
    calls = []

    def record(name):
        return lambda *_args, **_kwargs: calls.append(name)

    runner._async_drafter.precompile.side_effect = record("precompile")
    for name in (
        "_warmup_pp_mtp_prefill",
        "_check_draft_buckets",
        "_warmup_pcp_mtp_prefill",
        "_precompile_rejection_sampler",
        "_precompile_vocab_parallel_target",
        "_precompile_spec_logprobs",
        "_warmup_spec_decode",
    ):
        getattr(runner, name).side_effect = record(name)
    return runner, calls


@pytest.mark.parametrize("stage", ["last", "earlier"])
def test_capture_model_warms_every_stage_then_checks_the_draft_buckets(
    monkeypatch, log, stage
):
    """Outside the last-stage drafter guard: a stage without a drafter runs
    the same warmup; the bucket check comes after it."""
    runner, calls = _capture_runner(monkeypatch, pp_mtp=True, drafter=stage == "last")

    TPUModelRunner.capture_model(runner)

    expected = ["_warmup_pp_mtp_prefill", "_check_draft_buckets"]
    if stage == "last":
        expected = ["precompile", *expected]
    assert calls == expected
    messages = [c.args[0] for c in log.info.call_args_list]
    # The stop string that marks a missing warmup is gone.
    assert not any("Skipping rejection and spec-decode warmups" in m for m in messages)
    skip = (
        "Skipping rejection replay and decode/verify warmup for MTP prefill KV "
        "under pipeline parallelism"
    )
    assert (skip in messages) == (stage == "last")


@pytest.mark.parametrize(
    "case, expected",
    [
        (
            "spec_decode",
            [
                "precompile",
                "_precompile_rejection_sampler",
                "_precompile_vocab_parallel_target",
                "_precompile_spec_logprobs",
                "_warmup_spec_decode",
            ],
        ),
        ("pcp_mtp", ["precompile", "_warmup_pcp_mtp_prefill"]),
        ("no_drafter", []),
    ],
)
def test_capture_model_without_pp_mtp_is_unchanged(monkeypatch, log, case, expected):
    runner, calls = _capture_runner(
        monkeypatch,
        pp_mtp=False,
        drafter=case != "no_drafter",
        pcp_mtp=case == "pcp_mtp",
    )

    TPUModelRunner.capture_model(runner)

    assert calls == expected
