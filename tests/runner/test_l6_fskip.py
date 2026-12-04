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
"""q38 L6 lever fskip (RBPAR port, runner/l6_fskip.py,
VLLM_TPU_L6_FENCE_SKIP). Host-only; CPU.

The stream tests drive the real ``_prepare_inputs`` of ``Qwen38Runner`` or
``TPUModelRunner`` through the engine in decode_carry_fakes.py (lever carry
on), then execute_model's pre-forward glue in its order (the real
``_flush_mamba_state_seed_copies``, ``_reset_read_offsets_for_new_requests``,
the fused or separate token substitution and the deferred draft-id upload) and
the real ``_record_input_staging_fence``, with a fake device that counts every
host-to-device transfer (every ``Tensor.to(<torch.device>)`` and every
non-blocking ``copy_``) and every ``torch.tpu.Event().record()``.

The proof, at every fence point of 18 streams (2 runner classes x 3 batch
shapes x steady / fixed churn / random churn) and of 2 more with the steady
metadata levers on: a skipped fence saw no
non-blocking transfer since the previous fence point; the counted marks saw
every non-blocking transfer the run issued (no fence point with a transfer
and a zero count); the skip decision is exactly the rule; the step outputs
equal the lever-off run's. Steady streams skip every carried fence that saw no
transfer; carry off never skips; lever off records every chunk. Ported from
the private branch's tests_oxpd/q38_l6/test_l6_fskip.py (3b7cd58eaf); the
l6_ab window test became uniform-switch tests (this tree has no l6_ab).
"""

from __future__ import annotations

import ast
import inspect
import os
import pathlib
import random
import traceback
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from tests.models.qwen4_exp.experimental.runner import steady_decode_fakes as sdf
from tests.runner import decode_carry_fakes as H
from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import Qwen38Runner
from vllm_torchtpu.runner import decode_carry, l6_fskip, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

ENV = "VLLM_TPU_L6_FENCE_SKIP"
STEPS = 40
SHAPES = {"b1": 1, "b3": 3, "b7": 7}
EVENT_KINDS = (
    "join",
    "leave",
    "swap",
    "partial",
    "nonspec",
    "pad",
    "skew",
    "flush",
    "discard",
    "remap",
    "skip",
)
SCHEDULES = ("steady", "churn_fixed", "churn_random")
KINDS = ("qwen38", "base")
STREAMS = [
    (kind, shape, sched) for kind in KINDS for shape in SHAPES for sched in SCHEDULES
]
assert len(STREAMS) == 18


def _schedule(kind: str, seed: int) -> dict[int, tuple]:
    if kind == "steady":
        return {}
    if kind == "churn_fixed":
        return {6 + 3 * i: (e,) for i, e in enumerate(EVENT_KINDS)}
    rng = random.Random(seed)
    return {
        s: (rng.choice(EVENT_KINDS),) for s in range(3, STEPS) if rng.random() < 0.35
    }


class _Event:
    records = 0

    def record(self):
        _Event.records += 1

    def synchronize(self):
        pass


def _eager_substitute(input_ids, cur, pre, next_tokens):
    """``tpu_runner._substitute_placeholder_token`` without its compile
    wrappers (CPU scatter takes int64 indices)."""
    cur = cur.long()
    mask = pre > -1
    safe = torch.clamp_min(pre, 0).long()
    new = next_tokens.reshape(-1)[safe].to(input_ids.dtype)
    input_ids.scatter_(0, cur, torch.where(mask, new, input_ids[cur]))
    return input_ids


class Device:
    """While active: every ``Tensor.to(<torch.device>)`` returns a copy and is
    counted (non-blocking or blocking, by its ``non_blocking`` argument), and
    every ``copy_(src, non_blocking=True)`` is counted as non-blocking. A
    blocking copy has finished reading its host source when it returns, so
    only the non-blocking ones need a fence."""

    def __init__(self):
        self.nb = 0
        self.blocking = 0
        self.sites: list[str] = []
        self._saved: dict[str, object] = {}

    def _count(self, nb: bool) -> None:
        if not nb:
            self.blocking += 1
            return
        self.nb += 1
        sep = os.sep
        frames = [
            f
            for f in traceback.extract_stack(limit=12)[:-2]
            if f"{sep}vllm_torchtpu{sep}" in f.filename
            and f"{sep}tests{sep}" not in f.filename
        ]
        f = frames[-1] if frames else None
        self.sites.append(
            f"{pathlib.Path(f.filename).name}:{f.name}:{f.lineno}" if f else "?"
        )

    def since(self):
        out = (self.nb, self.blocking, self.sites)
        self.nb = self.blocking = 0
        self.sites = []
        return out

    def __enter__(self):
        for name in ("to", "copy_"):
            self._saved[name] = torch.Tensor.__dict__.get(name)
        orig_to, orig_copy = torch.Tensor.to, torch.Tensor.copy_
        me = self

        def to(t, *args, **kwargs):
            out = orig_to(t, *args, **kwargs)
            dev = args[0] if args else kwargs.get("device")
            if isinstance(dev, torch.device):
                me._count(
                    bool(kwargs.get("non_blocking", False))
                    or any(a is True for a in args[1:])
                )
                if out is t:
                    out = t.clone()
            return out

        def copy_(t, src, *args, **kwargs):
            if kwargs.get("non_blocking") or (args and args[0] is True):
                me._count(True)
            return orig_copy(t, src, *args, **kwargs)

        torch.Tensor.to = to
        torch.Tensor.copy_ = copy_
        return self

    def __exit__(self, *exc):
        for name, prev in self._saved.items():
            if prev is None:
                delattr(torch.Tensor, name)
            else:
                setattr(torch.Tensor, name, prev)
        return False


def _glue(dev: Device, fences: list[dict]):
    """execute_model's pre-forward glue (the real methods, in its order) and
    the fence record, as an Engine.after_prepare hook."""

    def after_prepare(eng, out, ev):
        r = eng.r
        num_reqs, cur, pre, spec = out[3], out[5], out[6], out[7]
        r._flush_mamba_state_seed_copies()
        r._reset_read_offsets_for_new_requests(0, num_reqs)
        fused = r.__dict__.pop("_postfwd_fused_out", None)
        if fused is not None and spec is not None and fused[0] == 0:
            spec.draft_token_ids = fused[2]
        else:
            r._apply_async_token_substitution(r.input_ids, cur, pre)
            if spec is not None and spec.draft_token_ids is None and not len(cur):
                spec.draft_token_ids = spec.upload_deferred_draft_token_ids(r.device)
        n, carried = l6_fskip.S.n, l6_fskip.S.carried
        staged = bool(r._unfenced_h2d_sources)
        nb, blocking, sites = dev.since()
        rec0 = _Event.records
        r._record_input_staging_fence()
        fences.append(
            dict(
                step=eng.n,
                skipped=_Event.records == rec0,
                nb=nb,
                blocking=blocking,
                sites=sites,
                n=n,
                carried=carried,
                staged=staged,
                events=tuple(sorted(ev)),
            )
        )

    return after_prepare


def run_stream(kind: str, nreq: int, sched: str, *, seed: int, steps: int = STEPS):
    """(digests, fences, engine) of one stream with the glue and the fence."""
    eng = H.Engine(kind, nreq=nreq, seed=seed)
    r = eng.r
    r._pending_mamba_state_copies = []
    r._mamba_offset_seeded = set()
    r._read_offset_scratch = {}
    r._dp_lockstep_enabled = lambda: False
    fences: list[dict] = []
    dev = Device()
    eng.after_prepare = _glue(dev, fences)
    events = _schedule(sched, seed)
    l6_fskip._reset_for_tests()
    digests = []
    with dev:
        for _ in range(steps):
            ib = r.input_batch
            ev = set(events.get(eng.n, ()))
            # keep every event applicable to the current batch
            if "join" in ev and ib.num_reqs >= r.max_num_reqs:
                ev.discard("join")
            if "leave" in ev and ib.num_reqs <= 1:
                ev.discard("leave")
            if "swap" in ev and ib.num_reqs < 2:
                ev.discard("swap")
            digests.append(eng.step(tuple(ev)))
    return digests, fences, eng


@pytest.fixture
def env(monkeypatch):
    for k, v in sdf.SERVED_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("VLLM_TPU_STEADY_DECODE_METADATA", "0")
    monkeypatch.setenv("VLLM_TPU_POSTFWD_FUSED", "1")
    for k in (
        ENV,
        "VLLM_TPU_L6_DECODE_CARRY",
        "VLLM_TPU_L6_DECODE_CARRY_CHECK",
        "VLLM_TPU_L6_CHECK_STEPS",
        "VLLM_TPU_HD_REQVEC",
        "VLLM_TPU_STEADY_METADATA_REUSE",
        "VLLM_TPU_SEED_COPIES_LATE",
        "VLLM_TPU_HOST_TOKEN_LISTS",
        "VLLM_TPU_WARMED_SUBSTITUTE_SOURCE",
        "VLLM_TPU_PAM_INCR",
    ):
        monkeypatch.delenv(k, raising=False)
    H.install_eager_programs(monkeypatch)
    monkeypatch.setattr(tpu_runner, "_substitute_placeholder_token", _eager_substitute)
    # The read-offset reset program is device work, not an upload; the shell's
    # offsets are all zero and its unified state block ids exceed the shell's
    # offset table, so it is a no-op here.
    monkeypatch.setattr(tpu_runner, "_reset_read_offsets", lambda *a: None)
    tpu = getattr(torch, "tpu", None)
    if tpu is None:
        monkeypatch.setattr(torch, "tpu", NS(Event=_Event), raising=False)
    else:
        monkeypatch.setattr(tpu, "Event", _Event, raising=False)
    _Event.records = 0
    decode_carry._reset_for_tests()
    l6_fskip._reset_for_tests()
    monkeypatch.setattr(decode_carry, "ENABLED", False)
    monkeypatch.setattr(decode_carry, "CHECK_EVERY", 0)
    monkeypatch.setattr(decode_carry, "CHECK_STEPS", 0)
    monkeypatch.setattr(l6_fskip, "ENABLED", False)
    monkeypatch.setattr(l6_fskip, "PAM_INCR", False)

    def lever(carry: bool = False, fskip: bool = False):
        monkeypatch.setattr(decode_carry, "ENABLED", carry)
        monkeypatch.setattr(l6_fskip, "ENABLED", fskip)
        l6_fskip.S.n, l6_fskip.S.carried = 0, False

    yield NS(lever=lever, mp=monkeypatch)
    decode_carry._reset_for_tests()
    l6_fskip._reset_for_tests()


def _brief(fences, k=6):
    return [
        (f["step"], f["skipped"], f["carried"], f["n"], f["nb"], f["sites"][:3])
        for f in fences[:k]
    ]


# ---------------------------------------------------------------- streams


def _check_stream(env, kind: str, shape: str, sched: str, *, seed: int):
    """Run one stream with the lever off and on (carry on in both) and check
    the proof; returns (fences, engine) of the lever-on run."""
    env.lever(carry=True)
    base, base_fences, _ = run_stream(kind, SHAPES[shape], sched, seed=seed)
    env.lever(carry=True, fskip=True)
    got, fences, eng = run_stream(kind, SHAPES[shape], sched, seed=seed)
    # Host-only: the step outputs equal the lever-off run's.
    assert H.first_difference(base, got) is None
    assert len(fences) == len(base_fences) == STEPS
    assert not any(f["skipped"] for f in base_fences)
    # The proof: a skipped fence saw no non-blocking transfer since the
    # previous fence point.
    bad = [f for f in fences if f["skipped"] and f["nb"]]
    assert not bad, bad[:3]
    # The marks saw every non-blocking transfer the run issued.
    uncounted = [f for f in fences if f["nb"] and not f["n"]]
    assert not uncounted, uncounted[:3]
    # The decision is the rule.
    for f in fences:
        assert f["skipped"] == (f["carried"] and not f["n"] and not f["staged"]), f
    skipped = sum(f["skipped"] for f in fences)
    c = l6_fskip._COUNTS
    assert c["skip"] == skipped and sum(c.values()) == STEPS, c
    print(
        f"FSKIP_STREAM {kind}-{shape}-{sched} fences={len(fences)} skipped={skipped} "
        f"carried={sum(f['carried'] for f in fences)} "
        f"nb={sum(f['nb'] for f in fences)} "
        f"blocking={sum(f['blocking'] for f in fences)} counts={dict(c)}"
    )
    if sched == "steady":
        # Every step after the first carries, and every carried fence that saw
        # no transfer skips (no over-count on the steady path); the ones that
        # record saw a transfer (a block-table row crossing a block).
        assert all(f["carried"] for f in fences[1:]), _brief(fences)
        assert all(f["skipped"] for f in fences[1:] if not f["nb"]), _brief(fences)
        assert skipped >= 1, _brief(fences)
    else:
        assert any(not f["skipped"] and f["nb"] for f in fences[1:]), _brief(fences)
    return fences, eng


@pytest.mark.parametrize("stream", STREAMS, ids=["-".join(s) for s in STREAMS])
def test_no_nonblocking_transfer_since_the_previous_fence_point_at_any_skipped_fence(
    env, stream
):
    kind, shape, sched = stream
    _check_stream(env, kind, shape, sched, seed=STREAMS.index(stream))


@pytest.mark.parametrize("sched", ["steady", "churn_fixed"])
def test_composes_with_the_steady_metadata_levers(env, sched):
    """Same proof with STEADY_DECODE_METADATA and STEADY_METADATA_REUSE on
    (BLOCK_TABLE_UPLOAD_REUSE is on in every stream): they remove uploads,
    fskip caches nothing."""
    env.mp.setenv("VLLM_TPU_STEADY_DECODE_METADATA", "1")
    env.mp.setenv("VLLM_TPU_STEADY_METADATA_REUSE", "1")
    _, eng = _check_stream(env, "qwen38", "b3", sched, seed=50 + len(sched))
    assert eng.r._steady_decode_cache.hits > 0


def test_churn_stream_skips_and_records_with_transfers(env):
    """The churn proof is not vacuous: on a churn stream the lever both skips
    (steady stretches) and records after batch changes, with transfers
    counted since the previous fence point."""
    env.lever(carry=True, fskip=True)
    _, fences, _ = run_stream("qwen38", 3, "churn_fixed", seed=101, steps=48)
    assert any(f["skipped"] for f in fences), _brief(fences)
    changes = ("join", "leave", "swap", "partial", "nonspec", "pad")
    at = [f for f in fences if set(f["events"]) & set(changes)]
    assert at and all(not f["skipped"] and not f["carried"] for f in at), at


@pytest.mark.parametrize("kind", KINDS)
def test_carry_off_never_skips(env, kind):
    env.lever(fskip=True)
    _, fences, _ = run_stream(kind, 3, "steady", seed=102)
    assert not any(f["skipped"] for f in fences)
    assert not any(f["carried"] for f in fences)
    assert l6_fskip._COUNTS["rec_nocarry"] == STEPS


def test_pam_incr_never_skips(env):
    env.lever(carry=True, fskip=True)
    env.mp.setattr(l6_fskip, "PAM_INCR", True)
    _, fences, _ = run_stream("qwen38", 1, "steady", seed=105)
    assert not any(f["skipped"] for f in fences)
    c = l6_fskip._COUNTS
    assert c["skip"] == 0 and c["rec_pam"] >= 1, c
    assert c["rec_pam"] == sum(
        1 for f in fences if f["carried"] and not f["n"]
    ), (c, _brief(fences))


@pytest.mark.parametrize("kind", KINDS)
def test_lever_off_records_every_chunk(env, kind):
    env.lever(carry=True)
    _, fences, _ = run_stream(kind, 3, "steady", seed=103)
    assert _Event.records == STEPS
    assert not any(f["skipped"] for f in fences)
    assert sum(f["carried"] for f in fences) == STEPS - 1
    assert sum(l6_fskip._COUNTS.values()) == 0


def test_read_offset_reset_counts_on_a_new_request(env):
    env.lever(carry=True, fskip=True)
    _, fences, _ = run_stream("qwen38", 3, "churn_fixed", seed=104, steps=10)
    joins = [f for f in fences if "join" in f["events"]]
    assert joins and all(not f["skipped"] for f in joins), joins
    assert any(
        ":_reset_read_offsets_for_new_requests:" in s for f in joins for s in f["sites"]
    ), joins
    # Only a new request uploads the reset flags.
    assert not any(
        ":_reset_read_offsets_for_new_requests:" in s
        for f in fences
        if not f["events"] and f["step"] > 0
        for s in f["sites"]
    ), _brief(fences, 10)


# ---------------------------------------------------------------- the rule itself


def test_skip_rule_and_reset(env):
    env.lever(fskip=True)
    S = l6_fskip.S
    r = NS(_unfenced_h2d_sources=[])
    for carried, n, want in (
        (True, 0, True),
        (False, 0, False),
        (True, 1, False),
        (False, 3, False),
    ):
        S.carried, S.n = carried, n
        assert l6_fskip.skip(r) is want, (carried, n)
        assert S.n == 0 and S.carried is False
    # A counted upload is forgotten at the next record-site visit, recorded or
    # not.
    S.carried, S.n = True, 2
    assert l6_fskip.skip(r) is False
    S.carried = True
    assert l6_fskip.skip(r) is True
    # VLLM_TPU_PAM_INCR on: never skips (runner/pam_incr.py gates its buffer
    # rewrite on a pending fence).
    env.mp.setattr(l6_fskip, "PAM_INCR", True)
    S.carried, S.n = True, 0
    assert l6_fskip.skip(r) is False and S.carried is False
    env.mp.setattr(l6_fskip, "PAM_INCR", False)
    # An unfenced staged source forces a record.
    r._unfenced_h2d_sources.append((torch.zeros(1), lambda: None))
    S.carried, S.n = True, 0
    assert l6_fskip.skip(r) is False and S.carried is False
    assert l6_fskip._COUNTS == {
        "skip": 2,
        "rec_up": 2,
        "rec_nocarry": 2,
        "rec_pam": 1,
        "rec_staged": 1,
    }, l6_fskip._COUNTS
    # Lever off: never skips, still resets.
    env.lever()
    S.carried, S.n = True, 0
    assert l6_fskip.skip(NS(_unfenced_h2d_sources=[])) is False
    assert S.n == 0 and S.carried is False
    S.n = 5
    l6_fskip.skip(NS(_unfenced_h2d_sources=[]))
    assert S.n == 0


def test_record_site_returns_before_the_event(env):
    env.lever(fskip=True)
    r = NS(_input_staging_fence=None, _unfenced_h2d_sources=[], _fenced_h2d_sources=[])
    S = l6_fskip.S
    S.carried, S.n = True, 0
    TPUModelRunner._record_input_staging_fence(r)
    assert _Event.records == 0 and r._input_staging_fence is None
    TPUModelRunner._record_input_staging_fence(r)  # not carried: records
    assert _Event.records == 1 and isinstance(r._input_staging_fence, _Event)
    # A pending staged source: recorded, and moved under the new fence.
    r._input_staging_fence = None
    src = torch.zeros(4)
    r._unfenced_h2d_sources.append((src, lambda: None))
    S.carried, S.n = True, 0
    TPUModelRunner._record_input_staging_fence(r)
    assert _Event.records == 2 and r._input_staging_fence is not None
    assert r._unfenced_h2d_sources == [] and r._fenced_h2d_sources[0][0] is src
    # The next wait releases it; a skip after that leaves nothing to wait on.
    released = []
    r._fenced_h2d_sources[0] = (src, lambda: released.append(1))
    TPUModelRunner._wait_input_staging_fence(r)
    assert released == [1] and r._input_staging_fence is None
    S.carried = True
    TPUModelRunner._record_input_staging_fence(r)
    assert _Event.records == 2 and r._input_staging_fence is None
    TPUModelRunner._wait_input_staging_fence(r)
    assert r._fenced_h2d_sources == []


# ---------------------------------------------------------------- per-site marks


@pytest.mark.parametrize("cls", [TPUModelRunner, Qwen38Runner], ids=["base", "qwen38"])
def test_reuse_helpers_count_uploads_not_hits(env, cls):
    r = NS(_h2d_reuse={}, device=torch.device("cpu"))
    host = torch.arange(6, dtype=torch.int32)
    S = l6_fskip.S
    cls._upload_unless_unchanged(r, "s", host)
    assert S.n == 1
    cls._upload_unless_unchanged(r, "s", host)
    assert S.n == 1
    host[0] = 9
    cls._upload_unless_unchanged(r, "s", host)
    assert S.n == 2
    cls._upload_keyed(r, "k", host, b"a")
    cls._upload_keyed(r, "k", host, b"a")
    assert S.n == 3
    cls._upload_keyed(r, "k", host, b"b")
    assert S.n == 4


def test_carry_upload_counts(env):
    r = NS(
        input_ids_cpu=torch.zeros(8, dtype=torch.int32),
        positions_cpu=torch.zeros(8, dtype=torch.int32),
        seq_lens_cpu=torch.zeros(8, dtype=torch.int32),
        device=torch.device("cpu"),
    )
    decode_carry.upload(r, NS(token_slice=slice(0, 4), target=4))
    assert l6_fskip.S.n == 1


def test_spec_metadata_counts_only_issued_uploads(env):
    """The cached path counts the draft-id upload only when it is issued (not
    deferred), with the same values as before the restructure; the deferred
    upload and the uncached path count."""

    def manager():
        r = sdf.make_runner()
        r.input_ids_cpu.copy_(torch.arange(r.input_ids_cpu.numel(), dtype=torch.int32))
        return r.spec_decode_manager

    S = l6_fskip.S
    nd = np.array([3, 3], dtype=np.int32)
    cu = np.array([4, 8], dtype=np.int32)
    ref = manager().get_spec_decode_metadata(nd, cu, 8, defer_draft_token_ids=False)
    S.n = 0
    mgr = manager()
    md = mgr.get_spec_decode_metadata(nd, cu, 8, defer_draft_token_ids=True)
    assert S.n == 1 and md.draft_token_ids is None  # uncached
    S.n = 0
    md = mgr.get_spec_decode_metadata(nd, cu, 8, defer_draft_token_ids=True)
    assert S.n == 0 and md.draft_token_ids is None  # cached, deferred
    assert np.array_equal(md.deferred_draft_token_ids_cpu, ref.draft_token_ids.numpy())
    md.upload_deferred_draft_token_ids(torch.device("cpu"))
    assert S.n == 1
    S.n = 0
    md = mgr.get_spec_decode_metadata(nd, cu, 8, defer_draft_token_ids=False)
    assert S.n == 1  # cached, issued
    assert torch.equal(md.draft_token_ids, ref.draft_token_ids)
    assert md.deferred_draft_token_ids_cpu is None


def test_stage_h2d_upload_counts(env):
    from vllm_torchtpu.layers.core import attention_metadata as am

    r = NS(
        device=torch.device("cpu"),
        _unfenced_h2d_sources=[],
        _free_h2d_sources={},
        _registered_h2d_sources=set(),
    )
    am.stage_h2d_upload(r, torch.zeros(16, dtype=torch.int32))
    assert l6_fskip.S.n == 1 and len(r._unfenced_h2d_sources) == 1


# ---------------------------------------------------------------- source scan


SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "vllm_torchtpu"
# (relative file, function) -> (number of non-blocking host-to-device calls,
# reason): calls that need no mark. The count is exact, so a new upload in one
# of these functions still fails the scan.
EXEMPT = {
    ("runner/tpu_pooling.py", "forward"): (
        2,
        "pooling models only; never on an async-spec carried chunk",
    ),
    ("runner/tpu_pooling.py", "_to_device"): (
        1,
        "pooling models only; never on an async-spec carried chunk",
    ),
}
_EXITS = (ast.Return, ast.Raise, ast.Continue, ast.Break)
# vLLM's helper: a fresh pinned host tensor uploaded with non_blocking=True.
_UPLOAD_HELPERS = ("async_tensor_h2d",)


def _is_mark(node) -> bool:
    return (
        isinstance(node, ast.AugAssign)
        and isinstance(node.target, ast.Attribute)
        and node.target.attr == "n"
        and isinstance(node.target.value, ast.Attribute)
        and node.target.value.attr == "S"
        and isinstance(node.target.value.value, ast.Name)
        and node.target.value.value.id == "_l6_fskip"
    )


def _non_blocking(call) -> bool:
    """A call that may be non-blocking: a ``non_blocking=`` keyword that is
    not the literal False (``non_blocking=raw.is_pinned()`` counts),
    ``copy_(src, <not False>)``, or vLLM's ``async_tensor_h2d``."""
    f = call.func
    if (isinstance(f, ast.Name) and f.id in _UPLOAD_HELPERS) or (
        isinstance(f, ast.Attribute) and f.attr in _UPLOAD_HELPERS
    ):
        return True
    for k in call.keywords:
        if k.arg == "non_blocking":
            return not (isinstance(k.value, ast.Constant) and k.value.value is False)
    if isinstance(f, ast.Attribute) and f.attr == "copy_" and len(call.args) >= 2:
        a = call.args[1]
        return not (isinstance(a, ast.Constant) and a.value is False)
    return False


def _is_d2h(call) -> bool:
    f = call.func
    if isinstance(f, ast.Attribute) and f.attr == "to" and call.args:
        a = call.args[0]
        if isinstance(a, ast.Constant) and a.value == "cpu":
            return True
    if isinstance(f, ast.Attribute) and f.attr == "copy_":
        recv = f.value
        if isinstance(recv, ast.Call) and getattr(recv.func, "id", "") == "_pinned_buffer":
            return True
    return False


def _blocks(st):
    out = []
    for name in ("body", "orelse", "finalbody"):
        b = getattr(st, name, None)
        if isinstance(b, list) and b and isinstance(b[0], ast.stmt):
            out.append(b)
    for h in getattr(st, "handlers", None) or []:
        out.append(h.body)
    for c in getattr(st, "cases", None) or []:
        out.append(c.body)
    return out


def _own_nodes(st):
    """The statement's own expressions (a compound statement's header, not its
    blocks)."""
    if not _blocks(st):
        return list(ast.walk(st))
    out = []
    for name, val in ast.iter_fields(st):
        if name in ("body", "orelse", "finalbody", "handlers", "cases"):
            continue
        vals = val if isinstance(val, list) else [val]
        for v in vals:
            if isinstance(v, ast.AST):
                out.extend(ast.walk(v))
    return out


def _has_exit(st) -> bool:
    """Whether a statement can leave its block early (return / raise /
    continue / break anywhere inside it, nested functions and classes
    excluded)."""
    stack = [st]
    while stack:
        n = stack.pop()
        if isinstance(n, _EXITS):
            return True
        if n is not st and isinstance(
            n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        stack.extend(ast.iter_child_nodes(n))
    return False


def _h2d_calls(tree):
    """(call, chain, function name) for every possibly non-blocking call that
    is not a device-to-host copy; chain = [(block, index of the statement
    holding the call or its ancestor)] from the function body down to the
    innermost block."""
    found = []

    def visit(stmts, path, func):
        for i, st in enumerate(stmts):
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(st.body, [], st.name)
                continue
            if isinstance(st, ast.ClassDef):
                visit(st.body, [], func)
                continue
            here = path + [(stmts, i)]
            for node in _own_nodes(st):
                if isinstance(node, ast.Call) and _non_blocking(node) and not _is_d2h(node):
                    found.append((node, here, func))
            for b in _blocks(st):
                visit(b, here, func)

    visit(tree.body, [], "<module>")
    return found


def _marked(chain) -> str | None:
    """How the upload is counted, or None. Sound rules only (the mark runs
    whenever the upload does): "before" = a mark statement precedes the
    upload's statement (or its ancestor) in an enclosing block; "after" = a
    mark follows the upload's statement in its own block with no statement in
    between that can leave the block. A mark in a sibling branch, or after an
    early return, does not count."""
    for stmts, i in chain:
        if any(_is_mark(s) for s in stmts[:i]):
            return "before"
    stmts, i = chain[-1]
    for s in stmts[i + 1 :]:
        if _is_mark(s):
            return "after"
        if _has_exit(s):
            break
    return None


def _scan():
    missing, marked, exempt = [], [], {}
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        text = path.read_text()
        if "non_blocking" not in text and not any(h in text for h in _UPLOAD_HELPERS):
            continue
        for call, chain, func in _h2d_calls(ast.parse(text)):
            if (rel, func) in EXEMPT:
                exempt.setdefault((rel, func), []).append(call.lineno)
                continue
            (marked if _marked(chain) else missing).append((rel, func, call.lineno))
    return missing, marked, exempt


def test_every_host_to_device_upload_is_marked_or_exempt():
    missing, marked, exempt = _scan()
    print(
        f"FSKIP_SCAN marked={len(marked)} "
        f"exempt={sum(len(v) for v in exempt.values())} missing={len(missing)}"
    )
    assert not missing, missing
    assert {k: len(v) for k, v in exempt.items()} == {
        k: v[0] for k, v in EXEMPT.items()
    }, exempt
    assert len(marked) >= 79, len(marked)


def _verdicts(src):
    return [_marked(chain) for _, chain, _ in _h2d_calls(ast.parse(src))]


def test_scan_sees_a_missing_mark():
    """The scan's own mutants: an unmarked upload, a mark in a sibling branch,
    a mark after an early return and a mark behind a return in the same block
    are all missing; a mark before the upload in an enclosing block, or right
    after it, counts; non-literal non_blocking, a positional copy_ flag and
    async_tensor_h2d are scanned; device-to-host copies and blocking calls are
    not."""
    up = "t.to(self.device, non_blocking=True)"
    assert _verdicts(f"def f(self, t):\n    x = {up}\n    return x\n") == [None]
    assert _verdicts(
        f"def f(self, t, c):\n    _l6_fskip.S.n += 1\n    if c:\n        x = {up}\n"
        "    return x\n"
    ) == ["before"]
    assert _verdicts(
        f"def f(self, t):\n    x = {up}\n    y = 1\n    _l6_fskip.S.n += 1\n"
        "    return x\n"
    ) == ["after"]
    # a mark in a sibling branch
    assert _verdicts(
        "def f(self, t, c):\n    if c:\n        _l6_fskip.S.n += 1\n    else:\n"
        f"        x = {up}\n    return x\n"
    ) == [None]
    # an early return before the function-level mark
    assert _verdicts(
        f"def f(self, t, c):\n    if c:\n        return {up}\n"
        f"    _l6_fskip.S.n += 1\n    return {up}\n"
    ) == [None, "before"]
    # a mark that cannot run after the upload's block returns
    assert _verdicts(
        f"def f(self, t, c):\n    x = {up}\n    if c:\n        return x\n"
        "    _l6_fskip.S.n += 1\n    return x\n"
    ) == [None]
    # a conditional mark next to an unconditional upload
    assert _verdicts(
        f"def f(self, t, c):\n    if c:\n        _l6_fskip.S.n += 1\n    return {up}\n"
    ) == [None]
    # non-literal non_blocking, a positional copy_ flag, vLLM's helper
    assert _verdicts(
        "def f(self, t):\n    return t.to(self.device, non_blocking=t.is_pinned())\n"
    ) == [None]
    assert _verdicts("def f(self, d, t):\n    d.copy_(t, True)\n") == [None]
    assert _verdicts(
        "def f(self, x):\n    return async_tensor_h2d(x, device=self.device)\n"
    ) == [None]
    # not scanned: device-to-host, an explicit non_blocking=False, a blocking
    # call
    for src in (
        "def f(t):\n    return t.to('cpu', non_blocking=True)\n",
        "def f(self, t):\n    return t.to(self.device, non_blocking=False)\n",
        "def f(self, t):\n    return t.to(self.device)\n",
    ):
        assert _h2d_calls(ast.parse(src)) == [], src


# ---------------------------------------------------------------- hooks, engagement, registration


def test_hooks_in_both_runner_classes():
    for cls in (TPUModelRunner, Qwen38Runner):
        prep = inspect.getsource(cls._prepare_inputs)
        i = prep.index("if l6 is not None and l6.carry is not None:")
        j = prep.index("_l6_fskip.S.carried = True")
        k = prep.index("else:", i)
        assert i < j < k, cls  # in the carried branch
    rec = inspect.getsource(TPUModelRunner._record_input_staging_fence)
    assert rec.index("if _l6_fskip.skip(self):") < rec.index("torch.tpu.Event()")
    # Qwen38Runner records through the inherited method.
    assert "_record_input_staging_fence" not in Qwen38Runner.__dict__
    assert "self._record_input_staging_fence()" in inspect.getsource(
        Qwen38Runner.execute_model
    )


def test_engagement_line(env):
    lines = []
    clock = {"t": 10**12}
    env.mp.setattr(l6_fskip, "time", NS(monotonic_ns=lambda: clock["t"]))
    env.mp.setattr(l6_fskip.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    env.lever(fskip=True)
    r = NS(_unfenced_h2d_sources=[])
    S = l6_fskip.S
    S.carried = True
    l6_fskip.skip(r)
    assert lines == ["L6 FENCE_SKIP (q38): on (VLLM_TPU_L6_FENCE_SKIP=1)"], lines
    S.carried, S.n = True, 1
    l6_fskip.skip(r)
    l6_fskip.skip(r)  # not carried
    assert len(lines) == 1, lines
    clock["t"] += 20_000_000_000
    S.carried = True
    l6_fskip.skip(r)
    assert lines[1] == (
        "L6 FENCE_SKIP (q38): skip=2 rec_up=1 rec_nocarry=1 rec_pam=0 rec_staged=0"
    ), lines


def test_registration_and_defaults(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED

    monkeypatch.delenv(ENV, raising=False)
    assert ENV in envs.environment_variables
    assert ENV in _TPU_COMPILE_ENV_IGNORED
    assert envs.VLLM_TPU_L6_FENCE_SKIP is False
    monkeypatch.setenv(ENV, "1")
    assert envs.VLLM_TPU_L6_FENCE_SKIP is True
