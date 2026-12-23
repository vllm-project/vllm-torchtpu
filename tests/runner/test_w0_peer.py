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
"""q38 W0: a failed compile of the program on the rank that compiles it for the
host releases the ranks waiting for its artifact at once, and every rank takes
the same not-loaded path with that rank's class and reason (Flash Ruling 195
L907; compilation/tpu_compiler.py, runner/w0_step.py)."""

import json
import os
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from vllm.config.utils import Range

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.compilation.tpu_compiler import (
    FAILED_SUFFIX,
    PeerCompileFailed,
    TpuCompilerAdaptor,
    wait_for_peer_artifact,
)
from vllm_torchtpu.runner import w0_check, w0_step
from vllm_torchtpu.runner.w0_check import Schedule

KEY = "artifact_compile_range_256_256_subgraph_0"
XLA_ERROR = (
    "failed to compile MLIR module -- the XLA compiler failed with: fakepjrt: "
    "PJRT_Compile: Support for annotation groups with gaps doesn't exist yet"
)


@pytest.fixture(autouse=True)
def fresh_registry(monkeypatch):
    monkeypatch.setattr(tpu_compiler, "_PUBLISHED_FAILURES", {})
    monkeypatch.setattr(tpu_compiler, "_compile_failures", {})
    monkeypatch.setattr(tpu_compiler, "_ignored_markers", set())
    monkeypatch.setattr(tpu_compiler, "_PEER_POLL_S", 0.01)
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")


class Host:
    """Compilers for local ranks 0..n-1 of one host under one model tag, with a
    fake backend: rank ``fail``'s compile raises the XLA error of gate B
    a TPU run; any other rank's builds an entry that replays."""

    def __init__(self, tmp_path, monkeypatch, prefix=w0_step.TAG, n=8, fail=0):
        self.tmp_path, self.prefix, self.fail = tmp_path, prefix, fail
        self.backend_calls = []
        self.compilers = []
        for rank in range(n):
            c = TpuCompilerAdaptor()
            c.initialize_cache(
                cache_dir=str(tmp_path / "hash" / f"rank_{rank}_0" / prefix),
                prefix=prefix,
            )
            c.rank = rank
            self.compilers.append(c)
        self.graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
        host = self

        class Compiled:
            def __init__(self, rank):
                self.rank = rank

            def __call__(self, *args):
                return (self.rank,)

            def serialize(self):
                return f"entry-from-rank-{self.rank}"

        def fake_backend(graph, example_inputs, **kwargs):
            rank = int(threading.current_thread().name.rsplit("-", 1)[-1])
            host.backend_calls.append(rank)
            if rank == host.fail:
                raise RuntimeError(XLA_ERROR)
            return Compiled(rank)

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", fake_backend)
        monkeypatch.setattr(
            tpu_compiler, "_deserialize_entry", lambda entry: lambda *a: (entry,)
        )

    def compile(self, rank):
        """Rank ``rank``'s compile of the artifact, on a thread named after it."""
        out = {}

        def run():
            try:
                out["fn"] = self.compilers[rank].compile(
                    self.graph, [], {}, Range(start=1, end=4096), key=KEY
                )
            except Exception as e:  # noqa: BLE001 - the test reads it
                out["error"] = e
            out["done"] = time.monotonic()

        t = threading.Thread(target=run, name=f"rank-{rank}")
        return t, out

    def run(self, rank, timeout=None):
        """Rank ``rank``'s compile, waiting up to ``timeout`` s for a peer's
        artifact (None: no wait, the owner's compile)."""
        t, out = self.compile(rank)

        def waiting():
            if timeout is None:
                t.run()
            else:
                with wait_for_peer_artifact(timeout):
                    t.run()

        w = threading.Thread(target=waiting, name=f"rank-{rank}")
        w.start()
        w.join(30)
        assert not w.is_alive()
        return out

    def marker(self, rank=0):
        return (
            self.tmp_path
            / "hash"
            / f"rank_{rank}_0"
            / self.prefix
            / (KEY + FAILED_SUFFIX)
        )


def _peers_waiting(host, ranks, timeout=30.0):
    threads = {}
    for r in ranks:
        t, out = host.compile(r)

        def waiting(t=t):
            with wait_for_peer_artifact(timeout):
                t.run()

        w = threading.Thread(target=waiting, name=f"rank-{r}")
        w.start()
        threads[r] = (w, out)
    return threads


# The compiler: publish and release -------------------------------------------------


def test_owner_failure_releases_every_waiting_peer_with_its_reason(
    tmp_path, monkeypatch
):
    """Owner fails and publishes: the seven ranks waiting for its artifact
    stop at their next poll (0.01 s here, 5 s in a server), each with the
    owner's rank, class and error, and none compiles."""
    host = Host(tmp_path, monkeypatch)
    tpu_compiler.publish_compile_failures(w0_step.TAG)
    peers = _peers_waiting(host, range(1, 8))
    time.sleep(0.3)
    assert all(w.is_alive() for w, _ in peers.values())
    owner = host.run(0)
    failed_at = owner["done"]
    for w, _ in peers.values():
        w.join(10)
    assert isinstance(owner["error"], RuntimeError)
    assert str(owner["error"]) == XLA_ERROR
    assert host.backend_calls == [0]
    waits = []
    for r, (w, out) in peers.items():
        assert not w.is_alive()
        e = out["error"]
        assert isinstance(e, PeerCompileFailed), r
        f = e.failure
        assert (f.prefix, f.key, f.rank, f.cls, f.peer) == (
            w0_step.TAG,
            KEY,
            0,
            "compile",
            True,
        )
        assert f.error == f"RuntimeError: {XLA_ERROR}"
        assert f.path == str(host.marker(0))
        waits.append(out["done"] - failed_at)
    assert max(waits) < 2.0, waits
    m = json.loads(host.marker(0).read_text())
    assert m["class"] == "compile" and m["rank"] == 0 and m["key"] == KEY
    assert m["written"] >= tpu_compiler._PROCESS_START
    assert m["pid"] == os.getpid() and m["fingerprint"]


def test_owner_success_peers_replay_as_today(tmp_path, monkeypatch):
    """Owner succeeds: the peers replay its artifact, no marker is written and
    no failure is recorded."""
    host = Host(tmp_path, monkeypatch, fail=None)
    tpu_compiler.publish_compile_failures(w0_step.TAG)
    peers = _peers_waiting(host, range(1, 8))
    time.sleep(0.1)
    owner = host.run(0)
    for w, _ in peers.values():
        w.join(10)
    assert "error" not in owner and host.backend_calls == [0]
    for _, out in peers.values():
        fn, _ = out["fn"]
        assert fn() == "entry-from-rank-0"
    assert not host.marker(0).exists()
    assert tpu_compiler.take_compile_failure([w0_step.TAG]) is None


def test_owner_killed_before_publishing_peers_time_out_as_today(tmp_path, monkeypatch):
    """An owner that dies without publishing: the peer waits out its timeout
    (the backstop, PEER_WAIT_S in a server) and compiles the range itself."""
    host = Host(tmp_path, monkeypatch, fail=None)
    tpu_compiler.publish_compile_failures(w0_step.TAG)
    t0 = time.monotonic()
    out = host.run(1, timeout=0.3)
    assert out["done"] - t0 >= 0.3
    assert "error" not in out and host.backend_calls == [1]
    assert tpu_compiler.envs.TPU_PRECOMPILE_PEER_WAIT_S == 600.0


@pytest.mark.parametrize("stale", ["earlier_process", "other_host", "other_graph"])
def test_a_stale_marker_is_not_honoured(tmp_path, monkeypatch, stale):
    """A marker under the same key from an earlier process (written before
    this process started), from another host, or for another graph (its
    fingerprint) is logged once and not honoured: the peer waits as today and
    compiles itself at its timeout. The same marker written in this run
    releases the peer."""
    warnings = []
    monkeypatch.setattr(
        tpu_compiler.logger,
        "warning",
        lambda fmt, *a: warnings.append(fmt % a),
        raising=False,
    )
    host = Host(tmp_path, monkeypatch)
    tpu_compiler.publish_compile_failures(w0_step.TAG)
    assert isinstance(host.run(0)["error"], RuntimeError)
    path = host.marker(0)
    fresh = json.loads(path.read_text())
    m = dict(fresh)
    if stale == "earlier_process":
        m["written"] = tpu_compiler._PROCESS_START - 3600.0
        m["process_start"] = tpu_compiler._PROCESS_START - 7200.0
    elif stale == "other_host":
        m["host"] = "another-pod"
    else:
        m["fingerprint"] = "0" * 64
    path.write_text(json.dumps(m))
    host.fail = None
    host.backend_calls.clear()
    out = host.run(1, timeout=0.3)
    assert "error" not in out and host.backend_calls == [1]
    (line,) = [w for w in warnings if "Ignoring failure marker" in w]
    assert line.startswith(f"[TpuCompilerAdaptor] Ignoring failure marker {path}: ")
    assert {
        "earlier_process": "before this process started",
        "other_host": "written on host another-pod",
        "other_graph": "for another graph",
    }[stale] in line
    path.write_text(json.dumps(fresh))
    os.remove(os.path.join(host.compilers[1].cache_dir, KEY))
    out = host.run(2, timeout=30.0)
    assert isinstance(out["error"], PeerCompileFailed)


def test_stock_programs_wait_as_before(tmp_path, monkeypatch):
    """A tag that does not publish (every stock program): a failed compile
    writes no marker and records nothing, and a waiting rank never reads a
    marker, even one beside the artifact; it waits out its timeout and
    compiles itself."""
    host = Host(tmp_path, monkeypatch, prefix="backbone")
    owner = host.run(0)
    assert isinstance(owner["error"], RuntimeError)
    assert not host.marker(0).exists()
    assert tpu_compiler._compile_failures == {}
    host.marker(0).parent.mkdir(parents=True)
    host.marker(0).write_text(
        json.dumps(
            {
                "written": time.time(),
                "host": os.uname().nodename,
                "fingerprint": "x",
                "rank": 0,
                "class": "compile",
                "error": "planted",
            }
        )
    )

    def read_marker(*a, **k):
        raise AssertionError("a stock program read a failure marker")

    monkeypatch.setattr(TpuCompilerAdaptor, "_raise_if_published", read_marker)
    host.fail = None
    host.backend_calls.clear()
    t0 = time.monotonic()
    out = host.run(1, timeout=0.3)
    assert out["done"] - t0 >= 0.3
    assert "error" not in out and host.backend_calls == [1]


def test_a_planted_failure_raises_in_place_of_the_backend(tmp_path, monkeypatch):
    """The test switch: the planted rank's compile raises the plant without
    calling the backend, and publishes it like any failed compile."""
    host = Host(tmp_path, monkeypatch, fail=None)
    tpu_compiler.publish_compile_failures(w0_step.TAG, "planted W0 compile failure")
    owner = host.run(0)
    assert str(owner["error"]) == "planted W0 compile failure"
    assert host.backend_calls == []
    m = json.loads(host.marker(0).read_text())
    assert m["error"] == "RuntimeError: planted W0 compile failure"


# W0: every rank not loaded with the owner's class and reason ----------------------


def _w0(rank, strict=0):
    w = object.__new__(w0_step.W0)
    w.mode = "shadow"
    w.schedule = Schedule(strict=strict)
    w.k = 3
    w.active = True
    w.pending = None
    w.counts = {"warmup": {}, "serving": {}}
    w.eligible = {"warmup": 0, "serving": 0}
    w.served = 0
    w.shadows = 0
    w.host_pack = None
    w.watch = w0_check.StepWatch()
    w.other_roles = []
    w.program_steps = 0
    w.verdicts = []
    w.hash_state = "unchecked"
    w.tp = SimpleNamespace(rank_in_group=rank, world_size=8)
    w.readbacks = {True: 0, False: 0}
    w.refusals = {}
    w.strict_error = None
    w.not_loaded = None
    w.bind_bytes = int(2.47 * 2**30)
    w.failure_tags = (w0_step.TAG,)
    return w


def _first_program_step(w, host, rank, wait):
    """Rank ``rank``'s first warm-up shadow step: its step model call compiles
    the program (the owner's compile, or a wait for the owner's artifact)."""

    def program_step(*a):
        def call():
            fn, _ = host.compilers[rank].compile(
                host.graph, [], {}, Range(start=1, end=4096), key=KEY
            )
            return True, fn()

        if wait is None:
            return call()
        with wait_for_peer_artifact(wait):
            return call()

    w._program_step = program_step
    w.pending = w0_step.Pending("E", None, 33, "warmup", [16] * 33)
    out = {}

    def run():
        try:
            out["got"] = w.try_forward(
                SimpleNamespace(max_num_tokens=256),
                torch.zeros(256, dtype=torch.int32),
                torch.zeros(256),
                None,
                None,
                {},
            )
        except Exception as e:  # noqa: BLE001 - the strict case reads it
            out["error"] = e

    t = threading.Thread(target=run, name=f"rank-{rank}")
    t.start()
    t.join(30)
    assert not t.is_alive()
    return out


def test_every_rank_is_not_loaded_with_the_owners_class_and_reason(
    tmp_path, monkeypatch
):
    """Rank 0's compile of the step model fails; it is not loaded (compile),
    and each of ranks 1-7, its wait ended by rank 0's marker, is not loaded
    with the same class and rank 0's reason. Every rank then serves stock and
    W0 is inert on all eight."""
    errors = []
    monkeypatch.setattr(
        w0_step.logger, "error", lambda fmt, *a: errors.append(fmt % a), raising=False
    )
    host = Host(tmp_path, monkeypatch)
    tpu_compiler.publish_compile_failures(w0_step.TAG)
    ranks = [_w0(r) for r in range(8)]
    for r, w in enumerate(ranks):
        out = _first_program_step(w, host, r, None if r == 0 else 30.0)
        assert out["got"] == (False, None)
    assert host.backend_calls == [0]
    lines = [e for e in errors if e.startswith("q38 W0 NOT LOADED")]
    assert len(lines) == 8
    assert lines[0] == (
        f"q38 W0 NOT LOADED (compile, rank 0): compile of model_w0 ({KEY}) failed: "
        f"RuntimeError: {XLA_ERROR}; stock serves every step; W0's bind stays "
        "allocated (2.47 GiB at bind)"
    )
    for r in range(1, 8):
        assert lines[r] == (
            f"q38 W0 NOT LOADED (compile, rank {r}): rank 0's compile of model_w0 "
            f"({KEY}) failed, published at {host.marker(0)}: RuntimeError: "
            f"{XLA_ERROR}; stock serves every step; W0's bind stays allocated "
            "(2.47 GiB at bind)"
        )
    for w in ranks:
        assert w.not_loaded[0] == "compile" and w.refusals == {"load:compile": 1}
        assert w.counts["warmup"] == {"stock:not_loaded": 1}
        assert not w.active and w.watch.disarmed.startswith("not loaded (compile)")
        w.pending = None
        w.decide(SimpleNamespace(), None, 1)
        assert w.pending is None


def test_under_strict_every_rank_raises(tmp_path, monkeypatch):
    """Under strict the owner's failure raises on all eight ranks, each with
    the refusal its warm-up raises again at its end."""
    host = Host(tmp_path, monkeypatch)
    tpu_compiler.publish_compile_failures(w0_step.TAG)
    ranks = [_w0(r, strict=1) for r in range(8)]
    for r, w in enumerate(ranks):
        out = _first_program_step(w, host, r, None if r == 0 else 30.0)
        expect = RuntimeError if r == 0 else PeerCompileFailed
        assert type(out["error"]) is expect
        assert w.strict_error.startswith(
            "VLLM_TPU_W0 strict, refusal load:compile at warmup: "
        )
        assert XLA_ERROR in w.strict_error
        assert w.watch.disarmed.startswith("not loaded (compile)")
    assert host.backend_calls == [0]


def test_a_step_error_that_is_no_compile_failure_is_refused_as_before(
    tmp_path, monkeypatch
):
    """A W0 call that raises with no failed compile recorded stays a
    step_error refusal (disarmed, stock serves)."""
    w = _w0(0)

    def fail(*a):
        raise RuntimeError("TPU halted")

    w._program_step = fail
    w.pending = w0_step.Pending("E", None, 33, "warmup", [16] * 33)
    assert w.try_forward(
        SimpleNamespace(max_num_tokens=256),
        torch.zeros(256, dtype=torch.int32),
        torch.zeros(256),
        None,
        None,
        {},
    ) == (False, None)
    assert w.refusals == {"step_error": 1} and w.not_loaded is None
    assert w.counts["warmup"] == {"stock:device_error": 1}


def test_warmup_ends_after_its_batches_once_the_program_did_not_compile(
    tmp_path, monkeypatch
):
    """After a failed compile the warm-up logs its counts and returns: no
    drain, no all-rank checks and no executable hash, on every rank alike."""
    import contextlib
    import sys

    tr = SimpleNamespace(
        _warmup_sampling_kwargs=lambda head: [{}],
        _suspend_kv_transfer_group=contextlib.nullcontext,
        _spec_warmup_steps=lambda runner: contextlib.nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.runner.tpu_runner", tr)
    import vllm_torchtpu.runner as runner_pkg

    monkeypatch.setattr(runner_pkg, "tpu_runner", tr, raising=False)
    host = Host(tmp_path, monkeypatch)
    tpu_compiler.publish_compile_failures(w0_step.TAG)
    w = _w0(0)

    def never(*a, **k):
        raise AssertionError("ran after the program did not compile")

    w.log_hash = never
    w.check_timeouts = never
    w.check_reset_flags = never
    w._drain = lambda: None
    batches = []

    def batch(r, small, short, **kw):
        batches.append(r)
        if w.active:
            _first_program_step(w, host, 0, None)

    runner = SimpleNamespace(
        _shard_head_owner=None,
        _precompile_timed=lambda name: contextlib.nullcontext(),
        max_num_reqs=4,
        num_tokens_paddings=[16, 256],
        _warmup_spec_batch=batch,
    )
    w.warmup(runner)
    assert batches == [3, 4]
    assert w.not_loaded[0] == "compile" and w.counts["warmup"] == {
        "stock:not_loaded": 1
    }


def test_publish_registers_the_program_tags_and_the_planted_rank(monkeypatch):
    """At bind the program's tags publish their failed compiles (the call
    model's too under pieces); the test switch plants the failure on its rank
    alone."""
    monkeypatch.setattr(
        w0_step.envs, "VLLM_TPU_W0_PLANT_COMPILE_FAILURE", 0, raising=False
    )
    w = _w0(0)
    w._publish_compile_failures()
    assert w.failure_tags == (w0_step.TAG,)
    (plant,) = tpu_compiler._PUBLISHED_FAILURES.values()
    assert plant.startswith(
        "planted W0 compile failure (VLLM_TPU_W0_PLANT_COMPILE_FAILURE=0)"
    )
    monkeypatch.setattr(tpu_compiler, "_PUBLISHED_FAILURES", {})
    w = _w0(3)
    w.schedule = Schedule(pieces=1)
    w._publish_compile_failures()
    assert w.failure_tags == (w0_step.TAG, w0_step.CALL_TAG)
    assert tpu_compiler._PUBLISHED_FAILURES == {
        w0_step.TAG: None,
        w0_step.CALL_TAG: None,
    }
