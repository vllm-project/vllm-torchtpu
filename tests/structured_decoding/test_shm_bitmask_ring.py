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
"""Unit and multiprocess stress tests for GrammarBitmaskShmRing."""

from __future__ import annotations

import multiprocessing as mp
import os
import pathlib
import pickle
import subprocess
import sys
import types
from dataclasses import dataclass
from multiprocessing import shared_memory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.structured_decoding import shm_bitmask_ring as shm_mod
from vllm_torchtpu.structured_decoding.shm_bitmask_ring import (
    GrammarBitmaskShmRing,
    ShmBitmaskView,
    close_reader_shm_cache,
    ensure_shm_ring,
    register_shm_reader_idx,
    release_shm_bitmask,
    unwrap_shm_bitmask,
)

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"


@dataclass
class _FakeGrammarOutput:
    structured_output_request_ids: list[str]
    grammar_bitmask: np.ndarray


def _mp_reader_proc(
    reader_idx: int,
    shard_words: int,
    num_steps: int,
    ready_q: mp.Queue,
    in_q: mp.Queue,
    out_q: mp.Queue,
) -> None:
    """Spawned worker process simulating TPUWorker.sample_tokens()."""
    # Intentionally pollute os.environ["LOCAL_RANK"] (simulating DP > 1
    # tpu_rank_binding.py rewrite) to prove acking uses reader_idx, not env.
    os.environ["LOCAL_RANK"] = str(reader_idx + 100)
    register_shm_reader_idx(reader_idx)
    ready_q.put(reader_idx)

    word_start = reader_idx * shard_words
    word_end = word_start + shard_words
    checksums: list[int] = []
    try:
        for _ in range(num_steps):
            payload = in_q.get(timeout=15)
            go = pickle.loads(payload)
            assert isinstance(go.grammar_bitmask, ShmBitmaskView)
            raw_ptr = go.grammar_bitmask.ctypes.data
            handle = unwrap_shm_bitmask(go)
            assert handle is not None
            try:
                assert type(go.grammar_bitmask) is np.ndarray
                assert go.grammar_bitmask.ctypes.data == raw_ptr
                shard = np.array(go.grammar_bitmask[:, word_start:word_end], copy=True)
                checksums.append(int(shard.sum(dtype=np.int64)))
            finally:
                release_shm_bitmask(handle, reader_idx)
        out_q.put((reader_idx, "ok", checksums))
    except BaseException as exc:
        out_q.put((reader_idx, f"err: {exc!r}", checksums))
    finally:
        close_reader_shm_cache()


def test_zero_jax_and_torch_tpu_import_in_subprocess() -> None:
    """Importing shm_bitmask_ring must not load jax, torch_tpu, torch, or layers."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_SRC_ROOT)
    env["VLLM_TARGET_DEVICE"] = "cpu"
    env["VLLM_PLUGINS"] = ""
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    code = """
import sys
import vllm_torchtpu.structured_decoding.shm_bitmask_ring as m
assert hasattr(m, "GrammarBitmaskShmRing")
assert hasattr(m, "patch_shm_bitmask_ring")
for forbidden in ("jax", "torch_tpu", "torch", "vllm_torchtpu.layers"):
    assert forbidden not in sys.modules, f"Forbidden module loaded: {forbidden}"
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_multiprocess_8_readers_wraparound_bit_exact() -> None:
    """1 writer + 8 spawned readers across 30 steps (5 full 6-slot wraparounds)."""
    n_readers = 8
    n_slots = 6
    max_rows = 32
    shard_words = 16
    num_words = n_readers * shard_words
    num_steps = 30

    ring = GrammarBitmaskShmRing(
        max_rows=max_rows,
        num_words=num_words,
        n_readers=n_readers,
        n_slots=n_slots,
        spin_timeout_s=5.0,
    )
    shm_name = ring.shm_name
    ctx = mp.get_context("spawn")
    ready_q = ctx.Queue()
    in_queues = [ctx.Queue() for _ in range(n_readers)]
    out_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_reader_proc,
            args=(r, shard_words, num_steps, ready_q, in_queues[r], out_q),
        )
        for r in range(n_readers)
    ]
    for p in procs:
        p.start()
    # Wait for spawned processes to finish Python startup before timing slots.
    for _ in range(n_readers):
        ready_q.get(timeout=30)

    expected_by_rank: list[list[int]] = [[] for _ in range(n_readers)]
    rng = np.random.default_rng(2026)
    try:
        for step in range(num_steps):
            num_rows = 4 + (step % (max_rows - 4))
            acquired = ring.acquire_slot()
            assert acquired is not None, f"Unexpected slot busy at step {step}"
            slot_idx, gen, slot_tensor, _ = acquired
            data = rng.integers(
                -(2**31), 2**31 - 1, size=(num_rows, num_words), dtype=np.int32
            )
            slot_tensor[:num_rows].copy_(torch.from_numpy(data))
            for r in range(n_readers):
                expected_by_rank[r].append(
                    int(
                        data[:, r * shard_words : (r + 1) * shard_words].sum(
                            dtype=np.int64
                        )
                    )
                )
            view = ring.publish_slot(slot_idx, gen, num_rows)
            go = _FakeGrammarOutput(
                structured_output_request_ids=[f"r{i}" for i in range(num_rows)],
                grammar_bitmask=view,
            )
            wire = pickle.dumps(go, protocol=pickle.HIGHEST_PROTOCOL)
            # Wire payload must stay tiny compared to raw bitmask.
            assert len(wire) < 2048, f"Wire payload unexpectedly large: {len(wire)}"
            for r in range(n_readers):
                in_queues[r].put(wire)

        results = [out_q.get(timeout=30) for _ in range(n_readers)]
        for p in procs:
            p.join(timeout=15)
            assert p.exitcode == 0
        for r, status, checksums in results:
            assert status == "ok", f"Reader {r} failed: {status}"
            assert checksums == expected_by_rank[r], f"Rank {r} mismatch"
        assert ring.fallback_count == 0
        assert ring.publish_count == num_steps
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        ring.close()

    # Confirm creator unlinked /dev/shm segment cleanly.
    try:
        stale = shared_memory.SharedMemory(name=shm_name, create=False)
    except FileNotFoundError:
        pass
    else:
        stale.close()
        stale.unlink()
        raise AssertionError(f"/dev/shm segment {shm_name} leaked after close()")


def test_slot_busy_deadlock_free_fallback_and_recovery() -> None:
    """Lagging reader triggers non-blocking heap fallback, then recovers on ack."""
    ring = GrammarBitmaskShmRing(
        max_rows=8, num_words=16, n_readers=2, n_slots=4, spin_timeout_s=0.005
    )
    try:
        held_handles = []
        for step in range(4):
            acq = ring.acquire_slot()
            assert acq is not None
            slot_idx, gen, slot_t, _ = acq
            slot_t[:4].fill_(step + 1)
            view = ring.publish_slot(slot_idx, gen, 4)
            # Deserialize on both readers, but only reader 0 acks.
            v0 = pickle.loads(pickle.dumps(view, protocol=pickle.HIGHEST_PROTOCOL))
            v1 = pickle.loads(pickle.dumps(view, protocol=pickle.HIGHEST_PROTOCOL))
            h0 = unwrap_shm_bitmask(_FakeGrammarOutput(["a"], v0))
            h1 = unwrap_shm_bitmask(_FakeGrammarOutput(["a"], v1))
            release_shm_bitmask(h0, 0)
            held_handles.append(h1)

        # All 4 slots are unacked by reader 1 -> acquire_slot must NOT deadlock.
        assert ring.acquire_slot(timeout_s=0.005) is None
        assert ring.fallback_count == 1
        # Slot 0 contents must remain intact for lagging reader 1.
        assert int(ring.slot_tensor(0)[0, 0].item()) == 1

        # Once reader 1 acks slot 0, acquire_slot immediately succeeds.
        release_shm_bitmask(held_handles[0], 1)
        acq_after = ring.acquire_slot(timeout_s=0.005)
        assert acq_after is not None
        assert acq_after[0] == 0 and acq_after[1] == 2
        for h in held_handles[1:]:
            release_shm_bitmask(h, 1)
    finally:
        close_reader_shm_cache()
        ring.close()


def test_dp_gt_1_local_rank_env_isolation() -> None:
    """Reader ack ignores polluted os.environ['LOCAL_RANK'] (DP > 1 safety)."""
    ring = GrammarBitmaskShmRing(
        max_rows=4, num_words=8, n_readers=2, n_slots=4, spin_timeout_s=0.01
    )
    try:
        acq = ring.acquire_slot()
        assert acq is not None
        slot_idx, gen, slot_t, _ = acq
        slot_t[:2].fill_(42)
        view = ring.publish_slot(slot_idx, gen, 2)
        payload = pickle.dumps(
            _FakeGrammarOutput(["r0", "r1"], view), protocol=pickle.HIGHEST_PROTOCOL
        )
        # Simulate DP rank 3 on a DP=4, TP=2 host: env LOCAL_RANK is 6 and 7,
        # while per-EngineCore local_rank passed to TPUWorker.__init__ is 0 and 1.
        for dp_local_rank, env_local_rank in ((0, "6"), (1, "7")):
            with patch.dict(os.environ, {"LOCAL_RANK": env_local_rank}):
                go = pickle.loads(payload)
                handle = unwrap_shm_bitmask(go)
                assert handle is not None
                assert type(go.grammar_bitmask) is np.ndarray
                assert int(go.grammar_bitmask[0, 0]) == 42
                release_shm_bitmask(handle, dp_local_rank)

        # Next wraparound of slot 0 succeeds immediately.
        for _ in range(3):
            a = ring.acquire_slot()
            assert a is not None
            ring.publish_slot(a[0], a[1], 1)
        wrap = ring.acquire_slot(timeout_s=0.01)
        assert wrap is not None and wrap[0] == 0 and wrap[1] == 2
    finally:
        close_reader_shm_cache()
        ring.close()


def test_eligibility_gates_and_statvfs_fallback() -> None:
    """Default-off, opt-in gates (UniProc/multi-host/statvfs), and valid alloc."""

    class _FakeMP:
        pass

    _FakeMP.__name__ = "MultiprocExecutor"

    class _FakeTpuMP(_FakeMP):
        pass

    class _FakeRay:
        pass

    def _make_mgr(backend, world_size, local_world_size, nnodes_within_dp):
        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(
                distributed_executor_backend=backend,
                world_size=world_size,
                local_world_size=local_world_size,
                nnodes_within_dp=nnodes_within_dp,
            ),
            model_config=SimpleNamespace(get_vocab_size=lambda: 256),
            scheduler_config=SimpleNamespace(max_num_seqs=8, async_scheduling=True),
            num_speculative_tokens=0,
        )
        return SimpleNamespace(vllm_config=cfg)

    # Default-off when env var is unset -> evaluates False and allocates no ring
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("VLLM_TPU_SD_SHM_BITMASK", None)
        assert envs.VLLM_TPU_SD_SHM_BITMASK is False
        assert ensure_shm_ring(_make_mgr(_FakeTpuMP, 8, 8, 1)) is None

    # Explicit disable -> disabled
    with patch.dict(os.environ, {"VLLM_TPU_SD_SHM_BITMASK": "0"}):
        assert envs.VLLM_TPU_SD_SHM_BITMASK is False
        assert ensure_shm_ring(_make_mgr(_FakeTpuMP, 8, 8, 1)) is None

    # Opt-in enabled -> eligibility gates and /dev/shm headroom are enforced
    with patch.dict(os.environ, {"VLLM_TPU_SD_SHM_BITMASK": "1"}):
        assert envs.VLLM_TPU_SD_SHM_BITMASK is True
        # UniProc -> ineligible
        assert ensure_shm_ring(_make_mgr("uni", 1, 1, 1)) is None
        # Ray -> ineligible
        assert ensure_shm_ring(_make_mgr(_FakeRay, 8, 8, 1)) is None
        # Multi-host DP replica -> ineligible
        assert ensure_shm_ring(_make_mgr("mp", 16, 8, 2)) is None
        # Insufficient /dev/shm free space -> clean fallback
        tiny_stat = SimpleNamespace(f_bavail=10, f_frsize=4096)
        with patch.object(os, "statvfs", return_value=tiny_stat):
            assert ensure_shm_ring(_make_mgr(_FakeTpuMP, 8, 8, 1)) is None

        # Valid local TpuMultiprocExecutor -> allocates ring
        mgr = _make_mgr(_FakeTpuMP, 4, 4, 1)
        ring = ensure_shm_ring(mgr)
        assert ring is not None
        try:
            assert ring.n_readers == 4
            assert ring.n_slots == 6
            assert ring.max_rows == 8
            assert ring.num_words == 8
        finally:
            ring.close()


def test_atexit_cleanup_unlinks_unclosed_ring() -> None:
    """Process exit unlinks an unclosed GrammarBitmaskShmRing without leaks."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_SRC_ROOT)
    env["VLLM_TARGET_DEVICE"] = "cpu"
    env["VLLM_PLUGINS"] = ""
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    code = """
from vllm_torchtpu.structured_decoding.shm_bitmask_ring import GrammarBitmaskShmRing
ring = GrammarBitmaskShmRing(max_rows=4, num_words=8, n_readers=2, n_slots=4)
print(ring.shm_name, flush=True)
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    shm_name = res.stdout.strip().splitlines()[-1]
    assert shm_name
    try:
        leaked = shared_memory.SharedMemory(name=shm_name, create=False)
    except FileNotFoundError:
        pass
    else:
        leaked.close()
        leaked.unlink()
        raise AssertionError(f"atexit failed to unlink {shm_name}")


def test_derived_slice_falls_back_to_plain_pickle() -> None:
    """Slicing a ShmBitmaskView clears wire metadata so partial views copy normally."""
    ring = GrammarBitmaskShmRing(max_rows=4, num_words=8, n_readers=1, n_slots=4)
    try:
        slot_idx, gen, slot_t, _ = ring.acquire_slot()  # type: ignore[misc]
        slot_t[:4].copy_(torch.arange(32, dtype=torch.int32).view(4, 8))
        view = ring.publish_slot(slot_idx, gen, 4)
        sub = view[:2, :4]
        assert isinstance(sub, ShmBitmaskView)
        assert sub._shm_wire_meta is None
        restored = pickle.loads(pickle.dumps(sub, protocol=pickle.HIGHEST_PROTOCOL))
        expected = np.arange(32, dtype=np.int32).reshape(4, 8)[:2, :4]
        assert np.array_equal(restored, expected)
    finally:
        ring.close()


def test_patch_shm_bitmask_ring_end_to_end() -> None:
    """Patched StructuredOutputManager writes directly into shm and clears on exit."""

    class _FakeSOM:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            self.backend = object()
            self._grammar_bitmask = None

        def grammar_bitmask(self, requests, req_ids, spec_tokens):
            if not req_ids:
                return None
            if self._grammar_bitmask is None:
                self._grammar_bitmask = torch.zeros((8, 8), dtype=torch.int32)
            for i, rid in enumerate(req_ids):
                self._grammar_bitmask[i].fill_(requests[rid])
            return self._grammar_bitmask[: len(req_ids)].numpy()

        def clear_backend(self):
            self.backend = None

    fake_mod = types.ModuleType("vllm.v1.structured_output")
    fake_mod.StructuredOutputManager = _FakeSOM  # type: ignore[attr-defined]
    fake_vllm = types.ModuleType("vllm")
    fake_v1 = types.ModuleType("vllm.v1")
    fake_vllm.v1 = fake_v1  # type: ignore[attr-defined]
    fake_v1.structured_output = fake_mod  # type: ignore[attr-defined]

    with patch.dict(
        sys.modules,
        {
            "vllm": fake_vllm,
            "vllm.v1": fake_v1,
            "vllm.v1.structured_output": fake_mod,
        },
    ):
        shm_mod.patch_shm_bitmask_ring()
        # Idempotent second call.
        shm_mod.patch_shm_bitmask_ring()

        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(
                distributed_executor_backend="mp",
                world_size=2,
                local_world_size=2,
                nnodes_within_dp=1,
            ),
            model_config=SimpleNamespace(
                get_vocab_size=lambda: 256, is_diffusion=False
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=8, async_scheduling=True),
            num_speculative_tokens=0,
        )
        # 1. Default-off (env unset) leaves upstream bitmask path untouched
        #    and allocates no /dev/shm ring.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_TPU_SD_SHM_BITMASK", None)
            som_off = _FakeSOM(cfg)
            assert som_off._tpu_shm_ring is None  # type: ignore[attr-defined]
            bm_off = som_off.grammar_bitmask({"r0": 11, "r1": 22}, ["r0", "r1"], {})
            assert type(bm_off) is np.ndarray
            assert bm_off[0, 0] == 11 and bm_off[1, 0] == 22
            assert som_off._tpu_shm_ring is None  # type: ignore[attr-defined]
            som_off.clear_backend()

        # 2. Opt-in (VLLM_TPU_SD_SHM_BITMASK=1) activates GrammarBitmaskShmRing.
        with patch.dict(os.environ, {"VLLM_TPU_SD_SHM_BITMASK": "1"}):
            som = _FakeSOM(cfg)
            ring = som._tpu_shm_ring  # type: ignore[attr-defined]
            assert ring is not None
            shm_name = ring.shm_name

            # Empty request list returns None without advancing ring.
            assert som.grammar_bitmask({}, [], {}) is None
            assert ring.publish_count == 0

            # Non-empty batch publishes ShmBitmaskView directly from slot 0.
            bm = som.grammar_bitmask({"r0": 11, "r1": 22}, ["r0", "r1"], {})
            assert isinstance(bm, ShmBitmaskView)
            assert ring.publish_count == 1
            assert som._grammar_bitmask is None  # Restored after slot swap.

            # Worker unpickles, unwraps to plain ndarray, reads, and acks.
            go = pickle.loads(
                pickle.dumps(
                    _FakeGrammarOutput(["r0", "r1"], bm),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            )
            handle = unwrap_shm_bitmask(go)
            assert handle is not None
            assert type(go.grammar_bitmask) is np.ndarray
            assert go.grammar_bitmask[0, 0] == 11 and go.grammar_bitmask[1, 0] == 22
            release_shm_bitmask(handle, 0)
            release_shm_bitmask(handle, 1)  # idempotent on same handle!
            # Simulate second reader ack directly via a fresh unpickle.
            go2 = pickle.loads(
                pickle.dumps(
                    _FakeGrammarOutput(["r0", "r1"], bm),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            )
            h2 = unwrap_shm_bitmask(go2)
            release_shm_bitmask(h2, 1)

            close_reader_shm_cache()
            som.clear_backend()
            assert som._tpu_shm_ring is None  # type: ignore[attr-defined]
            try:
                leaked = shared_memory.SharedMemory(name=shm_name, create=False)
            except FileNotFoundError:
                pass
            else:
                leaked.close()
                leaked.unlink()
                raise AssertionError("clear_backend did not unlink shm ring")


def test_exception_in_sample_tokens_still_releases_slot() -> None:
    """Simulated TPUWorker.sample_tokens finally: releases slot on exception."""
    ring = GrammarBitmaskShmRing(
        max_rows=4, num_words=8, n_readers=1, n_slots=2, spin_timeout_s=0.05
    )
    try:
        acq = ring.acquire_slot()
        assert acq is not None
        slot_idx, gen, slot_t, _ = acq
        slot_t[:2].fill_(7)
        view = ring.publish_slot(slot_idx, gen, 2)
        go = pickle.loads(
            pickle.dumps(
                _FakeGrammarOutput(["r0", "r1"], view),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        )
        handle = unwrap_shm_bitmask(go)
        assert handle is not None
        raised = False
        try:
            try:
                raise RuntimeError("boom inside sample_tokens")
            finally:
                release_shm_bitmask(handle, 0)
        except RuntimeError:
            raised = True
        assert raised
        # Advance past slot 1 and wrap back to slot 0 -> must succeed immediately.
        acq1 = ring.acquire_slot()
        assert acq1 is not None
        ring.publish_slot(acq1[0], acq1[1], 1)
        wrap = ring.acquire_slot(timeout_s=0.05)
        assert wrap is not None and wrap[0] == 0 and wrap[1] == 2
    finally:
        close_reader_shm_cache()
        ring.close()
