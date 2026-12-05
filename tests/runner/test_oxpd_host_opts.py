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
"""CPU unit tests for the 4 ported oxpd host-cycle switches."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import l6_ab
from vllm_torchtpu.runner import l6_fskip, sampling_copy_full
from vllm_torchtpu.runner.stage_timing import RunnerStageTiming
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState


def test_runner_host_flags_default_off_and_compile_ignored(monkeypatch):
    for name in (
        "VLLM_TPU_GC_GEN2_THRESHOLD",
        "VLLM_TPU_SAMPLING_COPY_FULL",
        "VLLM_TPU_L6_FENCE_SKIP",
        "VLLM_TPU_STAGE_TIMING_OFF",
        "VLLM_TPU_SERIALIZE_COPY_WAIT",
        "VLLM_TPU_KVL_INWAIT",
    ):
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables
        assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert envs.VLLM_TPU_SAMPLING_COPY_FULL is False
    assert envs.VLLM_TPU_L6_FENCE_SKIP == ""


def test_sampling_copy_full_1d_and_2d_fallback(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_SAMPLING_COPY_FULL", raising=False)
    assert sampling_copy_full.install() is False

    orig_calls = []

    def orig_copy_slice(src: torch.Tensor, dst: torch.Tensor, length: int):
        orig_calls.append((src.shape, dst.shape, length))
        dst[:length].copy_(src[:length])
        return dst[:length]

    wrapped = sampling_copy_full.make_copy_slice(orig_copy_slice, full=True)

    # 1-D same shape/dtype: copies full buffer, returns [:length] view.
    src_1d = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    dst_1d = torch.zeros(4, dtype=torch.float32)
    l6_fskip.S.n = 0
    out = wrapped(src_1d, dst_1d, 2)
    assert out.tolist() == [1.0, 2.0]
    assert dst_1d.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert orig_calls == []
    assert l6_fskip.S.n == 1

    # 2-D buffer: falls back to original slice copy.
    src_2d = torch.ones((4, 3), dtype=torch.float32)
    dst_2d = torch.zeros((4, 3), dtype=torch.float32)
    out_2d = wrapped(src_2d, dst_2d, 2)
    assert out_2d.shape == (2, 3)
    assert len(orig_calls) == 1
    assert l6_fskip.S.n == 2


def test_sampling_copy_full_install_is_idempotent(monkeypatch):
    from vllm_torchtpu.runner.vllm_v1.worker import gpu_input_batch

    orig_vendored = gpu_input_batch.copy_slice
    monkeypatch.setattr(gpu_input_batch, "copy_slice", orig_vendored)
    try:
        from vllm.v1.worker import gpu_input_batch as upstream_gpu_input_batch

        monkeypatch.setattr(
            upstream_gpu_input_batch, "copy_slice", upstream_gpu_input_batch.copy_slice
        )
    except ImportError:
        upstream_gpu_input_batch = None

    monkeypatch.setenv("VLLM_TPU_SAMPLING_COPY_FULL", "1")
    assert sampling_copy_full.install() is True
    patched_once = gpu_input_batch.copy_slice
    assert patched_once is not orig_vendored
    assert getattr(patched_once, sampling_copy_full._MARK, False) is True

    # Calling install() a second time must not double-wrap.
    assert sampling_copy_full.install() is True
    assert gpu_input_batch.copy_slice is patched_once
    if upstream_gpu_input_batch is not None:
        assert (
            getattr(
                upstream_gpu_input_batch.copy_slice, sampling_copy_full._MARK, False
            )
            is True
        )


def test_l6_fence_skip_off_and_on(monkeypatch):
    # Default OFF: never skips, still resets S.n.
    monkeypatch.delenv("VLLM_TPU_L6_FENCE_SKIP", raising=False)
    l6_ab._resolve()
    l6_ab.begin_step()
    l6_fskip.S.n = 0
    assert l6_fskip.skip() is False
    l6_fskip.S.n = 3
    assert l6_fskip.skip() is False
    assert l6_fskip.S.n == 0

    # Enabled ON (an L6 lever, read per step): skips iff the chunk was carried
    # and S.n == 0; both counters reset at every record site.
    monkeypatch.setenv("VLLM_TPU_L6_FENCE_SKIP", "1")
    l6_ab._resolve()
    l6_ab.begin_step()
    l6_fskip.S.n = 0
    assert l6_fskip.skip() is False  # not carried
    l6_fskip.S.carried = True
    l6_fskip.S.n = 0
    assert l6_fskip.skip() is True
    assert l6_fskip.S.carried is False
    l6_fskip.S.carried = True
    l6_fskip.S.n = 1
    assert l6_fskip.skip() is False
    assert l6_fskip.S.n == 0
    assert l6_fskip.S.carried is False

    # Runner _record_input_staging_fence integration.
    recorded = []

    class FakeEvent:
        def record(self):
            recorded.append(self)

    fake_tpu = SimpleNamespace(Event=FakeEvent)
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)

    runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _fenced_h2d_sources=[],
        _input_staging_fence=None,
    )
    l6_fskip.S.n = 0
    l6_fskip.S.carried = True
    TPUModelRunner._record_input_staging_fence(runner)
    assert recorded == []
    assert runner._input_staging_fence is None

    # With an unfenced source, fence must be recorded.
    cb = Mock()
    runner._unfenced_h2d_sources.append((torch.zeros(1), cb))
    l6_fskip.S.n = 0
    l6_fskip.S.carried = True
    TPUModelRunner._record_input_staging_fence(runner)
    assert len(recorded) == 1
    assert runner._input_staging_fence is recorded[0]
    assert runner._unfenced_h2d_sources == []
    assert len(runner._fenced_h2d_sources) == 1
    assert l6_ab._state["counts"] == {
        "fskip.skip": 2,
        "fskip.rec_up": 2,
        "fskip.rec_nocarry": 1,
    }
    monkeypatch.delenv("VLLM_TPU_L6_FENCE_SKIP")
    l6_ab._resolve()


def test_stage_timing_off_skips_events_and_samples(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_STAGE_TIMING_OFF", "1")
    monkeypatch.setattr(
        "vllm_torchtpu.runner.stage_timing.TpuEvent",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("TpuEvent called")),
    )
    st = RunnerStageTiming(rank=0)
    with st.host_stage("prep"):
        pass
    with st.stage("forward"):
        pass
    assert st.take_samples() == ([], [])


def test_serialize_copy_wait_synchronizes_once(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_SERIALIZE_COPY_WAIT", "1")
    entered = threading.Event()
    release = threading.Event()
    sync_calls = []

    class _FakeEvent:
        def synchronize(self):
            sync_calls.append(1)
            entered.set()
            release.wait(timeout=2.0)

    state = AsyncTPUCopyState(
        chunks_cpu=[],
        chunk_real_lens=[],
        copy_ready_event=_FakeEvent(),
    )
    t2_waiting = threading.Event()
    orig_lock = state._wait_lock
    acquire_count = 0

    class _TrackingLock:
        def __enter__(self):
            nonlocal acquire_count
            acquire_count += 1
            if acquire_count == 2:
                t2_waiting.set()
            orig_lock.acquire()
            return self

        def __exit__(self, exc_type, exc, tb):
            orig_lock.release()
            return False

    state._wait_lock = _TrackingLock()  # type: ignore[assignment]
    t1 = threading.Thread(target=state.wait)
    t2 = threading.Thread(target=state.wait)
    t1.start()
    assert entered.wait(timeout=2.0)
    t2.start()
    assert t2_waiting.wait(timeout=2.0)
    assert t2.is_alive()
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert not t1.is_alive() and not t2.is_alive()
    assert len(sync_calls) == 1
    assert state.completed is True
