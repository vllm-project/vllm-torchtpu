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
"""Unit tests for ShmTensorArena TPU event fencing and staged non-blocking
encoder H2D transfers."""

from __future__ import annotations

import gc
from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.device_communicators import shm_tensor_arena

from vllm_torchtpu.multimodal import shm_arena_fence_patch
from vllm_torchtpu.runner import mm_encoder_manager as mm


class _FakeTpuEvent:
    instances: list[_FakeTpuEvent] = []

    def __init__(self) -> None:
        self.recorded = False
        self.done = False
        _FakeTpuEvent.instances.append(self)

    def record(self) -> None:
        self.recorded = True

    def query(self) -> bool:
        return self.done


@pytest.fixture(autouse=True)
def _restore_arena_class(monkeypatch: pytest.MonkeyPatch) -> None:
    arena_cls = shm_tensor_arena.ShmTensorArena
    monkeypatch.setattr(arena_cls, "flush_releases", arena_cls.flush_releases)
    monkeypatch.setattr(
        arena_cls, "_record_release_event", arena_cls._record_release_event
    )
    _FakeTpuEvent.instances.clear()


def _make_stub_arena() -> tuple[shm_tensor_arena.ShmTensorArena, list[list[int]]]:
    arena = object.__new__(shm_tensor_arena.ShmTensorArena)
    arena._pinned = False
    arena._pending_release = []
    arena._deferred_releases = []
    released: list[list[int]] = []
    arena._mark_released = released.append  # type: ignore[method-assign]
    return arena, released


def test_flush_releases_retains_unpinned_slots_until_tpu_event_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
    )
    shm_arena_fence_patch.patch_shm_arena_tpu_fence()
    arena, released = _make_stub_arena()
    pending_list_ref = arena._pending_release

    arena._pending_release.extend([0, 2])
    arena.flush_releases()

    assert arena._pending_release is pending_list_ref
    assert arena._pending_release == []
    assert released == []
    assert len(_FakeTpuEvent.instances) == 1
    ev1 = _FakeTpuEvent.instances[0]
    assert ev1.recorded is True

    # Still in flight: second flush adds a second event without releasing ev1's slots.
    arena._pending_release.append(5)
    arena.flush_releases()
    assert released == []
    assert len(_FakeTpuEvent.instances) == 2
    ev2 = _FakeTpuEvent.instances[1]

    # ev1 completes, ev2 still pending: only [0, 2] are retired.
    ev1.done = True
    arena.flush_releases()
    assert len(released) == 1
    assert set(released[0]) == {0, 2}
    assert len(arena._deferred_releases) == 1

    # ev2 completes: slot 5 is retired.
    ev2.done = True
    arena.flush_releases()
    assert len(released) == 2
    assert released[1] == [5]
    assert arena._deferred_releases == []


def test_flush_releases_accepts_callable_event_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matches torch_tpu's decorated callable factory `torch.tpu.Event`, which
    is a function rather than a raw Python class."""

    def event_factory() -> _FakeTpuEvent:
        return _FakeTpuEvent()

    assert not isinstance(event_factory, type)
    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(Event=event_factory), raising=False
    )
    shm_arena_fence_patch.patch_shm_arena_tpu_fence()
    arena, released = _make_stub_arena()

    arena._pending_release.append(1)
    arena.flush_releases()
    assert released == []
    assert len(_FakeTpuEvent.instances) == 1
    assert _FakeTpuEvent.instances[0].recorded is True

    _FakeTpuEvent.instances[0].done = True
    arena.flush_releases()
    assert released == [[1]]


def test_flush_releases_degrades_safely_without_torch_tpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(torch, "tpu", raising=False)
    shm_arena_fence_patch.patch_shm_arena_tpu_fence()
    arena, released = _make_stub_arena()

    arena._pending_release.append(3)
    arena.flush_releases()

    assert released == [[3]]
    assert arena._deferred_releases == []


def test_flush_releases_degrades_safely_and_warns_when_event_record_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenEvent:
        def record(self) -> None:
            raise RuntimeError("TPU runtime not initialized")

    warnings: list[str] = []
    monkeypatch.setattr(
        shm_arena_fence_patch.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args if args else msg),
    )
    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(Event=_BrokenEvent), raising=False
    )
    shm_arena_fence_patch.patch_shm_arena_tpu_fence()
    arena, released = _make_stub_arena()

    arena._pending_release.append(7)
    arena.flush_releases()

    assert released == [[7]]
    assert arena._deferred_releases == []
    assert len(warnings) == 1
    assert "TPU runtime not initialized" in warnings[0]


def test_real_shm_arena_blocks_writer_reuse_while_tpu_event_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end 1-slot arena: writer cannot reclaim the slot after reader GC
    until the recorded TPU event reports completion."""
    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
    )
    shm_arena_fence_patch.patch_shm_arena_tpu_fence()

    writer = shm_tensor_arena.ShmTensorArena(n_reader=1, n_slots=1, slot_bytes=4096)
    reader = None
    try:
        reader = shm_tensor_arena.ShmTensorArena(
            n_reader=1,
            n_slots=1,
            slot_bytes=4096,
            name=writer.shared_memory.name,
            reader_rank=0,
        )
        payload = torch.arange(16, dtype=torch.uint8)
        idx = writer.write_tensor(payload)
        assert idx == 0

        view = reader.get_tensor(
            idx, payload.nbytes, payload.dtype, tuple(payload.shape)
        )
        assert torch.equal(view, payload)
        del view
        gc.collect()

        reader.flush_releases()
        assert len(_FakeTpuEvent.instances) == 1
        # TPU H2D still in flight -> writer MUST NOT overwrite slot 0.
        assert writer.write_tensor(payload) is None

        # Mark TPU event complete -> flush retires slot -> writer reclaims slot 0.
        _FakeTpuEvent.instances[0].done = True
        reader.flush_releases()
        assert writer.write_tensor(payload) == 0
    finally:
        if reader is not None:
            reader.shared_memory.close()
        writer.shared_memory.close()
        writer.shared_memory.unlink()
        writer.is_creator = False


def test_pad_to_template_routes_cpu_inputs_through_staged_upload() -> None:
    """Scalar, exact-shape, and partial-shape CPU tensors route through
    `mgr.upload` (runner `stage_h2d_upload`) when wired; standalone manager
    falls back safely to blocking `_upload_blocking` without UAF."""
    mgr = object.__new__(mm.MMEncoderManager)
    target_device = torch.device("meta")
    mgr.device = target_device
    mgr.config = SimpleNamespace(padding_logics={})
    mgr.budget_templates = {
        "default": {
            4: {
                "max_seqlen": torch.empty((), dtype=torch.int32, device=target_device),
                "pos_embeds": torch.empty(
                    (4, 2), dtype=torch.float32, device=target_device
                ),
                "pixels": torch.empty(
                    (4, 2), dtype=torch.float32, device=target_device
                ),
            }
        }
    }

    staged: list[tuple[int, ...]] = []

    def fake_upload(x: torch.Tensor) -> torch.Tensor:
        assert x.is_contiguous()
        staged.append(tuple(x.shape))
        return x.to(target_device)

    mgr.upload = fake_upload
    out = mgr._pad_to_template(
        {
            "max_seqlen": torch.tensor(4, dtype=torch.int32),
            "pos_embeds": torch.ones((4, 2), dtype=torch.float32),
            "pixels": torch.ones((2, 2), dtype=torch.float32),
        },
        budget=4,
    )
    assert staged == [(), (4, 2), (2, 2)]
    assert out["max_seqlen"].device == target_device
    assert out["pos_embeds"].device == target_device
    assert out["pixels"].device == target_device

    # Already on template device -> zero upload calls and exact object preserved.
    staged.clear()
    on_device = torch.empty((4, 2), dtype=torch.float32, device=target_device)
    out_same = mgr._pad_to_template({"pos_embeds": on_device}, budget=4)
    assert staged == []
    assert out_same["pos_embeds"] is on_device

    # Default standalone upload blocks safely without passing non_blocking=True.
    seen_kwargs: list[dict] = []

    class _TrackingTensor(torch.Tensor):
        def to(self, *args, **kwargs):
            seen_kwargs.append(dict(kwargs))
            return super().to(*args, **kwargs)

    mgr.upload = mgr._upload_blocking
    mgr._pad_to_template(
        {
            "max_seqlen": torch.tensor(4, dtype=torch.int32).as_subclass(
                _TrackingTensor
            ),
            "pos_embeds": torch.ones((4, 2), dtype=torch.float32).as_subclass(
                _TrackingTensor
            ),
        },
        budget=4,
    )
    assert len(seen_kwargs) == 2
    assert all(not kw.get("non_blocking", False) for kw in seen_kwargs)


def test_pad_to_template_honors_explicit_warmup_upload_and_to_device_staging() -> None:
    """Explicit `upload=` (used by `_capture_budget_graph` warmup) overrides
    `mgr.upload`, `_to_device`/`_eager_inputs` route CPU tensors through
    `upload` while preserving `keep_on_cpu`, and unstaged CPU copies stay
    blocking."""
    target_device = torch.device("meta")
    mgr = object.__new__(mm.MMEncoderManager)
    mgr.device = target_device
    mgr.host_batches = True
    mgr.keep_on_cpu = ("video_grid_thw",)
    mgr.config = SimpleNamespace(padding_logics={})
    mgr.budget_templates = {
        "default": {
            4: {
                "max_seqlen": torch.empty((), dtype=torch.int32, device=target_device),
                "pixels": torch.empty(
                    (4, 2), dtype=torch.float32, device=target_device
                ),
            }
        }
    }

    staged: list[tuple[int, ...]] = []
    explicit: list[tuple[int, ...]] = []

    def fake_upload(x: torch.Tensor) -> torch.Tensor:
        assert x.is_contiguous()
        staged.append(tuple(x.shape))
        return x.to(target_device)

    def warmup_upload(x: torch.Tensor) -> torch.Tensor:
        assert x.is_contiguous()
        explicit.append(tuple(x.shape))
        return x.to(target_device)

    mgr.upload = fake_upload
    mgr._pad_to_template(
        {
            "max_seqlen": torch.tensor(4, dtype=torch.int32),
            "pixels": torch.ones((2, 2), dtype=torch.float32),
        },
        budget=4,
        upload=warmup_upload,
    )
    assert staged == []
    assert explicit == [(), (2, 2)]

    grid = torch.tensor([[1, 2, 2]], dtype=torch.int64)
    eager = mgr._eager_inputs(
        {
            "pixel_values_videos": mm.HostRowSlices(
                (torch.ones((2, 4), dtype=torch.uint8),)
            ),
            "video_grid_thw": grid,
        }
    )
    assert staged == [(2, 4)]
    assert eager["pixel_values_videos"].device == target_device
    assert eager["video_grid_thw"] is grid

    # Without an upload callback (or when targeting a device other than
    # `mgr.device`), CPU copies stay blocking so no host buffer is left
    # unstaged in flight.
    seen_kwargs: list[dict] = []

    class _TrackingTensor(torch.Tensor):
        def to(self, *args, **kwargs):
            seen_kwargs.append(dict(kwargs))
            return super().to(*args, **kwargs)

    mm._to_device(
        {"px": torch.ones((2, 4), dtype=torch.uint8).as_subclass(_TrackingTensor)},
        target_device,
        keep_on_cpu=(),
        upload=None,
    )
    mgr.device = torch.device("cpu")
    mgr._move_to_template_device(
        torch.ones((2, 4), dtype=torch.uint8).as_subclass(_TrackingTensor),
        target_device,
    )
    assert len(seen_kwargs) == 2
    assert all(not kw.get("non_blocking", False) for kw in seen_kwargs)
