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
"""CPU unit tests for LoopPPBuffered and LoopPPRunnerState (Looping PP4)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.distributed import pp_buffered, pp_loop_buffered
from vllm_torchtpu.distributed.pp_loop_buffered import LoopPPBuffered
from vllm_torchtpu.models.vllm.glm_loop.layout import (
    expand_glm_loop_config,
    resolve_glm_loop_pp_plan,
)
from vllm_torchtpu.models.vllm.glm_loop.model import CYCLE_INPUT_KEY
from vllm_torchtpu.runner.pp_loop_runner import (
    LoopPPRunnerState,
    PendingLoopMicrobatch,
    snapshot_attn_metadata,
)

HIDDEN = 8
TOPK_WIDTH = 4
MAX_ROWS = 64
TIMEOUT = 15.0


class _Work:
    def wait(self) -> bool:
        return True


class _Fence:
    def synchronize(self) -> None:
        pass


class _CyclicTransport:
    """Thread-safe fake torch.distributed isend/irecv supporting cyclic edges."""

    def __init__(self) -> None:
        self.cv = threading.Condition()
        self.posted: dict[tuple[int, int, int], torch.Tensor] = {}
        self.landed: dict[int, torch.Tensor] = {}
        self.sends: list[tuple[tuple[int, int, int], int]] = []
        self._tls = threading.local()

    def set_rank(self, rank: int) -> None:
        self._tls.rank = rank

    def irecv(self, tensor: torch.Tensor, src: int, tag: int) -> _Work:
        dst = self._tls.rank
        key = (src, dst, tag)
        with self.cv:
            assert key not in self.posted, f"duplicate receive {key}"
            self.posted[key] = tensor
            self.cv.notify_all()
        return _Work()

    def isend(self, tensor: torch.Tensor, dst: int, tag: int) -> _Work:
        src = self._tls.rank
        key = (src, dst, tag)
        with self.cv:
            if not self.cv.wait_for(lambda: key in self.posted, timeout=TIMEOUT):
                raise TimeoutError(f"send {key} never found matching receive")
            target = self.posted.pop(key)
            assert (target.shape, target.dtype) == (tensor.shape, tensor.dtype)
            target.copy_(tensor)
            self.landed[id(target)] = target
            self.sends.append((key, int(tensor.shape[0])))
            self.cv.notify_all()
        return _Work()

    def wait_landed(self, tensor: torch.Tensor) -> None:
        with self.cv:
            if not self.cv.wait_for(
                lambda: self.landed.get(id(tensor)) is tensor, timeout=TIMEOUT
            ):
                raise TimeoutError("received tensor never landed")


def _make_78l_plans():
    types = ["full", "full", "full"] + [
        "full" if (i - 2) % 4 == 0 else "shared" for i in range(3, 78)
    ]
    cfg = SimpleNamespace(
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        index_topk=TOPK_WIDTH,
        loop_swa_window=128,
        indexer_types=types,
    )
    layout = expand_glm_loop_config(cfg)
    return [
        resolve_glm_loop_pp_plan(layout, 4, r, cfg.index_topk_pattern) for r in range(4)
    ]


def _build_handoffs(monkeypatch: pytest.MonkeyPatch, depth: int = 2):
    from vllm.distributed import parallel_state

    transport = _CyclicTransport()
    plans = _make_78l_plans()

    monkeypatch.setattr(torch.distributed, "isend", transport.isend)
    monkeypatch.setattr(torch.distributed, "irecv", transport.irecv)
    monkeypatch.setattr(pp_loop_buffered, "_flush", lambda tensors: None)
    monkeypatch.setattr(pp_loop_buffered, "_fence", _Fence)

    orig_first_and_last = pp_buffered._first_and_last

    def _wait_first_and_last(x: torch.Tensor) -> tuple[float, float]:
        transport.wait_landed(x)
        return orig_first_and_last(x)

    monkeypatch.setattr(pp_loop_buffered, "_first_and_last", _wait_first_and_last)

    current = {"rank": 0}
    monkeypatch.setattr(
        parallel_state,
        "get_pp_group",
        lambda: SimpleNamespace(
            rank_in_group=current["rank"],
            world_size=4,
            ranks=[0, 1, 2, 3],
        ),
    )

    handoffs: list[LoopPPBuffered] = []
    for stage in range(4):
        current["rank"] = stage
        h = LoopPPBuffered(
            plan=plans[stage],
            device=torch.device("cpu"),
            max_rows=MAX_ROWS,
            hidden_spec=((HIDDEN,), torch.float32),
            topk_spec=((TOPK_WIDTH,), torch.int32),
            cycle_input_key=CYCLE_INPUT_KEY,
            depth=depth,
        )
        # Ensure background send threads know their stage rank in _CyclicTransport.
        for ch in h._outbound.values():
            orig_send = ch.link.send

            def _wrapped_send(transfer, staged, _orig=orig_send, _stage=stage):
                transport.set_rank(_stage)
                return _orig(transfer, staged)

            ch.link.send = _wrapped_send  # type: ignore[method-assign]
        handoffs.append(h)
    return transport, plans, handoffs


def _run_stages(transport: _CyclicTransport, fns: list):
    errors: list[BaseException] = []

    def _target(stage: int, fn):
        transport.set_rank(stage)
        try:
            fn()
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_target, args=(s, fn)) for s, fn in enumerate(fns)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=TIMEOUT)
        assert not t.is_alive(), "Loop PP stage thread timed out (deadlock)"
    assert not errors, f"Stage errors: {errors}"


def test_loop_pp4_warmup_and_interleaved_microbatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise all 5 cyclic hops under warmup + 8 interleaved microbatches."""
    transport, _, handoffs = _build_handoffs(monkeypatch, depth=2)

    # 1. Warmup verifies every directed hop 0->1->2->1->2->3.
    _run_stages(transport, [h.warmup for h in handoffs])

    # 2. Run 8 microbatches with varying row buckets through the exact
    # interleaved schedule: PP1/PP2 run c0(s) then c1(s-1), then final drain.
    buckets = [16, 64, 32, 64, 16, 32, 64, 16]
    pp3_results: list[torch.Tensor] = []

    def stage0():
        for step, rows in enumerate(buckets):
            val = float(step + 1)
            h = torch.full((rows, HIDDEN), val, dtype=torch.float32)
            r = torch.zeros_like(h)
            handoffs[0].end_pass(0, {"hidden_states": h, "residual": r}, rows)

    def stage1():
        pending = None
        for step, rows in enumerate(buckets):
            # Pass 0 (Cycle 0): recv from PP0, add +10, send h + topk to PP2.
            inc = handoffs[1].start_pass(0, rows)
            assert inc is not None
            transport.wait_landed(inc["hidden_states"])
            h0 = inc["hidden_states"] + inc["residual"]
            cin0 = h0.clone()
            out0 = h0 + 10.0
            topk0 = torch.full((rows, TOPK_WIDTH), step + 100, dtype=torch.int32)
            handoffs[1].end_pass(
                0,
                {
                    "hidden_states": out0,
                    "residual": torch.zeros_like(out0),
                    "topk_indices": topk0,
                },
                rows,
            )
            # Interleave: drain previous microbatch's Cycle 1!
            if pending is not None:
                p_rows, p_cin0 = pending
                inc1 = handoffs[1].start_pass(1, p_rows)
                assert inc1 is not None
                transport.wait_landed(inc1["hidden_states"])
                h1 = inc1["hidden_states"] + p_cin0 * 0.5
                cin1 = h1.clone()
                handoffs[1].end_pass(
                    1,
                    {
                        "hidden_states": h1 + 100.0,
                        "residual": torch.zeros_like(h1),
                        CYCLE_INPUT_KEY: cin1,
                    },
                    p_rows,
                )
            pending = (rows, cin0)
        # Final drain of last microbatch.
        assert pending is not None
        p_rows, p_cin0 = pending
        inc1 = handoffs[1].start_pass(1, p_rows)
        assert inc1 is not None
        transport.wait_landed(inc1["hidden_states"])
        h1 = inc1["hidden_states"] + p_cin0 * 0.5
        cin1 = h1.clone()
        handoffs[1].end_pass(
            1,
            {
                "hidden_states": h1 + 100.0,
                "residual": torch.zeros_like(h1),
                CYCLE_INPUT_KEY: cin1,
            },
            p_rows,
        )

    def stage2():
        pending = None
        for step, rows in enumerate(buckets):
            # Pass 0 (Cycle 0): recv h + topk from PP1, send h back to PP1.
            inc = handoffs[2].start_pass(0, rows)
            assert inc is not None
            transport.wait_landed(inc["hidden_states"])
            transport.wait_landed(inc["topk_indices"])
            assert int(inc["topk_indices"][0, 0].item()) == step + 100
            h0 = inc["hidden_states"] + 20.0
            handoffs[2].end_pass(
                0, {"hidden_states": h0, "residual": torch.zeros_like(h0)}, rows
            )
            if pending is not None:
                p_rows, p_topk_val = pending
                inc1 = handoffs[2].start_pass(1, p_rows)
                assert inc1 is not None
                transport.wait_landed(inc1["hidden_states"])
                transport.wait_landed(inc1[CYCLE_INPUT_KEY])
                h1 = (
                    inc1["hidden_states"]
                    + inc1[CYCLE_INPUT_KEY] * 0.25
                    + float(p_topk_val)
                )
                handoffs[2].end_pass(1, {"hidden_states": h1}, p_rows)
            pending = (rows, int(inc["topk_indices"][0, 0].item()))
        # Final drain.
        assert pending is not None
        p_rows, p_topk_val = pending
        inc1 = handoffs[2].start_pass(1, p_rows)
        assert inc1 is not None
        transport.wait_landed(inc1["hidden_states"])
        transport.wait_landed(inc1[CYCLE_INPUT_KEY])
        h1 = inc1["hidden_states"] + inc1[CYCLE_INPUT_KEY] * 0.25 + float(p_topk_val)
        handoffs[2].end_pass(1, {"hidden_states": h1}, p_rows)

    def stage3():
        for rows in buckets:
            inc = handoffs[3].start_pass(0, rows)
            assert inc is not None
            transport.wait_landed(inc["hidden_states"])
            pp3_results.append(inc["hidden_states"].clone())
            handoffs[3].end_pass(0, None, rows)

    try:
        _run_stages(transport, [stage0, stage1, stage2, stage3])
    finally:
        for h in handoffs:
            h.close()

    assert len(pp3_results) == len(buckets)
    for step, (rows, res) in enumerate(zip(buckets, pp3_results)):
        x = float(step + 1)
        c1_in = (x + 10.0 + 20.0) + x * 0.5
        expected = (c1_in + 100.0) + c1_in * 0.25 + float(step + 100)
        assert res.shape == (rows, HIDDEN)
        assert torch.allclose(res, torch.full((rows, HIDDEN), expected))


def test_snapshot_metadata_and_pre_drain_and_kv_budget_scale() -> None:
    """Verify metadata snapshotting, abort pre-drain detection, and KV scaling."""
    shared_seq_lens = torch.tensor([128, 256], dtype=torch.int32)
    shared_blocks = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    meta_full = SimpleNamespace(
        seq_lens=shared_seq_lens,
        block_tables=shared_blocks,
        tag="full",
    )
    meta_swa = SimpleNamespace(
        seq_lens=shared_seq_lens,
        block_tables=torch.tensor([[5, 6], [7, 8]], dtype=torch.int32),
        tag="swa",
    )
    per_layer = {"layer.26": meta_full, "layer.27": meta_full, "layer.54": meta_swa}

    snap = snapshot_attn_metadata(per_layer)
    # Layers sharing the same group metadata stay deduplicated in the snapshot.
    assert snap["layer.26"] is snap["layer.27"]
    assert snap["layer.26"] is not meta_full
    # Mutating runner staging buffers after snapshot does NOT corrupt snapshot!
    shared_seq_lens.fill_(999)
    shared_blocks.fill_(0)
    assert snap["layer.26"].seq_lens.tolist() == [128, 256]
    assert snap["layer.26"].block_tables.tolist() == [[1, 2], [3, 4]]
    assert snap["layer.54"].seq_lens.tolist() == [128, 256]

    plans = _make_78l_plans()
    state = LoopPPRunnerState(
        plan=plans[1],
        hidden_spec=((HIDDEN,), torch.bfloat16),
        topk_spec=((TOPK_WIDTH,), torch.int32),
        incoming_topk=None,
        outgoing_topk={},
        cycle0_topk=(),
    )
    assert not state.needs_pre_drain({"req-1"})
    state.pending = PendingLoopMicrobatch(
        is_dummy=False,
        num_tokens_padded=16,
        req_ids=frozenset({"req-1", "req-2"}),
    )
    assert not state.needs_pre_drain({"req-3"})
    assert state.needs_pre_drain({"req-2", "req-9"})
    state.pending = PendingLoopMicrobatch.dummy(16)
    assert not state.needs_pre_drain({"req-2"})

    # Verify kv_budget_scale on PP1 (14 Full + 4 Indexers = 18 vs 14 SWA -> 18/32)
    # and PP0 (no SWA -> 1.0).
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

    full_spec = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=576, dtype=torch.float8_e4m3fn
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        sliding_window=128,
    )
    pp1_specs = {
        **{f"full_{i}": full_spec for i in range(18)},
        **{f"swa_{i}": swa_spec for i in range(14)},
    }
    assert state.kv_budget_scale(pp1_specs) == pytest.approx(18 / 32)
    state_pp0 = LoopPPRunnerState(
        plan=plans[0],
        hidden_spec=((HIDDEN,), torch.bfloat16),
        topk_spec=None,
        incoming_topk=None,
        outgoing_topk={},
        cycle0_topk=(),
    )
    assert state_pp0.kv_budget_scale(pp1_specs) == 1.0


def test_loop_pp_nonblock_dummy_batch_queues_without_blocking():
    """Looping PP4 execute_dummy_batch dispatches non-blocking RPCs up to
    max_concurrent_batches and reaps oldest futures in FIFO order."""
    from types import SimpleNamespace

    from vllm_torchtpu.distributed.pp_engine import (
        _install_loop_pp_nonblock_dummy_batch,
    )

    class _FakeFuture:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self._done = False
            self.awaited = False

        def done(self) -> bool:
            return self._done

        def result(self) -> None:
            self.awaited = True
            self._done = True

    class _FakeExecutor:
        def __init__(self, vllm_config) -> None:
            self.vllm_config = vllm_config
            self.rpc_calls: list[tuple[str, bool]] = []
            self.futures: list[_FakeFuture] = []
            self.sync_calls = 0

        def execute_dummy_batch(self) -> None:
            self.sync_calls += 1

        def collective_rpc(self, method: str, *, non_block: bool = False):
            self.rpc_calls.append((method, non_block))
            fut = _FakeFuture(len(self.futures))
            self.futures.append(fut)
            return fut

    loop_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=4),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="glm_loop_text")
        ),
        max_concurrent_batches=3,
    )
    _install_loop_pp_nonblock_dummy_batch(_FakeExecutor, loop_cfg)

    ex = _FakeExecutor(loop_cfg)
    ex.execute_dummy_batch()
    ex.execute_dummy_batch()
    ex.execute_dummy_batch()
    assert ex.rpc_calls == [("execute_dummy_batch", True)] * 3
    assert not any(f.awaited for f in ex.futures)

    # 4th call hits max_concurrent_batches=3 -> awaits oldest future (idx 0).
    ex.execute_dummy_batch()
    assert ex.futures[0].awaited
    assert not ex.futures[1].awaited

    # Non-looping PP1 falls back to original synchronous method.
    non_loop_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="glm_loop_text")
        ),
        max_concurrent_batches=1,
    )
    ex_pp1 = _FakeExecutor(non_loop_cfg)
    ex_pp1.execute_dummy_batch()
    assert ex_pp1.sync_calls == 1
    assert ex_pp1.rpc_calls == []
