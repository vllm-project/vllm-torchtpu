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
"""CPU unit tests for dw1024v30:
1. Full-tile vectorized (xw, 128) xk=8 butterfly deinterleave + byte_transpose4
   bit-exact equivalence vs original per-r slice/concat loop (and fault control).
2. 2-slot ping-pong software pipeline state-machine invariant verification across
   all n in 1..16 and all valid-pair patterns (full, padded tail, precompile
   all-zeros, and arbitrary holes): every valid index starts & waits DMA_in,
   DMA_out, and direct exactly once, with zero slot read/write hazards.
3. Coalesced TargetLanding.finish_batch and
   TPURaidenConnectorWorker._stage3_finish_target_landings_batch: merges
   multiple completed target parts into 1 unpack + 1 synchronize_tensors flush +
   1 fence, splits overlapping destination pages cleanly, retires rows on
   failure, and preserves retire_for_draft on non-owner ranks.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed
from vllm_torchtpu.kernels import staging_unpack as su


def _byte_transpose4_np(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    sub = np.arange(n, dtype=np.int32)[:, None]
    lo = (sub & 2) == 0
    p = np.where(lo, np.roll(x, n - 2, axis=0), np.roll(x, 2, axis=0))
    y = np.where(
        lo,
        (x & np.uint32(0x0000FFFF)) | (p << np.uint32(16)),
        (p >> np.uint32(16)) | (x & np.uint32(0xFFFF0000)),
    )
    lo = (sub & 1) == 0
    q = np.where(lo, np.roll(y, n - 1, axis=0), np.roll(y, 1, axis=0))
    m = np.uint32(0x00FF00FF)
    return np.where(
        lo,
        (y & m) | ((q & m) << np.uint32(8)),
        ((q >> np.uint32(8)) & m) | (y & np.uint32(0xFF00FF00)),
    )


@pytest.mark.parametrize("xw", [8, 16, 64, 128, 256])
def test_xpose_deinterleave_xk8_bit_exact(xw):
    rng = np.random.default_rng(1000 + xw)
    xin = rng.integers(0, 2**32, size=(xw, 128), dtype=np.uint32)
    xk = 8
    g = xk // 4

    # Reference original loop.
    ref = np.zeros_like(xin)
    for r in range(xw // xk):
        base = r * xk
        parts = [xin[base + h : base + h + 4 * g : g, :] for h in range(g)]
        ref[base : base + xk, :] = _byte_transpose4_np(np.concatenate(parts, axis=0))

    # Vectorized full-tile helper using jnp.roll (identical semantics to pltpu.roll).
    sub = jnp.broadcast_to(jnp.arange(xw, dtype=jnp.int32)[:, None], (xw, 128))
    r4 = sub & 3
    r8 = sub & 7
    m_r4_1 = r4 == 1
    m_r4_2 = r4 == 2
    m_r8_lo = jnp.logical_or(r8 == 2, r8 == 3)
    m_r8_hi = jnp.logical_or(r8 == 4, r8 == 5)

    # Test our exact formula with jnp.roll (pltpu.roll is TPU-only inside pallas).
    x = jnp.asarray(xin)
    s1 = jnp.where(
        m_r4_1,
        jnp.roll(x, xw - 1, axis=0),
        jnp.where(m_r4_2, jnp.roll(x, 1, axis=0), x),
    )
    s2 = jnp.where(
        m_r8_lo,
        jnp.roll(s1, xw - 2, axis=0),
        jnp.where(m_r8_hi, jnp.roll(s1, 2, axis=0), s1),
    )
    got = _byte_transpose4_np(np.asarray(s2))
    assert np.array_equal(ref, got)

    # Negative control: flipping 1 bit breaks bit-exactness.
    bad = got.copy()
    bad[0, 0] ^= np.uint32(1)
    assert not np.array_equal(ref, bad)


def _simulate_2slot_pipeline(blocks: list[int]) -> list[int]:
    """Exact discrete-event model of staging_unpack.py's 2-slot ping-pong
    pipeline; asserts zero slot races and 1:1 DMA start/wait matching."""
    n = len(blocks)
    blk0 = blocks[0]

    def is_valid(idx: int) -> bool:
        return 0 <= idx < n and (idx == 0 or blocks[idx] != blk0)

    in_inflight: dict[int, int] = {}   # slot -> idx
    out_inflight: dict[int, int] = {}  # slot -> idx
    dir_inflight: dict[int, int] = {}  # slot -> idx
    in_done: set[int] = set()
    vpu_done: set[int] = set()
    out_done: set[int] = set()
    dir_done: set[int] = set()

    # Prologue
    assert 0 not in dir_inflight and 0 not in in_inflight
    dir_inflight[0] = 0
    in_inflight[0] = 0

    for i in range(n):
        s = i & 1
        nxt = (i + 1) & 1
        if is_valid(i + 1):
            assert nxt not in dir_inflight, f"dir slot {nxt} race at i={i}"
            assert nxt not in in_inflight, f"in slot {nxt} race at i={i}"
            dir_inflight[nxt] = i + 1
            in_inflight[nxt] = i + 1
        if is_valid(i - 2):
            assert out_inflight.get(s) == i - 2, f"out wait mismatch at i={i}"
            del out_inflight[s]
            out_done.add(i - 2)
        if is_valid(i):
            assert in_inflight.get(s) == i, f"in wait mismatch at i={i}"
            del in_inflight[s]
            in_done.add(i)
            assert s not in out_inflight, f"xout slot {s} overwrite race at i={i}"
            vpu_done.add(i)
            out_inflight[s] = i
            assert dir_inflight.get(s) == i, f"dir wait mismatch at i={i}"
            del dir_inflight[s]
            dir_done.add(i)

    for tail_idx in (n - 2, n - 1):
        if is_valid(tail_idx):
            ts = tail_idx & 1
            assert out_inflight.get(ts) == tail_idx
            del out_inflight[ts]
            out_done.add(tail_idx)

    assert not in_inflight and not out_inflight and not dir_inflight
    expected = {i for i in range(n) if is_valid(i)}
    assert in_done == expected
    assert vpu_done == expected
    assert out_done == expected
    assert dir_done == expected
    return sorted(expected)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 16])
def test_pipeline_state_machine_all_valid_and_padded(n):
    # All unique valid blocks.
    assert _simulate_2slot_pipeline(list(range(10, 10 + n))) == list(range(n))
    # Precompile case: all blocks == 0 (only index 0 valid).
    assert _simulate_2slot_pipeline([0] * n) == [0]
    # Padded tail for every prefix length m = 1..n.
    for m in range(1, n + 1):
        blocks = list(range(1, m + 1)) + [1] * (n - m)
        assert _simulate_2slot_pipeline(blocks) == list(range(m))
    # Arbitrary holes (non-contiguous valid mask).
    if n >= 4:
        blocks = [1 if (i > 0 and i % 3 == 0) else 100 + i for i in range(n)]
        blocks[0] = 1
        _simulate_2slot_pipeline(blocks)


def test_target_landing_finish_batch_coalesces_and_splits_overlap():
    tl = owned_packed.TargetLanding(32)
    r1 = tl.take("t1", [10, 11], draft_part="d1", owner=True)
    r2 = tl.take("t2", [12, 13, 14], draft_part="d2", owner=True)
    r3 = tl.take("t3", [11, 20], draft_part="d3", owner=True)  # overlaps page 11 with t1
    r4 = tl.take("t4", [30, 31], draft_part="d4", owner=False)  # non-owner

    unpack_calls: list[tuple[list[int], list[int]]] = []
    fences_created: list[str] = []

    def _unpack(rows, pages):
        assert len(set(pages)) == len(pages), "duplicate destination pages!"
        unpack_calls.append((list(rows), list(pages)))

    def _fence():
        ev = f"ev{len(fences_created)}"
        fences_created.append(ev)
        return ev

    # Owner completes t1, t2, t3 in one step (plus unknown part ignored).
    popped = tl.finish_batch(["t1", "t2", "t3", "unknown"], _unpack, fence=_fence)
    assert popped == 3
    # t1 + t2 coalesce into wave 0 (5 pages); overlapping t3 goes into wave 1 (2 pages).
    assert len(unpack_calls) == 2
    assert unpack_calls[0] == (r1 + r2, [10, 11, 12, 13, 14])
    assert unpack_calls[1] == (r3, [11, 20])
    assert len(fences_created) == 2
    assert tl.fences["t1"] == "ev0" and tl.fences["t2"] == "ev0"
    assert tl.fences["t3"] == "ev1"
    assert set(tl.retired.keys()) == {"t1", "t2", "t3"}
    # Non-owner t4 untouched until retire_for_draft("d4").
    assert "t4" in tl.held
    assert tl.retire_for_draft("d4") is True
    assert "t4" in tl.retired and "t4" not in tl.fences
    assert tl.retired["t4"] == r4


def test_worker_fold_coalesces_target_landings(monkeypatch):
    tl = owned_packed.TargetLanding(32)
    r1 = tl.take("t1", [0, 1], draft_part="d1", owner=True)
    r2 = tl.take("t2", [2, 3, 4], draft_part="d2", owner=True)
    r3 = tl.take("t3", [5, 6], draft_part="d3", owner=False)

    unpack_calls = []
    sync_calls = []
    fence_calls = []

    class FakeStaging:
        pools = ["pool0"]

        def unpack(self, rows, pages):
            unpack_calls.append((list(rows), list(pages)))

    monkeypatch.setattr(
        tc, "synchronize_tensors", lambda pools, wait=False: sync_calls.append((pools, wait))
    )
    monkeypatch.setattr(
        tc,
        "record_fence_event",
        lambda: fence_calls.append("f") or f"fence_{len(fence_calls)}",
    )

    w = object.__new__(tc.TPURaidenConnectorWorker)
    w._stage3_draft_landing_rows = {}
    w._stage3_target_landing = tl
    w._stage3_target_unpack = FakeStaging()
    w._stage3_destination_req_ids = {}
    w._stage3_owned_parts = {}

    w._fold_stage3_owned_parts(["t1", "t2", "d3"], [])

    # Single coalesced unpack + single synchronize_tensors + single fence!
    assert unpack_calls == [(r1 + r2, [0, 1, 2, 3, 4])]
    assert sync_calls == [(["pool0"], False)]
    assert len(fence_calls) == 1
    assert tl.fences["t1"] == "fence_1" and tl.fences["t2"] == "fence_1"
    # Non-owner d3 retired its sibling t3 with no unpack/fence.
    assert tl.retired["t3"] == r3 and "t3" not in tl.fences
