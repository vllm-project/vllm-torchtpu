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
"""Formal verification proofs for `megakernel/core/collectives`.

Properties proved in this module:
  1. `test_allreduce_ring_all_topologies_symbolic_and_protocol`:
     Multi-rank symbolic execution of unmodified `AllReduceRing` across all 5
     topologies (`HIER=0/1/2/3`, `RSAG`, `WAR=False/True`, `R in {2, 4, 8}`,
     `layers in {1, 3}`), proving:
       - Exact sum equivalence: every rank computes `sum_{r=0..R-1} x_r` at
         every `(b, c)` element for all real inputs (Z3 UNSAT).
       - Zero remote-DMA races (RAW/WAR/WAW), zero shape mismatches, zero
         out-of-bounds peers, zero deadlocks, and zero leaked in-flight DMAs
         after `drain_sends()`.
  2. `test_allreduce_drain_sends_dynamic_slot_single_call`:
     Verifies that `drain_sends(n_calls=1)` skips unused slot 1 when traced
     with a dynamic `slot` (avoiding `wait_send` deadlock), alongside the
     `n_calls=None` negative control that detects the slot-1 deadlock.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import z3

from vllm_torchtpu.megakernel.core.collectives import ring as ring_mod
from vllm_torchtpu.megakernel.core.collectives.params import CommParams
from vllm_torchtpu.megakernel.core.collectives.ring import AllReduceRing


# ---------------------------------------------------------------------------
# Multi-rank symbolic ICI remote-DMA fabric for `AllReduceRing`
# ---------------------------------------------------------------------------
class _SymArray:
    def __init__(self, data: np.ndarray) -> None:
        self.data = np.asarray(data, dtype=object)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def astype(self, _dt: Any) -> _SymArray:
        return _SymArray(self.data.copy())

    def __getitem__(self, idx: Any) -> Any:
        out = self.data[idx]
        return _SymArray(out) if isinstance(out, np.ndarray) else out

    def __add__(self, other: Any) -> _SymArray:
        o = other.data if isinstance(other, _SymArray) else other
        return _SymArray(self.data + o)


class _TrackedRef:
    """Symbolic VMEM ref tracking per-element DMA send/recv pins for race checks."""

    def __init__(
        self, rank: int, name: str, shape: tuple[int, ...], fabric: _MultiRankFabric
    ) -> None:
        self.rank = rank
        self.name = name
        self.shape = shape
        self.fabric = fabric
        self.data = np.full(shape, z3.RealVal(0), dtype=object)
        self.send_pin = np.zeros(shape, dtype=int)
        self.recv_pin = np.zeros(shape, dtype=int)

    @property
    def at(self) -> _TrackedRefAt:
        return _TrackedRefAt(self, ())

    def _norm(self, idx: Any) -> tuple[Any, ...]:
        if idx is Ellipsis:
            return ()
        return idx if isinstance(idx, tuple) else (idx,)

    def __getitem__(self, idx: Any) -> _SymArray:
        nidx = self._norm(idx)
        pin = self.recv_pin[nidx] if nidx else self.recv_pin
        if np.any(pin > 0):
            self.fabric.errors.append(
                f"RAW race rank {self.rank} reading {self.name}{nidx}"
            )
        return _SymArray((self.data[nidx] if nidx else self.data).copy())

    def __setitem__(self, idx: Any, val: Any) -> None:
        nidx = self._norm(idx)
        spin = self.send_pin[nidx] if nidx else self.send_pin
        rpin = self.recv_pin[nidx] if nidx else self.recv_pin
        if np.any(spin > 0):
            self.fabric.errors.append(
                f"WAR race rank {self.rank} writing {self.name}{nidx}"
            )
        if np.any(rpin > 0):
            self.fabric.errors.append(
                f"WAW race rank {self.rank} writing {self.name}{nidx}"
            )
        v = val.data if isinstance(val, _SymArray) else np.asarray(val, dtype=object)
        if nidx:
            self.data[nidx] = v
        else:
            self.data[...] = v


class _TrackedRefAt:
    def __init__(self, ref: _TrackedRef, prefix: tuple[Any, ...]) -> None:
        self.ref = ref
        self.prefix = prefix

    def __getitem__(self, idx: Any) -> _TrackedRefView:
        t = idx if isinstance(idx, tuple) else (idx,)
        return _TrackedRefView(self.ref, self.prefix + t)


class _TrackedRefView:
    def __init__(self, ref: _TrackedRef, prefix: tuple[Any, ...]) -> None:
        self.ref = ref
        self.prefix = prefix

    @property
    def at(self) -> _TrackedRefAt:
        return _TrackedRefAt(self.ref, self.prefix)


class _SemRef:
    def __init__(self, rank: int, name: str) -> None:
        self.rank = rank
        self.name = name

    @property
    def at(self) -> _SemRefAt:
        return _SemRefAt(self, ())


class _SemRefAt:
    def __init__(self, sem: _SemRef, prefix: tuple[Any, ...]) -> None:
        self.sem = sem
        self.prefix = prefix

    def __getitem__(self, idx: Any) -> tuple[int, str, tuple[Any, ...]]:
        t = idx if isinstance(idx, tuple) else (idx,)
        return (self.sem.rank, self.sem.name, self.prefix + t)


class _MultiRankFabric:
    def __init__(self, R: int) -> None:
        self.R = R
        self.errors: list[str] = []
        self.scrs: list[dict[str, Any]] = []
        self.send_inflight: dict[
            tuple[Any, ...], list[tuple[_TrackedRef, tuple[Any, ...]]]
        ] = {}
        self.recv_inflight: dict[
            tuple[Any, ...], list[tuple[_TrackedRef, tuple[Any, ...], np.ndarray]]
        ] = {}

    def make_remote_copy(
        self, *, src_ref, dst_ref, send_sem, recv_sem, device_id, device_id_type
    ) -> Any:
        del device_id_type
        dst_rank = int(device_id[0])
        src_rank = src_ref.ref.rank
        if not (0 <= dst_rank < self.R):
            self.errors.append(f"OOB remote device_id={dst_rank}")
        remote_dst: _TrackedRef = self.scrs[dst_rank][dst_ref.ref.name]
        remote_rkey = (dst_rank, recv_sem[1], recv_sem[2])
        local_rkey = (src_rank, recv_sem[1], recv_sem[2])
        local_skey = (src_rank, send_sem[1], send_sem[2])
        fabric = self

        class _Desc:
            def start(self) -> None:
                s_idx = src_ref.prefix
                src_ref.ref.send_pin[s_idx] += 1
                payload = src_ref.ref.data[s_idx].copy()
                fabric.send_inflight.setdefault(local_skey, []).append(
                    (src_ref.ref, s_idx)
                )
                d_idx = dst_ref.prefix
                if remote_dst.data[d_idx].shape != payload.shape:
                    fabric.errors.append(
                        f"shape mismatch {src_rank}->{dst_rank}: "
                        f"{payload.shape} vs {remote_dst.data[d_idx].shape}"
                    )
                if np.any(remote_dst.recv_pin[d_idx] > 0):
                    fabric.errors.append(
                        f"remote WAW race {src_rank}->{dst_rank} on {remote_dst.name}"
                    )
                remote_dst.recv_pin[d_idx] += 1
                fabric.recv_inflight.setdefault(remote_rkey, []).append(
                    (remote_dst, d_idx, payload)
                )

            def wait_recv(self) -> None:
                q = fabric.recv_inflight.get(local_rkey, [])
                if not q:
                    fabric.errors.append(
                        f"deadlock rank {src_rank}: wait_recv({local_rkey})"
                    )
                    return
                r_ref, d_idx, payload = q.pop(0)
                r_ref.data[d_idx] = payload
                r_ref.recv_pin[d_idx] -= 1

            def wait_send(self) -> None:
                q = fabric.send_inflight.get(local_skey, [])
                if not q:
                    fabric.errors.append(
                        f"deadlock rank {src_rank}: wait_send({local_skey})"
                    )
                    return
                s_ref, s_idx = q.pop(0)
                s_ref.send_pin[s_idx] -= 1

        return _Desc()


class _SymJnp:
    @staticmethod
    def logical_not(x: Any) -> bool:
        return not bool(x)

    @staticmethod
    def zeros(shape: tuple[int, ...], _dt: Any = None) -> _SymArray:
        return _SymArray(np.full(shape, z3.RealVal(0), dtype=object))

    @staticmethod
    def sum(x: _SymArray, axis: int = 0) -> _SymArray:
        assert axis == 0
        acc = x.data[0]
        for i in range(1, x.data.shape[0]):
            acc = acc + x.data[i]
        return _SymArray(acc)

    @staticmethod
    def concatenate(xs: list[_SymArray], axis: int = -1) -> _SymArray:
        return _SymArray(np.concatenate([x.data for x in xs], axis=axis))


def _tiny_cp(R: int, HIER: int, RSAG: bool, WAR: bool) -> CommParams:
    B, MR = 2, 2
    HPC = 1 if WAR else 2
    PC = max(R, 2)
    H = PC * HPC
    PR = B * HPC
    AR_R = MR if WAR else PR
    AR_C = H if WAR else PC
    N_HIER3 = max(1, R.bit_length() - 1)
    AR_ROUNDS = (
        tuple(range(N_HIER3))
        if HIER == 3
        else ((0, 1, 2) if HIER == 2 else ((0, 1) if (RSAG or HIER == 1) else (0,)))
    )
    AR_PEERS = 1 if HIER == 3 else (3 if HIER in (1, 2) else max(R - 1, 1))
    return CommParams(
        R=R,
        B=B,
        MR=MR,
        H=H,
        PR=PR,
        PC=PC,
        HPC=HPC,
        HIER=HIER,
        RSAG=RSAG,
        WAR=WAR,
        AR_R=AR_R,
        AR_C=AR_C,
        CW=AR_C // R,
        HC2=AR_C // 2,
        AR_ROUNDS=AR_ROUNDS,
        AR_PEERS=AR_PEERS,
        N_HIER3=N_HIER3,
    )


def _alloc_rank_scratch(
    rank: int, cp: CommParams, fabric: _MultiRankFabric
) -> dict[str, Any]:
    R, HIER, RSAG, AR_R, AR_C = cp.R, cp.HIER, cp.RSAG, cp.AR_R, cp.AR_C
    CW, HC2, N_HIER3 = cp.CW, cp.HC2, cp.N_HIER3
    send_sh = (
        (N_HIER3, 2, AR_R, AR_C)
        if HIER == 3
        else (2, 2, AR_R, HC2)
        if HIER == 2
        else (2, R, AR_R, CW)
        if RSAG
        else (2, AR_R, AR_C)
    )
    recv_sh = (
        (N_HIER3, 2, 2, AR_R, AR_C)
        if HIER == 3
        else (2, 2, AR_R, HC2)
        if HIER == 2
        else (2, 2, AR_R, AR_C)
        if HIER == 1
        else (2, R, AR_R, CW)
        if RSAG
        else (2, R, AR_R, AR_C)
    )
    scr: dict[str, Any] = {
        "send": _TrackedRef(rank, "send", send_sh, fabric),
        "recv": _TrackedRef(rank, "recv", recv_sh, fabric),
        "res": _TrackedRef(rank, "res", (cp.B, cp.H), fabric),
        "ar_ssem": _SemRef(rank, "ar_ssem"),
        "ar_rsem": _SemRef(rank, "ar_rsem"),
    }
    if RSAG:
        scr["ag_send"] = _TrackedRef(rank, "ag_send", (2, AR_R, CW), fabric)
        scr["ag_recv"] = _TrackedRef(rank, "ag_recv", (2, R, AR_R, CW), fabric)
    elif HIER == 1:
        scr["ag_send"] = _TrackedRef(rank, "ag_send", (2, AR_R, AR_C), fabric)
        scr["ag_recv"] = _TrackedRef(rank, "ag_recv", (2, 4, AR_R, AR_C), fabric)
    elif HIER == 2:
        scr["ag_send"] = _TrackedRef(rank, "ag_send", (2, AR_R, HC2), fabric)
        scr["ag_recv"] = _TrackedRef(rank, "ag_recv", (2, 4, AR_R, HC2), fabric)
        scr["s2_send"] = _TrackedRef(rank, "s2_send", (2, AR_R, HC2), fabric)
        scr["s2_recv"] = _TrackedRef(rank, "s2_recv", (2, 2, AR_R, HC2), fabric)
    return scr


@pytest.mark.parametrize(
    ("R", "HIER", "RSAG", "WAR", "layers"),
    [
        (2, 0, False, True, 3),
        (2, 0, False, False, 3),
        (4, 0, False, True, 3),
        (8, 0, False, True, 3),
        (4, 0, True, True, 3),
        (4, 0, True, False, 3),
        (8, 0, True, True, 3),
        (8, 1, False, True, 3),
        (8, 1, False, False, 3),
        (8, 2, False, True, 3),
        (8, 2, False, False, 3),
        (4, 3, False, True, 3),
        (8, 3, False, True, 3),
        (8, 3, False, False, 3),
        (8, 2, False, True, 1),
        (8, 3, False, True, 1),
    ],
)
def test_allreduce_ring_all_topologies_symbolic_and_protocol(
    monkeypatch: pytest.MonkeyPatch,
    R: int,
    HIER: int,
    RSAG: bool,
    WAR: bool,
    layers: int,
) -> None:
    """Prove `AllReduceRing` sum-equivalence and zero DMA race/deadlock across modes.

    Proves (by symbolically executing unmodified `AllReduceRing.allreduce`,
    `add_residual`, and `drain_sends` across `R` ranks on a tracked ICI fabric):
      1. Functional equivalence (Z3 UNSAT): on every layer `0..layers-1` and
         every rank `r in 0..R-1`, `res[b, c] == sum_{k=0..R-1} x_k[b, c]` for
         all real inputs (including `WAR=False` row-folding / unfolding).
      2. Remote-DMA protocol safety: zero RAW/WAR/WAW races on send/recv
         double-buffer slots, zero OOB peer ids, zero shape mismatches, zero
         deadlocks, and zero leaked in-flight sends/recvs after `drain_sends()`.
    """
    cp = _tiny_cp(R, HIER, RSAG, WAR)
    fabric = _MultiRankFabric(R)
    scrs = [_alloc_rank_scratch(r, cp, fabric) for r in range(R)]
    fabric.scrs = scrs

    barrier = threading.Barrier(R)
    z3_lock = threading.Lock()

    def synced_ar_round(self: AllReduceRing, slot: Any, rnd_i: int) -> None:
        descs = self.ar_copies(slot, rnd_i)
        for d in descs:
            d.start()
        z3_lock.release()
        barrier.wait()
        z3_lock.acquire()
        for d in descs:
            d.wait_recv()
        z3_lock.release()
        barrier.wait()
        z3_lock.acquire()

    monkeypatch.setattr(ring_mod, "jnp", _SymJnp)
    monkeypatch.setattr(
        ring_mod, "lax", SimpleNamespace(rem=lambda a, b: int(a) % int(b))
    )
    monkeypatch.setattr(
        ring_mod,
        "pl",
        SimpleNamespace(
            DeviceIdType=SimpleNamespace(MESH="MESH"),
            when=lambda cond: (lambda fn: fn() if bool(cond) else None),
        ),
    )
    monkeypatch.setattr(
        ring_mod,
        "pltpu",
        SimpleNamespace(make_async_remote_copy=fabric.make_remote_copy),
    )
    monkeypatch.setattr(ring_mod, "round_bf16", lambda x: x)
    monkeypatch.setattr(AllReduceRing, "ar_round", synced_ar_round)

    rings = [AllReduceRing(cp, scrs[r], me=r) for r in range(R)]
    for lyr in range(layers):
        slot, first = lyr % 2, lyr < 2
        xs = []
        for r in range(R):
            arr = np.empty((cp.B, cp.H), dtype=object)
            for b in range(cp.B):
                for c in range(cp.H):
                    arr[b, c] = z3.Real(f"x_L{lyr}_r{r}_{b}_{c}")
            xs.append(_SymArray(arr))
            scrs[r]["res"].data[...] = z3.RealVal(0)
        outs: list[_SymArray | None] = [None] * R
        errs: list[Exception] = []

        def worker(
            r: int,
            *,
            _slot: int = slot,
            _xs: list[_SymArray] = xs,
            _first: bool = first,
            _outs: list[_SymArray | None] = outs,
            _errs: list[Exception] = errs,
        ) -> None:
            z3_lock.acquire()
            try:
                tot = rings[r].allreduce(_slot, _xs[r], _first)
                rings[r].add_residual(tot)
                _outs[r] = scrs[r]["res"][...]
            except Exception as exc:
                _errs.append(exc)
            finally:
                if z3_lock.locked():
                    z3_lock.release()

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(R)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errs, errs[0]

        s = z3.Solver()
        diffs = []
        for b in range(cp.B):
            for c in range(cp.H):
                exp = z3.Sum([xs[r].data[b, c] for r in range(R)])
                for r in range(R):
                    out_r = outs[r]
                    assert out_r is not None
                    diffs.append(out_r.data[b, c] != exp)
        s.add(z3.Or(*diffs))
        assert s.check() == z3.unsat

    for r in range(R):
        rings[r].drain_sends()
    assert not fabric.errors
    assert all(not q for q in fabric.send_inflight.values())
    assert all(not q for q in fabric.recv_inflight.values())


@pytest.mark.parametrize(
    ("n_calls", "expect_deadlock"),
    [(1, False), (None, True)],
    ids=["with_n_calls_safe", "without_n_calls_deadlocks"],
)
def test_allreduce_drain_sends_dynamic_slot_single_call(
    monkeypatch: pytest.MonkeyPatch, n_calls: int | None, expect_deadlock: bool
) -> None:
    """Prove `drain_sends(n_calls=1)` prevents slot-1 deadlock for dynamic slots.

    Proves:
      When `allreduce` is called with a non-`int` (traced/dynamic) slot that
      executes once at runtime (`slot = 0`), `_used_slots` contains `(0, 1)`.
      Passing `n_calls=1` guards each slot with `pl.when(slot < n_calls)`,
      draining slot 0 cleanly with zero fabric errors and zero leaked sends;
      omitting `n_calls` (`None`) triggers the expected `wait_send` deadlock on
      unused slot 1 (negative control).
    """
    cp = _tiny_cp(R=2, HIER=0, RSAG=False, WAR=True)
    fabric = _MultiRankFabric(2)
    scrs = [_alloc_rank_scratch(r, cp, fabric) for r in range(2)]
    fabric.scrs = scrs
    barrier = threading.Barrier(2)
    z3_lock = threading.Lock()

    def synced_ar_round(self: AllReduceRing, slot: Any, rnd_i: int) -> None:
        descs = self.ar_copies(slot, rnd_i)
        for d in descs:
            d.start()
        z3_lock.release()
        barrier.wait()
        z3_lock.acquire()
        for d in descs:
            d.wait_recv()
        z3_lock.release()
        barrier.wait()
        z3_lock.acquire()

    class _DynSlot:
        def __index__(self) -> int:
            return 0

        def __int__(self) -> int:
            return 0

        def __hash__(self) -> int:
            return hash(0)

        def __eq__(self, other: object) -> bool:
            return other == 0 or isinstance(other, _DynSlot)

    monkeypatch.setattr(ring_mod, "jnp", _SymJnp)
    monkeypatch.setattr(
        ring_mod, "lax", SimpleNamespace(rem=lambda a, b: int(a) % int(b))
    )
    monkeypatch.setattr(
        ring_mod,
        "pl",
        SimpleNamespace(
            DeviceIdType=SimpleNamespace(MESH="MESH"),
            when=lambda cond: (lambda fn: fn() if bool(cond) else None),
        ),
    )
    monkeypatch.setattr(
        ring_mod,
        "pltpu",
        SimpleNamespace(make_async_remote_copy=fabric.make_remote_copy),
    )
    monkeypatch.setattr(ring_mod, "round_bf16", lambda x: x)
    monkeypatch.setattr(AllReduceRing, "ar_round", synced_ar_round)

    rings = [AllReduceRing(cp, scrs[r], me=r) for r in range(2)]
    xs = [
        _SymArray(np.full((cp.B, cp.H), z3.RealVal(r + 1), dtype=object))
        for r in range(2)
    ]

    def worker(r: int) -> None:
        with z3_lock:
            rings[r].allreduce(_DynSlot(), xs[r], first=True)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for r in range(2):
        rings[r].drain_sends(n_calls=n_calls)

    if expect_deadlock:
        assert any("wait_send" in e for e in fabric.errors)
    else:
        assert not fabric.errors
        assert all(not q for q in fabric.send_inflight.values())
