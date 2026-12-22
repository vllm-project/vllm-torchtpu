# SPDX-License-Identifier: Apache-2.0
"""The DSv4.1 PD proxy's one admission gate (PROXY_P_RANK_WINDOW): a request
holds no D slot while its P rank is full, the drained P rank goes first, and a
cancelled waiter or admitted request frees what it held."""

import asyncio
import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

_PATH = Path(__file__).resolve().parents[2] / "scripts/dsv41_pd/toy_proxy_server.py"


def _router_cls():
    spec = importlib.util.spec_from_file_location("dsv41_toy_proxy_server", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._ContextDecodeRouter


def test_p_rank_window_admission():
    async def scenario():
        # 1 D rank x 2 slots, 2 P ranks, window 1.
        gate = _router_cls()(dp=1, slots=2, rank_tokens=10**9, p_ranks=2, p_window=1)
        assert await gate.admit(10, p_rank=0) == 0
        # P rank 0 is full: a second rank-0 request waits and takes no D slot ...
        busy = asyncio.ensure_future(gate.admit(10, p_rank=0))
        await asyncio.sleep(0)
        assert not busy.done() and gate.active == [1]
        # ... so a request for the drained P rank 1 gets the D slot at once.
        assert await gate.admit(10, p_rank=1) == 0
        assert gate.active == [2] and gate.p_inflight == [1, 1]

        # Rank 0's P answer admits its waiter once D has room again.
        gate.release_p(0)
        await asyncio.sleep(0)
        assert not busy.done()
        await gate.release(0, 10)
        await asyncio.sleep(0)
        assert busy.done() and gate.p_inflight == [1, 1]

        # D full, both P ranks have room: the waiter whose P rank has fewer in
        # flight goes first, even if it came later.
        gate.p_window = 4
        early = asyncio.ensure_future(gate.admit(10, p_rank=0))
        gate.release_p(1)
        late = asyncio.ensure_future(gate.admit(10, p_rank=1))
        await asyncio.sleep(0)
        await gate.release(0, 10)
        await asyncio.sleep(0)
        assert late.done() and not early.done() and gate.p_inflight == [1, 1]
        late = early

        # Cancelling a waiter or an admitted request frees all it held.
        late.cancel()
        with pytest.raises(asyncio.CancelledError):
            await late
        assert gate.waiting == 0 and gate.p_inflight == [1, 1]
        admitted = asyncio.ensure_future(gate.admit(10, p_rank=None))
        await gate.release(0, 10)
        admitted.cancel()
        with pytest.raises(asyncio.CancelledError):
            await admitted
        assert gate.active == [1]

    asyncio.run(scenario())


def test_d_late_takes_p_slot_only():
    async def scenario():
        # PROXY_D_LATE: P is admitted while D is full, and takes no D slot.
        gate = _router_cls()(dp=1, slots=1, rank_tokens=10**9, p_ranks=1, p_window=2)
        assert await gate.admit(10, p_rank=0) == 0
        assert await gate.admit(10, p_rank=0, d=False) == -1
        assert gate.active == [1] and gate.p_inflight == [2]
        # P answered: its D slot comes once D frees one, then its P slot goes.
        decode = asyncio.ensure_future(gate.reserve(10))
        await asyncio.sleep(0)
        assert not decode.done()
        await gate.release(0, 10)
        assert await decode == 0
        gate.release_p(0)
        assert gate.active == [1] and gate.p_inflight == [1]

    asyncio.run(scenario())
