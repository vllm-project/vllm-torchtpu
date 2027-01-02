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
"""The decode admission throttle (_decode_inflight_reserved_blocks): option
``tpu_scheduler.decode_inflight_throttle``, on a KV consumer with DCP > 1."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler

# ---------------- decode admission throttle ----------------


def _pas(on=True, inflight=0, running=0, prefills=0):
    """``inflight`` parked async KV loads (vLLM 0.34 keeps their reservations
    in ``_parked_reservations``) and ``prefills`` prefills still in flight."""
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    s._decode_throttle_switch = on
    s._parked_reservations = {object(): 4 for _ in range(inflight)}
    s._inflight_prefills = {object() for _ in range(prefills)}
    s.running = [object()] * running
    return s


@pytest.fixture
def base7():
    with patch.object(Scheduler, "_inflight_prefill_reserved_blocks", return_value=7):
        yield


def test_throttle_off_is_the_stock_reservation(base7):
    for inflight in (0, 16, 40):
        s = _pas(on=False, inflight=inflight, running=16)
        s._kv_prefetch_in_waiting = False
        assert s._decode_inflight_reserved_blocks() == 7
        assert s._inflight_prefill_reserved_blocks() == 7


def test_throttle_on_dcp4_defaults(base7):
    assert _pas(inflight=16, running=0)._decode_inflight_reserved_blocks() == 1 << 30
    assert _pas(inflight=15, running=0)._decode_inflight_reserved_blocks() == 128
    assert _pas(inflight=2, running=14)._decode_inflight_reserved_blocks() == 128
    assert _pas(inflight=10, running=8)._decode_inflight_reserved_blocks() == 144
    assert _pas(on=False, inflight=16)._decode_inflight_reserved_blocks() == 7


def test_parked_loads_and_prefills_in_flight_both_count(base7):
    """vLLM 0.34 parks async KV loads in ``_parked_reservations``, apart from
    the prefills in flight in ``_inflight_prefills``; the throttle counts
    both, as vLLM 0.33's single set did."""
    assert _pas(prefills=16)._decode_inflight_reserved_blocks() == 1 << 30
    assert _pas(inflight=10, prefills=6)._decode_inflight_reserved_blocks() == 1 << 30
    s = _pas(inflight=10, prefills=5, running=4)
    assert s._decode_inflight_reserved_blocks() == 8 * (10 + 5 + 4)


# vLLM's own reservation below the 128-block minimum, and above it.
@pytest.mark.parametrize("base", [7, 200])
def test_only_the_in_flight_cap_refuses_a_load(base):
    """Over 0 to 112 running and 0 to 40 in-flight requests, the throttle
    refuses a load exactly when 16 are in flight, and otherwise reserves the
    largest of vLLM's own reservation, 128 blocks and 8 blocks per running or
    in-flight request."""
    with patch.object(
        Scheduler, "_inflight_prefill_reserved_blocks", return_value=base
    ):
        for running in range(113):
            for inflight in range(41):
                s = _pas(inflight=inflight, running=running)
                want = (
                    1 << 30
                    if inflight >= 16
                    else max(base, 128, 8 * (running + inflight))
                )
                got = s._decode_inflight_reserved_blocks()
                assert got == want, (running, inflight)


def test_throttle_reaches_the_vllm_hook(base7):
    # vLLM calls _inflight_prefill_reserved_blocks() for every async KV load;
    # the throttle must act through it, not only through the helper.
    s = _pas(inflight=16, running=0)
    s._kv_prefetch_in_waiting = False
    assert s._inflight_prefill_reserved_blocks() == 1 << 30
    s = _pas(inflight=2, running=3)
    s._kv_prefetch_in_waiting = False
    assert s._inflight_prefill_reserved_blocks() == 128


def test_prefetch_at_the_cap_adds_its_reserve_to_the_throttle(base7):
    """KV prefetch at the cap with the throttle on, as the p08 decode legs
    run: a prefetched load reserves the throttle's blocks plus the prefetch
    reserve, and is refused while 16 loads or prefills are in flight, even
    with fewer than 8 requests held."""

    def at_cap(held, prefilling, running):
        s = _pas(running=running)
        s._parked_reservations = {
            MagicMock(status=RequestStatus.WAITING_FOR_REMOTE_KVS): 4
            for _ in range(held)
        }
        s._inflight_prefills = {
            MagicMock(status=RequestStatus.RUNNING) for _ in range(prefilling)
        }
        s.num_waiting_for_streaming_input = 0
        s._kv_prefetch_in_waiting = True
        s._kv_prefetch_cap = running
        s._kv_prefetch_n = 8
        s._kv_prefetch_reserve = 512
        s._kv_prefetch_full_refusals = 0
        return s

    assert at_cap(2, 0, 3)._inflight_prefill_reserved_blocks() == 128 + 512
    s = at_cap(6, 10, 3)
    assert s._inflight_prefill_reserved_blocks() >= 1 << 30
    assert s._kv_prefetch_full_refusals == 0


def _built(monkeypatch, options, kv_role="kv_consumer", dcp=4):
    """Runs PrefixAwareScheduler.__init__ over a stub base __init__."""

    def fake_init(self, *args, **kwargs):
        self.vllm_config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_role=kv_role,
                is_kv_consumer=kv_role == "kv_consumer",
                is_kv_producer=kv_role == "kv_producer",
            ),
            additional_config={"tpu_scheduler": options},
        )
        self.connector = object()
        self.kv_cache_manager = MagicMock()
        self.dcp_world_size = dcp
        self.cache_aware_window = 0

    monkeypatch.setattr(AsyncScheduler, "__init__", fake_init)
    monkeypatch.setattr(PrefixAwareScheduler, "_enable_memo_xstep", lambda self: None)
    return PrefixAwareScheduler()


def test_the_throttle_is_the_option(monkeypatch):
    assert _built(monkeypatch, {})._decode_throttle_switch is False
    s = _built(monkeypatch, {"decode_inflight_throttle": True})
    assert s._decode_throttle_switch is True


@pytest.mark.parametrize("kv_role, dcp", [("kv_consumer", 1), ("kv_producer", 4)])
def test_the_throttle_is_refused_off_a_dcp_consumer(monkeypatch, kv_role, dcp):
    with pytest.raises(ValueError, match="decode_inflight_throttle"):
        _built(monkeypatch, {"decode_inflight_throttle": True}, kv_role, dcp)
