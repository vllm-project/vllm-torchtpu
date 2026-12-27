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
"""A KV send / receive finish that arrives after its request was aborted and
freed skips the scheduler's request lookup (no assert in vLLM's scheduler)
but still reaches the connector, which releases its per-request state (the
Stage-3 send slot); known requests pass unchanged."""

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput

from vllm_torchtpu.core.prefill_spacing_scheduler import _PrefillSpacingMixin


class _Base:
    def _update_from_kv_xfer_finished(self, kv_connector_output):
        # vLLM's Scheduler body, which asserts every id is a live request.
        Scheduler._update_from_kv_xfer_finished(self, kv_connector_output)


class _Connector:
    """Holds per-request Stage-3 slots like TPUConnector's scheduler side and
    releases them on finished_sending."""

    def __init__(self, ids):
        self.slots = {r: 0 for r in ids}
        self.calls = 0

    def update_connector_output(self, out):
        self.calls += 1
        for r in out.finished_sending or ():
            self.slots.pop(r, None)


class _Sched(_PrefillSpacingMixin, _Base):
    def __init__(self, live, connector=None):
        self.connector = connector
        self.requests = {r: object() for r in live}
        self.freed = []

    def _free_blocks(self, request):
        self.freed.append(request)


def test_finish_after_abort_is_dropped():
    s = _Sched(["live"])
    out = KVConnectorOutput(finished_sending={"live", "aborted"}, finished_recving={"gone"})
    s._update_from_kv_xfer_finished(out)
    assert s.freed == [s.requests["live"]]
    assert s._dropped_kv_finishes == 2
    # the caller's output object is left untouched
    assert out.finished_sending == {"live", "aborted"}


def test_known_finishes_pass_unchanged():
    s = _Sched(["a", "b"])
    s._update_from_kv_xfer_finished(KVConnectorOutput(finished_sending={"a", "b"}))
    assert len(s.freed) == 2
    assert s._dropped_kv_finishes == 0


def test_connector_releases_state_of_aborted_request():
    conn = _Connector(["live", "aborted"])
    s = _Sched(["live"], conn)
    s._update_from_kv_xfer_finished(KVConnectorOutput(finished_sending={"live", "aborted"}))
    assert conn.slots == {}
    assert conn.calls == 1
    assert s.connector is conn
    assert s.freed == [s.requests["live"]]
