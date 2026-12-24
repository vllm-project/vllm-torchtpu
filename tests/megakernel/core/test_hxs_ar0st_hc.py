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
"""Unit tests for HC AR0S-T (`ar0s_ring_ok`, `Ar0sHook`)."""

from __future__ import annotations

from types import SimpleNamespace

from vllm_torchtpu.megakernel.core.modules.hc.block import (
    AR0S_EXTRA,
    Ar0sHook,
    ar0s_ring_ok,
)


def test_ar0st_hc_ring_gate_and_hook() -> None:
    ok, why = ar0s_ring_ok(True, SimpleNamespace(HIER=2, WAR=True))
    assert ok is True and "hier 2" in why
    assert ar0s_ring_ok(False, SimpleNamespace(HIER=2, WAR=True))[0] is False
    assert ar0s_ring_ok(True, SimpleNamespace(HIER=3, WAR=True))[0] is False
    assert ar0s_ring_ok(True, SimpleNamespace(HIER=2, WAR=False))[0] is False

    calls: list[tuple[int, str, bool, int]] = []
    ring = SimpleNamespace(
        ar0s_start=lambda slot, part, first, k: calls.append((slot, part, first, k))
    )
    hook = Ar0sHook(ring, 1, True)
    assert hook.used is False and AR0S_EXTRA == "_hxs_ar0s"
    hook.start("part", 0)
    assert hook.used is True
    assert calls == [(1, "part", True, 0)]
