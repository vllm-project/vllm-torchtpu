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
"""Smoke tests for pp_last_async_drafter fallback hooks in Qwen38Runner."""

from types import SimpleNamespace

from vllm_torchtpu.models.qwen4_exp.experimental.runner import runner as qr


def test_pp_last_async_drafter_fallback_is_safe_noop():
    assert qr.pp_last_async_drafter.enabled() is False
    assert qr.pp_last_async_drafter.take_roots(SimpleNamespace()) == []
    assert qr.pp_last_async_drafter.fence(None, [], []) is None
