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
"""Tests for GCE TPU metadata probing and caching."""

from types import SimpleNamespace
from unittest.mock import Mock

import requests

from vllm_torchtpu import tpu_info


def test_get_tpu_metadata_passes_timeout_and_caches_per_key(monkeypatch):
    calls: list[tuple[str, dict]] = []
    err = Mock()
    monkeypatch.setattr(tpu_info, "logger", SimpleNamespace(error=err))

    class _Resp:
        status_code = 200
        text = "v8t-16"

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return _Resp()

    tpu_info.get_tpu_metadata.cache_clear()
    try:
        monkeypatch.setattr(tpu_info.requests, "get", fake_get)
        assert tpu_info.get_tpu_metadata(key="accelerator-type") == "v8t-16"
        assert tpu_info.get_tpu_metadata(key="accelerator-type") == "v8t-16"
        assert len(calls) == 1
        assert calls[0][1]["timeout"] == 2.0

        assert tpu_info.get_tpu_metadata(key="instance-id") == "v8t-16"
        assert len(calls) == 2

        tpu_info.get_tpu_metadata.cache_clear()

        def timeout_get(url, **kwargs):
            calls.append((url, kwargs))
            raise requests.Timeout("timed out")

        monkeypatch.setattr(tpu_info.requests, "get", timeout_get)
        assert tpu_info.get_tpu_metadata(key="accelerator-type") is None
        assert tpu_info.get_tpu_metadata(key="accelerator-type") is None
        assert len(calls) == 3
        err.assert_called_once()
    finally:
        tpu_info.get_tpu_metadata.cache_clear()
