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
"""Unit tests for Raiden host KV pool memory sizing (`offload.host_pool_size`)."""

from __future__ import annotations

import pytest

from vllm_torchtpu.offload import host_pool_size as hps


def test_parse_pool_size_config_auto_and_fixed():
    cfg = hps.parse_pool_size_config(
        {
            "cpu_bytes_to_use": "auto",
            "host_pool_headroom_gib": 24,
            "host_pool_max_bytes": 500 * hps.GIB,
            "host_memory_limit_bytes": 900 * hps.GIB,
            "host_pool_fit_check": "warn",
        }
    )
    assert cfg.auto is True
    assert cfg.fixed_bytes is None
    assert cfg.headroom_bytes == 24 * hps.GIB
    assert cfg.max_bytes == 500 * hps.GIB
    assert cfg.limit_bytes == 900 * hps.GIB
    assert cfg.fit_check == "warn"

    fixed = hps.parse_pool_size_config({"cpu_bytes_to_use": 128 * hps.GIB})
    assert fixed.auto is False
    assert fixed.fixed_bytes == 128 * hps.GIB
    assert fixed.headroom_bytes == int(hps.DEFAULT_HEADROOM_GIB * hps.GIB)


def test_parse_pool_size_config_rejects_bad_values():
    with pytest.raises(ValueError, match="cpu_bytes_to_use"):
        hps.parse_pool_size_config({})
    with pytest.raises(ValueError, match='integer or "auto"'):
        hps.parse_pool_size_config({"cpu_bytes_to_use": "not_a_number"})
    with pytest.raises(ValueError, match="host_pool_fit_check"):
        hps.parse_pool_size_config(
            {"cpu_bytes_to_use": "auto", "host_pool_fit_check": "bogus"}
        )
    with pytest.raises(ValueError, match="host_pool_headroom_gib"):
        hps.parse_pool_size_config(
            {"cpu_bytes_to_use": "auto", "host_pool_headroom_gib": -1}
        )


def test_auto_pool_bytes_headroom_cap_and_multi_engine():
    mem = hps.HostMemory(
        limit=900 * hps.GIB,
        limit_source="cgroup",
        in_use=200 * hps.GIB,
        in_use_source="cgroup",
        host_available=650 * hps.GIB,
    )
    # available = min(700, 650) = 650 GiB; budget = 650 - 20 = 630 GiB
    sized = hps.auto_pool_bytes(
        mem, headroom_bytes=20 * hps.GIB, max_bytes=None, engines_on_host=1
    )
    assert sized.budget_bytes == 630 * hps.GIB
    assert sized.pool_bytes == 630 * hps.GIB
    assert sized.capped is False

    capped = hps.auto_pool_bytes(
        mem, headroom_bytes=20 * hps.GIB, max_bytes=500 * hps.GIB, engines_on_host=1
    )
    assert capped.pool_bytes == 500 * hps.GIB
    assert capped.capped is True

    split = hps.auto_pool_bytes(
        mem, headroom_bytes=20 * hps.GIB, max_bytes=None, engines_on_host=2
    )
    assert split.pool_bytes == 315 * hps.GIB


def test_pool_size_publish_and_read_roundtrip(tmp_path):
    path = str(tmp_path / "pool.json")
    hps.write_pool_file(
        path,
        {"host_blocks": 4096, "pool_bytes": 256 * hps.GIB, "world_size": 8},
    )
    got = hps.read_pool_file(path, not_before=0.0, world_size=8)
    assert got is not None
    assert got["host_blocks"] == 4096
    with pytest.raises(ValueError, match="world size"):
        hps.read_pool_file(path, not_before=0.0, world_size=4)
