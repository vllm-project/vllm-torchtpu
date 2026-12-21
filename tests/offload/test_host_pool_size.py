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


def test_read_host_memory_limit_override_avoids_double_deduction(tmp_path):
    """Under an unlimited cgroup, limit_override pairs with container anon+shmem
    rather than MemTotal-MemAvailable so host reserve is not deducted twice."""
    cg = tmp_path / "cgroup"
    proc = tmp_path / "proc"
    cg.mkdir()
    proc.mkdir()
    (cg / "memory.max").write_text("max\n")
    (cg / "memory.stat").write_text(
        f"anon {210 * hps.GIB}\nshmem {2 * hps.GIB}\nfile {30 * hps.GIB}\n"
    )
    mem_total_kb = 945 * 1024 * 1024
    mem_avail_kb = 668 * 1024 * 1024
    (proc / "meminfo").write_text(
        f"MemTotal: {mem_total_kb} kB\nMemAvailable: {mem_avail_kb} kB\n"
    )

    mem = hps.read_host_memory(
        cgroup_dir=str(cg),
        proc_dir=str(proc),
        limit_override=928 * hps.GIB,
    )
    assert mem is not None
    assert mem.limit == 928 * hps.GIB
    assert mem.limit_source == hps.LIMIT_BYTES_KEY
    assert mem.in_use == 212 * hps.GIB
    assert mem.in_use_source == "cgroup memory.stat anon+shmem"
    # min(928 - 212, 668) == 668 GiB (not 928 - 277 == 651 GiB).
    assert mem.available == 668 * hps.GIB

    # Multi-tenant safety: another tenant reduces MemAvailable below limit - in_use.
    (proc / "meminfo").write_text(
        f"MemTotal: {mem_total_kb} kB\nMemAvailable: {300 * 1024 * 1024} kB\n"
    )
    mem_tight = hps.read_host_memory(
        cgroup_dir=str(cg),
        proc_dir=str(proc),
        limit_override=928 * hps.GIB,
    )
    assert mem_tight is not None
    assert mem_tight.available == 300 * hps.GIB

    # Tight operator override still caps below MemAvailable.
    (proc / "meminfo").write_text(
        f"MemTotal: {mem_total_kb} kB\nMemAvailable: {730 * 1024 * 1024} kB\n"
    )
    mem_capped = hps.read_host_memory(
        cgroup_dir=str(cg),
        proc_dir=str(proc),
        limit_override=800 * hps.GIB,
    )
    assert mem_capped is not None
    assert mem_capped.available == (800 - 212) * hps.GIB


def test_read_host_memory_limit_override_falls_back_when_cgroup_unreadable(tmp_path):
    cg = tmp_path / "empty_cg"
    proc = tmp_path / "proc"
    cg.mkdir()
    proc.mkdir()
    (proc / "meminfo").write_text(
        f"MemTotal: {945 * 1024 * 1024} kB\nMemAvailable: {668 * 1024 * 1024} kB\n"
    )
    mem = hps.read_host_memory(
        cgroup_dir=str(cg),
        proc_dir=str(proc),
        limit_override=928 * hps.GIB,
    )
    assert mem is not None
    assert mem.limit == 928 * hps.GIB
    assert mem.in_use == (945 - 668) * hps.GIB
    assert mem.in_use_source == "MemTotal-MemAvailable"
    assert mem.available == (928 - (945 - 668)) * hps.GIB


def test_read_host_memory_limit_override_zero_cgroup_stat_uses_proc_rss(tmp_path):
    cg = tmp_path / "cg"
    proc = tmp_path / "proc"
    cg.mkdir()
    (proc / "self").mkdir(parents=True)
    (proc / "123").mkdir(parents=True)
    (cg / "memory.max").write_text("max\n")
    (cg / "memory.stat").write_text("anon 0\nshmem 0\n")
    (proc / "meminfo").write_text(
        f"MemTotal: {945 * 1024 * 1024} kB\nMemAvailable: {668 * 1024 * 1024} kB\n"
    )
    (proc / "self" / "cgroup").write_text("0::/kubepods/pod1\n")
    (proc / "123" / "cgroup").write_text("0::/kubepods/pod1\n")
    (proc / "123" / "status").write_text(
        f"RssAnon:\t{150 * 1024 * 1024} kB\nRssShmem:\t{5 * 1024 * 1024} kB\n"
    )
    mem = hps.read_host_memory(
        cgroup_dir=str(cg),
        proc_dir=str(proc),
        limit_override=928 * hps.GIB,
    )
    assert mem is not None
    assert mem.in_use == 155 * hps.GIB
    assert mem.in_use_source == "cgroup processes RssAnon+RssShmem"
    assert mem.available == 668 * hps.GIB
