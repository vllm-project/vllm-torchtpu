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
"""Host pool sizing: cpu_bytes_to_use "auto" and host_pool_fit_check."""

import os
import tempfile
import time
import unittest
from unittest.mock import patch

import pytest
from test_raiden_store_offload import _build_spec

from vllm_torchtpu.offload import host_pool_size as hps

GIB = 1 << 30


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


class _Host:
    """A fake /sys/fs/cgroup and /proc under one temp directory."""

    def __init__(self, test: unittest.TestCase):
        tmp = tempfile.TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.cgroup = os.path.join(self.root, "cgroup")
        self.proc = os.path.join(self.root, "proc")
        os.makedirs(self.cgroup)
        os.makedirs(self.proc)

    def meminfo(self, total_gib, available_gib=None):
        lines = [f"MemTotal: {int(total_gib * GIB) // 1024} kB"]
        if available_gib is not None:
            lines.append(f"MemAvailable: {int(available_gib * GIB) // 1024} kB")
        _write(os.path.join(self.proc, "meminfo"), "\n".join(lines) + "\n")

    def cg(self, name, text):
        _write(os.path.join(self.cgroup, name), text)

    def process(self, pid, cgroup, anon_gib, shmem_gib=0.0):
        _write(os.path.join(self.proc, str(pid), "cgroup"), cgroup)
        _write(
            os.path.join(self.proc, str(pid), "status"),
            f"Name:\tx\nRssAnon:\t{int(anon_gib * GIB) // 1024} kB\n"
            f"RssFile:\t999999 kB\nRssShmem:\t{int(shmem_gib * GIB) // 1024} kB\n",
        )

    def read(self, **kwargs):
        return hps.read_host_memory(
            cgroup_dir=self.cgroup, proc_dir=self.proc, **kwargs
        )


class TestReadHostMemory(unittest.TestCase):
    def test_cgroup_v2_counts_anon_and_shmem_not_page_cache(self):
        host = _Host(self)
        host.meminfo(944, available_gib=700)
        host.cg("memory.max", str(938 * GIB))
        host.cg(
            "memory.stat", f"anon {200 * GIB}\nfile {240 * GIB}\nshmem {10 * GIB}\n"
        )
        host.cg("memory.current", str(450 * GIB))
        mem = host.read()
        self.assertEqual(mem.limit, 938 * GIB)
        self.assertEqual(mem.in_use, 210 * GIB)
        self.assertEqual(mem.in_use_source, "cgroup memory.stat anon+shmem")
        self.assertEqual(mem.available, 700 * GIB)  # host MemAvailable binds

    def test_cgroup_v2_without_stat_uses_memory_current(self):
        # exos: no memory.stat.
        host = _Host(self)
        host.meminfo(905, available_gib=800)
        host.cg("memory.max", str(600 * GIB))
        host.cg("memory.current", str(250 * GIB))
        mem = host.read()
        self.assertEqual((mem.limit, mem.in_use), (600 * GIB, 250 * GIB))
        self.assertEqual(mem.in_use_source, "cgroup memory.current")
        self.assertEqual(mem.available, 350 * GIB)

    def test_unreadable_cgroup_falls_back_to_meminfo(self):
        # Cloud: memory.max unreadable.
        host = _Host(self)
        host.meminfo(944, available_gib=690)
        mem = host.read()
        self.assertEqual(mem.limit_source, "MemTotal")
        self.assertEqual(mem.in_use, 254 * GIB)
        self.assertEqual(mem.in_use_source, "MemTotal-MemAvailable")
        self.assertEqual(mem.available, 690 * GIB)

    def test_unlimited_and_oversized_limits_count_as_none(self):
        host = _Host(self)
        host.meminfo(100, available_gib=60)
        host.cg("memory.max", "max\n")
        self.assertEqual(host.read().limit_source, "MemTotal")
        host.cg("memory.max", str(200 * GIB))
        host.cg("memory.current", str(GIB))
        self.assertEqual(host.read().limit_source, "MemTotal")

    def test_cgroup_v1(self):
        host = _Host(self)
        host.meminfo(944, available_gib=900)
        host.cg("memory/memory.limit_in_bytes", str(500 * GIB))
        host.cg(
            "memory/memory.stat", f"total_rss {100 * GIB}\ntotal_shmem {GIB}\ncache 5\n"
        )
        mem = host.read()
        self.assertEqual((mem.limit, mem.in_use), (500 * GIB, 101 * GIB))
        self.assertEqual(mem.limit_source, "cgroup v1 memory.limit_in_bytes")

    def test_cgroup_v1_unlimited(self):
        host = _Host(self)
        host.meminfo(944, available_gib=900)
        host.cg("memory/memory.limit_in_bytes", str(0x7FFFFFFFFFFFF000))
        self.assertEqual(host.read().limit_source, "MemTotal")

    def test_limit_without_usage_sums_this_cgroups_processes(self):
        host = _Host(self)
        host.meminfo(944, available_gib=900)
        host.cg("memory.max", str(600 * GIB))
        _write(os.path.join(host.proc, "self", "cgroup"), "0::/pod-a\n")
        host.process(10, "0::/pod-a\n", anon_gib=20, shmem_gib=1)
        host.process(11, "0::/pod-a\n", anon_gib=30)
        host.process(12, "0::/pod-b\n", anon_gib=500)  # another container
        mem = host.read()
        self.assertEqual(mem.in_use, 51 * GIB)
        self.assertEqual(mem.in_use_source, "cgroup processes RssAnon+RssShmem")

    def test_limit_override_lowers_the_limit(self):
        host = _Host(self)
        host.meminfo(944, available_gib=944)
        mem = host.read(limit_override=938 * GIB)
        self.assertEqual(mem.limit, 938 * GIB)
        self.assertEqual(mem.limit_source, hps.LIMIT_BYTES_KEY)
        self.assertEqual(mem.available, 938 * GIB)

    def test_nothing_readable(self):
        host = _Host(self)
        self.assertIsNone(host.read())


def _mem(limit_gib, in_use_gib, host_available_gib=None):
    return hps.HostMemory(
        int(limit_gib * GIB),
        "test",
        int(in_use_gib * GIB),
        "test",
        None if host_available_gib is None else int(host_available_gib * GIB),
    )


class TestAutoFormula(unittest.TestCase):
    def test_available_minus_headroom(self):
        size = hps.auto_pool_bytes(
            _mem(938, 235), headroom_bytes=20 * GIB, max_bytes=None
        )
        self.assertEqual(size.pool_bytes, 683 * GIB)
        self.assertFalse(size.capped)

    def test_host_memavailable_binds(self):
        size = hps.auto_pool_bytes(
            _mem(938, 235, host_available_gib=571),
            headroom_bytes=20 * GIB,
            max_bytes=None,
        )
        self.assertEqual(size.pool_bytes, 551 * GIB)

    def test_cap_and_engines_on_host(self):
        size = hps.auto_pool_bytes(
            _mem(938, 235), headroom_bytes=20 * GIB, max_bytes=600 * GIB
        )
        self.assertEqual(size.pool_bytes, 600 * GIB)
        self.assertTrue(size.capped)
        size = hps.auto_pool_bytes(
            _mem(938, 238), headroom_bytes=0, max_bytes=None, engines_on_host=2
        )
        self.assertEqual(size.pool_bytes, 350 * GIB)

    def test_no_room_gives_zero(self):
        size = hps.auto_pool_bytes(
            _mem(100, 95), headroom_bytes=20 * GIB, max_bytes=None
        )
        self.assertEqual(size.pool_bytes, 0)


class TestFitCheck(unittest.TestCase):
    def test_modes(self):
        mem = _mem(938, 235)
        for mode in ("off", "warn", "error"):
            self.assertIsNone(
                hps.check_pool_fits(683 * GIB, mem, headroom_bytes=20 * GIB, mode=mode)
            )
        self.assertIsNone(
            hps.check_pool_fits(700 * GIB, mem, headroom_bytes=20 * GIB, mode="off")
        )
        reason = hps.check_pool_fits(
            700 * GIB, mem, headroom_bytes=20 * GIB, mode="warn"
        )
        self.assertIn("does not fit", reason)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            hps.check_pool_fits(700 * GIB, mem, headroom_bytes=20 * GIB, mode="error")

    def test_unreadable_memory_passes(self):
        self.assertIsNone(
            hps.check_pool_fits(1 << 50, None, headroom_bytes=0, mode="error")
        )


class TestParseConfig(unittest.TestCase):
    def test_numeric_and_auto(self):
        cfg = hps.parse_pool_size_config({"cpu_bytes_to_use": 1 << 30})
        self.assertFalse(cfg.auto)
        self.assertEqual(cfg.fixed_bytes, 1 << 30)
        self.assertIsNone(cfg.fit_check)
        self.assertEqual(cfg.headroom_bytes, 20 * GIB)
        cfg = hps.parse_pool_size_config(
            {
                "cpu_bytes_to_use": "AUTO",
                "host_pool_headroom_gib": 8.5,
                "host_pool_max_bytes": str(700 * GIB),
                "host_pool_fit_check": "warn",
            }
        )
        self.assertTrue(cfg.auto)
        self.assertIsNone(cfg.fixed_bytes)
        self.assertEqual(cfg.headroom_bytes, int(8.5 * GIB))
        self.assertEqual(cfg.max_bytes, 700 * GIB)
        self.assertEqual(cfg.fit_check, "warn")

    def test_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            hps.parse_pool_size_config({})
        with self.assertRaises(ValueError):
            hps.parse_pool_size_config(
                {"cpu_bytes_to_use": 1, "host_pool_fit_check": "x"}
            )
        with self.assertRaises(ValueError):
            hps.parse_pool_size_config(
                {"cpu_bytes_to_use": 1, "host_pool_max_bytes": -1}
            )
        with self.assertRaises(ValueError):
            hps.parse_pool_size_config({"cpu_bytes_to_use": "lots"})


class TestPoolFile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "pool.json")

    def test_round_trip_and_staleness(self):
        t0 = time.time()
        self.assertIsNone(hps.read_pool_file(self.path, not_before=t0, world_size=8))
        hps.write_pool_file(self.path, {"kernel_blocks": 5, "world_size": 8})
        payload = hps.read_pool_file(self.path, not_before=t0, world_size=8)
        self.assertEqual(payload["kernel_blocks"], 5)
        # Written before this process started: an earlier server's file.
        self.assertIsNone(
            hps.read_pool_file(self.path, not_before=time.time() + 10, world_size=8)
        )
        with self.assertRaises(ValueError):
            hps.read_pool_file(self.path, not_before=t0, world_size=4)

    def test_path_is_per_job_and_port(self):
        a = hps.pool_file_path("vllm-offload-x/y", 27800)
        self.assertNotEqual(a, hps.pool_file_path("vllm-offload-x/y", 27801))
        self.assertNotIn("/y", os.path.basename(a))


class TestSpecPoolSizing(unittest.TestCase):
    """The spec: numeric sizes keep today's path; "auto" sizes in get_manager
    and hands the size to the workers through the pool file."""

    def setUp(self):
        from vllm_torchtpu.offload import raiden_store as rs

        self.rs = rs
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pool_path = os.path.join(tmp.name, "pool.json")
        patcher = patch.object(hps, "pool_file_path", return_value=self.pool_path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_numeric_size_is_unchanged_and_runs_the_legacy_check(self):
        with patch.object(self.rs, "check_host_pool_fits_cgroup") as legacy:
            spec = _build_spec({"cpu_bytes_to_use": 1 << 20})
        # 4 ranks x 4096 B per block.
        self.assertEqual(spec.offload_logical_blocks_capacity, (1 << 20) // 16384)
        self.assertEqual(
            spec.kernel_physical_blocks_capacity,
            spec.offload_logical_blocks_capacity * spec.device_block_size_factor,
        )
        legacy.assert_called_once_with(64 * 16384)
        # Default: get_manager reads no host memory for a numeric size.
        with patch.object(hps, "read_host_memory") as read:
            spec._size_host_pool()
        self.assertEqual(spec.offload_logical_blocks_capacity, 64)
        read.assert_not_called()
        self.assertFalse(os.path.exists(self.pool_path))

    def test_fit_check_replaces_the_legacy_check(self):
        with patch.object(self.rs, "check_host_pool_fits_cgroup") as legacy:
            spec = _build_spec(
                {"cpu_bytes_to_use": 1 << 20, "host_pool_fit_check": "error"}
            )
        legacy.assert_not_called()
        tight = hps.HostMemory(GIB, "t", GIB - (1 << 19), "t", None)
        with (
            patch.object(hps, "read_host_memory", return_value=tight),
            self.assertRaisesRegex(ValueError, "does not fit"),
        ):
            spec._size_host_pool()
        spec.pool_size_config = hps.parse_pool_size_config(
            {
                "cpu_bytes_to_use": 1 << 20,
                "host_pool_fit_check": "warn",
                "host_pool_headroom_gib": 0,
            }
        )
        with patch.object(hps, "read_host_memory", return_value=tight):
            spec._size_host_pool()  # warns only
        self.assertEqual(spec.offload_logical_blocks_capacity, 64)

    def test_auto_sizes_in_get_manager_and_workers_read_it(self):
        with patch.object(self.rs, "check_host_pool_fits_cgroup") as legacy:
            spec = _build_spec(
                {"cpu_bytes_to_use": "auto", "host_pool_headroom_gib": 1}
            )
        legacy.assert_not_called()
        self.assertIsNone(spec.kernel_physical_blocks_capacity)
        # A worker before the scheduler published: nothing yet.
        self.assertIsNone(spec._read_host_blocks())
        spec.vllm_config.parallel_config.data_parallel_size_local = 1
        mem = hps.HostMemory(10 * GIB, "t", 4 * GIB, "t", None)
        with patch.object(hps, "read_host_memory", return_value=mem):
            spec._size_host_pool()
        blocks = (5 * GIB) // spec.bytes_per_block_all_ranks
        self.assertEqual(spec.offload_logical_blocks_capacity, blocks)
        self.assertEqual(
            spec._read_host_blocks(), blocks * spec.device_block_size_factor
        )

    def test_auto_cap(self):
        spec = _build_spec(
            {
                "cpu_bytes_to_use": "auto",
                "host_pool_headroom_gib": 0,
                "host_pool_max_bytes": 1 << 20,
            }
        )
        spec.vllm_config.parallel_config.data_parallel_size_local = 1
        mem = hps.HostMemory(10 * GIB, "t", 0, "t", None)
        with patch.object(hps, "read_host_memory", return_value=mem):
            spec._size_host_pool()
        self.assertEqual(spec.offload_logical_blocks_capacity, 64)

    def test_auto_with_no_room_refuses(self):
        spec = _build_spec({"cpu_bytes_to_use": "auto"})
        spec.vllm_config.parallel_config.data_parallel_size_local = 1
        mem = hps.HostMemory(10 * GIB, "t", 0, "t", None)
        with (
            patch.object(hps, "read_host_memory", return_value=mem),
            self.assertRaisesRegex(ValueError, "no room"),
        ):
            spec._size_host_pool()

    def test_auto_refuses_a_multi_node_engine(self):
        with (
            patch.object(self.rs, "_engine_nnodes", return_value=2),
            self.assertRaisesRegex(ValueError, "single-host"),
        ):
            _build_spec({"cpu_bytes_to_use": "auto"})


class TestWorkerResolvesAutoSize(unittest.TestCase):
    def _worker(self, resolver):
        from vllm_torchtpu.offload.raiden_store import RaidenStoreOffloadingWorker

        worker = RaidenStoreOffloadingWorker.__new__(RaidenStoreOffloadingWorker)
        worker._rank = 3
        worker._host_blocks_resolver = resolver
        worker._host_blocks_to_allocate = 0
        worker._pool_wait_started = None
        return worker

    def test_fixed_size_needs_no_resolver(self):
        worker = self._worker(None)
        worker._host_blocks_to_allocate = 7
        self.assertTrue(worker._resolve_host_blocks())
        self.assertEqual(worker._host_blocks_to_allocate, 7)

    def test_waits_then_takes_the_published_size(self):
        values = [None, 42]
        worker = self._worker(lambda: values.pop(0))
        self.assertFalse(worker._resolve_host_blocks())
        self.assertTrue(worker._resolve_host_blocks())
        self.assertEqual(worker._host_blocks_to_allocate, 42)
        self.assertIsNone(worker._host_blocks_resolver)

    def test_gives_up_on_a_bad_pool_file(self):
        def bad():
            raise ValueError("world size")

        self.assertIsNone(self._worker(bad)._resolve_host_blocks())

    def test_gives_up_after_the_wait(self):
        worker = self._worker(lambda: None)
        worker._POOL_SIZE_WAIT_S = 0.0
        self.assertFalse(worker._resolve_host_blocks())
        time.sleep(0.01)
        self.assertIsNone(worker._resolve_host_blocks())


if __name__ == "__main__":
    unittest.main()


# Tests carried from the decode tree.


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
