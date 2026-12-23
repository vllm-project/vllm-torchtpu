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
"""The host-tier telemetry's container-memory reader
(`raiden_connector._cgroup_memory`).

A container that sees the host cgroup hierarchy has no v2 ``memory.*`` files at
the cgroup root, so reading only the root prints ``mem_current=n/a``. These
tests build fake cgroup trees for each layout the reader must handle and check
the bytes and the reported source.
"""

import pytest

from vllm_torchtpu.offload.raiden_connector import _cgroup_memory

POD = "/kubepods.slice/kubepods-burstable.slice/pod1234/cri-containerd-abcd.scope"


def _write(base, files):
    base.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        (base / name).write_text(f"{value}\n")


def _proc(tmp_path, text):
    p = tmp_path / "proc_self_cgroup"
    p.write_text(text)
    return str(p)


def test_v2_namespaced_reads_the_root(tmp_path):
    root = tmp_path / "cg"
    _write(
        root, {"memory.current": 600, "memory.peak": 700, "memory.max": 966367641600}
    )
    out = _cgroup_memory(str(root), _proc(tmp_path, "0::/\n"))
    assert out == {
        "current": 600,
        "peak": 700,
        "max": 966367641600,
        "source": "v2:root",
    }


def test_v2_host_view_reads_the_own_cgroup_not_the_root(tmp_path):
    root = tmp_path / "cg"
    # A container seeing the host cgroup root has no memory.current at the root;
    # the pod's own cgroup does.
    _write(root, {"memory.stat": "anon 1"})
    _write(
        root / POD.lstrip("/"),
        {"memory.current": 612, "memory.peak": 680, "memory.max": "max"},
    )
    out = _cgroup_memory(str(root), _proc(tmp_path, f"0::{POD}\n"))
    assert out == {"current": 612, "peak": 680, "max": None, "source": "v2:own"}


def test_v2_own_path_preferred_over_a_readable_root(tmp_path):
    root = tmp_path / "cg"
    _write(root, {"memory.current": 1, "memory.peak": 1, "memory.max": 1})
    _write(
        root / POD.lstrip("/"), {"memory.current": 5, "memory.peak": 6, "memory.max": 7}
    )
    out = _cgroup_memory(str(root), _proc(tmp_path, f"0::{POD}\n"))
    assert out["source"] == "v2:own" and (out["current"], out["peak"], out["max"]) == (
        5,
        6,
        7,
    )


def test_v1_own_memory_controller_path(tmp_path):
    root = tmp_path / "cg"
    _write(
        root / "memory" / POD.lstrip("/"),
        {
            "memory.usage_in_bytes": 300,
            "memory.max_usage_in_bytes": 400,
            "memory.limit_in_bytes": 900,
        },
    )
    proc = _proc(tmp_path, f"12:cpu,cpuacct:{POD}\n7:memory:{POD}\n0::/\n")
    out = _cgroup_memory(str(root), proc)
    assert out == {"current": 300, "peak": 400, "max": 900, "source": "v1:own"}


def test_v1_root_and_unlimited_limit(tmp_path):
    root = tmp_path / "cg"
    _write(
        root / "memory",
        {
            "memory.usage_in_bytes": 30,
            "memory.max_usage_in_bytes": 40,
            "memory.limit_in_bytes": 9223372036854771712,
        },
    )
    out = _cgroup_memory(str(root), _proc(tmp_path, "7:memory:/\n"))
    assert out == {"current": 30, "peak": 40, "max": None, "source": "v1:root"}


def test_nothing_readable(tmp_path):
    out = _cgroup_memory(str(tmp_path / "absent"), str(tmp_path / "no_proc"))
    assert out == {"current": None, "peak": None, "max": None, "source": "none"}


@pytest.mark.parametrize("text", ["garbage\n", "", "0::\n"])
def test_unparseable_proc_falls_back_to_the_root(tmp_path, text):
    root = tmp_path / "cg"
    _write(root, {"memory.current": 9, "memory.peak": 10, "memory.max": 11})
    assert _cgroup_memory(str(root), _proc(tmp_path, text))["source"] == "v2:root"


def test_scheduler_telemetry_counters_and_period_gating(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from vllm_torchtpu.offload import raiden_connector as rc
    from vllm_torchtpu.offload.raiden_connector import (
        GPULoadStoreSpec,
        RaidenOffloadingWorkerMetadata,
        TPURaidenOffloadingScheduler,
    )
    from vllm_torchtpu.offload.raiden_store import (
        AdmissionOp,
        FinishedJob,
        RaidenLoadStoreSpec,
    )

    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched.config = SimpleNamespace(num_workers=2)
    sched._fence_pending = {}
    manager = MagicMock()
    manager.is_job_launched.return_value = False
    manager.poll_finished_jobs.return_value = []
    sched._raiden_manager = manager

    clock = [100.0]
    monkeypatch.setattr(rc.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        rc,
        "_cgroup_memory",
        lambda: {"current": 2 << 30, "peak": 3 << 30, "max": 8 << 30, "source": "v2"},
    )
    logged: list[str] = []
    monkeypatch.setattr(rc.logger, "info", lambda fmt, msg: logged.append(fmt % msg))

    # Disabled when period <= 0.
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TELEMETRY_S", "0")
    sched._maybe_log_telemetry()
    clock[0] = 500.0
    sched._maybe_log_telemetry()
    assert logged == []

    # Enabled with 60s period: first line waits a full period, then logs once
    # per period.
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TELEMETRY_S", "60")
    clock[0] = 100.0

    def _gpu_spec(ids):
        return GPULoadStoreSpec(
            np.array(ids, dtype=np.int64),
            group_sizes=[len(ids)],
            block_indices=[0],
        )

    load_job = SimpleNamespace(
        req_id="req-1",
        src_spec=RaidenLoadStoreSpec(keys=[b"k1", b"k2"], pinned=True),
        dst_spec=_gpu_spec([10, 11]),
    )
    store_ok = SimpleNamespace(
        src_spec=_gpu_spec([20, 21, 22]),
        dst_spec=RaidenLoadStoreSpec(keys=[b"s1", b"s2", b"s3"]),
    )
    store_cancel = SimpleNamespace(
        src_spec=_gpu_spec([30]),
        dst_spec=RaidenLoadStoreSpec(keys=[b"c1"]),
    )
    parent_meta = rc.OffloadingConnectorMetadata(
        load_jobs={1: load_job},
        store_jobs={2: store_ok, 3: store_cancel},
        jobs_to_flush=set(),
    )
    monkeypatch.setattr(
        rc.OffloadingConnectorScheduler,
        "build_connector_meta",
        lambda self, scheduler_output: parent_meta,
    )
    monkeypatch.setattr(
        rc.OffloadingConnectorScheduler,
        "update_connector_output",
        lambda self, connector_output: None,
    )

    sched.build_connector_meta(SimpleNamespace())
    assert logged == []  # First call only arms _telemetry_next = 100 + 60.

    # Fence acks complete store job 2 -> submits store.
    sched.update_connector_output(
        SimpleNamespace(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(fenced_jobs={2: 2})
        )
    )

    # Next step: cancel parked store 3, complete store 2 and failed load 1.
    parent_meta = rc.OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        jobs_to_flush={3},
    )
    manager.poll_finished_jobs.return_value = [
        FinishedJob(job_id=2, op=AdmissionOp.STORE, success=True),
        FinishedJob(
            job_id=1,
            op=AdmissionOp.LOAD,
            req_id="req-1",
            success=False,
            failed_device_block_ids=[11],
        ),
    ]
    clock[0] = 159.0
    sched.build_connector_meta(SimpleNamespace())
    assert logged == []  # Still before 160.0.

    manager.poll_finished_jobs.return_value = []
    parent_meta = rc.OffloadingConnectorMetadata(
        load_jobs={}, store_jobs={}, jobs_to_flush=set()
    )
    clock[0] = 160.0
    sched.build_connector_meta(SimpleNamespace())
    assert len(logged) == 1
    assert sched.telemetry == {
        "loads": 1,
        "load_keys": 2,
        "loads_done": 1,
        "failed_load_blocks": 1,
        "stores": 1,
        "store_keys": 3,
        "stores_done": 1,
        "stores_cancelled": 1,
    }
    assert "loads=1" in logged[0]
    assert "failed_load_blocks=1" in logged[0]
    assert "stores_cancelled=1" in logged[0]
    assert "mem_current=2.0GiB" in logged[0]

    # Does not log again until another full period elapses.
    clock[0] = 219.0
    sched._maybe_log_telemetry()
    assert len(logged) == 1
    clock[0] = 220.0
    sched._maybe_log_telemetry()
    assert len(logged) == 2
