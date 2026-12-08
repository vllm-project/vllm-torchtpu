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
"""CPU unit tests for TIER-X2 sidecar launcher (offload/tier_x2_sidecar.py)."""

from __future__ import annotations

import socket
import stat

import pytest

from vllm_torchtpu.offload import tier_x2_sidecar as x2


def test_maybe_start_is_noop_when_unset():
    assert x2.maybe_start({}) is False


def test_parse_nodes_valid_and_invalid():
    assert x2.parse_nodes("main.r1:1024;keys.r1:2048") == [
        ("main.r1", 1024),
        ("keys.r1", 2048),
    ]
    with pytest.raises(ValueError, match="not <shard>:<bytes>"):
        x2.parse_nodes("main.r1:0")
    with pytest.raises(ValueError, match="not <shard>:<bytes>"):
        x2.parse_nodes("badentry")
    with pytest.raises(ValueError, match="twice"):
        x2.parse_nodes("main.r1:100;main.r1:200")


def test_parse_nodes_by_decode_valid_and_refusals():
    rows = x2.parse_nodes_by_decode("0=main.r1:100;keys.r1:200|1=main.r2:300")
    assert rows == {0: "main.r1:100;keys.r1:200", 1: "main.r2:300"}
    with pytest.raises(ValueError, match="twice"):
        x2.parse_nodes_by_decode("0=main.r1:100|0=keys.r1:200")
    with pytest.raises(ValueError, match="two decodes"):
        x2.parse_nodes_by_decode("0=main.r1:100|1=main.r1:200")
    with pytest.raises(ValueError, match="<decode index>"):
        x2.parse_nodes_by_decode("abc=main.r1:100")


def test_decode_index_precedence_and_hostname_fallback(monkeypatch):
    monkeypatch.setattr(socket, "gethostname", lambda: "job-decode-2-0-abc12")
    assert x2.decode_index({}) == (2, "hostname job-decode-2-0-abc12")
    assert x2.decode_index({"PD_DECODE_INDEX": "3"}) == (3, "PD_DECODE_INDEX")
    assert x2.decode_index({"JOBSET_JOB_INDEX": "1", "PD_DECODE_INDEX": "3"}) == (
        1,
        "JOBSET_JOB_INDEX",
    )
    assert x2.decode_index({"Q38X2_DECODE_INDEX": "0", "JOBSET_JOB_INDEX": "1"}) == (
        0,
        "Q38X2_DECODE_INDEX",
    )
    with pytest.raises(ValueError, match="non-negative integer"):
        x2.decode_index({"Q38X2_DECODE_INDEX": "-1"})

    monkeypatch.setattr(socket, "gethostname", lambda: "plain-host")
    idx, reason = x2.decode_index({})
    assert idx is None and "names no decode index" in reason


def test_resolve_nodes_selects_pod_row_and_rejects_conflicts(monkeypatch):
    base = {"FOO": "bar"}
    assert x2.resolve_nodes(base) is base

    with pytest.raises(ValueError, match="not both"):
        x2.resolve_nodes(
            {
                x2.NODES: "main.r1:100",
                x2.NODES_BY_DECODE: "0=main.r1:100",
            }
        )

    env0 = {
        x2.NODES_BY_DECODE: "0=main.r1:100|1=main.r2:200",
        x2.DECODE_INDEX: "1",
    }
    res = x2.resolve_nodes(env0)
    assert x2.NODES_BY_DECODE not in res
    assert res[x2.NODES] == "main.r2:200"

    env_empty = {
        x2.NODES_BY_DECODE: "0=main.r1:100",
        x2.DECODE_INDEX: "2",
    }
    res_empty = x2.resolve_nodes(env_empty)
    assert x2.NODES not in res_empty

    monkeypatch.setattr(socket, "gethostname", lambda: "unknown-pod")
    with pytest.raises(ValueError, match="decode index is unknown"):
        x2.resolve_nodes({x2.NODES_BY_DECODE: "0=main.r1:100"})


def test_node_lru_flags_and_commands():
    assert x2.node_lru_flags({}) == []
    flags = x2.node_lru_flags(
        {
            x2.NODE_EVICT_SWEEP: "1",
            x2.NODE_EVICT_LOW: "0.1",
            x2.NODE_EVICT_HIGH: "0.2",
            x2.NODE_EVICT_PERIOD_S: "2",
            x2.NODE_STATS_S: "30",
            x2.NODE_LOG_THRESHOLD: "1",
        }
    )
    assert flags == [
        "--enable_evict_sweep",
        "--evict_low_watermark=0.1",
        "--evict_high_watermark=0.2",
        "--evict_sweep_period_s=2",
        "--stats_period_s=30",
        "--log_stderr_threshold=1",
    ]
    with pytest.raises(ValueError, match="NODE_EVICT_SWEEP"):
        x2.node_lru_flags(
            {
                x2.NODE_EVICT_SWEEP: "1",
                x2.NODE_EVICT_LOW: "0.5",
                x2.NODE_EVICT_HIGH: "0.2",
            }
        )

    cmds = x2.node_commands(
        {
            x2.NODES: "main.r1:1024;keys.r1:2048",
            x2.NODE_REGISTRY: "${REG_HOST}:31600",
            x2.NODE_IP: "$POD_IP",
            x2.NODE_GROUP_PREFIX: "grp",
            x2.NODE_PORT_BASE: "31700",
            "REG_HOST": "10.0.0.1",
            "POD_IP": "10.0.0.2",
        },
        "/bin/node",
    )
    assert [(s, p) for s, p, _ in cmds] == [("main.r1", 31700), ("keys.r1", 31701)]
    assert "--global_registry_address=10.0.0.1:31600" in cmds[0][2]
    assert "--store_server_ip=10.0.0.2" in cmds[0][2]
    assert "--kv_pool_group=grp-keys.r1" in cmds[1][2]


def test_maybe_start_version_wait_and_single_lock(tmp_path, monkeypatch):
    # Version mismatch defers without taking lock.
    monkeypatch.setattr(x2, "_tpu_sync_version", lambda: "0.1.0")
    env = {
        x2.REGISTRY_PORT: "31600",
        x2.TPU_SYNC_VERSION: "0.2.0",
        x2.LOCK_DIR: str(tmp_path),
        "CDK_OUTPUT_DIR": str(tmp_path / "out"),
    }
    assert x2.maybe_start(env) is False
    assert not (tmp_path / "q38x2_sidecar.lock").exists()

    # Matching version with dummy registry binary starts watcher once.
    reg = (
        tmp_path
        / "tpu_sync"
        / "kv_cache"
        / "global_registry"
        / "global_registry_server"
    )
    reg.parent.mkdir(parents=True)
    reg.write_text("#!/bin/sh\nexit 0\n")
    reg.chmod(stat.S_IRUSR | stat.S_IWUSR)
    monkeypatch.setattr(x2, "_tpu_sync_version", lambda: "0.2.0")
    launched: list[list[str]] = []

    class _FakeProc:
        pid = 4242

    def fake_popen(argv, **kwargs):
        launched.append(argv)
        return _FakeProc()

    monkeypatch.setattr(x2.subprocess, "Popen", fake_popen)
    env[x2.TPU_SYNC_DIR] = str(tmp_path / "tpu_sync")
    assert x2.maybe_start(env) is True
    assert len(launched) == 1
    assert "--watch" in launched[0]
    # Second call sees the lock and is a no-op.
    assert x2.maybe_start(env) is False
    assert len(launched) == 1


def test_maybe_start_validates_config_and_cleans_lock_on_popen_error(
    tmp_path, monkeypatch
):
    # Bad Q38X2_REGISTRY_PORT raises ValueError instead of silently returning False.
    with pytest.raises(ValueError, match=x2.REGISTRY_PORT):
        x2.maybe_start({x2.REGISTRY_PORT: "not-a-port", x2.LOCK_DIR: str(tmp_path)})

    # Bad Q38X2_NODES raises ValueError.
    with pytest.raises(ValueError, match="not <shard>:<bytes>"):
        x2.maybe_start(
            {
                x2.NODES: "main.r1:0",
                x2.NODE_REGISTRY: "127.0.0.1:31600",
                x2.NODE_IP: "127.0.0.1",
                x2.LOCK_DIR: str(tmp_path),
                x2.TPU_SYNC_DIR: str(tmp_path),
            }
        )

    # Popen failure unlinks the lock file so later starts are not permanently blocked.
    reg = (
        tmp_path
        / "tpu_sync"
        / "kv_cache"
        / "global_registry"
        / "global_registry_server"
    )
    reg.parent.mkdir(parents=True)
    reg.write_text("#!/bin/sh\nexit 0\n")

    def boom(*args, **kwargs):
        raise OSError("spawn failed")

    monkeypatch.setattr(x2.subprocess, "Popen", boom)
    env = {
        x2.REGISTRY_PORT: "31600",
        x2.LOCK_DIR: str(tmp_path / "locks"),
        x2.TPU_SYNC_DIR: str(tmp_path / "tpu_sync"),
        "CDK_OUTPUT_DIR": str(tmp_path / "out"),
    }
    (tmp_path / "locks").mkdir()
    assert x2.maybe_start(env) is False
    assert not (tmp_path / "locks" / "q38x2_sidecar.lock").exists()


def test_watch_launches_stub_registry_and_store_nodes(tmp_path):
    sync_dir = tmp_path / "tpu_sync"
    reg_argv = tmp_path / "reg.argv"
    node_argv = tmp_path / "node.argv"

    reg = sync_dir / "kv_cache" / "global_registry" / "global_registry_server"
    reg.parent.mkdir(parents=True)
    reg.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{reg_argv}"\nexit 0\n')

    node = sync_dir / "store_node" / "kv_cache_host_store_node_main"
    node.parent.mkdir(parents=True, exist_ok=True)
    node.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{node_argv}"\nexit 0\n')

    env = {
        x2.REGISTRY_PORT: "31600",
        x2.NODES: "main.r1:1024",
        x2.NODE_REGISTRY: "127.0.0.1:31600",
        x2.NODE_IP: "127.0.0.1",
        x2.NODE_GROUP_PREFIX: "grp",
        x2.NODE_PORT_BASE: "31700",
        x2.BIN_DIR: str(tmp_path / "bin"),
        "CDK_OUTPUT_DIR": str(tmp_path / "out"),
    }
    x2.watch(str(sync_dir), env=env, poll_s=0.05, stop_after_s=5.0)
    assert "--port=31600" in reg_argv.read_text().splitlines()
    node_lines = node_argv.read_text().splitlines()
    assert "--raiden_controller_port=31700" in node_lines
    assert "--global_registry_address=127.0.0.1:31600" in node_lines
    assert "--kv_pool_group=grp-main.r1" in node_lines
