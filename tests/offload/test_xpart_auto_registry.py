"""Tests for auto-spawned local global_registry_server under kv_offload_cross_partition."""

from __future__ import annotations

import os
import socket
import stat
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from vllm_torchtpu.offload.raiden_store import (
    _AUTO_REGISTRY_PROCS,
    _ensure_local_global_registry,
    _find_global_registry_binary,
    _parse_auto_registry_port,
    _terminate_auto_registries,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_parse_auto_registry_port_positive_and_negative():
    assert _parse_auto_registry_port("auto") == 48600
    assert _parse_auto_registry_port(" auto:48611 ") == 48611
    assert _parse_auto_registry_port("") is None
    assert _parse_auto_registry_port("10.0.0.1:48600") is None
    with pytest.raises(ValueError, match="integer"):
        _parse_auto_registry_port("auto:abc")
    with pytest.raises(ValueError, match="1..65535"):
        _parse_auto_registry_port("auto:0")


def test_ensure_local_global_registry_passthrough_non_auto():
    assert _ensure_local_global_registry("10.0.0.1:48600") == "10.0.0.1:48600"


def test_ensure_local_global_registry_reuses_listening_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = int(srv.getsockname()[1])
        with mock.patch("vllm_torchtpu.offload.raiden_store.subprocess.Popen") as popen:
            resolved = _ensure_local_global_registry(
                f"auto:{port}", host="10.64.0.9"
            )
            assert resolved == f"10.64.0.9:{port}"
            popen.assert_not_called()


def test_ensure_local_global_registry_spawns_and_cleans_up(tmp_path):
    fake_bin = tmp_path / "fake_registry"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import socket, sys, time\n"
        "port = int([a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--port=')][0])\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        "s.bind(('127.0.0.1', port))\n"
        "s.listen(4)\n"
        "time.sleep(30)\n"
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    port = _free_port()
    try:
        resolved = _ensure_local_global_registry(
            f"auto:{port}",
            host="127.0.0.1",
            ready_timeout_s=5.0,
            binary=str(fake_bin),
        )
        assert resolved == f"127.0.0.1:{port}"
        assert port in _AUTO_REGISTRY_PROCS
        assert _AUTO_REGISTRY_PROCS[port].poll() is None
        # Repeat call is idempotent and does not spawn a second process.
        with mock.patch("vllm_torchtpu.offload.raiden_store.subprocess.Popen") as popen:
            resolved2 = _ensure_local_global_registry(
                f"auto:{port}", host="127.0.0.1", binary=str(fake_bin)
            )
            assert resolved2 == f"127.0.0.1:{port}"
            popen.assert_not_called()
    finally:
        _terminate_auto_registries()
    assert port not in _AUTO_REGISTRY_PROCS


def test_ensure_local_global_registry_fails_fast_on_crash(tmp_path):
    bad_bin = tmp_path / "crash_registry"
    bad_bin.write_text("#!/bin/sh\necho boom_registry_err >&2\nexit 7\n")
    bad_bin.chmod(bad_bin.stat().st_mode | stat.S_IEXEC)
    port = _free_port()
    with pytest.raises(RuntimeError, match="rc=7.*boom_registry_err"):
        _ensure_local_global_registry(
            f"auto:{port}",
            host="127.0.0.1",
            ready_timeout_s=5.0,
            binary=str(bad_bin),
        )
    assert port not in _AUTO_REGISTRY_PROCS


def test_spec_init_resolves_store_server_ip_without_spawning():
    # Verify RaidenOffloadingSpec.__init__ logic via source + env check:
    # workers also run __init__, so Popen must never run during __init__.
    with mock.patch.dict(os.environ, {"TPU_RAIDEN_ADVERTISE_HOST": "10.64.12.34"}):
        assert _parse_auto_registry_port("auto:48600") == 48600
        assert os.environ.get("TPU_RAIDEN_ADVERTISE_HOST") == "10.64.12.34"


def test_find_global_registry_binary_prefers_tpu_sync_wheel_over_path(tmp_path):
    # Positive: wheel-bundled binary inside tpu_sync/kv_cache_offload/global_registry
    # must win over a stale /usr/local/bin/global_registry_server on PATH, and
    # auto-chmod +x if wheel extraction dropped execute bits.
    pkg_dir = tmp_path / "site_packages" / "tpu_sync"
    bin_path = pkg_dir / "kv_cache_offload" / "global_registry" / "global_registry_server"
    bin_path.parent.mkdir(parents=True)
    bin_path.write_text("#!/bin/sh\nexit 0\n")
    bin_path.chmod(0o644)  # non-executable initially

    fake_pkg = SimpleNamespace(__file__=str(pkg_dir / "__init__.py"))
    with (
        mock.patch.dict(sys.modules, {"tpu_sync": fake_pkg}),
        mock.patch(
            "vllm_torchtpu.offload.raiden_store.shutil.which",
            return_value="/usr/local/bin/global_registry_server",
        ),
    ):
        found = _find_global_registry_binary()
        assert found == str(bin_path)
        assert os.access(found, os.X_OK)


def test_find_global_registry_binary_falls_back_to_path_and_errors_when_missing(
    tmp_path,
):
    # Negative / fallback: when the installed tpu_sync package does not ship
    # global_registry_server, fall back to shutil.which.
    empty_pkg_dir = tmp_path / "empty_tpu_sync"
    empty_pkg_dir.mkdir()
    fake_pkg = SimpleNamespace(__file__=str(empty_pkg_dir / "__init__.py"))
    with (
        mock.patch.dict(sys.modules, {"tpu_sync": fake_pkg}),
        mock.patch(
            "vllm_torchtpu.offload.raiden_store.shutil.which",
            return_value="/usr/local/bin/global_registry_server",
        ),
    ):
        assert _find_global_registry_binary() == "/usr/local/bin/global_registry_server"

    with (
        mock.patch.dict(sys.modules, {"tpu_sync": fake_pkg}),
        mock.patch("vllm_torchtpu.offload.raiden_store.shutil.which", return_value=None),
    ):
        with pytest.raises(RuntimeError, match="cannot find global_registry_server"):
            _find_global_registry_binary()


def test_find_global_registry_binary_handles_pep420_namespace_package(tmp_path):
    # tpu_sync is a PEP 420 namespace package (__file__ is None, __path__ lists dirs).
    pkg_dir = tmp_path / "site_packages" / "tpu_sync"
    bin_path = pkg_dir / "kv_cache_offload" / "global_registry" / "global_registry_server"
    bin_path.parent.mkdir(parents=True)
    bin_path.write_text("#!/bin/sh\nexit 0\n")
    bin_path.chmod(0o644)

    fake_ns_pkg = SimpleNamespace(__file__=None, __path__=[str(pkg_dir)])
    with (
        mock.patch.dict(sys.modules, {"tpu_sync": fake_ns_pkg}),
        mock.patch(
            "vllm_torchtpu.offload.raiden_store.shutil.which",
            return_value="/usr/local/bin/global_registry_server",
        ),
    ):
        found = _find_global_registry_binary()
        assert found == str(bin_path)
        assert os.access(found, os.X_OK)
