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
"""Pytest configuration and shared fixtures for the TPU megakernel test suite.

Megakernel multi-rank CPU interpret tests require 8 virtual XLA host devices
(`--xla_force_host_platform_device_count=8`), whereas other suites in the
repository (such as `tests/experimental/export/test_checkpoint.py`) assume a
single host CPU device per process. To avoid polluting the global XLA host
device count when collected alongside non-megakernel tests in a shared pytest
session:
- Direct invocations targeting only `tests/megakernel` (its `core/` and
  `adapter/` subtrees) and opted-in model megakernel folders configure
  `XLA_FLAGS` in `pytest_configure` before JAX initializes its CPU backend and
  run in-process.
- Mixed invocations leave the parent process's `XLA_FLAGS` untouched and
  transparently stream each opted-in megakernel module through an isolated
  8-CPU-device subprocess whenever the parent process has fewer than 8 CPU
  devices.
"""

from __future__ import annotations

import ast
import contextlib
import ctypes
import gc
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

from tests.megakernel.core.megakernel_fakes import TINY_TILES
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec

_PLUGIN_NAME = "vllm_megakernel_cpu_xla"
_ENV_ACTIVE = "_VLLM_MK_SUBPROC_ACTIVE"
_ENV_NODEIDS = "_VLLM_MK_SUBPROC_NODEIDS"
_ENV_STREAM_FD = "_VLLM_MK_SUBPROC_FD"

_MK_XLA_FLAGS = (
    (
        "--xla_force_host_platform_device_count",
        "--xla_force_host_platform_device_count=8",
    ),
    (
        "--xla_llvm_disable_expensive_passes",
        "--xla_llvm_disable_expensive_passes=true",
    ),
)


def _with_mk_xla_flags(raw_flags: str) -> str:
    flags = raw_flags
    for prefix, flag in _MK_XLA_FLAGS:
        if prefix not in flags:
            flags = f"{flags} {flag}".strip()
    return flags


_DEFAULT_MK_ROOT = Path(__file__).resolve().parent
_ROOTS_ATTR = "_vllm_mk_opted_in_roots"


def _opted_in_roots(config: pytest.Config) -> set[Path]:
    # Stored on `config` rather than module state because namespace-package
    # conftest loading can import this file under both `conftest` and
    # `tests.megakernel.conftest`.
    roots: set[Path] | None = getattr(config, _ROOTS_ATTR, None)
    if roots is None:
        roots = set()
        setattr(config, _ROOTS_ATTR, roots)
    return roots


def _mk_roots(config: pytest.Config | None = None) -> tuple[Path, ...]:
    extra = sorted(_opted_in_roots(config)) if config is not None else []
    return (_DEFAULT_MK_ROOT, *extra)


def _is_mk_path(path: Path, config: pytest.Config | None = None) -> bool:
    resolved = path.resolve()
    roots = _mk_roots(config)
    if any(resolved == root or root in resolved.parents for root in roots):
        return True
    # A directory holding only megakernel tests (`tests/models/<model>`).
    if resolved.is_dir() and any(resolved in root.parents for root in roots):
        test_files = [
            p
            for p in resolved.rglob("*.py")
            if p.name.startswith("test_") or p.name.endswith("_test.py")
        ]
        return bool(test_files) and all(
            any(root in t.parents for root in roots) for t in test_files
        )
    return False


def _current_rss_bytes() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _tune_cpu_malloc() -> None:
    """Cap glibc malloc arena bloat and dynamic mmap-threshold growth on Linux.

    XLA:CPU compiles Pallas-interpret kernels on worker threads; without this,
    glibc spawns per-thread arenas and raises ``M_MMAP_THRESHOLD`` up to 32 MiB,
    trapping >1 GiB of freed compilation buffers across serial CPU tests.
    """
    if sys.platform != "linux":
        return
    with contextlib.suppress(OSError, AttributeError):
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(-3, 256 * 1024)  # M_MMAP_THRESHOLD = 256 KiB
        libc.mallopt(-1, 256 * 1024)  # M_TRIM_THRESHOLD = 256 KiB
        libc.mallopt(-8, 4)  # M_ARENA_MAX = 4


def reclaim_cpu_memory(*, clear_caches: bool = False) -> None:
    """Reclaim CPU test memory without importing or initializing JAX."""
    if not _xla_cpu_initialized():
        return
    gc.collect()
    rss = _current_rss_bytes()
    if clear_caches or rss >= 2000 * 1024 * 1024:
        jax_mod = sys.modules.get("jax")
        if jax_mod is not None:
            jax_mod.clear_caches()
        gc.collect()
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _teardown_reclaim_cpu(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    if item.get_closest_marker("tpu_test") is not None:
        return
    mod_path = Path(item.path).resolve()
    if not _is_mk_path(mod_path, item.config):
        return
    rss = _current_rss_bytes()
    if rss < 1500 * 1024 * 1024:
        return
    next_mod = Path(nextitem.path).resolve() if nextitem is not None else None
    switching_module = next_mod != mod_path
    reclaim_cpu_memory(clear_caches=switching_module)


def _xla_cpu_initialized() -> bool:
    xb = sys.modules.get("jax._src.xla_bridge")
    if xb is None:
        return False
    backends = getattr(xb, "_backends", None)
    return isinstance(backends, dict) and "cpu" in backends


def _targets_only_megakernel(config: pytest.Config) -> bool:
    if not config.args:
        return False
    cwd = Path(str(config.invocation_params.dir)).resolve()
    for raw in config.args:
        path_part = raw.split("::", 1)[0]
        if not path_part or not _is_mk_path(cwd / path_part, config):
            return False
    return True


def _serialize_report(report: pytest.TestReport) -> dict[str, Any]:
    longrepr: Any
    if report.longrepr is None:
        longrepr = None
    elif isinstance(report.longrepr, tuple) and len(report.longrepr) == 3:
        longrepr = [
            str(report.longrepr[0]),
            int(report.longrepr[1]),
            str(report.longrepr[2]),
        ]
    else:
        longrepr = report.longreprtext
    data: dict[str, Any] = {
        "when": report.when,
        "outcome": report.outcome,
        "longrepr": longrepr,
        "duration": report.duration,
        "sections": [[str(k), str(v)] for k, v in report.sections],
    }
    if hasattr(report, "wasxfail"):
        data["wasxfail"] = str(report.wasxfail)
    return data


def _deserialize_report(item: pytest.Item, raw: dict[str, Any]) -> pytest.TestReport:
    lr_raw = raw["longrepr"]
    longrepr: None | tuple[str, int, str] | str
    if lr_raw is None:
        longrepr = None
    elif isinstance(lr_raw, list) and len(lr_raw) == 3:
        longrepr = (str(lr_raw[0]), int(lr_raw[1]), str(lr_raw[2]))
    else:
        longrepr = str(lr_raw)
    rep = pytest.TestReport(
        nodeid=item.nodeid,
        location=item.location,
        keywords=item.keywords,
        outcome=raw["outcome"],
        longrepr=longrepr,
        when=raw["when"],
        sections=[(str(s[0]), str(s[1])) for s in raw.get("sections", ())],
        duration=float(raw.get("duration", 0.0)),
    )
    if "wasxfail" in raw:
        rep.wasxfail = raw["wasxfail"]  # type: ignore[attr-defined]
    return rep


class _ChildStreamPlugin:
    def __init__(self, nodeids_file: str, stream_fd: int) -> None:
        with open(nodeids_file, encoding="utf-8") as f:
            self._wanted: list[str] = json.load(f)
        self._wanted_set = set(self._wanted)
        self._stream = os.fdopen(stream_fd, "w", encoding="utf-8", buffering=1)
        self._pending: dict[str, list[dict[str, Any]]] = {}

    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        by_id: dict[str, list[pytest.Item]] = {}
        for it in items:
            if it.nodeid in self._wanted_set:
                by_id.setdefault(it.nodeid, []).append(it)
        ordered: list[pytest.Item] = []
        for nid in self._wanted:
            bucket = by_id.get(nid)
            if bucket:
                ordered.append(bucket.pop(0))
        items[:] = ordered

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        self._pending.setdefault(report.nodeid, []).append(_serialize_report(report))

    def pytest_runtest_logfinish(
        self, nodeid: str, location: tuple[str, int | None, str]
    ) -> None:
        payload = {
            "nodeid": nodeid,
            "reports": self._pending.pop(nodeid, []),
        }
        self._stream.write(json.dumps(payload) + "\n")
        self._stream.flush()

    @pytest.hookimpl(trylast=True)
    def pytest_runtest_teardown(
        self, item: pytest.Item, nextitem: pytest.Item | None
    ) -> None:
        _teardown_reclaim_cpu(item, nextitem)

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        self._stream.close()


class _ModuleRunner:
    def __init__(
        self,
        proc: subprocess.Popen[bytes],
        reader: io.TextIOWrapper,
        log_path: Path,
        nodeids_path: Path,
        remaining: int,
    ) -> None:
        self.proc = proc
        self.reader = reader
        self.log_path = log_path
        self.nodeids_path = nodeids_path
        self.remaining = remaining
        self.buffered: dict[str, list[dict[str, Any]]] = {}

    def next_reports(self, nodeid: str) -> list[dict[str, Any]] | None:
        if nodeid in self.buffered:
            return self.buffered.pop(nodeid)
        while True:
            line = self.reader.readline()
            if not line:
                return None
            msg = json.loads(line)
            if msg["nodeid"] == nodeid:
                return msg["reports"]
            self.buffered[msg["nodeid"]] = msg["reports"]

    def close(self, *, terminate: bool = False) -> tuple[int, str]:
        try:
            self.reader.close()
        finally:
            if terminate and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            try:
                rc = self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                rc = self.proc.wait()
            out = (
                self.log_path.read_text(encoding="utf-8", errors="replace")
                if self.log_path.is_file()
                else ""
            )
            self.log_path.unlink(missing_ok=True)
            self.nodeids_path.unlink(missing_ok=True)
        return rc, out


class _ParentIsolationPlugin:
    def __init__(self) -> None:
        self._has_8_cpu: bool | None = None
        self._runners: dict[Path, _ModuleRunner] = {}

    def _check_inproc_8_cpu(self) -> bool:
        if self._has_8_cpu is None:
            import jax

            try:
                self._has_8_cpu = len(jax.devices("cpu")) >= 8
            except RuntimeError:
                self._has_8_cpu = False
        return self._has_8_cpu

    def _get_or_start_runner(self, item: pytest.Item, mod_path: Path) -> _ModuleRunner:
        runner = self._runners.get(mod_path)
        if runner is not None:
            return runner
        session_items = item.session.items
        try:
            start = session_items.index(item)
        except ValueError:
            start = 0
        wanted = [
            it.nodeid
            for it in session_items[start:]
            if Path(it.path).resolve() == mod_path
            and it.get_closest_marker("tpu_test") is None
        ]
        fd_tmp, nodeids_str = tempfile.mkstemp(prefix="mk_nodeids_", suffix=".json")
        with os.fdopen(fd_tmp, "w", encoding="utf-8") as f:
            json.dump(wanted, f)
        r_fd, w_fd = os.pipe()
        fd_log, log_str = tempfile.mkstemp(prefix="mk_subproc_", suffix=".log")
        env = dict(os.environ)
        env["XLA_FLAGS"] = _with_mk_xla_flags(env.get("XLA_FLAGS", ""))
        env[_ENV_ACTIVE] = "1"
        env[_ENV_NODEIDS] = nodeids_str
        env[_ENV_STREAM_FD] = str(w_fd)
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            f"--rootdir={item.config.rootpath}",
            "--tb=short",
            "-q",
        ]
        confcutdir = getattr(item.config.option, "confcutdir", None)
        if confcutdir:
            cmd.append(f"--confcutdir={confcutdir}")
        cmd.append(str(mod_path))
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(item.config.invocation_params.dir),
                env=env,
                stdout=fd_log,
                stderr=subprocess.STDOUT,
                pass_fds=(w_fd,),
            )
        finally:
            os.close(w_fd)
            os.close(fd_log)
        reader = os.fdopen(r_fd, "r", encoding="utf-8")
        runner = _ModuleRunner(
            proc=proc,
            reader=reader,
            log_path=Path(log_str),
            nodeids_path=Path(nodeids_str),
            remaining=len(wanted),
        )
        self._runners[mod_path] = runner
        return runner

    def pytest_runtest_protocol(
        self, item: pytest.Item, nextitem: pytest.Item | None
    ) -> bool | None:
        if item.get_closest_marker("tpu_test") is not None:
            return None
        mod_path = Path(item.path).resolve()
        if not _is_mk_path(mod_path, item.config):
            return None
        if self._check_inproc_8_cpu():
            return None

        runner = self._get_or_start_runner(item, mod_path)
        ihook = item.ihook
        ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
        try:
            raw_reports = runner.next_reports(item.nodeid)
        except BaseException:
            self._runners.pop(mod_path, None)
            runner.close(terminate=True)
            raise
        runner.remaining -= 1
        rc = 0
        crash_out = ""
        if raw_reports is None or runner.remaining <= 0:
            self._runners.pop(mod_path, None)
            rc, crash_out = runner.close(terminate=raw_reports is None)

        if raw_reports:
            for raw in raw_reports:
                ihook.pytest_runtest_logreport(report=_deserialize_report(item, raw))
        else:
            msg = (
                f"Megakernel 8-CPU-device subprocess exited early (rc={rc}) "
                f"before reporting {item.nodeid}:\n{crash_out[-4000:]}"
            )
            for when, outcome, lr in (
                ("setup", "passed", None),
                ("call", "failed", msg),
                ("teardown", "passed", None),
            ):
                ihook.pytest_runtest_logreport(
                    report=pytest.TestReport(
                        nodeid=item.nodeid,
                        location=item.location,
                        keywords=item.keywords,
                        outcome=outcome,  # type: ignore[arg-type]
                        longrepr=lr,
                        when=when,  # type: ignore[arg-type]
                    )
                )
        ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
        return True

    @pytest.hookimpl(trylast=True)
    def pytest_runtest_teardown(
        self, item: pytest.Item, nextitem: pytest.Item | None
    ) -> None:
        if not self._runners:
            _teardown_reclaim_cpu(item, nextitem)

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        for mod_path in list(self._runners):
            self._runners.pop(mod_path).close(terminate=True)


def register_megakernel_cpu_plugin(
    config: pytest.Config, root: Path | str | None = None
) -> None:
    """Register the 8-CPU isolation plugin and optionally opt `root` into it.

    Model megakernel test folders must opt in by passing `root=Path(__file__).parent`
    from their own `conftest.py`, ensuring the same conftest registers
    `_ChildStreamPlugin` inside the 8-CPU subprocess.
    """
    if root is not None:
        resolved_root = Path(root).resolve()
        if resolved_root != _DEFAULT_MK_ROOT:
            _opted_in_roots(config).add(resolved_root)
    config.addinivalue_line(
        "markers", "slow: multi-rank or large-batch CPU interpret tests"
    )
    config.addinivalue_line("markers", "golden: bit-exact golden hash regression tests")
    if os.environ.get(_ENV_ACTIVE) == "1":
        if not config.pluginmanager.has_plugin(_PLUGIN_NAME):
            _tune_cpu_malloc()
            config.pluginmanager.register(
                _ChildStreamPlugin(
                    os.environ[_ENV_NODEIDS], int(os.environ[_ENV_STREAM_FD])
                ),
                _PLUGIN_NAME,
            )
        return
    if _targets_only_megakernel(config) and not _xla_cpu_initialized():
        _tune_cpu_malloc()
        os.environ["XLA_FLAGS"] = _with_mk_xla_flags(os.environ.get("XLA_FLAGS", ""))
    if not config.pluginmanager.has_plugin(_PLUGIN_NAME):
        config.pluginmanager.register(_ParentIsolationPlugin(), _PLUGIN_NAME)


_BUSY_TPU_SUBSTRINGS = (
    "device or resource busy",
    "resource busy",
    "ebusy",
    "libtpu_lockfile",
    "already in use",
    "chips in use",
)
_ABSENT_TPU_SUBSTRINGS = (
    "unknown backend",
    "no platforms that are instances of tpu",
    "could not find any tpu",
    "no tpu devices",
    "failed to open libtpu",
    "not_found: tpu initialization failed",
)


def _is_busy_tpu_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in _BUSY_TPU_SUBSTRINGS)


def _is_absent_tpu_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in _ABSENT_TPU_SUBSTRINGS)


# A busy TPU (another process holds it) is waited for, then fails the test:
# a skip would let a green TPU lane hide that the test never ran.
_TPU_BUSY_WAIT_S = 120.0
_TPU_BUSY_FIRST_SLEEP_S = 2.0


def _probe_tpu_once() -> list[Any]:
    """Probe the TPU backend and device 0. Skips when JAX has no TPU backend;
    raises the busy `RuntimeError` for the caller to retry."""
    import jax
    import jax.numpy as jnp

    try:
        devs = list(jax.devices("tpu"))
    except RuntimeError as exc:
        if _is_absent_tpu_error(exc) and not _is_busy_tpu_error(exc):
            pytest.skip(f"JAX has no TPU backend: {exc}")
        raise
    if not devs:
        pytest.skip("JAX has no TPU devices")
    jax.device_put(jnp.zeros((1,), dtype=jnp.int32), devs[0]).block_until_ready()
    return devs


def _probe_tpu_devices() -> list[Any]:
    """Probe the TPU; skip when JAX has no TPU backend. A busy TPU is retried
    with backoff for up to `_TPU_BUSY_WAIT_S`, then fails with the reason."""
    from jax.extend import backend as jax_backend

    deadline = time.monotonic() + _TPU_BUSY_WAIT_S
    delay = _TPU_BUSY_FIRST_SLEEP_S
    while True:
        try:
            return _probe_tpu_once()
        except RuntimeError as exc:
            if not _is_busy_tpu_error(exc):
                raise
            left = deadline - time.monotonic()
            if left <= 0:
                pytest.fail(
                    f"TPU still busy after {_TPU_BUSY_WAIT_S:.0f}s: {exc}",
                    pytrace=False,
                )
            time.sleep(min(delay, left))
            delay *= 2
            # JAX caches a failed backend init: drop it so the retry
            # initializes the TPU backend again.
            jax_backend.clear_backends()


_tpu_probed: bool = False
_tpu_skip_reason: str | None = None
_tpu_fail_reason: str | None = None
_tpu_probe_error: Exception | None = None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item: pytest.Item) -> None:
    """Probe the TPU once per process on `tpu_test` items: skip without a TPU
    backend, fail when it stays busy."""
    global _tpu_probed, _tpu_skip_reason, _tpu_fail_reason, _tpu_probe_error
    if (
        item.get_closest_marker("tpu_test") is None
        or item.get_closest_marker("spawns_tpu_workers") is not None
    ):
        return
    if not _tpu_probed:
        _tpu_probed = True
        try:
            _probe_tpu_devices()
        except pytest.skip.Exception as exc:
            _tpu_skip_reason = str(exc) or "JAX has no TPU backend"
        except pytest.fail.Exception as exc:
            _tpu_fail_reason = str(exc) or "TPU busy"
        except Exception as exc:
            _tpu_probe_error = exc
    if _tpu_skip_reason is not None:
        pytest.skip(_tpu_skip_reason)
    if _tpu_fail_reason is not None:
        pytest.fail(_tpu_fail_reason, pytrace=False)
    if _tpu_probe_error is not None:
        raise _tpu_probe_error


def pytest_configure(config: pytest.Config) -> None:
    register_megakernel_cpu_plugin(config)


def conftest_opts_in_root(conftest_path: Path) -> bool:
    """Return True if `conftest_path` calls `register_megakernel_cpu_plugin` with a
    non-`None` `root` argument."""
    if not conftest_path.is_file():
        return False
    tree = ast.parse(
        conftest_path.read_text(encoding="utf-8"), filename=str(conftest_path)
    )
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_reg = (
            isinstance(func, ast.Name) and func.id == "register_megakernel_cpu_plugin"
        ) or (
            isinstance(func, ast.Attribute)
            and func.attr == "register_megakernel_cpu_plugin"
        )
        if not is_reg:
            continue
        root_arg: ast.expr | None = node.args[1] if len(node.args) >= 2 else None
        for kw in node.keywords:
            if kw.arg == "root":
                root_arg = kw.value
        if root_arg is not None and not (
            isinstance(root_arg, ast.Constant) and root_arg.value is None
        ):
            return True
    return False


def tpu_mesh(R: int) -> Any:
    """Return an `R`-device TPU `Mesh`; skips without a TPU backend, fails
    when the TPU stays busy."""
    import numpy as np
    from jax.sharding import Mesh

    devs = _probe_tpu_devices()
    if len(devs) < R:
        pytest.skip(f"Requires >= {R} TPU devices, found {len(devs)}")
    return Mesh(np.asarray(devs[:R]), ("tp",))


def host_device(fallback: Any) -> Any:
    """Prefer CPU for reference input construction when available, else `fallback`."""
    import jax

    try:
        cpu_devs = jax.devices("cpu")
    except RuntimeError:
        cpu_devs = []
    return cpu_devs[0] if cpu_devs else fallback


@pytest.fixture
def fake_ex() -> ExecSpec:
    return ExecSpec(B=4, T=1, R=2, ctx=256, tiles=TINY_TILES, interpret=True)
