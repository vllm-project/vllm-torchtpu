# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The megakernel CPU tests (``cpu_test``) run on eight CPU devices.

They run the kernels in Pallas interpret mode over the eight ranks of one
v7x host, so they need JAX on the CPU platform with eight host devices, both
fixed when JAX initializes. A session started with ``JAX_PLATFORMS=cpu`` that
targets only this directory (``JAX_PLATFORMS=cpu pytest tests/megakernel``)
gets the device count here and runs them in place. Any other session (a TPU
host, or one that also runs tests expecting one CPU device) runs each
module's CPU tests in one child pytest with that environment and reports
their results as its own. The device tests always run in the session.

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``tests/megakernel/conftest.py``, without the declarative library's fixture.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent
_DEVICE_COUNT = "--xla_force_host_platform_device_count"
_CPU_FLAGS = (f"{_DEVICE_COUNT}=8", "--xla_llvm_disable_expensive_passes=true")
# Set in a child: the file listing its test ids, and the file it reports to.
_CHILD_TESTS = "_MEGAKERNEL_CPU_CHILD_TESTS"
_CHILD_REPORTS = "_MEGAKERNEL_CPU_CHILD_REPORTS"

_config: pytest.Config | None = None
# Replayed reports by module, then by test id.
_reports: dict[Path, dict[str, list[pytest.TestReport]]] = {}


def _cpu_env(environ: dict[str, str]) -> dict[str, str]:
    env = dict(environ, JAX_PLATFORMS="cpu")
    flags = env.get("XLA_FLAGS", "").split()
    for flag in _CPU_FLAGS:
        name = flag.split("=")[0]
        flags = [f for f in flags if f.split("=")[0] != name] + [flag]
    env["XLA_FLAGS"] = " ".join(flags)
    return env


def _in_place() -> bool:
    return (
        os.environ.get("JAX_PLATFORMS") == "cpu"
        and _CPU_FLAGS[0] in os.environ.get("XLA_FLAGS", "").split()
    )


def _jax_initialized() -> bool:
    xla_bridge = sys.modules.get("jax._src.xla_bridge")
    return bool(getattr(xla_bridge, "_backends", None))


def _targets_only_this_directory(config: pytest.Config) -> bool:
    cwd = Path(config.invocation_params.dir)
    paths = [(cwd / arg.split("::")[0]).resolve() for arg in config.args]
    return bool(paths) and all(p == _ROOT or _ROOT in p.parents for p in paths)


def _is_cpu_test(item: pytest.Item) -> bool:
    path = Path(item.path).resolve()
    return _ROOT in path.parents and item.get_closest_marker("cpu_test") is not None


def pytest_configure(config: pytest.Config) -> None:
    global _config
    _config = config
    if (
        os.environ.get("JAX_PLATFORMS") == "cpu"
        and _targets_only_this_directory(config)
        and not _jax_initialized()
    ):
        os.environ.update(_cpu_env(dict(os.environ)))


# -- in a child ------------------------------------------------------------------


def pytest_collection_modifyitems(config: pytest.Config, items: list) -> None:
    if _CHILD_TESTS not in os.environ:
        return
    wanted = set(json.loads(Path(os.environ[_CHILD_TESTS]).read_text()))
    deselected = [item for item in items if item.nodeid not in wanted]
    items[:] = [item for item in items if item.nodeid in wanted]
    config.hook.pytest_deselected(items=deselected)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if _CHILD_REPORTS not in os.environ:
        return
    assert _config is not None
    data = _config.hook.pytest_report_to_serializable(config=_config, report=report)
    with open(os.environ[_CHILD_REPORTS], "a", encoding="utf-8") as out:
        out.write(json.dumps(data) + "\n")


# -- in the session ------------------------------------------------------------------


def _run_module(item: pytest.Item) -> dict[str, list[pytest.TestReport]]:
    """Run the CPU tests of ``item``'s module that the session selected in a
    child pytest on eight CPU devices; their reports by test id."""
    module = Path(item.path).resolve()
    tests = [
        other.nodeid
        for other in item.session.items
        if Path(other.path).resolve() == module and _is_cpu_test(other)
    ]
    config = item.config
    with tempfile.TemporaryDirectory(prefix="megakernel_cpu_") as tmp:
        listing, reports = Path(tmp, "tests.json"), Path(tmp, "reports.jsonl")
        listing.write_text(json.dumps(tests))
        env = _cpu_env(dict(os.environ))
        env.update({_CHILD_TESTS: str(listing), _CHILD_REPORTS: str(reports)})
        child = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                f"--rootdir={config.rootpath}",
                str(module),
            ],
            cwd=config.invocation_params.dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lines = reports.read_text().splitlines() if reports.exists() else []
    by_test: dict[str, list[pytest.TestReport]] = {}
    for line in lines:
        report = config.hook.pytest_report_from_serializable(
            config=config, data=json.loads(line)
        )
        if isinstance(report.longrepr, list):  # a skip's (path, line, reason)
            report.longrepr = tuple(report.longrepr)
        by_test.setdefault(report.nodeid, []).append(report)
    for nodeid in tests:
        if nodeid not in by_test:
            by_test[nodeid] = [
                pytest.TestReport(
                    nodeid=nodeid,
                    location=item.location,
                    keywords={},
                    outcome="failed",
                    longrepr=f"the CPU child pytest (exit {child.returncode}) did "
                    f"not report this test:\n{child.stdout[-4000:]}",
                    when="call",
                )
            ]
    return by_test


def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None):
    if _in_place() or not _is_cpu_test(item):
        return None
    module = Path(item.path).resolve()
    if module not in _reports:
        _reports[module] = _run_module(item)
    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
    for report in _reports[module].pop(item.nodeid):
        item.ihook.pytest_runtest_logreport(report=report)
    # The session never set this item up, but an earlier device test may have
    # set up its module: tear down what ``nextitem`` does not share, as the
    # teardown phase of a test run in the session does.
    item.session._setupstate.teardown_exact(nextitem)
    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True
