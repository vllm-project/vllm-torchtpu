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
"""Unit tests for the per-module XLA:CPU memory reclaim in tests/cpu_memory.py."""

import sys
import types

import pytest

from tests import cpu_memory


def _install_fake_jax(
    monkeypatch: pytest.MonkeyPatch, backends: dict[str, object] | None
) -> dict[str, int]:
    """Puts a stand-in `jax` in sys.modules whose initialized backends are
    `backends` (None: not initialized yet); returns its call counts."""
    calls = {"clear_caches": 0, "backends": 0}
    jax = types.ModuleType("jax")
    src = types.ModuleType("jax._src")
    xla_bridge = types.ModuleType("jax._src.xla_bridge")

    def clear_caches() -> None:
        calls["clear_caches"] += 1

    def get_backends() -> dict[str, object]:
        calls["backends"] += 1
        assert backends is not None, "backends() initializes the backends"
        return backends

    jax._src = src
    src.xla_bridge = xla_bridge
    jax.clear_caches = clear_caches
    xla_bridge.backends_are_initialized = lambda: backends is not None
    xla_bridge.backends = get_backends
    for module in (jax, src, xla_bridge):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


@pytest.fixture
def trim_calls(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    calls: list[None] = []
    monkeypatch.setattr(cpu_memory, "_glibc_malloc_trim", lambda: calls.append(None))
    return calls


def test_reclaim_clears_caches_and_trims_when_cpu_is_the_only_backend(
    monkeypatch: pytest.MonkeyPatch, trim_calls: list[None]
) -> None:
    calls = _install_fake_jax(monkeypatch, {"cpu": object()})

    cpu_memory._reclaim_cpu_jax_memory()

    assert calls["clear_caches"] == 1
    assert len(trim_calls) == 1


@pytest.mark.parametrize(
    "platforms",
    [("cpu", "tpu"), ("tpu",), ("cpu", "proxy")],
    ids=["cpu+tpu", "tpu", "cpu+proxy"],
)
def test_reclaim_keeps_caches_with_a_non_cpu_backend(
    monkeypatch: pytest.MonkeyPatch,
    trim_calls: list[None],
    platforms: tuple[str, ...],
) -> None:
    calls = _install_fake_jax(monkeypatch, {name: object() for name in platforms})

    cpu_memory._reclaim_cpu_jax_memory()

    assert calls == {"clear_caches": 0, "backends": 1}
    assert trim_calls == []


def test_reclaim_does_not_initialize_backends(
    monkeypatch: pytest.MonkeyPatch, trim_calls: list[None]
) -> None:
    calls = _install_fake_jax(monkeypatch, None)

    cpu_memory._reclaim_cpu_jax_memory()

    assert calls == {"clear_caches": 0, "backends": 0}
    assert trim_calls == []


def test_reclaim_does_not_import_jax(
    monkeypatch: pytest.MonkeyPatch, trim_calls: list[None]
) -> None:
    monkeypatch.delitem(sys.modules, "jax", raising=False)

    cpu_memory._reclaim_cpu_jax_memory()

    assert "jax" not in sys.modules
    assert trim_calls == []
