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
"""envs_freeze.freeze_reads: after the call, the first read of a variable is
kept as a module attribute; values stay lazy."""

import types

import pytest

from vllm_torchtpu.envs_freeze import freeze_reads


def _env_module():
    calls = []

    def parser(name, value):
        def parse():
            calls.append(name)
            return value()

        return parse

    module = types.ModuleType("fake_envs")
    module.environment_variables = {
        "A": parser("A", lambda: 1),
        "BAD": parser("BAD", lambda: int("x")),
    }

    def __getattr__(name):
        if name in module.environment_variables:
            return module.environment_variables[name]()
        raise AttributeError(name)

    module.__getattr__ = __getattr__
    return module, calls


def test_reads_parse_every_time_before_freeze(monkeypatch):
    module, calls = _env_module()
    assert module.A == 1 and module.A == 1
    assert calls == ["A", "A"]
    assert "A" not in module.__dict__


def test_freeze_keeps_the_first_read(monkeypatch):
    module, calls = _env_module()
    freeze_reads(module)
    assert calls == []  # nothing parsed at freeze time
    assert module.A == 1 and module.A == 1
    assert calls == ["A"]
    assert module.__dict__["A"] == 1
    with pytest.raises(ValueError):
        _ = module.BAD  # still raises where it raised before
    with pytest.raises(AttributeError):
        _ = module.MISSING
    getattr_after = module.__dict__["__getattr__"]
    freeze_reads(module)  # idempotent
    assert module.__dict__["__getattr__"] is getattr_after


def test_freeze_reads_defaults_to_the_real_envs(monkeypatch):
    """The worker's call form: no module, so `vllm_torchtpu.envs`."""
    from vllm_torchtpu import envs

    name = "PYTHON_TRACER_LEVEL"
    assert name in envs.environment_variables and name not in envs.__dict__
    # Restored after the test, with the kept attribute dropped.
    monkeypatch.setitem(envs.__dict__, "__getattr__", envs.__dict__["__getattr__"])
    monkeypatch.setenv(name, "3")
    try:
        freeze_reads()
        assert name not in envs.__dict__  # still lazy
        assert envs.PYTHON_TRACER_LEVEL == 3
        monkeypatch.setenv(name, "0")
        assert envs.PYTHON_TRACER_LEVEL == 3  # kept
        assert envs.__dict__[name] == 3
    finally:
        envs.__dict__.pop(name, None)
