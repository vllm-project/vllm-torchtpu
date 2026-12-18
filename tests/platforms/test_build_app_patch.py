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
"""The shared ``build_app`` wrapper and the kernel-reload endpoint that uses it."""

from __future__ import annotations

import importlib
import sys
import types

import httpx
import pytest
from fastapi import FastAPI

from tests.launcher_test_utils import pinned_launcher_modules, run_launcher, stub_engine
from vllm_torchtpu.platforms import build_app_patch, tpu_platform


def build_app(*args, **kwargs):
    return FastAPI()


def tagging(tag):
    """A patch that records ``tag`` on every app ``build_app`` returns."""

    def wrap(inner):
        def build_app_with_tag(*args, **kwargs):
            app = inner(*args, **kwargs)
            app.state.tags = [*getattr(app.state, "tags", []), tag]
            return app

        return build_app_with_tag

    return wrap


@pytest.fixture
def fake_launcher(monkeypatch):
    """Two launcher modules that bind one ``build_app``; the third is not loaded."""
    for name in build_app_patch._BUILD_APP_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    modules = [
        types.ModuleType(name) for name in build_app_patch._BUILD_APP_MODULES[:2]
    ]
    for module in modules:
        module.build_app = build_app
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return modules


@pytest.fixture
def launcher_modules():
    with pinned_launcher_modules() as modules:
        yield modules


def test_waits_for_a_launcher_module(monkeypatch):
    for name in build_app_patch._BUILD_APP_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    assert build_app_patch.wrap_build_app("_a", tagging("a")) is False


def test_wraps_every_loaded_binding_once_per_patch(fake_launcher):
    assert build_app_patch.wrap_build_app("_a", tagging("a")) is True
    wrapped = [module.build_app for module in fake_launcher]
    assert [w.__wrapped__ for w in wrapped] == [build_app, build_app]
    assert [w().state.tags for w in wrapped] == [["a"], ["a"]]

    assert build_app_patch.wrap_build_app("_a", tagging("a")) is True
    assert [module.build_app for module in fake_launcher] == wrapped


def test_a_second_patch_stacks_on_the_first(fake_launcher):
    build_app_patch.wrap_build_app("_a", tagging("a"))
    build_app_patch.wrap_build_app("_b", tagging("b"))
    stacked = [module.build_app for module in fake_launcher]
    assert [w().state.tags for w in stacked] == [["a", "b"], ["a", "b"]]

    build_app_patch.wrap_build_app("_a", tagging("a"))
    assert [module.build_app for module in fake_launcher] == stacked


def test_a_launcher_module_without_build_app_raises(fake_launcher):
    del fake_launcher[0].build_app
    with pytest.raises(AttributeError, match="build_app"):
        build_app_patch.wrap_build_app("_a", tagging("a"))


def reload_kernel_through_the_api_server(engine):
    """Posts to ``/reload_kernel`` while vLLM's ``build_and_serve`` serves."""
    entry = importlib.import_module("vllm.entrypoints.launchers.api_server.entry")
    responses = []

    async def post(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://api") as api:
            body = {"modules": ["kernels.a"]}
            responses.append(await api.post("/reload_kernel", json=body))

    run_launcher(
        entry, lambda args: entry.build_and_serve(engine, "stub", None, args), post
    )
    (response,) = responses
    return response


def test_kernel_reload_endpoint_is_on_the_app_the_pinned_launcher_serves(
    monkeypatch, launcher_modules
):
    monkeypatch.setenv("TPU_KERNEL_ITER_MODE", "1")
    assert tpu_platform._patch_api_server_kernel_reload_endpoint() is None

    engine = stub_engine()
    engine.collective_rpc.return_value = ["reloaded"]
    response = reload_kernel_through_the_api_server(engine)

    assert (response.status_code, response.json()) == (200, {"results": ["reloaded"]})
    engine.collective_rpc.assert_awaited_once_with(
        "reload_kernels", timeout=1800, kwargs={"modules": ["kernels.a"]}
    )


def test_kernel_reload_endpoint_is_absent_outside_kernel_iteration_mode(
    monkeypatch, launcher_modules
):
    monkeypatch.setenv("TPU_KERNEL_ITER_MODE", "0")
    assert tpu_platform._patch_api_server_kernel_reload_endpoint() is None

    assert reload_kernel_through_the_api_server(stub_engine()).status_code == 404


def test_kernel_reload_patch_waits_for_a_launcher_module(monkeypatch):
    for name in build_app_patch._BUILD_APP_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("TPU_KERNEL_ITER_MODE", "1")
    assert tpu_platform._patch_api_server_kernel_reload_endpoint() is False
