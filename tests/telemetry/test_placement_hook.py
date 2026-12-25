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
"""API-server hook: the switch, launcher call shapes and lifespan ordering."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.launcher_test_utils import pinned_launcher_modules, run_launcher, stub_engine
from tests.log_capture import captured_records
from vllm_torchtpu import patch_registry
from vllm_torchtpu.additional_config_flags import EMIT_PLACEMENT_KEY
from vllm_torchtpu.platforms import build_app_patch
from vllm_torchtpu.telemetry import placement_emitter as emitter
from vllm_torchtpu.telemetry import placement_hook as hook

ARGS = SimpleNamespace()
MODEL_CONFIG = SimpleNamespace()
ON = SimpleNamespace(additional_config={EMIT_PLACEMENT_KEY: True})


def build_app(args, supported_tasks=None, model_config=None):
    """Same shape as vllm.entrypoints.launchers.app.build_app at the pin."""
    return FastAPI()


def startup_publishes(app):
    seen = []

    def publish(engine_client, vllm_config):
        seen.append((engine_client, vllm_config))

    with patch.object(hook, "publish_placement", publish), TestClient(app):
        pass
    return seen


@pytest.fixture
def launcher_modules():
    with pinned_launcher_modules() as modules:
        yield modules


def isolate_registry_entry(monkeypatch):
    """Leaves only this patch in a fresh registry; building a ``VllmConfig`` runs it."""
    entries = [
        entry
        for entry in patch_registry.PATCHES
        if entry.target.endswith(":_patch_api_server_placement_hook")
    ]
    monkeypatch.setattr(patch_registry, "PATCHES", tuple(entries))
    monkeypatch.setattr(patch_registry, "_applied", set())


def apply_registry_entry(vllm_config):
    """Runs this patch through the registry, as platform activation does."""
    patch_registry.apply("platform_activation", vllm_config=vllm_config)


def published_by_api_server(engine):
    entry = importlib.import_module("vllm.entrypoints.launchers.api_server.entry")
    with captured_records(emitter.logger) as records:
        run_launcher(
            entry, lambda args: entry.build_and_serve(engine, "stub", None, args)
        )
    return [json.loads(r.getMessage().split(" ", 1)[1]) for r in records]


def test_lifespan_runs_emitter_before_vllm_lifespan():
    events = []

    @contextlib.asynccontextmanager
    async def vllm_lifespan(app):
        events.append("vllm-startup")
        yield
        events.append("vllm-shutdown")

    def publish(engine_client, vllm_config):
        events.append(("publish", engine_client, vllm_config))

    wrapped = hook.with_placement(lambda *a, **k: FastAPI(lifespan=vllm_lifespan))
    app = wrapped(ARGS, ("generate",), MODEL_CONFIG)
    app.state.engine_client, app.state.vllm_config = "client", "config"
    with patch.object(hook, "publish_placement", publish), TestClient(app):
        pass
    assert events == [("publish", "client", "config"), "vllm-startup", "vllm-shutdown"]


def test_lifespan_passes_on_the_state_of_vllm_lifespan():
    @contextlib.asynccontextmanager
    async def vllm_lifespan(app):
        yield {"from_vllm": 1}

    app = hook.with_placement(lambda *a, **k: FastAPI(lifespan=vllm_lifespan))(
        ARGS, ("generate",), MODEL_CONFIG
    )
    app.state.engine_client, app.state.vllm_config = "client", "config"

    async def started_state():
        async with app.router.lifespan_context(app) as state:
            return state

    with patch.object(hook, "publish_placement", lambda *_: None):
        assert asyncio.run(started_state()) == {"from_vllm": 1}


def test_api_server_shapes_are_hooked():
    wrapped = hook.with_placement(build_app)
    for app in (
        wrapped(ARGS, ("generate",), MODEL_CONFIG),
        wrapped(ARGS, ("generate",), model_config=MODEL_CONFIG),
        wrapped(args=ARGS, supported_tasks=("generate",), model_config=MODEL_CONFIG),
    ):
        app.state.engine_client, app.state.vllm_config = "client", "config"
        assert startup_publishes(app) == [("client", "config")]


def test_render_only_shape_is_not_hooked():
    wrapped = hook.with_placement(build_app)
    for app in (wrapped(ARGS, ("render",)), wrapped(ARGS)):
        assert startup_publishes(app) == []


def test_callback_waits_for_a_launcher_module(monkeypatch):
    for name in build_app_patch._BUILD_APP_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    assert hook._patch_api_server_placement_hook(vllm_config=ON) is False


def test_pinned_api_server_launcher_publishes_the_engine_config(
    monkeypatch, launcher_modules, published_series
):
    isolate_registry_entry(monkeypatch)
    engine = stub_engine(**{EMIT_PLACEMENT_KEY: True})
    apply_registry_entry(engine.vllm_config)

    summary = emitter.parallel_summary(engine.vllm_config.parallel_config).to_dict()
    assert published_by_api_server(engine) == [{"parallel": summary}]
    assert published_series("vllm:parallel_config_info") == [
        ({"engine": "0", **{name: str(v) for name, v in summary.items()}}, 1.0)
    ]


@pytest.mark.parametrize("additional_config", [{}, {EMIT_PLACEMENT_KEY: False}])
def test_pinned_api_server_launcher_is_untouched_when_off(
    monkeypatch, launcher_modules, additional_config, published_series
):
    originals = [module.build_app for module in launcher_modules]
    isolate_registry_entry(monkeypatch)
    engine = stub_engine(**additional_config)
    apply_registry_entry(engine.vllm_config)

    assert [module.build_app for module in launcher_modules] == originals
    assert published_by_api_server(engine) == []
    assert published_series("vllm:parallel_config_info") == []


def test_pinned_render_launcher_publishes_nothing(
    monkeypatch, launcher_modules, published_series
):
    isolate_registry_entry(monkeypatch)
    engine = stub_engine(**{EMIT_PLACEMENT_KEY: True})
    apply_registry_entry(engine.vllm_config)

    async def render_state_without_tokenizer(vllm_config, state, args):
        """`init_render_app_state` also loads a tokenizer."""
        state.vllm_config = vllm_config
        state.log_stats = False

    render = importlib.import_module("vllm.entrypoints.launchers.render.entry")
    monkeypatch.setattr(render, "init_render_app_state", render_state_without_tokenizer)
    # A render module imported after platform activation binds the wrapped one.
    wrapped = importlib.import_module("vllm.entrypoints.launchers.app").build_app
    assert getattr(wrapped, hook._HOOK_MARK, False)
    monkeypatch.setattr(render, "build_app", wrapped)
    with captured_records(emitter.logger) as records:
        run_launcher(
            render,
            lambda args: render.build_and_serve_renderer(
                MagicMock(), "stub", None, args
            ),
        )
    assert records == []
    assert published_series("vllm:parallel_config_info") == []
