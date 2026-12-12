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
"""API-server hook: build_app wrapping, launcher shapes and lifespan ordering."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import importlib
import json
import logging
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from vllm.config import DeviceConfig, VllmConfig
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser

from tests.telemetry.log_capture import captured_records
from vllm_torchtpu.telemetry import placement_emitter as emitter
from vllm_torchtpu.telemetry import placement_hook as hook

ARGS = SimpleNamespace()
MODEL_CONFIG = SimpleNamespace()


def build_app(args, supported_tasks=None, model_config=None):
    """Same shape as vllm.entrypoints.launchers.app.build_app at the pin."""
    return FastAPI()


def startup_publishes(app):
    seen = []
    with patch.object(hook, "publish_placement", seen.append), TestClient(app):
        pass
    return seen


def test_lifespan_runs_emitter_before_vllm_lifespan():
    events = []

    @contextlib.asynccontextmanager
    async def vllm_lifespan(app):
        events.append("vllm-startup")
        yield
        events.append("vllm-shutdown")

    def publish(vllm_config):
        events.append(("publish", vllm_config))

    wrapped = hook.wrap_build_app(lambda *a, **k: FastAPI(lifespan=vllm_lifespan))
    assert hook.wrap_build_app(wrapped) is wrapped
    app = wrapped(ARGS, ("generate",), MODEL_CONFIG)
    app.state.vllm_config = "config"
    with patch.object(hook, "publish_placement", publish), TestClient(app):
        pass
    assert events == [("publish", "config"), "vllm-startup", "vllm-shutdown"]


def test_api_server_shapes_are_hooked():
    wrapped = hook.wrap_build_app(build_app)
    for app in (
        wrapped(ARGS, ("generate",), MODEL_CONFIG),
        wrapped(ARGS, ("generate",), model_config=MODEL_CONFIG),
        wrapped(args=ARGS, supported_tasks=("generate",), model_config=MODEL_CONFIG),
    ):
        app.state.vllm_config = "config"
        assert startup_publishes(app) == ["config"]


def test_render_only_server_is_not_hooked():
    """`vllm launch render` builds build_app(args, ("render",)) with no model
    config; the lifespan must stay vLLM's own."""
    wrapped = hook.wrap_build_app(build_app)
    for app in (wrapped(ARGS, ("render",)), wrapped(ARGS)):
        assert startup_publishes(app) == []


def test_install_is_idempotent():
    app = FastAPI()
    hook.install_lifespan_hook(app)
    hook.install_lifespan_hook(app)
    app.state.vllm_config = "config"
    assert startup_publishes(app) == ["config"]


def test_registry_callback_retries_until_launcher_imported(monkeypatch):
    for name in hook._BUILD_APP_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(hook.envs, "VLLM_TPU_EMIT_PLACEMENT", True)
    assert hook._patch_api_server_placement_hook() is False

    entry = types.ModuleType(hook._BUILD_APP_MODULES[0])
    original = entry.build_app = build_app
    monkeypatch.setitem(sys.modules, entry.__name__, entry)
    assert hook._patch_api_server_placement_hook() is None
    assert entry.build_app.__wrapped__ is original
    wrapped = entry.build_app
    assert hook._patch_api_server_placement_hook() is False  # already wrapped
    assert entry.build_app is wrapped


def test_registry_callback_disabled_by_env(monkeypatch):
    entry = types.ModuleType(hook._BUILD_APP_MODULES[0])
    entry.build_app = build_app
    monkeypatch.setitem(sys.modules, entry.__name__, entry)
    monkeypatch.setattr(hook.envs, "VLLM_TPU_EMIT_PLACEMENT", False)
    assert hook._patch_api_server_placement_hook() is None
    assert not hasattr(entry.build_app, "__wrapped__")


# The tests below run the pinned vLLM's own launcher code, so a move, rename or
# re-signature at a pin bump fails here instead of silently ending the output.


@pytest.fixture
def pinned_launcher_modules(monkeypatch):
    """The real modules the hook patches; `build_app` is restored afterwards.

    So are the levels of the root logger and its handlers: building vLLM's app
    imports `model_hosting_container_standards`, which raises them to ERROR
    on import, and the tests that follow must still see warnings.
    """
    root = logging.getLogger()
    levels = [(root, root.level)] + [(h, h.level) for h in root.handlers]
    modules = [importlib.import_module(name) for name in hook._BUILD_APP_MODULES]
    for mod in modules:
        monkeypatch.setattr(mod, "build_app", mod.build_app)
    yield modules
    for obj, level in levels:
        obj.setLevel(level)


def serve_args():
    """`vllm serve` defaults from vLLM's own parser.

    The parser instantiates the default configs, and a CPU test pod has no
    "tpu" torch device, so device detection is pinned to cpu while it runs.
    """
    with patch.object(current_platform, "device_type", "cpu"):
        parser = make_arg_parser(FlexibleArgumentParser())
        return parser.parse_args(["--model", "stub"])


async def run_lifespan_instead_of_serving(app, **_):
    """Stand-in for the launcher's `serve_http`: one lifespan cycle, no socket."""
    async with app.router.lifespan_context(app):
        pass
    served = asyncio.get_running_loop().create_future()
    served.set_result(None)
    return served


def stub_engine():
    """The pinned `EngineClient` interface around a real `VllmConfig`."""
    engine = create_autospec(EngineClient, instance=True)
    for name in EngineClient.__annotations__:
        setattr(engine, name, MagicMock(name=name))
    engine.vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    engine.get_supported_tasks.return_value = ("generate",)
    return engine


def lines_published_by(launcher_module, launch):
    """Run a pinned launcher coroutine up to serving; return what was logged."""
    with (
        patch.object(launcher_module, "serve_http", run_lifespan_instead_of_serving),
        captured_records(emitter.logger) as records,
    ):
        try:
            asyncio.run(launch(serve_args()))
        finally:
            # vLLM's lifespan freezes the GC heap for serving; the test
            # process must not stay frozen for the tests that follow.
            gc.unfreeze()
    return [json.loads(r.getMessage().split(" ", 1)[1]) for r in records]


def test_pinned_api_server_launcher_publishes_the_engine_config(
    monkeypatch, pinned_launcher_modules
):
    """vLLM's `build_and_serve` (its `build_app` call, `init_app_state` and
    lifespan) with the patch applied as the registry applies it."""
    monkeypatch.setattr(hook.envs, "VLLM_TPU_EMIT_PLACEMENT", True)
    assert hook._patch_api_server_placement_hook() is None
    for mod in pinned_launcher_modules:
        assert getattr(mod.build_app, hook._HOOK_MARK, False), mod.__name__

    entry = importlib.import_module("vllm.entrypoints.launchers.api_server.entry")
    engine = stub_engine()
    published = lines_published_by(
        entry, lambda args: entry.build_and_serve(engine, "stub", None, args)
    )
    summary = emitter.parallel_summary(engine.vllm_config.parallel_config)
    assert published == [{"parallel": summary.to_dict()}]


def test_pinned_api_server_launcher_is_untouched_when_off(
    monkeypatch, pinned_launcher_modules
):
    originals = [mod.build_app for mod in pinned_launcher_modules]
    monkeypatch.setattr(hook.envs, "VLLM_TPU_EMIT_PLACEMENT", False)
    assert hook._patch_api_server_placement_hook() is None
    assert [mod.build_app for mod in pinned_launcher_modules] == originals

    entry = importlib.import_module("vllm.entrypoints.launchers.api_server.entry")
    engine = stub_engine()
    published = lines_published_by(
        entry, lambda args: entry.build_and_serve(engine, "stub", None, args)
    )
    assert published == []


def test_pinned_render_launcher_publishes_nothing(monkeypatch, pinned_launcher_modules):
    """vLLM's `build_and_serve_renderer` (`vllm launch render`) with the patch
    applied: the server starts and nothing is published."""
    monkeypatch.setattr(hook.envs, "VLLM_TPU_EMIT_PLACEMENT", True)
    assert hook._patch_api_server_placement_hook() is None

    async def render_state_without_tokenizer(vllm_config, state, args):
        """`init_render_app_state` loads a tokenizer; this keeps the two
        things it sets that matter here."""
        state.vllm_config = vllm_config
        state.log_stats = False

    render = importlib.import_module("vllm.entrypoints.launchers.render.entry")
    monkeypatch.setattr(render, "init_render_app_state", render_state_without_tokenizer)
    published = lines_published_by(
        render,
        lambda args: render.build_and_serve_renderer(MagicMock(), "stub", None, args),
    )
    assert published == []
