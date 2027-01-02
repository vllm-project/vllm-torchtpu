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
"""Runs vLLM's pinned API-server launchers on CPU, with no socket and no engine."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import importlib
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

from vllm.config import DeviceConfig, VllmConfig
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser

from vllm_torchtpu.platforms import build_app_patch


@contextlib.contextmanager
def pinned_launcher_modules():
    """Yields the patched launcher modules; restores ``build_app`` and log levels."""
    # Importing vLLM's launcher raises the root logger and its handlers to ERROR.
    root = logging.getLogger()
    levels = [(root, root.level)] + [(h, h.level) for h in root.handlers]
    names = build_app_patch._BUILD_APP_MODULES
    modules = [importlib.import_module(name) for name in names]
    originals = [module.build_app for module in modules]
    try:
        yield modules
    finally:
        for module, original in zip(modules, originals, strict=True):
            module.build_app = original
        for obj, level in levels:
            obj.setLevel(level)


def stub_engine(**additional_config):
    """The pinned ``EngineClient`` interface around a real ``VllmConfig``."""
    engine = create_autospec(EngineClient, instance=True)
    for name in EngineClient.__annotations__:
        setattr(engine, name, MagicMock(name=name))
    engine.vllm_config = VllmConfig(
        device_config=DeviceConfig(device="cpu"), additional_config=additional_config
    )
    # Not in the protocol: the API server's client is an ``AsyncLLM``, whose core
    # client lists the engines it manages by data-parallel rank.
    engine.engine_core = SimpleNamespace(engine_ranks_managed=[0])
    engine.get_supported_tasks.return_value = ("generate",)
    return engine


def run_launcher(launcher_module, launch, while_serving=None):
    """Runs a pinned launcher coroutine, with ``while_serving(app)`` in its lifespan."""

    async def lifespan_instead_of_serving(app, **_):
        async with app.router.lifespan_context(app):
            if while_serving is not None:
                await while_serving(app)
        served = asyncio.get_running_loop().create_future()
        served.set_result(None)
        return served

    # The parser builds the default configs, and a CPU pod has no "tpu" device.
    with patch.object(current_platform, "device_type", "cpu"):
        args = make_arg_parser(FlexibleArgumentParser()).parse_args(["--model", "stub"])
    with patch.object(launcher_module, "serve_http", lifespan_instead_of_serving):
        try:
            asyncio.run(launch(args))
        finally:
            # vLLM's lifespan freezes the GC heap for serving.
            gc.unfreeze()
