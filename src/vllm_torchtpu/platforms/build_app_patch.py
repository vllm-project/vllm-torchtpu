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
"""Wraps vLLM's ``build_app`` for patches that extend the API-server app."""

from __future__ import annotations

import contextlib
import functools
import sys
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import FastAPI

    BuildApp = Callable[..., FastAPI]

# ``from ..app import build_app`` binds the name in each importer, so replacing
# it in one module does not reach the others. The launcher calls one of them.
_BUILD_APP_MODULES: tuple[str, ...] = (
    "vllm.entrypoints.launchers.api_server.entry",
    "vllm.entrypoints.launchers.app",
    "vllm.entrypoints.openai.api_server",
)


def wrap_build_app(mark: str, wrap: Callable[[BuildApp], BuildApp]) -> bool:
    """Wraps loaded ``build_app`` once per ``mark``; ``False`` if none is loaded."""
    modules = [sys.modules[name] for name in _BUILD_APP_MODULES if name in sys.modules]
    for module in modules:
        build_app = module.build_app
        if getattr(build_app, mark, False):
            continue
        wrapped = functools.wraps(build_app)(wrap(build_app))
        setattr(wrapped, mark, True)
        # Every module listed above defines it; ``ModuleType`` declares none.
        # pyrefly: ignore[missing-attribute]
        module.build_app = wrapped
    return bool(modules)


def prepend_lifespan_startup(
    app: FastAPI, on_startup: Callable[[FastAPI], None]
) -> None:
    """Runs ``on_startup(app)`` before ``app``'s existing lifespan context."""
    inner = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan_with_hook(app_: FastAPI) -> AsyncIterator[Any]:
        on_startup(app_)
        async with inner(app_) as state:
            yield state

    app.router.lifespan_context = lifespan_with_hook
