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
"""Runs the placement emitter in the API server's lifespan startup."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.additional_config_flags import additional_config_bool
from vllm_torchtpu.additional_config_sections import EMIT_PLACEMENT_KEY
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.platforms.build_app_patch import wrap_build_app
from vllm_torchtpu.telemetry.placement_emitter import publish_placement

if TYPE_CHECKING:
    from fastapi import FastAPI
    from vllm.config import VllmConfig

logger = init_logger(__name__)

_HOOK_MARK = "_rank_placement_hook"


def with_placement(build_app: Callable[..., FastAPI]) -> Callable[..., FastAPI]:
    """Returns ``build_app`` whose apps publish at startup, except render-only ones."""

    def build_app_with_placement(*args: Any, **kwargs: Any) -> FastAPI:
        app = build_app(*args, **kwargs)
        model_config = kwargs.get("model_config", args[2] if len(args) > 2 else None)
        if model_config is not None:
            publish_at_startup(app)
        return app

    return build_app_with_placement


def publish_at_startup(app: FastAPI) -> None:
    """Publishes before vLLM's own lifespan, once ``init_app_state`` has run."""
    inner = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan_with_placement(app_: FastAPI) -> AsyncIterator[Any]:
        publish_placement(app_.state.vllm_config)
        async with inner(app_) as state:
            yield state

    app.router.lifespan_context = lifespan_with_placement


def _patch_api_server_placement_hook(
    vllm_config: VllmConfig | None = None,
) -> bool | None:
    """Patch-registry callback; ``False`` until a launcher module is loaded."""
    if not additional_config_bool(vllm_config, EMIT_PLACEMENT_KEY):
        return None
    if not wrap_build_app(_HOOK_MARK, with_placement):
        return False
    logger.info("Applied TPU patch: placement emitter (%s).", EMIT_PLACEMENT_KEY)
    return None
