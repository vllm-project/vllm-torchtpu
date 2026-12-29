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
"""The Qwen3-VL family's runner hooks, for its opt-in TPU features."""

from collections.abc import Callable, Sequence
from typing import Any

from vllm_torchtpu import additional_config_flags
from vllm_torchtpu.runner.model_adapters import ModelHooks


class Qwen3VLHooks(ModelHooks):
    def __init__(self, installs: Sequence[Callable[[Any], None]]) -> None:
        self.installs = installs

    def on_load(self, runner: Any) -> None:
        for install in self.installs:
            install(runner.model)

    def profile_in_warmup(self, runner: Any) -> bool:
        # The sequence-parallel side needs more HBM than the TP side a compile
        # outside a warmup takes: Cosmos3-Super ran out of it in warmup.
        return additional_config_flags.additional_config_bool(
            runner.vllm_config, additional_config_flags.SEQUENCE_PARALLEL_PREFILL_KEY
        )


def make(runner: Any) -> ModelHooks | None:
    """The hooks when a feature needs them, else None. They act only at load
    and warmup, so the megakernel still serves the steps it qualifies for
    (`megakernel.adapter.guards`)."""
    from vllm_torchtpu.models.qwen3_vl import (
        sequence_parallel_prefill,
        sequence_parallel_vision,
    )

    installs = [
        module.install
        for key, module in (
            (
                additional_config_flags.SEQUENCE_PARALLEL_PREFILL_KEY,
                sequence_parallel_prefill,
            ),
            (
                additional_config_flags.SEQUENCE_PARALLEL_VISION_KEY,
                sequence_parallel_vision,
            ),
        )
        if additional_config_flags.additional_config_bool(runner.vllm_config, key)
    ]
    return Qwen3VLHooks(installs) if installs else None
