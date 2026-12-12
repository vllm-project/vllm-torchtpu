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
"""Serve a DSV41 execution mode to test configs that carry no policy."""

from vllm_torchtpu.models.deepseek_v41.experimental.config import (
    DeepseekV41Config,
    ExecutionMode,
)


def default_execution(ced: bool) -> classmethod:
    """A `DeepseekV41Config.from_vllm_config` under which a config without
    `additional_config["deepseek_v41"]` runs CED (`ced`) or full execution."""
    original = DeepseekV41Config.__dict__["from_vllm_config"].__func__

    def from_vllm_config(cls, config):
        additional = getattr(config, "additional_config", None)
        if isinstance(additional, dict) and "deepseek_v41" not in additional:
            return cls(execution=ExecutionMode.CED if ced else ExecutionMode.FULL)
        return original(cls, config)

    return classmethod(from_vllm_config)
