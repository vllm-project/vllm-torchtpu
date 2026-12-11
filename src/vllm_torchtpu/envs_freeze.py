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
"""Keep env reads once a process has finished setting its environment.

Off by default; a model directory turns it on for the worker (model_features
``envs_freeze``), which calls `freeze_reads` last in its warmup.

`envs` parses a variable on every attribute read (module ``__getattr__``), and
hot host paths read some of them every step. After `freeze_reads`, the first
read of a variable stores its value as a module attribute, so later reads
never reach ``__getattr__``. Values are still computed lazily, on the same read
that computed them before: a variable that is never read is never parsed, and
a malformed value raises where it raised before.

TODO(DRZDONG): keep one way to cache env reads (this module or
`envs.enable_envs_cache`, which nothing in src/ calls) once the Qwen3.8 A/B
proves this one; remove the other.
"""

from types import ModuleType
from typing import Any


def freeze_reads(module: ModuleType | None = None) -> None:
    """Freeze `module`'s env reads (default: `vllm_torchtpu.envs`).

    `module` must expose its variables as ``environment_variables`` (name ->
    parser), like `vllm_torchtpu.envs`. Idempotent.
    """
    if module is None:
        from vllm_torchtpu import envs as module
    current = module.__dict__.get("__getattr__")
    if getattr(current, "_tpu_frozen", False):
        return
    variables = module.environment_variables

    def _getattr_and_keep(name: str) -> Any:
        if name in variables:
            value = variables[name]()
            setattr(module, name, value)
            return value
        raise AttributeError(f"module {module.__name__!r} has no attribute {name!r}")

    _getattr_and_keep._tpu_frozen = True  # type: ignore[attr-defined]
    module.__getattr__ = _getattr_and_keep  # type: ignore[attr-defined]
