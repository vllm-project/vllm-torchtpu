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
"""TPU compilation options, from ``additional_config["tpu_compile"]``.

    --additional-config '{"tpu_compile": {"fast_compiled_call": true}}'

Every option defaults to off, which is main's behaviour. The section stays in
the compile-cache key, as every ``additional_config`` section that is not
diagnostics-only does. Dispatch options act on the functions compiled with
``decorators.tpu_compile`` (armed by :func:`apply` when the worker is built);
code-layout options are read by ``TpuCompilerAdaptor.compile_factors``.
"""

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from vllm_torchtpu.additional_config_sections import TPU_COMPILE_KEY as SECTION

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass(frozen=True)
class CompileOptions:
    fast_compiled_call: bool = False
    """Call those functions' compiled code directly when one of their cached
    entries' guards accepts the arguments, instead of going through Dynamo's
    frame evaluation on every call (``fast_dispatch``)."""
    disable_deduplicated_calls_max_tokens: int = 0
    """Disable XLA deduplicated call outlining
    (``xla_tpu_enable_deduplicated_calls=DISABLED``) for static token buckets
    with ``size <= disable_deduplicated_calls_max_tokens`` (``0`` disables the
    override)."""


def parse(raw: Any) -> CompileOptions:
    """The ``tpu_compile`` section as options; None gives the defaults.

    Strict: an unknown key, or a value whose type is not exactly the field's
    (``1`` for a bool, say), raises ``ValueError``.
    """
    if raw is None:
        return CompileOptions()
    if not isinstance(raw, dict):
        raise ValueError(
            f"additional_config.{SECTION} must be a JSON object, "
            f"got {type(raw).__name__}"
        )
    fields = {f.name: f.type for f in dataclasses.fields(CompileOptions)}
    unknown = sorted(set(raw) - set(fields))
    if unknown:
        raise ValueError(
            f"additional_config.{SECTION} has unknown keys {unknown}; "
            f"valid keys: {sorted(fields)}"
        )
    for name, value in raw.items():
        want = fields[name]
        assert isinstance(want, type)  # the annotations are classes, not strings
        if type(value) is not want:
            raise ValueError(
                f"additional_config.{SECTION}.{name} must be a "
                f"{want.__name__}, got {value!r}"
            )
    options = CompileOptions(**raw)
    if options.disable_deduplicated_calls_max_tokens < 0:
        raise ValueError(
            f"additional_config.{SECTION}.disable_deduplicated_calls_max_tokens "
            f"must be >= 0, got {options.disable_deduplicated_calls_max_tokens!r}"
        )
    return options


def get(vllm_config: "VllmConfig | None") -> CompileOptions:
    """The engine's compile options. ``TpuPlatform.check_and_update_config``
    calls this, so a malformed section fails at startup. None (a worker built
    without a config, as the spawned-process patch test builds one) gives the
    defaults."""
    if vllm_config is None:
        return CompileOptions()
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        return CompileOptions()
    return parse(cast("dict[str, Any]", additional).get(SECTION))


def apply(vllm_config: "VllmConfig | None") -> CompileOptions:
    """Arm this process's ``tpu_compile`` functions with the engine's options."""
    # Imported here, not at the top: parsing and checking the section (the
    # platform does it at startup) needs no torch; only arming does.
    from vllm_torchtpu.compilation import fast_dispatch

    options = get(vllm_config)
    fast_dispatch.configure(fast=options.fast_compiled_call)
    return options
