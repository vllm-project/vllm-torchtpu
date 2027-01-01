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
"""Host-side options of compiled-program dispatch, from
``additional_config["tpu_compile"]``.

    --additional-config '{"tpu_compile": {"lean_aot_forward": true}}'

Every option defaults to off unless a model's config hook turns it on. The
section stays in the compile-cache key, as every ``additional_config``
section that is not diagnostics-only does.
"""

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from vllm.config import VllmConfig

SECTION = "tpu_compile"


@dataclass(frozen=True)
class CompileOptions:
    lean_aot_forward: bool = False
    """Replace the Dynamo-transformed forward of the AOT-compiled model with a
    copy that resolves its module tree once (``lean_forward``), after the
    model is compiled."""
    direct_split_call: bool = False
    """Call a single-partition torch_tpu program's runner directly instead of
    through its split graph and wrapper modules (``direct_split_call``, a
    patch of torch_tpu installed through ``patch_registry``). It acts on
    every compiled program of the process, the model's included."""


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
    return CompileOptions(**raw)


def get(vllm_config: "VllmConfig | None") -> CompileOptions:
    """The engine's compile options. ``TpuPlatform.check_and_update_config``
    calls this, so a malformed section fails at startup. None (a worker built
    without a config) gives the defaults."""
    if vllm_config is None:
        return CompileOptions()
    extra = vllm_config.additional_config
    if not isinstance(extra, dict):
        return CompileOptions()
    return parse(cast("dict[str, Any]", extra).get(SECTION))
