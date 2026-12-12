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
"""Default-off shared features that a model directory turns on for its configs.

A package in `models.MODEL_DIRECTORIES` may define, next to ``register()``,
``shared_features(vllm_config) -> dict``: the shared features it wants for
this config, by `SharedFeatures` field name (``{}`` for a config that is not
its model). Like ``register()`` it must stay import-free. `configure` collects
them once per process, from the process's own ``VllmConfig``, before the
lifecycle patches of that process run (platform activation, engine core
start, worker init), and checks them against `SharedFeatures`: an unknown name
or a value of the wrong type raises. Shared code then reads `current()`. With
no directory asking, every feature keeps its default (off).

``shared_features`` reads only ``vllm_config`` (no environment variable, file or
other process state), and only the fields that every process sees the same (for
example ``model_config.architectures``), not the ones
``TpuPlatform.check_and_update_config`` or a data-parallel rank changes later.
The fields that differ from their defaults (`compile_key_features`) are part
of the TPU compile cache key (``compute_tpu_compilation_hash``), so a feature
that changes a graph never reuses a program compiled without it. A field that
changes no compiled program (for example one only the API server or the
engine-core scheduler reads, or a value that only picks between equivalent
runtime choices) is declared with ``metadata=GRAPH_NEUTRAL`` and stays out of
the key, so turning it on does not recompile anything.
"""

import dataclasses
import importlib
from collections.abc import Mapping
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Field metadata for a feature that changes no compiled program: it is left
# out of the TPU compile cache key (`compile_key_features`). Declare the field
# as ``dataclasses.field(default=..., metadata=GRAPH_NEUTRAL)`` and say in its
# comment why no traced program reads it.
GRAPH_NEUTRAL = {"compile_key": False}


@dataclasses.dataclass(frozen=True)
class SharedFeatures:
    """Every shared feature a model directory can turn on, with its default.

    Each field is documented where shared code reads it. Its comment here
    also says why it is off by default and, in a ``TODO(<owner>)``, what makes
    it the default (and the upstream issue when it changes vLLM's behaviour);
    the field is then removed. A value must have the field's type (an ``int``
    is accepted for a ``float``; a ``bool`` only for a ``bool``).
    """

    # Engine core: with blocks split over ranks inside the model (main-KV
    # DCP), prefix-cache hits at the hash unit instead of the D*B scheduler
    # block, with copy-on-write of a partially hit block
    # (vllm_torchtpu._patch_vllm_qsa_dcp_fine_prefix_hits). Any KV connector
    # turns it off.
    # Off by default: only a model with main-KV DCP inside the model (Qwen3.8 at 32
    # and 48 clients) has blocks that span ranks this way.
    # TODO(https://github.com/vllm-project/vllm/issues/71725): remove once vLLM's
    # DCP hybrid coordinator hits at the hash unit.
    # Graph-neutral: only the engine-core scheduler reads it; the runner applies
    # the block copies it asks for with the copy path it already has.
    qsa_dcp_fine_prefix: bool = dataclasses.field(default=False, metadata=GRAPH_NEUTRAL)

    # With qsa_dcp_fine_prefix: at request free, also register partial entries
    # at the hash boundaries inside the request's last block, not only at the
    # prompt's last boundary.
    # Off by default: same reason as qsa_dcp_fine_prefix. TODO(DRZDONG): removed
    # with qsa_dcp_fine_prefix.
    # Graph-neutral, like qsa_dcp_fine_prefix.
    qsa_dcp_fine_prefix_seq_tail: bool = dataclasses.field(
        default=False, metadata=GRAPH_NEUTRAL
    )

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value = self.__dict__[field.name]
            expected = field.type
            assert isinstance(expected, type), field
            ok = isinstance(value, expected) or (
                expected is float and isinstance(value, int)
            )
            if isinstance(value, bool) and expected is not bool:
                ok = False
            if not ok:
                raise TypeError(
                    f"shared feature {field.name!r} must be {expected.__name__}, "
                    f"got {value!r}"
                )


_current = SharedFeatures()
_configured = False


def configure(vllm_config: Any) -> None:
    """Collect the model directories' features for `vllm_config` (first call
    with a model in a process wins; later calls are no-ops).

    A config without a model (``None``, or a bare ``VllmConfig()``) does not
    count: no directory can answer for it, and a later call with the real
    config must still configure the process.
    """
    global _configured, _current
    if _configured or vllm_config is None or vllm_config.model_config is None:
        return
    from vllm_torchtpu.models import MODEL_DIRECTORIES

    names = {field.name for field in dataclasses.fields(SharedFeatures)}
    values: dict[str, Any] = {}
    for name in MODEL_DIRECTORIES:
        package = importlib.import_module(f"vllm_torchtpu.models.{name}")
        provider = package.__dict__.get("shared_features")
        if provider is None:
            continue
        if not callable(provider):
            raise TypeError(
                f"model directory {name} defines shared_features as "
                f"{type(provider).__name__}; it must be a function "
                "shared_features(vllm_config) -> dict"
            )
        raw = provider(vllm_config)
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"model directory {name}: shared_features() returned "
                f"{type(raw).__name__}; it must return a dict of SharedFeatures "
                "field names to values"
            )
        asked = dict(raw)
        unknown = sorted(set(asked) - names)
        if unknown:
            raise ValueError(
                f"model directory {name} asks for unknown shared features {unknown}"
            )
        values.update(asked)
    _current = SharedFeatures(**values)
    _configured = True
    if values:
        logger.info("Model shared features: %s", values)


def current() -> SharedFeatures:
    """This process's shared features (all defaults until `configure`)."""
    return _current


def non_default() -> dict[str, Any]:
    """This process's features that differ from their defaults, by name
    (``{}`` when no directory turned one on). The TPU compile cache key
    includes the ones that are not graph-neutral (`compile_key_features`)."""
    default = dataclasses.asdict(SharedFeatures())
    return {
        name: value
        for name, value in dataclasses.asdict(_current).items()
        if value != default[name]
    }


def compile_key_features() -> dict[str, Any]:
    """The `non_default` features that can change a compiled program (every
    field not declared with ``metadata=GRAPH_NEUTRAL``). The TPU compile cache
    key includes exactly these."""
    neutral = {
        field.name
        for field in dataclasses.fields(SharedFeatures)
        if not field.metadata.get("compile_key", True)
    }
    return {name: value for name, value in non_default().items() if name not in neutral}


def reset() -> None:
    """Forget the collected features (tests)."""
    global _configured, _current
    _current = SharedFeatures()
    _configured = False
