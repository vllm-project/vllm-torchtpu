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
"""The KV connectors a KV transfer config puts in effect (no vLLM imports)."""

import sys
from collections.abc import Container, Iterable
from typing import Any

# Connectors that list their child connectors in
# `kv_connector_extra_config["connectors"]`: vLLM's and the TPU one.
MULTI_CONNECTORS = ("MultiConnector", "TPUMultiConnector")

# Names that resolve to the Raiden Stage-3 P/D connector. `TPUConnector` is a
# deprecated compatibility alias of `TPURaidenConnector`; every check that asks
# "is this the Raiden P/D connector?" must accept both.
RAIDEN_PD_CONNECTOR_NAMES: tuple[str, ...] = ("TPURaidenConnector", "TPUConnector")

BUILTIN_SUPPORTED_TPU_KV_CONNECTORS: frozenset[str] = frozenset(
    {
        "DecodeBenchConnector",
        *RAIDEN_PD_CONNECTOR_NAMES,
        "TPUMultiConnector",
        "TPURaidenOffloadingConnector",
    }
)

_TPU_PLATFORM = "vllm_torchtpu.platforms.tpu_platform"

# name -> (module_path, architectures)
_EXTRA_TPU_KV_CONNECTORS: dict[str, tuple[str | None, frozenset[str]]] = {}


def register_supported_tpu_kv_connector(
    name: str,
    *architectures: str,
    module_path: str | None = None,
) -> None:
    """Register a model-owned KV connector name as supported on TPU for
    ``architectures``.

    When ``module_path`` is provided, the connector is also registered lazily
    in vLLM's ``KVConnectorFactory`` under ``(name, module_path, name)`` so
    multi-connector stats collection can resolve it by class name.
    """
    if not architectures:
        raise ValueError(
            f"register_supported_tpu_kv_connector({name!r}) names no architecture"
        )
    if name in BUILTIN_SUPPORTED_TPU_KV_CONNECTORS:
        raise ValueError(f"Cannot register built-in TPU KV connector {name!r}")
    prev = _EXTRA_TPU_KV_CONNECTORS.get(name)
    if (
        prev is not None
        and prev[0] is not None
        and module_path is not None
        and prev[0] != module_path
    ):
        raise ValueError(
            f"KV connector {name!r} is already registered with module_path "
            f"{prev[0]!r}, cannot re-register with {module_path!r}"
        )
    effective_module_path = (
        module_path if module_path is not None else (prev[0] if prev else None)
    )
    archs = (prev[1] if prev else frozenset()) | frozenset(architectures)
    _EXTRA_TPU_KV_CONNECTORS[name] = (effective_module_path, archs)

    tpu_platform = sys.modules.get(_TPU_PLATFORM)
    if tpu_platform is None or not getattr(
        tpu_platform, "_tpu_kv_connectors_registered", False
    ):
        return
    try:
        tpu_platform._register_tpu_kv_connectors()
    except Exception:
        if prev is None:
            del _EXTRA_TPU_KV_CONNECTORS[name]
        else:
            _EXTRA_TPU_KV_CONNECTORS[name] = prev
        raise


def is_extra_tpu_kv_connector_registered(name: str) -> bool:
    """Whether a model directory registered ``name`` for any architecture."""
    return name in _EXTRA_TPU_KV_CONNECTORS


def is_extra_tpu_kv_connector_supported(
    name: str, architectures: Iterable[str] | None
) -> bool:
    """Whether ``name`` is registered for one of ``architectures``."""
    entry = _EXTRA_TPU_KV_CONNECTORS.get(name)
    return entry is not None and any(a in entry[1] for a in architectures or ())


def extra_supported_tpu_kv_connectors(
    architectures: Iterable[str] | None = None,
) -> frozenset[str]:
    """Return model-owned KV connector names registered for TPU.

    When ``architectures`` is provided, only connectors registered for at least
    one of those architectures are returned.
    """
    if architectures is None:
        return frozenset(_EXTRA_TPU_KV_CONNECTORS)
    arch_set = frozenset(architectures)
    return frozenset(
        name
        for name, (_, allowed_archs) in _EXTRA_TPU_KV_CONNECTORS.items()
        if not allowed_archs.isdisjoint(arch_set)
    )


def extra_tpu_kv_connector_specs() -> dict[str, str]:
    """Return lazy ``name -> module_path`` specs for model-owned connectors."""
    return {
        name: module_path
        for name, (module_path, _) in _EXTRA_TPU_KV_CONNECTORS.items()
        if module_path is not None
    }


def kv_connector_names(
    kv_transfer_config: Any, multi_connectors: Container[str] = MULTI_CONNECTORS
) -> list[str]:
    """The connector a config names, or the children of a multi-connector (a
    name in `multi_connectors`); empty when the config names no connector."""
    name = kv_transfer_config.kv_connector
    if not name:
        return []
    if name not in multi_connectors:
        return [name]
    extra = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}
    return [c for child in extra.get("connectors", []) if (c := child["kv_connector"])]
