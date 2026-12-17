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

import importlib
from collections.abc import Container
from typing import Any

# Connectors that list their child connectors in
# `kv_connector_extra_config["connectors"]`: vLLM's and the TPU one.
MULTI_CONNECTORS = ("MultiConnector", "TPUMultiConnector")

# Names that resolve to the Raiden Stage-3 P/D connector. `TPUConnector` is a
# deprecated compatibility alias of `TPURaidenConnector`; every check that asks
# "is this the Raiden P/D connector?" must accept both.
RAIDEN_PD_CONNECTOR_NAMES: tuple[str, ...] = ("TPURaidenConnector", "TPUConnector")

_EXTRA_SUPPORTED_TPU_KV_CONNECTORS: set[str] = set()
_EXTRA_TPU_KV_CONNECTOR_SPECS: dict[str, tuple[str, str]] = {}
_AUTO_REGISTERED = False


def _ensure_registered() -> None:
    """Populate model-owned KV connector registrations without loading model code.

    ``patch_registry.apply("engine_core")`` runs before ``EngineCore.__init__``
    calls ``load_general_plugins()``, so model directories' ``register()`` hooks
    have not run yet when ``_register_tpu_kv_connectors()`` executes in a
    spawned engine core. Scanning ``MODEL_DIRECTORIES`` for import-free
    ``register_kv_connectors()`` hooks ensures model-owned connectors are always
    visible to ``KVConnectorFactory``.
    """
    global _AUTO_REGISTERED
    if _AUTO_REGISTERED:
        return
    _AUTO_REGISTERED = True
    from vllm_torchtpu.models import MODEL_DIRECTORIES  # noqa: PLC0415

    for name in MODEL_DIRECTORIES:
        pkg = importlib.import_module(f"vllm_torchtpu.models.{name}")
        fn = getattr(pkg, "register_kv_connectors", None)
        if callable(fn):
            fn()


def register_supported_tpu_kv_connector(
    name: str,
    module_path: str | None = None,
    class_name: str | None = None,
) -> None:
    """Register a model-owned KV connector name as supported on TPU.

    When ``module_path`` and ``class_name`` are provided, the connector is also
    registered lazily in vLLM's ``KVConnectorFactory`` so multi-connector
    metrics collection can resolve it by name.
    """
    if (module_path is None) != (class_name is None):
        raise ValueError("module_path and class_name must be provided together")
    _EXTRA_SUPPORTED_TPU_KV_CONNECTORS.add(name)
    if module_path is not None and class_name is not None:
        _EXTRA_TPU_KV_CONNECTOR_SPECS[name] = (module_path, class_name)


def extra_supported_tpu_kv_connectors() -> frozenset[str]:
    """Return model-owned KV connector names registered for TPU."""
    _ensure_registered()
    return frozenset(_EXTRA_SUPPORTED_TPU_KV_CONNECTORS)


def extra_tpu_kv_connector_specs() -> dict[str, tuple[str, str]]:
    """Return lazy ``(module_path, class_name)`` specs for model-owned connectors."""
    _ensure_registered()
    return dict(_EXTRA_TPU_KV_CONNECTOR_SPECS)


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


_tpu_kv_connectors_registered = False


def _register_tpu_kv_connectors() -> None:
    """Register TPU-specific KV connectors in vLLM's factory name registry.

    Ensures connectors loaded dynamically via module paths (e.g., TPURaidenConnector,
    TPUMultiConnector, TPURaidenOffloadingConnector) are discoverable by name.

    Required for the API server metrics pipeline: TPUMultiConnector aggregates child
    connector statistics by looking up classes via get_connector_class_by_name().
    Without registry registration, the first metrics collection triggers an unhandled
    exception in the AsyncLLM output handler, causing HTTP 500 errors on
    subsequent requests.

    Applied at platform, engine-core and worker startup, including spawned
    workers that receive an existing VllmConfig. Connector imports remain lazy.
    """
    global _tpu_kv_connectors_registered
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    if not _tpu_kv_connectors_registered:
        _tpu_kv_connectors_registered = True

        # Every Raiden P/D name (TPUConnector is an alias) loads the one class.
        for name in RAIDEN_PD_CONNECTOR_NAMES:
            if name not in KVConnectorFactory._registry:
                KVConnectorFactory.register_connector(
                    name,
                    "vllm_torchtpu.distributed.kv_transfer.tpu_connector",
                    "TPURaidenConnector",
                )
        for name, module_path in (
            (
                "TPUMultiConnector",
                "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector",
            ),
            ("TPURaidenOffloadingConnector", "vllm_torchtpu.offload.raiden_connector"),
        ):
            if name not in KVConnectorFactory._registry:
                KVConnectorFactory.register_connector(name, module_path, name)

    for name, (module_path, class_name) in extra_tpu_kv_connector_specs().items():
        if name not in KVConnectorFactory._registry:
            KVConnectorFactory.register_connector(name, module_path, class_name)
