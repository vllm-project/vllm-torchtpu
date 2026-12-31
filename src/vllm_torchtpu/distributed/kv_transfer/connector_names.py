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

from collections.abc import Container
from typing import Any

# Connectors that list their child connectors in
# `kv_connector_extra_config["connectors"]`: vLLM's and the TPU one.
MULTI_CONNECTORS = ("MultiConnector", "TPUMultiConnector")

# Names that resolve to the Raiden Stage-3 P/D connector. `TPUConnector` is a
# deprecated compatibility alias of `TPURaidenConnector`; every check that asks
# "is this the Raiden P/D connector?" must accept both.
RAIDEN_PD_CONNECTOR_NAMES: tuple[str, ...] = ("TPURaidenConnector", "TPUConnector")

# Synthetic benchmark connector that fills local KV buffers instead of
# transferring or offloading KV blocks.
DECODE_BENCH_CONNECTOR_NAME = "DecodeBenchConnector"


def is_decode_bench_connector(kv_transfer_config: Any) -> bool:
    """Whether `kv_transfer_config` names only `DecodeBenchConnector`."""
    if kv_transfer_config is None:
        return False
    names = kv_connector_names(kv_transfer_config)
    return bool(names) and all(name == DECODE_BENCH_CONNECTOR_NAME for name in names)


def has_external_kv_connector(kv_transfer_config: Any) -> bool:
    """Whether `kv_transfer_config` enables a real KV transfer or offload connector.

    `DecodeBenchConnector` fills local KV buffers with synthetic data instead
    of transferring or offloading blocks, so it returns False.
    """
    if kv_transfer_config is None:
        return False
    return any(
        name != DECODE_BENCH_CONNECTOR_NAME
        for name in kv_connector_names(kv_transfer_config)
    )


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
