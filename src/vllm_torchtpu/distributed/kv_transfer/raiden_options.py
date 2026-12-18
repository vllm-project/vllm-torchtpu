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
"""The start-up check of the KV connector options (the Raiden transfer
connector's, and an option set on a connector that does not read it), and the
transport and admission helpers it shares with the Raiden connector.

``TpuPlatform.check_and_update_config`` runs ``check_raiden_connector_options``
in every process that builds an engine's config, the API server of
``vllm serve`` included. So this module imports neither the connector
(``tpu_connector``) nor the model runner: it finds the connectors that run
``TPURaidenConnectorWorker`` by name instead of resolving their classes.
``tpu_connector`` imports these helpers from here.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.kv_transfer.connector_names import MULTI_CONNECTORS
from vllm_torchtpu.distributed.kv_transfer.connector_options import (
    CONNECTOR_OPTIONS,
    RaidenTransferOptions,
    read_options,
    refuse_other_options,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# The connector that always runs TPURaidenConnectorWorker
# (TPURaidenConnector.force_raiden_connector), and the one that runs it when
# its Raiden backend is on (_use_raiden_connector).
RAIDEN_CONNECTOR = "TPURaidenConnector"
OPT_IN_RAIDEN_CONNECTOR = "TPUConnector"


def _get_extra_config(vllm_config: VllmConfig) -> dict[str, Any]:
    config = vllm_config.kv_transfer_config
    if config is None:
        return {}
    return config.kv_connector_extra_config or {}


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("1", "true", "yes", "on"):
            return True
        if value in ("0", "false", "no", "off"):
            return False
    return bool(value)


def _use_raiden_stage3_transport() -> bool:
    return str(tpu_envs.TPU_KV_RESHARD_TRANSPORT).strip().lower() == "raiden"


def _pipeline_parallel_size(vllm_config: VllmConfig) -> int:
    parallel_config = vllm_config.parallel_config
    if parallel_config is None:
        return 1
    return int(parallel_config.pipeline_parallel_size or 1)


def _engine_is_pipeline(vllm_config: VllmConfig) -> bool:
    """A pipeline-parallel engine: each stage transfers its own layers, so
    the transfer ranks are the pipeline stages (or their PCP ranks)."""
    return _pipeline_parallel_size(vllm_config) > 1


def _use_raiden_glm_admission() -> bool:
    return tpu_envs.use_raiden_glm_admission()


def _use_raiden_dsv4_admission() -> bool:
    return bool(
        tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER and tpu_envs.TPU_RAIDEN_DSV4_ADMISSION
    )


def _is_kimi(vllm_config: VllmConfig) -> bool:
    return getattr(vllm_config.model_config, "architecture", None) in (
        "KimiK3ForConditionalGeneration",
        "KimiLinearForCausalLM",
    )


def _uses_tp_stage3_source(vllm_config: VllmConfig) -> bool:
    """Whether the producer's TP ranks are transfer ranks."""
    return (_use_raiden_glm_admission() and not _engine_is_pipeline(vllm_config)) or (
        bool(tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER)
        and bool(tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION)
        and _is_kimi(vllm_config)
    )


def _use_raiden_connector(vllm_config: VllmConfig) -> bool:
    if _use_raiden_stage3_transport():
        return True
    extra_config = _get_extra_config(vllm_config)
    if "use_raiden_connector" in extra_config:
        return _as_bool(extra_config["use_raiden_connector"])
    # TPU_USE_RAIDEN_CONNECTOR, as distributed.utils.get_use_raiden_connector.
    return tpu_envs.TPU_USE_RAIDEN_CONNECTOR


def _connector_configs(vllm_config: VllmConfig) -> list[VllmConfig]:
    """The engine config of each connector this engine builds: its own, and
    under a name in ``MULTI_CONNECTORS``, each child's, depth first in the
    order of ``connectors``. A child's config is its entry with the engine's
    ``engine_id``, as MultiConnector builds it. Empty without a connector.
    """
    transfer = vllm_config.kv_transfer_config
    if transfer is None or not transfer.kv_connector:
        return []
    configs = [vllm_config]
    if transfer.kv_connector in MULTI_CONNECTORS:
        for entry in transfer.kv_connector_extra_config.get("connectors", []):
            child = copy.copy(vllm_config)
            # The engine's own config class (vLLM's KVTransferConfig).
            child.kv_transfer_config = type(transfer)(
                **entry, engine_id=transfer.engine_id
            )
            configs.extend(_connector_configs(child))
    return configs


def _runs_raiden_worker(vllm_config: VllmConfig) -> bool:
    """Whether the connector of ``vllm_config`` (one of ``_connector_configs``)
    runs ``TPURaidenConnectorWorker``. Connectors are told apart by the name
    the config gives, which is how vLLM's factory looks up a registered
    connector, so no connector module is imported: ``TPURaidenConnector``
    always runs the worker, and ``TPUConnector`` when its Raiden backend is
    on."""
    transfer = vllm_config.kv_transfer_config
    assert transfer is not None
    name = transfer.kv_connector
    return name == RAIDEN_CONNECTOR or (
        name == OPT_IN_RAIDEN_CONNECTOR and _use_raiden_connector(vllm_config)
    )


def _raiden_worker_configs(vllm_config: VllmConfig) -> list[VllmConfig]:
    """The engine configs this engine builds a ``TPURaidenConnectorWorker``
    from: its own if its connector runs one, else each MultiConnector child's
    that does (``_runs_raiden_worker``)."""
    return [c for c in _connector_configs(vllm_config) if _runs_raiden_worker(c)]


def _stage3_inline_registration_admission(vllm_config: VllmConfig) -> str | None:
    """The pool admission whose Stage-3 producer registers its request blocks
    inline, or None for the default admission path. ``process_send_load``
    branches on it (DSv4 registers its request blocks, GLM and Kimi-K3 their
    row spans), and the start-up check refuses ``async_register``, which
    covers only the default path, where it is not None."""
    if _use_raiden_dsv4_admission():
        return "TPU_RAIDEN_DSV4_ADMISSION"
    if _use_raiden_glm_admission():
        return "TPU_RAIDEN_GLM_ADMISSION"
    if _uses_tp_stage3_source(vllm_config):
        return "TPU_RAIDEN_KIMIK3_ADMISSION"
    return None


def check_raiden_connector_options(vllm_config: VllmConfig) -> None:
    """Raise ValueError, before the model loads, for a setting a connector
    would ignore: an option set on a connector that does not read it (on
    every connector of the config, MultiConnector children included), and,
    for the engine's ``TPURaidenConnectorWorker``, a removed environment
    variable that is still set or a connector option this engine cannot
    apply. Run from ``TpuPlatform.check_and_update_config``; ``read_options``
    also refuses an option of the wrong type here."""
    for config in _connector_configs(vllm_config):
        assert config.kv_transfer_config is not None
        name = config.kv_transfer_config.kv_connector
        assert name  # _connector_configs keeps the configs that name one.
        # A connector reads its own options; a TPUConnector reads the Raiden
        # connector's when it runs the Raiden worker, and none otherwise.
        reads = (
            RaidenTransferOptions
            if _runs_raiden_worker(config)
            else CONNECTOR_OPTIONS.get(name)
        )
        refuse_other_options(name, reads, _get_extra_config(config))
    configs = _raiden_worker_configs(vllm_config)
    if not configs:
        return
    # The variables async_complete replaced, still set, are refused.
    tpu_envs.check_removed_raiden_envs()
    for config in configs:
        transfer = config.kv_transfer_config
        assert transfer is not None
        options = read_options(RaidenTransferOptions, _get_extra_config(config))
        for name in ("async_complete", "async_register"):
            if not getattr(options, name):
                continue
            if not transfer.is_kv_producer:
                # Both act on a producer's sends; a consumer would ignore them.
                raise ValueError(
                    f"kv_connector_extra_config[{name!r}] applies to a KV "
                    f"producer, not to kv_role {transfer.kv_role!r}"
                )
            if not _use_raiden_stage3_transport():
                # Only the Stage-3 producer's registration and poll read them.
                raise ValueError(
                    f"kv_connector_extra_config[{name!r}] applies to the "
                    "Stage-3 transport (TPU_KV_RESHARD_TRANSPORT=raiden), "
                    f"not to {str(tpu_envs.TPU_KV_RESHARD_TRANSPORT)!r}"
                )
        admission = _stage3_inline_registration_admission(config)
        if options.async_register and admission is not None:
            raise ValueError(
                "kv_connector_extra_config['async_register'] applies to the "
                f"default pool admission, not to {admission}, whose producer "
                "registers its request blocks inline"
            )
        if options.late_poll:
            _check_late_poll(config)


def _check_late_poll(vllm_config: VllmConfig) -> None:
    """Raise ValueError where ``late_poll`` could not report a load."""
    transfer = vllm_config.kv_transfer_config
    assert transfer is not None
    if transfer.is_kv_producer:
        # A producer loads nothing, so late_poll_finished_recving would
        # always answer an empty set.
        raise ValueError(
            "kv_connector_extra_config['late_poll'] applies to a KV "
            f"consumer, not to kv_role {transfer.kv_role!r}"
        )
    if not _use_raiden_stage3_transport():
        # late_poll_finished_recving reports Stage-3 loads only; on the
        # default transport it would answer an empty set on every call
        # while TPUWorker still wrapped each step output.
        raise ValueError(
            "kv_connector_extra_config['late_poll'] applies to the Stage-3 "
            "transport (TPU_KV_RESHARD_TRANSPORT=raiden), not to "
            f"{str(tpu_envs.TPU_KV_RESHARD_TRANSPORT)!r}"
        )
    if not vllm_config.scheduler_config.async_scheduling:
        # TPUWorker late-polls only an asynchronous step output.
        raise ValueError(
            "kv_connector_extra_config['late_poll'] needs async scheduling "
            "(--async-scheduling)"
        )
    # Deferred: distributed.utils imports vLLM's parallel state, which
    # only a late-polled leg needs here.
    from vllm_torchtpu.distributed import utils as dist_utils

    if dist_utils.get_raiden_inline_load():
        # The inline-load wait polls for its own loads before the first
        # forward; a late poll on the async output thread could take their
        # native done records and leave the wait spinning until the pull
        # timeout.
        raise ValueError(
            "kv_connector_extra_config['late_poll'] cannot be combined "
            "with TPU_RAIDEN_INLINE_LOAD"
        )
