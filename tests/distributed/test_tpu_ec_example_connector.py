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
"""Tests for the file-based encoder-cache connector for TPU."""

from unittest.mock import MagicMock, Mock, patch

import torch
from vllm.config import VllmConfig
from vllm.config.ec_transfer import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnectorMetadata,
    MMMeta,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory

from vllm_torchtpu.distributed.ec_transfer import tpu_example_connector
from vllm_torchtpu.distributed.ec_transfer.tpu_example_connector import (
    TPUECExampleConnector,
)


def _vllm_config(ec_role, storage_path):
    config = Mock(spec=VllmConfig)
    config.ec_transfer_config = ECTransferConfig(
        ec_connector="TPUECExampleConnector",
        ec_connector_module_path=tpu_example_connector.__name__,
        ec_role=ec_role,
        ec_connector_extra_config={"shared_storage_path": str(storage_path)},
    )
    return config


def _connector(ec_role, storage_path):
    return TPUECExampleConnector(
        _vllm_config(ec_role, storage_path), ECConnectorRole.WORKER
    )


def _load(consumer, mm_hashes, encoder_cache, device="cpu"):
    """Runs the worker-side load step for `mm_hashes`, as a model runner does."""
    metadata = ECExampleConnectorMetadata()
    for mm_hash in mm_hashes:
        metadata.add_mm_data(MMMeta.make_meta(mm_hash, 4))
    consumer.bind_connector_metadata(metadata)
    with patch.object(tpu_example_connector.current_platform, "device_type", device):
        consumer.start_load_caches(encoder_cache)
    consumer.clear_connector_metadata()


def test_consumer_loads_the_embedding_the_producer_saved(tmp_path):
    """The loaded embedding equals the published one bit for bit.

    The LLM instance must compute with the same values as an instance that
    ran the encoder itself.
    """
    producer = _connector("ec_producer", tmp_path)
    consumer = _connector("ec_consumer", tmp_path)
    embedding = torch.randn(72, 64).to(torch.bfloat16)

    producer.save_caches({"image": embedding}, "image")
    encoder_cache: dict[str, torch.Tensor] = {}
    _load(consumer, ["image"], encoder_cache)

    assert encoder_cache["image"].dtype == torch.bfloat16
    assert torch.equal(encoder_cache["image"], embedding)


def test_load_reads_the_file_on_the_host_then_moves_it_to_the_device(tmp_path):
    """safetensors must not be given the platform device: it rejects "tpu"."""
    consumer = _connector("ec_consumer", tmp_path)
    host_tensor = MagicMock(spec=torch.Tensor)
    encoder_cache: dict[str, torch.Tensor] = {}

    with patch.object(
        tpu_example_connector.safetensors.torch,
        "load_file",
        return_value={"ec_cache": host_tensor},
    ) as load_file:
        _load(consumer, ["image"], encoder_cache, device="tpu")

    load_file.assert_called_once_with(
        str(tmp_path / "image" / "encoder_cache.safetensors")
    )
    host_tensor.to.assert_called_once_with("tpu")
    assert encoder_cache["image"] is host_tensor.to.return_value


def test_load_skips_an_item_the_encoder_cache_already_holds(tmp_path):
    consumer = _connector("ec_consumer", tmp_path)
    cached = torch.zeros(4, 8)
    encoder_cache = {"image": cached}

    # No file exists for "image", so a load attempt would raise.
    _load(consumer, ["image"], encoder_cache)

    assert encoder_cache["image"] is cached


def test_scheduler_side_sees_only_published_items(tmp_path):
    """A consumer schedules an external load only for an item that exists."""
    producer = _connector("ec_producer", tmp_path)
    scheduler_side = TPUECExampleConnector(
        _vllm_config("ec_consumer", tmp_path), ECConnectorRole.SCHEDULER
    )

    assert not scheduler_side.has_cache_item("image")
    producer.save_caches({"image": torch.zeros(4, 8)}, "image")
    assert scheduler_side.has_cache_item("image")


def test_factory_resolves_the_connector_from_its_module_path(tmp_path):
    connector = ECConnectorFactory.create_connector(
        _vllm_config("ec_consumer", tmp_path), ECConnectorRole.WORKER
    )

    assert type(connector) is TPUECExampleConnector
