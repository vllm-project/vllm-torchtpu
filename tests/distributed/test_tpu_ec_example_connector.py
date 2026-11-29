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

import os
import shutil
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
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
from vllm_torchtpu.runner.mm_encoder_rows import EncoderRows, split_batch_output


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


def test_save_row_handles_copies_batch_output_once_and_slices_on_cpu(tmp_path):
    """Items sharing one encoder batch output trigger a single D2H transfer."""
    producer = _connector("ec_producer", tmp_path)
    consumer = _connector("ec_consumer", tmp_path)
    batch_output = torch.randn(128, 32).to(torch.bfloat16)
    item_a, item_b = split_batch_output(batch_output, [50, 72])
    encoder_cache = {"img-a": item_a, "img-b": item_b}

    with patch.object(tpu_example_connector, "synchronize_tensors") as sync:
        producer.save_caches(encoder_cache, "img-a")
        producer.save_caches(encoder_cache, "img-b")

    sync.assert_called_once_with(batch_output, wait=True)
    assert id(batch_output) in producer._host_sources
    producer.clear_connector_metadata()
    assert not producer._host_sources

    loaded: dict[str, torch.Tensor] = {}
    _load(consumer, ["img-a", "img-b"], loaded)
    assert torch.equal(loaded["img-a"], batch_output[:50])
    assert torch.equal(loaded["img-b"], batch_output[50:122])


def test_save_row_handles_supports_non_contiguous_indices(tmp_path):
    producer = _connector("ec_producer", tmp_path)
    consumer = _connector("ec_consumer", tmp_path)
    batch_output = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    rows = np.array([1, 4, 7], dtype=np.int64)
    encoder_cache = {"img": EncoderRows(batch_output, rows)}

    with patch.object(tpu_example_connector, "synchronize_tensors"):
        producer.save_caches(encoder_cache, "img")

    loaded: dict[str, torch.Tensor] = {}
    _load(consumer, ["img"], loaded)
    assert torch.equal(loaded["img"], batch_output[[1, 4, 7]])


def test_load_pads_to_smallest_row_bucket_and_returns_row_handle(tmp_path):
    """Consumer pads loaded embeddings on CPU to a precompiled bucket shape."""
    producer = _connector("ec_producer", tmp_path)
    consumer = _connector("ec_consumer", tmp_path)
    consumer.configure_row_handles([64, 128, 256])

    small = torch.randn(72, 16).to(torch.bfloat16)
    exact = torch.randn(128, 16).to(torch.bfloat16)
    oversized = torch.randn(300, 16).to(torch.bfloat16)
    producer.save_caches({"small": small, "exact": exact, "big": oversized}, "small")
    producer.save_caches({"small": small, "exact": exact, "big": oversized}, "exact")
    producer.save_caches({"small": small, "exact": exact, "big": oversized}, "big")

    loaded = {}
    _load(consumer, ["small", "exact", "big"], loaded)

    assert isinstance(loaded["small"], EncoderRows)
    assert loaded["small"].source.shape == (128, 16)
    assert len(loaded["small"]) == 72
    assert torch.equal(loaded["small"].source[:72], small)
    assert not loaded["small"].source[72:].any()

    assert isinstance(loaded["exact"], EncoderRows)
    assert loaded["exact"].source.shape == (128, 16)
    assert torch.equal(loaded["exact"].source, exact)

    assert isinstance(loaded["big"], torch.Tensor)
    assert torch.equal(loaded["big"], oversized)


def test_save_publishes_the_file_with_a_rename(tmp_path):
    """A reader of the folder never sees a part of an embedding."""
    producer = _connector("ec_producer", tmp_path)
    final = tmp_path / "image" / "encoder_cache.safetensors"
    seen = []

    def replace(source, target):
        seen.append((os.path.exists(source), final.exists(), target))
        os.rename(source, target)

    with patch.object(tpu_example_connector.os, "replace", replace):
        producer.save_caches({"image": torch.zeros(4, 8)}, "image")

    assert seen == [(True, False, str(final))]
    assert os.listdir(tmp_path / "image") == ["encoder_cache.safetensors"]


def test_save_writes_again_when_a_sweep_removed_the_new_folder(tmp_path):
    """The retention sweep of ec_file_server can remove a folder before the
    producer writes into it."""
    producer = _connector("ec_producer", tmp_path)
    consumer = _connector("ec_consumer", tmp_path)
    embedding = torch.randn(4, 8)
    save_file = tpu_example_connector.safetensors.torch.save_file
    calls = []

    def save_after_sweep(tensors, filename):
        if not calls:
            shutil.rmtree(tmp_path / "image")
        calls.append(filename)
        save_file(tensors, filename)

    with patch.object(
        tpu_example_connector.safetensors.torch, "save_file", save_after_sweep
    ):
        producer.save_caches({"image": embedding}, "image")

    assert len(calls) == 2
    loaded: dict[str, torch.Tensor] = {}
    _load(consumer, ["image"], loaded)
    assert torch.equal(loaded["image"], embedding)


def test_save_reports_a_write_error_of_an_existing_folder(tmp_path):
    producer = _connector("ec_producer", tmp_path)

    with (
        patch.object(
            tpu_example_connector.safetensors.torch,
            "save_file",
            side_effect=FileNotFoundError("write failed"),
        ) as save_file,
        pytest.raises(FileNotFoundError, match="write failed"),
    ):
        producer.save_caches({"image": torch.zeros(4, 8)}, "image")

    save_file.assert_called_once()
