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
from types import SimpleNamespace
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


def _vllm_config(ec_role, storage_path, **extra):
    config = Mock(spec=VllmConfig)
    config.ec_transfer_config = ECTransferConfig(
        ec_connector="TPUECExampleConnector",
        ec_connector_module_path=tpu_example_connector.__name__,
        ec_role=ec_role,
        ec_connector_extra_config={"shared_storage_path": str(storage_path), **extra},
    )
    config.model_config = Mock(dtype=torch.bfloat16)
    return config


def _connector(ec_role, storage_path, **extra):
    return TPUECExampleConnector(
        _vllm_config(ec_role, storage_path, **extra), ECConnectorRole.WORKER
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


def _file_tensors(tmp_path, mm_hash):
    return tpu_example_connector.safetensors.torch.load_file(
        str(tmp_path / mm_hash / "encoder_cache.safetensors")
    )


def test_consumer_uploads_the_bucket_rows_of_a_lone_item_as_published(tmp_path):
    """A consumer with the buckets of the producer uploads the file as it is.

    Its load then has no host copy, and with the upload of the model runner it
    does not wait for the device.
    """
    producer = _connector("ec_producer", tmp_path)
    consumer = _connector("ec_consumer", tmp_path)
    producer.configure_row_handles([64, 128])
    device_tensor = torch.empty(0)
    upload = Mock(return_value=device_tensor)
    consumer.configure_row_handles([64, 128], upload=upload)
    batch_output = torch.randn(128, 16).to(torch.bfloat16)
    (item,) = split_batch_output(batch_output, [72])

    with patch.object(tpu_example_connector, "synchronize_tensors"):
        producer.save_caches({"image": item}, "image")

    published = _file_tensors(tmp_path, "image")
    assert torch.equal(published["ec_cache"], batch_output)
    assert int(published["num_rows"]) == 72

    loaded: dict[str, EncoderRows] = {}
    # No device "tpu" exists here: the load must use `upload` only.
    _load(consumer, ["image"], loaded, device="tpu")
    (uploaded,) = upload.call_args.args
    assert torch.equal(uploaded, batch_output)
    assert loaded["image"].source is device_tensor
    assert loaded["image"].rows.tolist() == list(range(72))


def test_producer_pads_an_item_of_a_shared_batch_output_with_zeros(tmp_path):
    """The file of an item must not hold the rows of another item."""
    producer = _connector("ec_producer", tmp_path)
    consumer = _connector("ec_consumer", tmp_path)
    producer.configure_row_handles([64, 128])
    consumer.configure_row_handles([64, 128])
    batch_output = torch.randn(128, 8)
    first, second = split_batch_output(batch_output, [40, 72])
    encoder_cache = {"a": first, "b": second}

    with patch.object(tpu_example_connector, "synchronize_tensors"):
        producer.save_caches(encoder_cache, "a")
        producer.save_caches(encoder_cache, "b")

    published = _file_tensors(tmp_path, "a")["ec_cache"]
    assert published.shape == (64, 8)
    assert torch.equal(published[:40], batch_output[:40])
    assert not published[40:].any()
    loaded: dict[str, EncoderRows] = {}
    _load(consumer, ["a", "b"], loaded)
    assert torch.equal(loaded["b"].source[:72], batch_output[40:112])
    assert not loaded["b"].source[72:].any()
    assert len(loaded["b"]) == 72


def test_producer_pads_rows_that_are_not_adjacent(tmp_path):
    producer = _connector("ec_producer", tmp_path)
    producer.configure_row_handles([8])
    batch_output = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    rows = np.array([1, 4, 7], dtype=np.int64)

    with patch.object(tpu_example_connector, "synchronize_tensors"):
        producer.save_caches({"img": EncoderRows(batch_output, rows)}, "img")

    published = _file_tensors(tmp_path, "img")
    assert int(published["num_rows"]) == 3
    assert torch.equal(published["ec_cache"][:3], batch_output[[1, 4, 7]])
    assert published["ec_cache"].shape == (8, 4)
    assert not published["ec_cache"][3:].any()


def test_consumer_with_other_buckets_than_the_producer_pads_again(tmp_path):
    producer = _connector("ec_producer", tmp_path)
    producer.configure_row_handles([128])
    batch_output = torch.randn(128, 8)
    (item,) = split_batch_output(batch_output, [72])
    with patch.object(tpu_example_connector, "synchronize_tensors"):
        producer.save_caches({"image": item}, "image")

    finer = _connector("ec_consumer", tmp_path)
    finer.configure_row_handles([96, 128])
    no_buckets = _connector("ec_consumer", tmp_path)
    loaded_finer: dict[str, EncoderRows] = {}
    loaded_dense: dict[str, torch.Tensor] = {}
    _load(finer, ["image"], loaded_finer)
    _load(no_buckets, ["image"], loaded_dense)

    assert loaded_finer["image"].source.shape == (96, 8)
    assert torch.equal(loaded_finer["image"].source[:72], batch_output[:72])
    assert not loaded_finer["image"].source[72:].any()
    assert len(loaded_finer["image"]) == 72
    assert torch.equal(loaded_dense["image"], batch_output[:72])


def _fp8_error_bound(embedding):
    """Largest error of a float8_e4m3fn round trip with one scale for each row.

    float8_e4m3fn has 3 mantissa bits, so a value moves by at most 1/16 of its
    magnitude, or by half a subnormal step (2**-10 of the scaled value). The
    results are bfloat16, which moves a value by at most 1/256 more.
    """
    row_max = embedding.float().abs().amax(dim=1, keepdim=True)
    return embedding.float().abs() * (1 / 16 + 1 / 128) + row_max / 448 * 2**-10


def test_fp8_producer_halves_the_file_and_consumer_restores_the_dtype(tmp_path):
    """Each value comes back within the precision of float8_e4m3fn."""
    producer = _connector("ec_producer", tmp_path, embedding_dtype="fp8")
    consumer = _connector("ec_consumer", tmp_path)
    # Rows with magnitudes from 1e-3 to 1e3, as a scale for each row must hold.
    embedding = (torch.randn(72, 64) * torch.logspace(-3, 3, 72)[:, None]).to(
        torch.bfloat16
    )

    producer.save_caches({"image": embedding}, "image")

    published = _file_tensors(tmp_path, "image")
    assert published["ec_cache"].dtype == torch.float8_e4m3fn
    assert published["ec_cache"].shape == embedding.shape
    assert published["scale"].shape == (72, 1)
    loaded: dict[str, torch.Tensor] = {}
    _load(consumer, ["image"], loaded)
    restored = loaded["image"]
    assert restored.dtype == torch.bfloat16
    assert torch.isfinite(restored).all()
    error = (restored.float() - embedding.float()).abs()
    assert (error <= _fp8_error_bound(embedding)).all()
    # The largest value of each row is exact up to the bfloat16 rounding.
    row_max = embedding.float().abs().amax(dim=1)
    assert torch.allclose(restored.float().abs().amax(dim=1), row_max, rtol=1 / 128)


def test_fp8_keeps_rows_of_zeros_and_the_sign(tmp_path):
    producer = _connector("ec_producer", tmp_path, embedding_dtype="fp8")
    consumer = _connector("ec_consumer", tmp_path)
    embedding = torch.tensor(
        [[0.0, 0.0, 0.0], [448.0, -448.0, 1.0], [-3.0, 0.0, 3.0]]
    ).to(torch.bfloat16)

    producer.save_caches({"image": embedding}, "image")

    loaded: dict[str, torch.Tensor] = {}
    _load(consumer, ["image"], loaded)
    assert torch.equal(loaded["image"], embedding)


def test_fp8_item_keeps_its_row_bucket_and_row_count(tmp_path):
    """The float8 file of a layout-free producer still has the bucket rows."""
    producer = _connector("ec_producer", tmp_path, embedding_dtype="fp8")
    consumer = _connector("ec_consumer", tmp_path)
    producer.configure_row_handles([64, 128])
    device_tensor = torch.empty(0)
    upload = Mock(return_value=device_tensor)
    consumer.configure_row_handles([64, 128], upload=upload)
    batch_output = torch.randn(128, 16).to(torch.bfloat16)
    (item,) = split_batch_output(batch_output, [72])

    with patch.object(tpu_example_connector, "synchronize_tensors"):
        producer.save_caches({"image": item}, "image")

    published = _file_tensors(tmp_path, "image")
    assert published["ec_cache"].dtype == torch.float8_e4m3fn
    assert published["ec_cache"].shape == (128, 16)
    assert int(published["num_rows"]) == 72
    loaded: dict[str, EncoderRows] = {}
    _load(consumer, ["image"], loaded, device="tpu")
    (uploaded,) = upload.call_args.args
    assert uploaded.dtype == torch.bfloat16 and uploaded.shape == (128, 16)
    error = (uploaded[:72].float() - batch_output[:72].float()).abs()
    assert (error <= _fp8_error_bound(batch_output[:72])).all()
    assert loaded["image"].source is device_tensor
    assert len(loaded["image"]) == 72


def test_unknown_embedding_dtype_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="embedding_dtype 'int8'"):
        _connector("ec_producer", tmp_path, embedding_dtype="int8")


def _scheduler_side(ec_role, storage_path):
    return TPUECExampleConnector(
        _vllm_config(ec_role, storage_path), ECConnectorRole.SCHEDULER
    )


def _request(*mm_hashes):
    return SimpleNamespace(
        request_id="request",
        mm_features=[SimpleNamespace(identifier=mm_hash) for mm_hash in mm_hashes],
    )


def test_producer_publishes_again_an_item_whose_file_is_gone(tmp_path):
    """The file server deletes files; the encoder cache can outlive them.

    The encoder does not run for an item that its cache holds, so no save
    follows. The scheduler side names the item, and the worker side publishes
    it from the encoder cache before the step.
    """
    scheduler_side = _scheduler_side("ec_producer", tmp_path)
    worker_side = _connector("ec_producer", tmp_path)
    consumer = _connector("ec_consumer", tmp_path)
    embedding = torch.randn(4, 8)
    encoder_cache = {"cached": embedding}

    assert scheduler_side.ensure_cache_available(_request("cached", "new"), 0)
    metadata = scheduler_side.build_connector_meta(Mock())
    worker_side.bind_connector_metadata(metadata)
    worker_side.start_save_caches(encoder_cache=encoder_cache)
    worker_side.clear_connector_metadata()

    assert metadata.publish_again == ["cached", "new"]
    assert metadata.mm_datas == []
    # "new" is not encoded yet: the encoder step of this request publishes it.
    assert os.listdir(tmp_path) == ["cached"]
    loaded: dict[str, torch.Tensor] = {}
    _load(consumer, ["cached"], loaded)
    assert torch.equal(loaded["cached"], embedding)
    # The list is for one step.
    assert scheduler_side.build_connector_meta(Mock()).publish_again == []


def test_producer_renews_the_file_time_of_an_item_that_a_request_uses(tmp_path):
    """The file server deletes a file a retention time after its last use."""
    scheduler_side = _scheduler_side("ec_producer", tmp_path)
    worker_side = _connector("ec_producer", tmp_path)
    worker_side.save_caches({"image": torch.zeros(4, 8)}, "image")
    path = tmp_path / "image" / "encoder_cache.safetensors"
    os.utime(path, (1_000, 1_000))

    assert scheduler_side.ensure_cache_available(_request("image"), 0)

    assert path.stat().st_mtime > 1_000
    assert scheduler_side.build_connector_meta(Mock()).publish_again == []


def test_consumer_does_not_publish(tmp_path):
    scheduler_side = _scheduler_side("ec_consumer", tmp_path)

    assert scheduler_side.ensure_cache_available(_request("image"), 0)

    assert scheduler_side.build_connector_meta(Mock()).publish_again == []
    assert not any(tmp_path.iterdir())


def test_conversion_threads_sets_target_from_single_thread_and_restores():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with tpu_example_connector._conversion_threads():
            assert torch.get_num_threads() == tpu_example_connector._CONVERSION_THREADS
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(previous)


def test_consumer_shards_bucket_upload_across_tp_ranks_and_all_gathers(tmp_path):
    """Under TP > 1, each rank uploads 1/TP of the rows and all-gathers."""
    producer = _connector("ec_producer", tmp_path)
    producer.configure_row_handles([64, 128])
    batch_output = torch.randn(128, 16).to(torch.bfloat16)
    (item,) = split_batch_output(batch_output, [72])
    with patch.object(tpu_example_connector, "synchronize_tensors"):
        producer.save_caches({"image": item}, "image")

    tp_size = 4
    uploaded_by_rank: list[torch.Tensor] = []

    def _make_tp_group(rank: int):
        def all_gather(local_dev: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            assert local_dev.shape == (128 // tp_size, 16)
            assert torch.equal(local_dev, batch_output[rank * 32 : (rank + 1) * 32])
            return batch_output.clone()

        return SimpleNamespace(
            world_size=tp_size, rank_in_group=rank, all_gather=all_gather
        )

    for rank in range(tp_size):
        consumer = _connector("ec_consumer", tmp_path)

        def upload(tensor: torch.Tensor) -> torch.Tensor:
            assert tensor.is_contiguous()
            uploaded_by_rank.append(tensor.clone())
            return tensor

        consumer.configure_row_handles([64, 128], upload=upload)
        loaded: dict[str, EncoderRows] = {}
        with (
            patch.object(
                tpu_example_connector,
                "_tp_shard_group",
                return_value=_make_tp_group(rank),
            ),
            patch.object(tpu_example_connector, "synchronize_tensors") as sync,
        ):
            _load(consumer, ["image"], loaded, device="tpu")

        assert isinstance(loaded["image"], EncoderRows)
        assert torch.equal(loaded["image"].source, batch_output)
        assert loaded["image"].rows.tolist() == list(range(72))
        sync.assert_called_once_with([loaded["image"].source], wait=False)

    assert len(uploaded_by_rank) == tp_size
    assert torch.equal(torch.cat(uploaded_by_rank, dim=0), batch_output)


def test_consumer_falls_back_to_full_upload_when_bucket_not_divisible_by_tp(tmp_path):
    producer = _connector("ec_producer", tmp_path)
    producer.configure_row_handles([12])
    embedding = torch.randn(10, 8).to(torch.bfloat16)
    producer.save_caches({"image": embedding}, "image")

    consumer = _connector("ec_consumer", tmp_path)
    upload = Mock(side_effect=lambda tensor: tensor)
    consumer.configure_row_handles([12], upload=upload)
    tp_group = SimpleNamespace(world_size=8, rank_in_group=0, all_gather=Mock())
    loaded: dict[str, EncoderRows] = {}

    with (
        patch.object(tpu_example_connector, "_tp_shard_group", return_value=tp_group),
        patch.object(tpu_example_connector, "synchronize_tensors") as sync,
    ):
        _load(consumer, ["image"], loaded, device="tpu")

    (uploaded,) = upload.call_args.args
    assert uploaded.shape == (12, 8)
    assert torch.equal(uploaded[:10], embedding)
    tp_group.all_gather.assert_not_called()
    sync.assert_not_called()
