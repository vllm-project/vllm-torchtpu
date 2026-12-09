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
"""File-based encoder-cache (EC) connector for TPU.

Select it with:

    --ec-transfer-config '{"ec_connector": "TPUECExampleConnector",
        "ec_connector_module_path":
            "vllm_torchtpu.distributed.ec_transfer.tpu_example_connector",
        "ec_role": "ec_consumer",
        "ec_connector_extra_config": {"shared_storage_path": "/dev/shm/ec"}}'

A producer with `"embedding_dtype": "fp8"` in `ec_connector_extra_config`
publishes each embedding as float8_e4m3fn with one scale for each row, which
halves the bytes of a bfloat16 embedding. A consumer reads both formats.
"""

import contextlib
import os
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import safetensors.torch  # pyrefly: ignore[missing-import]
import torch
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnector,
    ECExampleConnectorMetadata,
)
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.mm_encoder_rows import EncoderRows
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Key of the row count of an item in a file whose `ec_cache` holds more rows.
_NUM_ROWS = "num_rows"
# Key of the row scales of a file whose `ec_cache` is float8_e4m3fn.
_SCALE = "scale"
_FP8_MAX = 448.0
# Threads of one float8 conversion. A vLLM process can have 1 torch thread
# (174 ms to convert a 1080p embedding back) or one for each CPU of the
# instance; with the latter, the TP ranks of a host, which convert at the same
# time, slow each other down.
_CONVERSION_THREADS = 8
_CONVERSION_LOCK = threading.Lock()


@dataclass
class TPUECConnectorMetadata(ECExampleConnectorMetadata):
    """The items to load, and the items that a producer must publish again."""

    publish_again: list[str]

    def __init__(self) -> None:
        super().__init__()
        self.publish_again = []


class TPUECExampleConnector(ECExampleConnector):
    """vLLM's `ECExampleConnector` with a load/save path that works on TPU.

    The base class asks safetensors to load each file onto the platform's
    device, and safetensors rejects device types it does not know, "tpu"
    among them. This class reads the file on the host and uploads the tensor.

    When layout-free encoder outputs (`EncoderRows`) are active, the producer
    copies each fixed-shape batch output to the host once per step and slices
    items on the host. It publishes each item with the rows of its precompiled
    output-row bucket, so that a consumer with the same buckets uploads the
    file as it is: `ec_cache` holds the bucket rows and `num_rows` the rows of
    the item. The consumer pads on the host only if the file has another row
    count than its bucket, and wraps the uploaded tensor in `EncoderRows`.

    A published file can be deleted (ec_file_server deletes after a retention
    time). The producer therefore renews the file time for each request that
    uses an item, and publishes an item again if its file is gone while the
    encoder cache still holds it: for such an item the encoder does not run,
    so `save_caches` is not called.
    """

    supports_row_handles: bool = True
    supports_tp_sharded_load: bool = True

    def __init__(self, vllm_config: VllmConfig, role: ECConnectorRole) -> None:
        super().__init__(vllm_config=vllm_config, role=role)
        transfer_config = vllm_config.ec_transfer_config
        assert transfer_config is not None
        embedding_dtype = transfer_config.get_from_extra_config("embedding_dtype", None)
        if embedding_dtype not in (None, "fp8"):
            raise ValueError(
                f"Unsupported embedding_dtype {embedding_dtype!r} in "
                'ec_connector_extra_config. Use "fp8", or omit the key to '
                "publish embeddings in the dtype of the model."
            )
        self._publish_fp8 = embedding_dtype == "fp8"
        self._row_buckets: tuple[int, ...] = ()
        self._upload: Callable[[torch.Tensor], torch.Tensor] | None = None
        # Maps id(source) -> (source_ref, host_copy) within a single step so
        # multiple items from the same encoder batch output trigger one D2H
        # copy and Python cannot reuse id(source) while cached.
        self._host_sources: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # Scheduler side of a producer: items of scheduled requests that have
        # no file.
        self._publish_again: set[str] = set()

    def configure_row_handles(
        self,
        row_buckets: Sequence[int],
        upload: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Register precompiled output-row bucket sizes for fixed-shape loads.

        `upload` is the non-blocking host-to-device copy of the model runner,
        which keeps the host tensor alive until the device has read it.
        Without it, a load blocks until the copy ends.
        """
        self._row_buckets = tuple(sorted({int(b) for b in row_buckets if b > 0}))
        self._upload = upload

    def _row_bucket(self, num_rows: int) -> int | None:
        """Returns the smallest precompiled row bucket that holds `num_rows`."""
        return next((b for b in self._row_buckets if b >= num_rows), None)

    def clear_connector_metadata(self) -> None:
        self._host_sources.clear()
        super().clear_connector_metadata()

    def ensure_cache_available(
        self, request: "Request", num_computed_tokens: int
    ) -> bool:
        if self.is_producer:
            for feature in request.mm_features:
                filename = self._generate_filename_debug(
                    feature.identifier, create_folder=False
                )
                try:
                    # This request uses the file: keep it for one more
                    # retention time.
                    os.utime(filename)
                except FileNotFoundError:
                    self._publish_again.add(feature.identifier)
        return super().ensure_cache_available(request, num_computed_tokens)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> TPUECConnectorMetadata:
        metadata = TPUECConnectorMetadata()
        metadata.mm_datas = super().build_connector_meta(scheduler_output).mm_datas
        metadata.publish_again = sorted(self._publish_again)
        self._publish_again.clear()
        return metadata

    def start_save_caches(self, **kwargs: Any) -> None:
        """Publish the items of this step that the encoder cache holds and
        that have no file. The encoder does not run for them."""
        metadata = self._get_connector_metadata()
        encoder_cache = kwargs.get("encoder_cache")
        if encoder_cache is None or not isinstance(metadata, TPUECConnectorMetadata):
            return
        for mm_hash in metadata.publish_again:
            if mm_hash in encoder_cache and not self._found_match_for_mm_data(mm_hash):
                self.save_caches(encoder_cache, mm_hash)

    def save_caches(
        self, encoder_cache: dict[str, Any], mm_hash: str, **kwargs
    ) -> None:
        if not self.is_producer:
            return
        ec_cache = encoder_cache[mm_hash]
        if isinstance(ec_cache, EncoderRows):
            tensors = self._host_item(ec_cache)
        else:
            with gpu_sync_allowed():
                tensors = {"ec_cache": ec_cache.detach().cpu()}
        if self._publish_fp8 and tensors["ec_cache"].ndim == 2:
            tensors.update(_quantize_fp8(tensors["ec_cache"]))
        self._publish(mm_hash, tensors)
        logger.debug("Save cache successful for mm_hash %s", mm_hash)

    def _host_item(self, ec_cache: EncoderRows) -> dict[str, torch.Tensor]:
        """Returns the tensors to publish for one item of a batch output."""
        source = ec_cache.source
        cached = self._host_sources.get(id(source))
        if cached is not None and cached[0] is source:
            host_source = cached[1]
        else:
            with gpu_sync_allowed():
                synchronize_tensors(source, wait=True)
                host_source = source.detach().cpu()
            self._host_sources[id(source)] = (source, host_source)

        rows = ec_cache.rows
        num_rows = len(rows)
        if num_rows == 0:
            return {"ec_cache": host_source[:0].contiguous()}
        first = int(rows[0])
        contiguous = int(rows[-1]) - first + 1 == num_rows and (
            num_rows == 1 or bool(np.all(np.diff(rows) == 1))
        )
        target = self._row_bucket(num_rows)
        if target is None or target == num_rows:
            item = (
                host_source[first : first + num_rows]
                if contiguous
                else host_source[torch.from_numpy(rows)]
            )
            return {"ec_cache": item.contiguous()}
        if contiguous and first == 0 and host_source.shape[0] == target:
            # No copy: the item is alone in a batch output of its bucket size.
            # The other rows are the padding of this output, and a consumer
            # never reads them.
            padded = host_source
        else:
            # Zeros, not the rows after the item: they can be the rows of
            # another item.
            padded = host_source.new_zeros((target, *host_source.shape[1:]))
            padded[:num_rows].copy_(
                host_source[first : first + num_rows]
                if contiguous
                else host_source[torch.from_numpy(rows)]
            )
        return {"ec_cache": padded, _NUM_ROWS: torch.tensor(num_rows)}

    def _publish(self, mm_hash: str, tensors: dict[str, torch.Tensor]) -> None:
        """Writes the file of one embedding under its final name in one step.

        A reader on this host or a fetch from another host (ec_file_server)
        then never sees a part of the file.
        """
        filename = self._generate_filename_debug(mm_hash)
        partial = f"{filename}.{os.getpid()}.tmp"
        try:
            safetensors.torch.save_file(tensors, partial)
        except (FileNotFoundError, safetensors.SafetensorError):
            if os.path.isdir(os.path.dirname(partial)):
                raise
            # The retention sweep of ec_file_server removed the folder between
            # its creation and the write.
            self._generate_foldername_debug(mm_hash)
            safetensors.torch.save_file(tensors, partial)
        os.replace(partial, filename)

    def _in_model_dtype(
        self, tensors: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Returns the tensors of a file, with a float8 `ec_cache` converted
        back to the dtype of the model."""
        if _SCALE not in tensors:
            return tensors
        restored = dict(tensors)
        restored["ec_cache"] = _dequantize_fp8(
            tensors["ec_cache"],
            restored.pop(_SCALE),
            self._vllm_config.model_config.dtype,
        )
        return restored

    def _upload_bucket_rows(
        self,
        ec_cache: torch.Tensor,
        device: str,
        tp_group: Any | None,
    ) -> torch.Tensor:
        """Uploads a bucket-sized 2D host tensor onto the device.

        When TP > 1 is active and the bucket row count divides evenly by the TP
        world size, each TP rank uploads only its contiguous `1 / tp_size` row
        slice and reconstructs the full tensor via `all_gather(dim=0)`. This
        cuts host-to-TPU PCIe traffic by `tp_size`x while returning a
        materialized device buffer identical to a full upload.
        """
        target = ec_cache.shape[0]
        if tp_group is not None and target % tp_group.world_size == 0:
            chunk = target // tp_group.world_size
            rank = tp_group.rank_in_group
            local_host = ec_cache[rank * chunk : (rank + 1) * chunk]
            if not local_host.is_contiguous():
                local_host = local_host.contiguous()
            local_dev = (
                self._upload(local_host)
                if self._upload is not None
                else local_host.to(device)
            )
            device_source = tp_group.all_gather(local_dev, dim=0)
            # Materialize as a standalone device buffer so EncoderEmbeds.gather
            # hits the precompiled merge graph instead of retracing all_gather
            # fused into the merge.
            synchronize_tensors([device_source], wait=False)
            return device_source
        if self._upload is not None:
            return self._upload(ec_cache)
        # Blocking: the host tensor is dropped when this iteration ends.
        return ec_cache.to(device)

    def start_load_caches(self, encoder_cache: dict[str, Any], **kwargs) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECExampleConnectorMetadata)
        device = current_platform.device_type
        tp_group = _tp_shard_group()
        for mm_data in metadata.mm_datas:
            if mm_data.mm_hash in encoder_cache:
                continue
            filename = self._generate_filename_debug(mm_data.mm_hash)
            # The tensors map the file: the upload reads its pages.
            tensors = self._in_model_dtype(safetensors.torch.load_file(filename))
            ec_cache = tensors["ec_cache"]
            if ec_cache.ndim != 2:
                # Blocking: the host tensor is dropped when this iteration ends.
                encoder_cache[mm_data.mm_hash] = ec_cache.to(device)
                logger.debug("Success load encoder cache for hash %s", mm_data.mm_hash)
                continue
            num_rows = (
                int(tensors[_NUM_ROWS]) if _NUM_ROWS in tensors else ec_cache.shape[0]
            )
            target = self._row_bucket(num_rows)
            if target is None:
                # Blocking: the host tensor is dropped when this iteration ends.
                encoder_cache[mm_data.mm_hash] = ec_cache[:num_rows].to(device)
            else:
                if ec_cache.shape[0] != target:
                    # The producer has other row buckets, or none.
                    padded = ec_cache.new_zeros((target, ec_cache.shape[1]))
                    padded[:num_rows].copy_(ec_cache[:num_rows])
                    ec_cache = padded
                device_source = self._upload_bucket_rows(ec_cache, device, tp_group)
                encoder_cache[mm_data.mm_hash] = EncoderRows(
                    device_source, np.arange(num_rows, dtype=np.int64)
                )
            logger.debug("Success load encoder cache for hash %s", mm_data.mm_hash)


def _tp_shard_group() -> Any | None:
    """Returns the TP group when TP > 1 is initialized, else None."""
    from vllm.distributed.parallel_state import (
        get_tp_group,
        model_parallel_is_initialized,
    )

    if not model_parallel_is_initialized():
        return None
    tp_group = get_tp_group()
    if tp_group.world_size <= 1:
        return None
    return tp_group


@contextlib.contextmanager
def _conversion_threads() -> Iterator[None]:
    """Runs one float8 conversion of the process with a few threads."""
    with _CONVERSION_LOCK:
        previous = torch.get_num_threads()
        torch.set_num_threads(_CONVERSION_THREADS)
        try:
            yield
        finally:
            torch.set_num_threads(previous)


def _quantize_fp8(values: torch.Tensor) -> dict[str, torch.Tensor]:
    """Returns the float8_e4m3fn values and the row scales of an embedding.

    The largest magnitude of each row maps to the largest float8 value, so a
    row with small values keeps its relative precision.
    """
    with _conversion_threads():
        values = values.to(torch.float32)
        scale = values.abs().amax(dim=1, keepdim=True) / _FP8_MAX
        # A row of zeros would divide by zero.
        scale.clamp_(min=torch.finfo(torch.float32).tiny)
        # The clamp keeps a rounded quotient inside the finite float8 range.
        quantized = (values / scale).clamp_(-_FP8_MAX, _FP8_MAX)
        return {"ec_cache": quantized.to(torch.float8_e4m3fn), _SCALE: scale}


def _dequantize_fp8(
    quantized: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Returns the embedding of a float8 file in the dtype of the model."""
    with _conversion_threads():
        return (quantized.to(torch.float32) * scale).to(dtype)
