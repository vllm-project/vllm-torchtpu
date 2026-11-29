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
"""

import os
from collections.abc import Sequence
from typing import Any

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

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.mm_encoder_rows import EncoderRows
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


class TPUECExampleConnector(ECExampleConnector):
    """vLLM's `ECExampleConnector` with a load/save path that works on TPU.

    The base class asks safetensors to load each file onto the platform's
    device, and safetensors rejects device types it does not know, "tpu"
    among them. This class reads the file on the host and uploads the tensor.

    When layout-free encoder outputs (`EncoderRows`) are active, the producer
    copies each fixed-shape batch output to the host once per step and slices
    items on the host, while the consumer pads loaded embeddings on the host
    to the smallest precompiled output-row bucket before uploading them and
    wrapping them in `EncoderRows`. The on-disk `.safetensors` format is
    unchanged.
    """

    supports_row_handles: bool = True

    def __init__(self, vllm_config: VllmConfig, role: ECConnectorRole) -> None:
        super().__init__(vllm_config=vllm_config, role=role)
        self._row_buckets: tuple[int, ...] = ()
        # Maps id(source) -> (source_ref, host_copy) within a single step so
        # multiple items from the same encoder batch output trigger one D2H
        # copy and Python cannot reuse id(source) while cached.
        self._host_sources: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def configure_row_handles(self, row_buckets: Sequence[int]) -> None:
        """Register precompiled output-row bucket sizes for fixed-shape loads."""
        self._row_buckets = tuple(sorted({int(b) for b in row_buckets if b > 0}))

    def clear_connector_metadata(self) -> None:
        self._host_sources.clear()
        super().clear_connector_metadata()

    def save_caches(
        self, encoder_cache: dict[str, Any], mm_hash: str, **kwargs
    ) -> None:
        if not self.is_producer:
            return
        ec_cache = encoder_cache[mm_hash]
        if isinstance(ec_cache, EncoderRows):
            tensor = self._host_rows(ec_cache)
        else:
            with gpu_sync_allowed():
                tensor = ec_cache.detach().cpu()
        self._publish(mm_hash, tensor)
        logger.debug("Save cache successful for mm_hash %s", mm_hash)

    def _host_rows(self, ec_cache: EncoderRows) -> torch.Tensor:
        """Returns the rows of one item as a host tensor."""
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
        if len(rows) == 0:
            return host_source[:0].contiguous()
        if int(rows[-1]) - int(rows[0]) + 1 == len(rows) and (
            len(rows) == 1 or bool(np.all(np.diff(rows) == 1))
        ):
            return host_source[int(rows[0]) : int(rows[-1]) + 1].contiguous()
        return host_source[torch.from_numpy(rows)].contiguous()

    def _publish(self, mm_hash: str, tensor: torch.Tensor) -> None:
        """Writes the file of one embedding under its final name in one step.

        A reader on this host or a fetch from another host (ec_file_server)
        then never sees a part of the file.
        """
        filename = self._generate_filename_debug(mm_hash)
        partial = f"{filename}.{os.getpid()}.tmp"
        try:
            safetensors.torch.save_file({"ec_cache": tensor}, partial)
        except (FileNotFoundError, safetensors.SafetensorError):
            if os.path.isdir(os.path.dirname(partial)):
                raise
            # The retention sweep of ec_file_server removed the folder between
            # its creation and the write.
            self._generate_foldername_debug(mm_hash)
            safetensors.torch.save_file({"ec_cache": tensor}, partial)
        os.replace(partial, filename)

    def start_load_caches(self, encoder_cache: dict[str, Any], **kwargs) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECExampleConnectorMetadata)
        device = current_platform.device_type
        for mm_data in metadata.mm_datas:
            if mm_data.mm_hash in encoder_cache:
                continue
            filename = self._generate_filename_debug(mm_data.mm_hash)
            ec_cache = safetensors.torch.load_file(filename)["ec_cache"]
            num_rows = ec_cache.shape[0] if ec_cache.ndim == 2 else -1
            target = (
                next((b for b in self._row_buckets if b >= num_rows), None)
                if num_rows >= 0
                else None
            )
            if target is not None:
                if num_rows == target:
                    padded = ec_cache
                else:
                    padded = ec_cache.new_zeros((target, ec_cache.shape[1]))
                    if num_rows > 0:
                        padded[:num_rows].copy_(ec_cache)
                # Blocking: the host tensor is dropped when this iteration ends.
                device_source = padded.to(device)
                encoder_cache[mm_data.mm_hash] = EncoderRows(
                    device_source, np.arange(num_rows, dtype=np.int64)
                )
            else:
                # Blocking: the host tensor is dropped when this iteration ends.
                encoder_cache[mm_data.mm_hash] = ec_cache.to(device)
            logger.debug("Success load encoder cache for hash %s", mm_data.mm_hash)
