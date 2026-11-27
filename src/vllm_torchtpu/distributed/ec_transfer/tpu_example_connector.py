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

import safetensors.torch  # pyrefly: ignore[missing-import]
import torch
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnector,
    ECExampleConnectorMetadata,
)
from vllm.platforms import current_platform

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class TPUECExampleConnector(ECExampleConnector):
    """vLLM's `ECExampleConnector` with a load step that works on TPU.

    The base class asks safetensors to load each file onto the platform's
    device, and safetensors rejects device types it does not know, "tpu"
    among them. This class reads the file on the host and uploads the tensor.
    """

    def start_load_caches(
        self, encoder_cache: dict[str, torch.Tensor], **kwargs
    ) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECExampleConnectorMetadata)
        for mm_data in metadata.mm_datas:
            if mm_data.mm_hash in encoder_cache:
                continue
            filename = self._generate_filename_debug(mm_data.mm_hash)
            ec_cache = safetensors.torch.load_file(filename)["ec_cache"]
            # Blocking: the host tensor is dropped when this iteration ends.
            encoder_cache[mm_data.mm_hash] = ec_cache.to(current_platform.device_type)
            logger.debug("Success load encoder cache for hash %s", mm_data.mm_hash)
