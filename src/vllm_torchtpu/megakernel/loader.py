# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ``megakernel`` load format: the model without weights.

``--load-format megakernel`` selects the megakernel backend
(``megakernel.backend``); the runner loads the stock model with the load
format of its loader options instead. This loader builds a model whose
attention layers only declare their KV cache specs (a family's
``register_kv_layers``, such as a drafter's) on the meta device: no
parameter takes memory, nothing is loaded into it and no weight processing
runs.

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``src/vllm_torchtpu/megakernel/loader.py``.
"""

import torch
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.megakernel.backend import LOAD_FORMAT


@register_model_loader(LOAD_FORMAT)
class MegakernelModelLoader(BaseModelLoader):
    """See the module docstring."""

    def download_model(self, model_config) -> None:
        pass  # nothing to download: no weights are loaded

    def load_weights(self, model, model_config) -> None:
        pass  # the model stays on the meta device

    def load_model(self, vllm_config, model_config, prefix: str = ""):
        with set_default_torch_dtype(model_config.dtype), torch.device("meta"):
            model = initialize_model(
                vllm_config=vllm_config, model_config=model_config, prefix=prefix
            )
        return model.eval()
