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
"""NemotronHForCausalLM on TPU.

vLLM's NemotronH runs unchanged on the TPU layers: its Mamba-2 mixers build as
`VllmMambaMixer2`, its non-gated relu2 experts run the unquantized GMM path
(`adapter/moe.py`, installed by `patch.py`) and its attention layers the
ragged paged attention backend.
"""

import torch
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models import nemotron_h

from vllm_torchtpu.layers.adapter import ir_ops
from vllm_torchtpu.models.mamba.ops.mamba_mixer2 import mamba2_recurrent_state_shape


class NemotronHForCausalLM(nemotron_h.NemotronHForCausalLM):
    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        # `VllmMambaMixer2.get_state_dtype` keeps the conv state in float32;
        # the model-level sizing must declare the dtype the layers allocate.
        _, *rest = super().get_mamba_state_dtype_from_config(vllm_config)
        return (torch.float32, *rest)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        # `VllmMambaMixer2.get_state_shape` stores the SSM state transposed.
        conv_shape, ssm_shape, *rest = super().get_mamba_state_shape_from_config(
            vllm_config
        )
        return conv_shape, mamba2_recurrent_state_shape(*ssm_shape), *rest

    def process_weights_after_loading(self) -> None:
        # The `tpu` RMSNorm providers convert the weight to float32 on every
        # call; in bf16 that is one serial convert per norm (53) per step.
        if not ir_ops.tpu_rms_norm_selected():
            return
        for module in self.modules():
            if isinstance(module, RMSNorm) and module.has_weight:
                module.weight.data = module.weight.data.to(torch.float32)

    def get_model_all_reduce(self):
        """tpu_communicator.SupportsModelAllReduce: decode steps all-reduce in
        one Pallas call (`adapter/all_reduce.py`)."""
        from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import (
            all_reduce,
        )

        return all_reduce.DecodeAllReduce()
