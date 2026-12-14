# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""MiMoV2FlashForCausalLM on TPU.

vLLM's model (`vllm/model_executor/models/mimo_v2.py`) with one change: the
MoE router gets the bf16 hidden states instead of an fp32 copy of them. MiMo's
router weight is fp32, and vLLM casts the gate input to fp32; TorchTPU runs an
fp32 matmul as one bf16 pass, so the logits would use bf16(W). Given a bf16
input, TpuGateLinear (layers/adapter/gate_linear.py) computes the fp32 logits
from an exact bf16x3 split of W, and the input loses nothing: it is bf16
already. The attention layers get this directory's backend
(adapter/attention.py). Nothing here imports experimental/.
"""

from vllm.config import VllmConfig
from vllm.model_executor.models import mimo_v2

from vllm_torchtpu.models.mimo_v2_flash.adapter.attention import flash_attn_backend


class MiMoV2FlashForCausalLM(mimo_v2.MiMoV2FlashForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # The layers resolve FLASH_ATTN as they are built: only this model's
        # layers get the narrower-V, attention-sink backend.
        with flash_attn_backend():
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        for module in self.modules():
            if isinstance(module, mimo_v2.MiMoV2MoE):
                # MiMoV2MoE.forward casts the gate input only when this is set.
                assert hasattr(module, "gate_dtype"), "vLLM's MiMoV2MoE changed"
                module.gate_dtype = None
