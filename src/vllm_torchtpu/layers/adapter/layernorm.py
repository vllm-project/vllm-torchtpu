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
"""TPU out-of-tree GemmaRMSNorm with optional post-load weight folding.

Upstream ``GemmaRMSNorm.forward_native`` evaluates ``self.weight.float() + 1.0``
on every forward call. On XLA/TPU, the ``+ 1.0`` fuses into the norm/consumer
fusions, but the per-layer ``bf16 -> f32`` weight cast emits a standalone
unfused ``convert`` op per norm per forward step.

When ``--additional-config '{"tpu_fold_gemma_rmsnorm_weight": true}'`` is set,
``TpuGemmaRMSNorm`` pre-computes ``self.weight.float() + 1.0`` once in
``process_weights_after_loading()`` into the non-persistent fp32 buffer
``_folded_weight`` while keeping ``self.weight`` untouched in the model dtype
(preserving ``state_dict()``, ``dummy_weight_value: 0.0``, and direct readers of
``self.weight``).

Why opt-in (off by default):
* Computing ``y * fl(1 + w)`` vs XLA's distributed ``y + (y * w)`` can differ by
  1 fp32 ULP at rounding midpoints across layers.
* RL ``weight_sync`` copies ``self.weight`` shards in place without re-running
  ``process_weights_after_loading()``.
"""

from __future__ import annotations

import torch
from vllm import ir
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.layernorm import GemmaRMSNorm

from vllm_torchtpu import additional_config_flags
from vllm_torchtpu.utils import synchronize_tensors

# Non-persistent fp32 buffer holding pre-folded `weight + 1.0`; AOT export lays
# it out as a replicated weight rather than a small constant.
FOLDED_WEIGHT_BUFFER = "_folded_weight"


@GemmaRMSNorm.register_oot
class TpuGemmaRMSNorm(GemmaRMSNorm):
    """Out-of-tree ``GemmaRMSNorm`` with opt-in post-load fp32 weight folding."""

    _folded_weight: torch.Tensor | None

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__(hidden_size, eps)
        vllm_config = get_current_vllm_config_or_none()
        key = additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY
        self._fold_weight = additional_config_flags.additional_config_bool(
            vllm_config, key
        )
        if (
            self._fold_weight
            and vllm_config is not None
            and vllm_config.weight_transfer_config is not None
        ):
            raise NotImplementedError(
                f"additional_config[{key!r}] is incompatible with "
                "weight_transfer_config (RL weight sync): RL weight updates copy "
                f"self.weight in place without refolding {FOLDED_WEIGHT_BUFFER}."
            )
        # Non-persistent so checkpoint loading, state_dict(), and callers that
        # read raw `self.weight` see unchanged stock behavior.
        self.register_buffer(FOLDED_WEIGHT_BUFFER, None, persistent=False)

    def process_weights_after_loading(self) -> None:
        """Fold ``self.weight.float() + 1.0`` once into ``_folded_weight``."""
        if not self._fold_weight:
            self._folded_weight = None
            return
        with torch.no_grad():
            folded = self.weight.detach().float() + 1.0
            if (
                self._folded_weight is not None
                and self._folded_weight.shape == folded.shape
                and self._folded_weight.dtype == folded.dtype
                and self._folded_weight.device == folded.device
            ):
                # Reuse buffer storage across repeated calls or in-place reloads.
                self._folded_weight.copy_(folded)
            else:
                self._folded_weight = folded
            if self._folded_weight.device.type == "tpu":
                # Materialize eagerly so post-load HBM profiling counts it and
                # forward steps do not compile/execute the upcast+add on first run.
                synchronize_tensors([self._folded_weight])

    def forward_native(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        weight = (
            self._folded_weight
            if self._folded_weight is not None
            else self.weight.float() + 1.0
        )
        if residual is None:
            return ir.ops.rms_norm(x, weight, self.variance_epsilon)
        return ir.ops.fused_add_rms_norm(x, residual, weight, self.variance_epsilon)
