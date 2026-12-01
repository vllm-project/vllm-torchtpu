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
"""The MiniMax M3 runner: the stock TPU runner plus the experimental tier's
runner-side registrations (`hooks.register_runtime`), which worker processes
need before the model loads."""

from vllm_torchtpu.models.minimax_m3.experimental import envs, hooks
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class MiniMaxM3Runner(TPUModelRunner):
    def __init__(self, *args, **kwargs) -> None:
        hooks.register_runtime()
        super().__init__(*args, **kwargs)

    def load_model(self) -> None:
        super().load_model()
        if envs.TPU_DRAFT_DCP_PAIR_MERGE and self._is_async_drafter:
            # After the Pallas all-reduce: the exchange runs over its mesh.
            from vllm_torchtpu.models.minimax_m3.experimental.cp_draft_attention import (  # noqa: E501
                arm_pair_merge,
            )

            arm_pair_merge(self._async_drafter.draft_model)
