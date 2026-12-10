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
"""MiMo-V2 serving defaults on TPU."""

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu import rope_in_graph_flag

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class TPUMiMoV2Config(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        # MiMo's two rotary tables are [max_position_embeddings (1M), 64] each;
        # indexing them costs a whole-table relayout every step, while the rows
        # a step needs are cheap to compute from positions. A user can still
        # pass false.
        vllm_config.additional_config.setdefault(rope_in_graph_flag.KEY, True)
