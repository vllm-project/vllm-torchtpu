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
"""The in-graph RoPE switch, read from `--additional-config`.

Kept apart from `rope_in_graph` so the platform can validate the value at
startup without importing vLLM's rotary layers.
"""

from typing import TYPE_CHECKING

from vllm_torchtpu.additional_config_flags import additional_config_bool
from vllm_torchtpu.additional_config_sections import TPU_ROPE_IN_GRAPH_KEY as KEY

if TYPE_CHECKING:
    from vllm.config import VllmConfig


# Compute rotary cos/sin in-graph from positions instead of indexing a
# precomputed [max_position, rotary_dim] HBM table. Off by default; set to
# true in `--additional-config` to compute them in-graph.
# TODO(#2747): turn it on by default once in-graph RoPE is as fast as the
# table (for example with cos/sin computed once per forward instead of in
# every rotary call); remove this key together with TPU_ROPE_CACHE_TRUNCATE
# and TPU_ROPE_CACHE_ROW_MAJOR one release after that.
def in_graph_enabled(vllm_config: "VllmConfig | None") -> bool:
    """Returns whether in-graph RoPE is enabled (off unless set, and without a
    VllmConfig); a non-bool raises."""
    return additional_config_bool(vllm_config, KEY)
