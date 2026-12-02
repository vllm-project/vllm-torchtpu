# Copyright 2025 Google LLC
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
"""Engine-config helper of the Qwen3.8 P/D tests, without the telemetry imports.

_make_vllm_config below is a byte copy of the function of the same name in
tests/distributed/test_tpu_connector.py. That module imports Raiden telemetry
names that the src/vllm_torchtpu/_forms trees do not define, so importing the
helper from it fails under Q38_FORM. Keep the two functions identical.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock


def _make_vllm_config(
    *,
    is_producer: bool = True,
    block_size: int = 16,
    enable_prefix_caching: bool = False,
    architecture: str | None = None,
    dp_rank: int = 0,
    dp_size: int = 1,
    tp_size: int = 1,
    pcp_size: int = 1,
    interleave_size: int = 1,
    pp_size: int = 1,
):
    cfg = MagicMock()
    cfg.speculative_config = None
    cfg.additional_config = {}
    cfg.kv_transfer_config.kv_role = "kv_producer" if is_producer else "kv_consumer"
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    cfg.kv_transfer_config.is_kv_producer = is_producer
    cfg.kv_transfer_config.kv_connector_extra_config = {}
    cfg.cache_config.block_size = block_size
    cfg.cache_config.enable_prefix_caching = enable_prefix_caching
    cfg.model_config.max_model_len = 64
    cfg.model_config.architecture = architecture
    cfg.model_config.hf_config = SimpleNamespace(
        num_key_value_heads=2,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=2,
        linear_value_head_dim=2,
    )
    cfg.model_config.hf_text_config = SimpleNamespace(
        linear_attn_config={"num_heads": 96}
    )
    cfg.parallel_config.data_parallel_rank = dp_rank
    cfg.parallel_config.data_parallel_size = dp_size
    cfg.parallel_config.tensor_parallel_size = tp_size
    cfg.parallel_config.prefill_context_parallel_size = pcp_size
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.cp_kv_cache_interleave_size = interleave_size
    cfg.parallel_config.pipeline_parallel_size = pp_size
    return cfg
