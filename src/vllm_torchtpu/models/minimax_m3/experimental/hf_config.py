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
"""MiniMax M3 text-config fields under both config schemas.

The served reference ran vLLM 0.32/0.33, whose MiniMaxM3TextConfig keeps the
checkpoint's `sparse_attention_config` dict, `moe_layer_freq` and
`hidden_act="swigluoai"`. vLLM >= 0.34 parses the checkpoint with
transformers' MiniMaxM3VLTextConfig, which flattens the sparse settings
(`index_*`, `layer_types`), turns `moe_layer_freq` into
`mlp_layer_types` and normalizes `hidden_act` to "silu" (the SwiGLU-OAI
gate is computed from `swiglu_alpha` / `swiglu_limit`). These helpers give
the reference's view either way; framework-free.
"""

from typing import Any


def sparse_attention_config(config: Any) -> dict[str, Any] | None:
    cfg = getattr(config, "sparse_attention_config", None)
    if cfg is not None:
        return cfg
    layer_types = getattr(config, "layer_types", None)
    if layer_types is None or getattr(config, "index_block_size", None) is None:
        return None
    return {
        "use_sparse_attention": True,
        "sparse_attention_freq": [int(t == "minimax_m3_sparse") for t in layer_types],
        "sparse_block_size": config.index_block_size,
        "sparse_index_dim": config.index_head_dim,
        "sparse_num_index_heads": config.index_n_heads,
        "sparse_topk_blocks": config.index_topk_blocks,
        "sparse_local_block": getattr(config, "index_local_blocks", 0),
        # Not carried by the flat schema; the checkpoint's values.
        "sparse_score_type": "max",
        "sparse_init_block": 0,
    }


def moe_layer_freq(config: Any) -> list[int]:
    freq = getattr(config, "moe_layer_freq", None)
    if freq is not None:
        return list(freq)
    return [int(t == "sparse") for t in config.mlp_layer_types]


def hidden_act(config: Any) -> str:
    act = config.hidden_act
    if act == "silu" and getattr(config, "swiglu_alpha", None) is not None:
        # transformers' normalization of the checkpoint's "swigluoai".
        return "swigluoai"
    return act
