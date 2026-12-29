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
"""Shared config and validation helpers for batched RPA mask CPU tests."""

import jax.numpy as jnp

from vllm_torchtpu.kernels.experimental.batched_rpa import configs

NUM_Q_HEADS = 8
NUM_KV_HEADS = 2
BQ_SZ = 16
BKV_SZ = 32


def make_cfgs(
    num_seqs: int,
    *,
    causal: bool = True,
    max_mm_ranges: int = 0,
    mode: configs.RpaCase = configs.RpaCase.MIXED,
    sliding_window: int | None = None,
    cp_group_size: int | None = None,
    attention_scope: configs.AttentionScope = configs.AttentionScope.FULL,
    decode_query_size: int = 1,
) -> configs.RpaConfigs:
    return configs.RpaConfigs(
        block=configs.BlockSizes(
            bq_sz=BQ_SZ, bq_c_sz=BQ_SZ, bkv_sz=BKV_SZ, batch_size=num_seqs
        ),
        model=configs.ModelConfigs(
            num_q_heads=NUM_Q_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=128,
            mask_value=-1e9,
            sliding_window=sliding_window,
            causal=causal,
            max_mm_ranges=max_mm_ranges,
        ),
        serve=configs.ServingConfigs(
            num_seqs=num_seqs,
            page_size=16,
            total_q_tokens=num_seqs * BQ_SZ,
            num_page_indices=num_seqs * 32,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.bfloat16,
            dtype_out=jnp.float32,
            decode_query_size=decode_query_size,
            cp_group_size=cp_group_size,
            attention_scope=attention_scope,
        ),
        mode=mode,
        vmem_limit_bytes=64 * 1024 * 1024,
    )


def validate_inputs(cfgs: configs.RpaConfigs) -> None:
    """Runs `cfgs.validate_inputs` on minimal valid shapes for `make_cfgs`."""
    tokens, seqs = cfgs.serve.total_q_tokens, cfgs.serve.num_seqs
    q = jnp.zeros((tokens, NUM_Q_HEADS, 128), jnp.bfloat16)
    k = jnp.zeros((tokens, NUM_KV_HEADS, 128), jnp.bfloat16)
    kv_cache = jnp.zeros(
        (
            4,
            cfgs.serve.page_size,
            cfgs.aligned_num_kv_heads_x2 // cfgs.serve.packing_kv,
            cfgs.serve.packing_kv,
            cfgs.aligned_kv_head_dim,
        ),
        jnp.bfloat16,
    )
    int32 = lambda n: jnp.zeros((n,), jnp.int32)  # noqa: E731
    cfgs.validate_inputs(
        q, k, k, kv_cache, int32(seqs), int32(2 * seqs), int32(seqs + 1), int32(3)
    )
