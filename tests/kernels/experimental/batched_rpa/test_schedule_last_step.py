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
"""A decode schedule lays out a last step that takes a half and up to a quarter
more of its lanes as two steps, when the kernel computes narrower steps."""

from unittest import mock

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, schedule

_TPU_7X_INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
_PAGE, _BKV, _SEQS, _PAGES_PER_SEQ = 128, 256, 8, 16


def _decode_lanes(blocks_per_seq: list[int], min_batch_size: int) -> list[int]:
    """Lanes taken in each step of the decode schedule of one-token queries
    over `blocks_per_seq[s]` KV blocks per sequence."""
    num_seqs = len(blocks_per_seq)
    cfgs = configs.RpaConfigs(
        block=configs.BlockSizes(
            bq_sz=1,
            bq_c_sz=1,
            bkv_sz=_BKV,
            batch_size=8,
            min_batch_size=min_batch_size,
        ),
        model=configs.ModelConfigs(
            num_q_heads=8,
            num_kv_heads=1,
            head_dim=128,
            sm_scale=128**-0.5,
            mask_value=float(jnp.finfo(jnp.bfloat16).min),
        ),
        serve=configs.ServingConfigs(
            num_seqs=_SEQS,
            page_size=_PAGE,
            total_q_tokens=_SEQS,
            num_page_indices=_SEQS * _PAGES_PER_SEQ,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.bfloat16,
            dtype_out=jnp.bfloat16,
        ),
        vmem_limit_bytes=int(_TPU_7X_INFO.vmem_capacity_bytes),
        mode=configs.RpaCase.DECODE,
    )
    q_lens = np.zeros(_SEQS, np.int32)
    q_lens[:num_seqs] = 1
    cu_q_lens = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32)
    cache_lens = np.zeros(_SEQS, np.int32)
    # Each sequence's cache ends inside its last KV block.
    cache_lens[:num_seqs] = [n * _BKV - 7 for n in blocks_per_seq]
    cache_lens = jnp.asarray(cache_lens)
    distribution = jnp.array([num_seqs, num_seqs, num_seqs], jnp.int32)
    page_indices = jnp.arange(_SEQS * _PAGES_PER_SEQ, dtype=jnp.int32)
    with mock.patch.object(pltpu, "get_tpu_info", return_value=_TPU_7X_INFO):
        sched = schedule.generate_rpa_metadata(
            cu_q_lens,
            cache_lens,
            cache_lens,
            jnp.asarray(q_lens),
            distribution,
            page_indices,
            cfgs=cfgs,
            interpret=True,
        )
    steps = int(sched.actual_steps[0])
    s_idx = np.asarray(sched.s_idx.data).reshape(-1, 8)[:steps]
    seq_blocks = [(s, k) for s, n in enumerate(blocks_per_seq) for k in range(n)]
    k_idx = np.asarray(sched.k_idx.data).reshape(-1, 8)[:steps]
    # Every task once, in order, each step's lanes filled from lane 0.
    taken = [
        (int(s), int(k))
        for row_s, row_k in zip(s_idx, k_idx)
        for s, k in zip(row_s, row_k)
        if s >= 0
    ]
    assert taken == seq_blocks
    for row in s_idx:
        n = int((row >= 0).sum())
        assert (row[:n] >= 0).all() and (row[n:] == -1).all()
    return [int((row >= 0).sum()) for row in s_idx]


@pytest.mark.parametrize(
    "blocks_per_seq, min_batch_size, lanes",
    [
        ([3, 2], 1, [4, 1]),  # 5 tasks: a half step and a one-lane step
        ([3, 3], 1, [4, 2]),
        ([4, 3], 1, [7]),  # 7 tasks: two steps would compute more lanes
        ([4, 4], 1, [8]),
        ([3, 1], 1, [4]),
        ([8, 5], 1, [8, 4, 1]),
        ([8, 6], 2, [8, 4, 2]),
        ([8, 5], 4, [8, 5]),  # no narrower step than a half: kept whole
        ([2, 2, 1, 1, 3, 4], 1, [8, 4, 1]),
    ],
)
def test_last_step_split(blocks_per_seq, min_batch_size, lanes):
    assert _decode_lanes(blocks_per_seq, min_batch_size) == lanes
