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
"""The q-tail rungs of the batched RPA MIXED kernel: the rungs of a q block,
the m carry reset after a lane whose query rows end before a chunk, and the
schedule of the two-lane TPU case in correctness_test.py."""

import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import (
    TWO_LANE_RUNG_SEQ_LENS,
    on_chip,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    flash_attention,
    kernel,
    schedule,
)

DECODE, MIXED = configs.RpaCase.DECODE, configs.RpaCase.MIXED


def _cfgs(mode, bq_sz, *, bkv_sz=256, batch_size=2, num_q_heads=8, num_kv_heads=2):
    # The two-lane TPU case's call: 8 sequence slots of 14 pages of 128, a
    # 1024-token bucket.
    return configs.RpaConfigs(
        block=configs.BlockSizes(
            bq_sz=bq_sz,
            bq_c_sz=min(bq_sz, 128),
            bkv_sz=bkv_sz,
            batch_size=batch_size,
        ),
        model=configs.ModelConfigs(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=128,
            mask_value=-1e30,
            sm_scale=1.0,
        ),
        serve=configs.ServingConfigs(
            num_seqs=8,
            page_size=128,
            total_q_tokens=1024,
            num_page_indices=8 * 14,
            dtype_q=jnp.dtype(jnp.bfloat16),
            dtype_kv=jnp.dtype(jnp.bfloat16),
            dtype_out=jnp.dtype(jnp.bfloat16),
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        ),
        mode=mode,
        vmem_limit_bytes=64 << 20,
    )


@pytest.mark.parametrize(
    ("mode", "bq_sz", "rungs"),
    [
        (MIXED, 1024, (128, 256, 512, 1024)),
        (MIXED, 512, (128, 256, 512)),
        (MIXED, 256, (128, 256)),
        (MIXED, 128, (128,)),
        (DECODE, 256, (256,)),
    ],
)
def test_the_rungs_of_a_q_block(mode, bq_sz, rungs):
    with on_chip():
        assert kernel._q_tail_rungs(_cfgs(mode, bq_sz)) == rungs


@pytest.mark.parametrize(
    ("lane0_rows", "resets"), [(100, True), (128, True), (129, False), (None, False)]
)
def test_a_lane_whose_rows_end_before_the_chunk_resets_the_m_carry(lane0_rows, resets):
    """Two lanes of one step chain the m carry: lane 1 starts from lane 0's
    row max, unless lane 0's q block ended (is_last_k) or, with `dma_q`,
    lane 0's query rows end at or before the chunk's first row (bq_start
    128). Lane 0's scores are 50 and lane 1's are 10, so lane 1's row max
    shows whether the carry was reset; the carry the step leaves is lane
    1's. lane0_rows None calls without `dma_q`, as the kernel does with one
    lane or one rung."""
    rows, keys = 8, 256
    with on_chip():
        cfgs = _cfgs(MIXED, 512, num_q_heads=1, num_kv_heads=1)
        q = jnp.zeros((2, 1, rows, 128), jnp.bfloat16).at[..., 0].set(1.0)
        k = jnp.zeros((2, 1, 128, keys), jnp.bfloat16)
        k = k.at[0, :, 0].set(50.0).at[1, :, 0].set(10.0)
        dma_q = None
        if lane0_rows is not None:
            # [step, lane, (query start, query rows)]; lane 1 has 400 rows.
            dma_q = jnp.array([[[0, lane0_rows], [512, 400]]], jnp.int32)
        _, alpha, m_next, _, m_carry, _ = flash_attention.flash_attention_qk_softmax(
            0,
            q,
            k,
            jnp.full((1, rows, 128), -jnp.inf, jnp.bfloat16),
            jnp.zeros((1, rows, 128), jnp.bfloat16),
            jnp.zeros((1, 2), jnp.int32),
            custom_mask=None,
            cfgs=cfgs,
            bq_start=128,
            dma_q=dma_q,
        )
    lane1_max = 10.0 if resets else 50.0
    np.testing.assert_array_equal(m_next[0], 50.0)
    np.testing.assert_array_equal(m_next[1], lane1_max)
    np.testing.assert_array_equal(m_carry, lane1_max)
    np.testing.assert_array_equal(alpha[1], 0.0 if resets else 1.0)


def test_the_two_lane_rung_case_skips_upper_rungs_after_a_short_lane():
    """The schedule of correctness_test.py's two-lane rung case, from the
    schedule kernel in Pallas TPU interpret mode on CPU. Step 3 pairs the
    512-row q block's last KV block with the 50-row block's first, so both
    lanes run every rung and the carry the step leaves is the short lane's.
    Step 4 holds the short block's other two KV blocks: 50 rows, so it runs
    the first rung only, and its is_last_k reset does not reach rows 128 to
    511. Step 5 starts the 400-row block in lane 0 and runs those rows."""
    seqs = np.array(TWO_LANE_RUNG_SEQ_LENS)
    q_lens, kv_lens = seqs[:, 0], seqs[:, 1]
    num = len(seqs)
    pad = 8 - num
    cache = np.pad(kv_lens - q_lens, (0, pad))
    i32 = lambda x: jnp.asarray(x, jnp.int32)  # noqa: E731
    with on_chip():
        cfgs = _cfgs(MIXED, 512)
        assert kernel._q_tail_rungs(cfgs) == (128, 256, 512)
        out = schedule.generate_rpa_metadata(
            i32(np.pad(np.cumsum([0, *q_lens]), (0, pad), mode="edge")),
            i32(cache),  # q_offsets: the new tokens follow the cache
            i32(cache),  # kv_cache_lens
            i32(np.pad(q_lens, (0, pad))),  # kv_new_lens
            i32([0, 0, num]),  # distribution: every sequence MIXED
            jnp.arange(8 * 14, dtype=jnp.int32),  # page_indices
            cfgs,
            interpret=pltpu.InterpretParams(),
        )
    steps = int(jax.device_get(out.actual_steps)[0])

    def lanes(field, *shape):
        return np.asarray(jax.device_get(field.data)).reshape(-1, 2, *shape)[:steps]

    q_rows = lanes(out.dma_q, 2)[..., 1]
    assert steps == 6
    np.testing.assert_array_equal(
        lanes(out.s_idx), [[0, 0], [0, 0], [0, 0], [0, 1], [1, 1], [2, 2]]
    )
    np.testing.assert_array_equal(
        lanes(out.k_idx), [[0, 1], [2, 3], [4, 5], [6, 0], [1, 2], [0, 1]]
    )
    np.testing.assert_array_equal(
        lanes(out.is_last_k), [[0, 0], [0, 0], [0, 0], [1, 0], [0, 1], [0, 1]]
    )
    np.testing.assert_array_equal(
        q_rows, [[512, 512], [512, 512], [512, 512], [512, 50], [50, 50], [400, 400]]
    )
