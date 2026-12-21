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
"""CPU tests for GDN v3 batched (decode) sequence metadata."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.gdn.v3 import config, metadata

MAX_SEQS = 128


def _cfg() -> config.GDNConfig:
    return config.GDNConfig(
        mode=config.GDNMode.BATCHED,
        dtypes=config.Dtypes(
            act_in=jnp.bfloat16.dtype,
            act_out=jnp.bfloat16.dtype,
            compute=jnp.float32.dtype,
            recurrent_state=jnp.float32.dtype,
            conv_state=jnp.bfloat16.dtype,
        ),
        batch_size=16,
        dim_size=2048,
        kernel_size=4,
        tile_size=4,
        num_kq_heads=4,
        num_v_heads=8,
        kq_head_dim=128,
        v_head_dim=128,
    )


def _metadata(query_start_loc, end_seq):
    zeros = jnp.zeros((MAX_SEQS,), jnp.int32)
    return metadata.compute_batched_seq_metadata(
        cfg=_cfg(),
        seq_lens=jnp.full((MAX_SEQS,), 9, jnp.int32),
        query_start_loc=query_start_loc,
        state_indices=zeros,
        read_offsets=zeros,
        end_seq=end_seq,
    )


@pytest.mark.parametrize("end_seq", [0, 1, 4, 16, 64, MAX_SEQS])
def test_row_base_is_query_start_of_each_valid_sequence(end_seq):
    rng = np.random.default_rng(end_seq)
    qsl = np.zeros((MAX_SEQS + 1,), np.int32)
    qsl[1 : end_seq + 1] = np.cumsum(rng.integers(1, 3, end_seq))
    qsl[end_seq + 1 :] = qsl[end_seq]
    qsl += 5  # a nonzero first entry, which padded rows must repeat
    md = _metadata(jnp.asarray(qsl), jnp.int32(end_seq))
    seqs = np.arange(MAX_SEQS)
    expected = qsl[np.where(seqs < end_seq, seqs, 0)]
    np.testing.assert_array_equal(np.asarray(md.p_id_to_r_base.data), expected)


def test_row_base_needs_no_gather():
    jaxpr = jax.make_jaxpr(_metadata)(
        jnp.zeros((MAX_SEQS + 1,), jnp.int32), jnp.int32(4)
    )
    assert "gather" not in {e.primitive.name for e in jaxpr.jaxpr.eqns}
