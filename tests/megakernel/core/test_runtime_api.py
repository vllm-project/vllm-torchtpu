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
"""Unit tests for framework-free `megakernel.core.runtime.step_meta`."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.core import runtime as mk_rt
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.megakernel.core.runtime import (
    JaxStepMetaOps,
    pack_step_meta,
)


def test_pack_step_meta_jax():
    """Test `pack_step_meta` over `JaxStepMetaOps` (2-D M-RoPE positions use
    row 0; invalid `T`/`B` and divisibility raise)."""
    pos_t4 = jnp.asarray([1, 2, 3, 4, 6, 7, 8, 9], dtype=jnp.int32)
    pos_mrope = jnp.stack([pos_t4, pos_t4 + 100, pos_t4 + 200], axis=0)
    ids = jnp.asarray([11, 12, 13, 14, 21, 22, 23, 24], dtype=jnp.int32)
    bt_2d = jnp.asarray([[100, 101], [200, 201]], dtype=jnp.int32)
    s0 = jnp.asarray([1, 0], dtype=jnp.int32)  # seq 1 inactive (slot 0)
    c0 = jnp.asarray([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=jnp.int32)
    r0 = jnp.asarray([0, -1, 0, 0, 0, 0], dtype=jnp.int32)
    # Default `ops=None` uses `JaxStepMetaOps`.
    meta = pack_step_meta(
        ids,
        pos_mrope,
        bt_2d,
        ((s0, c0, r0), (s0, c0, r0), (s0, c0, r0)),
        bucket_t=8,
        tokens_per_seq=4,
        max_pages_per_seq=2,
    )
    assert meta.ids_b.shape == (8,)
    assert meta.pos_b.shape == (8,)
    np.testing.assert_array_equal(np.asarray(meta.pos_b), [1, 2, 3, 4, 0, 0, 0, 0])
    np.testing.assert_array_equal(np.asarray(meta.pt_b), [[100, 101], [200, 201]])
    # Every group: sequence 0's 4 slots, sequence 1 (inactive) masked to 0.
    np.testing.assert_array_equal(
        np.asarray(meta.ckpt_b), [[[1, 2, 3, 4], [0, 0, 0, 0]]] * 3
    )
    assert meta.roff_b.shape == (3, 2)
    np.testing.assert_array_equal(
        np.asarray(meta.ids_b), np.array([11, 12, 13, 14, 0, 0, 0, 0], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        np.asarray(meta.roff_b[:, 0]), np.array([-1, -1, -1], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        np.asarray(meta.roff_b[:, 1]), np.array([0, 0, 0], dtype=np.int32)
    )

    with pytest.raises(MegakernelConfigError, match="tokens_per_seq must be > 0"):
        pack_step_meta(
            ids,
            pos_t4,
            bt_2d,
            ((s0, c0, None),),
            bucket_t=8,
            tokens_per_seq=0,
            max_pages_per_seq=2,
        )
    with pytest.raises(MegakernelConfigError, match="bucket_t must be > 0"):
        pack_step_meta(
            ids,
            pos_t4,
            bt_2d,
            ((s0, c0, None),),
            bucket_t=-4,
            tokens_per_seq=4,
            max_pages_per_seq=2,
        )
    with pytest.raises(ValueError, match="must be divisible by tokens_per_seq"):
        pack_step_meta(
            ids,
            pos_t4,
            bt_2d,
            ((s0, c0, None),),
            bucket_t=6,
            tokens_per_seq=4,
            max_pages_per_seq=2,
        )


def test_pack_step_meta_t1_read_column_and_rejects_1d_table():
    """`T=1` with a 2-D `c_raw` and `r_raw`: column 0 reads `c[s, roff[s]]`
    (`roff` clipped to the window), column 1 writes the base slot, and only
    negative read offsets are kept. Without a 2-D window (1-D `c_raw` or
    `r_raw=None`), column 0 is the base slot; 1-D `block_tables` raises."""
    ops = JaxStepMetaOps()
    s0 = jnp.asarray([1, 5, 7, 0], dtype=jnp.int32)
    c0 = jnp.asarray(
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [0, 0, 0, 0]], dtype=jnp.int32
    )
    r0 = jnp.zeros((8,), dtype=jnp.int32).at[1].set(2).at[5].set(9).at[7].set(-1)
    bt_2d = jnp.asarray([[10, 11, 12], [20, 21, 22], [30, 31, 32]], dtype=jnp.int32)
    kw: dict[str, Any] = dict(
        bucket_t=4, tokens_per_seq=1, max_pages_per_seq=3, ops=ops
    )
    ids, pos = jnp.arange(1, 5, dtype=jnp.int32), jnp.arange(10, 14, dtype=jnp.int32)
    meta = pack_step_meta(ids, pos, bt_2d, [(s0, c0, r0)], **kw)
    np.testing.assert_array_equal(
        np.asarray(meta.ckpt_b[0]), [[3, 1], [8, 5], [9, 7], [0, 0]]
    )
    np.testing.assert_array_equal(np.asarray(meta.roff_b[0]), [0, 0, -1, 0])
    np.testing.assert_array_equal(
        np.asarray(meta.pt_b), [[10, 11, 12], [20, 21, 22], [30, 31, 32], [0, 0, 0]]
    )
    np.testing.assert_array_equal(np.asarray(meta.ids_b), [1, 2, 3, 0])
    np.testing.assert_array_equal(np.asarray(meta.pos_b), [10, 11, 12, 0])
    # Without a 2-D window (1-D `c_raw`) or without `r_raw`, read col is base slot.
    meta_1d = pack_step_meta(ids, pos, bt_2d, [(s0, s0, r0)], **kw)
    np.testing.assert_array_equal(np.asarray(meta_1d.ckpt_b[0, :, 0]), [1, 5, 7, 0])
    meta_no_roff = pack_step_meta(ids, pos, bt_2d, [(s0, c0, None)], **kw)
    np.testing.assert_array_equal(
        np.asarray(meta_no_roff.ckpt_b[0, :, 0]), [1, 5, 7, 0]
    )
    with pytest.raises(ValueError, match="requires 2-D block_tables"):
        pack_step_meta(ids, pos, bt_2d.reshape(-1), [(s0, c0, r0)], **kw)


def test_jax_step_meta_ops_implements_the_protocol():
    """`JaxStepMetaOps` provides every `StepMetaOps` method."""
    assert isinstance(JaxStepMetaOps(), mk_rt.StepMetaOps)
