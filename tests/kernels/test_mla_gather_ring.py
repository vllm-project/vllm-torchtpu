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
"""`dsa_gather_native_sc(in_buffers=...)`: the native-SC gather with several
atoms' row gathers in flight returns the same rows, byte for byte, as the
double-buffered pipeline and the host gather: live-bounded (the served decode
bucket's 30 of 32 batches), padded and packed rope, the packed rope output,
linear indices, the DCP pad skip, and the in-gather KV write with early DMA
(both caches compared too)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout, native_sc_gather

pytestmark = pytest.mark.tpu_test

PAGES, PAGE_SIZE = 64, 1024
TOKENS, TOPK = 16, 2048
COUNT = TOKENS * TOPK
LIVE = 30 * 1024


def _require_tpu():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("native-SC gather requires a TPU SparseCore")


def _caches(packed_rope, seed):
    rng = np.random.default_rng(seed)
    nope_u8 = rng.integers(0, 256, (PAGES, PAGE_SIZE, 4, 128), np.uint8)
    rope_u8 = rng.integers(0, 0x7E, (PAGES, PAGE_SIZE // 4, 4, 128), np.uint8)
    rope_u8[..., 64:] = 0
    nope = native_sc_cache_layout.pack_nope(nope_u8)
    flat_rope_u8 = rope_u8.reshape(-1, 128)
    if packed_rope:
        rope = native_sc_cache_layout.pack_rope_packed(
            flat_rope_u8[:, :64].reshape(PAGES, PAGE_SIZE, 64)
        )
    else:
        rope = native_sc_cache_layout.pack_rope_banded(rope_u8)
    return nope, rope, flat_rope_u8, rng


def _gather(nope, rope, indices, buffers, **kw):
    return jax.block_until_ready(
        native_sc_gather.dsa_gather_native_sc(
            jnp.asarray(nope),
            jnp.asarray(rope),
            jnp.asarray(indices),
            out_size=COUNT,
            atoms_per_batch=16,
            in_buffers=buffers,
            **kw,
        )
    )


@pytest.mark.parametrize("buffers", [4, 8])
@pytest.mark.parametrize(
    "case",
    ["live", "live_linear", "packed_rope", "packed_out", "dcp_pad", "full"],
)
def test_ring_matches_pipeline_and_host(case, buffers):
    _require_tpu()
    packed = case in ("packed_rope", "packed_out")
    nope, rope, flat_rope_u8, rng = _caches(packed, seed=sum(map(ord, case)))
    flat = rng.integers(0, PAGES * PAGE_SIZE, COUNT, dtype=np.int32)
    kw = dict(packed_rope=packed, packed_out=case == "packed_out")
    live = COUNT
    if case in ("live", "live_linear", "packed_rope", "packed_out"):
        live = LIVE
        kw.update(num_live_indices=jnp.int32(LIVE), live_multiple=1024, early_dma=True)
    if case == "live_linear":
        kw["linear_indices"] = True
    if case == "dcp_pad":
        flat[5 * 1024 : 7 * 1024] = -1  # two whole pad batches, skipped
        kw["is_dcp_mode"] = True
    indices = flat.reshape(TOKENS, TOPK)
    ref = _gather(nope, rope, indices, 2, **kw)
    got = _gather(nope, rope, indices, buffers, **kw)
    rows = np.arange(live)
    if case == "dcp_pad":
        rows = rows[flat[:live] >= 0]
    per_group = native_sc_gather.ROPE_PACKING * (2 if kw["packed_out"] else 1)
    groups = np.arange(live // per_group)
    if case == "dcp_pad":
        groups = groups[flat[groups * per_group] >= 0]
    np.testing.assert_array_equal(np.asarray(got[0])[rows], np.asarray(ref[0])[rows])
    got_rope, ref_rope = np.asarray(got[1]), np.asarray(ref[1])
    np.testing.assert_array_equal(got_rope[groups], ref_rope[groups])
    flat_nope = native_sc_cache_layout.flatten_nope_rows(nope)
    np.testing.assert_array_equal(np.asarray(got[0])[rows], flat_nope[flat[rows]])
    if not kw["packed_out"] and case != "dcp_pad":
        expected = native_sc_cache_layout.pack_selected_rope_for_tc(
            flat_rope_u8[flat[:live]]
        )
        np.testing.assert_array_equal(got_rope[groups], expected[groups])


def test_ring_with_kv_write_matches_pipeline():
    """The served decode gather: KV write phase, early DMA, live bound, packed
    rope. Written rows sit among the gathered ones."""
    _require_tpu()
    nope, rope, _, rng = _caches(True, seed=7)
    flat = rng.integers(0, PAGES * PAGE_SIZE, COUNT, dtype=np.int32)
    t = 96
    dst = np.unique(flat[:LIVE:300])[:t].astype(np.int32)
    write = native_sc_gather.pack_write_rows(
        jnp.asarray(np.pad(dst, (0, t - dst.size), constant_values=-1)),
        jnp.asarray(rng.integers(0, 2**32, (t, 128), dtype=np.uint32)),
        jnp.asarray(rng.integers(0, 2**32, (t, 16), dtype=np.uint32)),
    )
    kw = dict(
        num_live_indices=jnp.int32(LIVE),
        live_multiple=1024,
        early_dma=True,
        packed_rope=True,
        kv_write=write,
    )
    indices = flat.reshape(TOKENS, TOPK)
    ref = _gather(nope, rope, indices, 2, **kw)
    got = _gather(nope, rope, indices, 4, **kw)
    np.testing.assert_array_equal(np.asarray(got[0])[:LIVE], np.asarray(ref[0])[:LIVE])
    groups = LIVE // native_sc_gather.ROPE_PACKING
    np.testing.assert_array_equal(
        np.asarray(got[1])[:groups], np.asarray(ref[1])[:groups]
    )
    np.testing.assert_array_equal(np.asarray(got[2]), np.asarray(ref[2]))
    np.testing.assert_array_equal(np.asarray(got[3]), np.asarray(ref[3]))
    assert not np.array_equal(np.asarray(ref[2]), nope)  # the write landed


def test_ring_rejects_ragged_atom_groups():
    with pytest.raises(ValueError, match="in_buffers=3"):
        native_sc_gather.dsa_gather_native_sc(
            jnp.zeros((1024, 128), jnp.uint32),
            jnp.zeros((256, 128), jnp.uint32),
            jnp.zeros((TOKENS, TOPK), jnp.int32),
            out_size=COUNT,
            atoms_per_batch=16,
            in_buffers=3,
        )
