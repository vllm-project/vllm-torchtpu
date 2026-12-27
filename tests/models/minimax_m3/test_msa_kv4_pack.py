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
"""The group KV all-gather in its 4-bit form (`msa_write.pack_kv4_rows`,
written by `msa_write.write_fp4_packed_runs`), interpret mode: the same
cache bytes as the bf16 head-major gather's write (`msa.write_fp4` with
`kv_head_major`), and the same index queries."""

import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3.test_msa_write_fp4_window import D, _assert_same, _case
from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_write


def _gather(kvq, replicas):
    """Every rank's `pack_kv4_rows` of a head-major ``[G, T, 3D]`` group
    gather, stacked as the all-gather returns them: rank ``h * replicas + j``
    packs part ``j`` of head ``h``."""
    return jnp.stack(
        [
            msa_write.pack_kv4_rows(
                *(kvq[r // replicas, :, i * D : (i + 1) * D] for i in range(3)),
                r,
                replicas,
                interpret=True,
            )
            for r in range(kvq.shape[0] * replicas)
        ]
    )


CASES = [
    (4, 2, [1024], [0], 0),  # one chunk from a page boundary, part 512
    (4, 2, [300, 500, 224], [5000, 77, 1300], 0),  # mid-page starts
    (2, 2, [1500, 548], [129, 3], 4),  # shared scale page rows, part 1024
    (2, 1, [1024], [64], 2),  # one replica
    (1, 4, [2048], [1000], 0),  # parts of 512 at replica boundaries
]


@pytest.mark.parametrize("heads,replicas,q_lens,starts,row0", CASES)
def test_packed_write_bitwise(heads, replicas, q_lens, starts, row0):
    rng = np.random.default_rng(heads * 10 + replicas + len(q_lens))
    caches, (k, v, ik), pages, pos = _case(rng, heads, q_lens, starts, pages_total=64)
    caches = (*caches[:2], msa_fp4.with_row0(caches[2], row0))
    iq = jnp.asarray(rng.standard_normal(k.shape), jnp.bfloat16)
    kvq = jnp.concatenate([k, v, iq], axis=-1).transpose(1, 0, 2)
    assert msa_write.kv4_pack_ok(k.shape[0], replicas, D)
    packed = _gather(kvq, replicas)
    rows = msa_write.kv4_packed_rows(k.shape[0] // replicas)
    assert packed.shape == (heads * replicas, rows, D)
    assert msa_write.kv4_packed_part(rows) == k.shape[0] // replicas
    # 392 of 768 bytes per token.
    assert packed.size * 2 == k.shape[0] * heads * 392
    kw = dict(max_num_seqs=len(q_lens) + 1, interpret=True)
    ref = msa.write_fp4(*caches, k, v, ik, pages, pos, kv_head_major=kvq, **kw)
    got = msa.write_fp4(*caches, None, None, ik, pages, pos, kv_packed=packed, **kw)
    _assert_same(ref, got)
    assert msa_fp4.split_scales(got[2])[1] == row0
    np.testing.assert_array_equal(
        np.asarray(msa_fp4.packed_head_major_queries(packed, replicas, k.shape[0])),
        np.asarray(kvq[:, :, 2 * D :]),
    )


def test_packed_write_fault_caught():
    """A one-token shift of the packed source is caught by the comparison."""
    heads, replicas = 2, 2
    rng = np.random.default_rng(5)
    caches, (k, v, ik), pages, pos = _case(rng, heads, [1024], [40], pages_total=64)
    iq = jnp.asarray(rng.standard_normal(k.shape), jnp.bfloat16)
    kvq = jnp.concatenate([k, v, iq], axis=-1).transpose(1, 0, 2)
    kw = dict(max_num_seqs=2, interpret=True)
    ref = msa.write_fp4(*caches, k, v, ik, pages, pos, kv_head_major=kvq, **kw)
    packed = _gather(jnp.roll(kvq, 1, axis=1), replicas)
    got = msa.write_fp4(*caches, None, None, ik, pages, pos, kv_packed=packed, **kw)
    with pytest.raises(AssertionError):
        _assert_same(ref, got)


def test_pack_ok_bounds():
    assert not msa_write.kv4_pack_ok(512, 1, D)  # decode-sized: no window write
    assert not msa_write.kv4_pack_ok(1536, 2, D)  # parts of 768 tokens
    assert not msa_write.kv4_pack_ok(8192, 2, 2 * D)
    assert msa_write.kv4_pack_ok(8192, 2, D)
    assert msa_write.kv4_pack_ok(6144, 2, D)


@pytest.mark.parametrize("heads,replicas,num_tokens", [(4, 2, 8192), (2, 2, 6144)])
def test_packed_query_rotation(monkeypatch, heads, replicas, num_tokens):
    """The index queries rotated straight from the packed gather's rows: the
    bits of `rotate_head_major_queries` on the bf16 head-major gather."""
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_K23", "srt64+rot")
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    rng = np.random.default_rng(num_tokens)
    kvq = jnp.asarray(rng.standard_normal((heads, num_tokens, 3 * D)), jnp.bfloat16)
    part = num_tokens // replicas
    rows = msa_write.kv4_packed_rows(part)
    # Only the index-query rows are read: the rest of each block is noise.
    packed = jnp.asarray(rng.standard_normal((heads * replicas, rows, D)), jnp.bfloat16)
    packed = packed.at[:, :part].set(
        kvq[:, :, 2 * D :].reshape(heads * replicas, part, D)
    )
    ref = msa_fp4.rotate_head_major_queries(kvq, lane_block=2)
    got = msa_fp4.rotate_packed_head_major_queries(packed, replicas, num_tokens)
    assert ref is not None and got is not None
    np.testing.assert_array_equal(np.asarray(ref), np.asarray(got))


FOLD_CASES = [
    (4, 2, [1024], [0], 0),  # part 512: one fold step per part
    (4, 2, [300, 500, 224], [5000, 77, 1300], 0),  # runs that are not steps
    (2, 2, [3072], [129], 4),  # part 1536: fold steps of 512
    (4, 2, [4096], [64], 0),  # 1024-token steps, two per part
]


@pytest.mark.parametrize("heads,replicas,q_lens,starts,row0", FOLD_CASES)
def test_packed_write_folds_queries(heads, replicas, q_lens, starts, row0):
    """`fold_queries`: the same caches, and the gather's index queries rotated
    into token-major rows, the bits of the XLA rotation of the transposed
    queries the attention op otherwise takes."""
    rng = np.random.default_rng(heads + sum(q_lens))
    caches, (k, v, ik), pages, pos = _case(rng, heads, q_lens, starts, pages_total=64)
    caches = (*caches[:2], msa_fp4.with_row0(caches[2], row0))
    iq = jnp.asarray(rng.standard_normal(k.shape), jnp.bfloat16)
    kvq = jnp.concatenate([k, v, iq], axis=-1).transpose(1, 0, 2)
    packed = _gather(kvq, replicas)
    num_tokens = k.shape[0]
    assert msa_write.fold_queries_ok(num_tokens, replicas, heads)
    kw = dict(max_num_seqs=len(q_lens) + 1, kv_packed=packed, interpret=True)
    ref = msa.write_fp4(*caches, None, None, ik, pages, pos, **kw)
    *got, folded = msa.write_fp4(*caches, None, None, ik, pages, pos,
                                 fold_queries=True, **kw)  # fmt: skip
    _assert_same(ref, got)
    want = msa_fp4.rotate_queries(
        msa_fp4.packed_head_major_queries(packed, replicas, num_tokens).transpose(
            1, 0, 2
        )
    )
    assert folded.shape == (num_tokens * heads, D)
    np.testing.assert_array_equal(
        np.asarray(folded).view(np.uint16),
        np.asarray(want.reshape(-1, D)).view(np.uint16),
    )


def test_fold_queries_ok_bounds():
    assert msa_write.fold_queries_ok(8192, 2, 4)
    assert msa_write.fold_queries_ok(1024, 2, 4)  # one 512-token step per part
    assert msa_write.fold_queries_ok(3072, 2, 4)  # parts of 1536: 512-token steps
    assert not msa_write.fold_queries_ok(8192, 2, 1)  # no head pairs
