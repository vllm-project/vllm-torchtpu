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
written by `msa_write.write_fp4_packed_runs`;
TPU_MINIMAX_M3_KV4_GATHER_MIN_TOKENS), interpret mode: the same cache bytes
as the bf16 head-major gather's write (`msa.write_fp4` of its token-major
K/V), and the same index queries."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_write

PAGE, D, DCP, RANK = 128, 128, 4, 1


def _case(rng, heads, q_lens, starts, pages_total=64):
    """Requests with `q_lens` new tokens at positions from `starts`; a
    token's logical block goes to DCP rank ``block % DCP``, and only this
    rank's blocks get a page (the others' tokens are dropped)."""
    pages, pos = [], []
    free = list(rng.permutation(np.arange(1, pages_total)))
    for q, s in zip(q_lens, starts):
        owned = {}
        for p in range(s, s + q):
            block = p // PAGE
            if block % DCP == RANK and block not in owned:
                owned[block] = free.pop()
            pages.append(owned.get(block, msa._DROPPED_PAGE))
            pos.append(p)
    kv = rng.integers(0, 256, (pages_total, PAGE // 8, 4, 2 * heads * D), np.uint8)
    idx = rng.integers(0, 256, (pages_total, PAGE // 8 + 1, 4, D), np.uint8)
    sc = rng.uniform(0.0, 1.0, (pages_total, msa_fp4.SCALE_ROWS, PAGE)).astype(
        np.float32
    )
    t = len(pos)
    k = rng.standard_normal((t, heads, D)) * rng.uniform(0.1, 4.0, (t, heads, 1))
    v = rng.standard_normal((t, heads, D))
    ik = rng.standard_normal((t, D))
    k[0, 0] = 0.0  # an all-zero vector: scale 0
    as_bf16 = lambda x: jnp.asarray(x, jnp.bfloat16)  # noqa: E731
    return (
        tuple(jnp.asarray(x) for x in (kv, idx, sc)),
        (as_bf16(k), as_bf16(v), as_bf16(ik)),
        jnp.asarray(pages, jnp.int32),
        jnp.asarray(pos, jnp.int32),
    )


def _assert_same(ref, got):
    for a, b in zip(ref, got):
        a, b = msa_fp4.pages_of(a), msa_fp4.pages_of(b)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def _gather(kvq, replicas):
    """Every rank's `pack_kv4_rows` of a head-major ``[G, T, 3D]`` group
    gather, stacked as the all-gather returns them: rank ``h * replicas + j``
    packs part ``j`` of head ``h``."""
    return jnp.stack(
        [
            msa_write.pack_kv4_rows(
                *(kvq[r // replicas, :, i * D : (i + 1) * D] for i in range(3)),
                jnp.int32(r),
                replicas,
                interpret=True,
            )
            for r in range(kvq.shape[0] * replicas)
        ]
    )


def _write_both(caches, k, v, ik, pages, pos, packed, seqs):
    kw = dict(max_num_seqs=seqs, interpret=True)
    ref = msa.write_fp4(*caches, k, v, ik, pages, pos, **kw)
    got = msa.write_fp4(*caches, None, None, ik, pages, pos, kv_packed=packed, **kw)
    return ref, got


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
    caches, (k, v, ik), pages, pos = _case(rng, heads, q_lens, starts)
    caches = (*caches[:2], msa_fp4.with_row0(caches[2], row0))
    iq = jnp.asarray(rng.standard_normal(k.shape), jnp.bfloat16)
    kvq = jnp.concatenate([k, v, iq], axis=-1).transpose(1, 0, 2)
    assert msa_write.kv4_pack_ok(k.shape[0], replicas, D)
    packed = _gather(kvq, replicas)
    rows = msa_write.kv4_packed_rows(k.shape[0] // replicas)
    assert packed.shape == (heads * replicas, rows, D)
    assert msa_write.is_kv4_packed(packed) and not msa_write.is_kv4_packed(kvq)
    assert msa_write.kv4_packed_part(rows) == k.shape[0] // replicas
    # 392 of 768 bytes per token.
    assert packed.size * 2 == k.shape[0] * heads * 392
    ref, got = _write_both(caches, k, v, ik, pages, pos, packed, len(q_lens) + 1)
    _assert_same(ref, got)
    assert msa_fp4.split_scales(got[2])[1] == row0
    assert not np.array_equal(np.asarray(ref[0]), np.asarray(caches[0]))
    np.testing.assert_array_equal(
        np.asarray(msa_fp4.packed_head_major_queries(packed, replicas, k.shape[0])),
        np.asarray(kvq[:, :, 2 * D :]),
    )


def test_packed_write_matches_pallas_write_rotation(monkeypatch):
    """The reference rotated by the write-rotation kernel
    (TPU_MINIMAX_M3_MSA_FP4_WRITE_ROT_MIN_TOKENS) gives the same bytes too."""
    monkeypatch.setenv(msa_fp4.WRITE_ROT_ENV, "1024")
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    heads, replicas = 2, 2
    rng = np.random.default_rng(11)
    caches, (k, v, ik), pages, pos = _case(rng, heads, [2048], [300])
    iq = jnp.asarray(rng.standard_normal(k.shape), jnp.bfloat16)
    kvq = jnp.concatenate([k, v, iq], axis=-1).transpose(1, 0, 2)
    ref, got = _write_both(caches, k, v, ik, pages, pos, _gather(kvq, replicas), 2)
    _assert_same(ref, got)


@pytest.mark.parametrize("fault", ["shift", "replica"])
def test_packed_write_fault_caught(fault):
    """A one-token shift of the packed source, or two replica parts swapped,
    is caught by the comparison."""
    heads, replicas = 2, 2
    rng = np.random.default_rng(5)
    caches, (k, v, ik), pages, pos = _case(rng, heads, [1024], [40])
    iq = jnp.asarray(rng.standard_normal(k.shape), jnp.bfloat16)
    kvq = jnp.concatenate([k, v, iq], axis=-1).transpose(1, 0, 2)
    if fault == "shift":
        packed = _gather(jnp.roll(kvq, 1, axis=1), replicas)
    else:
        packed = _gather(kvq, replicas)
        packed = packed.reshape(heads, replicas, *packed.shape[1:])[:, ::-1]
        packed = packed.reshape(heads * replicas, *packed.shape[2:])
    ref, got = _write_both(caches, k, v, ik, pages, pos, packed, 2)
    with pytest.raises(AssertionError):
        _assert_same(ref, got)


def test_pack_ok_bounds():
    assert not msa_write.kv4_pack_ok(512, 1, D)  # decode-sized
    assert not msa_write.kv4_pack_ok(1536, 2, D)  # parts of 768 tokens
    assert not msa_write.kv4_pack_ok(8192, 2, 2 * D)
    assert msa_write.kv4_pack_ok(8192, 2, D)
    assert msa_write.kv4_pack_ok(6144, 2, D)
    with pytest.raises(ValueError):
        msa_write.kv4_packed_part(msa_write.kv4_packed_rows(1024) + 16)
