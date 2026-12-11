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
"""TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT (decode-sized query rotations of the
4-bit score op as one Pallas pass), with the c48/c56 served attention env
(DCP 4, 2 KV heads per rank, 8 query heads per rank), Pallas interpret:

- `msa_fp4.rotate_queries` of the query [T, 8, 128] and index-query
  [T, 2, 128] shapes: flag on gives the same bits as flag off at T in
  {96, 128, 192}, and takes the kernel exactly where it should (128 <= T);
- the score op's body (`msa_dcp.msa_write_and_candidates_dcp` + the rotated
  queries it returns): every output bitwise equal, flag off vs on;
- negative control: a kernel that rounds its products to bf16 before the
  scale is caught by the same comparison."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4

FLAG = "TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT"
PAGE, D, HL, G, TOPK, DCP, ROWS = 128, 128, 8, 2, 16, 4, 4

# The served c48/c56 attention env that the score op reads
# (mm31-report/levers/megakernel/c48attn/served_env_c48_c56.txt).
SERVED_ENV = {
    "TPU_MINIMAX_M3_INDEXER_LARGE_PAGES_PER_STEP": "64",
    "TPU_MINIMAX_M3_KV4_SHARED_SCALES": "1",
    "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q": "1024",
    "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS": "512",
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes+ds+spread+pages256+even",
    "TPU_MINIMAX_M3_INDEX_FOLD_OPT": "gather+compose+lookup+heads",
    "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": "unpair+chunk16",
    "TPU_MINIMAX_M3_INDEXER_K20": "ds+fb",
    "TPU_MINIMAX_M3_INDEXER_DECODE_K21": "cw",
    "TPU_MINIMAX_M3_INDEXER_COL_LOOKUP": "1",
    "TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS": "6",
    "TPU_MINIMAX_M3_MSA_PREFILL_K23": "srt64+rot",
    "TPU_MINIMAX_M3_INDEXER_BSL": "st4",
    "TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES": "1",
}


@pytest.fixture
def served(monkeypatch):
    for key, value in SERVED_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)

    def set_flag(on):
        monkeypatch.setenv(FLAG, "1" if on else "0")
        jax.clear_caches()

    set_flag(False)
    yield set_flag
    jax.clear_caches()


def _bf16(rng, *shape, scale=3.0):
    return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)


def _bits(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


def _uses_kernel(fn, *args):
    return "minimax_m3_hadamard_rows" in str(jax.make_jaxpr(fn)(*args))


@pytest.mark.parametrize("heads", [G, HL])
@pytest.mark.parametrize("tokens", [96, 128, 192])
def test_rotate_queries_bitwise(served, tokens, heads):
    x = _bf16(np.random.default_rng(tokens * 10 + heads), tokens, heads, D)
    rot = jax.jit(msa_fp4.rotate_queries)
    served(False)
    assert not _uses_kernel(msa_fp4.rotate_queries, x)
    want = _bits(rot(x))
    served(True)
    assert _uses_kernel(msa_fp4.rotate_queries, x) == (tokens >= 128)
    got = _bits(rot(x))
    assert got.shape == want.shape == (tokens, heads, D)
    np.testing.assert_array_equal(got, want)


def _step(tokens, rng):
    """A decode step of ``tokens / ROWS`` requests of ROWS rows each."""
    reqs = tokens // ROWS
    ctx = rng.integers(200, 3000, reqs)
    seq = ctx + ROWS
    logical = -(-seq // (PAGE * DCP))
    pages = int(logical.sum()) + 2
    sl = seq.astype(np.int32)
    cu = (np.arange(reqs + 1) * ROWS).astype(np.int32)
    tables = np.zeros((reqs, int(logical.max())), np.int32)
    perm = rng.permutation(np.arange(1, pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    meta = (jnp.asarray(sl), jnp.asarray(tables.reshape(-1)), jnp.asarray(cu))
    return meta, reqs, pages


def _score(tokens, rank=1):
    """The served score op's body (ops/msa.py `_get_msa_dcp_fp4_op`
    `_score_jax`) on one rank: writes, candidates, rotated queries."""
    rng = np.random.default_rng(tokens)
    meta, reqs, pages = _step(tokens, rng)

    def nib(width):
        return jnp.asarray(rng.integers(0, 16, (pages, PAGE, width)))

    def uniform(*shape):
        return jnp.asarray(rng.uniform(0.05, 0.2, shape), jnp.float32)

    kv = msa_fp4.pack_rows(nib(2 * G * D))
    index = msa_fp4.pack_rows(nib(D), scales=uniform(pages, PAGE))
    scale = uniform(pages, msa_fp4.scale_rows(G), PAGE)
    k, v, iq = (_bf16(rng, tokens, G, D, scale=1.0) for _ in range(3))
    ik = _bf16(rng, tokens, D, scale=1.0)
    q = _bf16(rng, tokens, HL, D, scale=1.0)
    dist = jnp.asarray([0, 0, reqs], jnp.int32)
    out = msa_dcp.msa_write_and_candidates_dcp(
        k, v, iq, ik, kv, index, *meta, dist,
        topk=TOPK, init_blocks=1, local_blocks=1, rank=rank, dcp=DCP,
        scale_cache=scale, interpret=True, decode_rows=ROWS,
    )  # fmt: skip
    return [np.asarray(o) for o in out] + [_bits(msa_fp4.rotate_queries(q))]


@pytest.mark.parametrize("tokens", [96, 128, 192])
def test_score_op_bitwise(served, tokens):
    served(False)
    want = _score(tokens)
    served(True)
    got = _score(tokens)
    assert len(got) == len(want) == 5  # kv, index, scale, packed, rotated q
    for name, a, b in zip(("kv", "index", "scale", "packed", "q"), got, want):
        assert a.shape == b.shape, name
        np.testing.assert_array_equal(a, b, err_msg=name)


def _bf16_products_kernel(x_ref, h_ref, o_ref):
    # Split-K with bf16 partial sums: other bits than one f32 accumulation.
    # (H is +-1 and 1/128 is a power of two, so rounding only the final
    # product to bf16 would be bit-identical and could not serve as a control.)
    n = h_ref.shape[0]
    x, h = x_ref[...], h_ref[...]
    lo = jnp.dot(x[:, : n // 2], h[: n // 2], preferred_element_type=jnp.float32)
    hi = jnp.dot(x[:, n // 2 :], h[n // 2 :], preferred_element_type=jnp.float32)
    y = lo.astype(jnp.bfloat16).astype(jnp.float32) + hi.astype(jnp.bfloat16).astype(jnp.float32)
    o_ref[...] = (y * (1.0 / n)).astype(o_ref.dtype)


@pytest.mark.parametrize("tokens", [128, 192])
def test_negative_control(served, monkeypatch, tokens):
    x = _bf16(np.random.default_rng(7), tokens, HL, D)
    served(False)
    want = _bits(jax.jit(msa_fp4.rotate_queries)(x))
    monkeypatch.setattr(msa_fp4, "_hadamard_kernel", _bf16_products_kernel)
    served(True)
    got = _bits(jax.jit(msa_fp4.rotate_queries)(x))
    assert not np.array_equal(got, want), "the comparison missed a changed kernel"
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("tokens", [96, 128, 192, 256])
def test_rotate_queries_head_major_bitwise(served, tokens):
    """Head-major variant (for the DCP4 stage): flag on equals the flag-off
    rotation transposed, bit for bit; the Pallas kernel runs from T = 128."""
    x = _bf16(np.random.default_rng(tokens + 11), tokens, HL, D)
    served(False)
    want = _bits(jax.jit(msa_fp4.rotate_queries)(x).transpose(1, 0, 2))
    off = _bits(jax.jit(msa_fp4.rotate_queries_head_major)(x))
    np.testing.assert_array_equal(off, want)
    served(True)
    got = _bits(jax.jit(msa_fp4.rotate_queries_head_major)(x))
    assert got.shape == (HL, tokens, D)
    np.testing.assert_array_equal(got, want)
    jaxpr = str(jax.make_jaxpr(msa_fp4.rotate_queries_head_major)(x))
    assert ("minimax_m3_hadamard_rows_hm" in jaxpr) == (tokens >= 128)


def test_rotate_queries_head_major_negative_control(served, monkeypatch):
    x = _bf16(np.random.default_rng(5), 192, HL, D)
    served(False)
    want = _bits(jax.jit(msa_fp4.rotate_queries)(x).transpose(1, 0, 2))

    def bad(x_ref, h_ref, o_ref):
        n = h_ref.shape[0]
        h = h_ref[...]
        for i in range(x_ref.shape[1]):
            xi = x_ref[:, i, :]
            lo = jnp.dot(xi[:, : n // 2], h[: n // 2], preferred_element_type=jnp.float32)
            hi = jnp.dot(xi[:, n // 2 :], h[n // 2 :], preferred_element_type=jnp.float32)
            y = lo.astype(jnp.bfloat16).astype(jnp.float32) + hi.astype(jnp.bfloat16).astype(jnp.float32)
            o_ref[i] = (y * (1.0 / n)).astype(o_ref.dtype)

    monkeypatch.setattr(msa_fp4, "_hadamard_hm_kernel", bad)
    served(True)
    got = _bits(jax.jit(msa_fp4.rotate_queries_head_major)(x))
    assert not np.array_equal(got, want)
