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
"""Tests for the `kv_update_only` mode of the RPA v3 kernel.

`kv_update_only=True` writes the new tokens' K/V and skips the attention. The
invariant under test: the KV cache it leaves is byte-identical to the cache a
normal call leaves, for every stage (DECODE, PREFILL, MIXED), with and without
the PREFILL stage, and for new tokens that start mid-block, at a block boundary,
or span several KV blocks. With a sliding window a normal call may leave out
new tokens that no later query can see, so there the cache is checked against
the reference, which writes every new token.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K

_Q_HEADS_PER_KV_HEAD, _HEAD_DIM, _PREFILL_LEN = 4, 128, 16

# (q_len, kv_len) per request; the context is kv_len - q_len. With pages of 16
# tokens and KV blocks of two pages (32 tokens), the new tokens start mid-block,
# exactly at a block boundary (context 64), with no context, or span blocks.
_DECODE = ((1, 1), (1, 33), (1, 64), (1, 300))
_PREFILL = ((_PREFILL_LEN, 16), (_PREFILL_LEN, 80), (_PREFILL_LEN, 250))
_MIXED = ((3, 3), (16, 70), (40, 300), (7, 64), (100, 120))


def _page_table(seqs, page_size):
    """(page indices, max_num_seqs, pages_per_seq, num_pages) for `seqs`."""
    max_num_seqs = len(seqs) + 2  # with padding rows
    pages_per_seq = -(-max(kv for _, kv in seqs) // page_size)
    num_pages = max_num_seqs * pages_per_seq + 3
    rng = np.random.default_rng(1)
    pages = rng.permutation(num_pages)[: max_num_seqs * pages_per_seq]
    return pages, max_num_seqs, pages_per_seq, num_pages


def _run(
    kv_update_only,
    *,
    seqs,
    distribution,
    kv_dtype,
    num_kv_heads,
    page_size,
    chunk_prefill_size,
    use_causal_mask,
    sliding_window,
    block_sizes,
    impl,
):
    rng = np.random.default_rng(0)
    num_tokens = sum(q for q, _ in seqs) + 5  # with padding tokens
    pages, max_num_seqs, _, num_pages = _page_table(seqs, page_size)
    num_q_heads = num_kv_heads * _Q_HEADS_PER_KV_HEAD

    def rand(shape, dtype):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32), dtype)

    # Fresh copies: the kernel donates its inputs.
    q = rand((num_tokens, num_q_heads, _HEAD_DIM), jnp.bfloat16)
    k = rand((num_tokens, num_kv_heads, _HEAD_DIM), kv_dtype)
    v = rand((num_tokens, num_kv_heads, _HEAD_DIM), kv_dtype)
    cache_shape = K.get_kv_cache_shape(
        num_pages, page_size, num_kv_heads, _HEAD_DIM, kv_dtype
    )
    kv_cache = rand(cache_shape, kv_dtype)
    kv_lens = [kv for _, kv in seqs] + [0] * (max_num_seqs - len(seqs))
    cu_q_lens = np.cumsum([0] + [q for q, _ in seqs]).tolist()
    cu_q_lens += [cu_q_lens[-1]] * (max_num_seqs + 1 - len(cu_q_lens))

    kwargs = dict(
        sm_scale=_HEAD_DIM**-0.5,
        use_causal_mask=use_causal_mask,
        sliding_window=sliding_window,
        kv_update_only=kv_update_only,
    )
    if impl == "pallas":
        fn = K.ragged_paged_attention
        kwargs |= dict(chunk_prefill_size=chunk_prefill_size)
        if block_sizes is not None:
            _, bkv_sz, _, bkv_csz = block_sizes
            kwargs |= dict(
                d_block_sizes=(1, bkv_sz, 1, bkv_csz),
                p_block_sizes=block_sizes,
                m_block_sizes=block_sizes,
            )
    else:
        fn = K.ref_ragged_paged_attention
    _, new_cache = fn(
        q,
        k,
        v,
        kv_cache,
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(pages, jnp.int32),
        jnp.asarray(cu_q_lens, jnp.int32),
        jnp.asarray(distribution, jnp.int32),
        **kwargs,
    )
    return np.asarray(jax.lax.bitcast_convert_type(new_cache, jnp.uint8))


def _assert_same_cache(impl, **case):
    want = _run(False, impl=impl, **case)
    got = _run(True, impl=impl, **case)
    assert np.array_equal(got, want), np.argwhere(got != want)[:10]


def _assert_sliding_window_cache(**case):
    """kv_update_only writes every new token, as the reference does. A normal
    call writes the same bytes except, possibly, new tokens that are out of the
    window of every later query (position < kv_len - sliding_window)."""
    want = _run(True, impl="ref", **case)
    got = _run(True, impl="pallas", **case)
    assert np.array_equal(got, want), np.argwhere(got != want)[:10]

    normal = _run(False, impl="pallas", **case)
    # The case has a request whose last query block skips some new tokens.
    assert (normal != got).any()
    page_size, window = case["page_size"], case["sliding_window"]
    pages, _, pages_per_seq, _ = _page_table(case["seqs"], page_size)
    for page, row in {tuple(i[:2]) for i in np.argwhere(normal != got)}:
        seq, page_in_seq = divmod(int(np.flatnonzero(pages == page)[0]), pages_per_seq)
        position = page_in_seq * page_size + row
        assert position < case["seqs"][seq][1] - window, (seq, position)


def _case(stages, **overrides):
    seqs = []
    distribution = []
    for name, stage_seqs in (("d", _DECODE), ("p", _PREFILL), ("m", _MIXED)):
        if name in stages:
            seqs += stage_seqs
        distribution.append(len(seqs))
    case = dict(
        seqs=tuple(seqs),
        distribution=tuple(distribution),
        kv_dtype=jnp.bfloat16,
        num_kv_heads=2,
        page_size=16,
        chunk_prefill_size=_PREFILL_LEN,
        use_causal_mask=True,
        sliding_window=None,
        # (bq_sz, bkv_sz, bq_csz, bkv_csz): two-page KV blocks, and MIXED
        # requests longer than 32 queries take several query blocks.
        block_sizes=(32, 32, 16, 16),
    )
    return case | overrides


_CASES = {
    "all_stages": _case("dpm"),
    "decode_only": _case("d"),
    "prefill_only": _case("p"),
    "mixed_only": _case("m"),
    # Without the PREFILL stage both modes skip the PREFILL requests.
    "no_prefill_stage": _case("dpm", chunk_prefill_size=None),
    "non_causal": _case("dpm", use_causal_mask=False),
    "page_64": _case("dpm", page_size=64, block_sizes=(32, 128, 16, 64)),
    "default_block_sizes": _case("dpm", block_sizes=None),
    "fp8": _case("dpm", kv_dtype=jnp.float8_e4m3fn),
    # One KV head: K and V share a packed row, padded for fp8.
    "one_kv_head": _case("dpm", num_kv_heads=1),
    "one_kv_head_fp8": _case("dpm", num_kv_heads=1, kv_dtype=jnp.float8_e4m3fn),
}


# The reference ignores chunk_prefill_size and the block sizes, so most cases
# reach the same few lines of it; these cover its stages, fp8 and packed rows.
_REF_CASES = ("all_stages", "fp8", "one_kv_head_fp8")


@pytest.mark.parametrize("case", _REF_CASES, ids=str)
def test_ref_kv_update_only_matches_normal_cache(case):
    _assert_same_cache("ref", **_CASES[case])


@pytest.mark.tpu_test
@pytest.mark.parametrize("case", list(_CASES), ids=str)
def test_kv_update_only_matches_normal_cache(case):
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU.")
    _assert_same_cache("pallas", **_CASES[case])


@pytest.mark.tpu_test
def test_kv_update_only_with_sliding_window_writes_every_new_token():
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU.")
    _assert_sliding_window_cache(**_case("dpm", sliding_window=24))


@pytest.mark.parametrize("fn", [K.ragged_paged_attention, K.ref_ragged_paged_attention])
def test_kv_update_only_rejects_skip_kv_update(fn):
    x = jnp.zeros((1, 1, _HEAD_DIM), jnp.bfloat16)
    cache = jnp.zeros(
        K.get_kv_cache_shape(1, 16, 1, _HEAD_DIM, jnp.bfloat16), jnp.bfloat16
    )
    ints = jnp.zeros((2,), jnp.int32)
    with pytest.raises(ValueError, match="mutually exclusive"):
        fn(
            x, x, x, cache, ints[:1], ints[:1], ints, jnp.zeros((3,), jnp.int32),
            skip_kv_update=True, kv_update_only=True,
        )  # fmt: skip


def test_bundled_entry_rejects_kv_update_only():
    x = jnp.zeros((1, 1, _HEAD_DIM), jnp.bfloat16)
    shape = K.get_kv_cache_shape(1, 16, 1, _HEAD_DIM, jnp.bfloat16)
    bundle = jnp.zeros((shape[0], 1, *shape[1:]), jnp.bfloat16)
    ints = jnp.zeros((2,), jnp.int32)
    with pytest.raises(ValueError, match="not supported by the bundled"):
        K.ragged_paged_attention_bundled(
            x, x, x, bundle, jnp.int32(0), ints[:1], ints[:1], ints,
            jnp.zeros((3,), jnp.int32), kv_update_only=True,
        )  # fmt: skip
