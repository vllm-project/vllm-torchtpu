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
"""Correctness tests for batched ragged paged attention."""

import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest, parameterized
from jax._src import dtypes
from jax._src import test_util as jtu
from jax.experimental.pallas import tpu as pltpu

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import (
    TWO_LANE_RUNG_SEQ_LENS,
    rpa_kernels,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    utils,
    wrapper,
)

pytestmark = pytest.mark.tpu_test

jax.config.parse_flags_with_absl()


_FOUR_WINDOWS = [(4, 260), (4, 100), (4, 300), (4, 37)]
# skip_empty_mixed cases: (sequences as (q_len, kv_len), distribution). The
# 16-token calls exceed decode_query_size=4, so MIXED runs under its lax.cond
# (true branch unless its range [d0, d2) is empty); d0..d1 is where the runner
# puts static verify windows. The 4-token calls run DECODE alone with the skip.
_SKIP_CASES = {
    "mixed_runs": ([(4, 260), (4, 100), (8, 300)], (2, 2, 3)),
    "mixed_empty": (_FOUR_WINDOWS, (4, 4, 4)),
    "decode_alone": ([(1, 260), (3, 100)], (1, 1, 2)),
    "verify_only": (_FOUR_WINDOWS, (0, 4, 4)),
    "decode_and_verify": (_FOUR_WINDOWS, (2, 4, 4)),
    "all_segments": ([(4, 260), (4, 100), (8, 300)], (1, 2, 3)),
    "one_decode": ([(4, 260)], (1, 1, 1)),
    "one_mixed": ([(4, 260)], (0, 0, 1)),
}
_SKIP_COND_CASES = {
    "mixed_runs",
    "mixed_empty",
    "verify_only",
    "decode_and_verify",
    "all_segments",
}
# DECODE alone computes, with the skip, a chunk MIXED computes without it.
_SKIP_DECODE_FOR_MIXED = {"decode_alone", "one_mixed"}


@jax.jit
def _assert_cache_equal(actual: jax.Array, expected: jax.Array) -> jax.Array:
    return jnp.all(jnp.logical_or(jnp.isnan(expected), actual == expected))


def cdiv(a, b):
    return (a + b - 1) // b


def merge_kv(
    k: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
    v: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
):
    assert k.shape == v.shape
    assert k.dtype == v.dtype
    max_num_tokens, actual_num_kv_heads, actual_head_dim = k.shape
    kv_packing = utils.get_dtype_packing(k.dtype)
    actual_num_kv_heads_x2 = actual_num_kv_heads * 2
    num_kv_heads_x2 = utils.align_to(actual_num_kv_heads_x2, kv_packing)

    head_dim = utils.align_to(actual_head_dim, 128)
    kv = jnp.pad(
        jnp.concat([k, v], axis=-1).reshape(
            max_num_tokens, actual_num_kv_heads_x2, actual_head_dim
        ),
        (
            (0, 0),
            (0, num_kv_heads_x2 - actual_num_kv_heads_x2),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    ).reshape(
        max_num_tokens,
        num_kv_heads_x2 // kv_packing,
        kv_packing,
        head_dim,
    )
    return kv


def ref_ragged_paged_attention(
    queries: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    keys: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    values: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    kv_cache: jax.Array,
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing,
    #  head_dim]
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    use_causal_mask: bool = True,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    out_dtype: Any = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
):
    if out_dtype is None:
        out_dtype = jnp.float32 if queries.dtype == jnp.float32 else jnp.bfloat16

    if mask_value is None:
        # We do not set to -inf directly because (-inf) - (-inf) is nan.
        mask_value = -float(jnp.finfo(out_dtype).max)

    actual_head_dim = queries.shape[2]
    actual_num_q_heads = queries.shape[1]
    actual_num_kv_heads = keys.shape[1]
    merged_kv = merge_kv(keys, values)
    assert merged_kv.shape[-3:] == kv_cache.shape[-3:]

    _, page_size, num_kv_heads_x2_per_kv_packing, kv_packing, head_dim = kv_cache.shape
    num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing
    assert num_kv_heads_x2 % 2 == 0
    assert actual_num_q_heads % actual_num_kv_heads == 0
    assert head_dim % 128 == 0
    assert utils.get_dtype_packing(kv_cache.dtype) == kv_packing
    assert num_kv_heads_x2 == utils.align_to(actual_num_kv_heads * 2, kv_packing)
    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs
    outputs = []

    for i in range(distribution[-1]):
        q_start = cu_q_lens[i]
        q_end = cu_q_lens[i + 1]
        q_len = q_end - q_start

        kv_len = kv_lens[i]
        indices_start = i * pages_per_seq
        indices_end = indices_start + cdiv(kv_len, page_size)
        indices = page_indices[indices_start:indices_end]
        q = queries[q_start:q_end, :, :actual_head_dim]

        # Update the kv cache.
        assert kv_len - q_len >= 0
        gathered_kv = kv_cache[indices]
        gathered_shape = gathered_kv.shape
        gathered_kv = gathered_kv.reshape(-1, *gathered_shape[-3:])
        gathered_kv = gathered_kv.at[kv_len - q_len : kv_len].set(
            merged_kv[q_start:q_end]
        )
        kv_cache = kv_cache.at[indices].set(gathered_kv.reshape(gathered_shape))

        kv = gathered_kv.reshape(-1, num_kv_heads_x2, head_dim)[
            :, : actual_num_kv_heads * 2, :
        ].reshape(-1, actual_num_kv_heads, head_dim * 2)
        k = kv[:kv_len, :, :head_dim][:, :, :actual_head_dim]
        v = kv[:kv_len, :, head_dim:][:, :, :actual_head_dim]
        k = jnp.repeat(k, actual_num_q_heads_per_kv_head, axis=1)
        v = jnp.repeat(v, actual_num_q_heads_per_kv_head, axis=1)

        if q_scale is not None:
            q = q / q_scale
            if jnp.issubdtype(k.dtype, jnp.floating):
                dtype_info = jnp.finfo(k.dtype)
                minval = float(dtype_info.min)
                maxval = float(dtype_info.max)
                q = jnp.clip(q, min=minval, max=maxval)
            q = q.astype(k.dtype)

        attn = jnp.einsum(
            "qhd,khd->hqk", q, k, preferred_element_type=jnp.float32
        ).astype(out_dtype)
        attn *= sm_scale
        if k_scale is not None:
            attn *= k_scale
        if q_scale is not None:
            attn *= q_scale
        if soft_cap is not None:
            attn = soft_cap * jnp.tanh(attn / soft_cap)

        q_span = (kv_len - q_len) + jax.lax.broadcasted_iota(jnp.int32, attn.shape, 1)
        kv_span = jax.lax.broadcasted_iota(jnp.int32, attn.shape, 2)
        # Non-causal attention sees the whole sequence; a sliding window is
        # symmetric (|q - k| < sliding_window).
        mask = q_span >= kv_span if use_causal_mask else jnp.ones_like(attn, bool)
        if sliding_window is not None:
            mask = jnp.logical_and(mask, q_span < kv_span + sliding_window)
            if not use_causal_mask:
                mask = jnp.logical_and(mask, kv_span < q_span + sliding_window)
        attn = jnp.where(mask, attn, mask_value)
        attn = jax.nn.softmax(attn, axis=-1).astype(v.dtype)

        out = jnp.einsum("hqk,khd->qhd", attn, v).astype(out_dtype)
        if v_scale is not None:
            out *= v_scale

        outputs.append(out)

    result = jnp.concatenate(outputs, axis=0)
    return result, kv_cache


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class RaggedPagedAttentionKernelTest(jtu.JaxTestCase):
    def _test_ragged_paged_attention(
        self,
        seq_lens,  # List[(q_len, kv_len)]
        num_heads,  # [num_q_heads, num_kv_heads]
        head_dim,
        page_size,
        q_dtype,
        kv_dtype,
        num_pages,
        *,
        bq_sz=64,
        bkv_sz=256,
        bq_csz=32,
        vmem_limit_bytes=64 * 1024 * 1024,
        max_num_batched_tokens=512,
        max_num_seq=8,
        sliding_window: int | None = None,
        soft_cap: float | None = None,
        q_scale: float | None = None,
        k_scale: float | None = None,
        v_scale: float | None = None,
        kv_layout: configs.KVLayout = configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size: int = 1,
        distribution: jax.Array | None = None,
        nan_kv_seq_idx: int | None = None,
        nan_new_seq_idx: int | None = None,
        mask_invalid_v: bool | None = None,
        tuned_tiles: bool | None = None,
        decode_batch_size: int | None = None,
        expect_kernel_tiles: tuple[str, ...] = (),
        expect_decode_lanes: int | None = None,
        use_causal_mask: bool = True,
        batch_size: int | None = None,
    ):
        """tuned_tiles=None passes the block sizes above, with batch_size
        lanes (2, or 1 on a SEQ_ALONG_LANE cache, when None); True or False lets
        the wrapper pick its tiles with or without the tuned rules, for
        decode_batch_size decode lanes (the wrapper's default when None).
        Each of expect_kernel_tiles ("-b<batch>-q<bq>-k<bkv>") must end the
        name of one RPA kernel the call traces, and with expect_decode_lanes
        every DECODE kernel the call traces must work on that many
        sequences."""
        if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
            # Tokens live on the lane dim, so page_size must be a multiple of 128.
            page_size = utils.align_to(page_size, 128)
        bkv_sz = utils.align_to(bkv_sz, page_size)

        rng = np.random.default_rng(1234)

        def gen_random(shape, dtype):
            return jnp.array(rng.random(size=shape, dtype=np.float32)).astype(dtype)

        if not jtu.is_device_tpu_at_least(version=4):
            self.skipTest("Expect TPUv4+")
        cu_q_lens = [0]
        kv_lens = []
        for q_len, kv_len in seq_lens:
            assert q_len <= kv_len
            cu_q_lens.append(cu_q_lens[-1] + q_len)
            kv_lens.append(kv_len)

        max_num_batched_tokens = max(
            utils.align_to(cu_q_lens[-1], 128), max_num_batched_tokens
        )
        max_num_seq = max(utils.align_to(len(seq_lens), 8), max_num_seq)
        max_kv_len = max(kv_lens)
        pages_per_seq = cdiv(max_kv_len, page_size)
        num_q_heads, num_kv_heads = num_heads

        q = gen_random((max_num_batched_tokens, num_q_heads, head_dim), q_dtype)
        k = gen_random((max_num_batched_tokens, num_kv_heads, head_dim), kv_dtype)
        v = gen_random((max_num_batched_tokens, num_kv_heads, head_dim), kv_dtype)
        page_cnt = 0
        page_indices_list = []
        kv_pages_list = []
        seq_page_ranges = []
        kv_packing = utils.get_dtype_packing(kv_dtype)
        padded_head_dim = utils.align_to(head_dim, 128)
        num_kv_heads_x2 = utils.align_to(num_kv_heads * 2, kv_packing)
        for kv_len in kv_lens:
            kv = gen_random(
                (
                    kv_len,
                    num_kv_heads_x2 // kv_packing,
                    kv_packing,
                    padded_head_dim,
                ),
                kv_dtype,
            )
            kv = jnp.pad(
                kv,
                (
                    (
                        0,
                        cdiv(kv_len, page_size) * page_size - kv_len,
                    ),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                ),
                constant_values=jnp.nan,
            ).reshape(
                -1,
                page_size,
                num_kv_heads_x2 // kv_packing,
                kv_packing,
                padded_head_dim,
            )
            indices = page_cnt + jnp.arange(kv.shape[0], dtype=jnp.int32)
            indices = jnp.pad(
                indices,
                ((0, pages_per_seq - indices.shape[0]),),
                constant_values=jnp.nan,
            )
            page_indices_list.append(indices)
            seq_page_ranges.append((page_cnt, page_cnt + kv.shape[0]))
            page_cnt += kv.shape[0]
            kv_pages_list.append(kv)

        kv_cache = jnp.concatenate(kv_pages_list, axis=0)
        kv_cache = jnp.pad(
            kv_cache,
            ((0, num_pages - kv_cache.shape[0]), (0, 0), (0, 0), (0, 0), (0, 0)),
            constant_values=jnp.nan,
        )
        nan_rows = None
        if nan_kv_seq_idx is not None:
            # Fill this sequence's cached KV with NaN, so it attends to NaN.
            first, last = seq_page_ranges[nan_kv_seq_idx]
            kv_cache = kv_cache.at[first:last].set(jnp.nan)
            nan_rows = slice(cu_q_lens[nan_kv_seq_idx], cu_q_lens[nan_kv_seq_idx + 1])
        if nan_new_seq_idx is not None:
            nan_rows = slice(cu_q_lens[nan_new_seq_idx], cu_q_lens[nan_new_seq_idx + 1])
            v = v.at[nan_rows].set(jnp.nan)
        page_indices = jnp.stack(page_indices_list, axis=0)
        page_indices = jnp.pad(
            page_indices,
            ((0, max_num_seq - page_indices.shape[0]), (0, 0)),
            constant_values=jnp.nan,
        )
        page_indices = page_indices.reshape(-1)

        cu_q_lens = jnp.array(cu_q_lens, dtype=jnp.int32)
        cu_q_lens = jnp.pad(cu_q_lens, (0, max_num_seq + 1 - cu_q_lens.shape[0]))
        kv_lens = jnp.array(kv_lens, dtype=jnp.int32)
        kv_lens = jnp.pad(kv_lens, (0, max_num_seq - kv_lens.shape[0]))
        if distribution is None:
            distribution = jnp.array([0, 0, len(seq_lens)], dtype=jnp.int32)

        args = (
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
        )

        kwargs = {
            "sliding_window": sliding_window,
            "soft_cap": soft_cap,
            "q_scale": q_scale,
            "k_scale": k_scale,
            "v_scale": v_scale,
            "use_causal_mask": use_causal_mask,
        }

        expected, expected_kv_cache = ref_ragged_paged_attention(
            *jax.tree.map(lambda x: x.copy(), args),
            **kwargs,
        )

        rpa_kv_cache = kv_cache
        num_sublanes = pltpu.get_tpu_info().num_sublanes
        aligned_head_dim_rpa = utils.align_to(
            head_dim,
            num_sublanes * kv_packing
            if kv_layout == configs.KVLayout.SEQ_ALONG_LANE
            else 128,
        )

        if aligned_head_dim_rpa != 128:
            rpa_kv_cache = rpa_kv_cache[..., :aligned_head_dim_rpa]

        if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
            # kv_cache shape: [num_pages, page_size, num_kv_heads_x2 // kv_packing,
            #                  kv_packing, aligned_head_dim_rpa]. Combined head h is
            # packing slot h; the kernel's cache holds the real K and V heads only
            # (num_kv_heads * 2), not the packing pad of a single KV head.
            rpa_kv_cache = rpa_kv_cache.reshape(
                num_pages,
                page_size,
                num_kv_heads_x2,
                aligned_head_dim_rpa // kv_packing,
                kv_packing,
            ).transpose(0, 2, 3, 4, 1)[:, : num_kv_heads * 2]

        rpa_args = (
            q,
            k,
            v,
            rpa_kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
        )

        rpa_bkv_sz = bkv_sz
        rpa_batch_size = 2
        if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
            rpa_batch_size = 1
        if batch_size is not None:
            rpa_batch_size = batch_size

        decode_block_sizes = configs.BlockSizes(
            bq_sz=bq_sz,
            bq_c_sz=bq_csz,
            bkv_sz=rpa_bkv_sz,
            batch_size=rpa_batch_size,
        )
        prefill_block_sizes = configs.BlockSizes(
            bq_sz=bq_sz,
            bq_c_sz=bq_csz,
            bkv_sz=rpa_bkv_sz,
            batch_size=rpa_batch_size,
        )

        if tuned_tiles is None:
            tile_kwargs = {
                "decode_block_sizes": decode_block_sizes,
                "prefill_block_sizes": prefill_block_sizes,
            }
        else:
            options = {"tuned_tiles": tuned_tiles}
            if decode_batch_size is not None:
                options["decode_batch_size"] = decode_batch_size
            tile_kwargs = {"tile_options": configs.TileOptions(**options)}
        call_kwargs = dict(
            **kwargs,
            **tile_kwargs,
            vmem_limit_bytes=vmem_limit_bytes,
            kv_layout=kv_layout,
            decode_query_size=decode_query_size,
            mask_invalid_v=mask_invalid_v,
        )
        if expect_kernel_tiles or expect_decode_lanes is not None:
            names = [
                eqn.params["name"]
                for eqn in rpa_kernels(
                    lambda *a: wrapper.ragged_paged_attention(*a, **call_kwargs),
                    *rpa_args,
                )
            ]
            for tiles in expect_kernel_tiles:
                assert any(name.endswith(tiles) for name in names), (tiles, names)
            if expect_decode_lanes is not None:
                decode = f"RPA{configs.RpaCase.DECODE.symbol}-"
                lanes = re.compile(rf"-b{expect_decode_lanes}-q\d+-k\d+$")
                decode_names = [n for n in names if n.startswith(decode)]
                assert decode_names, names
                assert all(lanes.search(n) for n in decode_names), names
        output, updated_kv_cache = wrapper.ragged_paged_attention(
            *jax.tree.map(lambda x: x.copy(), rpa_args), **call_kwargs
        )
        output = output[: cu_q_lens[distribution[-1]]]

        if aligned_head_dim_rpa != 128:
            expected_kv_cache = expected_kv_cache[..., :aligned_head_dim_rpa]

        if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
            # updated_kv_cache shape: [num_pages, num_kv_heads * 2,
            #                          aligned_head_dim_rpa // kv_packing, kv_packing,
            #                          page_size]; compare it with the same real
            # heads of the reference cache.
            updated_kv_cache = updated_kv_cache.transpose(0, 4, 1, 2, 3).reshape(
                num_pages, page_size, num_kv_heads * 2, aligned_head_dim_rpa
            )
            expected_kv_cache = expected_kv_cache.reshape(
                num_pages, page_size, num_kv_heads_x2, aligned_head_dim_rpa
            )[:, :, : num_kv_heads * 2]

        dtype_bits = dtypes.itemsize_bits(jnp.dtype(kv_dtype))
        tols = {
            32: 0.15,
            16: 0.2,
            8: 0.2,
            4: 0.2,
        }
        tol = tols[dtype_bits]
        if nan_rows is not None:
            # Every other sequence must stay finite and match the reference.
            self.assertTrue(jnp.isnan(output[nan_rows]).all().item())
            keep = np.ones(output.shape[0], dtype=bool)
            keep[nan_rows] = False
            output, expected = output[keep], expected[keep]
            self.assertTrue(jnp.isfinite(output).all().item())
        self.assertAllClose(output, expected, atol=tol, rtol=tol)
        self.assertTrue(
            _assert_cache_equal(updated_kv_cache, expected_kv_cache).item(),
            "updated_kv_cache does not match expected_kv_cache",
        )
        self.assertEqual(output.shape[-1], head_dim)

    @parameterized.product(
        dtype=[jnp.float32, jnp.bfloat16],
        block_sizes=[
            # (bq_sz, bkv_sz, bq_csz)
            (64, 256, 32),
            (60, 48, 30),
        ],
        kv_layout=[
            configs.KVLayout.HEAD_ALONG_SUBLANE,
            configs.KVLayout.SEQ_ALONG_LANE,
        ],
        page_size=[16, 256, 512],
    )
    def test_ragged_paged_attention_basic(
        self, dtype, block_sizes, kv_layout, page_size
    ):
        seq_lens = [(192, 328), (128, 180), (64, 255)]
        num_heads = (32, 8)
        head_dim = 128
        num_pages = 100

        bq_sz, bkv_sz, bq_csz = block_sizes

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
            bq_sz=bq_sz,
            bkv_sz=bkv_sz,
            bq_csz=bq_csz,
            kv_layout=kv_layout,
        )

    @parameterized.product(
        page_size=[128, 256, 512],
        bq_sz=[1, 64],
    )
    def test_ragged_paged_attention_seq_along_lane_page_size(self, page_size, bq_sz):
        # page_size > 128 only matters for SEQ_ALONG_LANE, where tokens are packed
        # along the lane dim. Without a distribution every sequence is MIXED, so
        # both bq_sz values take the prefill roll path (`_stitch_prefill_lane`):
        # bq_sz=1 with one new token per sequence, bq_sz=64 with five. kv_lens
        # are deliberately not multiples of 128.
        q_len = 1 if bq_sz == 1 else 5
        seq_lens = [(q_len, n) for n in (18, 129, 597, 1107, 31, 1328)]
        self._test_ragged_paged_attention(
            seq_lens,
            (32, 8),
            128,
            page_size,
            jnp.bfloat16,
            jnp.bfloat16,
            1000,
            bq_sz=bq_sz,
            bq_csz=bq_sz,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        )

    @parameterized.product(
        kv_layout=[
            configs.KVLayout.HEAD_ALONG_SUBLANE,
            configs.KVLayout.SEQ_ALONG_LANE,
        ],
    )
    def test_ragged_paged_attention_large_schedule(self, kv_layout):
        seq_lens = [(1, 8191)] * 1024
        num_heads = (16, 1)
        head_dim = 256
        page_size = 256
        q_dtype = jnp.bfloat16.dtype
        kv_dtype = jnp.bfloat16.dtype
        num_pages = cdiv(8192, page_size) * len(seq_lens) + 32
        bq_sz = 1
        bq_csz = 1
        bkv_sz = 1792

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            q_dtype,
            kv_dtype,
            num_pages,
            bq_sz=bq_sz,
            bkv_sz=bkv_sz,
            bq_csz=bq_csz,
            kv_layout=kv_layout,
        )

    # TODO: Support integer (int8, int4) and fp4 kv cache
    @parameterized.product(
        q_dtype=[jnp.bfloat16],
        kv_dtype=[jnp.float8_e5m2, jnp.float8_e4m3fn],
        kv_scales=[(0.5, 0.5), (None, None)],
    )
    def test_ragged_paged_attention_quantized_kv_cache(
        self, q_dtype, kv_dtype, kv_scales
    ):
        if not jtu.is_device_tpu_at_least(version=5):
            self.skipTest("Expect TPUv5+")
        seq_lens = [(192, 328), (128, 180), (64, 255)]
        num_heads = (32, 8)
        head_dim = 128
        page_size = 16
        num_pages = 1000
        k_scale, v_scale = kv_scales

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            q_dtype,
            kv_dtype,
            num_pages,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    @parameterized.product(
        q_dtype=[jnp.bfloat16],
        kv_dtype=[jnp.float8_e5m2, jnp.float8_e4m3fn],
        q_scale=[0.5],
        kv_scales=[(0.5, 0.5), (None, None)],
    )
    def test_ragged_paged_attention_quantized_attention(
        self, q_dtype, kv_dtype, q_scale, kv_scales
    ):
        if not jtu.is_device_tpu_at_least(version=5):
            self.skipTest("Expect TPUv5+")
        seq_lens = [(192, 328), (128, 180), (64, 255)]
        num_heads = (32, 8)
        head_dim = 128
        page_size = 16
        num_pages = 1000
        k_scale, v_scale = kv_scales

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            q_dtype,
            kv_dtype,
            num_pages,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    @parameterized.product(
        dtype=[jnp.float32, jnp.bfloat16],
    )
    def test_ragged_paged_attention_decode_only(self, dtype):
        seq_lens = [
            (1, 18),
            (1, 129),
            (1, 597),
            (1, 122),
            (1, 64),
            (1, 322),
            (1, 463),
            (1, 181),
            (1, 1107),
            (1, 123),
            (1, 31),
            (1, 18),
            (1, 1229),
            (1, 229),
            (1, 87),
            (1, 1328),
        ]
        num_heads = (32, 8)
        head_dim = 128
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
        )

    @parameterized.product(
        dtype=[jnp.float32, jnp.bfloat16],
    )
    def test_ragged_paged_attention_spec_decode(self, dtype):
        # Multi-token decode queries (e.g. speculative decoding verification)
        # where K > 1 new tokens are added to sequences at various existing lengths
        # including page-boundary crossings (page_size = 16).
        seq_lens = [
            (4, 18),
            (4, 129),
            (3, 597),
            (4, 122),
            (2, 64),
            (4, 322),
            (4, 463),
            (3, 181),
            (4, 1107),
            (2, 123),
            (4, 31),
            (4, 18),
            (4, 1229),
            (3, 229),
            (4, 87),
            (4, 1328),
        ]
        num_heads = (32, 8)
        head_dim = 128
        page_size = 16
        num_pages = 1000

        distribution = jnp.array(
            [len(seq_lens), len(seq_lens), len(seq_lens)], dtype=jnp.int32
        )

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
            distribution=distribution,
            decode_query_size=4,
        )

    @parameterized.product(
        dtype=[jnp.float32, jnp.bfloat16],
        kv_layout=[
            configs.KVLayout.HEAD_ALONG_SUBLANE,
            configs.KVLayout.SEQ_ALONG_LANE,
        ],
        sliding_window=[None, 5, 128, 1000],
    )
    def test_ragged_paged_attention_non_causal_spec_decode(
        self, dtype, kv_layout, sliding_window
    ):
        # DFlash draft blocks: K + 1 = 16 queries per sequence attend to every KV
        # position, including the block's own later tokens, and with a sliding
        # window to keys with |q - k| < window. KV lengths cross page and
        # KV-tile boundaries, so the last tile is often partial; windows of 5 and
        # 128 start mid-tile.
        q_len = 16
        seq_lens = [
            (q_len, kv_len) for kv_len in (16, 17, 129, 256, 257, 270, 597, 1107, 1328)
        ]
        self._test_ragged_paged_attention(
            seq_lens,
            (32, 8),
            128,
            16,
            dtype,
            dtype,
            1000,
            bq_sz=q_len,
            bq_csz=q_len,
            kv_layout=kv_layout,
            distribution=jnp.array([len(seq_lens)] * 3, dtype=jnp.int32),
            decode_query_size=q_len,
            use_causal_mask=False,
            sliding_window=sliding_window,
        )

    @parameterized.product(
        dtype=[jnp.float32, jnp.bfloat16],
        block_sizes=[
            # (bq_sz, bkv_sz, bq_csz)
            (64, 256, 32),
            (60, 48, 30),
        ],
        kv_layout=[
            configs.KVLayout.HEAD_ALONG_SUBLANE,
            configs.KVLayout.SEQ_ALONG_LANE,
        ],
        sliding_window=[None, 5, 128],
    )
    def test_ragged_paged_attention_non_causal_mixed(
        self, dtype, block_sizes, kv_layout, sliding_window
    ):
        # Ragged prefill and decode in the MIXED stage. Early Q tiles of a
        # prefill must now visit KV tiles past their diagonal; a sliding window
        # bounds both edges (|q - k| < window) for non-causal attention.
        seq_lens = [(192, 328), (1, 129), (64, 64), (7, 300), (130, 515), (1, 18)]
        bq_sz, bkv_sz, bq_csz = block_sizes
        self._test_ragged_paged_attention(
            seq_lens,
            (32, 8),
            128,
            16,
            dtype,
            dtype,
            1000,
            bq_sz=bq_sz,
            bkv_sz=bkv_sz,
            bq_csz=bq_csz,
            kv_layout=kv_layout,
            use_causal_mask=False,
            sliding_window=sliding_window,
        )

    @parameterized.product(
        kv_dtype=[jnp.float8_e4m3fn, jnp.float8_e5m2],
        stage=["decode", "mixed"],
        kv_layout=[
            configs.KVLayout.HEAD_ALONG_SUBLANE,
            configs.KVLayout.SEQ_ALONG_LANE,
        ],
    )
    def test_ragged_paged_attention_non_causal_quantized_kv_cache(
        self, kv_dtype, stage, kv_layout
    ):
        # Non-causal attention on an FP8 KV cache with KV scales, as a DFlash
        # draft runs under --kv-cache-dtype fp8: the DECODE stage with 16-query
        # draft blocks, and ragged prefill and decode in the MIXED stage.
        if not jtu.is_device_tpu_at_least(version=5):
            self.skipTest("Expect TPUv5+")
        if stage == "decode":
            q_len = 16
            seq_lens = [(q_len, kv_len) for kv_len in (16, 17, 257, 597, 1328)]
            stage_kwargs = dict(
                bq_sz=q_len,
                bq_csz=q_len,
                distribution=jnp.array([len(seq_lens)] * 3, dtype=jnp.int32),
                decode_query_size=q_len,
            )
        else:
            seq_lens = [(192, 328), (1, 129), (7, 300), (130, 515)]
            stage_kwargs = {}
        self._test_ragged_paged_attention(
            seq_lens,
            (32, 8),
            128,
            16,
            jnp.bfloat16,
            kv_dtype,
            1000,
            k_scale=0.5,
            v_scale=0.5,
            kv_layout=kv_layout,
            use_causal_mask=False,
            **stage_kwargs,
        )

    @parameterized.product(
        dtype=[jnp.float32, jnp.bfloat16],
        kv_layout=[
            configs.KVLayout.HEAD_ALONG_SUBLANE,
            configs.KVLayout.SEQ_ALONG_LANE,
        ],
        q_len=[1, 4],
    )
    def test_ragged_paged_attention_nan_kv_stays_in_its_sequence(
        self, dtype, kv_layout, q_len
    ):
        # The kernel carries its running max, sum and output from one sequence
        # to the next. NaN in one sequence's cached KV (e.g. written mid-batch
        # by a corrupted MTP draft, not produced by the kernel itself) must not
        # leak into the sequences after it. Those later sequences fill whole KV
        # blocks: a partly filled block can also read NaN from stale V rows
        # that an earlier sequence left in VMEM, which is a separate issue.
        seq_lens = [
            (q_len, kv_len) for kv_len in (129, 597, 256, 512, 768, 256, 1024, 512)
        ]
        self._test_ragged_paged_attention(
            seq_lens,
            (32, 8),
            128,
            16,
            dtype,
            dtype,
            1000,
            bq_sz=q_len,
            bq_csz=q_len,
            kv_layout=kv_layout,
            distribution=jnp.array([len(seq_lens)] * 3, dtype=jnp.int32),
            decode_query_size=q_len,
            nan_kv_seq_idx=1,
        )

    @parameterized.product(
        kv_dtype=[jnp.bfloat16, jnp.float8_e4m3fn],
        kv_layout=[
            configs.KVLayout.HEAD_ALONG_SUBLANE,
            configs.KVLayout.SEQ_ALONG_LANE,
        ],
        q_len=[1, 4],
        use_causal_mask=[True, False],
    )
    def test_nan_cached_kv_does_not_poison_partial_tiles(
        self, kv_dtype, kv_layout, q_len, use_causal_mask
    ):
        seq_lens = [(q_len, length) for length in (129, 2048, 8, 7, 257, 259, 8, 511)]
        self._test_ragged_paged_attention(
            seq_lens,
            (8, 2),
            128,
            256,
            jnp.bfloat16,
            kv_dtype,
            64,
            bq_sz=q_len,
            bq_csz=q_len,
            bkv_sz=1024,
            kv_layout=kv_layout,
            distribution=jnp.array([len(seq_lens)] * 3, dtype=jnp.int32),
            decode_query_size=q_len,
            nan_kv_seq_idx=1,
            mask_invalid_v=True,
            use_causal_mask=use_causal_mask,
        )

    @parameterized.product(
        kv_dtype=[jnp.bfloat16, jnp.float8_e4m3fn],
        q_len=[1, 4],
        head_dim=[128, 256],
    )
    def test_nan_new_kv_page_does_not_poison_other_sequences(
        self, kv_dtype, q_len, head_dim
    ):
        # Source token 128 shares a DMA page with the first request's new KV,
        # but lies beyond the decode stitch's boundary registers.
        bad_sequence = 128 // q_len
        seq_lens = [(q_len, 4 + q_len)] * (bad_sequence + 3)
        self._test_ragged_paged_attention(
            seq_lens,
            (8, 2),
            head_dim,
            256,
            jnp.bfloat16,
            kv_dtype,
            256,
            bq_sz=q_len,
            bq_csz=q_len,
            bkv_sz=1024,
            distribution=jnp.array([len(seq_lens)] * 3, dtype=jnp.int32),
            decode_query_size=q_len,
            nan_new_seq_idx=bad_sequence,
        )

    @parameterized.product(
        dtype=[jnp.float32, jnp.bfloat16],
    )
    def test_ragged_paged_attention_prefill_only(self, dtype):
        seq_lens = [
            (5, 18),
            (15, 129),
            (120, 597),
            (100, 122),
            (21, 64),
            (32, 322),
            (251, 463),
            (40, 181),
            (64, 1107),
            (99, 123),
            (10, 31),
            (5, 18),
            (3, 1229),
            (120, 229),
            (9, 87),
            (2, 1328),
        ]
        num_heads = (32, 8)
        head_dim = 128
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
        )

    @parameterized.product(
        dtype=[jnp.float32, jnp.bfloat16],
    )
    def test_ragged_paged_attention_mixed(self, dtype):
        seq_lens = [
            (5, 18),
            (1, 129),
            (120, 597),
            (1, 122),
            (1, 64),
            (32, 322),
            (251, 463),
            (1, 181),
            (1, 1107),
            (99, 123),
            (1, 31),
            (5, 18),
            (3, 1229),
            (117, 229),
            (1, 87),
            (1, 1328),
        ]
        num_heads = (32, 8)
        head_dim = 128
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
        )

    @parameterized.product(
        num_seqs=[1, 17],
        num_heads=[(32, 8), (12, 2), (5, 1), (3, 3)],
        head_dim=[80, 240],
        dtype=[jnp.float32, jnp.bfloat16],
    )
    def test_ragged_paged_attention_complex(
        self,
        num_seqs,
        num_heads,
        head_dim,
        dtype,
    ):
        rng = np.random.default_rng(1234)
        q_lens = rng.integers(1, 100, num_seqs)
        kv_lens = q_lens + rng.integers(0, 50, num_seqs)
        seq_lens = list(zip(q_lens.tolist(), kv_lens.tolist()))
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
        )

    @parameterized.product(
        sliding_window=[None, 5, 128],
    )
    def test_ragged_paged_attention_sliding_window(
        self,
        sliding_window: int | None,
    ):
        num_seqs = 5
        num_heads = (4, 4)
        dtype = jnp.float32
        rng = np.random.default_rng(1234)
        q_lens = rng.integers(1, 100, num_seqs)
        kv_lens = q_lens + rng.integers(0, 50, num_seqs)
        seq_lens = list(zip(q_lens.tolist(), kv_lens.tolist()))
        head_dim = 128
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
            sliding_window=sliding_window,
        )

    @parameterized.product(
        soft_cap=[None, 50.0],
    )
    def test_ragged_paged_attention_logit_soft_capping(
        self,
        soft_cap: float | None,
    ):
        num_heads = (16, 2)
        num_seqs = 2
        dtype = jnp.float32
        rng = np.random.default_rng(1234)
        q_lens = rng.integers(1, 100, num_seqs)
        kv_lens = q_lens + rng.integers(0, 50, num_seqs)
        seq_lens = list(zip(q_lens.tolist(), kv_lens.tolist()))
        head_dim = 128
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
            soft_cap=soft_cap,
        )

    def _check_skip_empty_mixed(self, case, return_lse, skip_empty_mixed, fp8_lane):
        """Runs one skip_empty_mixed case (see _SKIP_CASES) against the
        reference: outputs, KV cache and, with the skip, the LSE against the
        call without it. fp8_lane: an fp8 SEQ_ALONG_LANE cache instead of a
        bf16 HEAD_ALONG_SUBLANE one."""
        if not jtu.is_device_tpu_at_least(version=4):
            self.skipTest("Expect TPUv4+")
        rng = np.random.default_rng(1234)
        dtype = jnp.bfloat16
        kv_dtype = jnp.float8_e4m3fn if fp8_lane else dtype
        num_q_heads, num_kv_heads = 8, 1
        head_dim = 128
        page_size = 128
        num_pages = 32
        max_num_seq = 8
        pages_per_seq = 4
        seqs, dist = _SKIP_CASES[case]
        tokens = sum(q for q, _ in seqs)
        assert tokens == (16 if case in _SKIP_COND_CASES else 4)

        def rand(shape, dt=dtype):
            return jnp.array(rng.random(shape, dtype=np.float32), dtype=dt)

        q = rand((tokens, num_q_heads, head_dim))
        k = rand((tokens, num_kv_heads, head_dim), kv_dtype)
        v = rand((tokens, num_kv_heads, head_dim), kv_dtype)
        kv_packing = utils.get_dtype_packing(kv_dtype)
        num_kv_heads_x2 = utils.align_to(num_kv_heads * 2, kv_packing)
        kv_cache = rand(
            (num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim),
            kv_dtype,
        )
        kv_lens = np.zeros(max_num_seq, np.int32)
        kv_lens[: len(seqs)] = [kv for _, kv in seqs]
        cu_q_lens = np.full(max_num_seq + 1, tokens, np.int32)
        cu_q_lens[: len(seqs) + 1] = np.cumsum([0] + [q_len for q_len, _ in seqs])
        args = (
            q,
            k,
            v,
            kv_cache,
            jnp.asarray(kv_lens),
            jnp.arange(max_num_seq * pages_per_seq, dtype=jnp.int32),
            jnp.asarray(cu_q_lens),
            jnp.array(dist, dtype=jnp.int32),
        )
        expected, expected_kvc = ref_ragged_paged_attention(
            *jax.tree.map(lambda x: x.copy(), args)
        )
        kv_layout = configs.KVLayout.HEAD_ALONG_SUBLANE

        def to_layout(cache):
            if not fp8_lane:
                return cache
            # [pages, page, heads x2 // packing, packing, head_dim] ->
            # [pages, real K/V heads, head_dim // packing, packing, page].
            return cache.reshape(
                num_pages,
                page_size,
                num_kv_heads_x2,
                head_dim // kv_packing,
                kv_packing,
            ).transpose(0, 2, 3, 4, 1)[:, : num_kv_heads * 2]

        if fp8_lane:
            kv_layout = configs.KVLayout.SEQ_ALONG_LANE
            args = args[:3] + (to_layout(kv_cache),) + args[4:]

        def run(skip):
            return wrapper.ragged_paged_attention(
                *jax.tree.map(lambda x: x.copy(), args),
                kv_layout=kv_layout,
                decode_query_size=4,
                skip_empty_mixed=skip,
                return_lse=return_lse,
            )

        result = run(skip_empty_mixed)
        actual, actual_kvc = result[0], result[1]
        self.assertAllClose(actual, expected, atol=0.2, rtol=0.2)
        cache_ok = actual_kvc == to_layout(expected_kvc)
        if fp8_lane:
            # SEQ_ALONG_LANE writes back whole 128-token columns, with the
            # lanes past a sequence's last token zeroed (stitch_utils.py),
            # where the reference leaves the old values: those slots of each
            # sequence's last page may hold either.
            tail = np.zeros((num_pages, 1, 1, 1, page_size), bool)
            for s, (_, kv_len) in enumerate(seqs):
                if kv_len % page_size:
                    page = s * pages_per_seq + kv_len // page_size
                    tail[page, ..., kv_len % page_size :] = True
            cache_ok |= jnp.logical_and(tail, actual_kvc == 0)
        self.assertTrue(jnp.all(cache_ok).item())
        if return_lse and skip_empty_mixed:
            lse = np.asarray(result[2], np.float32)
            lse_without_skip = np.asarray(run(False)[2], np.float32)
            if case in _SKIP_DECODE_FOR_MIXED:
                np.testing.assert_allclose(lse, lse_without_skip, rtol=2e-2, atol=2e-2)
            else:
                np.testing.assert_array_equal(lse, lse_without_skip)

    @parameterized.product(
        case=list(_SKIP_CASES),
        return_lse=[False, True],
        skip_empty_mixed=[False, True],
    )
    def test_ragged_paged_attention_skip_empty_mixed_cond(
        self, case, return_lse, skip_empty_mixed
    ):
        """With and without skip_empty_mixed, each case's outputs and cache
        match the reference, and with the skip the LSE matches the call
        without it (bit for bit where both run the same kernels)."""
        self._check_skip_empty_mixed(case, return_lse, skip_empty_mixed, False)

    @parameterized.product(
        case=["mixed_runs", "mixed_empty", "decode_alone"],
        return_lse=[False, True],
        skip_empty_mixed=[False, True],
    )
    def test_ragged_paged_attention_skip_empty_mixed_fp8_seq_along_lane(
        self, case, return_lse, skip_empty_mixed
    ):
        """The same on an fp8 SEQ_ALONG_LANE cache, the served one."""
        self._check_skip_empty_mixed(case, return_lse, skip_empty_mixed, True)

    @parameterized.product(tuned_tiles=[False, True])
    def test_ragged_paged_attention_tuned_tiles(self, tuned_tiles):
        """The wrapper's own tiles, with and without the tuned rules, at a
        layer shape the rules were tuned for (32 q / 2 KV heads of 256, fp8
        KV, SEQ_ALONG_LANE pages of 128): three 4-token decodes over contexts
        up to 4,100 tokens and a 300-token chunk. On TPU7x the two cases
        differ in their q sub-chunks only (decode bq_c 2 and 4, prefill 64
        and 128; checked on CPU by test_tile_rules.py). The
        4096-token decode KV block, the prefill bq clamp and 4 decode lanes
        run in test_ragged_paged_attention_tuned_tiles_at_a_tp8_decode_shape."""
        self._test_ragged_paged_attention(
            [(4, 3000), (4, 700), (4, 4100), (300, 2000)],
            (32, 2),
            256,
            128,
            jnp.bfloat16,
            jnp.float8_e4m3fn,
            100,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            decode_query_size=4,
            distribution=jnp.array([3, 3, 4], dtype=jnp.int32),
            tuned_tiles=tuned_tiles,
        )

    @parameterized.parameters(
        dict(
            tuned_tiles=False,
            decode_batch_size=None,
            tiles=("-b8-q4-k3328", "-b2-q1024-k1024"),
        ),
        dict(
            tuned_tiles=True,
            decode_batch_size=None,
            tiles=("-b8-q4-k4096", "-b2-q512-k1024"),
        ),
        dict(
            tuned_tiles=True,
            decode_batch_size=4,
            tiles=("-b4-q4-k4096", "-b2-q512-k1024"),
        ),
    )
    def test_ragged_paged_attention_tuned_tiles_at_a_tp8_decode_shape(
        self, tuned_tiles, decode_batch_size, tiles
    ):
        """The wrapper's own tiles at one TP8 decode device's layer shape (4 q
        / 1 KV head of 256, fp8 KV, SEQ_ALONG_LANE pages of 128, MTP K=3):
        five 4-token decodes over contexts up to 5,000 tokens and a 300-token
        chunk. On TPU7x (checked on CPU by test_tile_rules.py) the
        default case runs decode tiles (4, 4, 3328, 8) and prefill tiles
        (1024, 64, 1024, 2); the tuned case reaches the 4096-token decode KV
        block of the 85% VMEM cap and clamps the prefill bq to the 512-token
        bucket, (4, 4, 4096, 8) and (512, 128, 1024, 2); with 4 decode lanes
        the decode tiles are (4, 4, 4096, 4). On TPU7x each case also checks
        that the traced kernels carry those tiles. Other chips get other tiles
        from the same rules (their compute thresholds and VMEM differ), so
        there it checks only the decode lane count; the numerical comparison
        runs on every chip."""
        # Read the chip only on a TPU: elsewhere the helper skips the test.
        on_tpu7x = (
            jtu.is_device_tpu_at_least(version=4)
            and pltpu.get_tpu_info().chip_version == pltpu.ChipVersion.TPU_7X
        )
        self._test_ragged_paged_attention(
            [(4, 5000), (4, 1000), (4, 4300), (4, 600), (4, 2000), (300, 3100)],
            (4, 1),
            256,
            128,
            jnp.bfloat16,
            jnp.float8_e4m3fn,
            150,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            decode_query_size=4,
            distribution=jnp.array([5, 5, 6], dtype=jnp.int32),
            tuned_tiles=tuned_tiles,
            decode_batch_size=decode_batch_size,
            expect_kernel_tiles=tiles if on_tpu7x else (),
            # The wrapper's default is 8 decode lanes.
            expect_decode_lanes=decode_batch_size or 8,
        )

    @parameterized.product(kv_dtype=[jnp.bfloat16, jnp.float8_e4m3fn])
    def test_ragged_paged_attention_mixed_bq_128_bkv_1024(self, kv_dtype):
        """MIXED tiles of bq 128 and bkv 1024 at 32 q / 2 KV heads of 256 on a
        SEQ_ALONG_LANE cache. A MIXED KV block brings up to bkv_sz new tokens
        whatever bq_sz is; the first three sequences bring more than the two
        128-lane columns from their cache's end hold (in a block whose cache
        does not end on a column, or behind an unaligned new-token start), so
        their outputs and cache need the prefill stitch. The last sequence's
        new tokens fit in those two columns."""
        self._test_ragged_paged_attention(
            [(600, 643), (300, 1324), (1000, 1000), (130, 2000)],
            (32, 2),
            256,
            128,
            jnp.bfloat16,
            kv_dtype,
            64,
            bq_sz=128,
            bkv_sz=1024,
            bq_csz=16,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            expect_kernel_tiles=("-b1-q128-k1024",),
        )

    @parameterized.product(
        kv_layout=[
            configs.KVLayout.HEAD_ALONG_SUBLANE,
            configs.KVLayout.SEQ_ALONG_LANE,
        ]
    )
    def test_ragged_paged_attention_q_tail_rungs_with_two_lanes(self, kv_layout):
        """MIXED q blocks of 512 rows (q-tail rungs 128, 256 and 512) over
        256-token KV blocks, two lanes per step (`TWO_LANE_RUNG_SEQ_LENS`).
        One step pairs the 512-row block's last KV block with the 50-row
        block's first, so the short lane runs the upper rungs; the next step
        holds the short block's other two KV blocks and skips them; the
        400-row block then starts on the upper rows' carry
        (test_q_tail_rungs.py checks this schedule on CPU)."""
        self._test_ragged_paged_attention(
            list(TWO_LANE_RUNG_SEQ_LENS),
            (8, 2),
            128,
            128,
            jnp.bfloat16,
            jnp.bfloat16,
            32,
            bq_sz=512,
            bkv_sz=256,
            bq_csz=128,
            kv_layout=kv_layout,
            batch_size=2,
            expect_kernel_tiles=("-b2-q512-k256",),
        )

    @parameterized.product(
        kv_layout=[
            configs.KVLayout.HEAD_ALONG_SUBLANE,
            configs.KVLayout.SEQ_ALONG_LANE,
        ],
        dtype=[jnp.float32, jnp.bfloat16],
        test_case=["decode", "partial_query_block"],
    )
    def test_ragged_paged_attention_unattended_nan_in_v(
        self,
        kv_layout: configs.KVLayout,
        dtype: Any,
        test_case: str,
    ):
        """NaNs in unattended KV page tails and unused batch slots must not
        poison the attention output via 0.0 * NaN = NaN: V is masked on load
        (SEQ_ALONG_LANE) or the kernel zeroes its KV buffers per call
        (HEAD_ALONG_SUBLANE). Covers pure decode (every sequence in the DECODE
        range, so the DECODE kernel runs, with bq_sz 1 as single-token decode
        uses it, which takes the stitch's one-token path) and a partial query
        block (q_len < bq_sz, MIXED).
        """
        num_heads = (16, 2)
        head_dim = 128
        page_size = 128 if kv_layout == configs.KVLayout.SEQ_ALONG_LANE else 16
        num_pages = 100

        seq_lens = (
            [(1, 10), (1, 25), (1, 80)]
            if test_case == "decode"
            else [(37, 50)]  # Partial query block where q_len < bq_sz (e.g. 37 < 64)
        )

        distribution = None
        blocks = {}
        if test_case == "decode":
            distribution = jnp.array([len(seq_lens)] * 3, dtype=jnp.int32)
            blocks = dict(bq_sz=1, bq_csz=1)

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
            kv_layout=kv_layout,
            bkv_sz=128,
            distribution=distribution,
            **blocks,
        )

    @parameterized.product(
        kv_layout=[
            configs.KVLayout.HEAD_ALONG_SUBLANE,
            configs.KVLayout.SEQ_ALONG_LANE,
        ],
    )
    def test_ragged_paged_attention_1m_context(self, kv_layout):
        kv_len = 1024 * 1024
        num_seqs = 2
        seq_lens = [(1, kv_len)] * num_seqs
        num_heads = (8, 2)
        head_dim = 256
        page_size = 256
        dtype = jnp.bfloat16
        num_pages = cdiv(kv_len, page_size) * num_seqs + 8
        bq_sz = 1
        bq_csz = 1
        bkv_sz = 2048

        self._test_ragged_paged_attention(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
            bq_sz=bq_sz,
            bkv_sz=bkv_sz,
            bq_csz=bq_csz,
            max_num_seq=192,
            kv_layout=kv_layout,
            distribution=jnp.array([num_seqs] * 3, dtype=jnp.int32),
        )

    @parameterized.product(sliding_window=[None, 1024])
    def test_page_size_larger_than_mxu_auto_block_sizes(self, sliding_window):
        if not jtu.is_device_tpu_at_least(version=5):
            self.skipTest("Expect TPUv5+")
        rng = np.random.default_rng(5)
        page_size, dtype = 512, jnp.bfloat16
        num_kv_heads, num_q_heads, head_dim = 2, 4, 128
        kv_lens = (1500, 700, 2100)
        num_seqs = len(kv_lens)
        pages_per_seq = cdiv(max(kv_lens), page_size) + 1
        total_pages = num_seqs * pages_per_seq
        page_table = jnp.asarray(rng.permutation(total_pages), dtype=jnp.int32)
        cache_shape = wrapper.get_kv_cache_shape(
            total_pages,
            page_size,
            num_kv_heads,
            head_dim,
            dtype,
            kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        )
        ks = [
            np.asarray(
                jnp.asarray(
                    rng.standard_normal((n, num_kv_heads, head_dim)) * 0.5, dtype
                ).astype(jnp.float32)
            )
            for n in kv_lens
        ]
        vs = [
            np.asarray(
                jnp.asarray(
                    rng.standard_normal((n, num_kv_heads, head_dim)) * 0.5, dtype
                ).astype(jnp.float32)
            )
            for n in kv_lens
        ]
        q = np.asarray(
            jnp.asarray(
                rng.standard_normal((num_seqs, num_q_heads, head_dim)) * 0.5, dtype
            ).astype(jnp.float32)
        )
        sm_scale = head_dim**-0.5
        common: dict[str, Any] = dict(
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        )
        kv_lens_arr = jnp.asarray(kv_lens, jnp.int32)
        _, cache = wrapper.ragged_paged_attention(
            jnp.zeros((sum(kv_lens), num_q_heads, head_dim), dtype),
            jnp.asarray(np.concatenate(ks), dtype),
            jnp.asarray(np.concatenate(vs), dtype),
            jnp.zeros(cache_shape, dtype),
            kv_lens_arr,
            page_table,
            jnp.asarray(np.cumsum((0, *kv_lens)), jnp.int32),
            jnp.array([0, 0, num_seqs], jnp.int32),
            **common,
        )
        out, _ = wrapper.ragged_paged_attention(
            jnp.asarray(q, dtype),
            jnp.asarray(np.stack([k[-1] for k in ks]), dtype),
            jnp.asarray(np.stack([v[-1] for v in vs]), dtype),
            cache,
            kv_lens_arr,
            page_table,
            jnp.arange(num_seqs + 1, dtype=jnp.int32),
            jnp.array([num_seqs, num_seqs, num_seqs], jnp.int32),
            **common,
        )
        group = num_q_heads // num_kv_heads
        ref = np.empty_like(q)
        for s, kv_len in enumerate(kv_lens):
            lo = 0 if sliding_window is None else max(0, kv_len - sliding_window)
            k_rep = np.repeat(ks[s][lo:], group, axis=1)
            v_rep = np.repeat(vs[s][lo:], group, axis=1)
            scores = np.einsum("hd,thd->ht", q[s], k_rep) * sm_scale
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            ref[s] = np.einsum("ht,thd->hd", probs, v_rep)
        out_f32 = np.asarray(out, np.float32)
        self.assertTrue(np.isfinite(out_f32).all())
        np.testing.assert_allclose(out_f32, ref, atol=3e-2, rtol=2e-2)


if __name__ == "__main__":
    absltest.main(testLoader=jtu.JaxTestLoader())
