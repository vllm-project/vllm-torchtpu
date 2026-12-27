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
"""A pipeline producer's head-major DSpark draft KV, shipped by
`lower_head_major_dcp_spans`, lands byte for byte where a TP 8 / DCP 8
decode's own `cp_draft_attention.write_kv` puts the same K/V (CPU,
interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_head_major_dcp_spans,
)
from vllm_torchtpu.layers.adapter import cp_draft_attention as cpd
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    draft_kv_head_major as hm,
)

PAGE = 128
DCP = 8
HEAD_DIM = 128


def _page_shape(heads, dtype):
    packing = 4 // jnp.dtype(dtype).itemsize
    return (PAGE, max(1, 2 * heads // packing), packing, HEAD_DIM)


def _chunks(num_tokens, splits):
    """Prefill chunks of one request: (seq_lens, cu_q_lens, token slice)."""
    bounds = [0, *splits, num_tokens]
    for lo, hi in zip(bounds, bounds[1:]):
        yield (
            jnp.array([hi, 0], jnp.int32),
            jnp.array([0, hi - lo, hi - lo], jnp.int32),
            slice(lo, hi),
        )


def _bytes(x):
    return np.asarray(jax.device_get(x)).view(np.uint8)


@pytest.mark.parametrize(
    ("heads", "dtype"),
    [
        (4, jnp.float8_e4m3fn),
        (4, jnp.bfloat16),
        (8, jnp.float8_e4m3fn),
        (2, jnp.bfloat16),
    ],
)
def test_head_major_pages_ship_to_decode_layout(heads, dtype):
    head_ranks = DCP // heads
    num_tokens = 2 * DCP * PAGE - 50  # 16 source pages: two logical blocks
    splits = [999]  # an odd chunk edge (pair halves under fp8)
    num_pages = -(-num_tokens // PAGE)
    key = jax.random.normal(jax.random.key(0), (num_tokens, heads, HEAD_DIM)) * 2
    value = jax.random.normal(jax.random.key(1), (num_tokens, heads, HEAD_DIM))
    shape = _page_shape(heads, dtype)

    # Producer (TP 1): all heads, one 128-token page per block, pages shuffled.
    src_pages = 24
    src_ids = np.random.default_rng(0).permutation(src_pages)[:num_pages]
    src_table = jnp.zeros((2, 32), jnp.int32).at[0, :num_pages].set(src_ids)
    src = jnp.zeros((src_pages, *shape), dtype)
    for seq_lens, cu, sl in _chunks(num_tokens, splits):
        pad = 8 - (sl.stop - sl.start) % 8
        k = jnp.pad(key[sl], ((0, pad), (0, 0), (0, 0))).astype(jnp.bfloat16)
        v = jnp.pad(value[sl], ((0, pad), (0, 0), (0, 0))).astype(jnp.bfloat16)
        src = hm.write_head_major(src, k, v, seq_lens, src_table, cu, interpret=True)
    # Readable back head-major.
    rows = hm.read_head_major(src, heads)
    page0 = rows[int(src_ids[0])]
    np.testing.assert_array_equal(
        _bytes(page0[1, 5, :2]),
        _bytes(jnp.stack([key[5, 1], value[5, 1]]).astype(jnp.bfloat16).astype(dtype)),
    )

    # Decode (TP 8 / DCP 8): rank r holds head r // head_ranks.
    dst_pages = 6
    logical = -(-num_pages // DCP)
    dst_ids = [4, 1]
    dst_table = jnp.zeros((2, 8), jnp.int32).at[0, :logical].set(jnp.array(dst_ids))
    expect = []
    for rank in range(DCP):
        head = rank // head_ranks
        cache = jnp.zeros((dst_pages, *shape), dtype)
        for seq_lens, cu, sl in _chunks(num_tokens, splits):
            pad = 8 - (sl.stop - sl.start) % 8
            k = jnp.pad(key[sl, head : head + 1], ((0, pad), (0, 0), (0, 0)))
            v = jnp.pad(value[sl, head : head + 1], ((0, pad), (0, 0), (0, 0)))
            cache = cpd.write_kv(
                cache,
                k.astype(jnp.bfloat16),
                v.astype(jnp.bfloat16),
                seq_lens,
                dst_table,
                cu,
                dcp=DCP,
                head_ranks=head_ranks,
                rank=jnp.int32(rank),
                interpret=True,
            )
        expect.append(_bytes(cache))

    # Ship the producer pages by the spans.
    page_bytes = int(np.prod(shape)) * jnp.dtype(dtype).itemsize
    reg = lower_head_major_dcp_spans(
        tag="mm3.draft.l60",
        num_tokens=num_tokens,
        page_tokens=PAGE,
        live_bytes_per_block=page_bytes,
        num_heads=heads,
        block_ids=list(src_ids),
        dst_dcp_size=DCP,
        dst_head_ranks=head_ranks,
    )
    src_bytes = _bytes(src).reshape(src_pages, page_bytes)
    got = [np.zeros_like(e).reshape(dst_pages, page_bytes) for e in expect]
    for span in reg.spans:
        page = reg.block_ids[span.src_block_ordinal]
        data = src_bytes[
            page, span.src_offset_bytes : span.src_offset_bytes + span.size_bytes
        ]
        dst_page, off = divmod(span.dst_offset_bytes, page_bytes)
        assert off + span.size_bytes <= page_bytes  # never straddles a page
        got[span.dst_unit_ordinal][dst_ids[dst_page], off : off + span.size_bytes] = (
            data
        )
    for rank in range(DCP):
        assert expect[rank].any()
        np.testing.assert_array_equal(
            got[rank].reshape(-1), expect[rank].reshape(-1), err_msg=f"rank {rank}"
        )


def test_head_major_write_op_constructs():
    """The torch op builds on CPU (no TPU run)."""
    pytest.importorskip("torch_tpu")
    from vllm_torchtpu.models.minimax_m3.experimental.ops import draft_kv

    assert draft_kv.get_head_major_write_op(None, None) is not None
    assert draft_kv.get_head_major_write_op(0.5, 0.25) is not None


def test_write_context_kv_reads_the_prepared_op_under_dynamo(monkeypatch):
    """Dynamo ignores the `functools.cache` around `get_head_major_write_op`
    and traces its body, so building the op there fails to trace (PP8 smoke,
    `dflash.precompile` on the last stage). `write_context_kv` must read the
    op `prepare` left on the layer and trace with fullgraph."""
    from types import SimpleNamespace

    import torch

    pytest.importorskip("torch_tpu")
    from vllm_torchtpu.models.minimax_m3.experimental.ops import draft_kv

    impl = SimpleNamespace(kv_cache_quantized_dtype=None, num_kv_heads=2, head_size=4)
    layer = SimpleNamespace(impl=impl, kv_cache=torch.zeros(3))
    draft_kv.prepare(layer)
    assert getattr(layer, draft_kv._OP_ATTR) is draft_kv.get_head_major_write_op(
        None, None
    )

    def fake_op(kv_cache, key, value, *rest):
        return kv_cache + key.sum() + value.sum()

    setattr(layer, draft_kv._OP_ATTR, fake_op)

    def boom(*args):
        raise AssertionError("built inside the compiled forward")

    monkeypatch.setattr(draft_kv, "get_head_major_write_op", boom)
    meta = SimpleNamespace(seq_lens=None, block_tables=None, query_start_loc=None)

    @torch.compile(backend="eager", fullgraph=True)
    def step(k, v):
        draft_kv.write_context_kv(layer, k, v, meta)
        return layer.kv_cache

    out = step(torch.ones(5, 8), torch.ones(5, 8))
    assert torch.equal(out, torch.full((3,), 80.0))


def test_write_context_kv_without_prepare_raises():
    from types import SimpleNamespace

    import torch

    from vllm_torchtpu.models.minimax_m3.experimental.ops import draft_kv

    impl = SimpleNamespace(kv_cache_quantized_dtype=None, num_kv_heads=2, head_size=4)
    layer = SimpleNamespace(impl=impl, kv_cache=torch.zeros(3))
    meta = SimpleNamespace(seq_lens=None, block_tables=None, query_start_loc=None)
    with pytest.raises(RuntimeError, match="not prepared"):
        draft_kv.write_context_kv(layer, torch.ones(5, 8), torch.ones(5, 8), meta)
