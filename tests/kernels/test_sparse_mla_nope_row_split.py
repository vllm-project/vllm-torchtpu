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
"""The NoPE sparse MLA row split equals the head split, row by row and head
by head.

`sparse_mla_nope_row_split_attention` runs inside a `shard_map` over the TP
group: each rank holds its own heads of every row, exchanges rows for heads,
attends its row block with every head and exchanges back. On CPU (8 host
devices) the attention is a stand-in that depends on each row's query, top-k
row and request, so a misrouted row, head or request shows; on 8 TPU devices
the real gather and attention kernels run and the outputs are compared
bitwise.
"""

import json
import os
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest

N = 8
HEADS = 8  # per rank
LATENT = 512
TOPK = 2176
PAGE_SIZE = 1024
MAX_SEQS = 256
PAGES_PER_SEQ = 8
TOKENS = (16, 32, 64, 256)


def test_row_split_covers_the_decode_buckets():
    from vllm_torchtpu.layers.core.attention_interface import (
        sparse_mla_nope_row_split_applies as applies,
    )

    assert not applies(16, N)  # too few rows per rank
    assert applies(32, N) and applies(64, N) and applies(256, N)
    assert not applies(512, N)  # prefill-sized steps keep the head split
    assert not applies(40, 16)  # rows must split evenly
    assert not applies(64, 1)


def _inputs(tokens: int, seed: int = 0):
    rng = np.random.default_rng(seed + tokens)
    q = rng.standard_normal((N, tokens, HEADS, LATENT)).astype(np.float32)
    topk = rng.integers(0, 4096, size=(tokens, TOPK)).astype(np.int32)
    # Two rows per request (one request spans a row-block edge), padded tail.
    live = tokens - 3
    qsl = np.minimum(np.arange(MAX_SEQS + 1) * 2, live).astype(np.int32)
    return q, topk, qsl


def _stand_in(
    q, kv_cache_nope, topk_indices, block_tables, query_start_loc, request_distribution,
    **kw,
):  # fmt: skip
    """Row t's output: its query x (its request + 1) + its first top-k index."""
    del kv_cache_nope, block_tables, request_distribution, kw
    import jax.numpy as jnp

    rows = jnp.arange(q.shape[0], dtype=jnp.int32)[:, None]
    request = jnp.sum(rows >= query_start_loc[None, 1:], axis=1)
    return q * (request + 1)[:, None, None] + topk_indices[:, :1, None]


def _run_cpu(tokens: int) -> bool:
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.layers.core import attention_interface as ai

    q, topk, qsl = _inputs(tokens)
    mesh = Mesh(np.asarray(jax.devices("cpu")[:N]), ("rows",))
    dist = np.asarray([tokens, tokens, tokens], np.int32)

    def body(ql, row_index):
        out, _ = ai.sparse_mla_nope_row_split_attention(
            ql[0],
            jnp.zeros((tokens, LATENT), jnp.float32),
            jnp.zeros((1,), jnp.uint32),
            jnp.asarray(topk),
            jnp.zeros((MAX_SEQS,), jnp.int32),
            jnp.zeros((MAX_SEQS * PAGES_PER_SEQ,), jnp.int32),
            jnp.asarray(qsl),
            jnp.asarray(dist),
            row_index,
            row_axis="rows",
            row_shards=N,
            nope_spec=None,
        )
        return out[None]

    with (
        mock.patch.object(ai, "_check_sparse_mla_nope_inputs", lambda *a: None),
        mock.patch.object(ai, "update_sparse_mla_nope_cache", lambda c, *a, **k: c),
        mock.patch.object(ai, "_sparse_mla_nope_attend", _stand_in),
    ):
        got = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("rows"), P("rows")),
            out_specs=P("rows"),
            check_vma=False,
        )(jnp.asarray(q), jnp.arange(N, dtype=jnp.int32))
        want = [
            _stand_in(jnp.asarray(q[r]), None, jnp.asarray(topk), None, qsl, dist)
            for r in range(N)
        ]
    return all(np.array_equal(np.asarray(g), np.asarray(w)) for g, w in zip(got, want))


def _worker():
    import jax

    assert len(jax.devices("cpu")) >= N
    print("RESULT " + json.dumps({str(t): _run_cpu(t) for t in TOKENS}))


@pytest.fixture(scope="module")
def on_cpu_devices():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N}",
    )
    proc = subprocess.run(
        [sys.executable, __file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=540,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("tokens", TOKENS)
def test_row_split_routes_rows_heads_and_requests(on_cpu_devices, tokens):
    assert on_cpu_devices[str(tokens)]


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize(
    "tokens, live, rows_per_request", [(32, 32, 1), (32, 17, 2), (256, 256, 1)]
)
def test_row_split_is_bitwise_the_head_split_on_tpu(tokens, live, rows_per_request):
    import jax
    import jax.numpy as jnp
    import ml_dtypes
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.mla.kv_cache_utils import (
        KVCacheLayout,
        KVCacheType,
        SparseMLAKVCacheSpec,
    )
    from vllm_torchtpu.layers.core import attention_interface as ai

    if jax.default_backend() != "tpu" or len(jax.devices()) < N:
        pytest.skip("needs 8 TPU devices")
    rng = np.random.default_rng(tokens)
    # Requests read from 64 shared pages; each writes its new row to a page
    # of its own.
    shared_pages = 64
    pages = shared_pages + tokens
    spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE, KVCacheLayout.SPARSECORE, pages, PAGE_SIZE, LATENT
    )
    lat = rng.standard_normal((pages * PAGE_SIZE // 64, LATENT), dtype=np.float32)
    lat = np.tile(lat.astype(ml_dtypes.float8_e4m3fn).view(np.uint8), (64, 1))
    cache = lat.view(np.uint32).reshape(pages, PAGE_SIZE, 128)
    q = (rng.standard_normal((N, tokens, HEADS, LATENT)) * 0.5).astype(
        ml_dtypes.bfloat16
    )
    kv_new = rng.standard_normal((tokens, LATENT)).astype(ml_dtypes.float8_e4m3fn)
    # One decode row per request, contexts of 3-7 pages, 512 pools + a tail.
    block_tables = np.zeros((MAX_SEQS, PAGES_PER_SEQ), np.int32)
    seq_lens = np.zeros((MAX_SEQS,), np.int32)
    topk = np.full((tokens, TOPK), -1, np.int32)
    for t in range(tokens):
        ctx = int(rng.integers(3 * PAGE_SIZE, 7 * PAGE_SIZE))
        block_tables[t] = rng.choice(shared_pages, PAGES_PER_SEQ, replace=False)
        block_tables[t, (ctx - 1) // PAGE_SIZE] = shared_pages + t
        seq_lens[t] = ctx
        pools = np.sort(rng.choice(ctx // 4, 512, replace=False))
        row = np.concatenate(
            [(pools[:, None] * 4 + np.arange(4)).ravel(), np.arange(ctx // 4 * 4, ctx)]
        )
        topk[t, : row.size] = row
    # A partial bucket leaves the last ranks' blocks as padding; two rows per
    # request put requests across block edges.
    qsl = np.minimum(np.arange(MAX_SEQS + 1) * rows_per_request, live)
    qsl = qsl.astype(np.int32)
    num_seqs = -(-live // rows_per_request)
    dist = np.asarray([num_seqs, num_seqs, num_seqs], np.int32)
    mesh = Mesh(np.asarray(jax.devices()[:N]), ("rows",))
    shared = (
        jnp.asarray(kv_new),
        jnp.asarray(topk),
        jnp.asarray(seq_lens),
        jnp.asarray(block_tables.reshape(-1)),
        jnp.asarray(qsl),
        jnp.asarray(dist),
    )

    def run(split: bool):
        def body(ql, kv_cache, row_index):
            kv, tk, sl, bt, ql_, ds = shared
            kwargs = dict(nope_spec=spec, sm_scale=LATENT**-0.5)
            if split:
                out, _ = ai.sparse_mla_nope_row_split_attention(
                    ql[0], kv, kv_cache[0], tk, sl, bt, ql_, ds, row_index,
                    row_axis="rows", row_shards=N, **kwargs,
                )  # fmt: skip
            else:
                written = ai.update_sparse_mla_nope_cache(
                    kv_cache[0], kv, sl, bt, ql_, nope_spec=spec
                )
                out = ai._sparse_mla_nope_attend(
                    ql[0], written, tk, bt, ql_, ds, k_scale=None,
                    sparsecore_gather_ring=True, **kwargs,
                )  # fmt: skip
            return out[None]

        caches = jnp.asarray(np.broadcast_to(cache, (N, *cache.shape)))
        return np.asarray(
            jax.jit(
                jax.shard_map(
                    body,
                    mesh=mesh,
                    in_specs=(P("rows"), P("rows"), P("rows")),
                    out_specs=P("rows"),
                    check_vma=False,
                )
            )(jnp.asarray(q), caches, jnp.arange(N, dtype=jnp.int32))
        )

    split, heads = run(True), run(False)
    # Rows past the live ones are padding either way: each split leaves the
    # ones its attention grid does not reach holding the query, and the head
    # split's 16-row batches reach a different set of them.
    split, heads = split[:, :live], heads[:, :live]
    assert np.isfinite(heads.astype(np.float32)).all()
    np.testing.assert_array_equal(split.view(np.uint16), heads.view(np.uint16))


if __name__ == "__main__":
    from jax.experimental.pallas import tpu as pltpu

    # The row exchange is a Pallas remote-copy kernel: interpret it on CPU.
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        _worker()
