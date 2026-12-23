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
"""cp_draft_attention.attend_merge_block (TPU_DRAFT_ATTEND_MERGE) against the ops
it fuses, bitwise, on 8 TPU TensorCores: the head pair's all-gather (made on the
host), attend_cached(raw=True) and pair_lse_merge.exchange_block, with and
without the kernel's own gather. The attention body reads its cache through a
bitcast the CPU interpreter does not model, so this runs compiled."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import pair_lse_merge as plm  # noqa: E402
from vllm_torchtpu.layers.adapter import cp_draft_attention as cda  # noqa: E402

D, HEADS, Q_BLOCK, PAGE, DCP, HEAD_RANKS = 128, 16, 7, 128, 2, 2
SERVED_OPT = frozenset({"pagemask", "pf3"})


def _mesh():
    devices = [d for d in jax.devices() if d.platform == "tpu"]
    if len(devices) < 8:
        pytest.skip("needs 8 TPU TensorCores")
    return Mesh(np.array(devices[:8]), ("x",))


def _case(ctx, rows, seed):
    """Per device: a random fp8 cache (no NaN codes), block tables, uniform
    7-token blocks, this rank's query heads, the block's K/V and the pair
    metadata (peer, head-group rank) of pairs (0, 1), (2, 3), ..."""
    reqs = len(ctx)
    rng = np.random.default_rng(seed)
    seq_lens = np.asarray(ctx, np.int32) + Q_BLOCK
    logical = -(-int(seq_lens.max()) // (PAGE * DCP)) + 2
    num_pages = reqs * logical + 3
    bits = rng.integers(0, 256, size=(8, num_pages, PAGE, 1, 4, D), dtype=np.uint8)
    bits = np.where((bits & 0x7F) == 0x7F, 0x3C, bits)
    cache = jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.float8_e4m3fn)
    tables = np.stack(
        [rng.permutation(num_pages)[: reqs * logical] for _ in range(8)]
    ).astype(np.int32)
    meta = np.array([(a ^ 1, a % 2) for a in range(8)], np.int32)

    def bf(*shape, scale=1.0):
        return jnp.asarray(rng.standard_normal((8, *shape)) * scale, jnp.bfloat16)

    q = bf(rows, HEADS // 2, D, scale=0.5)
    # The head pair's all-gather (forward_with_dcp): heads of head-group rank r
    # at [r * H, (r + 1) * H).
    q_all = jnp.stack(
        [jnp.concatenate([q[a & ~1], q[a | 1]], axis=1) for a in range(8)]
    )
    per_device = dict(
        q=q,
        q_all=q_all,
        cache=cache,
        seq_lens=jnp.asarray(np.broadcast_to(seq_lens, (8, reqs))),
        tables=jnp.asarray(tables),
        cu_q=jnp.asarray(
            np.broadcast_to(
                np.arange(reqs + 1, dtype=np.int32) * Q_BLOCK, (8, reqs + 1)
            )
        ),
        rank=jnp.asarray(np.arange(8, dtype=np.int32) % 2).reshape(8, 1),
        meta=jnp.asarray(meta),
        key=bf(rows, 1, D),
        value=bf(rows, 1, D),
    )
    return per_device


def _run(body, case, mesh):
    names = list(case)
    f = jax.jit(
        jax.shard_map(
            lambda *a: body(**dict(zip(names, a, strict=True))),
            mesh=mesh,
            in_specs=(P("x"),) * len(names),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    flat = [a.reshape(8 * a.shape[1], *a.shape[2:]) for a in case.values()]
    out = f(*flat)
    return np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint16))


def _bodies(window, k_scale, v_scale):
    kw = dict(
        max_query_len=Q_BLOCK,
        dcp=DCP,
        head_ranks=HEAD_RANKS,
        sliding_window=window,
        sm_scale=D**-0.5,
    )
    cache_dtype = jnp.float8_e4m3fn

    def served(q, q_all, cache, seq_lens, tables, cu_q, rank, meta, key, value):
        out, lse = cda.attend_cached(
            q_all,
            cache,
            seq_lens,
            tables,
            cu_q,
            rank=rank[0],
            k_scale=k_scale,
            v_scale=v_scale,
            uniform_blocks=True,
            raw=True,
            opt=SERVED_OPT,
            **kw,
        )
        return plm.exchange_block(
            out,
            lse,
            meta,
            q,
            key,
            value,
            q_block=Q_BLOCK,
            sm_scale=D**-0.5,
            causal=False,
            k_scale=k_scale,
            v_scale=v_scale,
            cache_dtype=cache_dtype,
        )

    def fused(gather, swap_meta=False):
        def body(q, q_all, cache, seq_lens, tables, cu_q, rank, meta, key, value):
            if gather:
                q_all = None
            if swap_meta:  # fault: the queries land in the other head half
                meta = jnp.stack([meta[0], 1 - meta[1]])
            scalars, num_cols = cda.window_scalars(
                seq_lens,
                tables,
                cu_q,
                max_query_len=Q_BLOCK,
                sliding_window=window,
                page_size=PAGE,
                dcp=DCP,
                head_ranks=HEAD_RANKS,
                rank=rank[0],
            )
            return cda.attend_merge_block(
                q,
                cache,
                scalars,
                num_cols,
                meta,
                key,
                value,
                q_all=q_all,
                causal=False,
                k_scale=k_scale,
                v_scale=v_scale,
                cache_dtype=cache_dtype,
                opt=SERVED_OPT,
                **kw,
            )

        return body

    return served, fused


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("window", [1024, 4096])
@pytest.mark.parametrize(
    "ctx", [[1500, 4100, 700, 0], [127, 1500], [4100] * 6, [2000] * 9]
)
def test_attend_merge_bitwise(ctx, window, scaled):
    mesh = _mesh()
    rows = len(ctx) * Q_BLOCK + 4
    if not plm.supported((rows, HEADS, D), jnp.bfloat16):
        pytest.skip("past the pair merge kernel's cap: the separate ops run")
    case = _case(ctx, rows, seed=len(ctx) + 10 * scaled)
    k_scale, v_scale = (0.05, 0.03) if scaled else (None, None)
    served, fused = _bodies(window, k_scale, v_scale)
    want = _run(served, case, mesh)
    for gather in (False, True):
        np.testing.assert_array_equal(_run(fused(gather), case, mesh), want)
    # The check sees a misplaced gather.
    assert (_run(fused(True, swap_meta=True), case, mesh) != want).any()
