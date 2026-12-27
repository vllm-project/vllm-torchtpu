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
"""cp_draft_attention.attend_merge (TPU_DRAFT_ATTEND_MERGE) against the ops it
fuses, bitwise, on 8 TPU TensorCores: the head pair's query all-gather (made on
the host), attend_cached(raw=True) and pair_lse_merge.exchange_block, with the
kernel's own gather and with the gathered queries given. The attention reads
its cache through a bitcast the CPU interpreter does not model, so this runs
compiled."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import pair_lse_merge as plm  # noqa: E402
from vllm_torchtpu.layers.adapter import cp_draft_attention as cda  # noqa: E402

D, HEADS, Q_BLOCK, PAGE, DCP, HEAD_RANKS = 128, 8, 7, 128, 8, 2
OPT = frozenset({"pagemask", "pf3"})
KW = dict(
    head_ranks=HEAD_RANKS,
    max_query_len=Q_BLOCK,
    sliding_window=4096,
    sm_scale=D**-0.5,
    dcp=DCP,
)


def _mesh():
    devices = [d for d in jax.devices() if d.platform == "tpu"]
    if len(devices) < 8:
        pytest.skip("needs 8 TPU TensorCores")
    return Mesh(np.array(devices[:8]), ("x",))


def _case(ctx, rows, seed):
    """Per device, stacked: a random fp8 cache (no NaN codes) of the served
    page shape, block tables, uniform 7-token blocks, this rank's query heads
    and the pair's gathered ones, the block's K/V and the pair metadata (peer,
    head-group rank) of pairs (0, 1), (2, 3), ..."""
    reqs = len(ctx)
    rng = np.random.default_rng(seed)
    seq_lens = np.asarray(ctx, np.int32) + Q_BLOCK
    logical = -(-int(seq_lens.max()) // (PAGE * DCP)) + 2
    num_pages = reqs * logical + 3
    bits = rng.integers(0, 256, size=(8, num_pages, PAGE, 2, 4, D), dtype=np.uint8)
    bits = np.where((bits & 0x7F) == 0x7F, 0x3C, bits)
    tables = np.stack(
        [
            rng.permutation(num_pages)[: reqs * logical].reshape(reqs, logical)
            for _ in range(8)
        ]
    ).astype(np.int32)

    def bf(*shape, scale=1.0):
        return (rng.standard_normal((8, *shape)) * scale).astype(np.float32)

    q = bf(rows, HEADS, D, scale=0.5)
    q_all = np.stack([np.concatenate([q[a & ~1], q[a | 1]], axis=1) for a in range(8)])
    case = dict(
        q=jnp.asarray(q, jnp.bfloat16),
        q_all=jnp.asarray(q_all, jnp.bfloat16),
        cache=jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.float8_e4m3fn),
        seq_lens=jnp.asarray(np.broadcast_to(seq_lens, (8, reqs))),
        tables=jnp.asarray(tables),
        cu_q=jnp.asarray(
            np.broadcast_to(
                np.arange(reqs + 1, dtype=np.int32) * Q_BLOCK, (8, reqs + 1)
            )
        ),
        rank=jnp.asarray(np.arange(8, dtype=np.int32) % 2).reshape(8, 1),
        meta=jnp.asarray(np.array([(a ^ 1, a % 2) for a in range(8)], np.int32)),
        key=jnp.asarray(bf(rows, 1, D), jnp.bfloat16),
        value=jnp.asarray(bf(rows, 1, D), jnp.bfloat16),
    )
    return case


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
    return np.asarray(jax.lax.bitcast_convert_type(f(*flat), jnp.uint16))


def _bodies(scale):
    cache_dtype = jnp.float8_e4m3fn if scale is not None else None

    def served(q, q_all, cache, seq_lens, tables, cu_q, rank, meta, key, value):
        out, lse = cda.attend_cached(
            q_all,
            cache,
            seq_lens,
            tables,
            cu_q,
            rank=rank[0],
            k_scale=scale,
            v_scale=scale,
            uniform_blocks=True,
            raw=True,
            opt=OPT,
            **KW,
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
            k_scale=scale,
            v_scale=scale,
            cache_dtype=cache_dtype,
        )

    def fused(gather, swap_halves=False):
        def body(q, q_all, cache, seq_lens, tables, cu_q, rank, meta, key, value):
            if swap_halves:  # fault: the gathered queries in the wrong head halves
                q_all = jnp.concatenate([q_all[:, HEADS:], q_all[:, :HEADS]], axis=1)
            return cda.attend_merge(
                q,
                cache,
                seq_lens,
                tables,
                cu_q,
                meta,
                key,
                value,
                rank=rank[0],
                causal=False,
                k_scale=scale,
                v_scale=scale,
                cache_dtype=cache_dtype,
                q_all=None if gather else q_all,
                opt=OPT,
                **KW,
            )

        return body

    return served, fused


@pytest.mark.parametrize("scale", [None, 1.0])
@pytest.mark.parametrize(
    "ctx",
    [
        [1500, 4100],  # 16 rows
        [1500, 4100, 700, 0, 5000, 127],  # 48 rows, a request without context
        [9000] * 16,  # 128 rows, 3 requests a grid step
        [4096, 4095, 127, 0] * 8,  # 256 rows
        [2000] * 45,  # 320 rows: the folded merge kernel's cap
    ],
)
def test_attend_merge_bitwise(ctx, scale):
    mesh = _mesh()
    rows = -(-(len(ctx) * Q_BLOCK + 1) // 16) * 16
    assert plm.supported_block((rows, 2 * HEADS, D), jnp.bfloat16)
    case = _case(ctx, rows, seed=len(ctx))
    served, fused = _bodies(scale)
    want = _run(served, case, mesh)
    for gather in (False, True):
        np.testing.assert_array_equal(_run(fused(gather), case, mesh), want)
    # The check sees queries in the wrong head halves.
    assert (_run(fused(False, swap_halves=True), case, mesh) != want).any()
