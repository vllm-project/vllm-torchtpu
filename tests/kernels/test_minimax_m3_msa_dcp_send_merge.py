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
"""TPU_MINIMAX_M3_DCP_SEND_MERGE: the decode attention sends each KV head's
head blocks to their owners from inside the call (in a per-rank rotated KV
head order) and `msa_dcp_send_merge.finish` merges them: the bits of the
attention without sends followed by the one-hop merge
(`msa_dcp_merge_rh._call_direct`), on the 8 TensorCores of a tpu7x 2x2x1 (the
CPU interpreter does not run the attention kernel's bitcasts)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.models.minimax_m3.kernels import (  # noqa: E402
    msa_attention_lse,
    msa_dcp,
    msa_dcp_merge_rh,
    msa_dcp_send_merge,
    msa_fp4,
)

N, G, HG, D, TOPK, PAGE = 8, 4, 16, 128, 16, 128
TPU = jax.devices()[0].platform == "tpu"
needs_8_tpu = pytest.mark.skipif(
    not TPU or len(jax.devices()) < N, reason="needs the 8 TensorCores of a tpu7x 2x2x1")
ROWS = 512  # page keys a request row


def _rank_inputs(rng, reqs, pool):
    """One rank's decode inputs: 8-row requests whose rows pick up to TOPK of
    `pool` of the request's keys (its pages on this rank)."""
    tokens = reqs * 8
    pages = reqs * pool + 8
    table = np.zeros(reqs * ROWS, np.int32)
    seq = np.arange(tokens) // 8
    sel = np.full((tokens, G, TOPK), -1, np.int32)
    perm = rng.permutation(pages)
    pools = []
    for r in range(reqs):
        p = np.sort(rng.choice(ROWS, pool, replace=False))
        table[r * ROWS + p] = perm[r * pool:(r + 1) * pool]
        pools.append(r * ROWS + p)
    for t in range(tokens):
        for h in range(G):
            # A rank holds none of some rows' blocks: -inf LSE, zero partial.
            n = rng.integers(0, min(pool, TOPK) + 1)
            sel[t, h, :n] = rng.choice(pools[seq[t]], n, replace=False)
    local = np.array([pools[s][-1] for s in seq], np.int32)
    limit = rng.integers(1, PAGE + 1, tokens).astype(np.int32)
    nib = rng.integers(0, 16, (pages, PAGE, G * 2 * D), dtype=np.uint8)
    kv = np.asarray(msa_fp4.pack_rows(jnp.asarray(np.where(nib == 8, 0, nib).astype(np.uint8))))
    sc = rng.uniform(0.01, 0.05, (pages, msa_fp4.scale_rows(G), PAGE)).astype(np.float32)
    return sel, local, limit, table, kv, sc


def _inputs(reqs, pool=10, seed=0):
    rng = np.random.default_rng(seed)
    tokens = reqs * 8
    ranks = [_rank_inputs(rng, reqs, pool) for _ in range(N)]
    q = rng.standard_normal((tokens, G * HG, D)).astype(np.float32)
    stacked = [np.stack(x) for x in zip(*ranks)]
    return [jnp.asarray(q, jnp.bfloat16)] + [jnp.asarray(x) for x in stacked]


@pytest.fixture
def served(monkeypatch):
    """The served c48 / c64 4-bit decode levers (paired one-call calls)."""
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE", True)
    monkeypatch.setattr(msa_attention_lse, "MXU_MASK", True)
    for k, v in (
        (msa_attention_lse.K1_ENV, "split16+w56"),
        (msa_attention_lse.K16_ENV, "1"),
        (msa_attention_lse.ONE_CALL_ENV, "1"),
        (msa_attention_lse.WORK_LIST_KERNEL_ENV, "1"),
        (msa_attention_lse.DECODE_OPT_ENV, "pair+rows"),
    ):
        monkeypatch.setenv(k, v)
    return monkeypatch


def _attend(q, sel, local, limit, table, kv, sc, **kw):
    return msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8, scale_cache=sc,
        interpret=not TPU, head_major=True, pages_per_step=16,
        step_widths=msa_dcp.DECODE_PAIR_STEP_WIDTHS, **kw,
    )  # fmt: skip


def _run(args, send):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    hadamard = jnp.asarray(msa_fp4.hadamard(D).T, jnp.bfloat16)
    tokens = args[0].shape[0]

    def body(q, sel, local, limit, table, kv, sc, rank):
        ins = (sel[0], local[0], limit[0], table[0], kv[0], sc[0])
        if not send:
            out, lse = _attend(q, *ins)
            y = msa_dcp_merge_rh._call_direct(G * HG, tokens, D, "x", not TPU)(
                rank, out, lse[:, :tokens], hadamard)
            return y[None]
        rotation = msa_dcp_send_merge.rotation(rank[0], G * HG, G, N)
        spec = msa_dcp_send_merge.spec("x", N)
        q_rot = msa_dcp._roll_heads(q, rotation * HG, axis=1)
        sel_rot = msa_dcp._roll_heads(ins[0], rotation, axis=1)
        out, lse, *sent = _attend(q_rot, sel_rot, *ins[1:],
                                  dcp_send=spec, send_ids=(rotation, rank[0]))
        y = msa_dcp_send_merge.finish(out, lse, *sent, rank[0], num_kv_heads=G,
                                      interpret=not TPU)
        return y.reshape(tokens, -1)[None]

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P(),) + (P("x"),) * 7,
                              out_specs=P("x"), check_vma=False))
    return np.asarray(f(*args, jnp.arange(N, dtype=jnp.int32)).astype(jnp.float32))


@needs_8_tpu
@pytest.mark.parametrize("reqs", [2, 4, 16])
def test_send_merge_same_bits(served, reqs):
    """16 / 32 / 128 tokens: one KV head a grid step (4 steps, sends under
    the next steps), the bits of the attention and the one-hop merge."""
    args = _inputs(reqs, seed=reqs)
    jax.clear_caches()
    ref = _run(args, send=False)
    got = _run(args, send=True)
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(ref, got)


@needs_8_tpu
def test_send_merge_several_heads_a_step(served):
    """48 tokens: several KV heads a grid step (`decode_heads_per_step`)."""
    assert msa_attention_lse.decode_heads_per_step(6, G) > 1
    args = _inputs(6, seed=6)
    jax.clear_caches()
    np.testing.assert_array_equal(_run(args, send=False), _run(args, send=True))


def test_rotation_ends_with_own_head():
    for rank in range(N):
        rot = int(msa_dcp_send_merge.rotation(jnp.int32(rank), G * HG, G, N))
        assert (G - 1 + rot) % G == rank // 2


def test_applies(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DCP_SEND_MERGE", "16-32,128-512", raising=False)
    assert msa_dcp_send_merge.applies(16, 64, 4, 128, 8)
    assert not msa_dcp_send_merge.applies(64, 64, 4, 128, 8)
    assert msa_dcp_send_merge.applies(512, 64, 4, 128, 8)
    assert not msa_dcp_send_merge.applies(128, 64, 4, 128, 4)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DCP_SEND_MERGE", "", raising=False)
    assert not msa_dcp_send_merge.applies(16, 64, 4, 128, 8)
