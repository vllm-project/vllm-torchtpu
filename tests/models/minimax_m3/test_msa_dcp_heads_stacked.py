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
"""Head-parallel MSA DCP on layer-stacked 4-bit caches (`layer=`,
`scale_share=`), host devices, interpret mode: over ``[L, ...]`` stacks
(``L = 3``; other rows random bytes) at layer 1 and 2, given as an int and
as a traced jit argument, with scale stacks of one row per layer and per 2
layers, every call matches the per-layer call on the layer's caches bit for
bit:

- `attend_and_merge_indexed` (head-parallel prefill rounds + DCP decode
  rows; the indexer `msa_dcp.candidates_dcp` is handed the layer and scores
  the layer's slice here, its own stacked path is tested elsewhere; `_exchange_pages` with the XLA scale gather and with the
  scale rows riding the page copies) at DCP 4, and a DCP-attention-only
  step at DCP 8 (`_dcp_attend`);
- `exchange_head_pages` (forwarding and direct, with and without the scale
  rows) and the SparseCore `msa_exchange_sc.exchange_head_pages_sc` (given
  the page list and building it from the block table), in their live slots.

The asynchronous start / wait pair needs DMA semaphores that outlive a
kernel, which interpret mode does not model; it shares `_layer_kernel` with
`exchange_head_pages`."""

import os
import subprocess
import sys
import textwrap

import pytest

_INDEXED = textwrap.dedent(
    """
    import os, sys
    dcp, mode, scales = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG"] = "8:16::64"
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "src")]
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P
    from tests.models.minimax_m3 import test_msa_index_reuse as t
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H, msa_fp4

    L, R = 3, 2
    g = dcp // R
    rng, num_tokens, meta = t._setup(7, dcp)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    dist = jnp.asarray([0, 0, len(t.Q_LENS)], jnp.int32)
    writes = t._shared_writes(layer, meta, dcp)
    q = msa_fp4.rotate_queries(layer["q"])
    hl = q.shape[1] // dcp
    q_r = jnp.concatenate([q[:, r * hl:(r + 1) * hl] for r in range(dcp)])
    iq = jnp.concatenate([layer["iq"]] * dcp)
    mesh = Mesh(np.array(jax.devices()[:dcp]), ("d",))
    sh, rep, sh1 = P("d"), P(), P(None, "d")
    common = dict(axis="d", dcp=dcp, kv_head_replicas=R, sm_scale=t.SCALE, topk=t.TOPK,
                  decode_rows=4, rs_out_precision=False,
                  head_parallel_min_tokens=8 if mode == "hp" else 1 << 30,
                  interpret=True, **t.CONFIG)
    cat = lambda i: jnp.concatenate([c[i] for c in writes])  # [dcp * pool, ...]

    def stack(x, rows, row, seed):
        # [rows, dcp * pool, ...]: `x` at `row`, random bytes elsewhere.
        r = np.random.default_rng(seed)
        if x.dtype == jnp.uint8:
            s = r.integers(0, 256, (rows, *x.shape), np.uint8)
        else:
            s = r.uniform(0.01, 0.05, (rows, *x.shape)).astype(np.float32)
        s[row] = np.asarray(x)
        return jnp.asarray(s)

    # The indexer's stacked path (msa_dcp / msa_indexer) is not under test
    # here: given stacks, it scores this layer's rows (sliced in the test)
    # after checking the layer reached it.
    orig_candidates = H.msa_dcp.candidates_dcp
    def candidates(index_q, index_cache, *a, layer=None, scale_share=1, **kw):
        assert layer is not None
        sc = kw.pop("scale_cache")
        sc = msa_fp4.like(sc, msa_fp4.pages_of(sc)[layer // scale_share])
        return orig_candidates(index_q, index_cache[layer], *a, scale_cache=sc, **kw)

    def run(kv, sc, ic, lay=None, share=1, jit=False):
        H.msa_dcp.candidates_dcp = candidates if lay is not None else orig_candidates
        stk = lay is not None
        def f(rank, q, kv, sc, iq, ic, lay, *m):
            kw = dict(layer=lay[0], scale_share=share) if stk else {}
            return H.attend_and_merge_indexed(rank, q, kv, sc, iq, ic, *m, **common, **kw)
        cs = sh1 if stk else sh
        fn = jax.shard_map(f, mesh=mesh, in_specs=(sh, sh, cs, cs, sh, cs) + (rep,) * 5,
                           out_specs=sh, check_vma=False)
        if jit:
            fn = jax.jit(fn)
        lay = jnp.asarray([0 if lay is None else lay], jnp.int32)
        out = fn(jnp.arange(dcp, dtype=jnp.int32), q_r, kv, sc, iq, ic, lay, *meta, dist)
        return np.asarray(out.astype(jnp.float32))

    # (scale_share, layer, traced): layers 1 and 2, shares 1 and 2, int and
    # jit arg (the head-parallel step, slower in interpret mode, takes two).
    combos = ((1, 2, True), (2, 1, False)) if mode == "hp" else (
        (1, 1, False), (1, 2, True), (2, 1, True), (2, 2, False))
    for _ in (0,):
        os.environ["TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES"] = scales
        ref = run(cat(0), cat(2), cat(1))
        assert np.all(np.isfinite(ref[: sum(t.Q_LENS)])) and np.abs(ref).sum() > 0
        for share, lay, jit in combos:
            seed = 10 * share + lay
            kv = stack(cat(0), L, lay, seed)
            ic = stack(cat(1), L, lay, seed + 1)
            sc = stack(cat(2), -(-L // share), lay // share, seed + 2)
            got = run(kv, sc, ic, lay, share, jit)
            assert np.array_equal(ref, got), (scales, share, lay, jit,
                                              float(np.abs(ref - got).max()))
    print("OK")
    """
)

_EXCHANGE = textwrap.dedent(
    """
    import os, functools
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax._src.mesh import AbstractDevice, AbstractMesh
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H, msa_exchange_sc as X, msa_fp4
    L, dcp, R, D, S, pool, part = 3, 4, 2, 128, 128, 40, 12
    heads = dcp // R
    tpu = AbstractMesh((8,), ("x",), axis_types=(jax.sharding.AxisType.Auto,),
                       abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with jax.sharding.use_abstract_mesh(tpu):
        X._scalar_mesh(1)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:8]).reshape(2, 4), ("g", "d"))
    SP, SP1 = P(("g", "d")), P(None, ("g", "d"))
    put = lambda a, s=SP: jax.device_put(jnp.asarray(a), NamedSharding(mesh, s))
    rep = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P()))
    rng = np.random.default_rng(0)
    kv = rng.integers(0, 256, (L, 8, pool, S // 8, 4, heads * 2 * D)).astype(np.uint8)
    sc = rng.uniform(0.01, 0.03, (L, 8, pool, msa_fp4.SCALE_ROWS, S)).astype(np.float32)
    logical = rng.permutation(pool)[: 2 * part].astype(np.int32)
    bt = np.zeros((3, 16), np.int32); bt[0, :9] = logical[:9]; bt[2, :15] = logical[9:]
    tables = (rep(bt), rep(np.array([0, 9, 9], np.int32)), rep(np.array([9, 0, 15], np.int32)))
    slot = np.arange(2 * part)
    pages = rep(logical[slot % part * R + slot // part])
    ranks = put(np.tile(np.arange(dcp, dtype=np.int32), 2)[:, None])

    def run(kind, kv, sc, live, lay=None, share=1, jit=False, direct=False, scales=True):
        stk = lay is not None
        cs = SP1 if stk else SP
        def f(rank, kv, sc, pages, live, tables, lay):
            kw = dict(axis="d", dcp=dcp, replicas=R, head_width=2 * D)
            if stk:
                kw.update(layer=lay[0], scale_share=share)
                kv, sc = kv[:, 0], sc[:, 0]
            else:
                kv, sc = kv[0], sc[0]
            if kind == "tc":
                o = H.exchange_head_pages(kv, pages, live, rank[0], direct=direct,
                                          scale_cache=sc if scales else None,
                                          interpret=True, **kw)
            else:
                tk = dict(zip(("block_tables", "request_base", "request_blocks"), tables))
                o = X.exchange_head_pages_sc(kv, sc, pages, live, num_cores=1, interpret=True,
                                             **(tk if kind == "sc_e" else {}), **kw)
            o = o if isinstance(o, tuple) else (o,)
            return tuple(x[None] for x in o)
        n_out = 2 if (kind != "tc" or scales) else 1
        fn = jax.shard_map(f, mesh=mesh, in_specs=(SP, cs, cs, P(), P(), P(), P()),
                           out_specs=(SP,) * n_out, check_vma=False)
        if jit:
            fn = jax.jit(fn)
        lay = rep(np.array([0 if lay is None else lay], np.int32))
        outs = fn(ranks, kv, sc, pages, rep(np.array([live], np.int32)), tables, lay)
        m = np.zeros((R, part), bool)
        for j in range(R):
            m[j, : int(np.clip((live - j + R - 1) // R, 0, part))] = True
        res = [np.asarray(outs[0]).transpose(0, 2, 1, 3, 4, 5, 6)[:, :, m]]
        if n_out == 2:
            res.append(np.asarray(outs[1]).transpose(0, 2, 1, 3, 4, 5)[:, :, m][..., :2, :])
        return res

    full = ((1, 1, False), (1, 2, True), (2, 1, True), (2, 2, False))
    cases = [("tc", dict(direct=False, scales=True), full),
             ("tc", dict(direct=True, scales=True), ((2, 1, True),)),
             ("tc", dict(direct=False, scales=False), ((1, 2, True),)),
             ("sc", {}, full), ("sc_e", {}, ((2, 1, True),))]
    live = 21
    for kind, kw, combos in cases:
        for share, lay, jit in combos:
            sc_s = sc[: -(-L // share)]
            ref = run(kind, put(kv[lay]), put(sc_s[lay // share]), live, **kw)
            got = run(kind, put(kv, SP1), put(sc_s, SP1), live, lay, share, jit, **kw)
            assert all(np.array_equal(a, b) for a, b in zip(ref, got)), (kind, kw, share, lay, jit)
            if kind == "tc" and kw["scales"]:
                # Rows of another layer differ (the test sees the layer).
                other = run(kind, put(kv[lay - 1]), put(sc_s[(lay - 1) // share]), live, **kw)
                assert not np.array_equal(ref[0], other[0])
    print("EXCHANGE_OK")
    """
)


def _run(script, *args, marker="OK"):
    r = subprocess.run(
        [sys.executable, "-c", script, *map(str, args)],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and marker in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


@pytest.mark.parametrize(
    "dcp,mode,scales", [(4, "hp", "0"), (4, "hp", "1"), (8, "small", "0")]
)
def test_attend_and_merge_indexed_stacked(dcp, mode, scales):
    _run(_INDEXED, dcp, mode, scales)


def test_exchange_head_pages_stacked():
    _run(_EXCHANGE, marker="EXCHANGE_OK")
