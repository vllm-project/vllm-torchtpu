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
"""The draft stage's in-parent bodies against the served calls (interpret mode), bitwise:
pair_lse_merge.block_parts (with and without BARRIER_OVERRIDE) vs exchange_block, and
cp_draft_attention.attend_in_parent vs attend_cached(raw=True, uniform_blocks, pagemask+pf3)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh, PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import pair_lse_merge as plm  # noqa: E402
from vllm_torchtpu.layers.adapter import cp_draft_attention as cda  # noqa: E402

D, HEADS, Q_BLOCK, PAGE = 128, 16, 7, 128
SERVED_OPT = frozenset({"pagemask", "pf3"})


def _bits(x):
    x = np.asarray(jnp.asarray(x).astype(jnp.float32))
    return x.view(np.uint32)


def _mesh():
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices (XLA_FLAGS host device count)")
    return Mesh(np.array(jax.devices()[:8]), ("x",))


@pytest.fixture
def tpu7x(monkeypatch):
    # Mosaic tiling queries the TPU generation even in interpret mode.
    from jax._src import tpu_info

    monkeypatch.setattr(tpu_info, "get_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(tpu_info, "get_num_device_cores", lambda: 1)


# ---------------------------------------------------------------------------
# pair_lse_merge.block_parts
# ---------------------------------------------------------------------------


def _parent_block(out, lse, meta, q, k, v, *, kw, override):
    """A minimal gridless parent pallas_call running block_parts' body as a stage; with ``override`` its barrier
    round is on a REGULAR semaphore of the parent's scratch (BARRIER_OVERRIDE), else on the call barrier."""
    t, two_h, d = out.shape
    num_reqs = lse.shape[0]
    parts = plm.block_parts(
        out.shape, out.dtype, num_reqs, kw["q_block"], kw["sm_scale"], kw["causal"],
        kw["k_scale"], kw["v_scale"], kw["cache_dtype"], plm.collective_id(),
    )
    n = len(parts.scratch)

    def parent(meta_ref, out_ref, lse_ref, q_ref, k_ref, v_ref, o_ref, *scr):
        body_scr = scr[:n]
        if override:
            plm.BARRIER_OVERRIDE[0] = scr[n]
            try:
                parts.kern(meta_ref, out_ref, lse_ref, q_ref, k_ref, v_ref, o_ref, *body_scr)
            finally:
                plm.BARRIER_OVERRIDE[0] = None
        else:
            parts.kern(meta_ref, out_ref, lse_ref, q_ref, k_ref, v_ref, o_ref, *body_scr)

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    extra = [pltpu.SemaphoreType.REGULAR] if override else []
    return pl.pallas_call(
        parent,
        out_shape=jax.ShapeDtypeStruct((t, two_h // 2, d), out.dtype),
        in_specs=[smem] + [vmem] * 5,
        out_specs=vmem,
        scratch_shapes=list(parts.scratch) + extra,
        compiler_params=pltpu.CompilerParams(
            collective_id=None if override else parts.collective_id,
            vmem_limit_bytes=parts.vmem_bytes + (8 << 20),
        ),
        interpret=pltpu.InterpretParams(),
    )(meta.reshape(2).astype(jnp.int32), out, lse.astype(jnp.float32), q, k.reshape(t, d), v.reshape(t, d))


def _meta_pairs():
    meta = np.zeros((8, 2), np.int32)
    for a in range(0, 8, 2):
        meta[a], meta[a + 1] = (a + 1, 0), (a, 1)
    return jnp.asarray(meta)


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("t", [8, 16, 32])
def test_block_parts_in_parent_bitwise(tpu7x, override, scaled, t):
    num_reqs = t // 8
    two_h = HEADS
    rng = np.random.default_rng(t + 2 * scaled)

    def bf(*shape, scale=1.0):
        return jnp.asarray(rng.standard_normal((8, *shape)) * scale, jnp.bfloat16)

    out = bf(t, two_h, D)
    lse = jnp.asarray(rng.standard_normal((8, num_reqs, 1, Q_BLOCK * two_h)) * 3, jnp.float32)
    q, k, v = bf(t, two_h // 2, D, scale=0.3), bf(t, 1, D), bf(t, 1, D)
    # Served (post_c16._attn_block): scales None, cache_dtype e4m3.
    kw = dict(q_block=Q_BLOCK, sm_scale=D**-0.5, causal=False,
              k_scale=0.05 if scaled else None, v_scale=0.03 if scaled else None,
              cache_dtype=jnp.float8_e4m3fn)
    meta = _meta_pairs().reshape(8, 1, 2)
    mesh = _mesh()

    def run(body):
        f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("x"),) * 6, out_specs=P("x"),
                                  check_vma=False))
        flat = [a.reshape(8 * a.shape[1], *a.shape[2:]) for a in (out, lse, meta, q, k, v)]
        return f(*flat)

    def served(o, ls, m, q_, k_, v_):
        return plm.exchange_block(o, ls, m, q_, k_, v_, interpret=pltpu.InterpretParams(), **kw)

    def parent(o, ls, m, q_, k_, v_):
        return _parent_block(o, ls, m, q_, k_, v_, kw=kw, override=override)

    try:
        want = run(served)
    except NotImplementedError as e:  # interpreter without remote DMA
        pytest.skip(f"interpret mode cannot run the remote copies: {e}")
    got = run(parent)
    assert not np.isnan(np.asarray(want.astype(jnp.float32))).any()
    np.testing.assert_array_equal(_bits(got), _bits(want))


# ---------------------------------------------------------------------------
# cp_draft_attention.attend_in_parent
# ---------------------------------------------------------------------------


def _attend_case(dcp, ctx, t, seed=0):
    """Random fp8 cache pages (no NaN codes), random block tables, uniform 7-token blocks (as
    test_cp_draft_attend_opt._case)."""
    head_ranks = 2
    page_blocks = dcp // head_ranks
    reqs = len(ctx)
    rng = np.random.default_rng(seed)
    total = np.asarray(ctx, np.int32) + Q_BLOCK
    logical = -(-int(total.max()) // (PAGE * dcp)) + 2
    num_pages = reqs * logical + 3
    tables = jnp.asarray(rng.permutation(num_pages)[: reqs * logical], jnp.int32)
    shape = (num_pages, PAGE, page_blocks // min(2, page_blocks), 4, D)
    bits = rng.integers(0, 256, size=shape, dtype=np.uint8)
    bits = np.where((bits & 0x7F) == 0x7F, 0x3C, bits)
    cache = jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((t, HEADS, D)) * 0.5, jnp.bfloat16)
    cu_q = jnp.asarray(np.arange(reqs + 1) * Q_BLOCK, jnp.int32)
    return q, cache, jnp.asarray(total), tables, cu_q, head_ranks


def _parent_attend(q, cache, scalars, num_cols, *, kw, provide_scratch, q_in_vmem, early=False):
    """A minimal gridless parent pallas_call: the 5 scalar operands as scalar prefetch, q in VMEM (or HBM), the
    cache in HBM, out / lse in VMEM; attend_in_parent over every request (early: its first pages started ahead by
    start_first_pages)."""
    num_reqs = scalars[2].shape[0]
    g = cda.attend_geom(
        q.shape, q.dtype, cache.shape, cache.dtype, num_cols,
        max_query_len=kw["max_query_len"], dcp=kw["dcp"], head_ranks=kw["head_ranks"],
        sliding_window=kw["sliding_window"], sm_scale=kw["sm_scale"], k_scale=kw.get("k_scale"),
        v_scale=kw.get("v_scale"), opt=SERVED_OPT,
    )
    scr = cda.attend_scratch(g)

    def parent(p_ref, b_ref, c_ref, ql_ref, qs_ref, q_ref, kv_hbm, o_ref, lse_ref, *s):
        scalars_ = (p_ref, b_ref, c_ref, ql_ref, qs_ref)
        if early:
            cda.start_first_pages(g, num_reqs, scalars_, kv_hbm, s)
        o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)
        cda.attend_in_parent(g, num_reqs, scalars_, q_ref, kv_hbm, o_ref, lse_ref,
                             scratch=s if provide_scratch else None, pages_started=early)

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            in_specs=[vmem if q_in_vmem else hbm, pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=[vmem, vmem],
            scratch_shapes=scr if provide_scratch else [],
        ),
        out_shape=[
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct((num_reqs, 1, g.rows), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 << 20, disable_bounds_checks=True,
                                             disable_semaphore_checks=True),
        interpret=True,
    )(*scalars, q, cache)


@pytest.mark.parametrize("provide_scratch,q_in_vmem,early",
                         [(True, True, False), (False, True, False), (True, False, False), (True, True, True),
                          (True, False, True)])
@pytest.mark.parametrize("ctx", [[1500], [1500, 0], [5, 4100, 700], [127, 1500, 0, 4100]])
@pytest.mark.parametrize("window", [1024, 4096])
def test_attend_in_parent_bitwise(provide_scratch, q_in_vmem, early, ctx, window):
    dcp = 2
    t = 8 * len(ctx)  # served: T = 8 R, rows past 7 R are padding
    q, cache, seq_lens, tables, cu_q, head_ranks = _attend_case(dcp, ctx, t, seed=len(ctx))
    kw = dict(head_ranks=head_ranks, max_query_len=Q_BLOCK, sliding_window=window,
              sm_scale=D**-0.5, dcp=dcp)
    live = len(ctx) * Q_BLOCK
    for rank in range(dcp):
        want_o, want_l = cda.attend_cached(q, cache, seq_lens, tables, cu_q, rank=jnp.int32(rank),
                                           uniform_blocks=True, raw=True, opt=SERVED_OPT, interpret=True,
                                           **kw)
        scalars, num_cols = cda.window_scalars(
            seq_lens, tables, cu_q, max_query_len=Q_BLOCK, sliding_window=window,
            page_size=cache.shape[1], dcp=dcp, head_ranks=head_ranks, rank=jnp.int32(rank))
        got_o, got_l = _parent_attend(q, cache, scalars, num_cols, kw=kw, provide_scratch=provide_scratch,
                                      q_in_vmem=q_in_vmem, early=early)
        assert got_l.shape == want_l.shape and got_o.shape == want_o.shape
        np.testing.assert_array_equal(_bits(got_l), _bits(want_l))
        np.testing.assert_array_equal(_bits(got_o[:live]), _bits(want_o[:live]))
        assert not np.isnan(np.asarray(want_o[:live].astype(jnp.float32))).any()


def _parent_attend_layers(q, caches, scalars, num_cols, *, kw, opt):
    """The draft stage's hand-off: one scratch, each layer's first pages started by start_first_pages (layer 0
    before its attention, layer i + 1 right after layer i's attend_in_parent returns)."""
    num_reqs = scalars[2].shape[0]
    layers = len(caches)
    g = cda.attend_geom(
        q.shape, q.dtype, caches[0].shape, caches[0].dtype, num_cols,
        max_query_len=kw["max_query_len"], dcp=kw["dcp"], head_ranks=kw["head_ranks"],
        sliding_window=kw["sliding_window"], sm_scale=kw["sm_scale"], opt=opt,
    )

    def parent(p_ref, b_ref, c_ref, ql_ref, qs_ref, q_ref, *refs):
        kvs, outs, lses, scr = refs[:layers], refs[layers:2 * layers], refs[2 * layers:3 * layers], refs[3 * layers:]
        scalars_ = (p_ref, b_ref, c_ref, ql_ref, qs_ref)
        cda.start_first_pages(g, num_reqs, scalars_, kvs[0], scr)
        for i in range(layers):
            outs[i][...] = jnp.zeros(outs[i].shape, outs[i].dtype)
            cda.attend_in_parent(g, num_reqs, scalars_, q_ref, kvs[i], outs[i], lses[i], scratch=scr,
                                 pages_started=True)
            if i + 1 < layers:
                cda.start_first_pages(g, num_reqs, scalars_, kvs[i + 1], scr)

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            in_specs=[vmem] + [pl.BlockSpec(memory_space=pl.ANY)] * layers,
            out_specs=[vmem] * (2 * layers),
            scratch_shapes=cda.attend_scratch(g),
        ),
        out_shape=[jax.ShapeDtypeStruct(q.shape, q.dtype)] * layers
        + [jax.ShapeDtypeStruct((num_reqs, 1, g.rows), jnp.float32)] * layers,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 << 20, disable_bounds_checks=True,
                                             disable_semaphore_checks=True),
        interpret=True,
    )(*scalars, q, *caches)
    return out[:layers], out[layers:]


@pytest.mark.parametrize("opt", [SERVED_OPT, frozenset({"pagemask", "pf4"})])
@pytest.mark.parametrize("ctx", [[1500, 0], [5, 4100, 700, 1500]])
def test_attend_layers_early_pages_bitwise(opt, ctx):
    dcp = 2
    t = 8 * len(ctx)
    q, cache0, seq_lens, tables, cu_q, head_ranks = _attend_case(dcp, ctx, t, seed=len(ctx))
    cache1 = _attend_case(dcp, ctx, t, seed=len(ctx) + 7)[1]
    kw = dict(head_ranks=head_ranks, max_query_len=Q_BLOCK, sliding_window=4096, sm_scale=D**-0.5, dcp=dcp)
    live = len(ctx) * Q_BLOCK
    rank = 1
    scalars, num_cols = cda.window_scalars(
        seq_lens, tables, cu_q, max_query_len=Q_BLOCK, sliding_window=4096,
        page_size=cache0.shape[1], dcp=dcp, head_ranks=head_ranks, rank=jnp.int32(rank))
    got_o, got_l = _parent_attend_layers(q, [cache0, cache1], scalars, num_cols, kw=kw, opt=opt)
    for cache, o, lse in zip((cache0, cache1), got_o, got_l):
        want_o, want_l = cda.attend_cached(q, cache, seq_lens, tables, cu_q, rank=jnp.int32(rank),
                                           uniform_blocks=True, raw=True, opt=opt, interpret=True, **kw)
        np.testing.assert_array_equal(_bits(lse), _bits(want_l))
        np.testing.assert_array_equal(_bits(o[:live]), _bits(want_o[:live]))
