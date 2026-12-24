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
"""Production-signature entry of the v2 prefill MoE (stage path, one core inside ``shard_map``).

Inputs are those of ``fused.routed_experts_ring``: ids/probs ``[capacity/128, 128]`` expert-major route lists, counts ``[224]``, expert weights ``[L, 224, ...]`` in the
v2 layout (``layout.v2_expert_layout``), ring tables. The per-class visit tables (first route, row count, expert, row offset of the visit's mid in the packed mid buffer) are built
on the device from the counts. Every table and buffer is sized for the worst case of its route list (``lib.caps_for`` / ``lib.mid_rows``), so no visit can overflow and every
core runs the same single pass; a route list longer than CHUNK runs in passes of CHUNK routes."""
import functools
import jax, jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from . import lib
from .lib import NE, RCS, GU_DEPTH, caps_for, mid_rows
from . import ring as ring_kernel

F32 = jnp.float32
CLASS_RANGES = ((128, 1, 128), (192, 129, 192), (256, 193, 256))
MIN_TOKENS, MAX_TOKENS, TOKEN_QUANTUM = 512, 8192, 512


def supports_window(tokens: int) -> bool:
    """windows the v2 prefill MoE runs: the fused path's (the stage's windows are multiples of 512 up to 8192)"""
    return MIN_TOKENS <= tokens <= MAX_TOKENS and tokens % TOKEN_QUANTUM == 0


def _visit_shapes(n):
    """build_visits' outputs for a route list of ``n`` routes: per class (vstart, vlen, vexp, vmid), then nvs and the three nv."""
    shapes = []
    for R_c in RCS:
        cap = caps_for(n)[R_c]
        shapes += [jax.ShapeDtypeStruct((cap + 9,), jnp.int32)] * 2 + [jax.ShapeDtypeStruct((cap + 8,), jnp.int32), jax.ShapeDtypeStruct((cap + 10,), jnp.int32)]
    return shapes + [jax.ShapeDtypeStruct((3,), jnp.int32)] + [jax.ShapeDtypeStruct((1,), jnp.int32)] * 3


def _fill_visits(n, counts_ref, layer_off_, refs, seen, limit=None):
    """build_visits' tables (``refs``, as ``_visit_shapes(n)``) from the per-expert route counts, all SMEM; ``seen`` ``[4]`` scratch. ``limit``: tables of the list's first
    ``limit`` routes only, as if each expert's count were cut to its share of them."""
    capl = [caps_for(n)[R_c] for R_c in RCS]; junk = mid_rows(n) - 256
    sizes = [R_c for R_c in RCS]
    tabs = [refs[4 * k:4 * k + 4] for k in range(3)]
    nvs_ref = refs[12]
    nv_refs = refs[13:16]
    for k, cap in enumerate(capl):
        vst, vln, vex, vmid = tabs[k]

        @pl.loop(0, cap + 10)
        def init(i, vst=vst, vln=vln, vex=vex, vmid=vmid, cap=cap):
            vmid[i] = junk
            @pl.when(i < cap + 9)
            def _(): vst[i] = 0; vln[i] = 0
            @pl.when(i < cap + 8)
            def _(): vex[i] = layer_off_
        seen[k] = 0
    seen[3] = 0

    def expert(e, off):
        count = c = counts_ref[e]
        first = off
        if limit is not None: first = jnp.minimum(off, limit); c = jnp.minimum(off + count, limit) - first

        def visit(s, carry):
            ln = jnp.minimum(256, c - 256 * s); start = first + 256 * s
            for k, (_, lo, hi) in enumerate(CLASS_RANGES):
                @pl.when((ln >= lo) & (ln <= hi))
                def _(k=k):
                    idx = seen[k]; seen[k] = idx + 1; moff = seen[3]; seen[3] = moff + sizes[k]
                    @pl.when(idx < capl[k])
                    def _():
                        tabs[k][0][idx] = start; tabs[k][1][idx] = ln; tabs[k][2][idx] = layer_off_ + e; tabs[k][3][idx + 1] = moff
            return carry
        lax.fori_loop(0, (c + 255) // 256, visit, 0)
        return off + count

    lax.fori_loop(0, NE, expert, 0)
    for k, cap in enumerate(capl):
        nr = jnp.minimum(seen[k], cap)
        padded = jnp.where(nr > 0, nr + ((4 - (nr & 3)) & 3), 0)
        nvs_ref[k] = padded; nv_refs[k][0] = jnp.where(nr > 0, jnp.maximum(nr, GU_DEPTH), 0)


def _unpack_visits(outs):
    return {R_c: tuple(outs[4 * k:4 * k + 4]) for k, R_c in enumerate(RCS)}, outs[12], outs[13:16]


def build_visits(n, counts, layer_off):
    """Visit tables for a route list of ``n`` routes, built in ONE small Pallas kernel of SMEM scalar loops. Per class (128/192/256 rows): the visits' first route (in the flat
    expert-major list), row count, expert, and the row offset of the visit's mid in the packed mid buffer (visits take their class's whole row count in expert order; entry 0 and
    the entries of unused slots point at the junk rows at the end of the buffer; entry j + 1 is slot j's).
    -> ({R: (vstart, vlen, vexp, vmid)}, nvs [3] (multiples of 4: the down loops run 2 or 4 visits an iteration), [nv_0, nv_1, nv_2] each [1] (the GU loops' counts: the real
    visits, at least GU_DEPTH; the padding visits only fill junk rows))."""
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    out_shape = _visit_shapes(n)

    def kernel(counts_ref, meta_ref, *refs):
        _fill_visits(n, counts_ref, meta_ref[0], refs[:16], refs[16])      # refs[16]: visits seen per class, and (entry 3) the packed mid rows used so far

    meta = jnp.asarray(layer_off, jnp.int32).reshape((1,))
    outs = pl.pallas_call(kernel, out_shape=out_shape, in_specs=[smem, smem], out_specs=[smem] * len(out_shape), scratch_shapes=[pltpu.SMEM((4,), jnp.int32)],
                          name="v2_visits")(counts.astype(jnp.int32), meta)
    return _unpack_visits(outs)


def gather_visit_tables(capacity):
    """``(shapes, build)``: build_visits' tables of routed_experts_v2's first pass over a ``capacity``-route list, for fused.latent_all_gather_shared's ``count_tables``, which
    builds them from its expert counts under its ring and returns them in HBM: the visit build and its table copies leave the path from the gather to the GU kernel."""
    n = min(capacity, CHUNK)

    def build(counts, layer, tables, seen):
        _fill_visits(n, counts, layer * NE, tables, seen, limit=CHUNK if capacity > CHUNK else None)
    return tuple(_visit_shapes(n)), build


@functools.cache
def _ring(tokens, n, collective_id, shared_shapes=None):
    return ring_kernel.make_dn_ring(tokens, n, collective_id, shared_shapes)


CHUNK = 65536      # routes per pass: the flat ids/probs live in SMEM during a pass (a window's worst case, 16 routes per token, is 131072 at 8192 tokens)


def _pass(latent, ids, probs, counts, layer, gu, gus, down, ds, tables, *, tokens, collective_id, shared=None, visits=None, pages=None):
    """One pass over a route list of at most CHUNK routes (ids/probs ``[n]`` flat, expert-major; counts ``[224]`` summing to at most n).
    ``shared`` = (shared_mid, shared_down): the shared expert's down projection runs inside the ring's last drain; the pass then returns ``(reduced, partial, partner)``, else ``reduced``.
    ``visits``: the pass's visit tables (``_visit_shapes``) when already built, else they are built from ``counts``.
    ``pages``: a prefix page ring's ``(counts, page ids, pool)`` (``routed_experts_v2``), run in the GU kernel; each group's gathered pages then follow the pass's outputs."""
    n = ids.size
    L = gu.shape[0]
    flat = lambda a: a.reshape(L * a.shape[1], *a.shape[2:])
    gw, gs, dw, dsf = flat(gu), flat(gus), flat(down), flat(ds)
    lat = latent.reshape(tokens, 2, 1792)
    ids_flat = ids.reshape(-1).astype(jnp.int32); probs_flat = probs.reshape(-1).astype(F32)
    vis, nvs, nv1 = build_visits(n, counts, layer[0] * NE) if visits is None else _unpack_visits(visits)
    gu_tables = [a for ci, R_c in enumerate(RCS) for a in (*vis[R_c], nv1[ci])]
    gathered = ()
    if pages is None:
        mid = lib.gu_fused(n)(lat, gw, gs, dw, dsf, ids_flat, *gu_tables)
    else:
        mid, *gathered = lib.gu_fused(n, pages[0].shape)(lat, gw, gs, dw, dsf, ids_flat, *gu_tables, pages_in=(tables, *pages))
        gathered = (tuple(gathered), )
    args = [a for R_c in RCS for a in vis[R_c]] + [nvs, ids_flat.reshape(-1, 128), dw, dsf, mid, probs_flat.reshape(-1, 128)]
    if shared is None:
        out, _ = _ring(tokens, n, collective_id)(tables, layer, *args)
        return (out, *gathered) if gathered else out
    inner, hidden = shared[1].shape[-2], shared[1].shape[-1]
    out, _, partial, partner = _ring(tokens, n, collective_id, (inner, hidden, shared[1].dtype))(tables, layer, *args, shared[0], shared[1])
    local = tokens // 8
    return out, partial[:2 * local, :hidden], partner[:, :hidden], *gathered


def routed_experts_v2(latent, ids, probs, counts, layer, gu, gus, down, ds, shared_mid, shared_down, tables, *, tokens, axis="k3_sp", collective_id=45, visits=None, busiest=None, pages=None):
    """latent ``[tokens, 3584]`` (or ``[tokens, 2, 1792]``) bf16; gu ``[L,224,448,3072]`` u32 (gate/up interleaved), gus ``[L,224,112,3072]`` u8 (u32 pre-expanded with ``prefill_moe_v2_preexpand_scales``), down ``[L,224,192,3584]`` u32,
    ds ``[L,224,48,3584]`` u8 (u32 pre-expanded); ``shared_mid`` ``[2 tokens/ranks, inner]`` and ``shared_down`` ``[L, inner, hidden]`` as ``fused.routed_experts_ring``.
    Returns this core's reduced rows ``[tokens/ranks, 3584]`` f32, its FP32 shared partial ``[2 tokens/ranks, hidden]`` and the chip partner's partial of its rows (as ``fused.routed_experts_ring``:
    the shared down projection runs in the last ring drain, one gmm tile per poll). Only this core's half of the partial, rows ``[rank % 2 * tokens/ranks, +tokens/ranks)``, is written.
    ids/probs hold ALL of the core's routes (``counts`` sums to at most their size: no route is dropped). A list longer than CHUNK runs in passes of CHUNK routes: the first always,
    the later ones only when some rank's routes reach them (the most routes of any rank decides, the same on every rank, so the ring collectives match); a pass's output is linear in its routes, so the passes add.
    ``visits``: the first pass's visit tables, as built by ``gather_visit_tables``' build, or None to build them here.
    ``busiest``: that count when known (the latent gather's), else a pmax of the ranks' route counts finds it.
    ``pages``: ``(counts, page ids, pool)`` of a cached prefix page all-gather to run in the first pass's GU kernel (``prefix_page_ring.PageRing``: ``counts`` ``[groups, ranks]``,
    ``page ids`` ``[groups, slots]``); each group's gathered pages are then a fourth output."""
    assert supports_window(tokens), f"the v2 prefill MoE runs windows of {MIN_TOKENS}..{MAX_TOKENS} tokens in steps of {TOKEN_QUANTUM}, not {tokens}"
    kw = dict(tokens=tokens, collective_id=collective_id)
    n = ids.size
    if n <= CHUNK: return _pass(latent, ids, probs, counts, layer, gu, gus, down, ds, tables, shared=(shared_mid, shared_down), visits=visits, pages=pages, **kw)
    assert n % CHUNK == 0, (n, CHUNK)
    ids_f, probs_f = ids.reshape(-1), probs.reshape(-1)
    counts = counts.astype(jnp.int32)

    def chunk(c, shared=None, visits=None, pages=None):
        lo, hi = c * CHUNK, (c + 1) * CHUNK
        end = jnp.cumsum(counts); start = end - counts
        cc = jnp.clip(end, lo, hi) - jnp.clip(start, lo, hi)      # this chunk's share of each expert's routes (an expert may straddle a boundary)
        return _pass(latent, ids_f[lo:hi], probs_f[lo:hi], cc, layer, gu, gus, down, ds, tables, shared=shared, visits=visits, pages=pages, **kw)

    out, partial, partner, *gathered = chunk(0, (shared_mid, shared_down), visits, pages)
    routes = lax.pmax(jnp.sum(counts), axis) if busiest is None else busiest
    for c in range(1, n // CHUNK):
        out = lax.cond(routes > c * CHUNK, lambda o, c=c: o + chunk(c), lambda o: o, out)
    return out, partial, partner, *gathered
