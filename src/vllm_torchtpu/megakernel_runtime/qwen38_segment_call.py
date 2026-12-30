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
"""One Qwen3.8 segment call as a single SPMD JAX function (framework-free).

`build_segment_call` returns `(fn, in_specs, out_specs, donate_argnums)` for
one segment kind (`L` kernel layers) at one row count `B` (= runner-padded
tokens, `B / T_VERIFY` requests). `fn(hidden, attn, *weights[, pool, *meta])`
pads rows to the kernel's `M`, derives the GDN read / write block ids from the
runner's metadata, gathers the GDN states from the unified pool, runs the
segment kernel, scatters the per-token checkpoints back into the (donated)
pool and returns `(residual[, pool])`. A bridge wraps it as a torch op.
"""

from __future__ import annotations

import os
from typing import Any

import dataclasses

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.megakernel.exec_spec import DebugOptions, ExecSpec, Tiles
from vllm_torchtpu.megakernel.models import qwen38
from vllm_torchtpu.megakernel.models.qwen38_step import make_flat_segment_step

from .qwen38_gdn_state import gather_gdn_states, scatter_gdn_ckpts
from .qwen38_scatter import scatter_gdn_ckpts_fast

T_VERIFY = 4


# All-reduce mode and (expert, dense) ring slots when the caller passes none
# (`VLLM_TPU_MEGAKERNEL=...,hier=N,rings=E:D` sets them; rings for every bucket).
DEFAULT_HIER: int = 2
DEFAULT_RINGS: tuple[int, int] | None = None
# `pipeep=0`: the MoE experts on the non-pipelined EP path (A/B of a served factor).
PIPE_EP: bool = True
# `VLLM_TPU_MEGAKERNEL=...,gdnclamp=1`: block ids outside the pool go to the null block
# 0.
CLAMP_BLOCKS: bool = False


def ring_depths(B: int) -> tuple[int, int]:
    """(expert, dense) ring slots per bucket.

    The expert ring must hold more than one expert or expert streaming and
    compute run serially (2.55 vs 1.49 us per expert measured at 48 rows); with
    the HC all-reduce on `hier=2` the deeper rings below fit VMEM up to 64 rows
    (mk/kernel_work/mk-row-slope/report.md, cut C1); above 64 rows
    `segment_tiles` enables the VMEM cuts so `(6, 3)` keeps `PIPE_EP` inside
    63.94 MiB.
    """
    if B <= 16:
        return 12, 10
    if B <= 48:
        return 6, 10
    return (6, 6) if B <= 64 else (6, 3)


def segment_tiles(
    B: int, hier: int | None = None, rings: tuple[int, int] | None = None
) -> Tiles:
    """Expert ring on the software-pipelined EP path (e13 in 2 tiles, e2 in 1).

    Ring depths follow `ring_depths`; the bank sizes (hence every weight's
    tiling) are the same for all buckets. `hier=2` by default (C1: lower
    all-reduce growth per row, frees VMEM for the expert ring).
    """
    nbe, nbd = rings or DEFAULT_RINGS or ring_depths(B)
    h = DEFAULT_HIER if hier is None else hier
    t = Tiles(ebank=2 << 20, nbe=nbe, nbd=nbd, vmem_mib=62, hier=h).with_blocks(
        {"moe": {"pipe_ep": PIPE_EP, "moe_unroll": True}}
    )
    if B > 64:
        t = dataclasses.replace(
            t,
            vmem_mib=64,
            hbm_io=True,
            io_chunk=16,
            acc_fit=True,
            lean_scratch=True,
        )
    return t


# Per GDN layer: state ids, slot read offsets, ckpt ids, query start loc, seq lens
GDN_META = 5


def smalls_flat(boundary: bool, head: bool) -> bool:
    """Whether the torch-boundary operand layout passes "smalls" flat, as
    `[L * S / 128, 128]` (restored to `[L, 1, S]` in the call, a relayout op every
    step): segment kernels (the MTP tail's packer and call pass `[L, 1, S]`, see
    `MtpTailKind`). A head group's `[L, 1, S]` goes as it is
    after the boundary's host round trip, like the other f32 operands with a size-1
    second-minor dim (the expert scales `[L * EW, 1, X]`, the whole step's smalls),
    which the served whole-step program takes without a copy."""
    return boundary and not head


def _fit(x: Any, n: int) -> Any:
    """First `n` rows of `x`, zero-padded when the runner's array is shorter."""

    x = x[:n]
    if x.shape[0] < n:
        x = jnp.pad(x, ((0, n - x.shape[0]),) + ((0, 0),) * (x.ndim - 1))
    return x


def stacked_rows(x: Any, rows: tuple[int, ...]) -> Any:
    """`x[rows]` for static rows: a slice when they are consecutive."""
    r0 = rows[0]
    if rows == tuple(range(r0, r0 + len(rows))):
        return x[r0 : r0 + len(rows)]
    return x[jnp.asarray(rows, jnp.int32)]


# `gdn_blocks`' outputs passed in precomputed (`gdn_prep`): read, write, has_state.
GDN_BLOCKS = 3


def gdn_meta_count(
    n_layers: int,
    stack_rows: tuple[int, ...] | None,
    pre_rows: tuple[int, int] | None = None,
) -> int:
    """GDN metadata operands of `n_layers` GDN layers (see `gdn_blocks`)."""
    if pre_rows is not None:
        return GDN_BLOCKS
    if stack_rows is None:
        return GDN_META * n_layers
    assert len(stack_rows) == n_layers, (stack_rows, n_layers)
    return GDN_META


def gdn_prep(meta: Any, NS: int, groups: tuple[tuple[int, ...], ...]) -> list:
    """`gdn_blocks` of several calls' stack rows in one pass (one read of each
    stack, one read-offset gather): `[read, write, has_state int32]` of every group's
    rows in group order, write ids unmasked (each call applies its own `write`, see
    `given_blocks`). The calls share these arrays, each reading its own rows
    (`prep_rows`), so no per-call copy of them is made."""
    rows = tuple(r for g in groups for r in g)
    rb, wb, hi = gdn_blocks(meta, NS, True, stack_rows=rows)
    return [rb, wb, hi.astype(jnp.int32)]


def prep_rows(groups: tuple[tuple[int, ...], ...]) -> list[tuple[int, int]]:
    """Each group's `(first row, rows)` in `gdn_prep`'s arrays (a call's `pre_rows`)."""
    total = sum(len(g) for g in groups)
    starts = [sum(len(g) for g in groups[:i]) for i in range(len(groups))]
    return [(r0, total) for r0 in starts]


def given_blocks(
    meta: Any, write: bool, n_blocks: int | None = None
) -> tuple[Any, Any, Any]:
    """`gdn_blocks`' result over `gdn_prep`'s rows (each call reads its own)."""
    rb, wb, hi = meta
    if not write:
        wb = jnp.zeros_like(wb)
    if n_blocks is not None:
        rb, wb = (jnp.where((x >= 0) & (x < n_blocks), x, 0) for x in (rb, wb))
    return rb, wb, hi


def gdn_blocks(
    meta: Any,
    NS: int,
    write: bool,
    n_blocks: int | None = None,
    stack_rows: tuple[int, ...] | None = None,
) -> tuple[Any, Any, Any]:
    """`(read [NL,NS], write [NL,NS,T], has_state [NL,NS])` block ids from GDN metadata.

    `meta` holds GDN_META operands per layer, or with `stack_rows`
    (VLLM_TPU_MK_STACKED_MAMBA_OPERANDS) the staged walk's five
    `(state_stack [G, n], read_offsets, ckpt_stack [G, n, W], query_start_loc,
    seq_lens)`, layer l's ids being row `stack_rows[l]`.
    Requests past the live ones (and every write when `write` is False) point
    at the null block 0; with `n_blocks`, so does any id outside `[0, n_blocks)`.
    """

    def inside(x):
        return x if n_blocks is None else jnp.where((x >= 0) & (x < n_blocks), x, 0)

    def requests(qsl, seq):  # (live [NS], has_state [NS]) of each request slot
        qsl = _fit(qsl, NS + 1)
        q_len = qsl[1:] - qsl[:-1]
        live = q_len > 0
        return live, live & ((_fit(seq, NS) - q_len) > 0)

    def blocks(rb, ck, live):  # rb [..., NS]: `ck[q, off[st[q]]]`
        wb = jnp.where(live[:, None] & write, ck, 0)
        return inside(jnp.where(live, rb, 0)), inside(wb)

    if stack_rows is not None:
        # The layers share query_start_loc / seq_lens: the request masks once.
        st_stack, off, ck_stack, qsl, seq = meta
        fit = jax.vmap(lambda x: _fit(x, NS))
        st = fit(stacked_rows(st_stack, stack_rows))
        ck = fit(stacked_rows(ck_stack, stack_rows)[:, :, :T_VERIFY])
        live, has = requests(qsl, seq)
        # The read offset's column (clipped, like the select chain below) as a
        # one-hot sum over the [L, NS, T] block: no per-column slice.
        col = jnp.clip(off[st], 0, ck.shape[-1] - 1)[..., None]
        pick = jnp.arange(ck.shape[-1], dtype=col.dtype) == col
        rb = jnp.sum(jnp.where(pick, ck, 0), axis=-1, dtype=ck.dtype)
        return *blocks(rb, ck, live), jnp.broadcast_to(has, rb.shape)

    def one(idx, ck, qsl, seq):  # idx: this layer's `off[st]`
        ck = _fit(ck[:, :T_VERIFY], NS)
        live, has = requests(qsl, seq)
        # `ck[q, idx[q]]` (idx in [0, T_VERIFY)) as selects, not a gather.
        rb = ck[:, 0]
        for c in range(1, ck.shape[1]):
            rb = jnp.where(idx >= c, ck[:, c], rb)
        return *blocks(rb, ck, live), has

    metas = [meta[i : i + GDN_META] for i in range(0, len(meta), GDN_META)]
    if (
        envs.VLLM_TPU_MK_WHOLE_BATCHED_INPUTS
        and len(metas) > 1
        and all(
            (x.shape, x.dtype) == (y.shape, y.dtype)
            for lay in metas
            for x, y in zip(lay, metas[0], strict=True)
        )
    ):
        # One vmapped pass instead of ~8 small ops per GDN layer (33 in the whole step).
        # The slot-offset table is the runner's one `mamba_slot_read_offsets` (indexed by
        # physical slot, the same tensor in every mamba group's metadata), so all layers'
        # offsets come from one vector gather: per-layer `off[st]` lowered to scalar
        # dynamic slices, two vector->scalar stalls of ~34 us per step (xprof j-30c70bee
        # fusion.1614/1615); stacking the table per layer would copy 33 x 113728 int32.
        st, ck, qsl, seq = (jnp.stack([lay[k] for lay in metas]) for k in (0, 2, 3, 4))
        idx = metas[0][1][jax.vmap(lambda s: _fit(s, NS))(st)]
        return jax.vmap(one)(idx, ck, qsl, seq)
    layers = [(off[_fit(st, NS)], ck, qsl, seq) for st, off, ck, qsl, seq in metas]
    rbs, wbs, his = zip(*(one(*lay) for lay in layers), strict=True)
    return jnp.stack(rbs), jnp.stack(wbs), jnp.stack(his)


def build_segment_call(
    mesh: Any,
    g: Any,
    L: int,
    B: int,
    layout: Any,
    write: bool = True,
    *,
    interpret: bool = False,
    tiles: Tiles | None = None,
    head: bool = False,
    pool_gdn: bool = True,
    fast_scatter: bool = True,
    flat_smalls: bool = False,
    tail: dict[str, Any] | None = None,
    stack_rows: tuple[int, ...] | None = None,
    pre_rows: tuple[int, int] | None = None,
    ckpt_write: bool | None = None,
    row_io: bool = False,
    hc_fp8: bool = False,
) -> tuple[Any, tuple, tuple, tuple]:
    """`(fn, in_specs, out_specs, donate_argnums)` of segment kind `L` at `B` rows.

    `fn(hidden[, attn], *weights[, pool, *meta])`: no `attn` for a head segment
    (`head=True`); `pool` / `meta` when the segment has GDN layers. With
    `pool_gdn` the kernel reads the GDN states from the pool itself; otherwise
    they are gathered into per-layer arrays first. The per-token checkpoints
    are scattered into the (donated) pool after the kernel either way, with
    `qwen38_scatter` (only the changed bytes) or, `fast_scatter=False`, the
    region adapter. `ckpt_write` (default VLLM_TPU_MK_GDN_CKPT_WRITE, with `pool_gdn`):
    the kernel writes them itself where it can (`Qwen38PoolGDN.writes_ckpts`).
    `tail` (`L = 1`, no GDN: the MTP draft tail): `segment_spec(tail=...)`; `fn`
    returns `(residual, greedy tokens [B] int32)`; `hc_fp8`: `segment_spec(hc_fp8=...)`.
    `stack_rows`: `meta` as the staged walk's stacks (see `gdn_blocks`);
    `pre_rows` = `(row0, rows)`: `meta` is `gdn_prep`'s outputs, whose `rows` rows hold
    this call's GDN layers from `row0` on (`prep_rows`; with `pool_gdn`).
    `row_io`: the kernel takes `hidden` and returns the residual at `B` rows
    (`Tiles.row_io`), so no pad before or crop after it.
    `interpret` / `tiles` are for CPU tests.
    """
    R = mesh.size
    has_gdn = head or L > 1
    tiles = segment_tiles(B) if tiles is None else tiles
    if row_io:
        tiles = dataclasses.replace(tiles, row_io=True)
    ex = ExecSpec(
        R=R,
        B=B,
        # Without GDN layers the token grouping is irrelevant (the MTP draft
        # tail can see any row count).
        T=T_VERIFY if has_gdn or B % T_VERIFY == 0 else 1,
        ctx=128,
        tiles=tiles,
        interpret=interpret,
        # VLLM_TPU_MK_SCOPES=N: per-phase named scopes in the kernel (profiling only).
        debug=DebugOptions(scopes=int(os.environ.get("VLLM_TPU_MK_SCOPES", "0") or 0)),
    )
    pool_gdn = pool_gdn and has_gdn
    if ckpt_write is None:
        ckpt_write = envs.VLLM_TPU_MK_GDN_CKPT_WRITE
    spec = qwen38.segment_spec(
        g, R, L=L, head=head, pool_gdn=pool_gdn,
        gdn_prefetch=envs.VLLM_TPU_MK_GDN_STATE_PREFETCH, tail=tail,
        gdn_ckpt_write=pool_gdn and ckpt_write,
        gdn_ids_rows=pre_rows,
        hc_fp8=hc_fp8,
    )
    greedy = None
    if tail is not None:
        from vllm_torchtpu.megakernel.wholestep.tail import TOP, mesh_greedy_tokens

        assert not has_gdn, "the greedy tail is the MTP draft's L=1 segment"
        greedy = mesh_greedy_tokens(mesh, envs.VLLM_TPU_MK_GREEDY_ONESHOT_GATHER)
    fn, _, _, n_w = make_flat_segment_step(
        mesh, spec, ex, extra_outs=(TOP,) if greedy is not None else ()
    )
    # `flat_smalls`: the packer's boundary layout (`smalls_flat`).
    smalls_at = None
    if smalls_flat(flat_smalls, head):
        flat_names = [n for n, c in fn.weight_layout for _ in range(max(c, 1))]
        smalls_at = flat_names.index("smalls") if "smalls" in flat_names else None
    M, NS = ex.M, B // T_VERIFY
    tp, rep = P("tp"), P()

    def padder(rows: int) -> Any:
        return jax.shard_map(
            lambda h: jnp.pad(h, ((0, rows - B), (0, 0))),
            mesh=mesh,
            in_specs=tp,
            out_specs=tp,
            check_vma=False,
        )

    pad, pad_in = padder(M), padder(ex.IO_ROWS)
    unpad = jax.shard_map(
        lambda r: r[:B], mesh=mesh, in_specs=tp, out_specs=tp, check_vma=False
    )
    pos = jnp.zeros((B,), jnp.int32)
    n_lead = 1 if head else 2
    n_gdn = L if head else L - 1
    n_meta = gdn_meta_count(n_gdn, stack_rows, pre_rows) if has_gdn else 0
    if pre_rows is not None:
        assert pool_gdn and pre_rows[0] + n_gdn <= pre_rows[1], (pre_rows, n_gdn)

    gather = jax.shard_map(
        lambda pool, rb, hi: gather_gdn_states(
            pool,
            rb,
            layout=layout,
            T=T_VERIFY,
            has_initial_state=hi,
            interpret=interpret,
        ),
        mesh=mesh,
        in_specs=(tp, rep, rep),
        out_specs=(tp, tp),
        check_vma=False,
    )
    scatter_fn = scatter_gdn_ckpts_fast if fast_scatter else scatter_gdn_ckpts
    scatter = jax.shard_map(
        lambda pool, c, r, wb: scatter_fn(
            pool, c, r, wb, layout=layout, interpret=interpret
        ),
        mesh=mesh,
        in_specs=(tp, tp, tp, rep),
        out_specs=tp,
        check_vma=False,
    )

    def call(*args):
        hidden = args[0]
        attn = None if head else args[1]
        w = args[n_lead : n_lead + n_w]
        if smalls_at is not None:
            w = list(w)
            w[smalls_at] = w[smalls_at].reshape(-1, 1, fn.smalls_width)
            w = tuple(w)
        x = pad_in(hidden)
        named = {} if head else {"qsa_attn": pad(attn)}
        states: tuple = ()
        pool: Any = None
        wb: Any = None
        if has_gdn:
            pool, meta = args[n_lead + n_w], args[n_lead + n_w + 1 :]
            n_blocks = layout.pool_shape[0] // layout.split if CLAMP_BLOCKS else None
            if pre_rows is not None:
                assert meta[0].shape[0] == pre_rows[1], (meta[0].shape, pre_rows)
                rb, wb, hi = given_blocks(meta, write, n_blocks)
            else:
                rb, wb, hi = gdn_blocks(
                    meta, NS, write, n_blocks, stack_rows=stack_rows
                )
            if pool_gdn:  # the kernel's flat block-id tables
                named.update(
                    gdn_pool=pool,
                    gdn_rb=rb.reshape(-1),
                    gdn_hi=hi.astype(jnp.int32).reshape(-1),
                    gdn_wb=wb.reshape(-1),
                )
                if pre_rows is not None:  # the scatter writes this call's rows only
                    wb = wb[pre_rows[0] : pre_rows[0] + n_gdn]
            else:
                states = gather(pool, rb, hi.astype(jnp.bool_))
        xs = tuple(named[k] for k in fn.extra_names)
        outs = fn(pos, x, *xs, *w, *states)
        if greedy is not None:
            return unpad(outs[0]), greedy(outs[1])[:B]
        if not has_gdn:
            return (unpad(outs[0]),)
        if fn.ckpts:
            res, conv_ck, rec_ck = outs
            return unpad(res), scatter(pool, conv_ck, rec_ck, wb)
        # The kernel wrote the checkpoints into the donated pool (interpret mode: into
        # its pool output).
        return unpad(outs[0]), outs[-1] if fn.written else pool

    in_specs = (tp,) * n_lead + (tp,) * n_w
    if has_gdn:
        in_specs += (tp,) + (rep,) * n_meta
        return call, in_specs, (tp, tp), (n_lead + n_w,)
    return call, in_specs, (tp,) if greedy is None else (tp, rep), ()
