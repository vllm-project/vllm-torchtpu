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

from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.core.ops import round_up as rup
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel._core_compat import (
    HIER_AR2D,
    HIER_EXACT_WIDTH,
    make_tiles,
    moe_skip_pad,
    replace_tiles,
    with_moe_tunables,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import qwen38
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38_step import (
    make_flat_segment_step,
)

from .qwen38_gdn_state import gather_gdn_states, scatter_gdn_ckpts
from .qwen38_live_rows import live_rows_for_bucket, live_rows_inputs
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
    (mk/kernel_work/mk-row-slope/report.md, cut C1).
    """
    if B <= 16:
        return 12, 10
    if B <= 48:
        return 6, 10
    return (6, 4) if B <= 64 else (2, 3)


def _safe_valid_rows(qsl: Any, B: int) -> Any:
    """Return active row count `[1] int32` from `query_start_loc`, or `[B]` if empty."""
    shape = getattr(qsl, "shape", ())
    if shape and shape[0] > 0:
        return jnp.clip(qsl[-1], 0, B).reshape(1).astype(jnp.int32)
    return jnp.asarray([B], jnp.int32)


def moe_e7_hier(B: int, default_hier: int) -> int:
    """Resolve E7 MoE collective hierarchy (`HIER_AR2D=6`, `HIER_EXACT_WIDTH=5`)."""
    ar2d_on = bool(envs.VLLM_TPU_MK_MOE_E7 or envs.VLLM_TPU_MK_MOE_AR2D)
    exact_on = bool(envs.VLLM_TPU_MK_MOE_E7 or envs.VLLM_TPU_MK_MOE_EXACT_WIDTH)
    min_tok = int(envs.VLLM_TPU_MK_MOE_AR2D_MIN_TOKENS)
    mr = rup(B, 8)
    ar2d_rows_ok = (
        (mr >= 32 and mr % 16 == 0)
        if envs.VLLM_TPU_MK_MOE_AR2D_ANY16
        else (mr % 64 == 0)
    )
    if (
        ar2d_on
        and min_tok > 0
        and min_tok <= B
        and ar2d_rows_ok
        and HIER_AR2D is not None
    ):
        return HIER_AR2D
    if exact_on and HIER_EXACT_WIDTH is not None:
        return HIER_EXACT_WIDTH
    return default_hier


def segment_tiles(
    B: int, hier: int | None = None, rings: tuple[int, int] | None = None
) -> Tiles:
    """Expert ring on the software-pipelined EP path (e13 in 2 tiles, e2 in 1).

    Ring depths follow `ring_depths`; the bank sizes (hence every weight's
    tiling) are the same for all buckets. `hier=2` by default (C1: lower
    all-reduce growth per row, frees VMEM for the expert ring).
    """
    nbe, nbd = rings or DEFAULT_RINGS or ring_depths(B)
    h = moe_e7_hier(B, DEFAULT_HIER) if hier is None else hier
    skip_pad = bool(envs.VLLM_TPU_MK_MOE_E7 or envs.VLLM_TPU_MK_MOE_SKIP_PAD)
    exact_width = bool(envs.VLLM_TPU_MK_MOE_E7 or envs.VLLM_TPU_MK_MOE_EXACT_WIDTH)
    moe_cfg: dict[str, Any] = {
        "pipe_ep": PIPE_EP,
        "moe_unroll": True,
        "skip_pad": skip_pad,
        "exact_width": exact_width,
    }
    if envs.VLLM_TPU_MK_MOE_DIRECT_STORE:
        moe_cfg["r2_direct_store"] = True
    if envs.VLLM_TPU_MK_MOE_TOPK_LANES:
        moe_cfg["topk_lanes"] = True
    if envs.VLLM_TPU_MK_MOE_LOCAL_WN:
        moe_cfg["local_wn"] = True
    if envs.VLLM_TPU_MK_MOE_EP_OVERLAP:
        moe_cfg["ep_early_e2"] = True
        moe_cfg["moe_group_rows"] = 64
    sparse_max_b = (
        32
        if bool(
            getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST", False)
            or getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST", False)
            or getattr(envs, "VLLM_TPU_MK_ROW52_MOE", False)
        )
        else 16
    )
    if (
        getattr(envs, "VLLM_TPU_MK_SMALL_BATCH_SPARSE_MOE", False)
        and int(B) <= sparse_max_b
        and "fp4" not in (qwen38.moe_weight_dtypes() or {}).values()
    ):
        if not bool(getattr(envs, "VLLM_TPU_MK_KERN_ROUTE_VEC", False)):
            moe_cfg["dedup_vec"] = True
        moe_cfg["local_wn"] = True
        moe_cfg["small_batch_sparse"] = True
    modules: dict[str, dict[str, Any]] = {"moe": moe_cfg}
    gdn_cfg: dict[str, Any] = {}
    if envs.VLLM_TPU_MK_GDN_VEC_REC:
        gdn_cfg["vec_rec"] = True
    if getattr(envs, "VLLM_TPU_MK_GDN_VEC_SMALL", False):
        gdn_cfg["vec_small"] = True
    if gdn_cfg:
        modules["gdn"] = gdn_cfg
    mb8 = 2 if (getattr(envs, "VLLM_TPU_MK_SMALL_BATCH_MB8", False) and B <= 8) else 0
    return make_tiles(
        ebank=2 << 20,
        nbe=nbe,
        nbd=nbd,
        vmem_mib=62,
        hier=h,
        mb8=mb8,
        ar2d_any16=bool(envs.VLLM_TPU_MK_MOE_AR2D_ANY16),
        ar2d_single_slot=bool(envs.VLLM_TPU_MK_AR2D_SINGLE_SLOT),
        xlayer_prefetch=bool(envs.VLLM_TPU_MK_XLAYER_PREFETCH),
        modules=modules,
    )


# VLLM_TPU_MK_BUCKET_TUNE: knob overrides per row bucket (core `Tiles` fields or
# `<module>.<field>` tunables), measured with tpu_bench_wholestep_call.
# rel_fetch (trace-time-decoded dense refills; exact): bitwise at b4/b8/b16,
# 3.84 -> 3.67 / 4.11 -> 3.95 / 5.33 -> 5.14 ms per call; b24 6.46 -> 6.27, b32
# 7.32 -> 7.19 ms. moe.topk_lanes (Batcher top-k on lanes instead of ten cross-lane
# max reductions; the keys are distinct, so the same picks): output hashes identical,
# -16/-19/-18/-18/-15/-14 us at b4/b8/b16/b24/b32/b48, b64 within noise.
BUCKET_TUNE: dict[int, dict[str, Any]] = {
    4: {"rel_fetch": True, "moe.topk_lanes": True},
    8: {"rel_fetch": True, "moe.topk_lanes": True},
    16: {"rel_fetch": True, "moe.topk_lanes": True},
    24: {"rel_fetch": True, "moe.topk_lanes": True},
    32: {"rel_fetch": True, "moe.topk_lanes": True},
    48: {"moe.topk_lanes": True},
}
# VLLM_TPU_MK_BUCKET_TUNE_WIDE (with BUCKET_TUNE): rel_fetch at these buckets too
# (exos c32 served env: b48 -266/-245, b64 -104/-105 us per call at ctx 20K/50K,
# output hash identical).
BUCKET_TUNE_WIDE_ROWS = (48, 64)


def bucket_tune(t: Tiles, B: int) -> Tiles:
    """`t` with the `B`-row bucket's `BUCKET_TUNE` overrides (VLLM_TPU_MK_BUCKET_TUNE,
    plus VLLM_TPU_MK_BUCKET_TUNE_WIDE's); `t` unchanged when the knob is off."""
    if not envs.VLLM_TPU_MK_BUCKET_TUNE:
        return t
    over = dict(BUCKET_TUNE.get(int(B), {}))
    if envs.VLLM_TPU_MK_BUCKET_TUNE_WIDE and int(B) in BUCKET_TUNE_WIDE_ROWS:
        over["rel_fetch"] = True
    core = {k: v for k, v in over.items() if "." not in k}
    if core:
        t = replace_tiles(t, **core)
    moe = {k.split(".", 1)[1]: v for k, v in over.items() if k.startswith("moe.")}
    if moe:
        t = with_moe_tunables(t, **moe)
    return t


def _row52_any_enabled() -> bool:
    return bool(
        getattr(envs, "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER", False)
    )


def head_segment_tiles(B: int) -> Tiles:
    """Resolve `Tiles` for `head=True` (`L=0..2`) without mutating `wholestep_tiles`.

    Under `VLLM_TPU_MK_WHOLESTEP_ROW52_FAST` / `ROW52B_FAST` (`B <= 32`), propagates
    active `GDN_INK` `rel_fetch`, `scratch_alias`, and (`B > 16`) `row_bucket` while
    preserving `hier` (`0-ULP`). With `VLLM_TPU_MK_BUCKET_TUNE` the head calls take the
    bucket's exact `BUCKET_TUNE` knobs, as the whole-step call does.
    """
    t = bucket_tune(segment_tiles(B), B)
    if not _row52_any_enabled() or B > 32:
        return t
    upd: dict[str, Any] = {}
    gdn_ink = str(envs.VLLM_TPU_MK_GDN_INK or "0").strip()
    if (envs.VLLM_TPU_MK_REL_FETCH_LARGE and B >= 48) or (
        gdn_ink.isdigit() and bool(int(gdn_ink) & 2)
    ):
        upd["rel_fetch"] = True
    if envs.VLLM_TPU_MK_SCRATCH_ALIAS:
        upd["scratch_alias"] = True
    if upd:
        t = replace_tiles(t, **upd)
    if B > 16 and envs.VLLM_TPU_MK_ROW_BUCKET:
        t = with_moe_tunables(t, row_bucket=True)
    return t


# Per GDN layer: state ids, slot read offsets, ckpt ids, query start loc, seq lens
GDN_META = 5


def _fit(x: Any, n: int) -> Any:
    """First `n` rows of `x`, zero-padded when the runner's array is shorter."""

    x = x[:n]
    if x.shape[0] < n:
        x = jnp.pad(x, ((0, n - x.shape[0]),) + ((0, 0),) * (x.ndim - 1))
    return x


def gdn_blocks(
    meta: Any, NS: int, write: bool, n_blocks: int | None = None
) -> tuple[Any, Any, Any]:
    """`(read [NL,NS], write [NL,NS,T], has_state [NL,NS])` block ids from GDN metadata.

    Requests past the live ones (and every write when `write` is False) point
    at the null block 0; with `n_blocks`, so does any id outside `[0, n_blocks)`.
    """

    def inside(x):
        return x if n_blocks is None else jnp.where((x >= 0) & (x < n_blocks), x, 0)

    def one(idx, ck, qsl, seq):  # idx: this layer's `off[st]`
        ck = _fit(ck[:, :T_VERIFY], NS)
        qsl = _fit(qsl, NS + 1)
        q_len = qsl[1:] - qsl[:-1]
        live = q_len > 0
        # `ck[q, idx[q]]` (idx: the read offset, in [0, T_VERIFY)) as selects, not a
        # gather.
        rb = ck[:, 0]
        for c in range(1, ck.shape[1]):
            rb = jnp.where(idx >= c, ck[:, c], rb)
        return (
            inside(jnp.where(live, rb, 0)),
            inside(jnp.where(live[:, None] & write, ck, 0)),
            live & ((_fit(seq, NS) - q_len) > 0),
        )

    metas = [meta[i : i + GDN_META] for i in range(0, len(meta), GDN_META)]
    if (
        (
            envs.VLLM_TPU_MK_WHOLE_BATCHED_INPUTS
            or envs.VLLM_TPU_MK_SCATTER_DUAL_CORE
        )
        and len(metas) > 1
        and all(
            (x.shape, x.dtype) == (y.shape, y.dtype)
            for lay in metas
            for x, y in zip(lay, metas[0], strict=True)
        )
    ):
        # One vmapped pass instead of ~8 small ops per GDN layer (33 in the whole step).
        # The slot-offset table is the runner's one `mamba_slot_read_offsets` (indexed
        # by
        # physical slot, the same tensor in every mamba group's metadata), so all
        # layers'
        # offsets come from one vector gather: per-layer `off[st]` lowered to scalar
        # dynamic slices, two vector->scalar stalls of ~34 us per step (bench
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
    gdn_shared: bool = False,
    defer_scatter: bool = False,
    tail: dict[str, Any] | None = None,
) -> tuple[Any, tuple, tuple, tuple]:
    """`(fn, in_specs, out_specs, donate_argnums)` of segment kind `L` at `B` rows.

    `fn(hidden[, attn], *weights[, pool, *meta])`: no `attn` for a head segment
    (`head=True`); `pool` / `meta` when the segment has GDN layers. With
    `pool_gdn` the kernel reads the GDN states from the pool itself; otherwise
    they are gathered into per-layer arrays first. The per-token checkpoints
    are scattered into the (donated) pool after the kernel either way, with
    `qwen38_scatter` (only the changed bytes) or, `fast_scatter=False`, the
    region adapter.
    `tail` (`L = 1`, no GDN: the MTP draft tail): `segment_spec(tail=...)`; `fn`
    returns `(residual, greedy tokens [B] int32)`.
    `interpret` / `tiles` are for CPU tests.
    """
    R = mesh.size
    has_gdn = head or L > 1
    row52_any = _row52_any_enabled()
    resolved_tiles = (
        (head_segment_tiles(B) if head else segment_tiles(B))
        if tiles is None
        else tiles
    )
    live_rows = (
        live_rows_for_bucket(B)
        if (head and has_gdn and row52_any and 8 <= B <= 32)
        else 0
    )
    ex = ExecSpec(
        R=R,
        B=B,
        # Without GDN layers the token grouping is irrelevant (the MTP draft
        # tail can see any row count).
        T=T_VERIFY if has_gdn or B % T_VERIFY == 0 else 1,
        ctx=128,
        tiles=resolved_tiles,
        interpret=interpret,
        live_rows=live_rows,
    )
    pool_gdn = pool_gdn and has_gdn
    skip_pad = moe_skip_pad(ex)
    spec = qwen38.segment_spec(
        g,
        R,
        L=L,
        head=head,
        pool_gdn=pool_gdn,
        gdn_prefetch=envs.VLLM_TPU_MK_GDN_STATE_PREFETCH,
        **({"tail": tail} if tail is not None else {}),
    )
    greedy = None
    if tail is not None:  # the MTP draft tail's final mixer, lm_head and greedy pick
        from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.tail import (  # noqa: E501
            TOP,
            mesh_greedy_tokens,
        )

        assert not has_gdn, "the greedy tail is the MTP draft's L=1 segment"
        greedy = mesh_greedy_tokens(mesh)
        fn, _, _, n_w = make_flat_segment_step(mesh, spec, ex, extra_outs=(TOP,))
    else:
        fn, _, _, n_w = make_flat_segment_step(mesh, spec, ex)
    # `flat_smalls`: the packer passed "smalls" as `[L * S / 128, 128]` (no
    # size-1 tiling dim, so torch_tpu does not re-lay it out on every call).
    smalls_at = None
    if flat_smalls:
        flat_names = [n for n, c in fn.weight_layout for _ in range(max(c, 1))]
        smalls_at = flat_names.index("smalls") if "smalls" in flat_names else None
    M, NS = ex.M, B // T_VERIFY
    tp, rep = P("tp"), P()
    pad = jax.shard_map(
        lambda h: jnp.pad(h, ((0, M - B), (0, 0))),
        mesh=mesh,
        in_specs=tp,
        out_specs=tp,
        check_vma=False,
    )
    unpad = jax.shard_map(
        lambda r: r[:B], mesh=mesh, in_specs=tp, out_specs=tp, check_vma=False
    )
    pack_conv_defer = jax.shard_map(
        lambda c: c.reshape(c.shape[0], B, 2, c.shape[-1]),
        mesh=mesh,
        in_specs=tp,
        out_specs=tp,
        check_vma=False,
    )
    pos = jnp.zeros((B,), jnp.int32)
    n_lead = 1 if head else 2
    n_gdn = (L if head else L - 1) if has_gdn else 0
    use_gdn_shared = bool(gdn_shared and has_gdn and n_gdn >= 2)
    n_meta = (
        (GDN_SHARED + 2 * n_gdn)
        if use_gdn_shared
        else (GDN_META * n_gdn if has_gdn else 0)
    )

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
        x = pad(hidden)
        named = {} if head else {"qsa_attn": pad(attn)}
        states: tuple = ()
        pool: Any = None
        wb: Any = None
        if has_gdn:
            pool, meta = args[n_lead + n_w], args[n_lead + n_w + 1 :]
            clamp_n = (
                layout.pool_shape[0] // layout.split if CLAMP_BLOCKS else None
            )
            if use_gdn_shared:
                off, qsl, seq = meta[:GDN_SHARED]
                sts = meta[GDN_SHARED : GDN_SHARED + n_gdn]
                cks = meta[GDN_SHARED + n_gdn : GDN_SHARED + 2 * n_gdn]
                rb, wb, hi = gdn_blocks_shared(
                    off, qsl, seq, sts, cks, NS, write, clamp_n
                )
            else:
                qsl = meta[3]
                rb, wb, hi = gdn_blocks(meta, NS, write, clamp_n)
            if pool_gdn:
                named.update(gdn_pool=pool, gdn_rb=rb, gdn_hi=hi.astype(jnp.int32))
            else:
                states = gather(pool, rb, hi)
            named.update(live_rows_inputs(ex, qsl, NS, T_VERIFY))
            if skip_pad:
                named["moe_valid_rows"] = _safe_valid_rows(qsl, B)
        elif skip_pad:
            named["moe_valid_rows"] = jnp.asarray([B], jnp.int32)
        xs = tuple(named[k] for k in fn.extra_names)
        outs = fn(pos, x, *xs, *w, *states)
        if greedy is not None:
            return unpad(outs[0]), greedy(outs[1])[:B]
        if not has_gdn:
            return (unpad(outs[0]),)
        res, conv_ck, rec_ck = outs
        if defer_scatter:
            # Flatten request dim `NS = B // 4` into `B` (`>= 4 >= 2`) across the
            # Torch custom-op boundary so PyTorch's 0/1 ShapeEnv never guards
            # `B // 4 == 1` when tracing at the 4-row bucket.
            conv_b = pack_conv_defer(conv_ck)
            wb_b = wb.astype(jnp.int32).reshape(wb.shape[0], B)
            return unpad(res), conv_b, rec_ck, wb_b
        return unpad(res), scatter(pool, conv_ck, rec_ck, wb)

    in_specs = (tp,) * n_lead + (tp,) * n_w
    if has_gdn:
        in_specs += (tp,) + (rep,) * n_meta
        if defer_scatter:
            return call, in_specs, (tp, tp, tp, rep), ()
        return call, in_specs, (tp, tp), (n_lead + n_w,)
    return call, in_specs, (tp,) if greedy is None else (tp, rep), ()


GDN_SHARED = 3  # read offsets, query start loc, seq lens: shared across GDN layers


def _fit_requests(x: Any, n: int) -> Any:
    """`_fit` along axis 1 (the request axis of stacked `[NL, rows, ...]` ids)."""
    x = x[:, :n]
    if x.shape[1] < n:
        x = jnp.pad(x, ((0, 0), (0, n - x.shape[1])) + ((0, 0),) * (x.ndim - 2))
    return x


def gdn_blocks_shared(
    off: Any,
    qsl: Any,
    seq: Any,
    sts: Any,
    cks: Any,
    NS: int,
    write: bool,
    n_blocks: int | None = None,
) -> tuple[Any, Any, Any]:
    """`gdn_blocks` for `len(sts)` layers sharing `off` / `qsl` / `seq`."""
    assert len(sts) == len(cks) > 0, (len(sts), len(cks))

    def inside(x: Any) -> Any:
        return x if n_blocks is None else jnp.where((x >= 0) & (x < n_blocks), x, 0)

    if (
        len({tuple(s.shape) for s in sts}) == 1
        and len({tuple(c.shape) for c in cks}) == 1
    ):
        st = _fit_requests(jnp.stack(sts), NS)
        ck = _fit_requests(jnp.stack(cks)[:, :, :T_VERIFY], NS)
    else:
        st = jnp.stack([_fit(s, NS) for s in sts])
        ck = jnp.stack([_fit(c[:, :T_VERIFY], NS) for c in cks])
    qsl = _fit(qsl, NS + 1)
    q_len = qsl[1:] - qsl[:-1]
    live = q_len > 0
    rb = jnp.take_along_axis(ck, off[st][:, :, None], axis=2)[:, :, 0]
    rb = inside(jnp.where(live[None, :], rb, 0))
    wb = inside(jnp.where(live[None, :, None] & write, ck, 0))
    hi = live & ((_fit(seq, NS) - q_len) > 0)
    return rb, wb, jnp.broadcast_to(hi[None, :], rb.shape)


def gdn_blocks_stacked(
    off: Any,
    qsl: Any,
    seq: Any,
    st_stack: Any,
    ck_stack: Any,
    stack_rows: tuple[int, ...],
    NS: int,
    write: bool,
    n_blocks: int | None = None,
) -> tuple[Any, Any, Any]:
    """`gdn_blocks_shared` from pre-stacked `[G, rows, ...]` state/ckpt buffers."""
    n_lay = len(stack_rows)
    assert n_lay > 0, stack_rows

    def inside(x: Any) -> Any:
        return x if n_blocks is None else jnp.where((x >= 0) & (x < n_blocks), x, 0)

    r0 = int(stack_rows[0])
    if int(st_stack.shape[0]) == n_lay and int(ck_stack.shape[0]) == n_lay:
        st_raw = st_stack
        ck_raw = ck_stack
    elif stack_rows == tuple(range(r0, r0 + n_lay)):
        st_raw = st_stack[r0 : r0 + n_lay]
        ck_raw = ck_stack[r0 : r0 + n_lay]
    else:
        idx = jnp.asarray(stack_rows, jnp.int32)
        st_raw = st_stack[idx]
        ck_raw = ck_stack[idx]
    st = _fit_requests(st_raw.astype(jnp.int32), NS)
    ck = _fit_requests(ck_raw[:, :, :T_VERIFY].astype(jnp.int32), NS)
    qsl = _fit(qsl, NS + 1)
    q_len = qsl[1:] - qsl[:-1]
    live = q_len > 0
    rb = jnp.take_along_axis(ck, off[st][:, :, None], axis=2)[:, :, 0]
    rb = inside(jnp.where(live[None, :], rb, 0))
    wb = inside(jnp.where(live[None, :, None] & write, ck, 0))
    hi = live & ((_fit(seq, NS) - q_len) > 0)
    return rb, wb, jnp.broadcast_to(hi[None, :], rb.shape)
