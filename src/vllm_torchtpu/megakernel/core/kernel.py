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
"""Generic slot-driven megakernel builder (`KernelContext`, `build`, `make_step`)."""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from . import token_io as tio_mod
from .collectives import AllReduceRing
from .dma import pool_alias
from .dma.stream import TwoRing
from .dma.vmem import CorePlan, build_scratch, fit_default_tiles
from .errors import MegakernelConfigError
from .exec_spec import ExecSpec
from .ops import BF16, F32, I32, rmsnorm
from .planner import (
    extra_inputs,
    kernel_out_shapes,
    state_shapes,
    weight_shapes,
)
from .pool.config import POOL_STATE_NAME, cache_exec
from .spec import ModelSpec, SwitchSlot

logger = logging.getLogger(__name__)
ABLATIONS = ("dense", "experts", "kv", "gdn_state", "attn", "gdn", "comm")


@dataclass
class KernelContext:
    """In-kernel execution context passed to `Module` methods."""

    g: Any
    ex: ExecSpec
    core_plan: CorePlan
    pos_ref: Any
    hid_ref: Any
    W: dict[str, Any]
    ST: dict[str, Any]
    O: dict[str, Any]  # noqa: E741
    out_ref: Any
    extra: dict[str, Any]  # `Module.extra_inputs` refs by name
    scr: dict[str, Any]
    me: Any
    live: Any
    stream: TwoRing
    comm: AllReduceRing
    skip: frozenset[str]
    sc: Any
    norm_x: Any = None
    raw_refs: Any = None
    xlayer_prefetch: Any = None
    rope_pos: Any = None  # SMEM `[B]` RoPE positions (token step I/O)

    def module_params(self, name: str) -> Any:
        """Return the build-time parameters computed by `Module.plan_params`."""
        return self.core_plan.module(name)

    def sm(self, slot: Any, name: str, width: int | None = None) -> Any:
        """Read `[1, width]` slice `name` from double-buffered `scr['sm'][slot]`."""
        o, w = self.core_plan.stream.lay[name]
        n = w if width is None else width
        return self.scr["sm"][slot, :, o : o + n]

    def apply_input_norm(self, norm_field: str | None, slot: Any) -> None:
        """Normalize `scr['res']` with `sm[slot, norm_field]` into `scr['xb']`."""
        if norm_field is None:
            self.norm_x = None
            return
        sc_name = "norm_in" if norm_field == "in_norm" else norm_field
        with self.sc(sc_name):
            x = rmsnorm(
                self.scr["res"][...],
                self.sm(slot, norm_field),
                self.g.eps,
                zero_centered=bool(self.g.zero_centered_norm),
            )
            self.scr["xb"][...] = x.astype(BF16)
            self.norm_x = x


def is_tupled_weight(wsh_entry: Any) -> bool:
    """Return True if a `wshape[k]` entry describes a per-layer weight tuple."""
    return isinstance(wsh_entry, tuple) and hasattr(wsh_entry[0], "shape")


def build(
    model_spec: ModelSpec,
    ex: ExecSpec,
) -> tuple[Any, dict[str, Any]]:
    """Build the Pallas megakernel `(call, info)` from `model_spec` and `ex`.

    `ex.tiles=None` selects the default tiles fitted to the model's VMEM budget
    (`vmem.fit_default_tiles`); `info["exec"]` is the `ExecSpec` actually built.
    """
    g = model_spec.config
    g.check(ex)
    ex = fit_default_tiles(model_spec, ex)
    skip = ex.skip
    assert set(skip) <= set(ABLATIONS), skip
    tiles = ex.resolve_tiles(g)
    scopes_lvl = int(ex.scopes)

    def sc(name: str, level: int = 2):
        return (
            jax.named_scope(name) if scopes_lvl >= level else contextlib.nullcontext()
        )

    def mod_sc(mod: Any, phase: str):
        return sc(f"{mod.name}/{phase}", 1)

    core_plan, scratch = build_scratch(model_spec, ex)
    p = core_plan.plan
    sp = core_plan.stream
    cp = core_plan.comm
    s_names = list(scratch.keys())

    w_names = p.w_names
    st_names = p.s_names
    o_names = p.o_names
    n_w, n_s = len(w_names), len(st_names)
    modules = model_spec.all_modules()
    extras = extra_inputs(model_spec, ex)
    x_names = [x.name for x in extras]
    tio = tio_mod.token_io(ex)

    # `tiles.hbm_io` needs output rows == activation rows (no zero tail to write).
    if tiles.hbm_io and ex.MB != ex.M:
        raise MegakernelConfigError(
            f"Tiles.hbm_io=True requires MB == M, got MB={ex.MB}, M={ex.M}"
        )
    if tiles.io_chunk < 0:
        raise MegakernelConfigError(
            f"Tiles.io_chunk must be non-negative, got {tiles.io_chunk}"
        )
    if tiles.io_chunk and ex.MB % tiles.io_chunk != 0:
        logger.warning(
            "Tiles.io_chunk=%d does not divide MB=%d; falling back to io_chunk=%d",
            tiles.io_chunk,
            ex.MB,
            ex.MB,
        )
        io_c = ex.MB
    else:
        io_c = tiles.io_chunk or ex.MB
    io_chunks = [(r0, io_c) for r0 in range(0, ex.MB, io_c)]

    def kernel(*refs):
        pos_ref, hid_ref = refs[:2]
        W = dict(zip(w_names, refs[2 : 2 + n_w]))
        ST = dict(zip(st_names, refs[2 + n_w : 2 + n_w + n_s]))
        k_ = 2 + n_w + n_s
        extra = dict(zip(x_names, refs[k_ : k_ + len(x_names)]))
        k_ += len(x_names)
        seq_ref = None
        if tio is not None:
            seq_ref = refs[k_]
            k_ += 1
        O = dict(zip(o_names, refs[k_ : k_ + len(o_names)]))  # noqa: E741
        out_ref = O[o_names[0]]
        scr = dict(zip(s_names, refs[k_ + len(o_names) :]))
        for _aname, _pkey, _roff, _nr, _ash, _adt in core_plan.scratch_aliases:
            scr[_aname] = pool_alias.view(scr[_pkey].at[pl.ds(_roff, _nr)], _ash, _adt)
        # The step tensors as the runner passes them; the modules read the
        # staged KV indices and page-table rows.
        tio_refs = None
        if tio is not None:
            tio_refs = (pos_ref, hid_ref, ST["page_table"], seq_ref)
            pos_ref, ST["page_table"] = scr["tio_kv"], scr["tio_pt"]
        pool_key = POOL_STATE_NAME
        raw_refs = (
            (O[pool_key] if bool(ex.interpret) else ST[pool_key])
            if cache_exec(ex).FUSED
            else (ST.get(pool_key) if cache_exec(ex).paged_kv else None)
        )

        me = lax.axis_index("tp").astype(I32)
        row_m = lax.broadcasted_iota(I32, (ex.MB, 1), 0)
        live = row_m < ex.B

        stream = TwoRing(sp, W, scr, interpret=bool(ex.interpret), skip=skip, sc=sc)
        comm = AllReduceRing(cp, scr, me, skip=skip, sc=sc)
        xlayer_on = (
            bool(tiles.xlayer_prefetch)
            and g.L > 1
            and not skip
            and any(
                m.emits_xlayer_prefetch
                for sl in model_spec.layer_type.slots
                for m in (sl.active_branches if isinstance(sl, SwitchSlot) else (sl,))
            )
        )

        def _xlayer_prefetch(_caller_ctx: Any, l: Any) -> None:  # noqa: E741
            slot0 = model_spec.layer_type.slots[0]

            @pl.when(l + 1 < g.L)
            def _():
                nl = l + 1
                with sc("xlayer_prefetch", 2):
                    if isinstance(slot0, SwitchSlot):
                        active = slot0.active_branches
                        if len(active) == 1:
                            active[0].prefetch_next_for(ctx, nl)
                        elif len(active) == 2:
                            c0 = slot0.active_counts[0]
                            is_b1 = (nl % slot0.period) >= c0
                            b0, b1 = active[0], active[1]

                            @pl.when(is_b1)
                            def _():
                                b1.prefetch_next_for(ctx, nl)

                            @pl.when(jnp.logical_not(is_b1))
                            def _():
                                b0.prefetch_next_for(ctx, nl)
                    else:
                        slot0.prefetch_next_for(ctx, nl)

        ctx = KernelContext(
            g=g,
            ex=ex,
            core_plan=core_plan,
            pos_ref=pos_ref,
            hid_ref=hid_ref,
            W=W,
            ST=ST,
            O=O,
            out_ref=out_ref,
            extra=extra,
            scr=scr,
            me=me,
            live=live,
            stream=stream,
            comm=comm,
            skip=skip,
            sc=sc,
            raw_refs=raw_refs,
            xlayer_prefetch=_xlayer_prefetch if xlayer_on else None,
            rope_pos=scr["tio_rpos"] if tio is not None else None,
        )

        def _emit_mod(mod: Any, lyr: Any, slot: Any) -> Any:
            with mod_sc(mod, "emit"):
                if scopes_lvl >= 1 and not ex.interpret:
                    pltpu.trace_value("layer", lyr)
                return mod.emit(ctx, lyr, slot)

        # ------------------------------ layer loop ------------------------------
        def layer(l, carry):  # noqa: E741
            slot = l % 2
            first = l == 0
            with sc("smalls_sync"):
                pltpu.make_async_copy(
                    W["smalls"].at[0], scr["sm"].at[slot], scr["sm_sem"].at[slot]
                ).wait()

                @pl.when(l + 1 < g.L)
                def _():
                    pltpu.make_async_copy(
                        W["smalls"].at[l + 1],
                        scr["sm"].at[1 - slot],
                        scr["sm_sem"].at[1 - slot],
                    ).start()

            for m in modules:
                with mod_sc(m, "on_layer_start"):
                    m.on_layer_start(ctx, l, slot)

            stream.begin_layer(l)
            # With one AR slot per layer, alternate slots by layer parity so
            # layer l+1's remote copy cannot overwrite a peer's recv buffer
            # while that peer is still reading layer l.
            ar_parity = (
                sum(1 for a in p.slot_ar_index if a is not None) == 1
                and ex.R > 1
                and g.L > 1
            )
            ar_first = (l < 2) if ar_parity else first

            for slot_entry, ar_slot in zip(
                model_spec.layer_type.slots, p.slot_ar_index
            ):
                eff_ar = slot if (ar_slot is not None and ar_parity) else ar_slot
                if isinstance(slot_entry, SwitchSlot):
                    active = slot_entry.active_branches
                    norm_names = {m.input_norm for m in active}
                    assert len(norm_names) == 1, norm_names
                    ctx.apply_input_norm(active[0].input_norm, slot)
                    if len(active) == 1:
                        part = _emit_mod(active[0], l, slot)
                        if eff_ar is not None:
                            comm.add_residual(comm.allreduce(eff_ar, part, ar_first))
                    elif len(active) == 2:
                        c0 = slot_entry.active_counts[0]
                        is_b1 = (l % slot_entry.period) >= c0
                        m0, m1 = active[0], active[1]

                        # Emit allreduce + add_residual inside each branch so
                        # the lowered `scf.if` yields `()` instead of returning
                        # a `vector<MBxHxf32>` tensor across the branch boundary
                        # (which would keep 64 VRegs live across `scf.if`).
                        def _emit_branch(mod, eff_ar=eff_ar):
                            part = _emit_mod(mod, l, slot)
                            if eff_ar is not None:
                                comm.add_residual(
                                    comm.allreduce(eff_ar, part, ar_first)
                                )

                        stream.cond_branches(
                            is_b1,
                            lambda m1=m1: _emit_branch(m1),
                            lambda m0=m0: _emit_branch(m0),
                            true_branch=1,
                            false_branch=0,
                        )
                    else:
                        raise NotImplementedError(
                            f"SwitchSlot with {len(active)} > 2 active branches "
                            "not yet supported"
                        )
                else:
                    ctx.apply_input_norm(slot_entry.input_norm, slot)
                    part = _emit_mod(slot_entry, l, slot)
                    if eff_ar is not None:
                        comm.add_residual(comm.allreduce(eff_ar, part, ar_first))

            return carry

        # ------------------------------ step prologue ------------------------------
        if tio is not None:
            assert tio_refs is not None
            tio_mod.stage_inputs(ctx, *tio_refs)

            def _issue_head(j, bank):
                pltpu.make_async_copy(
                    W[tio_mod.HEAD_WEIGHT].at[j],
                    stream.dview(tio_mod.HEAD_KIND, bank),
                    scr["dsem"].at[bank],
                ).start()

            stream.add_tail_segment(tio.n_tiles, _issue_head)
        # Module prologues first: they may add a runtime segment to the stream.
        for m in modules:
            with mod_sc(m, "prologue"):
                m.prologue(ctx)
        for i in range(sp.NBD):
            stream.fetch(jnp.int32(i))
        pltpu.make_async_copy(
            W["smalls"].at[0], scr["sm"].at[0], scr["sm_sem"].at[0]
        ).start()

        if ex.R > 1:
            barrier = pltpu.get_barrier_semaphore()
            for off in range(1, ex.R):
                pl.semaphore_signal(
                    barrier,
                    1,
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(barrier, ex.R - 1)

        if tio is not None:
            # Slot 1: layer 0's first all-reduce is on slot 0, so no rank can
            # write slot 1 again before every rank has read this one.
            tio_mod.embed(ctx, W[tio_mod.EMBED_WEIGHT], ar_slot=1)
        else:
            if tiles.hbm_io:
                # Hidden input in HBM: stage through `xb` (free until layer 0).
                hio = pltpu.make_async_copy(
                    hid_ref.at[pl.ds(0, ex.MB)], scr["xb"], scr["hio_sem"]
                )
                hio.start()
                hio.wait()
                hid_src = scr["xb"]
            else:
                hid_src = hid_ref
            if tiles.io_chunk:
                for r0, c in io_chunks:
                    rows = lax.broadcasted_iota(I32, (c, 1), 0) + r0
                    scr["res"][r0 : r0 + c] = jnp.where(
                        rows < ex.B, hid_src[r0 : r0 + c].astype(F32), 0.0
                    )
            else:
                scr["res"][...] = jnp.where(live, hid_src[: ex.MB].astype(F32), 0.0)
        scr["mix"][...] = jnp.zeros(scr["mix"].shape, F32)
        for m in modules:
            with mod_sc(m, "init_buffers"):
                m.init_buffers(ctx)

        lax.fori_loop(0, g.L, layer, 0)

        # ------------------------------ step epilogue ------------------------------
        comm.drain_sends()
        for m in modules:
            with mod_sc(m, "epilogue"):
                m.epilogue(ctx)

        fn_cp = pltpu.make_async_copy(W["final_norm"], scr["fn"], scr["fn_sem"])
        fn_cp.start()
        fn_cp.wait()
        if tio is not None:
            normed = rmsnorm(
                scr["res"][...],
                scr["fn"][...],
                g.eps,
                zero_centered=bool(g.zero_centered_norm),
            ).astype(BF16)
            tio_mod.head(ctx, normed, out_ref)
            return
        # hbm_io: final norm goes to `xb` (free after module epilogues), then one DMA.
        dst = scr["xb"] if tiles.hbm_io else out_ref
        for r0, c in io_chunks:
            dst[r0 : r0 + c] = rmsnorm(
                scr["res"][r0 : r0 + c],
                scr["fn"][...],
                g.eps,
                zero_centered=bool(g.zero_centered_norm),
            ).astype(BF16)
        if tiles.hbm_io:
            hio = pltpu.make_async_copy(
                scr["xb"], out_ref.at[pl.ds(0, ex.MB)], scr["hio_sem"]
            )
            hio.start()
            hio.wait()
        elif ex.MB < ex.M:
            out_ref[ex.MB :] = jnp.zeros((ex.M - ex.MB, g.H), BF16)

    wsh = weight_shapes(model_spec, ex, p)
    ssh = state_shapes(model_spec, ex, p)
    osh = kernel_out_shapes(model_spec, ex, p)

    def _mem_space(ms_name: str):
        if ms_name == "smem":
            return pltpu.SMEM
        if ms_name == "vmem":
            return pltpu.VMEM
        return pltpu.HBM

    w_specs = [
        tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in wsh[k])
        if is_tupled_weight(wsh[k])
        else pl.BlockSpec(memory_space=pltpu.HBM)
        for k in w_names
    ]
    s_specs = [
        tuple(
            pl.BlockSpec(memory_space=_mem_space(p.state_decls[k].memory_space))
            for _ in ssh[k]
        )
        if p.state_decls[k].tupled
        else pl.BlockSpec(
            memory_space=pltpu.HBM
            if tio is not None and k == "page_table"
            else _mem_space(p.state_decls[k].memory_space)
        )
        for k in st_names
    ]
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    # Token step I/O: `(input_ids, positions, ..., block_tables, ..., seq_lens)`
    # as the runner holds them, read in-kernel (`token_io.stage_inputs`).
    io_space = pltpu.HBM if tiles.hbm_io else pltpu.VMEM
    head_specs = (
        [hbm, hbm]
        if tio is not None
        else [
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=io_space),
        ]
    )
    in_specs = (
        head_specs
        + w_specs
        + s_specs
        + [pl.BlockSpec(memory_space=_mem_space(x.memory_space)) for x in extras]
        + ([hbm] if tio is not None else [])
    )
    out_shape = [
        tuple(jax.ShapeDtypeStruct(s.shape, s.dtype) for s in osh[k])
        if (k != o_names[0] and p.output_decls[k].tupled)
        else jax.ShapeDtypeStruct(*osh[k])
        for k in o_names
    ]
    out_specs = [
        pl.BlockSpec(memory_space=pltpu.SMEM if tio is not None else io_space)
        if k == o_names[0]
        else tuple(
            pl.BlockSpec(memory_space=_mem_space(p.output_decls[k].memory_space))
            for _ in osh[k]
        )
        if p.output_decls[k].tupled
        else pl.BlockSpec(memory_space=_mem_space(p.output_decls[k].memory_space))
        for k in o_names
    ]

    n_w_leaves = sum(len(wsh[k]) if is_tupled_weight(wsh[k]) else 1 for k in w_names)
    pool_key = POOL_STATE_NAME
    aliases: dict[int, int] = {}
    if (
        cache_exec(ex).FUSED
        and bool(ex.interpret)
        and pool_key in st_names
        and pool_key in o_names
    ):
        raw_s_offset = sum(
            len(ssh[k]) if p.state_decls[k].tupled else 1
            for k in st_names[: st_names.index(pool_key)]
        )
        raw_o_offset = sum(
            len(osh[k]) if (k != o_names[0] and p.output_decls[k].tupled) else 1
            for k in o_names[: o_names.index(pool_key)]
        )
        n_raw = len(ssh[pool_key]) if p.state_decls[pool_key].tupled else 1
        for a_i in range(n_raw):
            aliases[2 + n_w_leaves + raw_s_offset + a_i] = raw_o_offset + a_i
    elif tiles.inplace:
        if ex.R > 1:
            raise MegakernelConfigError(
                "tiles.inplace cannot alias rw states inside a communicating "
                f"R > 1 pallas_call (got R={ex.R})"
            )
        s_leaf_offset = 0
        for k in st_names:
            st = p.state_decls[k]
            n_s_leaves = len(ssh[k]) if st.tupled else 1
            if st.access == "rw" and k in o_names:
                o_leaf_offset = sum(
                    len(osh[ok])
                    if (ok != o_names[0] and p.output_decls[ok].tupled)
                    else 1
                    for ok in o_names[: o_names.index(k)]
                )
                for a_i in range(n_s_leaves):
                    aliases[2 + n_w_leaves + s_leaf_offset + a_i] = o_leaf_offset + a_i
            s_leaf_offset += n_s_leaves

    coll_id = 0 if ex.R > 1 else None
    call = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=[scratch[k] for k in s_names],
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            collective_id=coll_id,
            vmem_limit_bytes=tiles.vmem_mib * 1024 * 1024,
            disable_bounds_checks=not tiles.bounds_checks,
        ),
        interpret=(
            ex.interpret
            if isinstance(ex.interpret, pltpu.InterpretParams)
            else pltpu.InterpretParams()
            if ex.interpret
            else False
        ),
        name=f"{model_spec.name}_decode_megakernel",
    )

    info = {
        "exec": ex,
        "plan": p,
        "core_plan": core_plan,
        "collective_id": coll_id,
        "T_TOTAL": sp.T_TOTAL,
        "vmem_scratch_bytes": core_plan.vmem_bytes,
        "vmem_shapes": {
            k: (sh, jnp.dtype(dt).name) for k, (sh, dt) in core_plan.vmem_shapes.items()
        },
        "smem_scratch_bytes": core_plan.smem_bytes,
        "smem_shapes": {
            k: (sh, jnp.dtype(dt).name)
            for k, (sh, dt) in (core_plan.smem_shapes or {}).items()
        },
        "s_names": s_names,
        "wshape": wsh,
        "sshape": ssh,
        "oshape": osh,
        "input_output_aliases": dict(aliases),
    }
    return call, info


def fold(x):
    """`[R, N0, ...] -> [R * N0, ...]`: rank-folded state layout for `make_step`."""
    return x.reshape((x.shape[0] * x.shape[1],) + x.shape[2:])


def unfold(x, R: int):
    """`[R * N0, ...] -> [R, N0, ...]`: inverse of `fold` across `R` ranks."""
    return x.reshape((R, x.shape[0] // R) + x.shape[1:])


def target_weight_shape(wsh_entry: Any) -> tuple[int, ...]:
    """Return the per-rank target tensor shape for a `wshape[k]` entry."""
    if is_tupled_weight(wsh_entry):
        return wsh_entry[0].shape
    return wsh_entry[0]


def unpack_local_weight(
    x: jax.Array,
    target_sh: tuple[int, ...],
    *,
    name: str = "",
    allow_merged_tiles: bool = False,
) -> jax.Array:
    """Unpack a shard_map-local weight shard to `target_sh`, validating its shape.

    With `allow_merged_tiles`, a rank-3+ weight may also arrive with its two
    tile dims merged (`[..., nt * tk, N]`) and is reshaped here. For planned
    tiled weights, `planner.k_tile` forces `tk` to a multiple of 128 — a
    multiple of the TPU HBM sublane tile (8 for f32, 8/16 for bf16, 32 for
    fp8) — so XLA:TPU lowers the reshape to a zero-copy `bitcast`; torch_tpu
    passes rank-3 operands as they are but re-lays out rank-4 bf16 operands in
    an `execute_as_strided` program on every call.
    """
    if x.shape == (1, *target_sh):
        return x[0]
    if x.shape == target_sh:
        return x
    if allow_merged_tiles and len(target_sh) >= 3:
        unpacked_sh = (*target_sh[:-3], target_sh[-3] * target_sh[-2], target_sh[-1])
        if x.shape == (1, *unpacked_sh):
            return x[0].reshape(target_sh)
        if x.shape == unpacked_sh:
            return x.reshape(target_sh)
    raise MegakernelConfigError(
        f"Weight {name!r} local shard has shape {x.shape}, expected "
        f"{(1, *target_sh)} or {target_sh}"
    )


def make_step(
    mesh,
    model_spec: ModelSpec,
    ex: ExecSpec,
    *,
    donate_states: bool = False,
):
    """`jax.jit` `shard_map` step wrapping `build(model_spec, ex)` and state updates."""
    g = model_spec.config
    call, info = build(model_spec, ex)
    ex = info["exec"]
    p = info["plan"]
    w_names = p.w_names
    st_names = p.s_names
    o_names = p.o_names
    wsh = info["wshape"]
    modules = model_spec.all_modules()
    extras = extra_inputs(model_spec, ex)

    def local(pos, hidden, weights, states, *extra):
        w = [
            tuple(
                unpack_local_weight(
                    x,
                    target_weight_shape(wsh[k]),
                    name=k,
                    allow_merged_tiles=True,
                )
                for x in weights[k]
            )
            if isinstance(weights[k], tuple)
            else unpack_local_weight(
                weights[k],
                target_weight_shape(wsh[k]),
                name=k,
                allow_merged_tiles=True,
            )
            for k in w_names
        ]
        s = [
            tuple(
                x.squeeze(0) if x.ndim == len(p.state_decls[k].shape) + 1 else x
                for x in states[k]
            )
            if isinstance(states[k], tuple)
            else (
                states[k].squeeze(0)
                if (
                    p.state_decls[k].memory_space == "smem"
                    and states[k].ndim == len(p.state_decls[k].shape) + 1
                )
                else states[k]
            )
            for k in st_names
        ]
        out_vals = call(pos, hidden, *w, *s, *extra)
        if not isinstance(out_vals, (tuple, list)):
            out_vals = (out_vals,)
        hid = out_vals[0]
        raw_outs = dict(zip(o_names[1:], out_vals[1:]))
        new_states = {k: v for k, v in states.items() if _is_mutable_state(k)}
        for m in modules:
            upd = m.host_update_states(g, ex, pos, new_states, raw_outs)
            if "kv" in ex.skip:
                upd = {k: v for k, v in upd.items() if k not in ("kc", "vc")}
            if "gdn_state" in ex.skip:
                upd = {
                    k: v
                    for k, v in upd.items()
                    if k not in ("conv", "rec", "conv_ckpt", "rec_ckpt")
                }
            new_states.update(upd)
        return hid, new_states

    def _is_mutable_state(k: str) -> bool:
        return k not in p.state_decls or (
            not p.state_decls[k].tupled and p.state_decls[k].memory_space == "hbm"
        )

    def _state_pspec(k: str, val: Any):
        if isinstance(val, tuple):
            return tuple(P("tp") for _ in val)
        if k in p.state_decls and p.state_decls[k].memory_space == "smem":
            exp_sh = p.state_decls[k].shape
            if val.shape == exp_sh or val.shape == (1, *exp_sh):
                return P()
            if ex.R > 1 and (
                val.shape == (ex.R, *exp_sh)
                or (
                    val.ndim == len(exp_sh)
                    and val.shape[0] == ex.R * exp_sh[0]
                    and val.shape[1:] == exp_sh[1:]
                )
            ):
                return P("tp")
            raise ValueError(
                f"SMEM state {k!r} has shape {val.shape}, expected {exp_sh} "
                f"or ({ex.R * exp_sh[0]}, *{exp_sh[1:]})"
            )
        return P("tp")

    def _raw_step(pos, hidden, weights, mut_states, ro_states, *extra):
        states = {**mut_states, **ro_states}
        ws = {
            k: tuple(P("tp") for _ in weights[k])
            if isinstance(weights[k], tuple)
            else P("tp")
            for k in weights
        }
        ss = {k: _state_pspec(k, states[k]) for k in states}
        in_specs = (P(), P("tp"), ws, ss) + tuple(
            P("tp") if x.sharded else P() for x in extras
        )
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=(P("tp"), P("tp")),
            check_vma=False,
        )(pos, hidden, weights, states, *extra)

    donate_argnums = (3,) if donate_states else ()
    _jitted_step = jax.jit(_raw_step, donate_argnums=donate_argnums)

    def _split_states(
        states: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        mut = {k: v for k, v in states.items() if _is_mutable_state(k)}
        ro = {k: v for k, v in states.items() if not _is_mutable_state(k)}
        return mut, ro

    class _StepFn:
        def __call__(self, pos, hidden, weights, states, *extra):
            mut, ro = _split_states(states)
            return _jitted_step(pos, hidden, weights, mut, ro, *extra)

        def lower(self, pos, hidden, weights, states, *extra):
            mut, ro = _split_states(states)
            return _jitted_step.lower(pos, hidden, weights, mut, ro, *extra)

    return _StepFn(), info
