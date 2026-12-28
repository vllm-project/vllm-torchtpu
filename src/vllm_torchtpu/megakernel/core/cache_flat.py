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
"""Per-rank pooled step body (`run_local`) and the flat-signature pooled step
(`make_flat_pooled_step`) for bridge integration."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from . import kernel
from .cache_common import (
    PooledBuild,
    build_pooled,
    default_act_mode,
    validate_page_table_shape,
)
from .errors import MegakernelConfigError
from .exec_spec import ExecSpec
from .pool import check_ckpt_bounds, check_step_pool_metadata
from .pool.backend import resolve_active_seqs
from .pool.config import (
    FUSED_POOL_IO_MAX_B,
    FUSED_POOL_IO_MIN_B_HI,
    cache_exec,
    with_cache,
)
from .token_io import token_io


def _drop_lead(x: Any, ndim: int, name: str) -> Any:
    """Squeeze a rank-leading `ndim`-D `x` (its leading dim must be 1 per rank)."""
    if x is None or isinstance(x, str) or x.ndim != ndim:
        return x
    if x.shape[0] != 1:
        raise ValueError(
            f"{name} has shape {tuple(x.shape)}; a rank-leading {name} needs a "
            "leading dim of 1 per rank"
        )
    return x.squeeze(0)


def local_meta(
    b: PooledBuild, page_table: Any, ckpt: Any, roff: Any, active_seqs: Any
) -> tuple[Any, Any, Any, Any]:
    """One rank's `(page_table, ckpt_indices, read_offsets, active_seqs)` with
    the rank-leading axes dropped and the page table trimmed to `max_pt` (under
    token step I/O the page table is the runner's flat block table, as is)."""
    if token_io(b.ex_paged) is None:
        page_table = _drop_lead(page_table, 3, "page_table")
        if page_table.shape[-1] > b.max_pt:
            page_table = page_table[..., : b.max_pt]
    return (
        page_table,
        _drop_lead(ckpt, 4, "ckpt_indices"),
        _drop_lead(roff, 3, "read_offsets"),
        _drop_lead(active_seqs, 2, "active_seqs"),
    )


def _unpack_weights(b: PooledBuild, weights: dict[str, Any]) -> list[Any]:
    def _one(k: str, x: Any) -> Any:
        t_sh = kernel.target_weight_shape(b.wsh[k])
        return kernel.unpack_local_weight(x, t_sh, name=k, allow_merged_tiles=True)

    return [
        tuple(_one(k, x) for x in weights[k])
        if isinstance(weights[k], tuple)
        else _one(k, weights[k])
        for k in b.w_names
    ]


def run_local(
    b: PooledBuild,
    pos: Any,
    hidden: Any,
    weights: dict[str, Any],
    raw_pools: tuple[jax.Array, ...],
    page_table: jax.Array,
    ckpt_indices: jax.Array | None,
    read_offsets: jax.Array | None,
    extra_tuple: tuple[Any, ...],
    active_seqs: Any,
    seq_lens: Any = None,
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """One rank's step: unpack weights, run the kernel, write the pools back.

    `active_seqs` is None, a mode (`"from_ckpt"` / `"all"`) or a mask array.
    6D `(1, num_pages, ...)` pools come back 6D, so donated inputs and outputs
    keep the same shape. Under token step I/O (`ExecSpec.tokens`) `pos` /
    `hidden` / `page_table` are the runner's `input_ids` / `positions` /
    `block_tables`, `seq_lens` its sequence lengths, and the first output is
    the greedy token ids.
    """
    pb, ex_paged, has_rec = b.pb, b.ex_paged, b.has_rec
    cx = cache_exec(ex_paged)
    tio = token_io(ex_paged)
    tail = () if tio is None else (seq_lens,)
    raw_6d = raw_pools[0].ndim == 6
    raw_in = tuple(_drop_lead(r, 6, "raw_pools") for r in raw_pools)
    page_table, ckpt_indices, read_offsets, active_seqs = local_meta(
        b, page_table, ckpt_indices, read_offsets, active_seqs
    )
    w = _unpack_weights(b, weights)
    act_mode, act_mask = resolve_active_seqs(
        active_seqs,
        default_mode="from_ckpt" if has_rec else "all",
        ns=ex_paged.NS,
        has_recurrent=has_rec,
    )
    if has_rec:
        # Trace-time shape admission (no ops are emitted).
        check_ckpt_bounds(
            ckpt_indices,
            cx.num_pages,
            pb.layout,
            act_mode=act_mode,
            active_mask=act_mask,
            read_offsets=read_offsets,
            raw_pools=raw_in,
            ns=ex_paged.NS,
            min_k=ex_paged.T,
        )

    if cx.check_ckpt_bounds and tio is None:
        # Validate the step's pool metadata (read offsets and `"all"`-mode
        # active rows included) once per step across split, GPR, and fused I/O.
        # Under "all" the kernel treats every sequence as active, so check
        # every sequence (with no mask the check infers activity from
        # checkpoint / page-table column 0, as "from_ckpt" does).
        check_mask = (
            jnp.ones((ex_paged.NS,), jnp.bool_) if act_mode == "all" else act_mask
        )
        check_step_pool_metadata(
            pb.layout,
            ex_paged,
            page_table,
            pos,
            ckpt_indices=ckpt_indices if has_rec else None,
            read_offsets=read_offsets if has_rec else None,
            active_seqs=check_mask,
            check_bounds=True,
            force_under_jit=True,
        )

    if b.use_fused or b.use_gpr:
        call, info = b.get_compiled(
            act_mode,
            bool(has_rec and ckpt_indices is not None and ckpt_indices.ndim == 2),
            int(ckpt_indices.shape[-1])
            if (has_rec and ckpt_indices is not None)
            else ex_paged.T,
            bool(has_rec and read_offsets is not None and read_offsets.ndim == 1),
            # Token step I/O: one kernel per runner padding of the step tensors.
            tuple(tuple(x.shape) for x in (pos, hidden, page_table, *tail))
            if tio is not None
            else (),
        )
        s_names, o_names = info["plan"].s_names, info["plan"].o_names
        st_map: dict[str, Any] = {b.pool_key: raw_in, b.pt_key: page_table}
        if has_rec:
            st_map["ckpt_indices"] = ckpt_indices
            st_map["read_offsets"] = read_offsets
        if act_mode == "ref":
            st_map["active_seqs"] = act_mask
    else:
        gathered = (
            pb.gather_states(ex_paged, raw_in, ckpt_indices, read_offsets, active_seqs)
            if (has_rec and pb.gather_states is not None)
            else {}
        )
        call, s_names, o_names = b.call, b.s_names, b.o_names
        st_map = {**gathered, b.pool_key: raw_in, b.pt_key: page_table}

    out_vals = call(pos, hidden, *w, *[st_map[k] for k in s_names], *extra_tuple, *tail)
    if not isinstance(out_vals, (tuple, list)):
        out_vals = (out_vals,)
    out_map = dict(zip(o_names, out_vals))
    if b.use_fused:
        raw_out = tuple(out_map.get(b.pool_key, raw_in))
    else:
        ex_scatter = (
            with_cache(ex_paged, check_ckpt_bounds=False)
            if cx.check_ckpt_bounds
            else ex_paged
        )
        raw_out = pb.scatter_states(
            ex_scatter,
            raw_in,
            pos,
            page_table,
            out_map,
            ckpt_indices if has_rec else None,
            active_seqs,
        )
    if raw_6d:
        raw_out = tuple(jnp.expand_dims(r, 0) for r in raw_out)
    return out_map[o_names[0]], tuple(raw_out)


def make_flat_pooled_step(
    mesh: Any,
    model_spec: Any,
    ex: ExecSpec,
    *,
    donate_pools: bool = True,
    fused_pool_io: bool | str | None = None,
    max_b_low: int = FUSED_POOL_IO_MAX_B,
    min_b_hi: int = FUSED_POOL_IO_MIN_B_HI,
) -> tuple[Any, tuple[Any, ...], tuple[Any, ...], tuple[int, ...]]:
    """Build a flat-signature `shard_map` step for `torch_tpu` bridge integration.

    Flat input signature:
      `(pos, hidden, *w_flat, *raw_pools, page_table, *step_meta)`, where
      `step_meta` is `(ckpt_indices, read_offsets)` for a recurrent pool backend
      (none for attention-only pools), then the module extra inputs
      (`Module.extra_inputs`, sharded like `make_pooled_step`'s).
    Flat output signature:
      `(out_hidden, *raw_pools_out)`, each pool output shaped like its input.

    Token step I/O (`ExecSpec.tokens`, fused pool I/O only) takes the runner's
    step tensors as they are and returns the greedy token ids (`[B]` int32,
    the same on every rank):
      `(input_ids, positions, *w_flat, *raw_pools, block_tables, *extras,
      seq_lens) -> (tokens, *raw_pools_out)`

    The metadata is replicated (`P()`): `page_table` is `(NS, K)` or
    `(1, NS, K)`; rank-folded metadata is not accepted. Sequence activity is
    `CacheExec.act_mode` (`"from_ckpt"`, read as `"all"` without recurrent
    pools, or `"all"`); `"ref"` needs an `active_seqs` input, which this
    signature does not have, so it raises `MegakernelConfigError` before any
    kernel is built. Each rank executes `run_local` to unpack weights, run the
    kernel, and scatter or return the updated pools.
    """
    if cache_exec(ex).act_mode == "ref":
        raise MegakernelConfigError(
            "make_flat_pooled_step: CacheExec.act_mode='ref' needs an active_seqs "
            "mask, which the flat signature does not take; use 'from_ckpt' or 'all'"
        )
    b = build_pooled(
        mesh,
        model_spec,
        ex,
        donate_pools=donate_pools,
        fused_pool_io=fused_pool_io,
        max_b_low=max_b_low,
        min_b_hi=min_b_hi,
    )
    act_mode = default_act_mode(b)
    tio = token_io(b.ex_paged)
    if tio is not None and not b.use_fused:
        raise MegakernelConfigError(
            "token step I/O writes the KV pages in-kernel: it needs fused pool I/O"
        )
    n_rec = 2 if b.has_rec else 0
    w_tuple_lens = [
        len(b.wsh[k]) if kernel.is_tupled_weight(b.wsh[k]) else 1 for k in b.w_names
    ]
    n_w_flat = sum(w_tuple_lens)
    num_pools = b.pb.num_pools
    pool_start = 2 + n_w_flat
    donate_argnums = (
        tuple(range(pool_start, pool_start + num_pools)) if donate_pools else ()
    )
    in_specs = (
        ((P(), P()) if tio is not None else (P(), P("tp")))
        + (P("tp"),) * n_w_flat
        + (P("tp"),) * num_pools
        + (P(),) * (1 + n_rec)
        + tuple(P("tp") if x.sharded else P() for x in b.extras)
        + ((P(),) if tio is not None else ())
    )
    out_specs = (P() if tio is not None else P("tp"),) + (P("tp"),) * num_pools

    def _body(pos: Any, hidden: Any, *rest: Any) -> tuple[Any, ...]:
        # Token step I/O: `pos` / `hidden` are `input_ids` / `positions`.
        seq_lens = rest[-1] if tio is not None else None
        rest = rest[:-1] if tio is not None else rest
        weights: dict[str, Any] = {}
        i = 0
        for k, t_len in zip(b.w_names, w_tuple_lens):
            tupled = kernel.is_tupled_weight(b.wsh[k])
            weights[k] = tuple(rest[i : i + t_len]) if tupled else rest[i]
            i += t_len
        raw_pools = tuple(rest[n_w_flat : n_w_flat + num_pools])
        meta = rest[n_w_flat + num_pools :]
        page_table = meta[0]
        ckpt_indices, read_offsets = meta[1 : 1 + n_rec] if n_rec else (None, None)
        if tio is None:
            validate_page_table_shape(page_table, b.ex_paged, rank_folded=False)
        hid, raw_out = run_local(
            b,
            pos,
            hidden,
            weights,
            raw_pools,
            page_table,
            ckpt_indices,
            read_offsets,
            tuple(meta[1 + n_rec :]),
            act_mode,
            seq_lens,
        )
        return (hid, *raw_out)

    smap = jax.jit(
        jax.shard_map(
            _body, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
        ),
        donate_argnums=donate_argnums,
    )
    return smap, in_specs, out_specs, donate_argnums
