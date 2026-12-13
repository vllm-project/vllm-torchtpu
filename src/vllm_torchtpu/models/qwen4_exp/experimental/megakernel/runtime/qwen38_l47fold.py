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
"""q38 L1-L47F (VLLM_TPU_MK_L47_FOLD, default off, hashed): model layer 47 inside the
whole step with MTP draft shared-selection sink export.

* ``Qwen38WholeStep`` packs model layers 3..47 (L = 45: 12 QSA + 33 GDN layers; the
  planner's partial last cycle is the cycle's QSA layer) and ``forward_wholestep``
  skips layer 47's stock HC mix + ``attend`` + last segment kernel, going straight to
  the final HC mixer. Layer 47's KV / index-key writes are handled by the post-kernel
  writer alongside the other 11 in-kernel QSA layers.
* The MTP draft's shared-selection sink (``_selection_sink`` on layer 47's attention)
  is written from the kernel's last QSA layer: the kernel exports each owned row's
  selected group ids (``qsa_l47_sink_ids``), ``wrap_call`` all-gathers the runs over
  TP and expands them with ``selected_tokens`` to the stock ``selected`` layout
  ``[tokens, token_topk + ratio - 1]``, and ``write_sink`` copies it into the sink via
  ``update_rows_`` (with ``hixglue.pad_cols`` when HXG_SINK_LAYOUT widens the sink).
"""

from __future__ import annotations

import logging
from typing import Any

import jax
import jax.numpy as jnp

from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs

RATIO = 4  # indexer compress ratio
_LOGGED: set[str] = set()


def l47f_on() -> bool:
    return bool(envs.VLLM_TPU_MK_L47_FOLD)


def _log_once(key: str, msg: str, *args: Any) -> None:
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logging.getLogger("vllm." + __name__).info(msg, *args)


def l47f_options(L: int, att_every: int) -> dict[str, Any]:
    """The indexed-block option of the fold ({} when off). On, the kernel must be the
    3..47 whole step ending on a QSA layer."""
    if not l47f_on():
        return {}
    assert L % att_every == 1, (
        "VLLM_TPU_MK_L47_FOLD=1: the whole step must end on layer 47's QSA layer "
        f"(L {L})"
    )
    return {} if _sinkskip(L) else {"l47_sink": True}


def sink_width(budget: int, ratio: int = RATIO) -> int:
    """Columns of the stock ``selected`` / sink: ``token_topk + ratio - 1``."""
    return budget * ratio + ratio - 1


def stock_lengths(B: int, starts: jax.Array, context: jax.Array) -> jax.Array:
    """Per-token causal lengths matching the stock pooled QSA path."""
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.qsa import _token_metadata

    starts, context = starts.astype(jnp.int32), context.astype(jnp.int32)
    active = starts[1:] > starts[:-1]
    slots = jnp.where(active, jnp.arange(len(context), dtype=jnp.int32), -1)
    _, logical, valid = _token_metadata(B, starts, context, slots)
    return jnp.where(valid, logical + 1, 0).astype(jnp.int32)


def sink_rows(
    ids: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    *,
    B: int,
    budget: int,
    ratio: int = RATIO,
) -> jax.Array:
    """Expand per-row selected group ids ``[N >= B, budget]`` to the stock
    ``selected`` layout ``[B, budget * ratio + ratio - 1]`` int32."""
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.qsa_rpa import (
        selected_tokens,
    )

    lengths = stock_lengths(B, starts, context)
    count = jnp.minimum(lengths // ratio, budget)
    blocks = jnp.where(
        jnp.arange(budget, dtype=jnp.int32)[None, :] < count[:, None],
        ids[:B].astype(jnp.int32),
        -1,
    )
    return selected_tokens(blocks, lengths, budget * ratio, ratio).astype(jnp.int32)


def gather_runs(
    local: jax.Array, axis_name: str = "tp", gather: bool = True
) -> jax.Array:
    """Inside a shard_map: this rank's export ``[rows, 1, budget]`` -> every rank's
    runs ``[R * rows, budget]`` in rank order (= row order)."""
    x = local.reshape(local.shape[0], local.shape[-1])
    return jax.lax.all_gather(x, axis_name, axis=0, tiled=True) if gather else x


def wrap_call(
    call: Any,
    in_specs: tuple[Any, ...],
    out_specs: tuple[Any, ...],
    donate: tuple[int, ...],
    *,
    mesh: Any,
    B: int,
    n_att: int,
    dcp: int,
    gather: bool,
    budget: int,
    n_norm_args: int | None = None,
) -> tuple[Any, tuple[Any, ...], tuple[Any, ...], tuple[int, ...]]:
    """Wrap ``build_wholestep_call``'s callable so its third output
    (``qsa_l47_sink_ids``) is gathered across TP and expanded to layer 47's stock
    ``selected`` ``[R * B, width]`` tp-sharded.

    The call's operand tail is:
    ``..., positions, starts, context, trig, norms[, dcp_rank]``.
    """
    from jax.sharding import PartitionSpec as P

    tp, rep = P("tp"), P()
    assert tuple(out_specs)[:3] == (tp, tp, tp) and all(
        x == tp for x in tuple(out_specs)[3:]
    ), out_specs
    norm_count = 2 * n_att if n_norm_args is None else int(n_norm_args)
    k = norm_count + int(dcp > 1)

    def expand(local: Any, starts: Any, context: Any) -> Any:
        return sink_rows(
            gather_runs(local, gather=gather), starts, context, B=B, budget=budget
        )

    expand_sm = jax.shard_map(
        expand, mesh=mesh, in_specs=(tp, rep, rep), out_specs=tp, check_vma=False
    )

    def call_l47f(*args: Any) -> tuple[Any, ...]:
        res, pool, exp, *rest = call(*args)
        return (res, pool, expand_sm(exp, args[-(k + 3)], args[-(k + 2)]), *rest)

    call_l47f.__name__ = f"{getattr(call, '__name__', 'call')}_l47f"
    return call_l47f, in_specs, out_specs, donate


def build_wholestep_call_l47f(
    mesh: Any,
    g: Any,
    B: int,
    layout: Any,
    qsa_layers: list[Any],
    *,
    L: int = 44,
    budget: int,
    **kw: Any,
) -> tuple[Any, tuple[Any, ...], tuple[Any, ...], tuple[int, ...]]:
    """``build_wholestep_call`` when the fold is off; when on, wrapped by
    ``wrap_call`` to expand layer 47's sink export."""
    from vllm_torchtpu.models.qwen4_exp.experimental.pool_layout import main_kv_dcp

    from . import qwen38_wholestep_call as wsc

    out = wsc.build_wholestep_call(
        mesh, g, B, layout, qsa_layers, L=L, budget=budget, **kw
    )
    if not l47f_on() or not l47f_options(L, g.att_every):
        return out
    n_att = -(-L // g.att_every)
    gather = bool(wsc.indexed_options(B).get("shard_index"))
    _log_once(
        "call",
        "q38 L1-L47F whole step: layers 3..%d in one kernel (L %d, %d QSA layers), "
        "layer-47 sink export (%s), stock selected width %d",
        3 + L - 1,
        L,
        n_att,
        "gathered over TP" if gather else "every rank",
        sink_width(budget),
    )
    return wrap_call(
        *out,
        mesh=mesh,
        B=B,
        n_att=n_att,
        dcp=main_kv_dcp(),
        gather=gather,
        budget=budget,
        n_norm_args=2 if kw.get("packed_norms") else 2 * n_att,
    )


def write_sink(attn: Any, selected: Any) -> bool:
    """Copy layer 47's expanded ``selected`` into ``attn._selection_sink`` (if bound)
    via the donating row update op (padding columns if HXG_SINK_LAYOUT widened it)."""
    sink = getattr(attn, "_selection_sink", None)
    if sink is None:
        return False
    from vllm_torchtpu.models.qwen4_exp.experimental.hixglue import pad_cols
    from vllm_torchtpu.models.qwen4_exp.experimental.ops.rows_update_op import (
        update_rows_,
    )

    update_rows_(sink, pad_cols(selected, sink.shape[-1]))
    return True


def sink_off() -> bool:
    """VLLM_TPU_MK_L47_SINK_OFF (default False; registered in megakernel/envs.py)."""
    return bool(envs.VLLM_TPU_MK_L47_SINK_OFF)


def check_sink_off() -> None:
    """Validate VLLM_TPU_MK_L47_SINK_OFF preconditions; no-op when off."""
    if not sink_off():
        return
    if not l47f_on():
        raise ValueError(
            "VLLM_TPU_MK_L47_SINK_OFF=1 needs VLLM_TPU_MK_L47_FOLD=1 "
            "(without the fold there is no sink export)"
        )
    from vllm_torchtpu.models.qwen4_exp.experimental import plan

    if plan.value("VLLM_TPU_QSA_DRAFT_SHARED_SELECTION"):
        raise ValueError(
            "VLLM_TPU_MK_L47_SINK_OFF=1 refused with the planned "
            "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION on: the MTP draft's "
            "shared-selection sink would go unwritten"
        )


def sink_export_on() -> bool:
    """Whether the whole step exports layer 47's selection and writes the sink."""
    return l47f_on() and not sink_off()


def _sinkskip(L: int) -> bool:
    """`l47f_options` SINKSKIP branch: True drops the sink export."""
    if not sink_off():
        return False
    check_sink_off()
    _log_once(
        "sinkskip",
        "q38 SINKSKIP whole step: VLLM_TPU_MK_L47_SINK_OFF=1 (L %d): "
        "layer-47 sink export, TP all-gather and stock selected expansion "
        "skipped (planned draft shared selection off)",
        L,
    )
    return True
