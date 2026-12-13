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
"""q38 L1-L47F: MTP draft shared-selection export from the whole step's last QSA layer.

With VLLM_TPU_MK_L47_FOLD the whole step runs model layers 3..47 (L = 45; the last
kernel layer is model layer 47, a QSA layer) and the stock layer-47 path is skipped.
That path's ``attend`` was the only writer of the draft's ``_selection_sink``.
Under D08 S1 B2 (``union_lean``) the kernel builds no per-row selected ids (only
per-request unions with row bit codes, split by DCP owner), so the indexed block
gains option ``l47_sink``: at its LAST QSA layer every owner compacts each of its
rows' whole selection ascending into ``budget`` slots and DMAs the row to output
``qsa_l47_sink_ids`` (``[rows, 1, budget]`` int32, not per layer). Slots past a
row's count hold 0. ``qwen38_l47fold.py`` gathers the runs across TP ranks and
expands them to the stock ``selected`` layout with ``selected_tokens``.
"""

from __future__ import annotations

import logging
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32
from vllm_torchtpu.megakernel.core.spec import ScratchReq, StateDecl

from . import union_attn as ua
from .indexer import exclusive_prefix
from .qsa_full_idx import (
    QSAFullStepGroupIdxBlock,
    QSAFullStepGroupIdxQxBlock,
    QSAFullStepGroupLeanQxBlock,
    QSAFullStepIdxBlock,
    QSAFullStepIdxQxBlock,
    QSAFullStepLeanQxBlock,
)
from .qsa_full_idx import lean_step_block as _idx_lean_step_block
from .qsa_full_lean import (
    QSAFullStepGroupLeanBlock,
    QSAFullStepLeanBlock,
    _LeanMixin,
    _union_pass,
    _union_prologue,
)

SINK_KEY = "l47_sink"
SINK_IDS = "qsa_l47_sink_ids"  # [rows, 1, budget] int32 (not per layer)
HXP1A_TRACES: list[tuple[str, int, bool]] = []
_HXP1A_LOGGED: set[tuple[str, int, bool]] = set()
_log = logging.getLogger("vllm." + __name__)


def block_layers(sp: Any, name: str) -> int:
    """Layers of block ``name`` in the plan's schedule (partial last cycle included):
    the last QSA layer's ordinal is this minus 1."""
    b = sp.module_branch_idx.get(name)
    if b is None or len(sp.branch_counts) == 1:
        return int(sp.L)
    n, rem = divmod(int(sp.L), int(sp.period))
    c = int(sp.branch_counts[b])
    return n * c + min(c, max(0, rem - int(sum(sp.branch_counts[:b]))))


def _sink_ids_prologue(sel: jax.Array, consts: tuple) -> tuple:
    """ID-only variant of `_union_prologue` for `l47_sink` (`sel` bool `[S, 128]`),
    omitting the unused `codeb` conversion."""
    U, Us, _, _, _ = consts
    S = sel.shape[0]
    P = jnp.dot(sel.astype(F32).astype(BF16), U, preferred_element_type=F32)
    c_row = jnp.transpose(jnp.broadcast_to(P[:, 127:128], (S, 128)))[0:1, :]
    O_row = exclusive_prefix(c_row, Us)
    E_row = O_row + c_row
    Pb = P.astype(BF16)
    n = jnp.sum(sel.astype(I32), axis=(0, 1), keepdims=True)
    return E_row, O_row, Pb, n


def _sink_ids_pass(pro: tuple, consts: tuple, j0: int) -> jax.Array:
    """ID-only variant of `_union_pass` at `[j0, j0 + W)`: skips the unused `[W, S] x
    [S, 128]` `Cg = jnp.dot(oh, codeb)` matmul and `code_j` reduction while computing
    bit-identical `ids`."""
    _, _, jcol0, srow, _ = consts
    E_row, O_row, Pb, n = pro
    W = jcol0.shape[0]
    jcol = jcol0 + j0
    jf = jcol.astype(F32)
    r_j = jnp.sum((E_row <= jf).astype(I32), axis=1, keepdims=True)
    hit = srow == r_j
    oh = hit.astype(F32).astype(BF16)
    Pg = jnp.dot(oh, Pb, preferred_element_type=F32)
    O_rj = jnp.sum(jnp.where(hit, O_row, 0.0), axis=1, keepdims=True)
    lane_j = jnp.sum((Pg <= jf - O_rj).astype(I32), axis=1, keepdims=True)
    live = jcol < n
    ids = jnp.where(live, r_j * 128 + lane_j, 0).astype(F32)
    return jnp.transpose(jnp.broadcast_to(ids, (W, 128)))[0:1, :].astype(I32)


class _L47SinkMixin:
    """``l47_sink``: the last QSA layer exports every owned row's selected group ids."""

    def __init__(self, *, l47_sink: bool = False, **kw: Any) -> None:
        super().__init__(**kw)
        self.l47_sink = bool(l47_sink)
        assert not self.l47_sink or isinstance(self, _LeanMixin), (
            "the sink export rides the D08 S1 lean block"
        )

    def sink_rows(self: Any, ex: ExecSpec) -> int:
        """Rows of the export on each rank: its run of requests (sharded indexer) or
        every request, times T."""
        npr = self._shard_rows(ex)[0] if self.shard_index else ex.MB // ex.T
        return npr * ex.T

    def outputs(self: Any, g: Any, ex: ExecSpec) -> list[StateDecl]:
        out = cast(Any, super()).outputs(g, ex)
        if self.l47_sink:
            out = out + [
                StateDecl(
                    SINK_IDS,
                    (self.sink_rows(ex), 1, self.budget),
                    I32,
                    "w",
                    per_layer=False,
                )
            ]
        return out

    def host_update_states(
        self: Any, g: Any, ex: Any, pos: Any, states: Any, raw_outputs: Any
    ) -> dict[str, Any]:
        out = cast(Any, super()).host_update_states(g, ex, pos, states, raw_outputs)
        if self.l47_sink:
            out[SINK_IDS] = raw_outputs[SINK_IDS]
        return out

    def scratch(self: Any, g: Any, ex: ExecSpec, plan: Any) -> list[ScratchReq]:
        out = cast(Any, super()).scratch(g, ex, plan)
        if self.l47_sink:
            out = out + [
                ScratchReq("qs_row", pltpu.VMEM((1, 1, self.budget), I32)),
                ScratchReq("qs_sem", pltpu.SemaphoreType.DMA((1,))),
            ]
        return out

    def _select(self: Any, ctx: Any, l: Any, slot: Any) -> None:  # noqa: E741
        if self.l47_sink:
            sp = ctx.stream.sp
            ctx._l47_last = (
                sp.module_ord(l, self.name) == block_layers(sp, self.name) - 1
            )
        return cast(Any, super())._select(ctx, l, slot)

    def _compact(
        self: Any, ctx: Any, q: Any, r: int, code: jax.Array, KU: int, npr: int
    ) -> None:
        cast(Any, super())._compact(ctx, q, r, code, KU, npr)
        if self.l47_sink and r == max(self.dcp, 1) - 1:
            self._sink_export(ctx, q, npr)

    def _qsplit_compact(self: Any, ctx: Any, q: Any, KU: int, npr: int) -> None:
        cast(Any, super())._qsplit_compact(ctx, q, KU, npr)
        if self.l47_sink:
            self._sink_export(ctx, q, npr)

    def _sink_export(self: Any, ctx: Any, q: Any, npr: int) -> None:
        """Rows ``q T .. q T + T - 1`` (request ``q``, owned here) at the last QSA
        layer: each row's selection compacted ascending into ``budget`` slots, one DMA
        per row to ``SINK_IDS`` at this rank's local row."""
        ex, scr = ctx.ex, ctx.scr
        T, K, S = ex.T, self.budget, self.max_groups // 128
        W = min(K, ua.UNION_CHUNK)
        assert K % W == 0, (K, W)
        consts = ua.union_consts(S, K)
        lid = jax.lax.broadcasted_iota(I32, (S, 128), 0) * 128 + (
            jax.lax.broadcasted_iota(I32, (S, 128), 1)
        )
        i = q - self._run(ctx) * npr if self.shard_index else q
        if getattr(self, "select_opt", False):

            @pl.when(ctx._l47_last)
            def _():
                prev_c = None
                for t in range(T):
                    r = q * T + t
                    nvr = scr["qi_nv"][r][:, :1]
                    b = jnp.where(
                        lid < nvr,
                        pltpu.bitcast(scr["qi_s"][t].reshape(S, 128), I32),
                        -1,
                    )
                    th, tm = scr["qi_th"][r][:, :1], scr["qi_tm"][r][:, :1]
                    ov = nvr > K
                    sel = (ov & ((b > th) | ((b == th) & (lid <= tm)))) | (
                        ~ov & (b >= 0)
                    )
                    pro = _sink_ids_prologue(sel, consts)
                    chunks = [
                        (j0, _sink_ids_pass(pro, consts, j0)) for j0 in range(0, K, W)
                    ]
                    if prev_c is not None:
                        prev_c.wait()
                    for j0, ids in chunks:
                        scr["qs_row"][0, :, pl.ds(j0, W)] = ids
                    prev_c = pltpu.make_async_copy(
                        scr["qs_row"],
                        ctx.O[SINK_IDS].at[pl.ds(i * T + t, 1)],
                        scr["qs_sem"].at[0],
                    )
                    prev_c.start()
                if prev_c is not None:
                    prev_c.wait()

            return

        @pl.when(ctx._l47_last)
        def _():
            for t in range(T):
                r = q * T + t
                nvr = scr["qi_nv"][r][:, :1]
                b = jnp.where(
                    lid < nvr, pltpu.bitcast(scr["qi_s"][t].reshape(S, 128), I32), -1
                )
                th, tm = scr["qi_th"][r][:, :1], scr["qi_tm"][r][:, :1]
                ov = nvr > K
                sel = (ov & ((b > th) | ((b == th) & (lid <= tm)))) | (~ov & (b >= 0))
                pro = _union_prologue(sel.astype(I32), consts)
                for j0 in range(0, K, W):
                    ids, _ = _union_pass(pro, consts, j0)
                    scr["qs_row"][0, :, pl.ds(j0, W)] = ids
                c = pltpu.make_async_copy(
                    scr["qs_row"],
                    ctx.O[SINK_IDS].at[pl.ds(i * T + t, 1)],
                    scr["qs_sem"].at[0],
                )
                c.start()
                c.wait()


class QSAFullStepL47FLeanBlock(_L47SinkMixin, QSAFullStepLeanBlock):
    """Stage-C block (DCP 1 / 2) with D08 S1 stages and layer-47 sink export."""


class QSAFullStepGroupL47FLeanBlock(_L47SinkMixin, QSAFullStepGroupLeanBlock):
    """DCP-4 group block with D08 S1 stages and layer-47 sink export."""


class QSAFullStepL47FIdxBlock(_L47SinkMixin, QSAFullStepIdxBlock):
    """L1-IDX block (DCP 1 / 2) with layer-47 sink export."""


class QSAFullStepGroupL47FIdxBlock(_L47SinkMixin, QSAFullStepGroupIdxBlock):
    """L1-IDX DCP-4 group block with layer-47 sink export."""


class QSAFullStepL47FLeanQxBlock(_L47SinkMixin, QSAFullStepLeanQxBlock):
    """Stage-C block (DCP 1 / 2) with D08 S1, X-DCP-QX-EARLY and layer-47 sink."""


class QSAFullStepGroupL47FLeanQxBlock(_L47SinkMixin, QSAFullStepGroupLeanQxBlock):
    """DCP-4 group block with D08 S1, X-DCP-QX-EARLY and layer-47 sink."""


class QSAFullStepL47FIdxQxBlock(_L47SinkMixin, QSAFullStepIdxQxBlock):
    """L1-IDX block (DCP 1 / 2) with X-DCP-QX-EARLY and layer-47 sink."""


class QSAFullStepGroupL47FIdxQxBlock(_L47SinkMixin, QSAFullStepGroupIdxQxBlock):
    """L1-IDX DCP-4 group block with X-DCP-QX-EARLY and layer-47 sink."""


L47F_CLASSES: dict[type, type] = {
    QSAFullStepLeanBlock: QSAFullStepL47FLeanBlock,
    QSAFullStepGroupLeanBlock: QSAFullStepGroupL47FLeanBlock,
    QSAFullStepIdxBlock: QSAFullStepL47FIdxBlock,
    QSAFullStepGroupIdxBlock: QSAFullStepGroupL47FIdxBlock,
    QSAFullStepLeanQxBlock: QSAFullStepL47FLeanQxBlock,
    QSAFullStepGroupLeanQxBlock: QSAFullStepGroupL47FLeanQxBlock,
    QSAFullStepIdxQxBlock: QSAFullStepL47FIdxQxBlock,
    QSAFullStepGroupIdxQxBlock: QSAFullStepGroupL47FIdxQxBlock,
}


def _hxp1a_build(cls: type, rest: dict[str, Any], qsa: dict[str, Any] | None) -> Any:
    """Build ``cls`` with ``l47_sink=True`` and engage ``select_owned`` if set."""
    owned = int(rest.get("select_owned", 0) or 0)
    blk = cls(
        **{k: v for k, v in rest.items() if k != "select_owned"},
        **(qsa or {}),
        l47_sink=True,
    )
    if owned:
        assert hasattr(blk, "engage_select_owned"), (
            "q38 HXP1A: select_owned needs the D08 S1 lean block",
            type(blk),
        )
        blk.engage_select_owned(owned)
    rec = (
        type(blk).__name__,
        int(getattr(blk, "select_owned", 0) or 0),
        bool(getattr(blk, "qx_early", False)),
    )
    HXP1A_TRACES.append(rec)
    if rec not in _HXP1A_LOGGED:
        _HXP1A_LOGGED.add(rec)
        _log.info(
            "q38 HXP1A L47F composed: block %s select_owned=%d qx_early=%s "
            "(layer-47 fold with L1-SELLOOP / L1-QX)",
            *rec,
        )
    return blk


def lean_step_block(indexed: dict[str, Any], qsa: dict[str, Any] | None) -> Any:
    """``qsa_full_idx.lean_step_block`` unless ``l47_sink`` is set: then the same
    block class with the layer-47 sink export. Refuses without a D08 S1 lean block."""
    if not indexed.get(SINK_KEY):
        rest = {k: v for k, v in indexed.items() if k != SINK_KEY}
        return _idx_lean_step_block(rest if SINK_KEY in indexed else indexed, qsa)
    rest = {k: v for k, v in indexed.items() if k != SINK_KEY}
    base = _idx_lean_step_block(dict(rest), qsa)
    cls = L47F_CLASSES.get(type(base)) if base is not None else None
    if cls is None:
        base_name = type(base).__name__ if base is not None else "stock block"
        raise ValueError(
            "q38 L1-L47F: the layer-47 sink export needs the D08 S1 lean block "
            "(VLLM_TPU_MK_UNION_LEAN / _BOUNDED / _SLOT_BATCH); the indexed options "
            f"build {base_name}"
        )
    return _hxp1a_build(cls, rest, qsa)
