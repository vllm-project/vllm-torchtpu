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
"""Torch side of the Qwen3.8 whole-step megakernel (`VLLM_TPU_MEGAKERNEL=...,whole=1`).

`Qwen38WholeStep` owns the packed operands of model layers 3..46 (one kernel call per
step)
and the torch op around `build_wholestep_call`. The head groups (layers 0..2) and the
last
QSA layer (47) stay on the segment driver's calls (`Qwen38Segments.head` / the last
segment).

Bridge rules (q32/q35, measured): every operand is a base tensor (no
`execute_as_strided`
copy per call), one custom call per step for layers 3..46, the pool donated and written
in
place inside that call, and no per-step Python work beyond collecting the runner's
tensors.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.mamba_slots import (
    mamba_ckpt_of,
    mamba_state_of,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.qsa_full_c import (  # noqa: E501
    UNION_STATS_REQS,
)

from .qwen38_l47fold import (
    check_sink_off,
    l47f_on,
    l47f_options,
    sink_export_on,
    sink_width,
    write_sink,
)
from .qwen38_segment_call import T_VERIFY
from .qwen38_wholestep_cache import QSALayerCache
from .qwen38_wholestep_call import (
    expand_gdn_meta,
    expert_slots,
    gdn_meta_shared,
    indexed_options,
    union_stats_on,
    wholestep_tiles,
)

logger = init_logger(__name__)

FIRST_LAYER, LAST_LAYER = 3, 47  # kernel covers model layers [FIRST_LAYER, LAST_LAYER)
L_WHOLE = LAST_LAYER - FIRST_LAYER


def _as_i32(t: torch.Tensor) -> torch.Tensor:
    """Avoid per-step `.to(torch.int32)` dispatch when `t` is already `int32`."""
    return t if t.dtype is torch.int32 else t.to(torch.int32)


def _row54_on() -> bool:
    return bool(getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST", False))


def stacked_mamba_operands() -> bool:
    """VLLM_TPU_MK_STACKED_MAMBA_OPERANDS (needs the staged walk's stacks)."""
    return bool(
        envs.VLLM_TPU_MK_STACKED_MAMBA_OPERANDS and envs.VLLM_TPU_STAGED_WALK_STACKED
    )


def qsa_layer_cache(attn: Any) -> QSALayerCache:
    kw = getattr(attn, "_select_keywords", {}) or {}
    scales = (attn._k_scale_float, attn._v_scale_float) if attn.fp8_kv else (1.0, 1.0)
    return QSALayerCache(
        compressed_slot=int(kw.get("compressed_slot", 0)),
        main_slot=int(kw.get("main_slot", -1)),
        k_scale=float(scales[0]),
        v_scale=float(scales[1]),
        main_group=str(getattr(attn, "main_cache_name", "") or ""),
    )


class _WholeKind:
    """The torch op of the whole-step call; buckets resolve on the concrete row
    count.
    """

    def __init__(
        self,
        mesh: Any,
        g: Any,
        layout: Any,
        qsa: list[QSALayerCache],
        *,
        budget: int,
        max_groups: int,
        norm_eps: float,
        rotary_dim: int,
        write: bool,
        tag: str,
        tail: bool = False,
        L: int = L_WHOLE,
        n_defer_head: int = 0,
        packed_norms: bool = False,
        qsa_table_map: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
        row54_stacked_gdn: bool = False,
        row54_stack_rows: tuple[int, ...] | None = None,
    ) -> None:
        self.mesh, self.g, self.layout, self.qsa = mesh, g, layout, qsa
        self.tail, self.L = tail, L
        self.n_defer_head = int(n_defer_head)
        self.row54_stacked_gdn = bool(row54_stacked_gdn)
        self.kw: dict[str, Any] = dict(
            budget=budget,
            max_groups=max_groups,
            norm_eps=norm_eps,
            rotary_dim=rotary_dim,
            write=write,
            stacked_meta=stacked_mamba_operands(),
        )
        if self.n_defer_head:
            self.kw["n_defer_head"] = self.n_defer_head
        if packed_norms:
            self.kw["packed_norms"] = True
        if qsa_table_map is not None:
            self.kw["qsa_table_map"] = qsa_table_map
        if row54_stack_rows is not None:
            self.kw["row54_stack_rows"] = row54_stack_rows
        self._calls: dict[int, Any] = {}
        tag = f"{tag}_d{self.n_defer_head}" if self.n_defer_head else tag
        self.tag = tag
        self.gdn_shared = gdn_meta_shared() and not self.kw["stacked_meta"]
        self.n_gdn = 0
        self.l47f = l47f_on()
        assert not (self.l47f and union_stats_on()), (
            "q38 L1-L47F: the sink export and wholestats share the call's third output"
        )
        name = f"qwen4_exp::q38mk_{tag}"

        @torch.library.custom_op(name, mutates_args=())
        def op(hidden: torch.Tensor, args: list[torch.Tensor]) -> list[torch.Tensor]:
            return list(self.callable_for(int(hidden.shape[0]))(hidden, *args))

        @op.register_fake
        def _(hidden, args):
            out = [torch.empty_like(hidden), torch.empty_like(args[self.pool_index])]
            if union_stats_on():  # this rank's [QSA layers, UNION_STATS_REQS, 1, 128]
                # Torch sees each rank's shard (w08: a buffer sized for all ranks failed
                # the
                # copy, [11, 16, 1, 128] -> [88, 16, 1, 128]); bucket-independent.
                shape = (len(qsa) - int(tail), UNION_STATS_REQS, 1, 128)
                out.append(hidden.new_empty(shape, dtype=torch.int32))
            if self.l47f and sink_export_on():
                out.append(
                    hidden.new_empty(
                        (hidden.shape[0], sink_width(int(self.kw["budget"]))),
                        dtype=torch.int32,
                    )
                )
            return out

        self.op = op
        self.pool_index = -1

    def set_row54_stack_rows(self, stack_rows: tuple[int, ...]) -> None:
        prev = self.kw.get("row54_stack_rows")
        if prev == stack_rows:
            return
        self.kw["row54_stack_rows"] = stack_rows
        if prev is not None:
            self._calls.clear()

    def callable_for(self, B: int) -> Any:
        if B not in self._calls:
            assert (gdn_meta_shared() and not self.kw["stacked_meta"]) == (
                self.gdn_shared
            ), "VLLM_TPU_MK_GDN_META_DEDUP changed after bind"
            if self.row54_stacked_gdn and self.kw.get("row54_stack_rows") is None:
                assert self.n_gdn > 0, self.n_gdn
                self.kw["row54_stack_rows"] = tuple(range(self.n_gdn))
            from vllm_torchtpu.megakernel.adapter.jax_bridge import sharded_jax_callable

            from . import make_typed_step_wrapper
            from .qwen38_l47fold import (
                build_wholestep_call_l47f as build_wholestep_call,
            )

            full, in_specs, outs, donate = build_wholestep_call(
                self.mesh,
                self.g,
                B,
                self.layout,
                self.qsa,
                L=self.L,
                tiles=wholestep_tiles(B, self.kw["max_groups"]),
                tail=self.tail,
                **self.kw,
            )
            # Program names carry the tag: the write-free shadow and the served program
            # of one bucket are different programs and must never share a name.
            typed = make_typed_step_wrapper(
                f"qwen38_mk_{self.tag}_b{B}", full, len(in_specs), len(outs)
            )
            self._calls[B] = sharded_jax_callable(
                f"qwen4_exp::q38mk_{self.tag}_b{B}",
                typed,
                mesh=self.mesh,
                input_partition_specs=in_specs,
                output_partition_specs=outs,
                donate_argnums=donate,
            )
            if (
                self.gdn_shared
                and not gdn_meta_shared(B)
                and not self.row54_stacked_gdn
            ):
                assert self.n_gdn > 0 and self.pool_index >= 0, (
                    self.n_gdn,
                    self.pool_index,
                )
                inner, k, n = self._calls[B], self.pool_index + 1, self.n_gdn

                def expanded(hidden: Any, *args: Any) -> Any:
                    return inner(hidden, *expand_gdn_meta(args, k, n))

                self._calls[B] = expanded
                logger.info(
                    "q38 whole-step (%s) b%d: flag-off GDN program "
                    "(VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS=%d), expanding shared "
                    "operands on host",
                    self.tag,
                    B,
                    int(envs.VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS),
                )
        return self._calls[B]


class Qwen38WholeStep(nn.Module):
    """Layers 3..46 in one whole-step kernel call; owns the packed operands as
    buffers.
    """

    def __init__(
        self,
        model: Any,
        g: Any,
        mesh: Any,
        buckets: tuple[int, ...],
        *,
        budget: int,
        max_groups: int,
        write: bool = True,
        tag: str = "whole",
        hold: str = "buffer",
        tail: bool | None = None,
    ) -> None:
        super().__init__()
        from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
        from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.spec import (  # noqa: E501
            wholestep_spec,
        )

        from .qwen38_wholestep_weights import pack_wholestep_operands

        self.g, self.mesh, self.buckets = g, mesh, buckets
        self.layers = list(model.model.layers)  # plain list: the model owns its layers
        ids = list(range(FIRST_LAYER, LAST_LAYER))
        # `tail` (VLLM_TPU_MK_WHOLE_L47): model layer LAST_LAYER (the last QSA layer) as
        # a
        # one-layer kernel in the same call; its operands follow the main kernel's.
        self.tail = envs.VLLM_TPU_MK_WHOLE_L47 if tail is None else tail
        # VLLM_TPU_MK_WHOLE_L45 / VLLM_TPU_MK_L47_FOLD: layer LAST_LAYER in the main
        # kernel itself (L = 45, a partial last cycle of its QSA layer) instead of a
        # second one-layer kernel. `l47f` additionally exports layer 47's selection
        # into the MTP draft shared-selection sink.
        self.l47f = l47f_on()
        check_sink_off()
        self.fused = bool(envs.VLLM_TPU_MK_WHOLE_L45) or self.l47f
        self.tail = self.tail or self.fused
        if self.tail:
            assert self.layers[LAST_LAYER].layer_type == "full_attention", LAST_LAYER
            assert len(self.layers) - 1 == LAST_LAYER, (LAST_LAYER, len(self.layers))
        if self.fused:
            ids = ids + [LAST_LAYER]
        tail_ids = [LAST_LAYER] if self.tail and not self.fused else []
        self.qsa_ids = [
            i for i in ids + tail_ids if self.layers[i].layer_type == "full_attention"
        ]
        self.gdn_ids = [
            i for i in ids if self.layers[i].layer_type == "linear_attention"
        ]
        if self.l47f:
            assert not union_stats_on(), (
                "q38 L1-L47F: the sink export and wholestats share the call's third "
                "output"
            )
            logger.info(
                "q38 L1-L47F whole step: model layers %d..%d in one kernel (L %d: "
                "%d QSA + %d GDN layers); stock layer %d skipped, its sink written "
                "from the kernel's last QSA layer",
                ids[0],
                ids[-1],
                len(ids),
                len(self.qsa_ids),
                len(self.gdn_ids),
                ids[-1],
            )
        R = mesh.size
        n_att = len(self.qsa_ids) - len(tail_ids)
        pps = max_groups * 4 // 128
        self.L = len(ids)

        def spec_for(layers: int, n_layers: int) -> Any:
            return wholestep_spec(
                g,
                R,
                L=layers,
                first="qsa",
                pool_gdn=True,
                qsa=dict(budget=budget),
                step=True,
                indexed=dict(
                    max_groups=max_groups,
                    pages_per_seq=pps,
                    carrier="fp8",
                    n_layers=n_layers,
                    **indexed_options(),
                    **(l47f_options(layers, g.att_every) if layers == self.L else {}),
                ),
                hc_fp8=envs.VLLM_TPU_MK_HC_FP8,
                hc_moe_fused=envs.VLLM_TPU_MK_HC_MOE_FUSED,
                hc_mixer_fused=bool(getattr(envs, "VLLM_TPU_MK_HC_MIXER_FUSED", False)),
                # the main kernel only (a one-layer tail kernel keeps E / R slots)
                **({"expert_slots": expert_slots(g, R)} if layers > 1 else {}),
            )

        spec = spec_for(self.L, n_att)
        ex = ExecSpec(
            R=R,
            B=buckets[0],
            T=T_VERIFY,
            ctx=128,
            tiles=wholestep_tiles(buckets[0], max_groups),
        )
        ops = pack_wholestep_operands(model, g, spec, ex, ids)
        if (
            self.tail and not self.fused
        ):  # L45 packs LAST_LAYER in the main kernel (no tail kernel)
            ops += pack_wholestep_operands(model, g, spec_for(1, 1), ex, tail_ids)
        if envs.VLLM_TPU_MK_HC_FP8:
            logger.info(
                "Qwen3.8 whole-step: VLLM_TPU_MK_HC_FP8 converts the HC mix weights of "
                "target layers %d..%d (attn/linear-attn HC + MLP HC) to FP8 E4M3 with "
                "per-column scales; the draft (MTP) HC and layers outside the kernel "
                "stay BF16",
                FIRST_LAYER,
                LAST_LAYER - 1 + int(bool(self.tail)),
            )
        # Host round-trip of the small packed operands (operand_hold): w08r c1's
        # whole-step
        # steps ran 18 per-call execute_as_strided programs more than stock (+0.85
        # ms/step).
        from .operand_hold import host_round_trip_small

        n_trip = host_round_trip_small(ops)
        logger.info(
            "Qwen3.8 whole-step: %d of %d operands host round-tripped", n_trip, len(ops)
        )
        from .operand_hold import hbm_summary

        logger.info("Qwen3.8 whole-step: packed operands %s", hbm_summary(ops, model))
        self.n_w = len(ops)
        # How the operands are held decides what the compiled program sees: registered
        # buffers are re-materialised by `execute_as_strided` every step in the served
        # segment
        # MK (agent-1a, q32/q39), parameters passing the same op are not; the Qwen3.5
        # driver
        # keeps a plain list. `hold`: "buffer" | "param" | "list".
        self.hold = hold
        self._ops: list[torch.Tensor] = []
        if hold == "list":
            object.__setattr__(self, "_ops", ops)
        for i, t in enumerate(ops if hold != "list" else ()):
            if hold == "param":
                setattr(self, f"w_{i}", nn.Parameter(t, requires_grad=False))
            else:
                self.register_buffer(f"w_{i}", t, persistent=False)
        attn0 = self.layers[self.qsa_ids[0]].self_attn
        self.norm_eps = float(attn0.q_norm.variance_epsilon)
        self.rotary_dim = int(attn0._select_keywords.get("rotary_dim", 64))
        self.budget, self.max_groups, self.write, self.tag = (
            budget,
            max_groups,
            write,
            tag,
        )
        self.pool: torch.Tensor | None = None
        self.layout: Any = None
        self.kind: _WholeKind | None = None
        self.small_kind: _WholeKind | None = None
        self.defer_kinds: dict[int, _WholeKind] = {}
        self._checked_gdn_meta_sig: tuple[int, ...] | None = None
        self._gdn_prefixes = [self.layers[i].linear_attn.prefix for i in self.gdn_ids]
        self._qsa_table_keys = [
            (
                self.layers[i].self_attn.prefix + ".raw_ring",
                self.layers[i].self_attn.main_cache_name,
                self.layers[i].self_attn.compressed_cache_name,
            )
            for i in self.qsa_ids
        ]
        self._qsa_ring_keys = tuple(rk for rk, _, _ in self._qsa_table_keys)
        u_main_keys: list[str] = []
        m_map: dict[str, int] = {}
        main_idx: list[int] = []
        u_comp_keys: list[str] = []
        c_map: dict[str, int] = {}
        comp_idx: list[int] = []
        for _, mk, ck in self._qsa_table_keys:
            mi = m_map.get(mk)
            if mi is None:
                mi = len(u_main_keys)
                m_map[mk] = mi
                u_main_keys.append(mk)
            main_idx.append(mi)
            ci = c_map.get(ck)
            if ci is None:
                ci = len(u_comp_keys)
                c_map[ck] = ci
                u_comp_keys.append(ck)
            comp_idx.append(ci)
        self._qsa_u_main_keys = tuple(u_main_keys)
        self._qsa_u_comp_keys = tuple(u_comp_keys)
        self._qsa_table_map = (tuple(main_idx), tuple(comp_idx))
        self._w_cache: list[torch.Tensor] = []
        self._norms_cache: list[torch.Tensor] = []
        self._norms_packed: tuple[torch.Tensor, torch.Tensor] | None = None
        self._norms_sig: tuple[tuple[int, int], ...] | None = None
        self._all_gdn_prefixes: tuple[str, ...] = ()
        self._default_row54_stack_rows: tuple[int, ...] = ()
        self._row54_stack_rows: tuple[int, ...] = ()
        self._init_gdn_stack_rows()
        _rank = int(getattr(attn0, "tp_rank", -1))
        from .qwen38_k8 import k8_bind_line
        from .qwen38_kern import kern_bind_line
        from .qwen38_live_rows import live_rows_construct_line

        kern_bind_line(_rank)
        k8_bind_line(_rank)
        live_rows_construct_line(tag, buckets)

    def bind_pool(self, pool: torch.Tensor, layout: Any) -> None:
        self.pool = pool
        self.layout = layout
        self.small_kind = None
        self.defer_kinds = {}
        self._checked_gdn_meta_sig = None
        self._row54_stack_rows = self._default_row54_stack_rows
        self.gdn_shared = gdn_meta_shared() and not stacked_mamba_operands()
        if self.gdn_shared:
            logger.info(
                "Qwen3.8 whole-step (%s): GDN metadata shared "
                "(VLLM_TPU_MK_GDN_META_DEDUP): %d GDN layers -> 3 shared + %d "
                "per-layer id operands (was %d)",
                self.tag,
                len(self.gdn_ids),
                2 * len(self.gdn_ids),
                5 * len(self.gdn_ids),
            )
        from vllm_torchtpu.models.qwen4_exp.experimental import hixglue as _hxg

        if _hxg.on("VLLM_TPU_HXG_GDN_META"):
            from .qwen38_wholestep_call import gm_bind_line

            gm_bind_line(
                int(getattr(self.layers[self.qsa_ids[0]].self_attn, "tp_rank", -1)),
                self.tag,
                self.gdn_shared,
                self.buckets,
            )
        # Union stats land here inside the compiled call (in place, like the pool); the
        # driver
        # reads them outside it (`log_union_stats`). Room for the largest bucket's
        # requests.
        self.union_stats = (
            torch.zeros(
                (
                    len(self.qsa_ids) - int(self.tail and not self.fused),
                    UNION_STATS_REQS,
                    1,
                    128,
                ),
                dtype=torch.int32,
                device=pool.device,
            )
            if union_stats_on()
            else None
        )
        self.kind = _WholeKind(
            self.mesh,
            self.g,
            layout,
            [qsa_layer_cache(self.layers[i].self_attn) for i in self.qsa_ids],
            budget=self.budget,
            max_groups=self.max_groups,
            norm_eps=self.norm_eps,
            rotary_dim=self.rotary_dim,
            write=self.write,
            tag=self.tag,
            tail=self.tail and not self.fused,
            L=self.L,
        )
        self.kind.pool_index = self.n_w
        self.kind.n_gdn = len(self.gdn_ids)
        row54 = _row54_on()
        if self.write and row54:
            pack_norms = bool(row54 and self._can_pack_norms())
            table_map = self._qsa_table_map if row54 else None
            row54_gdn = bool(row54 and self.gdn_shared and self.gdn_ids)
            self.small_kind = _WholeKind(
                self.mesh,
                self.g,
                layout,
                [qsa_layer_cache(self.layers[i].self_attn) for i in self.qsa_ids],
                budget=self.budget,
                max_groups=self.max_groups,
                norm_eps=self.norm_eps,
                rotary_dim=self.rotary_dim,
                write=self.write,
                tag=f"{self.tag}_r54s",
                tail=self.tail and not self.fused,
                L=self.L,
                n_defer_head=0,
                packed_norms=pack_norms,
                qsa_table_map=table_map,
                row54_stacked_gdn=row54_gdn,
                row54_stack_rows=self._row54_stack_rows if row54_gdn else None,
            )
            self.small_kind.pool_index = self.n_w
            self.small_kind.n_gdn = len(self.gdn_ids)
        if self.write and bool(
            getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST", False)
        ):
            self._get_defer_kind(2)
        self._refresh_step_caches()

    def _get_defer_kind(self, n_groups: int) -> _WholeKind:
        n_g = int(n_groups)
        assert n_g > 0 and self.layout is not None, (n_g, self.layout)
        kind = self.defer_kinds.get(n_g)
        if kind is None:
            row54 = _row54_on()
            pack_norms = bool(row54 and self._can_pack_norms())
            table_map = self._qsa_table_map if row54 else None
            row54_gdn = bool(row54 and self.gdn_shared and self.gdn_ids)
            kind = _WholeKind(
                self.mesh,
                self.g,
                self.layout,
                [qsa_layer_cache(self.layers[i].self_attn) for i in self.qsa_ids],
                budget=self.budget,
                max_groups=self.max_groups,
                norm_eps=self.norm_eps,
                rotary_dim=self.rotary_dim,
                write=self.write,
                tag=self.tag,
                tail=self.tail and not self.fused,
                L=self.L,
                n_defer_head=n_g,
                packed_norms=pack_norms,
                qsa_table_map=table_map,
                row54_stacked_gdn=row54_gdn,
                row54_stack_rows=self._row54_stack_rows if row54_gdn else None,
            )
            kind.pool_index = self.n_w
            kind.n_gdn = len(self.gdn_ids)
            self.defer_kinds[n_g] = kind
        return kind

    def supports_deferred_head_ckpts(self, n_groups: int) -> bool:
        return bool(
            self.write
            and int(n_groups) > 0
            and getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST", False)
        )

    def _init_gdn_stack_rows(self) -> None:
        all_gdn_ids = [
            i
            for i, lay in enumerate(self.layers)
            if getattr(lay, "layer_type", None) == "linear_attention"
        ]
        self._all_gdn_prefixes = tuple(
            self.layers[i].linear_attn.prefix for i in all_gdn_ids
        )
        gdn_pos = {lay_id: k for k, lay_id in enumerate(all_gdn_ids)}
        self._default_row54_stack_rows = tuple(gdn_pos[i] for i in self.gdn_ids)
        self._row54_stack_rows = self._default_row54_stack_rows

    def _set_row54_stack_rows(self, stack_rows: tuple[int, ...]) -> None:
        if self._row54_stack_rows == stack_rows:
            return
        self._row54_stack_rows = stack_rows
        if self.kind is not None and self.kind.row54_stacked_gdn:
            self.kind.set_row54_stack_rows(stack_rows)
        small_k = getattr(self, "small_kind", None)
        if small_k is not None and small_k.row54_stacked_gdn:
            small_k.set_row54_stack_rows(stack_rows)
        for kind in self.defer_kinds.values():
            if kind.row54_stacked_gdn:
                kind.set_row54_stack_rows(stack_rows)

    def _can_pack_norms(self) -> bool:
        n_qsa = len(self.qsa_ids)
        if n_qsa <= 0:
            return False
        k_ws = [self.layers[i].self_attn.k_norm.weight for i in self.qsa_ids]
        ik_ws = [
            self.layers[i].self_attn.indexer.k_layernorm.weight for i in self.qsa_ids
        ]
        return all(
            w.shape == k_ws[0].shape and w.dtype == k_ws[0].dtype for w in k_ws
        ) and all(
            w.shape == ik_ws[0].shape and w.dtype == ik_ws[0].dtype for w in ik_ws
        )

    def _ensure_packed_norms(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._norms_packed is not None and torch.compiler.is_compiling():
            return self._norms_packed
        sig = tuple(
            (
                id(w),
                w._version if type(getattr(w, "_version", None)) is int else 0,
            )
            for w in self._norms_cache
        )
        if self._norms_packed is None or self._norms_sig != sig:
            n_qsa = len(self.qsa_ids)
            k_packed = torch.stack(
                [self._norms_cache[2 * o] for o in range(n_qsa)]
            ).contiguous()
            ik_packed = torch.stack(
                [self._norms_cache[2 * o + 1] for o in range(n_qsa)]
            ).contiguous()
            from .operand_hold import host_round_trip_small

            packed_ops = [k_packed, ik_packed]
            host_round_trip_small(packed_ops)
            self._norms_packed = (packed_ops[0], packed_ops[1])
            self._norms_sig = sig
        return self._norms_packed

    def _refresh_step_caches(self) -> None:
        self._w_cache = (
            self._ops
            if self.hold == "list"
            else [getattr(self, f"w_{i}") for i in range(self.n_w)]
        )
        self._norms_cache = [
            w
            for i in self.qsa_ids
            for w in (
                self.layers[i].self_attn.k_norm.weight,
                self.layers[i].self_attn.indexer.k_layernorm.weight,
            )
        ]
        small_k = getattr(self, "small_kind", None)
        want_packed = bool(
            (self.kind is not None and self.kind.kw.get("packed_norms", False))
            or (small_k is not None and small_k.kw.get("packed_norms", False))
            or any(k.kw.get("packed_norms", False) for k in self.defer_kinds.values())
            or (_row54_on() and self._can_pack_norms())
        )
        if want_packed and self._norms_cache:
            self._ensure_packed_norms()

    def _fast_forward_args(
        self,
        md: Any,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        context_lens: torch.Tensor,
        deferred_head_ckpts: (
            Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None
        ) = None,
        kind: Any = None,
        small_whole: bool = False,
    ) -> list[torch.Tensor]:
        assert self.pool is not None
        attn0: Any = self.layers[self.qsa_ids[0]].self_attn
        if not torch.compiler.is_compiling():
            if not self._w_cache or (
                self.hold != "list" and self.n_w and self._w_cache[0] is not self.w_0
            ):
                self._refresh_step_caches()
            if self._norms_cache and self._norms_cache[0] is not attn0.k_norm.weight:
                self._refresh_step_caches()
        small_k = getattr(self, "small_kind", None)
        active_kind = (
            kind
            if kind is not None
            else (
                self._get_defer_kind(len(deferred_head_ckpts))
                if deferred_head_ckpts
                else (small_k if (small_whole and small_k is not None) else self.kind)
            )
        )
        pack_norms = bool(
            active_kind is not None and active_kind.kw.get("packed_norms", False)
        )
        dedup_tables = bool(
            active_kind is not None and active_kind.kw.get("qsa_table_map") is not None
        )
        row54_gdn = bool(active_kind is not None and active_kind.row54_stacked_gdn)
        meta: list[torch.Tensor] = []
        if stacked_mamba_operands():
            ms = [md[p] for p in self._gdn_prefixes]
            m0 = ms[0]
            assert all(
                m.mamba_state_stack is m0.mamba_state_stack
                and m.mamba_ckpt_stack is m0.mamba_ckpt_stack
                for m in ms
            ), "whole-step GDN layers span more than one staged-walk class"
            rows = torch.tensor(
                [m.mamba_stack_row for m in ms],
                dtype=torch.int32,
                device=hidden.device,
            )
            meta = [
                _as_i32(m0.mamba_state_stack),
                _as_i32(m0.mamba_ckpt_stack),
                rows,
                _as_i32(m0.mamba_slot_read_offsets),
                _as_i32(m0.query_start_loc),
                _as_i32(m0.seq_lens),
            ]
        elif row54_gdn:
            m0 = md[self._gdn_prefixes[0]]
            st_stack = getattr(m0, "row54_mamba_state_stack", None)
            ck_stack = getattr(m0, "row54_mamba_ckpt_stack", None)
            r0 = getattr(m0, "row54_mamba_stack_row", None)
            if (
                st_stack is not None
                and ck_stack is not None
                and r0 is not None
                and (not self._row54_stack_rows or self._row54_stack_rows[0] != int(r0))
            ):
                if not torch.compiler.is_compiling():
                    ms = [md[p] for p in self._gdn_prefixes]
                    if all(
                        getattr(m, "row54_mamba_state_stack", None) is st_stack
                        and getattr(m, "row54_mamba_ckpt_stack", None) is ck_stack
                        for m in ms
                    ):
                        self._set_row54_stack_rows(
                            tuple(int(m.row54_mamba_stack_row) for m in ms)
                        )
                    else:
                        st_stack = None
                else:
                    st_stack = None
            if (
                st_stack is None
                or ck_stack is None
                or not self._row54_stack_rows
                or int(st_stack.shape[0]) <= self._row54_stack_rows[-1]
            ):
                all_pfxs = getattr(self, "_all_gdn_prefixes", ())
                use_all = bool(
                    all_pfxs
                    and self._default_row54_stack_rows
                    and len(all_pfxs) > self._default_row54_stack_rows[-1]
                )
                if use_all:
                    for p in all_pfxs:
                        if p not in md:
                            use_all = False
                            break
                if use_all:
                    ms_all = [md[p] for p in all_pfxs]
                    st_stack = torch.stack([_as_i32(mamba_state_of(m)) for m in ms_all])
                    ck_stack = torch.stack([_as_i32(mamba_ckpt_of(m)) for m in ms_all])
                    if (
                        self._row54_stack_rows != self._default_row54_stack_rows
                        and not torch.compiler.is_compiling()
                    ):
                        self._set_row54_stack_rows(self._default_row54_stack_rows)
                else:
                    ms = [md[p] for p in self._gdn_prefixes]
                    st_stack = torch.stack([_as_i32(mamba_state_of(m)) for m in ms])
                    ck_stack = torch.stack([_as_i32(mamba_ckpt_of(m)) for m in ms])
                    if (
                        len(self._row54_stack_rows) != len(ms)
                        or (
                            self._row54_stack_rows
                            and self._row54_stack_rows[-1] >= len(ms)
                        )
                    ) and not torch.compiler.is_compiling():
                        self._set_row54_stack_rows(tuple(range(len(ms))))
            meta = [
                _as_i32(m0.mamba_slot_read_offsets),
                _as_i32(m0.query_start_loc),
                _as_i32(m0.seq_lens),
                _as_i32(st_stack),
                _as_i32(ck_stack),
            ]
        elif getattr(self, "gdn_shared", False):
            ms = [md[p] for p in self._gdn_prefixes]
            m0 = ms[0]
            meta = [
                _as_i32(m0.mamba_slot_read_offsets),
                _as_i32(m0.query_start_loc),
                _as_i32(m0.seq_lens),
                *[_as_i32(mamba_state_of(m)) for m in ms],
                *[_as_i32(mamba_ckpt_of(m)) for m in ms],
            ]
        else:
            for p in self._gdn_prefixes:
                m = md[p]
                meta += [
                    _as_i32(mamba_state_of(m)),
                    _as_i32(m.mamba_slot_read_offsets),
                    _as_i32(mamba_ckpt_of(m)),
                    _as_i32(m.query_start_loc),
                    _as_i32(m.seq_lens),
                ]
        tables: list[torch.Tensor] = []
        if dedup_tables:
            tables = [
                *[_as_i32(md[rk].block_tables) for rk in self._qsa_ring_keys],
                *[_as_i32(md[mk].block_tables) for mk in self._qsa_u_main_keys],
                *[_as_i32(md[ck].block_tables) for ck in self._qsa_u_comp_keys],
            ]
        else:
            for rk, mk, ck in self._qsa_table_keys:
                tables += [
                    _as_i32(md[rk].block_tables),
                    _as_i32(md[mk].block_tables),
                    _as_i32(md[ck].block_tables),
                ]
        norms_args = (
            list(self._ensure_packed_norms()) if pack_norms else self._norms_cache
        )
        defer_flat = [t for ck in (deferred_head_ckpts or ()) for t in ck]
        args = [
            *self._w_cache,
            self.pool,
            *meta,
            *defer_flat,
            *tables,
            _as_i32(positions),
            _as_i32(query_start_loc),
            _as_i32(context_lens),
            attn0.rope_cache,
            *norms_args,
        ]
        if getattr(attn0, "main_kv_dcp", 1) > 1:
            args.append(attn0.dcp_rank)
        return args

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        context_lens: torch.Tensor,
        deferred_head_ckpts: (
            Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None
        ) = None,
        small_whole: bool = False,
    ) -> torch.Tensor:
        from vllm.forward_context import get_forward_context

        assert self.pool is not None
        assert self.kind is not None
        md: Any = get_forward_context().attn_metadata
        small_k = getattr(self, "small_kind", None)
        active_kind = (
            self._get_defer_kind(len(deferred_head_ckpts))
            if deferred_head_ckpts
            else (small_k if (small_whole and small_k is not None) else self.kind)
        )
        assert active_kind is not None
        row52_any = bool(
            getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST", False)
            or getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST", False)
            or getattr(envs, "VLLM_TPU_MK_ROW52_MOE", False)
            or getattr(envs, "VLLM_TPU_MK_ROW52_WRITE_ALL", False)
            or getattr(envs, "VLLM_TPU_MK_ROW52_UNION_ATTN", False)
            or getattr(envs, "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER", False)
        )
        if (
            deferred_head_ckpts
            or row52_any
            or bool(
                active_kind.kw.get("packed_norms", False)
                or active_kind.kw.get("qsa_table_map") is not None
                or active_kind.row54_stacked_gdn
            )
        ):
            args = self._fast_forward_args(
                md,
                hidden,
                positions,
                query_start_loc,
                context_lens,
                deferred_head_ckpts=deferred_head_ckpts,
                kind=active_kind,
                small_whole=small_whole,
            )
            outs = active_kind.op(hidden, args)
            res, pool = outs[0], outs[1]
            self.pool.copy_(pool)
            if len(outs) > 2 and self.union_stats is not None:
                self.union_stats.copy_(outs[2])
            if self.l47f and self.write and sink_export_on():
                write_sink(self.layers[self.qsa_ids[-1]].self_attn, outs[2])
            return res
        meta: list[torch.Tensor] = []
        if stacked_mamba_operands():
            ms = [md[self.layers[i].linear_attn.prefix] for i in self.gdn_ids]
            m0 = ms[0]
            assert all(
                m.mamba_state_stack is m0.mamba_state_stack
                and m.mamba_ckpt_stack is m0.mamba_ckpt_stack
                for m in ms
            ), "whole-step GDN layers span more than one staged-walk class"
            rows = torch.tensor(
                [m.mamba_stack_row for m in ms], dtype=torch.int32, device=hidden.device
            )
            meta = [
                m0.mamba_state_stack.to(torch.int32),
                m0.mamba_ckpt_stack.to(torch.int32),
                rows,
                m0.mamba_slot_read_offsets.to(torch.int32),
                m0.query_start_loc.to(torch.int32),
                m0.seq_lens.to(torch.int32),
            ]
        elif getattr(self, "gdn_shared", False):
            meta = self._gdn_meta_shared(md)
        for i in self.gdn_ids if not meta else ():
            m = md[self.layers[i].linear_attn.prefix]
            meta += [
                mamba_state_of(m).to(torch.int32),
                m.mamba_slot_read_offsets.to(torch.int32),
                mamba_ckpt_of(m).to(torch.int32),
                m.query_start_loc.to(torch.int32),
                m.seq_lens.to(torch.int32),
            ]
        tables: list[torch.Tensor] = []
        norms: list[torch.Tensor] = []
        for i in self.qsa_ids:
            a: Any = self.layers[i].self_attn
            tables += [
                md[a.prefix + ".raw_ring"].block_tables.to(torch.int32),
                md[a.main_cache_name].block_tables.to(torch.int32),
                md[a.compressed_cache_name].block_tables.to(torch.int32),
            ]
            norms += [a.k_norm.weight, a.indexer.k_layernorm.weight]
        rope = self.layers[self.qsa_ids[0]].self_attn.rope_cache
        w = (
            self._ops
            if self.hold == "list"
            else [getattr(self, f"w_{i}") for i in range(self.n_w)]
        )
        args = [
            *w,
            self.pool,
            *meta,
            *tables,
            positions.to(torch.int32),
            query_start_loc.to(torch.int32),
            context_lens.to(torch.int32),
            rope,
            *norms,
        ]
        if getattr(self.layers[self.qsa_ids[0]].self_attn, "main_kv_dcp", 1) > 1:
            args.append(
                self.layers[self.qsa_ids[0]].self_attn.dcp_rank
            )  # main-KV DCP pair rank
        outs = self.kind.op(hidden, args)
        res, pool = outs[0], outs[1]
        self.pool.copy_(pool)
        if len(outs) > 2 and self.union_stats is not None:
            # Python control flow or a host read here would be traced into the compiled
            # program (bench: ShapeSpecializationError at bucket 32); only
            # copy.
            self.union_stats.copy_(outs[2])
        if self.l47f and self.write and sink_export_on():
            write_sink(self.layers[self.qsa_ids[-1]].self_attn, outs[2])
        return res

    GDN_SHARED_FIELDS = ("mamba_slot_read_offsets", "query_start_loc", "seq_lens")

    def _gdn_meta_shared(self, md: Any) -> list[torch.Tensor]:
        """`off, qsl, seq` of the first GDN layer, then every layer's state and ckpt
        ids."""
        ms = [md[self.layers[i].linear_attn.prefix] for i in self.gdn_ids]
        meta = [getattr(ms[0], f).to(torch.int32) for f in self.GDN_SHARED_FIELDS]
        meta += [mamba_state_of(m).to(torch.int32) for m in ms]
        meta += [mamba_ckpt_of(m).to(torch.int32) for m in ms]
        return meta

    def check_gdn_meta_shared(self) -> None:
        """Host-side check that all GDN layers share `off`/`qsl`/`seq` tensors."""
        if not getattr(self, "gdn_shared", False):
            return
        from vllm.forward_context import get_forward_context

        md: Any = get_forward_context().attn_metadata
        fast_check = bool(
            getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST", False)
            or getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST", False)
        )
        sig: tuple[int, ...] | None = None
        if fast_check and self._gdn_prefixes:
            m0 = md[self._gdn_prefixes[0]]
            sig = (
                id(md),
                id(m0.mamba_slot_read_offsets),
                id(m0.query_start_loc),
                id(m0.seq_lens),
            )
            if getattr(self, "_checked_gdn_meta_sig", None) == sig:
                return
        ms = [md[self.layers[i].linear_attn.prefix] for i in self.gdn_ids]
        for i, m in zip(self.gdn_ids[1:], ms[1:], strict=True):
            for f in self.GDN_SHARED_FIELDS:
                if getattr(m, f) is not getattr(ms[0], f):
                    raise RuntimeError(
                        f"VLLM_TPU_MK_GDN_META_DEDUP: GDN layer {i} has its own {f} "
                        f"(not layer {self.gdn_ids[0]}'s tensor); shared operand list "
                        "would be wrong"
                    )
        if sig is not None:
            self._checked_gdn_meta_sig = sig

    def log_union_stats(self, calls: int) -> None:
        """How much a request's verify rows share (rank 0's rows; the selection is
        replicated),
        from the last whole-step call. Called by the driver outside the compiled
        program; the
        host read syncs that one step only."""
        if self.union_stats is None:
            return
        self._stat_calls = calls
        s = self.union_stats[:, :, 0, :4].to("cpu").to(torch.int64)
        union, total, mx, rows = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
        live = (union > 0) & (rows > 1)
        if not bool(live.any()):
            return
        u, t, m = union[live].double(), total[live].double(), mx[live].double()
        share = t / u  # 1 = disjoint rows, rows-per-request = identical selections
        q = torch.quantile(share, torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
        logger.info(
            "Qwen3.8 whole-step union stats (call %d, %d layer-requests): rows' "
            "groups / union "
            "p10 %.2f p50 %.2f p90 %.2f; union / max row p50 %.2f; mean union %.0f "
            "groups",
            self._stat_calls,
            int(live.sum()),
            q[0],
            q[1],
            q[2],
            float(torch.quantile(u / m, 0.5)),
            float(u.mean()),
        )
