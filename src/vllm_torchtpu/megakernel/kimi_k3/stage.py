# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Kimi-K3 prefill pipeline stage: one host's 8 cores and a quarter of the
layers (``kernels/prefill_stage.py``).

:class:`StagePrefillProgram` holds a stage's weights and runs a packed
window through its ops: the first stage embeds the window's tokens, the
others continue from the previous stage's residual stream and block
snapshots (``prefix``, ``blocks``), and the last returns each sequence's
first-token logits. MLA prefixes are context parallel over the stage (each
core attends its own pages, merged across the stage).

:class:`KimiPrefillStage` serves it as a vLLM pipeline stage (the prefill
role under PP4 or PP8 x PCP8): vLLM's scheduler steps in, the stage's pools and
the next stage's hand-off out.
"""

from __future__ import annotations

import dataclasses
import datetime
import itertools
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.distributed.pp_wave import HIDDEN_STATES
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel.bridge import (
    PreparedOp,
    hbm,
    materialize,
    register_global_op,
    register_op,
    report_load_stats,
    stream_to_device,
)
from vllm_torchtpu.megakernel.config import MegakernelEngineConfig
from vllm_torchtpu.megakernel.kimi_k3 import config as kernel_config
from vllm_torchtpu.megakernel.kimi_k3.draft_mla_prefill import is_snapshot
from vllm_torchtpu.megakernel.kimi_k3.dsa import (
    STAGE_DSA_FAMILIES,
    stage_synthetic_indexer,
)
from vllm_torchtpu.megakernel.kimi_k3.kernels.dsa_cache import index_block_shape
from vllm_torchtpu.megakernel.kimi_k3.layout import (
    LAYOUT,
    STAGE_SPLIT,
    stage_cache_layout,
)
from vllm_torchtpu.megakernel.kimi_k3.pools import (
    DRAFT_LAYER0,
    INDEX_CACHE,
    RING_INDEX_SLOTS,
    RING_POOL_LAYER,
    is_mla_layer,
    kda_blocks_at_length,
    kda_state_segments,
    layer_index,
    read_kda_state,
    read_ring,
    ring_pool_slots,
    ring_sites,
    stage_index_cache,
    write_kda_state,
    write_ring,
)
from vllm_torchtpu.megakernel.kimi_k3.prefill import (
    COPY_PAIRS,
    Piece,
    _copy_order,
    _device_i32,
    arena_groups,
    group_descriptor,
    pack_windows,
)
from vllm_torchtpu.megakernel.kimi_k3.program import VOCAB, kernel_modules, stage_slots
from vllm_torchtpu.megakernel.program import (
    KVGroup,
    RequestInput,
    StepInput,
    StepOutput,
)

logger = init_logger(__name__)

AXIS = "k3_sp"
STAGES = 4
CORES = 8
HIDDEN = 7168
QUERY_LORA = 1536
DECODE_PAGE_ROWS = LAYOUT.block_shape[0]
# The MLA DSpark draft's aux streams (the stream entering target layer L):
# a block snapshot (``draft_mla_prefill.is_snapshot``), the last stage's
# prefix into the final op (L = FINAL_LAYER), else a group op's tap (layer
# L % 4 of group L // 4, on the stage that runs the group). K3: layers 3 (the
# first stage's group 0) and 90 (group 22) are tapped, 24, 48 and 72 are
# snapshots; K3.1: 76, 80 and 88 (groups 19, 20, 22) are tapped, 84 is a
# snapshot, 92 is the final op's input.
FINAL_LAYER = 92


def handoff_snapshots(last_first: int) -> int:
    """The block snapshots a stage hands on when the last stage starts at
    layer ``last_first``: those taken before it (PP4: 6, PP8: 7)."""
    return -(-last_first // SNAPSHOT_LAYERS)


def handoff_taps(taps: Sequence[int], last_plan: Mapping[str, Any]) -> dict[str, int]:
    """The hand-off entries of the tapped layers stages before the last
    compute (``last_plan``: the last stage's ``stage_plan``), by name."""
    last_groups = set(last_plan["groups"])
    return {
        DRAFT_TAP.format(layer): layer
        for layer in taps
        if layer // 4 not in last_groups
    }


def handoff_rows(x: torch.Tensor, start: int, rows: int) -> torch.Tensor:
    """Returns rows ``start`` to ``start + rows`` of inter-stage tensor ``x``."""
    window = x[start : start + rows]
    # A view's slice compiles into its reader, a program warm-up never builds.
    return window if rows == x.shape[0] else window.clone()


_STAGE_GROUP: Any = None


def _stage_group() -> Any:
    """A gloo group over this stage's workers (vLLM's prefill context
    parallel ranks) with a one-hour timeout, or None outside vLLM. Only the
    stage's ranks create it, so they must belong to equally many groups."""
    global _STAGE_GROUP
    if _STAGE_GROUP is None:
        try:
            from vllm.distributed import parallel_state
        except ImportError:
            return None
        pcp = getattr(parallel_state, "_PCP", None)
        if pcp is None:
            return None
        _STAGE_GROUP = torch.distributed.new_group(
            list(pcp.ranks),
            backend="gloo",
            timeout=datetime.timedelta(hours=1),
            use_local_synchronization=True,
        )
    return _STAGE_GROUP


def draft_taps(aux_layers: Sequence[int]) -> tuple[int, ...]:
    """The aux layers whose streams group ops tap."""
    return tuple(
        layer for layer in aux_layers if not is_snapshot(layer) and layer != FINAL_LAYER
    )


class StagePrefillProgram:
    """A stage's device weights and packed-window ops over ``mesh`` (the
    stage's cores in rank order, axis ``k3_sp``); ``core`` is this worker's
    position in it."""

    def __init__(
        self,
        stage: int,
        mesh,
        core: int,
        capacity: int,
        slots: int,
        moe_path: str = "fused",
        taps: Sequence[int] = (),
        dsa: Any = None,
        synthetic_indexer: tuple[str, int] | None = None,
        stages: int = STAGES,
    ) -> None:
        """``stages``: the pipeline depth (4 or 8).
        ``taps``: the DSpark aux layers group ops tap (:func:`draft_taps`);
        this stage's group ops also return the streams entering those in its
        groups. ``dsa``: Kimi-K3.1's
        ``DsaConfig``, the MLA layers also key the window's tokens with the
        pre-shard's indexer weights, or with the ``synthetic_indexer``
        ``(mode, seed)``'s."""
        self._kernels, self._stage_kernels, self._rank_loader = kernel_modules(
            "prefill_megakernel", "prefill_stage", "rank_loader"
        )
        self.stage, self.mesh, self.rank = stage, mesh, core
        self.stages = int(stages)
        self.plan = self._stage_kernels.stage_plan(stage, self.stages)
        self.capacity, self.slots = int(capacity), int(slots)
        self.moe_path = moe_path
        self.taps = tuple(int(layer) for layer in taps)
        if dsa is None and synthetic_indexer is not None:
            raise ValueError("K3 prefill stage: a synthetic indexer is Kimi-K3.1's")
        self.dsa, self.synthetic_indexer = dsa, synthetic_indexer
        self.rope_probe = (
            synthetic_indexer is not None and synthetic_indexer[0] == "rope-probe"
        )
        loader = self._rank_loader
        io = (("embedding",) if stage == 0 else ()) + (
            ("lm_head", "output_res", "final_norm") if self.plan["final"] else ()
        )
        common = ("attn_res", "attn_norm", "mlp_res", "ffn_norm") + (
            ("dense_gu", "dense_down") if stage == 0 else ()
        )
        self.names = {
            "io": io,
            "common": common,
            "kda": loader.PREFILL_STAGE_KDA,
            "mla": loader.PREFILL_MLA,
            "moe": tuple(self._kernels.MOE_FAMILIES),
        }
        if dsa is not None:
            self.names["dsa"] = STAGE_DSA_FAMILIES
        # The weight groups the group ops and the final op take.
        indexer = ("dsa",) if dsa is not None else ()
        self.group_weights = ("common", "kda", "mla", "moe", *indexer)
        self.final_weights = ("io", "common", "mla", "moe", *indexer)
        self.weights: dict[str, dict[str, torch.Tensor]] = {}
        self._ops: dict[int, dict[str, Any]] = {}
        # Each window's ops as run dispatches them.
        self._prepared: dict[int, dict[str, PreparedOp]] = {}
        self._groups: dict[int, torch.Tensor] = {}
        # _group_weights' per MLA slot, built by load_weights.
        self._group_operands: dict[int, list[torch.Tensor]] = {}
        self._index_slots: dict[int, torch.Tensor] = {}
        self._one: torch.Tensor | None = None
        self._zero_ops: dict[int, Any] = {}

    def load_weights(self, presharded) -> None:
        presharded = Path(presharded)
        iterator = self._rank_loader.iter_prefill_stage_rank(
            presharded,
            presharded / "prefill-sp-cache",
            self.rank,
            self.plan["first"],
            self.plan["last"],
        )

        def store(group, name, tensor):
            self.weights.setdefault(group, {})[name] = tensor

        if self.dsa is not None and self.synthetic_indexer is not None:
            iterator = itertools.chain(iterator, self._synthetic_indexer())
        elif self.dsa is not None:
            iterator = itertools.chain(iterator, self._presharded_indexer(presharded))
        self._group_operands.clear()
        stats = stream_to_device(iterator, store)
        for group, names in self.names.items():
            missing = [n for n in names if n not in self.weights.get(group, {})]
            if missing:
                raise RuntimeError(
                    f"K3 prefill stage: missing {group} weights {missing}"
                )
        materialize(self.weights["moe"]["expert_ds"])
        mla_first = self.plan["slots"]["mla"][0]
        self._group_operands = {
            group - mla_first: self._layer_operands(group - mla_first)
            for group in self.plan["groups"]
        }
        if self.rank == 0:
            logger.info(
                "K3 prefill stage %d: core 0 weights resident (%.1f GiB) in %.1f s; "
                "HBM %s",
                self.stage,
                stats["gib"],
                stats["wall"],
                hbm(self.rank),
            )
        report_load_stats(f"prefill stage {self.stage}", self.rank, stats)

    def _presharded_indexer(self, presharded: Path):
        """The stage's MLA layers' indexer families from the pre-shard, in
        the stage layout (``[L, ...]``, every head)."""
        families = self._rank_loader.stage_indexer(
            presharded, *self.plan["slots"]["mla"]
        )
        for name in STAGE_DSA_FAMILIES:
            yield "dsa", name, families[name]

    def _synthetic_indexer(self):
        """The stage's MLA layers' synthetic indexer families, as the decoder
        draws them, in the stage layout (``[L, ...]``)."""
        assert self.synthetic_indexer is not None
        mode, seed = self.synthetic_indexer
        families = stage_synthetic_indexer(
            mode,
            seed,
            range(*self.plan["slots"]["mla"]),
            QUERY_LORA,
            HIDDEN,
            ml_dtypes.bfloat16,
        )
        for name in STAGE_DSA_FAMILIES:
            yield "dsa", name, families[name]

    def _flat(self, *groups: str) -> list[torch.Tensor]:
        return [self.weights[g][n] for g in groups for n in self.names[g]]

    def _group_weights(self, slot: int) -> list[torch.Tensor]:
        """The weight operands of the group op whose MLA layer is at the
        stage's MLA family slot ``slot``: ``group_weights``' families, those in
        :data:`prefill_stage.MLA_LAYER_FAMILIES` the layer's own (``[n, ...]``,
        copied out of the stack), then the layer's
        :data:`prefill_stage.MLA_LAYER_TRANSPOSED`, all made by :meth:`load_weights`."""
        return self._group_operands[slot]

    def _layer_operands(self, slot: int) -> list[torch.Tensor]:
        """:meth:`_group_weights` of ``slot``, its copies and transposes
        materialized: a step's group ops then take only finished buffers."""
        own = self._stage_kernels.MLA_LAYER_FAMILIES
        copies = {n: self.weights["mla"][n][:, slot].contiguous() for n in own}
        transposed = [
            self.weights["mla"][n][:, slot].transpose(1, 2).contiguous()
            for n in self._stage_kernels.MLA_LAYER_TRANSPOSED.values()
        ]
        for tensor in (*copies.values(), *transposed):
            materialize(tensor)
        return [
            copies[n] if g == "mla" and n in own else self.weights[g][n]
            for g in self.group_weights
            for n in self.names[g]
        ] + transposed

    def _unflat(self, args, *groups: str) -> tuple[dict, list]:
        out, index = {}, 0
        for group in groups:
            out[group] = {n: args[index + i] for i, n in enumerate(self.names[group])}
            index += len(self.names[group])
        return out, list(args[index:])

    def _count(self, *groups: str) -> int:
        return sum(len(self.names[g]) for g in groups)

    def window_slots(self, window: int) -> int:
        return max(1, min(self.slots, window // 256))

    def export_key(self, op: str, window: int) -> str:
        """The static configuration a window op's trace bakes in (export cache)."""
        return repr(
            (
                "prefill_stage",
                # PP4 keeps its keys; other depths add theirs.
                self.stage if self.stages == STAGES else (self.stage, self.stages),
                op,
                window,
                self.window_slots(window),
                self.capacity,
                self.moe_path,
                self.taps,
                repr(self.dsa),
                self.rope_probe,
                sorted((g, tuple(n)) for g, n in self.names.items()),
            )
        )

    def build(self, window: int, page_tokens: int) -> dict[str, Any]:
        if window in self._ops:
            return self._ops[window]
        kernels, stage_kernels, mesh = self._kernels, self._stage_kernels, self.mesh
        count = self.window_slots(window)
        sharded, replicated = P(AXIS), P()
        plan = self.plan
        indexer = dict(dsa=self.dsa, rope_probe=self.rope_probe)
        mla_states = 1 if self.dsa is None else 3  # latents (, key bytes, exponents)
        ops = {}
        name = f"k3_prefill_stage{self.stage}_c{count}" + (
            "_dsa" if self.dsa is not None else ""
        )

        def arena(pool, ids, local):
            # Prefix pages are the decoder's: a stage block is STAGE_SPLIT of them.
            pages = pool.reshape(-1, DECODE_PAGE_ROWS, *pool.shape[2:])
            return kernels.CpPrefix((pages,), ids, local)

        index_operands = 0 if self.dsa is None else 2  # the index-key cache, its slot

        def group_body(builder):
            def run(prefix, blocks, rec, hist, rec_at, hist_at, *args):
                mla_state, args = args[:mla_states], args[mla_states:]
                (
                    length,
                    group,
                    segments,
                    pool,
                    ids,
                    local,
                    arena_desc,
                    arena_count,
                    *args,
                ) = args
                index, args = tuple(args[:index_operands]), args[index_operands:]
                w, transposed = self._unflat(args, *self.group_weights)
                own = dict(
                    zip(stage_kernels.MLA_LAYER_TRANSPOSED, transposed, strict=True)
                )
                prefix, blocks, kda_state, mla_state, routes, *tap = builder(
                    prefix,
                    blocks,
                    w["common"],
                    w["kda"],
                    {**w["mla"], **own, **w.get("dsa", {})},
                    w["moe"],
                    (rec, hist, rec_at, hist_at),
                    mla_state,
                    length,
                    group,
                    segments,
                    arena(pool, ids, local),
                    index,
                    (arena_desc, arena_count),
                )
                return (prefix, blocks, *kda_state, *mla_state, routes, *tap)

            return run

        # prefix, blocks, rec, hist, rec_at, hist_at, then the MLA states
        state_specs = (sharded,) * (6 + mla_states)
        index_specs = (sharded, replicated)[:index_operands]
        group_in = (
            state_specs
            + (replicated,) * 3
            + (sharded,) * 3
            + (replicated,) * 2
            + index_specs
            + (sharded,) * self._count(*self.group_weights)
            + (sharded,) * len(stage_kernels.MLA_LAYER_TRANSPOSED)
        )
        for key, first in (("group", False), ("group_first", True)):
            if first and plan["groups"][0] != 0:
                continue
            tap_offset = self.tap_offset(first)
            builder = stage_kernels.make_stage_group4(
                mesh,
                seq_len=window,
                segments=count,
                prefix_capacity=self.capacity,
                slots=plan["slots"],
                first=first,
                moe_path=self.moe_path,
                tap_offset=tap_offset,
                **indexer,
            )
            tapped = tap_offset is not None
            op_key = f"{key}_tap" if tapped else key
            ops[key] = register_global_op(
                f"pallas::{name}_{op_key}_{self.moe_path}_w{window}",
                mesh,
                group_body(builder),
                group_in,
                state_specs + (sharded,) * (2 if tapped else 1),
                donate_argnums=tuple(range(6 + mla_states)),
                export_key=self.export_key(op_key, window),
            )
        if self.stage == 0:
            embedding = kernels.make_embedding_sp(mesh, seq_len=window)

            def run_embed(tokens, length, table):
                hidden = embedding(tokens, table, length)
                blocks = jnp.zeros((CORES, 8, window // CORES, HIDDEN), jnp.bfloat16)
                return hidden, blocks

            ops["embed"] = register_global_op(
                f"pallas::{name}_embed_w{window}",
                mesh,
                run_embed,
                (sharded, replicated, sharded),
                (sharded, sharded),
                export_key=self.export_key("embed", window),
            )
        if plan["final"]:
            final = stage_kernels.make_stage_final(
                mesh,
                seq_len=window,
                segments=count,
                prefix_capacity=self.capacity,
                slots=plan["slots"],
                moe_path=self.moe_path,
                **indexer,
            )

            def run_final(prefix, blocks, *args):
                mla_state, args = args[:mla_states], args[mla_states:]
                length, segments, pool, ids, local, arena_desc, arena_count, *args = (
                    args
                )
                index, args = tuple(args[:index_operands]), args[index_operands:]
                w, _ = self._unflat(args, *self.final_weights)
                logits, mla_state, routes = final(
                    prefix,
                    blocks,
                    w["common"],
                    {**w["mla"], **w.get("dsa", {})},
                    w["moe"],
                    mla_state,
                    length,
                    segments,
                    arena(pool, ids, local),
                    w["io"],
                    index,
                    (arena_desc, arena_count),
                )
                return logits, *mla_state, routes

            ops["final"] = register_global_op(
                f"pallas::{name}_final_{self.moe_path}_w{window}",
                mesh,
                run_final,
                (sharded,) * (2 + mla_states)
                + (replicated,) * 2
                + (sharded,) * 3
                + (replicated,) * 2
                + index_specs
                + (sharded,) * self._count(*self.final_weights),
                (replicated,) + (sharded,) * (mla_states + 1),
                donate_argnums=tuple(range(2, 2 + mla_states)),
                export_key=self.export_key("final", window),
            )

        def one_arena(segments, ids, local):
            def groups(x):
                rest = jnp.zeros((x.shape[0], count - 1, x.shape[1]), x.dtype)
                return jnp.concatenate([x[:, None], rest], axis=1)

            desc = jnp.broadcast_to(segments[None, : 5 * count], (count, 5 * count))
            return groups(ids), groups(local), desc

        ops["one_arena"] = register_op(
            f"pallas::{name}_one_arena_w{window}",
            mesh,
            one_arena,
            (replicated, sharded, sharded),
            (sharded, sharded, replicated),
            export_key=self.export_key("one_arena", window),
        )
        zeros = self._zero_shapes(window)

        def one_arena_zeros(segments, ids, local):
            return (
                *one_arena(segments, ids, local),
                *(jnp.zeros(shape, dtype) for shape, dtype in zeros),
            )

        ops["one_arena_zeros"] = register_op(
            f"pallas::{name}_one_arena_zeros_w{window}",
            mesh,
            one_arena_zeros,
            (replicated, sharded, sharded),
            (sharded, sharded, replicated) + (sharded,) * len(zeros),
            export_key=self.export_key("one_arena_zeros", window),
        )
        self._ops[window] = ops
        self._prepared[window] = {key: PreparedOp(op) for key, op in ops.items()}
        return ops

    def _one_arena(self, window: int, segments, ids, local):
        """The arena-group operands of a window whose one arena holds every
        cached prefix: group 0 is the window's own, the others unused. One
        device program builds them."""
        ids, local, desc = self._ops[window]["one_arena"](segments, ids, local)
        return ids, local, desc, self._device_one()

    def _device_one(self) -> torch.Tensor:
        if self._one is None:
            self._one = torch.ones(1, dtype=torch.int32).to("tpu")
        return self._one

    def _slot(self, slot: int) -> torch.Tensor:
        if slot not in self._index_slots:
            self._index_slots[slot] = torch.tensor([slot], dtype=torch.int32).to("tpu")
        return self._index_slots[slot]

    def tap_offset(self, first: bool) -> int | None:
        """The layer in its group whose entering stream a group op taps: that
        of the :attr:`taps` in the op's groups (group 0 with ``first``, else
        the stage's others; every group the op runs returns it, only the
        tapped groups' are used)."""
        groups = {g for g in self.plan["groups"] if (g == 0) == first}
        offsets = {layer % 4 for layer in self.taps if layer // 4 in groups}
        if len(offsets) > 1:
            raise NotImplementedError(
                f"K3 prefill stage {self.stage}: DSpark aux layers {self.taps} "
                "tap different layers of the groups one op runs"
            )
        return offsets.pop() if offsets else None

    def state_shapes(self, window: int) -> list[tuple[tuple[int, ...], torch.dtype]]:
        """The shapes and dtypes of :meth:`zero_states`."""
        count = self.window_slots(window)
        kda, mla = self.plan["kda_layers"], self.plan["mla_layers"]
        groups = self._rank_loader.STAGE_HEAD_GROUPS
        rec = ((1, kda, count, groups, 3, 128, 128), torch.float32)
        hist = ((1, kda, count, groups, 3, 3, 3, 128), torch.bfloat16)
        shapes: list[tuple[tuple[int, ...], torch.dtype]] = [
            rec,
            hist,
            rec,
            hist,
            ((1, mla, window, 576), torch.bfloat16),
        ]
        if self.dsa is not None:
            shapes += [
                ((1, mla, window, 128), torch.uint8),
                ((1, mla, window), torch.uint8),
            ]
        return shapes

    def zero_states(self, window: int) -> list[torch.Tensor]:
        """The stage's KDA states (rec, hist, rec_at, hist_at) and MLA
        latents for a window (with ``dsa``, then the window's index key bytes
        and exponents), rank-leading as the ops take them. One device
        program builds them."""
        return list(self._zero_op(window)(self._device_one()))

    def _zero_op(self, window: int) -> Any:
        """An op returning each rank's :meth:`zero_states` (its operand, a
        device scalar, is not read)."""
        if window not in self._zero_ops:
            shapes = self._zero_shapes(window)
            suffix = "_dsa" if self.dsa is not None else ""
            self._zero_ops[window] = register_op(
                f"pallas::k3_prefill_stage{self.stage}{suffix}_zero_states_w{window}",
                self.mesh,
                lambda _: tuple(jnp.zeros(shape, dtype) for shape, dtype in shapes),
                (P(),),
                (P(AXIS),) * len(shapes),
                export_key=self.export_key("zero_states", window),
            )
        return self._zero_ops[window]

    def _call_group(self, window: int, op: Any, *operands: Any) -> Any:
        """``op(*operands)`` (a group op of ``window``), materialized under
        ``prefill_stage.stage_group_options(window)`` when it names any."""
        options = self._stage_kernels.stage_group_options(window)
        if not options:
            return op(*operands)
        from torch_tpu._internal.compiler_options import custom_compiler_options
        from torch_tpu._internal.sync import synchronize

        with custom_compiler_options(options):
            outputs = op(*operands)
            synchronize(list(outputs), wait=False)
        return outputs

    def _zero_shapes(self, window: int) -> list[tuple[tuple[int, ...], Any]]:
        """:meth:`state_shapes` with JAX dtypes."""
        from torch_tpu._internal.pallas.pallas import TORCH_TO_JAX_DTYPE_MAP

        return [
            (shape, TORCH_TO_JAX_DTYPE_MAP[dtype])
            for shape, dtype in self.state_shapes(window)
        ]

    def run(
        self,
        window: int,
        page_tokens: int,
        length,
        segments,
        pools,
        ids,
        local,
        *,
        tokens=None,
        prefix=None,
        blocks=None,
        states=None,
        index=None,
        index_slots=None,
        arena_desc=None,
        arena_count=None,
    ):
        """One packed window through the stage: ``tokens`` (the first
        stage: this core's token ids in SP order, ``[1, W/8]``) or the
        previous stage's ``prefix``/``blocks``; ``pools`` the stage's MLA
        layers' pools, in order, whose pages ``ids``/``local`` name
        (``kernels.CpPrefix``, in decode pages); with ``dsa``, ``index`` the
        stage's index-key cache (``pools.stage_index_cache``, read only) and
        ``index_slots`` each MLA layer's slot in it, in order. Returns
        ``(prefix, blocks, states, logits, routes, taps)``: ``states`` as
        :meth:`zero_states`, ``logits`` from the last stage only, ``routes``
        the busiest chip's route count per op (fused MoE: above
        ``prefill_stage.MOE_CAPACITY``, routes were dropped), ``taps`` the
        DSpark aux streams this stage computes, by layer (with ``taps``).
        ``arena_desc``/``arena_count``: the window's arena groups (``[count,
        5 * count]`` descriptors, the number in use), ``ids``/``local`` then
        each group's (``[1, count, ...]``); None: one arena holds the
        window's cached prefixes."""
        self.build(window, page_tokens)
        ops = self._prepared[window]
        if (self.dsa is None) != (index is None) or (index is None) != (
            index_slots is None
        ):
            raise ValueError(
                "K3 prefill stage: Kimi-K3.1 runs with its index-key cache and slots"
            )
        # The embedding first: the host work below then runs while it does.
        if self.stage == 0:
            prefix, blocks = ops["embed"](
                tokens, length, self.weights["io"]["embedding"]
            )
        if arena_desc is None and states is None:
            # One device program for both.
            ids, local, arena_desc, *states = ops["one_arena_zeros"](
                segments, ids, local
            )
            arena_count = self._device_one()
        else:
            if arena_desc is None:
                ids, local, arena_desc, arena_count = self._one_arena(
                    window, segments, ids, local
                )
            if states is None:
                states = self.zero_states(window)
        from torch_tpu._internal.sync import synchronize

        # Keeps the zero states and arena operands out of the group op's graph.
        synchronize(
            [prefix, blocks, *states, ids, local, arena_desc, arena_count], wait=False
        )
        kda_state, mla_state = list(states[:4]), list(states[4:])
        indexed = [[index, self._slot(slot)] for slot in index_slots or ()]
        routes, taps = [], {}
        for mla, group in enumerate(self.plan["groups"]):
            op = ops["group_first"] if group == 0 else ops["group"]
            if group not in self._groups:
                self._groups[group] = torch.tensor([group], dtype=torch.int32).to("tpu")
            outputs = self._call_group(
                window,
                op,
                prefix,
                blocks,
                *kda_state,
                *mla_state,
                length,
                self._groups[group],
                segments,
                pools[mla],
                ids,
                local,
                arena_desc,
                arena_count,
                *(indexed[mla] if indexed else ()),
                *self._group_weights(group - self.plan["slots"]["mla"][0]),
            )
            prefix, blocks, kda_state = outputs[0], outputs[1], outputs[2:6]
            mla_state = outputs[6 : 6 + len(mla_state)]
            busiest, *tap = outputs[6 + len(mla_state) :]
            routes.append(busiest)
            if tap:
                taps[4 * group + self.tap_offset(group == 0)] = tap[0]
        logits = None
        if self.plan["final"]:
            logits, *mla_state, busiest = ops["final"](
                prefix,
                blocks,
                *mla_state,
                length,
                segments,
                pools[-1],
                ids,
                local,
                arena_desc,
                arena_count,
                *(indexed[-1] if indexed else ()),
                *self._flat(*self.final_weights),
            )
            routes.append(busiest)
        return (
            prefix,
            blocks,
            [*kda_state, *mla_state],
            logits,
            routes,
            taps,
        )


# The windows a serving step runs in: a step's tokens plus up to a decode page
# of padding per sequence.
STAGE_WINDOWS = (512, 1024, 2048, 4096, 8192, 16384)
# Residual snapshots a PP4 stage hands on: stage s adds snapshots 2s and
# 2s + 1, and the last stage reads the first six (handoff_snapshots).
HANDOFF_SNAPSHOTS = 6
SNAPSHOT_LAYERS = 12  # a block snapshot per 12 layers
SNAPSHOT = "residual_snapshot_{}"
# With the MLA DSpark draft: a tapped stream from the stage that taps it to the
# last (which computes the draft's context latents), by layer (K3: layer 3).
DRAFT_TAP = "draft_tap_{}"


@dataclasses.dataclass
class _StageRequest:
    """A request between its steps: the tokens computed so far and its KDA
    state after them (``[1, kda, 1, ...]`` recurrent and conv; None: zero)."""

    req_id: str
    start: int
    state: tuple[torch.Tensor, torch.Tensor] | None = None
    # The DSpark ring draft's ring (cache, meta) after ``start`` tokens.
    ring: tuple[torch.Tensor, torch.Tensor] | None = None


class KimiPrefillStage:
    """The K3 prefill's pipeline stage ``stage`` on one host's cores
    (:class:`PipelineStage`): a step's scheduled tokens are packed into one
    window (sequences at decode-page offsets), run through the stage's
    layers, their pages and KDA states written into vLLM's pools for the KV
    connector, and the residual stream with its snapshots handed on; the
    last stage chooses the first token of each finished prompt.

    Pools (``layout.stage_cache_layout``): a block is ``STAGE_SPLIT`` decode
    blocks. With 2048-token blocks under PCP8, chunk ``k`` (2048 tokens) of a
    request is on core ``k % 8`` at block-table column ``k // 8``: the
    decoder's pages ``4 k .. 4 k + 3``, of its DCP ranks ``4 (k % 8) + i`` in
    the same column. A KDA state block holds the core's head shards, shard
    ``g`` in decode block ``g`` as TP32 rank ``4 core + g`` keeps it.
    """

    # PP4's; __init__ sets the configured depth's.
    stages = STAGES
    handoff_snapshots = HANDOFF_SNAPSHOTS

    def __init__(
        self,
        config: MegakernelEngineConfig,
        presharded: Path,
        *,
        stage: int,
        mesh: Any,
        core: int,
        draft: Path | None = None,
    ) -> None:
        """``draft``: the DSpark draft. The last stage computes the MLA
        draft's (``Inferact/Kimi-K3-DSpark``) context latents into the
        draft's KV cache layers, or a ring draft's (``draft_ring``) ring into
        the draft rows of its KDA state blocks, for the decoder to draft
        with."""
        self.config = config
        self.presharded = Path(presharded)
        self.stage, self.mesh, self.core = stage, mesh, core
        self.stages = int(config.pipeline_parallel_size)
        self.page_tokens = config.block_size  # one core's chunk
        self.decode_page = self.page_tokens // STAGE_SPLIT
        self.slots = stage_slots(config)
        if config.max_num_seqs > self.slots and not config.step_rows_bounded:
            raise NotImplementedError(
                f"K3 prefill stage: --max-num-seqs above {self.slots} needs the "
                "pipeline chunk scheduler"
            )
        needed = config.max_num_batched_tokens
        if not config.step_rows_bounded:
            needed += self.slots * (self.decode_page - 1)
        if needed > STAGE_WINDOWS[-1]:
            raise NotImplementedError(
                f"K3 prefill stage: a step of {config.max_num_batched_tokens} tokens "
                f"over {self.slots} sequences needs a window above {STAGE_WINDOWS[-1]}"
            )
        self.windows = tuple(w for w in STAGE_WINDOWS if w < needed) + (
            min(w for w in STAGE_WINDOWS if w >= needed),
        )
        # The most cached prefix tokens a window's sequences hold in all, and
        # a core's share in decode pages (a chunk of rounding per sequence).
        self.capacity = max(self.windows[-1], -(-config.max_model_len // 4096) * 4096)
        self.cp_pages = (
            -(-(self.capacity // CORES + self.slots * self.page_tokens) // 1024)
            * 1024
            // self.decode_page
        )
        aux_layers: tuple[int, ...] = ()
        ring_draft = False
        if draft is not None:
            mla, dspark = kernel_modules("dspark_mla", "dspark")
            ring_draft = not mla.is_mla_draft(Path(draft))
            config_class = dspark.DraftConfig if ring_draft else mla.MlaDraftConfig
            aux_layers = tuple(config_class.from_checkpoint(Path(draft)).aux_layers)
        taps = draft_taps(aux_layers)
        self.program = StagePrefillProgram(
            stage,
            mesh,
            core,
            self.capacity,
            self.slots,
            taps=taps,
            dsa=config.dsa,
            synthetic_indexer=config.synthetic_indexer,
            stages=self.stages,
        )
        self.last = bool(self.program.plan["final"])
        # The "rows" sparse attention runs a window's cached prefixes in arena
        # groups (prefill_stage.make_mla_layer_stage), so a step never splits.
        self.arena_groups = (
            config.dsa is not None
            and kernel_config.active().mla_sparse_prefill == "rows"
        )
        # Taps of stages before the last ride the hand-offs to it: each
        # entry's layer.
        last_plan = self.program._stage_kernels.stage_plan(self.stages - 1, self.stages)
        self.handoff_taps = handoff_taps(taps, last_plan)
        self.handoff_snapshots = handoff_snapshots(last_plan["first"])
        self.draft = None
        self.ring = None
        # DSpark ring slots of ring layers before the last stage: in the last
        # MLA layer's pool (pools.ring_pool_slots; PP8: 9, PP4: 0).
        self.ring_pool_slots = 0
        if draft is not None and ring_draft:
            (dspark,) = kernel_modules("dspark")
            self.ring_pool_slots = ring_pool_slots(
                last_plan["kda_layers"], dspark.RING_STATE_LAYERS
            )
            if self.ring_pool_slots != config.ring_pool_slots:
                raise RuntimeError(
                    f"K3 prefill: the last of {self.stages} stages keeps "
                    f"{self.ring_pool_slots} DSpark ring slots in the pool of layer "
                    f"{RING_POOL_LAYER}; the engine config says "
                    f"{config.ring_pool_slots}"
                )
        if draft is not None and self.last and ring_draft:
            from vllm_torchtpu.megakernel.kimi_k3.draft_ring import StageRing

            self.ring = StageRing(mesh, core, CORES, AXIS, Path(draft), self.presharded)
        elif draft is not None and self.last:
            from vllm_torchtpu.megakernel.kimi_k3.draft_mla_prefill import (
                PrefillDraftLatents,
            )

            held = 32 // CORES  # the TP32 ranks a core stands for
            self.draft = PrefillDraftLatents(
                mesh,
                core,
                AXIS,
                Path(draft),
                self.presharded,
                config.max_model_len,
                fc_ranks=tuple(range(held * core, held * (core + 1))),
            )
        self._kernels = self.program._kernels
        self._requests: dict[str, _StageRequest] = {}
        self._null: set[str] = set()  # timing and warm-up requests
        self._raw: list[torch.Tensor] = []
        self._mla_raw: tuple[int, ...] = ()
        self._kda_raw: tuple[int, ...] = ()
        self._draft_raw: tuple[int, ...] = ()
        # Kimi-K3.1's index-key cache (pools.stage_index_cache) and each stage
        # MLA layer's slot in it; None and empty for K3.
        self._index: torch.Tensor | None = None
        self._index_slot: dict[int, int] = {}
        self._mla_group = 0
        self._kda_groups: list[tuple[int, int]] = []
        self._ring_sites: tuple[Any, ...] = ()  # the ring's (_place_ring)
        self._table_widths: tuple[int, ...] = ()
        self._ops: dict[Any, Any] = {}
        self._loaded = False

    # ------------------------------------------------------------ PipelineStage
    def handoff_template(self) -> Mapping[str, tuple[tuple[int, ...], torch.dtype]]:
        row = ((HIDDEN,), torch.bfloat16)
        return {
            HIDDEN_STATES: row,
            **{SNAPSHOT.format(i): row for i in range(self.handoff_snapshots)},
            **{name: row for name in self.handoff_taps},
        }

    def max_rows(self) -> int:
        return self.windows[-1] // CORES

    def rows(self, step_input: StepInput) -> int:
        return sum(window for window, _ in self._plan(step_input.requests)) // CORES

    def row_layout(self) -> tuple[int, int]:
        budget = self.config.max_num_batched_tokens
        return self.decode_page, max(w for w in self.windows if w <= budget)

    def time_steps(self, points: Sequence[tuple[int, int]]) -> list[float]:
        """Each point's step time on this stage: the median of three null
        steps after a compiling one."""
        times = []
        for tokens, prefix in points:
            runs = []
            for _ in range(4):
                step = self._null_step(tokens, prefix)
                started = time.perf_counter()
                self._run_to_end(step)
                runs.append((time.perf_counter() - started) * 1e3)
            times.append(float(np.median(runs[1:])))
        return times

    # ------------------------------------------------------------ setup
    def load_weights(self) -> None:
        if not self._loaded:
            self.program.load_weights(self.presharded)
            if self.draft is not None:
                self.draft.load_weights()
            if self.ring is not None:
                self.ring.load_weights()
            self._loaded = True

    def bind_kv_caches(
        self, caches: Mapping[str, torch.Tensor], groups: Sequence[KVGroup]
    ) -> None:
        """The stage's layers' pools; ``groups`` say which block-table row
        holds a request's MLA pages and where each KDA layer's state blocks
        are."""
        self.load_weights()
        plan = self.program.plan
        layers = sorted(
            (
                layer_index(name),
                name,
                cache[0] if isinstance(cache, (list, tuple)) else cache,
            )
            for name, cache in caches.items()
            if plan["first"] <= layer_index(name) < plan["last"]
            and not name.endswith(INDEX_CACHE)
        )
        mla = [entry for entry in layers if is_mla_layer(entry[0])]
        kda = [entry for entry in layers if not is_mla_layer(entry[0])]
        kda_layers = [
            layer
            for layer in range(plan["first"], plan["last"])
            if not is_mla_layer(layer)
        ]
        if len(mla) != plan["mla_layers"]:
            raise RuntimeError(
                f"K3 prefill stage {self.stage}: expected {plan['mla_layers']} MLA "
                f"layers, found {len(mla)}"
            )
        self._index = stage_index_cache(caches, [layer for layer, _, _ in mla])
        if (self._index is None) != (self.config.dsa is None):
            raise RuntimeError(
                "K3 prefill stage: Kimi-K3.1 needs its index-key cache, "
                "Kimi-K3 has none"
            )
        self._index_slot = (
            {}
            if self._index is None
            else {layer: j for j, (layer, _, _) in enumerate(mla)}
        )
        # The MLA DSpark draft's layers (vLLM numbers them after the target's)
        # live on the last stage, which writes them.
        drafts = sorted(
            (
                layer_index(name),
                name,
                cache[0] if isinstance(cache, (list, tuple)) else cache,
            )
            for name, cache in caches.items()
            if layer_index(name) >= DRAFT_LAYER0
        )
        expected = 0 if self.draft is None else self.draft.config.layers
        if len(drafts) != expected:
            raise RuntimeError(
                f"K3 prefill stage {self.stage}: expected {expected} MLA DSpark draft "
                f"layers, found {len(drafts)}"
            )
        index_of: dict[int, int] = {}
        for _, _, tensor in layers + drafts:
            if tensor.data_ptr() not in index_of:
                index_of[tensor.data_ptr()] = len(self._raw)
                self._raw.append(tensor)
        self._mla_raw = tuple(index_of[t.data_ptr()] for _, _, t in mla)
        self._kda_raw = tuple(index_of[t.data_ptr()] for _, _, t in kda)
        self._kda_segments = kda_state_segments(
            kda_layers,
            [(layer, raw) for (layer, _, _), raw in zip(kda, self._kda_raw)],
        )
        self._draft_raw = tuple(index_of[t.data_ptr()] for _, _, t in drafts)
        layout = stage_cache_layout(
            self.config.kv_cache_dtype,
            tuple(layer for layer, _, _ in mla),
            tuple(layer for layer, _, _ in kda),
        )
        shapes = {tuple(t.shape[1:]) for t in self._raw}
        dtypes = {str(t.dtype).removeprefix("torch.") for t in self._raw}
        if shapes != {layout.block_shape} or dtypes != {layout.dtype}:
            raise NotImplementedError(
                f"K3 prefill stage: expected pools [blocks, {layout.block_shape}] "
                f"{layout.dtype}; vLLM allocated {sorted(shapes)} {sorted(dtypes)}"
            )
        if self._index is not None:
            index_shape = (
                self._raw[0].shape[0],
                plan["mla_layers"],
                STAGE_SPLIT * index_block_shape(self.decode_page)[0],
                128,
            )
            if (
                tuple(self._index.shape) != index_shape
                or self._index.dtype != torch.uint8
            ):
                raise RuntimeError(
                    f"K3 prefill stage: expected the index-key cache {index_shape} "
                    f"uint8; found {tuple(self._index.shape)} {self._index.dtype}"
                )
        of = {name: g for g, group in enumerate(groups) for name in group.layer_names}
        mla_groups = {of[name] for _, name, _ in mla + drafts}
        if len(mla_groups) != 1:
            raise RuntimeError(
                "K3 prefill stage: the MLA layers are in KV cache groups "
                f"{sorted(mla_groups)}"
            )
        self._mla_group = mla_groups.pop()
        self._kda_groups = [
            (of[name], int(groups[of[name]].block_size)) for _, name, _ in kda
        ]
        self._table_widths = tuple(int(group.table_width) for group in groups)
        if self.ring is not None:
            self._ring_sites = self._place_ring()

    def warmup(self) -> None:
        """Precompile every window's ops, then run a step filling each."""
        self._precompile()
        for window in self.windows:
            started = time.perf_counter()
            self._run_to_end(self._null_step(window, 0))
            if self.core == 0:
                logger.info(
                    "K3 prefill stage %d: %d-token window ready in %.1f s",
                    self.stage,
                    window,
                    time.perf_counter() - started,
                )
        # The KDA state pick and stack, once per window slot count.
        for window in {self.program.window_slots(w): w for w in self.windows}.values():
            recurrent, conv = self.program.zero_states(window)[:2]
            held = _StageRequest("", 0, self._slot_state(recurrent, conv, 0))
            materialize(self._stack_states([held], recurrent, conv)[0])

    def compilation_calls(self) -> list:
        """Each window's programs on shape-only operands: the embedding or
        landing, group ops, final op and pool write."""
        from vllm_torchtpu.megakernel.compilation import CompileCall

        program, plan = self.program, self.program.plan
        mla_raw = [self._raw[index] for index in self._mla_raw]
        indexed = self._index is not None
        calls = []

        def i32(*shape):
            return torch.empty(shape, dtype=torch.int32)

        for window in self.windows:
            count, rows = program.window_slots(window), window // CORES
            ops = program.build(window, self.decode_page)
            prefix = torch.empty((1, rows, HIDDEN), dtype=torch.bfloat16)
            blocks = torch.empty((1, 8, rows, HIDDEN), dtype=torch.bfloat16)
            states = [
                torch.empty(shape, dtype=dtype)
                for shape, dtype in program.state_shapes(window)
            ]
            mla_state = states[4:]
            control = (i32(1), i32(5 * count))
            arena = (
                i32(1, count, 1 + self.cp_pages),
                i32(1, count, 2 * count),
                i32(count, 5 * count),
                i32(1),
            )
            index = (self._index, i32(1)) if indexed else ()
            if self.stage == 0:
                calls.append(
                    CompileCall(
                        ops["embed"],
                        (i32(1, rows), i32(1), program.weights["io"]["embedding"]),
                        {},
                        priority=count,
                    )
                )
            if self.stage > 0:
                handoff = torch.empty((rows, HIDDEN), dtype=torch.bfloat16)
                calls.append(
                    CompileCall(
                        self._land_op(window, rows),
                        (i32(1), *(handoff,) * (1 + self.handoff_snapshots)),
                        {},
                        priority=count,
                    )
                )
            for key in ("one_arena", "one_arena_zeros"):
                calls.append(
                    CompileCall(
                        ops[key],
                        (control[1], i32(1, 1 + self.cp_pages), i32(1, 2 * count)),
                        {},
                        priority=count,
                    )
                )
            calls.append(
                CompileCall(program._zero_op(window), (i32(1),), {}, priority=count)
            )
            group_weights = program._group_weights(0)
            for key in ("group_first", "group"):
                if key not in ops:
                    continue
                calls.append(
                    CompileCall(
                        ops[key],
                        (
                            prefix,
                            blocks,
                            *states,
                            control[0],
                            i32(1),
                            control[1],
                            mla_raw[0],
                            *arena,
                            *index,
                            *group_weights,
                        ),
                        program._stage_kernels.stage_group_options(window),
                        priority=8 * count + 2,
                    )
                )
            if plan["final"]:
                calls.append(
                    CompileCall(
                        ops["final"],
                        (
                            prefix,
                            blocks,
                            *mla_state,
                            *control,
                            mla_raw[-1],
                            *arena,
                            *index,
                            *program._flat(*program.final_weights),
                        ),
                        {},
                        priority=8 * count + 1,
                    )
                )
            drafts = ()
            if self.draft is not None:
                layers = self.draft.config.layers
                drafts = (torch.empty((1, layers, window, 576), dtype=torch.bfloat16),)
            calls.append(
                CompileCall(
                    self._write_op(window, count, bool(drafts)),
                    (
                        mla_state[0],
                        states[0],
                        states[1],
                        *mla_state[1:],
                        *drafts,
                        *self._pools(),
                        i32(1, window // self.decode_page),
                        i32(count * len(self._kda_groups)),
                    ),
                    {},
                    priority=count,
                )
            )
            if self.ring is not None:
                c, ring = self.ring.config, self.ring
                cache = torch.empty(
                    (1, ring.heads, c.layers, c.window, 2 * c.head_dim),
                    dtype=torch.bfloat16,
                )
                calls.append(
                    CompileCall(
                        ring._update_op(window, count),
                        (
                            blocks,
                            *(prefix,) * len(ring.tapped),
                            i32(window),
                            i32(window),
                            i32(count),
                            i32(count),
                            *ring.weights,
                            *(cache,) * count,
                            *(i32(2),) * count,
                        ),
                        {},
                        priority=count,
                    )
                )
        return calls

    def _precompile(self) -> None:
        """Export :meth:`compilation_calls` spread over the stage's workers,
        then compile them spread over each host's workers."""
        from vllm_torchtpu.megakernel.compilation import compile_ops
        from vllm_torchtpu.megakernel.export_cache import prepare_distributed

        started = time.perf_counter()
        calls = self.compilation_calls()
        calls.sort(key=lambda call: call.priority, reverse=True)
        group = _stage_group()
        prepare_distributed(calls, group)
        exported = time.perf_counter()
        compile_ops(calls, group)
        if self.core == 0:
            logger.info(
                "K3 prefill stage %d: %d programs exported in %.1f s, compiled in "
                "%.1f s",
                self.stage,
                len(calls),
                exported - started,
                time.perf_counter() - exported,
            )

    # ------------------------------------------------------------ steps
    def _plan(self, rows: Sequence[RequestInput]):
        """The step's windows, ``[(size, [(piece, offset)])]``: one, whose
        cached prefixes run in arena groups, or without them (not the "rows"
        sparse attention) several when the sequences' cached prefixes
        overflow one window's arena. They run one after another and hand on
        their rows end to end, at most the largest window's (one sequence
        per window if packing exceeds it)."""
        pieces = [
            Piece(i, row.computed, row.end, None, self.decode_page)
            for i, row in enumerate(rows)
            if row.scheduled > 0
        ]
        if not pieces:
            return []
        largest = self.windows[-1]
        capacity = len(pieces) * self.capacity if self.arena_groups else self.capacity
        packed = pack_windows(pieces, self.windows, self.slots, capacity)
        if sum(window for window, _ in packed) > largest:
            packed = pack_windows(pieces, self.windows, 1, self.capacity)
        if sum(window for window, _ in packed) > largest:
            raise RuntimeError(
                "K3 prefill stage: a step's windows "
                f"{[window for window, _ in packed]} exceed the {largest}-row hand-off"
            )
        return packed

    def step(self, step_input: StepInput) -> StepOutput:
        if not self._raw:
            raise RuntimeError(
                "K3 prefill stage: a request arrived before the KV pools were bound"
            )
        if step_input.copies:
            self._copy_blocks([(int(a), int(b)) for a, b in step_input.copies])
        for req in step_input.finished:
            self._requests.pop(req, None)
        rows = step_input.requests
        if len(rows) > self.slots:
            raise RuntimeError(
                f"K3 prefill stage: {len(rows)} rows exceed {self.slots} slots"
            )
        plan = self._plan(rows)
        assert plan, "a step without tokens"
        outputs, start = [], 0
        for window, members in plan:
            outputs.append(self._window(step_input, window, members, start))
            start += window // CORES
        if not self.last:
            return StepOutput(
                tokens=None,
                hidden={
                    name: torch.cat([out[name] for out in outputs])
                    if len(outputs) > 1
                    else outputs[0][name]
                    for name in outputs[0]
                },
            )
        # One window's logits as is: the first-token gather reads its slots.
        logits = (
            outputs[0]
            if len(outputs) == 1
            else torch.cat(
                [
                    out[: len(members)]
                    for out, (_, members) in zip(outputs, plan, strict=True)
                ]
            )
        )
        members = [member for _, window_members in plan for member in window_members]
        return StepOutput(self._first_tokens(rows, logits, members))

    def _window(self, step_input: StepInput, window: int, members, start: int):
        """One of a step's windows through the stage, its hand-off rows from
        row ``start`` of the step's: its hand-off, or on the last stage its
        sequences' logits."""
        rows = step_input.requests
        count = self.program.window_slots(window)
        states = [self._request(rows[piece.row], piece) for piece, _ in members]
        tokens = np.zeros(window, np.int32)
        offsets, lengths, bases, cached, finals = [], [], [], [], []
        base = 0
        for piece, offset in members:
            row = rows[piece.row]
            tokens[offset : offset + piece.length] = row.token_ids[
                piece.start : piece.end
            ]
            offsets.append(offset)
            lengths.append(piece.length)
            bases.append(base)
            cached.append(piece.start)
            base += piece.start
            finals.append(
                kda_blocks_at_length(row.block_tables, self._kda_groups, piece.end)
            )
        unused = count - len(members)
        descriptor = (
            offsets
            + [window] * unused
            + lengths
            + [0] * unused
            + [0] * count  # no checkpoints
            + bases
            + [base] * unused
            + cached
            + [0] * unused
        )
        finals += [np.zeros(len(self._kda_groups), np.int32)] * unused
        groups = (
            arena_groups(
                [piece.start for piece, _ in members], self.capacity, self.decode_page
            )
            if self.arena_groups
            else [list(range(len(members)))]
        )
        if len(groups) == 1:
            ids, local, table = self._cp_operands(rows, window, members, count)
            arena = {}
        else:
            ids, local, table, arena = self._group_operands(
                rows, window, members, count, groups
            )
        # None: run builds the zero states, with the one-arena operands.
        initial = None
        if any(state.state is not None for state in states):
            initial = self.program.zero_states(window)
            initial[0], initial[1] = self._stack_states(states, *initial[:2])
        inputs: dict[str, Any] = {}
        if self.stage == 0:
            order = self._kernels.sp_order(window, CORES)
            local_rows = window // CORES
            mine = tokens[order[self.core * local_rows : (self.core + 1) * local_rows]]
            inputs["tokens"] = torch.from_numpy(mine[None]).to("tpu")
        else:
            assert step_input.hidden is not None
            inputs["prefix"], inputs["blocks"] = self._land(
                step_input.hidden, window, start
            )
        extent = members[-1][1] + members[-1][0].length
        prefix, blocks, out, logits, _, taps = self.program.run(
            window,
            self.decode_page,
            _device_i32([extent]),
            _device_i32(descriptor),
            [self._raw[index] for index in self._mla_raw],
            ids,
            local,
            states=initial,
            index=self._index,
            index_slots=None
            if self._index is None
            else [self._index_slot[layer] for layer in sorted(self._index_slot)],
            **arena,
            **inputs,
        )
        recurrent, conv, _, _, latents, *keys = out
        draft = None
        if self.draft is not None:
            assert step_input.hidden is not None
            positions = np.full(window, -1, np.int32)
            for piece, offset in members:
                positions[offset : offset + piece.length] = np.arange(
                    piece.start, piece.end
                )
            handed = self._handed_taps(step_input, start, window)
            streams = {
                layer: prefix
                if layer == FINAL_LAYER
                else handed[layer]
                if layer in handed
                else taps[layer]
                for layer in self.draft.tapped
            }
            draft = self.draft.latents(
                window,
                blocks,
                streams,
                positions,
                self._kernels.sp_order(window, CORES),
            )
        rings = None
        if self.ring is not None:
            rings = self._update_rings(
                window,
                count,
                members,
                states,
                blocks,
                {**taps, **self._handed_taps(step_input, start, window)},
                prefix,
            )
        self._write(
            window,
            count,
            latents,
            recurrent,
            conv,
            table,
            np.concatenate(finals),
            draft,
            keys,
        )
        if rings is not None:
            # Unused slots write an empty ring into the null block, as the states.
            self._write_rings(rings, np.concatenate(finals))
        for s, ((piece, _), state) in enumerate(zip(members, states, strict=True)):
            state.start = piece.end
            if rings is not None:
                state.ring = rings[s]
            if piece.end >= rows[piece.row].num_prompt_tokens:
                self._requests.pop(state.req_id, None)
            else:
                state.state = self._slot_state(recurrent, conv, s)
        if self.core == 0 and self.stage == 0:
            logger.debug(
                "K3 prefill stage: %d-token window: %s",
                window,
                ", ".join(
                    f"{rows[p.row].req_id} {p.start}..{p.end - 1}@{o}"
                    for p, o in members
                ),
            )
        if self.last:
            return logits
        assert prefix is not None and blocks is not None
        hidden = {HIDDEN_STATES: prefix[0]}
        for i in range(self.handoff_snapshots):
            hidden[SNAPSHOT.format(i)] = blocks[0, i]
        for name, layer in self.handoff_taps.items():
            if layer in taps:
                hidden[name] = taps[layer][0]
            elif step_input.hidden is None:
                # A tap of a later stage: any rows until it computes them.
                hidden[name] = prefix[0]
            else:
                assert step_input.hidden is not None
                hidden[name] = step_input.hidden[name][start : start + window // CORES]
        return hidden

    def _request(self, row: RequestInput, piece: Piece) -> _StageRequest:
        state = self._requests.get(row.req_id)
        if state is None or state.start != piece.start:
            if piece.start % self.decode_page:
                raise RuntimeError(
                    f"K3 prefill stage: request {row.req_id} resumes at token "
                    f"{piece.start}; expected a {self.decode_page}-token page boundary"
                )
            state = _StageRequest(row.req_id, piece.start)
            if piece.start and row.req_id not in self._null:
                blocks = kda_blocks_at_length(
                    row.block_tables, self._kda_groups, piece.start
                )
                state.state = self._read_states(blocks)
                if self.ring is not None:
                    state.ring = self._read_ring(blocks, piece.start)
            self._requests[row.req_id] = state
        return state

    def _handed_taps(self, step_input: StepInput, start: int, window: int):
        """The aux streams earlier stages tapped (:attr:`handoff_taps`), this
        window's rows of the hand-off, by layer."""
        if not self.handoff_taps:
            return {}
        assert step_input.hidden is not None
        return {
            layer: handoff_rows(
                step_input.hidden[name], start, window // CORES
            ).unsqueeze(0)
            for name, layer in self.handoff_taps.items()
        }

    def _update_rings(self, window, count, members, states, blocks, taps, prefix):
        """The window's rows into its sequences' DSpark rings (``StageRing``):
        each slot's ring after the window (unused slots: empty rings).
        ``taps``: the aux streams by layer, this stage's and those handed on
        from earlier stages."""
        assert self.ring is not None
        positions = np.full(window, -1, np.int32)
        sequences = np.full(window, -1, np.int32)
        ends, rings = [], []
        for s, ((piece, offset), state) in enumerate(zip(members, states, strict=True)):
            positions[offset : offset + piece.length] = np.arange(
                piece.start, piece.end
            )
            sequences[offset : offset + piece.length] = s
            ends.append(piece.end)
            if state.ring is None:
                state.ring = self.ring.empty(piece.start)
            rings.append(state.ring)
        unused = count - len(members)
        ends += [-1] * unused
        rings += [self.ring.zero()] * unused
        # The ring update takes rows in ownership order.
        order = self._kernels.sp_order(window, CORES)
        streams = {
            layer: prefix if layer == FINAL_LAYER else taps[layer]
            for layer in self.ring.tapped
        }
        after, _ = self.ring.update(
            blocks,
            streams,
            positions[order],
            sequences[order],
            ends,
            [-1] * count,
            rings,
        )
        return after

    def _place_ring(self) -> tuple[Any, ...]:
        """Where the last stage keeps each sequence's ring, one decode block
        (a held TP32 rank's half) at a time (``pools.ring_sites``)."""
        assert self.ring is not None
        dspark = self.ring.dspark
        packed = len(self._kda_raw) != len(self._kda_segments)
        pool_slots = self.ring_pool_slots
        if (
            self.ring.held != STAGE_SPLIT
            or (
                not packed
                and len(self._kda_raw) + pool_slots != dspark.RING_STATE_LAYERS
            )
            or (packed and pool_slots)
        ):
            raise NotImplementedError(
                f"the last stage's {len(self._kda_raw)} KDA layers and {pool_slots} "
                f"pool slots x {STAGE_SPLIT} shards do not hold the ring's "
                f"{dspark.RING_STATE_LAYERS} x {self.ring.held} (packed: {packed})"
            )
        slots = (
            [self._index_slot[LAYOUT.attention_layers[m]] for m in RING_INDEX_SLOTS]
            if packed
            else []
        )
        return ring_sites(
            self._kda_raw,
            [g for g, _ in self._kda_groups],
            packed,
            self._mla_raw[-1],
            slots,
            0 if self._index is None else int(self._index.shape[2]) // STAGE_SPLIT,
            dspark,
            self.ring.config,
            pool_slots,
        )

    def _ring_pools(self) -> list[torch.Tensor]:
        """The tensors the rings' sites are in: the pools, and with packed KDA
        states the index-key cache."""
        if len(self._kda_raw) == len(self._kda_segments):
            return self._raw
        return self._pools()

    def _write_rings(self, rings, kda_blocks: np.ndarray) -> None:
        """Each sequence's ring, as its held TP32 ranks' halves, into its sites
        (``_ring_sites``; ``kda_blocks`` ``[n * kda]``, as the final
        states)."""
        assert self.ring is not None
        count = len(rings)
        key = ("write_rings", count)
        if key not in self._ops:
            ring, split = self.ring, STAGE_SPLIT
            num_raw, num_pools = len(self._raw), len(self._ring_pools())
            sites = self._ring_sites

            def body(*args):
                pools = args[:num_raw]
                index = args[num_raw] if num_pools > num_raw else None
                blocks = args[num_pools]
                caches = args[num_pools + 1 : num_pools + 1 + count]
                metas = args[num_pools + 1 + count :]
                raws = [p.reshape(-1, DECODE_PAGE_ROWS, *p.shape[2:]) for p in pools]
                packed = ring.pack(
                    jnp.stack([cache[0] for cache in caches]), jnp.stack(metas)
                )  # [n, held, layers, rows, lanes]
                shards = split * blocks.reshape(count, -1)[:, :, None] + jnp.arange(
                    split
                )
                raws, index = write_ring(
                    raws,
                    index,
                    sites,
                    packed.reshape(count * split, -1, packed.shape[-1]),
                    lambda column: shards[:, column].reshape(-1),
                    split,
                )
                written = tuple(
                    raw.reshape(p.shape) for raw, p in zip(raws, pools, strict=True)
                )
                return written + (() if index is None else (index,))

            self._ops[key] = register_op(
                f"pallas::k3_prefill_stage{self.stage}_write_rings{count}_r{num_pools}",
                self.mesh,
                body,
                (P(AXIS),) * num_pools + (P(),) + (P(AXIS),) * count + (P(),) * count,
                (P(AXIS),) * num_pools,
                donate_argnums=tuple(range(num_pools)),
                export_key=repr(
                    ("stage_write_rings", self.stage, count, sites, num_pools)
                    + (("fp8_ring",) if kernel_config.active().draft_ring_fp8 else ())
                ),
            )
        new = self._ops[key](
            *self._ring_pools(),
            _device_i32(kda_blocks),
            *(cache for cache, _ in rings),
            *(meta for _, meta in rings),
        )
        self._adopt(new, self._ring_pools())

    def _read_ring(self, blocks: np.ndarray, length: int):
        """A resumed request's ring from the sites of its last-stage KDA state
        blocks (``[kda]``) for ``length`` tokens: ``(cache, meta)``, an empty
        ring covering ``length`` where they hold none for it."""
        assert self.ring is not None
        key = "read_ring"
        if key not in self._ops:
            ring, dspark, c = self.ring, self.ring.dspark, self.ring.config
            num_raw, num_pools = len(self._raw), len(self._ring_pools())
            split = STAGE_SPLIT
            sites = self._ring_sites
            shape = (split, dspark.RING_STATE_LAYERS, dspark.RING_BLOCK_ROWS, -1)
            fp8 = kernel_config.active().draft_ring_fp8

            def body(*args):
                pools = args[:num_raw]
                index = args[num_raw] if num_pools > num_raw else None
                ids, length = args[num_pools], args[num_pools + 1]
                raws = [p.reshape(-1, DECODE_PAGE_ROWS, *p.shape[2:]) for p in pools]
                packed = read_ring(
                    raws,
                    index,
                    sites,
                    lambda column: split * ids[column]
                    + jnp.arange(split, dtype=jnp.int32),
                    dspark.RING_STATE_LAYERS * dspark.RING_BLOCK_ROWS,
                    split,
                    dtype=jnp.int32 if fp8 else jnp.bfloat16,
                ).reshape(shape)  # [held, layers, rows, lanes]
                share = dspark.RANKS // c.kv_heads
                out = [
                    dspark.unpack_ring_bf16(
                        c,
                        packed[share * h],
                        packed[share * h + 1],
                        0,
                        length[0],
                        fp8=fp8,
                    )
                    for h in range(ring.heads)
                ]
                cache = jnp.stack([r for r, _ in out])[None]
                return cache, out[0][1]

            self._ops[key] = register_op(
                f"pallas::k3_prefill_stage{self.stage}_read_ring_r{num_pools}",
                self.mesh,
                body,
                (P(AXIS),) * num_pools + (P(), P()),
                (P(AXIS), P()),
                export_key=repr(
                    ("stage_read_ring", self.stage, sites, dataclasses.astuple(c))
                    + (("fp8_ring",) if fp8 else ())
                ),
            )
        return self._ops[key](
            *self._ring_pools(), _device_i32(blocks), _device_i32([length])
        )

    def _read_states(self, blocks: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """The KDA states in state blocks ``blocks`` (one per KDA layer with a
        KV cache group), as the ops take one sequence's: ``[1, kda, 1, 4, ...]``
        recurrent and conv."""
        if "read" not in self._ops:
            num_raw, split = len(self._raw), STAGE_SPLIT
            kda_segments = self._kda_segments

            def body(*args):
                pools, blocks = args[:num_raw], args[num_raw]
                raws = [p.reshape(-1, DECODE_PAGE_ROWS, *p.shape[2:]) for p in pools]
                recurrent, conv = [], []

                def ids_of(column):
                    return split * blocks[column] + jnp.arange(split, dtype=jnp.int32)

                for segments in kda_segments:
                    ssm, taps = read_kda_state(raws, segments, ids_of)
                    recurrent.append(
                        ssm[:, : 3 * 128 * 128].reshape(split, 3, 128, 128)
                    )
                    conv.append(taps[:, : 3 * 3 * 3 * 128].reshape(split, 3, 3, 3, 128))
                return (
                    jnp.stack(recurrent)[None, :, None],
                    jnp.stack(conv)[None, :, None],
                )

            self._ops["read"] = register_op(
                f"pallas::k3_prefill_stage{self.stage}_read_states_r{num_raw}",
                self.mesh,
                body,
                (P(AXIS),) * num_raw + (P(),),
                (P(AXIS), P(AXIS)),
            )
        recurrent, conv = self._ops["read"](*self._raw, _device_i32(blocks))
        return recurrent, conv

    @staticmethod
    def _slot_state(recurrent, conv, slot: int):
        """Slot ``slot`` of a window's KDA states as whole ``[1, kda, 1,
        ...]`` tensors, picked by a device index: a slot view would compile
        into its reader once per slot."""
        index = torch.tensor([slot]).to(recurrent.device)
        return recurrent.index_select(2, index), conv.index_select(2, index)

    @staticmethod
    def _stack_states(states: list[_StageRequest], recurrent, conv):
        """The window slots' KDA states: each held one copied into its slot
        of the zero ``[1, kda, count, ...]`` ``recurrent`` and ``conv`` by a
        device index, one program per slot count."""
        for slot, state in enumerate(states):
            if state.state is not None:
                index = torch.tensor([slot]).to(recurrent.device)
                recurrent.index_copy_(2, index, state.state[0])
                conv.index_copy_(2, index, state.state[1])
        return recurrent, conv

    def _land(self, hidden: Mapping[str, torch.Tensor], window: int, start: int = 0):
        """The previous stage's hand-off rows ``start`` on as a window's
        ``prefix`` and ``blocks``: outputs of :meth:`_land_op` in the shapes
        the precompiled group op takes (a view would reach it as a
        reshape)."""
        from torch_tpu._internal.sync import synchronize

        stream = hidden[HIDDEN_STATES]
        snapshots = [hidden[SNAPSHOT.format(i)] for i in range(self.handoff_snapshots)]
        synchronize([stream, *snapshots], wait=False)
        prefix, blocks = self._land_op(window, int(stream.shape[0]))(
            _device_i32([start]), stream, *snapshots
        )
        return prefix, blocks

    def _land_op(self, window: int, total: int) -> Any:
        """``(start [1], stream, *snapshots) -> (prefix, blocks)``: rows
        ``start`` to ``start + W / 8`` of the ``total``-row hand-off as
        ``[1, W / 8, hidden]`` and the snapshots, zero-padded to eight, as
        ``[1, 8, W / 8, hidden]``."""
        key = ("land", window, total)
        if key in self._ops:
            return self._ops[key]
        rows = window // CORES

        def body(start, stream, *snapshots):
            def take(x):
                return jax.lax.dynamic_slice_in_dim(x, start[0], rows, axis=0)

            rest = jnp.zeros((8 - len(snapshots), rows, HIDDEN), stream.dtype)
            blocks = jnp.concatenate([jnp.stack([take(x) for x in snapshots]), rest])
            return take(stream)[None], blocks[None]

        self._ops[key] = register_op(
            f"pallas::k3_prefill_stage{self.stage}_land_w{window}_r{total}",
            self.mesh,
            body,
            (P(),) + (P(AXIS),) * (1 + self.handoff_snapshots),
            (P(AXIS), P(AXIS)),
            export_key=repr(
                ("prefill_stage_land", window, total, self.handoff_snapshots)
            ),
        )
        return self._ops[key]

    def _cp_operands(self, rows, window: int, members, count: int):
        """This core's context-parallel operands, in decode pages: its own
        prefix pages end to end (``[1, 1 + cp_pages]``: count, then block
        ids), each sequence's base and token count in them (``[1, 2 *
        count]``), and the decode page each window page writes (``[1, W /
        decode page]``; the null block for pages of other cores)."""
        ids, local, table = self._cp_lists(rows, window, members, count)
        return _device_i32([ids]), _device_i32([local]), _device_i32([table])

    def _group_operands(self, rows, window: int, members, count: int, groups):
        """:meth:`_cp_operands` of a window whose cached prefixes run in
        arena ``groups`` (lists of member indices): each group's prefix
        pages and bases (``[1, count, ...]``, the others' prefixes left out),
        the write table, and the program's ``arena_desc``/``arena_count``."""
        ids, local, descs = [], [], []
        for group in groups:
            mine, bases, table = self._cp_lists(
                rows, window, members, count, set(group)
            )
            ids.append(mine)
            local.append(bases)
            descs.append(group_descriptor(window, count, members, group))
        unused = count - len(groups)
        ids += [[0] * len(ids[0])] * unused
        local += [[0] * len(local[0])] * unused
        descs += [descs[0]] * unused
        arena = dict(
            arena_desc=_device_i32(descs), arena_count=_device_i32([len(groups)])
        )
        return _device_i32([ids]), _device_i32([local]), _device_i32([table]), arena

    def _cp_lists(self, rows, window: int, members, count: int, include=None):
        """:meth:`_cp_operands` as lists; with ``include`` (member indices),
        only those members' prefix pages."""
        split, own, bases, counts, cursor = STAGE_SPLIT, [], [], [], 0
        table = [0] * (window // self.decode_page)
        for index, (piece, offset) in enumerate(members):
            row = rows[piece.row].block_tables[self._mla_group]
            prefix_pages = piece.start // self.decode_page
            if include is not None and index not in include:
                prefix_pages = 0
            owned = [
                split * int(row[k // CORES]) + i
                for k in range(self.core, -(-prefix_pages // split), CORES)
                for i in range(min(split, prefix_pages - k * split))
            ]
            bases.append(cursor)
            counts.append(len(owned) * self.decode_page)
            own += owned
            cursor += len(owned) * self.decode_page
            first = piece.start // self.decode_page
            for j in range(piece.rows // self.decode_page):
                chunk, part = divmod(first + j, split)
                if chunk % CORES == self.core:
                    table[offset // self.decode_page + j] = (
                        split * int(row[chunk // CORES]) + part
                    )
        if len(own) > self.cp_pages:
            raise RuntimeError(
                f"K3 prefill stage: this core's prefix share {len(own)} pages "
                f"exceeds {self.cp_pages}"
            )
        unused = count - len(members)
        ids = [len(own)] + own + [0] * (self.cp_pages - len(own))
        local = bases + [cursor] * unused + counts + [0] * unused
        return ids, local, table

    def _write(
        self,
        window,
        count,
        latents,
        recurrent,
        conv,
        table,
        kda_blocks,
        draft=None,
        keys=(),
    ) -> None:
        drafts = () if draft is None else (draft,)
        new = self._write_op(window, count, bool(drafts))(
            latents,
            recurrent,
            conv,
            *keys,
            *drafts,
            *self._pools(),
            table,
            _device_i32(kda_blocks),
        )
        self._adopt(new, self._pools())

    def _pools(self) -> list[torch.Tensor]:
        """The pools a block copy covers: the unified pools, then the
        index-key cache (its axis 0 is the block ID too)."""
        return self._raw + ([] if self._index is None else [self._index])

    def _adopt(self, new, olds=None) -> None:
        for old, fresh in zip(olds or self._raw, new, strict=True):
            if fresh is not old:
                old.set_(fresh)  # donated in place: keep vLLM's tensor identity

    def _write_op(self, window: int, count: int, draft: bool = False) -> Any:
        """``(latents, recurrent, conv, [key bytes, exponents,] [draft,]
        *pools, [index,] table, kda_blocks) -> pools[, index]``: each window
        page's latents (and with ``draft`` the MLA DSpark draft's, ``[n,
        layers, W, 576]``) into its decode page (``table``), with Kimi-K3.1
        its index keys (``[n, layers, W, 128]`` and ``[n, layers, W]``) into
        the same page of the index-key cache, and each slot's final KDA
        states, head shard ``g`` into decode block ``4 b + g`` of its block
        ``b`` (``kda_blocks``: ``[count * kda]``)."""
        key = ("write", window, count, draft)
        if key in self._ops:
            return self._ops[key]
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_prefill

        num_raw, mla_raw, kda_raw = len(self._raw), self._mla_raw, self._kda_raw
        kda_segments = self._kda_segments
        indexed = self._index is not None
        num_pools = num_raw + indexed
        draft_raw = self._draft_raw if draft else ()
        lead = 3 + 2 * indexed + draft
        pages, split = window // self.decode_page, STAGE_SPLIT

        def body(*args):
            latents, recurrent, conv = args[:3]
            pools = args[lead : lead + num_raw]
            table, kda_blocks = args[lead + num_pools :]
            raws = [p.reshape(-1, DECODE_PAGE_ROWS, *p.shape[2:]) for p in pools]
            table, latents, recurrent, conv = (
                table[0],
                latents[0],
                recurrent[0],
                conv[0],
            )
            sources = [(latents[m], index) for m, index in enumerate(mla_raw)]
            if draft:
                drafts = args[lead - 1][0]
                sources += [(drafts[d], index) for d, index in enumerate(draft_raw)]
            for source, index in sources:
                rows = (
                    jnp.pad(source, ((0, 0), (0, 64)))
                    .astype(raws[index].dtype)
                    .reshape(pages, *raws[index].shape[1:])
                )

                def write_page(p, pool, rows=rows):
                    return jax.lax.dynamic_update_index_in_dim(
                        pool,
                        jax.lax.dynamic_index_in_dim(rows, p, keepdims=False),
                        table[p],
                        axis=0,
                    )

                raws[index] = jax.lax.fori_loop(0, pages, write_page, raws[index])
            shards = split * kda_blocks.reshape(count, -1)[:, :, None] + jnp.arange(
                split
            )
            for k, segments in enumerate(kda_segments):
                write_kda_state(
                    raws,
                    segments,
                    lambda c: shards[:, c].reshape(-1),
                    recurrent[k].reshape(count * split, -1),
                    conv[k].reshape(count * split, -1).astype(jnp.bfloat16),
                )
            written = tuple(
                raw.reshape(p.shape) for raw, p in zip(raws, pools, strict=True)
            )
            if not indexed:
                return written
            index_cache = dsa_prefill.commit_index_pages(
                args[lead + num_raw], args[3][0], args[4][0], table, self.decode_page
            )
            return (*written, index_cache)

        self._ops[key] = register_op(
            f"pallas::k3_prefill_stage{self.stage}_write{'_d' if draft else ''}"
            f"{'_i' if indexed else ''}_c{count}_r{num_raw}_w{window}",
            self.mesh,
            body,
            (P(AXIS),) * (lead + num_pools) + (P(AXIS), P()),
            (P(AXIS),) * num_pools,
            donate_argnums=tuple(range(lead, lead + num_pools)),
            export_key=repr(
                (
                    "prefill_stage_write",
                    self.stage,
                    window,
                    count,
                    mla_raw,
                    kda_raw,
                    draft_raw,
                    indexed,
                    self.decode_page,
                )
            ),
        )
        return self._ops[key]

    def _copy_blocks(self, pairs: list[tuple[int, int]]) -> None:
        """vLLM's copy-on-write block copies, ``COPY_PAIRS`` per call."""
        for first in range(0, len(pairs), COPY_PAIRS):
            chunk = list(pairs[first : first + COPY_PAIRS])
            if self._index is not None:
                chunk = _copy_order(chunk)
            chunk += [(0, 0)] * (COPY_PAIRS - len(chunk))
            self._adopt(
                self._copy_op()(
                    *self._pools(),
                    _device_i32([a for a, _ in chunk]),
                    _device_i32([b for _, b in chunk]),
                ),
                self._pools(),
            )

    def _copy_op(self) -> Any:
        if "copy" not in self._ops:
            num_raw = len(self._pools())
            in_turn = self._index is not None

            def body(*args):
                raws, source, destination = (
                    args[:num_raw],
                    args[num_raw],
                    args[num_raw + 1],
                )
                if not in_turn:
                    return tuple(raw.at[destination].set(raw[source]) for raw in raws)
                return jax.lax.fori_loop(
                    0,
                    COPY_PAIRS,
                    lambda i, raws: tuple(
                        jax.lax.dynamic_update_index_in_dim(
                            raw, raw[source[i]], destination[i], 0
                        )
                        for raw in raws
                    ),
                    raws,
                )

            self._ops["copy"] = register_op(
                f"pallas::k3_prefill_stage{self.stage}_copy_blocks_r{num_raw}",
                self.mesh,
                body,
                (P(AXIS),) * num_raw + (P(), P()),
                (P(AXIS),) * num_raw,
                donate_argnums=tuple(range(num_raw)),
            )
        return self._ops["copy"]

    def _first_tokens(self, rows, logits, members) -> torch.Tensor:
        """The first token of each row that finished its prompt (``[rows,
        1]``, -1 elsewhere), chosen from the window's logits on the stage's
        cores with the decoder's in-op sampling (one compiled op over
        ``slots`` rows)."""
        count = self.slots
        slot = {piece.row: s for s, (piece, _) in enumerate(members)}
        done = {
            piece.row
            for piece, _ in members
            if piece.end >= rows[piece.row].num_prompt_tokens
        }
        keep = torch.tensor([i in done for i in range(count)], dtype=torch.bool).to(
            "tpu"
        )
        # One gather by a device index: row slices would compile per offset.
        picked = [slot[i] if i in done else 0 for i in range(count)]
        stacked = torch.where(
            keep[:, None],
            logits.index_select(0, torch.tensor(picked).to(logits.device)).float(),
            0.0,
        )
        params = np.zeros((count, 5), np.int32)
        params[:, 1] = np.float32(1).view(np.int32)
        for i, row in enumerate(rows):
            temperature, top_p, top_k, seed = row.sampling.as_tuple()
            params[i] = (
                np.float32(temperature).view(np.int32),
                np.float32(top_p).view(np.int32),
                top_k,
                seed & 0x7FFFFFFF,
                max(row.end - 1, 0),
            )
        sampled = any(row.sampling.temperature > 0 for row in rows)
        (tokens,) = self._sampler_op(sampled)(
            stacked, torch.from_numpy(params).to("tpu")
        )
        return torch.where(keep, tokens, torch.full_like(tokens, -1))[
            : max(len(rows), 1), None
        ]

    def _sampler_op(self, sampled: bool) -> Any:
        """``(logits [n, VOCAB] replicated, params [n, 5]) -> tokens [n]``,
        as the slice prefill's first-token op, over the stage's cores."""
        key = ("sampler", sampled)
        if key in self._ops:
            return self._ops[key]
        from jax.sharding import Mesh

        from vllm_torchtpu.megakernel.kimi_k3 import sampling

        width = VOCAB // CORES

        def body(logits, params):
            rank = jax.lax.axis_index(sampling.AXIS)
            local = jax.lax.dynamic_slice_in_dim(logits, rank * width, width, axis=1)
            chosen = sampling.greedy(local)
            if sampled:
                temperature, top_p = (
                    jax.lax.bitcast_convert_type(params[:, i], jnp.float32)
                    for i in (0, 1)
                )
                draws = sampling.sample_rows(
                    local,
                    jnp.where(temperature > 0, temperature, 1.0),
                    top_p,
                    params[:, 2],
                    params[:, 3],
                    params[:, 4],
                )
                chosen = jnp.where(temperature > 0, draws, chosen)
            return (chosen.astype(jnp.int32),)

        self._ops[key] = register_op(
            f"pallas::k3_prefill_stage_first_token{'_sampled' if sampled else ''}",
            Mesh(self.mesh.devices, axis_names=(sampling.AXIS,)),
            body,
            (P(), P()),
            (P(),),
        )
        return self._ops[key]

    def _null_step(self, tokens: int, prefix: int) -> StepInput:
        """A step of one ``tokens``-token request after ``prefix`` cached
        tokens whose block tables name only the null block; zeros as the
        hand-off. Its tokens are spread over the vocabulary: one repeated
        token routes the whole window to the same experts."""
        req_id = f"k3-stage-null-{tokens}-{prefix}"
        self._null.add(req_id)
        spread = np.arange(prefix + tokens, dtype=np.int64) * 7919 % (VOCAB - 1024)
        request = RequestInput(
            req_id=req_id,
            computed=prefix,
            scheduled=tokens,
            token_ids=spread.astype(np.int32),
            num_tokens=prefix + tokens,
            num_prompt_tokens=prefix + tokens,
            block_tables=tuple(np.zeros(w, np.int32) for w in self._table_widths),
        )
        step = StepInput(requests=[request])
        if self.stage > 0:
            rows = self.rows(step)
            step.hidden = {
                name: torch.zeros((rows, *shape), dtype=dtype).to("tpu")
                for name, (shape, dtype) in self.handoff_template().items()
            }
        return step

    def _run_to_end(self, step: StepInput) -> None:
        output = self.step(step)
        if output.tokens is not None:
            materialize(output.tokens)
        else:
            assert output.hidden is not None
            materialize(output.hidden[HIDDEN_STATES])
        for request in step.requests:
            self._requests.pop(request.req_id, None)
            self._null.discard(request.req_id)
