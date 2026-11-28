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
"""Kimi-K3 decode's device side: the weights, the KDA state slots and the
step ops over vLLM's unified pools.

:class:`DecodeOps` holds this rank's decoder weights and KDA slots and builds
the ops a decode step runs: the plain step per compiled batch size (powers of
two up to ``max_num_seqs``; a step pads to the next), the single-request
DSpark verify and the batched verify. :class:`Control` is the layout of the
replicated control vector those ops read and return updated. Which op a step
runs, and the requests' state between steps, are :class:`KimiDecoder`'s
(``decode``).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel.bridge import (
    hbm,
    kernel_mesh,
    materialize,
    register_op,
    report_load_stats,
    stream_to_device,
)
from vllm_torchtpu.megakernel.kimi_k3 import config as kernel_config
from vllm_torchtpu.megakernel.kimi_k3.dsa import unpack_mla_norms
from vllm_torchtpu.megakernel.kimi_k3.layout import CONV_HEAD_ROWS, NUM_LAYERS
from vllm_torchtpu.megakernel.kimi_k3.pools import (
    KDA_LAYERS,
    MLA_LAYERS,
    group_slots,
)
from vllm_torchtpu.megakernel.kimi_k3.program import TP_SIZE, VOCAB, kernel_modules

logger = init_logger(__name__)

AXIS = "tp"


def decode_batch_sizes(max_num_seqs: int) -> tuple[int, ...]:
    """The powers of two below ``--max-num-seqs``, and itself."""
    return tuple(
        sorted(
            {b for b in (1, 2, 4, 8, 16, 32, 64, 128) if b < max_num_seqs}
            | {max_num_seqs}
        )
    )


# Attention DP's compiled plain-decode batches (DP row ownership).
DP_BATCH_SIZES = (2, 4, 8, 16, 32, 64, 96, 128, 256)
# Kimi-K3.1's (DSA) at attention DP2: also 48 and 80 (24 and 40 rows a group).
DSA_DP2_BATCH_SIZES = (2, 4, 8, 16, 32, 48, 64, 80, 96, 128, 256)


def dp_batch_sizes(
    requested: tuple[int, ...], attention_dp: int, dsa: bool = False
) -> tuple[int, ...]:
    """Attention DP's compiled sizes for ``requested`` batches: the
    ``DP_BATCH_SIZES`` (from B32 with DP4; ``DSA_DP2_BATCH_SIZES`` for
    Kimi-K3.1, ``dsa``, at DP2) from the one holding the smallest requested
    batch to the one holding the largest; a step pads to the next."""
    sizes = DSA_DP2_BATCH_SIZES if dsa and attention_dp == 2 else DP_BATCH_SIZES
    sizes = tuple(b for b in sizes if attention_dp == 2 or b >= 32)
    first = sum(b < min(requested) for b in sizes)
    last = sum(b < max(requested) for b in sizes)
    return sizes[first : last + 1]


def dp_row_owners(batch_size: int) -> int:
    """Attention DP's local row owners: the four rank pairs, or at B2 and B4
    (one or two rows per DP group) one: every rank holds every row."""
    return 1 if batch_size <= 4 else 4


def dp_group_rows(batch_size: int, attention_dp: int) -> np.ndarray:
    """The batch row of each DP group row, group-major: group ``g``'s row
    ``q`` (``g G + q``) is batch row ``p B / O + g r + j`` for ``q = p r + j``
    (``O`` local row owners, ``dp_row_owners``; ``r = B / (O dp)``)."""
    owners = dp_row_owners(batch_size)
    per = batch_size // attention_dp // owners
    q = np.arange(batch_size // attention_dp)
    return np.concatenate(
        [
            q // per * (batch_size // owners) + group * per + q % per
            for group in range(attention_dp)
        ]
    ).astype(np.int32)


def from_dp_group_rows(value, attention_dp: int, axis: int = 0):
    """``value``'s batch rows (``axis``) in DP group row order, as indexing
    with :func:`dp_group_rows` gives them, by one swap of the owner and group
    axes (``[O, dp, r]`` -> ``[dp, O, r]``) instead of a row gather."""
    rows = value.shape[axis]
    owners = dp_row_owners(rows)
    assert rows % (owners * attention_dp) == 0, (rows, owners, attention_dp)
    split = (owners, attention_dp, rows // attention_dp // owners)
    shape = value.shape[:axis] + split + value.shape[axis + 1 :]
    return jnp.swapaxes(value.reshape(shape), axis, axis + 1).reshape(value.shape)


# Whether this process decodes Kimi-K3.1 (DecodeOps with an indexer).
_INDEXER_MODEL = False


def decode_effort_options() -> dict[str, str]:
    """The options of ``KernelConfig.decode_compile_effort``, Kimi-K3.1 only."""
    effort = kernel_config.active().decode_compile_effort
    if not (effort and _INDEXER_MODEL):
        return {}
    return {"xla_optimization_level": effort, "xla_memory_fitting_level": effort}


def call_with_effort(op: Any, *args: Any, **kwargs: Any) -> Any:
    """``op(...)`` materialized under ``decode_effort_options``."""
    options = decode_effort_options()
    if not options:
        return op(*args, **kwargs)
    from torch_tpu._internal.compiler_options import custom_compiler_options
    from torch_tpu._internal.sync import synchronize

    with custom_compiler_options(options):
        outputs = op(*args, **kwargs)
        synchronize(list(outputs), wait=False)
    return outputs


def decode_options(batch_size: int) -> dict:
    """The kernel's tuned decode recipe for ``batch_size`` rows: from B8,
    rows are token-scattered over sequence-parallel owners with the routed
    reduce-scatter (attention DP's B2 and B4 too, to one owner, without the
    routed reduce-scatter); the MLA cache tile is the whole batch up to B8, 4
    below B32, 2 from B32."""
    dp = kernel_config.active().attention_dp
    scatter = dp > 1 or batch_size in (8, 12, 16, 20, 24, 28, 32, 64, 96, 128, 256)
    tile = (
        batch_size
        if batch_size <= 8
        else 2
        if batch_size >= 32
        else math.gcd(4, batch_size)
    )
    owners = dp_row_owners(batch_size)
    attention_dp = (
        {
            "attention_dp": dp,
            **({"sequence_parallel_size": owners} if owners != 4 else {}),
        }
        if dp > 1
        else {}
    )
    return {
        **attention_dp,
        "gate_first_kda_projection": True,
        "residual_reduction_order": "relaxed",
        "mla_cache_batch_tile_size": min(tile, batch_size),
        "alias_expert_scales": batch_size >= 6,
        "attention_token_scatter": scatter,
        "moe_token_scatter_output": scatter,
        "moe_routed_reduce_scatter": batch_size
        in (6, 8, 12, 16, 20, 24, 28, 32, 64, 96, 128, 256)
        or dp > 1
        and batch_size in (48, 80, 192),
        "sequence_parallel_pre_attention": scatter,
    }


class DecodeOps:
    """Decoder weights, KDA slots and the step ops over vLLM's unified pools.

    ``slots`` are the KDA state slots ``[conv, recurrent]``; MLA layer ``m``'s
    latent pages are in ``unified_pools[pool_map[m]]`` (blocks per
    ``layout.cache_layout()``), block-table entry ``j`` holding each rank's
    page of logical block ``j``. Kimi-K3.1's index keys are in
    ``index_cache``, block ``b``'s page of MLA layer ``m`` at ``[b, m]``, which
    the plain step donates too. Plain decode donates pools and slots. A
    verifier donates the pools but keeps the input state banks alive until the
    post-acceptance commit donates and re-adopts them.
    """

    # Checks: the plain step also returns each row's top id and top-2 logit
    # gap (sampling.top2) in ``logit_margins_out``.
    logit_margins: bool = False
    logit_margins_out: Any = None

    VERIFY_ROWS = 8  # speculative verify: the anchor and 7 drafts of one sequence
    # Checks only: the plain step also returns the indexer's outputs, the
    # last step's kept here.
    index_debug = False
    index_debug_outputs: tuple = ()

    def __init__(
        self,
        presharded: Path,
        num_slots: int,
        batch_sizes: tuple[int, ...] = (1,),
        mamba_ssm_cache_dtype: str = "auto",
        dsa: Any = None,
        synthetic_indexer: tuple[str, int] | None = None,
        index_debug: bool = False,
        logit_margins: bool = False,
    ) -> None:
        from vllm_torchtpu.megakernel.kimi_k3.program import recurrent_state_dtype

        (self.paged, self.rank_loader) = kernel_modules("paged", "rank_loader")
        if (
            dsa is not None
            and synthetic_indexer is None
            and not self.rank_loader.has_indexer(presharded)
        ):
            raise NotImplementedError(
                "K3.1 decode needs index-key weights: a pre-shard with the "
                "indexer families, or synthetic_indexer"
            )
        if dsa is None and synthetic_indexer is not None:
            raise ValueError("synthetic_indexer is Kimi-K3.1's: pass dsa with it")
        if index_debug and dsa is None:
            raise ValueError("index_debug is Kimi-K3.1's: pass dsa with it")
        self.index_debug = index_debug
        self.logit_margins = logit_margins
        self.dsa, self.synthetic_indexer = dsa, synthetic_indexer
        global _INDEXER_MODEL
        _INDEXER_MODEL = dsa is not None
        self.recurrent_dtype = getattr(
            torch, recurrent_state_dtype(mamba_ssm_cache_dtype)
        )
        self.presharded = Path(presharded)
        self.mesh, self.rank = kernel_mesh(AXIS, TP_SIZE)
        self.attention_dp = kernel_config.active().attention_dp
        if self.attention_dp > 1:
            batch_sizes = dp_batch_sizes(
                batch_sizes, self.attention_dp, dsa is not None
            )
        self.batch_sizes = tuple(sorted(batch_sizes))
        self.num_slots = num_slots
        self.weights: dict[str, torch.Tensor] = {}
        self.names: tuple[str, ...] = ()
        self.slots: list[torch.Tensor] = []
        # A deferred-states verify's recurrent post-states (post_state_buffer) and
        # its stacked norm families (_deferred_operands).
        self.post_states: torch.Tensor | None = None
        self._stacked_norms: torch.Tensor | None = None
        self.unified_pools: list[torch.Tensor] = []  # bound by use_unified_pools
        self.pool_map: tuple[int, ...] | None = None  # MLA layer -> unified pool index
        self.index_cache: torch.Tensor | None = None  # bound by use_index_cache
        # Mesh position -> page owner (vLLM TP rank).
        self.owner_table: tuple[int, ...] | None = None
        self._ops: dict[Any, Any] = {}  # the step ops (over the bound pools)
        self._shared: dict[Any, Any] = {}  # cached_op's

    def cached_op(self, key: Any, build: Callable[[], Any]) -> Any:
        """The op (or op-registering object) kept under ``key``, built with
        ``build()`` the first time. Torch op names are process-global -- a
        second registration replaces the first -- so decoders sharing these
        ops share their small ops too."""
        if key not in self._shared:
            self._shared[key] = build()
        return self._shared[key]

    def batch_for(self, rows: int) -> int:
        """The smallest compiled batch size holding ``rows`` rows."""
        for batch in self.batch_sizes:
            if batch >= rows:
                return batch
        raise ValueError(
            f"K3 decode: {rows} rows exceed the compiled batch sizes {self.batch_sizes}"
        )

    def load_weights(self) -> float:
        """Stream this rank's decoder weights to the device and allocate the
        KDA slots (once: decoders sharing these ops load them once)."""
        if self.weights:
            return 0.0
        presharded = self.presharded
        stats = stream_to_device(
            self.rank_loader.iter_decode_rank(
                presharded,
                self.rank,
                attention_dp=self.attention_dp,
                synthetic_indexer=self.synthetic_indexer,
                indexer=self.dsa is not None,
            ),
            lambda _group, name, tensor: self.weights.__setitem__(name, tensor),
        )
        self.names = tuple(sorted(self.weights))
        materialize(self.weights[self.names[-1]])
        # Attention DP: bank entry s + k * n holds held shard k's heads of its
        # group's slot s (pools.group_slots).
        state_slots = group_slots(self.num_slots, self.attention_dp) * self.attention_dp
        conv = torch.zeros(
            (1, state_slots, KDA_LAYERS, 3, 3, CONV_HEAD_ROWS, 128),
            dtype=torch.bfloat16,
        ).to("tpu")
        recurrent = torch.zeros(
            (1, state_slots, KDA_LAYERS, 3, 128, 128), dtype=self.recurrent_dtype
        ).to("tpu")
        self.slots = [conv, recurrent]
        if self.rank == 0:
            logger.info(
                "K3 decode: rank 0 weights resident (%.1f GiB, %d families) "
                "in %.1f s from %s; "
                "HBM %s",
                stats["gib"],
                len(self.names),
                stats["wall"],
                presharded,
                hbm(self.rank),
            )
        report_load_stats("decode", self.rank, stats)
        return stats["wall"]

    def use_unified_pools(
        self,
        pools: list[torch.Tensor],
        pool_map: list[int],
        owner_table: Sequence[int] | None = None,
    ) -> None:
        """Decode from vLLM's unified-pool tensors: MLA layer ``m`` is in
        ``pools[pool_map[m]]``. ``owner_table[p]`` is the page-owner index
        of mesh position ``p`` (default: the mesh position): global page
        ``g`` is read and committed by the rank whose owner index is
        ``g % 32``."""
        if self._ops:
            raise RuntimeError(
                "K3 decode: bind the unified pools before building the step ops"
            )
        self.unified_pools, self.pool_map = list(pools), tuple(int(i) for i in pool_map)
        self.owner_table = (
            None if owner_table is None else tuple(int(i) for i in owner_table)
        )
        if self.attention_dp > 1 and self.owner_table is not None:
            group = TP_SIZE // self.attention_dp
            for start in range(0, TP_SIZE, group):
                held = {o % group for o in self.owner_table[start : start + group]}
                if len(held) != group:
                    raise RuntimeError(
                        "K3 decode: each DP group needs every DCP page owner "
                        f"once: {self.owner_table}"
                    )

    def use_index_cache(self, cache: torch.Tensor | None) -> None:
        """Commit Kimi-K3.1's index keys into ``cache`` ``[blocks, 24, tokens
        + 32, 128]`` uint8 (``pools.index_raw_cache``), addressed by the MLA
        block tables."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels.dsa_cache import (
            index_block_shape,
        )

        if self._ops:
            raise RuntimeError(
                "K3 decode: bind the index cache before building the step ops"
            )
        if self.dsa is None:
            raise RuntimeError("K3 decode: an index cache needs a K3.1 (DSA) decoder")
        latent = self.unified_pools[0].shape
        expected = (latent[0], MLA_LAYERS, *index_block_shape(latent[1] * latent[2]))
        if (
            cache is None
            or tuple(cache.shape) != expected
            or cache.dtype != torch.uint8
        ):
            raise RuntimeError(f"K3 decode: expected a uint8 index cache {expected}")
        self.index_cache = cache

    def _operands(self) -> tuple[torch.Tensor, ...]:
        if any(bank is None for bank in self.slots):
            raise RuntimeError(
                "a verify's deferred KDA states were not committed (AcceptedStates)"
            )
        return (
            *(self.weights[n] for n in self.names),
            *self.slots,
            *self.unified_pools,
            *(() if self.index_cache is None else (self.index_cache,)),
        )

    def post_state_buffer(self) -> torch.Tensor:
        """The recurrent post-states buffer of the verifies that defer their
        KDA states (``KernelConfig.draft_state_commit_shapes``), rows enough
        for the largest; the verify op writes it in place and returns it."""
        if self.post_states is None:
            shapes = kernel_config.active().draft_state_commit_shapes
            rows = max(r * k for r, k in shapes)
            self.post_states = torch.zeros(
                (1, rows, KDA_LAYERS, 3, 128, 128), dtype=self.recurrent_dtype
            ).to("tpu")
        return self.post_states

    def _deferred_names(self) -> tuple[str, ...]:
        return tuple(n for n in self.names if n not in STACKED_NORMS)

    def _deferred_operands(self) -> tuple[torch.Tensor, ...]:
        """A deferred-states verify's operands: :meth:`_operands` with the
        :data:`STACKED_NORMS` families as one operand after the other weights
        and the post-state buffer after the banks."""
        if self._stacked_norms is None:
            norms = [self.weights[n] for n in STACKED_NORMS]
            if len({(tuple(norm.shape), norm.dtype) for norm in norms}) != 1:
                raise ValueError(f"{STACKED_NORMS}: one shape and dtype to stack")
            stack = register_op(
                "pallas::k3_decode_stack_norms",
                self.mesh,
                lambda *norms: (jnp.stack([norm[0] for norm in norms])[None],),
                (P(AXIS),) * len(STACKED_NORMS),
                (P(AXIS),),
            )
            (self._stacked_norms,) = stack(*norms)
        operands = self._operands()
        count = len(self.names)
        return (
            *(self.weights[n] for n in self._deferred_names()),
            self._stacked_norms,
            *operands[count : count + 2],
            self.post_state_buffer(),
            *operands[count + 2 :],
        )

    def _adopt(self, conv, recurrent, pools) -> None:
        self.slots = [conv, recurrent]
        donated = self.unified_pools + (
            [] if self.index_cache is None else [self.index_cache]
        )
        for old, fresh in zip(donated, pools, strict=True):
            if fresh is not old:
                old.set_(fresh)  # keep vLLM's and the connector's tensor identity

    def _build_plain(
        self, batch: int, control: Any, sub_base: int, sampled: bool, masked: bool
    ) -> Any:
        """The plain step for ``batch`` rows: the rows' tokens, positions and
        KDA state slots from the control (:class:`Control`), the decoder, the
        next tokens chosen in the op (greedy; with ``sampled`` rows with a
        temperature draw theirs), and the control advanced. With ``masked``
        the operand is the control and the rows' grammar bitmasks packed by
        :meth:`_build_mask_pack` (one operand: Torch ops take at most 64),
        and the op chooses among the allowed tokens (xgrammar's bitmask: bit
        ``j`` of word ``w`` is token ``32 * w + j``'s allowed-ness).
        Kimi-K3.1's packed MLA norms are split back for the decoder
        (:func:`dsa.unpack_mla_norms`), and its index cache, the operand after
        the pools, is donated and returned with the rows' index keys
        committed. Returns ``(tokens [batch, VERIFY_ROWS] (column 0; the rest
        -1), control, slots, pools)``, then the index cache and, with
        ``index_debug``, the indexer's check outputs."""
        key = ("owned", batch, control.key(), sub_base, sampled, masked)
        if key in self._ops:
            return self._ops[key]
        if batch not in self.batch_sizes:
            raise ValueError(
                f"K3 decode: batch {batch} is not among "
                f"the compiled sizes {self.batch_sizes}"
            )
        from vllm_torchtpu.megakernel.kimi_k3 import sampling

        paged, names = self.paged, self.names
        count = len(names)
        options = decode_options(batch)
        debug = 0
        if self.index_debug:
            from vllm_torchtpu.megakernel.kimi_k3.kernels.dsa_decode import (
                DEBUG_OUTPUTS,
            )

            options, debug = {**options, "index_debug": True}, len(DEBUG_OUTPUTS)
        pool_map, owner_table = self.pool_map, self.owner_table
        pools = len(self.unified_pools)
        index = int(self.index_cache is not None)
        width = self.VERIFY_ROWS

        def body(*args):
            weights = unpack_mla_norms(
                {name: args[i][0] for i, name in enumerate(names)}
            )
            conv, recurrent = args[count][0], args[count + 1][0]
            pool = args[count + 2 : count + 2 + pools]
            index_cache = args[count + 2 + pools] if index else None
            state = args[count + 2 + pools + index]
            mask = None
            if masked:
                state, mask = (
                    state[: control.size],
                    state[control.size :].reshape(batch, -1),
                )
            slot, token, position, row, plan, tables = control.inputs(state, batch)
            state_slot = control.state_slot(slot, row)
            logits, conv, recurrent, pool, *committed = paged.decode_paged(
                weights,
                conv,
                recurrent,
                pool,
                token,
                position,
                tables,
                state_slot,
                batch_size=batch,
                layers=NUM_LAYERS,
                dcp_pool_map=pool_map,
                dcp_owner_table=owner_table,
                index_cache=index_cache,
                **options,
            )
            if masked:
                logits = sampling.apply_grammar_mask(logits, mask)
            chosen = sampling.greedy(logits)
            if sampled:
                temperature, top_p, top_k, seed = control.sampling(plan)
                draws = sampling.sample_rows(
                    logits,
                    jnp.where(temperature > 0, temperature, 1.0),
                    top_p,
                    top_k,
                    seed,
                    position,
                )
                chosen = jnp.where(temperature > 0, draws, chosen)
            emitted = jnp.full((batch, width), -1, jnp.int32).at[:, 0].set(chosen)
            state = control.advance(state, batch, slot, chosen, position + 1, row)
            return (
                emitted,
                state,
                conv[None],
                recurrent[None],
                *pool,
                *committed,
                *((sampling.top2(logits),) if self.logit_margins else ()),
            )

        in_specs = (P(AXIS),) * (count + 2 + pools + index) + (P(),)
        out_specs = (P(), P(), P(AXIS), P(AXIS)) + (P(AXIS),) * (pools + index + debug)
        out_specs += (P(),) if self.logit_margins else ()
        name = (
            f"pallas::k3_decode_owned_b{batch}"
            f"{'_sampled' if sampled else ''}{'_masked' if masked else ''}"
            f"{'_margins' if self.logit_margins else ''}"
        )
        export_key = repr(
            (
                "owned",
                batch,
                NUM_LAYERS,
                names,
                sorted(options.items()),
                pool_map,
                owner_table,
                control.key(),
                sub_base,
                sampled,
            )
            + (("masked",) if masked else ())
            + (("index_cache",) if index else ())
            + (("index_debug",) if debug else ())
            + (("logit_margins",) if self.logit_margins else ())
        )
        self._ops[key] = register_op(
            name,
            self.mesh,
            body,
            in_specs,
            out_specs,
            donate_argnums=tuple(range(count, count + 2 + pools + index)),
            export_key=export_key,
        )
        return self._ops[key]

    def compilation_calls(
        self,
        control: Any,
        sub_base: int,
        aux_layers: tuple[int, ...],
        spec_alone: bool,
        spec_shapes: tuple[tuple[int, int], ...],
        synthetic_rates=None,
        masked_ops: bool = False,
        block: bool = False,
        deferred_states: tuple[tuple[int, int], ...] = (),
    ) -> list:
        """The configured primary decoder graphs, using shape-only operands.
        ``synthetic_rates``: the rates, or ``drafts -> rates`` (per draft
        width), the verify ops are built with. ``masked_ops``: also compile
        the grammar-masked plain steps (structured outputs; with DSpark, the
        steps where a structured request decodes). ``block``: also compile
        the block verify ops. ``deferred_states``: the batched verify shapes
        whose (non-block) op defers its recurrent KDA states to the draft."""
        from vllm_torchtpu.megakernel.compilation import CompileCall

        operands = self._operands()
        calls = []

        def add(op, rows, size, sampled=False, deferred=False):
            calls.append(
                CompileCall(
                    op,
                    (
                        *(self._deferred_operands() if deferred else operands),
                        torch.empty(size, dtype=torch.int32),
                    ),
                    self._compiler_options(rows),
                    priority=2 * rows + sampled,
                )
            )

        masked_variants = (False, True) if masked_ops else (False,)
        for masked in masked_variants:
            for sampled in (False, True):
                for batch in self.batch_sizes:
                    if masked:
                        words = VOCAB // 32
                        calls.append(
                            CompileCall(
                                self._build_mask_pack(control, batch),
                                (
                                    torch.empty(control.size, dtype=torch.int32),
                                    torch.empty((batch, words), dtype=torch.int32),
                                ),
                                {},
                                priority=0,
                            )
                        )
                    add(
                        self._build_plain(batch, control, sub_base, sampled, masked),
                        batch,
                        control.size + batch * (VOCAB // 32)
                        if masked
                        else control.size,
                        sampled,
                    )

        def add_verify(requests, rows_per, single=False):
            rows = requests * rows_per
            ids_size = (
                3 * rows + 1 + rows * control.pages
                if single
                else 4 * rows + requests * control.pages
            )
            calls.append(
                CompileCall(
                    self._build_verify_metadata(control, requests),
                    (
                        torch.empty(ids_size, dtype=torch.int32),
                        torch.empty(control.size, dtype=torch.int32),
                        torch.empty(requests, dtype=torch.int32),
                    ),
                    {},
                    priority=0,
                )
            )
            rates = (
                synthetic_rates(rows_per - 1)
                if callable(synthetic_rates)
                else synthetic_rates
            )
            size = ids_size + requests * (control.FIELDS + 1)
            deferred = (requests, rows_per) in deferred_states
            for sampled in (False, True)[: 1 + block]:
                op = (
                    self._build_verify(aux_layers, control, rates, sampled)
                    if single
                    else self._build_verify_batched(
                        aux_layers,
                        requests,
                        rows_per,
                        control,
                        rates,
                        sampled,
                        not sampled and deferred,
                    )
                )
                if not sampled:
                    add(op, rows, size, deferred=deferred)
                    continue
                bank = (1, control.slots, self.VERIFY_ROWS - 1, VOCAB // TP_SIZE)
                calls.append(
                    CompileCall(
                        self._build_verify_metadata(control, requests, rows_per),
                        (
                            torch.empty(ids_size, dtype=torch.int32),
                            torch.empty(control.size, dtype=torch.int32),
                            torch.empty(requests, dtype=torch.int32),
                            torch.empty(bank, dtype=torch.float32),
                        ),
                        {},
                        priority=0,
                    )
                )
                drafts = requests * (rows_per - 1) * (VOCAB // TP_SIZE)
                add(op, rows, (1, drafts + size), True)

        if spec_alone:
            add_verify(1, self.VERIFY_ROWS, single=True)
        for requests, spec_rows in spec_shapes:
            add_verify(requests, spec_rows)
        return calls

    @staticmethod
    def _compiler_options(rows: int) -> dict[str, str]:
        config = kernel_config.active()
        dp_rows = rows in (2, 4, 48, 80) and config.attention_dp > 1
        effort = decode_effort_options()
        if (rows in (8, 16, 32, 64, 96, 128) or dp_rows) and config.decode_no_hlo_calls:
            return {"xla_tpu_enable_deduplicated_calls": "DISABLED", **effort}
        return effort

    def _build_mask_pack(self, control: Any, batch: int) -> Any:
        """Keep the masked plain step within Torch's 64-operand limit: pack
        the control and the rows' grammar bitmasks into one operand (the
        verifier's metadata op does the same)."""
        key = ("mask_pack", control.key(), batch)
        if key in self._ops:
            return self._ops[key]

        def body(state, mask):
            return (jnp.concatenate((state, mask.reshape(-1))),)

        self._ops[key] = register_op(
            f"pallas::k3_mask_pack_{batch}",
            self.mesh,
            body,
            (P(), P()),
            (P(),),
            export_key=repr(key),
        )
        return self._ops[key]

    def plain_step(
        self,
        state: torch.Tensor,
        batch: int,
        control: Any,
        sub_base: int,
        sampled: bool,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run :meth:`_build_plain`; returns
        ``(tokens [batch, VERIFY_ROWS], state)``. ``mask``: the rows' grammar
        bitmasks ``[batch, VOCAB // 32]`` int32 (all-ones rows unconstrained)."""
        op = self._build_plain(batch, control, sub_base, sampled, mask is not None)
        if mask is not None:
            (state,) = self._build_mask_pack(control, batch)(state, mask)
        outputs = self._run(op, batch, *self._operands(), state)
        emitted, state, conv, recurrent, *rest = outputs
        if self.logit_margins:
            self.logit_margins_out, rest = rest[-1], rest[:-1]
        donated = len(self.unified_pools) + (self.index_cache is not None)
        self.index_debug_outputs = tuple(rest[donated:])
        self._adopt(conv, recurrent, rest[:donated])
        return emitted, state

    @staticmethod
    def _run(op: Any, rows: int, *args: Any) -> Any:
        """``op(*args)`` for a ``rows``-row step: at 8, 16, 32, 64, 96 and 128 rows
        (and attention DP's 2, 4, 48 and 80) with XLA's deduplicated calls off
        (``KernelConfig.decode_no_hlo_calls``)."""
        options = DecodeOps._compiler_options(rows)
        if options:
            from torch_tpu._internal.compiler_options import custom_compiler_options
            from torch_tpu._internal.sync import synchronize

            # Deduplicated calls prevent jumbo instruction overlays and split
            # the B8/B16/B32 expert loop. Capture this option when the lazy
            # graph is materialized, then restore the caller's compiler
            # configuration.
            with custom_compiler_options(options):
                outputs = op(*args)
                synchronize(list(outputs), wait=False)
            return outputs
        return op(*args)

    def _build_verify(
        self, aux_layers: tuple[int, ...], control, synthetic_rates=None, block=False
    ) -> Any:
        """The speculative verify: one sequence's ``VERIFY_ROWS`` tokens at
        consecutive positions (kernel ``sequence_rows``), each row with its
        own temporary post-state, with input state from the request slot. Its
        packed operand is ``[tokens | positions | slots | state_row |
        table]``. Returns the vocab-sharded logits (each worker holds its
        ``[1, rows, V/32]``), the aux hidden states ``[L, rows, hidden]``
        (replicated), acceptance decisions, persistent KDA banks and pools.
        Temporary post-states stay inside the op. The input banks are donated
        only to the non-communicating commit after all native readers finish.
        Kimi-K3.1's index cache follows the pools in and out, every row's index
        key committed. ``block``: block verification, the packet leading with
        the draft scores."""
        key = ("verify", aux_layers, control.key(), synthetic_rates)
        key += ("block",) if block else ()
        if key in self._ops:
            return self._ops[key]
        rows, paged, names = self.VERIFY_ROWS, self.paged, self.names
        count = len(names)
        options = decode_options(rows)
        options["defer_kda_commit"] = self.attention_dp == 1
        options.update(
            moe_routed_reduce_scatter=True,
            moe_token_scatter_output=True,
            attention_token_scatter=True,
            sequence_parallel_pre_attention=True,
            sequence_rows=rows,
            aux_hidden_layers=tuple(aux_layers),
        )
        pool_map, owner_table = self.pool_map, self.owner_table
        pools = len(self.unified_pools)
        index = int(self.index_cache is not None)

        def body(*args):
            weights = unpack_mla_norms(
                {name: args[i][0] for i, name in enumerate(names)}
            )
            conv, recurrent = args[count][0], args[count + 1][0]
            pool = args[count + 2 : count + 2 + pools]
            index_cache = args[count + 2 + pools] if index else None
            (packet,) = args[count + 2 + pools + index :]
            packet, drafts = self._split_block_packet(packet, 1, rows, block)
            ids, plan, modes = self._unpack_verify_metadata(packet, control, 1)
            old_conv, old_recurrent = conv, recurrent
            tokens, positions, slots = (
                ids[:rows],
                ids[rows : 2 * rows],
                ids[2 * rows : 3 * rows],
            )
            state_row, table = ids[3 * rows], ids[3 * rows + 1 :]
            logits, aux, conv, recurrent, pool, *committed = paged.decode_paged(
                weights,
                conv,
                recurrent,
                pool,
                tokens,
                positions,
                table.reshape(rows, -1),
                slots,
                batch_size=rows,
                layers=NUM_LAYERS,
                dcp_pool_map=pool_map,
                dcp_owner_table=owner_table,
                state_row=state_row,
                index_cache=index_cache,
                **options,
            )
            decisions, conv, recurrent = self._finish_verify(
                control,
                old_conv,
                old_recurrent,
                conv,
                recurrent,
                logits,
                tokens,
                positions,
                slots,
                plan,
                modes,
                synthetic_rates,
                True,
                drafts,
            )
            return (
                logits[None],
                aux,
                decisions,
                conv[None],
                recurrent[None],
                *pool,
                *committed,
            )

        in_specs = (P(AXIS),) * (count + 2 + pools + index) + (
            P(AXIS) if block else P(),
        )
        out_specs = (P(AXIS), P(), P(), P(AXIS), P(AXIS)) + (P(AXIS),) * (pools + index)
        export_key = repr(
            (
                "verify",
                rows,
                NUM_LAYERS,
                names,
                sorted(options.items()),
                control.key(),
                synthetic_rates,
                pool_map,
                owner_table,
            )
            + (("index_cache",) if index else ())
            + (("block",) if block else ())
        )
        self._ops[key] = register_op(
            f"pallas::k3_decode_verify{rows}{'_block' if block else ''}",
            self.mesh,
            body,
            in_specs,
            out_specs,
            donate_argnums=tuple(range(count, count + 2 + pools + index)),
            export_key=export_key,
        )
        return self._ops[key]

    def verify_packed(
        self,
        ids,
        aux_layers,
        control,
        state,
        modes,
        synthetic_rates=None,
        packet=None,
        bank=None,
    ):
        """Verify, decide acceptance and commit states before returning to Torch."""
        block = bank is not None
        if packet is None:
            (packet,) = self._build_verify_metadata(
                control, 1, self.VERIFY_ROWS if block else 0
            )(ids, state, modes, *((bank,) if block else ()))
        op = self._build_verify(tuple(aux_layers), control, synthetic_rates, block)
        sharded, aux, decisions, conv, recurrent, *pools = self._run(
            op, self.VERIFY_ROWS, *self._operands(), packet
        )
        self._adopt(conv, recurrent, pools)
        return sharded, aux, decisions

    @staticmethod
    def _one_sequence(single: bool, rows: int, rows_per: int) -> bool:
        """Kimi-K3.1's single verify of one sequence of eight rows."""
        (mla_dcp,) = kernel_modules("mla_dcp")
        return bool(
            single and _INDEXER_MODEL and mla_dcp.one_sequence_of_eight(rows, rows_per)
        )

    def _build_verify_batched(
        self,
        aux_layers: tuple[int, ...],
        requests: int,
        rows_per: int,
        control,
        synthetic_rates=None,
        block=False,
        defer_states=False,
    ) -> Any:
        """A speculative verify of ``requests`` sequences of ``rows_per``
        tokens each (kernel ``sequence_rows``): each group starts from its
        request's persistent state and emits temporary post-states. The packed
        operand is ``[tokens | positions | slots | indices | tables]`` (per
        row, except one block-table row per request; ``indices`` are for the
        draft op). Returns what :meth:`_build_verify` does.

        Under attention DP the first ``requests / dp`` requests are group 0's,
        and so on: the op moves each group's rows onto the batch rows the
        group attends (``dp_group_rows``) and the logits and aux rows back.
        Kimi-K3.1's index cache follows the pools in and out, as in
        :meth:`_build_verify`. ``defer_states``: the accepted rows' recurrent
        KDA states are left out of the bank and returned last, the rows'
        post-states and each rank's ``[targets | sources]``
        (:meth:`_finish_verify`), for the draft op to commit. Its operands are
        :meth:`_deferred_operands`: the stack writes the post-states into the
        donated :meth:`post_state_buffer` in place and the op returns it (a
        stack output returned by the op would be copied whole)."""
        key = ("verify", aux_layers, requests, rows_per, control.key(), synthetic_rates)
        key += ("block",) if block else ()
        key += ("defer_states",) if defer_states else ()
        if key in self._ops:
            return self._ops[key]
        rows, paged, names = requests * rows_per, self.paged, self.names
        count = len(names)
        options = decode_options(rows)
        options["defer_kda_commit"] = True
        # The batch recipe: one request with four verify rows (1x4) uses the
        # plain B4 layout; token-scattered attention/MoE requires at least B8.
        options.update(
            sequence_rows=rows_per,
            aux_hidden_layers=tuple(aux_layers),
        )
        pool_map, owner_table = self.pool_map, self.owner_table
        pools = len(self.unified_pools)
        index = int(self.index_cache is not None)
        placed = order = None
        if self.attention_dp > 1:
            placed = dp_group_rows(rows, self.attention_dp)
            order = np.argsort(placed)
        transpose_aux = (
            self.attention_dp == 2
            and (requests, rows_per)
            in kernel_config.active().verify_aux_transpose_shapes
        )

        if defer_states:  # _deferred_operands
            names = self._deferred_names()
            count = len(names) + 1

        def body(*args):
            weights = {name: args[i][0] for i, name in enumerate(names)}
            post_states = {}
            if defer_states:  # the post-state buffer follows the banks
                weights.update(zip(STACKED_NORMS, args[count - 1][0], strict=True))
                post_states = {"recurrent_post_states": args[count + 2][0]}
                args = args[: count + 2] + args[count + 3 :]
            weights = unpack_mla_norms(weights)
            conv, recurrent = args[count][0], args[count + 1][0]
            pool = args[count + 2 : count + 2 + pools]
            index_cache = args[count + 2 + pools] if index else None
            (packet,) = args[count + 2 + pools + index :]
            packet, drafts = self._split_block_packet(packet, requests, rows_per, block)
            ids, plan, modes = self._unpack_verify_metadata(packet, control, requests)
            old_conv, old_recurrent = conv, recurrent
            tokens, positions, slots = (
                ids[:rows],
                ids[rows : 2 * rows],
                ids[2 * rows : 3 * rows],
            )
            tables = jnp.repeat(ids[4 * rows :].reshape(requests, -1), rows_per, axis=0)
            operands = (tokens, positions, tables, slots)
            if order is not None:
                operands = tuple(operand[order] for operand in operands)
            logits, aux, conv, recurrent, pool, *committed = paged.decode_paged(
                weights,
                conv,
                recurrent,
                pool,
                *operands,
                batch_size=rows,
                layers=NUM_LAYERS,
                dcp_pool_map=pool_map,
                dcp_owner_table=owner_table,
                index_cache=index_cache,
                **options,
                **post_states,
            )
            if placed is not None:
                logits = logits[placed]
                aux = (
                    from_dp_group_rows(aux, self.attention_dp, axis=1)
                    if transpose_aux
                    else aux[:, placed]
                )
            decisions, conv, recurrent, *deferred = self._finish_verify(
                control,
                old_conv,
                old_recurrent,
                conv,
                recurrent,
                logits,
                tokens,
                positions,
                slots,
                plan,
                modes,
                synthetic_rates,
                False,
                drafts,
                defer_states,
            )
            return (
                logits[None],
                aux,
                decisions,
                conv[None],
                recurrent[None],
                *pool,
                *committed,
                *(value[None] for value in deferred),
            )

        held = count + 2 + defer_states + pools + index  # sharded operands
        in_specs = (P(AXIS),) * held + (P(AXIS) if block else P(),)
        out_specs = (P(AXIS), P(), P(), P(AXIS), P(AXIS)) + (P(AXIS),) * (
            pools + index + 2 * defer_states
        )
        export_key = repr(
            (
                "verify_batched",
                requests,
                rows_per,
                NUM_LAYERS,
                names,
                sorted(options.items()),
                control.key(),
                synthetic_rates,
                pool_map,
                owner_table,
            )
            + (("index_cache",) if index else ())
            + (("block",) if block else ())
            + (("defer_states",) if defer_states else ())
        )
        self._ops[key] = register_op(
            f"pallas::k3_decode_verify{requests}x{rows_per}{'_block' if block else ''}"
            + ("_states" if defer_states else ""),
            self.mesh,
            body,
            in_specs,
            out_specs,
            donate_argnums=tuple(range(count, held)),
            export_key=export_key,
        )
        return self._ops[key]

    def verify_batched(
        self,
        ids,
        aux_layers,
        requests,
        rows_per,
        control,
        state,
        modes,
        synthetic_rates=None,
        bank=None,
        defer_states=False,
    ):
        """Batched verify/accept/commit with only persistent state live out:
        ``(logits, aux, decisions, accepted)``. ``defer_states`` (attention
        DP2): ``accepted`` is an :class:`AcceptedStates` whose recurrent KDA
        states the next op commits (the DP2 draft), else None."""
        block = bank is not None
        (packet,) = self._build_verify_metadata(
            control, requests, rows_per if block else 0
        )(ids, state, modes, *((bank,) if block else ()))
        op = self._build_verify_batched(
            tuple(aux_layers),
            requests,
            rows_per,
            control,
            synthetic_rates,
            block,
            defer_states,
        )
        operands = self._deferred_operands() if defer_states else self._operands()
        sharded, aux, decisions, conv, recurrent, *pools = self._run(
            op, requests * rows_per, *operands, packet
        )
        accepted = None
        if defer_states:
            *pools, states, rows = pools
            self.post_states = states  # the donated buffer, written in place
            accepted = AcceptedStates(recurrent, states, rows, self._adopt_recurrent)
            recurrent = None  # the bank is the commit's until it is adopted back
        self._adopt(conv, recurrent, pools)
        return sharded, aux, decisions, accepted

    def _adopt_recurrent(self, recurrent) -> None:
        self.slots[1] = recurrent

    def _build_verify_metadata(self, control, requests, rows_per=0):
        """Keep the verifier within Torch's 64-operand limit. With ``rows_per``,
        the packet leads with the requests' draft scores from the bank."""
        key = ("verify_metadata", control.key(), requests)
        key += (rows_per,) if rows_per else ()
        if key not in self._ops:

            def body(ids, state, modes, *bank):
                plan, _ = control.fields(state, requests)
                packet = jnp.concatenate((ids, plan.reshape(-1), modes))
                if not rows_per:
                    return (packet,)
                drafts = bank[0][0][plan[:, control.SLOT], : rows_per - 1]
                bits = jax.lax.bitcast_convert_type(drafts, jnp.int32)
                return (jnp.concatenate((bits.reshape(-1), packet))[None],)

            name = (
                f"pallas::k3_block_packet_{requests}x{rows_per}"
                if rows_per
                else f"pallas::k3_verify_metadata_{requests}"
            )
            self._ops[key] = register_op(
                name,
                self.mesh,
                body,
                (P(), P(), P()) + ((P(AXIS),) if rows_per else ()),
                (P(AXIS) if rows_per else P(),),
                export_key=repr(key),
            )
        return self._ops[key]

    @staticmethod
    def _unpack_verify_metadata(packet, control, requests):
        size = requests * (control.FIELDS + 1)
        return (
            packet[:-size],
            packet[-size:-requests].reshape(requests, control.FIELDS),
            packet[-requests:],
        )

    @staticmethod
    def _split_block_packet(packet, requests, rows_per, block):
        """``packet``'s metadata and, with ``block``, its draft scores."""
        if not block:
            return packet, None
        width = VOCAB // TP_SIZE
        size = requests * (rows_per - 1) * width
        drafts = jax.lax.bitcast_convert_type(packet[0, :size], jnp.float32)
        return packet[0, size:], drafts.reshape(requests, rows_per - 1, width)

    def _finish_verify(
        self,
        control,
        conv,
        recurrent,
        new_conv,
        new_recurrent,
        logits,
        tokens,
        positions,
        slots,
        plan,
        modes,
        synthetic_rates,
        single,
        drafts=None,
        defer_states=False,
    ):
        """Acceptance and the accepted rows' KDA commit: ``(decisions, conv,
        recurrent)``. ``defer_states`` (attention DP2, null commits skipped):
        only the convolution states are committed; the recurrent bank comes
        back as it was, followed by ``new_recurrent`` and the rows' ``[targets
        | sources]`` for :class:`AcceptedStates`."""
        from vllm_torchtpu.megakernel.kimi_k3 import sampling

        requests = modes.shape[0]
        rows_per = tokens.shape[0] // requests
        one_sequence = self._one_sequence(single, tokens.shape[0], rows_per)
        flat_gather = one_sequence or (
            self.attention_dp == 2
            and (requests, rows_per) in kernel_config.active().verify_flat_gather_shapes
        )
        if drafts is not None:
            decisions = sampling.block_verify(
                logits,
                drafts,
                tokens.reshape(requests, rows_per),
                positions.reshape(requests, rows_per)[:, 0],
                modes,
                control.sampling(plan),
                synthetic_rates=synthetic_rates,
            )
        else:
            decisions = sampling.verify_acceptance(
                logits,
                tokens.reshape(requests, rows_per),
                positions.reshape(requests, rows_per)[:, 0],
                modes,
                control.sampling(plan),
                synthetic_rates=synthetic_rates,
                single=single,
                flat_gather=flat_gather,
            )
        targets = slots.reshape(requests, rows_per)[:, 0]
        # The native custom call finishes before this consumer can write the
        # donated banks. It never aliases its temporary outputs to the banks.
        # Padding (null-slot) requests commit the last verifier row.
        dp = self.attention_dp
        if dp == 1:
            sources = jnp.arange(requests) * rows_per + jnp.where(
                targets == 0, rows_per - 1, decisions[:, 0]
            )
        else:
            # This rank's group's requests; post-state row ``k G + q`` holds
            # held shard k of group row q, committed to bank entry ``s + k n``
            # of its group-local slot s (pools.group_slots).
            share, bank = requests // dp, conv.shape[0] // dp
            group = jax.lax.axis_index(AXIS) // (TP_SIZE // dp)
            own = jax.lax.dynamic_slice_in_dim(targets, group * share, share)
            accepted = jax.lax.dynamic_slice_in_dim(
                decisions[:, 0], group * share, share
            )
            rows = jnp.arange(share) * rows_per + jnp.where(
                own == 0, rows_per - 1, accepted
            )
            local = jnp.where(own == 0, 0, own - group * (bank - 1))
            group_rows = share * rows_per
            sources = jnp.concatenate([rows + k * group_rows for k in range(dp)])
            targets = jnp.concatenate([local + k * bank for k in range(dp)])
        if defer_states:
            null_period = conv.shape[0] // dp
            if dp != 2 or not kernel_config.active().kda_skip_null_commits:
                raise ValueError(
                    "deferred KDA states: attention DP2, null commits skipped"
                )
            conv = self.paged.commit_selected_conv_rows(
                conv, new_conv, targets, sources, null_period
            )
            rows = jnp.concatenate((targets, sources)).astype(jnp.int32)
            return decisions, conv, recurrent, new_recurrent, rows
        conv, recurrent = self.paged._commit_kda_states(
            conv,
            recurrent,
            new_conv,
            new_recurrent,
            targets,
            source_rows=sources,
            null_period=conv.shape[0] // dp
            if kernel_config.active().kda_skip_null_commits
            else None,
            **({"pieces": 23} if one_sequence else {}),
        )
        return decisions, conv, recurrent


# Weight families a deferred-states verify takes as one operand (stacked), so its
# recurrent post-state buffer fits Torch's 64-operand limit.
STACKED_NORMS = ("attn_norm", "ffn_norm")


@dataclasses.dataclass
class AcceptedStates:
    """A batched verify's accepted rows' recurrent KDA states, not yet in the
    bank (:meth:`DecodeOps.verify_batched` with ``defer_states``): ``bank``
    (the recurrent slots, donated to the committing op), ``states`` (the
    rows' post-states, :meth:`DecodeOps.post_state_buffer`, read but not
    donated by the committing op) and ``rows`` (each rank's ``[targets | sources]``);
    the committing op's returned bank goes to ``adopt``."""

    bank: torch.Tensor
    states: torch.Tensor
    rows: torch.Tensor
    adopt: Callable[[torch.Tensor], None]


# Sampling parameters of a greedy plan entry: temperature, top_p, top_k, seed.
GREEDY = (0.0, 1.0, 0, 0)


class Control:
    """The layout of the decoder's device control state: one replicated int32
    vector every op reads and returns updated, so nothing is uploaded per step
    while the host's tokens and positions lag (async scheduling).

    ``[tokens | positions | rows]`` (one per regular KDA slot), then the plan:
    ``rows x FIELDS`` per-row fields and the rows' block tables (``rows x
    pages``). The ops clear the reset flags of the live rows they consumed
    (not on the null slot 0, which padding rows use). A slot's ``row`` records
    the verifier entry acceptance selected; only its post-state is committed."""

    FIELDS = 8
    SLOT, RESET, TOKEN, POSITION, TEMPERATURE, TOP_P, TOP_K, SEED = range(FIELDS)
    BANK = 7  # logical verifier entries after the anchor

    @classmethod
    def total_slots(cls, slots: int) -> int:
        """One persistent KDA state per regular slot, including null slot 0;
        verifier post-states are temporary, so speculation adds no slots."""
        return slots

    def state_slot(self, slot, row):
        """All verifier rows read the accepted state; ``row`` only records the
        selected entry (broadcast over it keeps the operand shape)."""
        return slot + jnp.zeros_like(row)

    def __init__(self, slots: int, rows: int, pages: int):
        self.slots, self.rows, self.pages = int(slots), int(rows), int(pages)
        self.plan_start = 3 * self.slots
        self.tables_start = self.plan_start + self.rows * self.FIELDS
        self.size = self.tables_start + self.rows * self.pages

    def key(self) -> tuple[int, int, int]:
        return self.slots, self.rows, self.pages

    # ----- host
    def plan(self, entries, tables) -> np.ndarray:
        """The plan part for ``entries`` of ``(slot, reset, token, position,
        (temperature, top_p, top_k, seed))``; the rest are padding rows."""
        fields = np.zeros((self.rows, self.FIELDS), np.int32)
        fields[:, self.RESET] = 1
        fields[:, self.TEMPERATURE] = np.float32(0).view(np.int32)
        fields[:, self.TOP_P] = np.float32(1).view(np.int32)
        table = np.zeros((self.rows, self.pages), np.int32)
        for r, (
            (slot, reset, token, position, (temperature, top_p, top_k, seed)),
            row,
        ) in enumerate(zip(entries, tables, strict=True)):
            fields[r] = (
                slot,
                int(reset),
                token if reset else 0,
                position if reset else 0,
                np.float32(temperature).view(np.int32),
                np.float32(top_p).view(np.int32),
                top_k,
                seed & 0x7FFFFFFF,
            )
            width = min(self.pages, len(row))
            table[r, :width] = row[:width]
        return np.concatenate((fields.reshape(-1), table.reshape(-1)))

    def consumed(self, plan: np.ndarray, rows: int) -> np.ndarray:
        """``plan`` as the device holds it after an op consumed its first
        ``rows`` rows' resets (live rows only)."""
        plan = plan.copy()
        fields = plan[: self.rows * self.FIELDS].reshape(self.rows, self.FIELDS)
        live = np.zeros(self.rows, bool)
        live[:rows] = fields[:rows, self.SLOT] != 0
        fields[live, self.RESET] = 0
        fields[live, self.TOKEN] = 0
        fields[live, self.POSITION] = 0
        return plan

    # ----- in the ops (jax)
    def fields(self, control, batch: int):
        plan = control[self.plan_start : self.plan_start + batch * self.FIELDS].reshape(
            batch, self.FIELDS
        )
        tables = control[
            self.tables_start : self.tables_start + batch * self.pages
        ].reshape(batch, self.pages)
        return plan, tables

    def inputs(self, control, batch: int):
        """``(slot, token, position, row, plan, tables)`` of the first ``batch``
        plan rows."""
        import jax.numpy as jnp

        plan, tables = self.fields(control, batch)
        slot, reset = plan[:, self.SLOT], plan[:, self.RESET] != 0
        token = jnp.where(reset, plan[:, self.TOKEN], control[slot])
        position = jnp.where(reset, plan[:, self.POSITION], control[self.slots + slot])
        row = jnp.where(reset, 0, control[2 * self.slots + slot])
        return slot, token, position, row, plan, tables

    def sampling(self, plan):
        """``(temperature, top_p, top_k, seed)`` per plan row."""
        import jax
        import jax.numpy as jnp

        def as_float(bits):
            return jax.lax.bitcast_convert_type(bits, jnp.float32)

        return (
            as_float(plan[:, self.TEMPERATURE]),
            as_float(plan[:, self.TOP_P]),
            plan[:, self.TOP_K],
            plan[:, self.SEED],
        )

    def advance(self, control, batch: int, slot, token, position, row):
        """Record each row's next token, position and state row; clear the
        live rows' reset flags."""
        import jax.numpy as jnp

        control = control.at[slot].set(token)
        control = control.at[self.slots + slot].set(position)
        control = control.at[2 * self.slots + slot].set(row)
        resets = self.plan_start + jnp.arange(batch) * self.FIELDS + self.RESET
        return control.at[resets].set(jnp.where(slot != 0, 0, control[resets]))
