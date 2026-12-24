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
    register_grouped_global_op,
    register_op,
    report_load_stats,
    stream_to_device,
)
from vllm_torchtpu.megakernel.kimi_k3 import config as kernel_config
from vllm_torchtpu.megakernel.kimi_k3.dsa import PACKED_NORMS, unpack_mla_norms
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


_AWAITS_DRAFT = "K3 decode: a carried commit's rows await the draft (PendingCarry)"


class DecodeOps:
    """Decoder weights, KDA slots and the step ops over vLLM's unified pools.

    ``slots`` are the KDA state slots ``[conv, recurrent]``; MLA layer ``m``'s
    latent pages are in ``unified_pools[pool_map[m]]`` (blocks per
    ``layout.cache_layout()``), block-table entry ``j`` holding each rank's
    page of logical block ``j``. Kimi-K3.1's index keys are in
    ``index_cache``, block ``b``'s page of MLA layer ``m`` at ``[b, m]``, which
    the plain step donates too. Plain decode donates pools and slots. A
    verifier donates the pools but keeps the input state banks alive until the
    post-acceptance commit donates and re-adopts them. At
    ``KernelConfig.kda_carried_commit_shapes`` the recurrent commit (at
    ``kda_carried_conv_shapes`` the convolution commit too) waits in
    ``_carried`` instead: reading ``slots`` commits it first (:meth:`flush_kda`).
    """

    # The last chained verify (kda_post_state_chain_shapes) whose accepted
    # KDA states the banks lack: (shape, its plan rows' slots, its rows).
    _chain: tuple[tuple[int, int], tuple[int, ...] | None, torch.Tensor] | None = None

    # Checks: the plain step also returns each row's top id and top-2 logit
    # gap (sampling.top2) in ``logit_margins_out``.
    logit_margins: bool = False
    logit_margins_out: Any = None

    VERIFY_ROWS = 8  # speculative verify: the anchor and 7 drafts of one sequence
    # A carried-commit verify's uncommitted ``((requests, rows_per), rows)``
    # (_finish_verify's rows): see flush_kda.
    _carried: tuple | None = None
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
        self._banks: list[torch.Tensor] = []  # the KDA banks (slots)
        # A deferred-states verify's recurrent post-states (post_state_buffer), a
        # chained one's convolution post-states (conv_post_state_buffer), and the
        # stacked weight families and weights in the stack's own layouts by name
        # of the deferred-states and carried-commit verifies (_native_weights).
        self.post_states: torch.Tensor | None = None
        self.conv_post_states: torch.Tensor | None = None
        self._stacked: tuple[torch.Tensor, ...] = ()
        # A carried-commit verify's recurrent post-states (carried_state_buffer)
        # and its convolution post-states (carried_conv_buffer).
        self.carried_states: torch.Tensor | None = None
        self.carried_conv_states: torch.Tensor | None = None
        self._native: dict[str, torch.Tensor] = {}
        self.unified_pools: list[torch.Tensor] = []  # bound by use_unified_pools
        self.pool_map: tuple[int, ...] | None = None  # MLA layer -> unified pool index
        self.index_cache: torch.Tensor | None = None  # bound by use_index_cache
        # Mesh position -> page owner (vLLM TP rank).
        self.owner_table: tuple[int, ...] | None = None
        self._ops: dict[Any, Any] = {}  # the step ops (over the bound pools)
        self._shared: dict[Any, Any] = {}  # cached_op's

    @property
    def slots(self) -> list[torch.Tensor]:
        """The KDA state banks ``[conv, recurrent]``, every commit applied: a
        carried commit (:meth:`flush_kda`) and a chained verify's accepted
        states (:meth:`settle_states`)."""
        self.flush_kda()
        self.settle_states()
        return self._banks

    @slots.setter
    def slots(self, banks: list[torch.Tensor]) -> None:
        if self._carried is not None:
            raise RuntimeError("K3 decode: KDA banks replaced over a carried commit")
        if self._chain is not None:  # new banks derive from settled ones
            raise RuntimeError("the KDA banks were replaced over a pending chain")
        self._banks = banks

    def _carries_kda_commit(self, requests: int, rows_per: int) -> bool:
        """Whether the greedy ``requests`` x ``rows_per`` verify leaves its
        recurrent commit to the next one (``kda_carried_commit_shapes``)."""
        settings = kernel_config.active()
        return (
            self.attention_dp == 2
            and settings.kda_skip_null_commits
            and (requests, rows_per) in settings.kda_carried_commit_shapes
        )

    def _carries_kda_conv(self, requests: int, rows_per: int) -> bool:
        """Whether that verify carries its convolution commit too
        (``kda_carried_conv_shapes``)."""
        return (
            self._carries_kda_commit(requests, rows_per)
            and (requests, rows_per) in kernel_config.active().kda_carried_conv_shapes
        )

    def flush_kda(self) -> None:
        """Commit a carried-commit verify's accepted recurrent (and carried
        convolution) post-states to their slots."""
        if self._carried is None:
            return
        (requests, rows_per), rows = self._carried
        if rows is None:
            raise RuntimeError(_AWAITS_DRAFT)
        if self._carries_kda_conv(requests, rows_per):
            banks = self._build_kda_conv_flush(requests)(
                *self._banks,
                self.carried_conv_buffer(),
                self.carried_state_buffer(),
                rows,
            )
        else:
            (recurrent,) = self._build_kda_flush(requests)(
                self._banks[1], self.carried_state_buffer(), rows
            )
            banks = (self._banks[0], recurrent)
        self._carried = None
        self._banks = list(banks)

    def _build_kda_flush(self, requests: int) -> Any:
        key = ("kda_flush", requests)
        if key not in self._ops:
            paged = self.paged

            def body(recurrent, post_states, rows):
                targets, sources = rows[0, :requests], rows[0, requests:]
                bank = paged.commit_selected_recurrent_rows(
                    recurrent[0],
                    post_states[0],
                    targets,
                    sources,
                    recurrent.shape[1] // self.attention_dp,
                )
                return (bank[None],)

            self._ops[key] = register_op(
                f"pallas::k3_kda_flush_{requests}",
                self.mesh,
                body,
                (P(AXIS),) * 3,
                (P(AXIS),),
                donate_argnums=(0,),
                export_key=repr(key),
            )
        return self._ops[key]

    def _build_kda_conv_flush(self, requests: int) -> Any:
        """:meth:`_build_kda_flush` of both banks (``kda_carried_conv_shapes``)."""
        key = ("kda_conv_flush", requests)
        if key not in self._ops:
            paged = self.paged

            def body(conv, recurrent, conv_posts, posts, rows):
                targets, sources = rows[0, :requests], rows[0, requests:]
                banks = paged._commit_selected_rows_pipelined(
                    conv[0],
                    recurrent[0],
                    conv_posts[0],
                    posts[0],
                    targets,
                    sources,
                    recurrent.shape[1] // self.attention_dp,
                )
                return tuple(bank[None] for bank in banks)

            self._ops[key] = register_op(
                f"pallas::k3_kda_conv_flush_{requests}",
                self.mesh,
                body,
                (P(AXIS),) * 5,
                (P(AXIS),) * 2,
                donate_argnums=(0, 1),
                export_key=repr(key),
            )
        return self._ops[key]

    def carried_state_buffer(self) -> torch.Tensor:
        """The recurrent post-states buffer of the carried-commit verifies,
        rows enough for the largest; the verify op writes it in place and
        returns it. An op makes it, in the layout of an op output."""
        if self.carried_states is None:
            shapes = kernel_config.active().kda_carried_commit_shapes
            rows = max(r * k for r, k in shapes)
            (self.carried_states,) = self._build_carried_zeros(
                (rows, KDA_LAYERS, 3, 128, 128), self._banks[1].dtype
            )(self._banks[1])
        return self.carried_states

    def carried_conv_buffer(self) -> torch.Tensor:
        """The convolution post-states buffer of the verifies that carry their
        convolution commit (``kda_carried_conv_shapes``), as
        :meth:`carried_state_buffer`."""
        if self.carried_conv_states is None:
            shapes = kernel_config.active().kda_carried_conv_shapes
            rows = max(r * k for r, k in shapes)
            (self.carried_conv_states,) = self._build_carried_zeros(
                (rows, *self._banks[0].shape[2:]), self._banks[0].dtype
            )(self._banks[0])
        return self.carried_conv_states

    def _null_carried_rows(self, requests: int) -> torch.Tensor:
        """A carried-commit verify's rows with nothing carried (null entries)."""
        key = ("null_carried_rows", requests)
        if key not in self._shared:
            (self._shared[key],) = self._build_carried_zeros(
                (2 * requests,), torch.int32
            )(self._banks[1])
        return self._shared[key]

    def _build_carried_zeros(self, shape: tuple[int, ...], dtype: torch.dtype) -> Any:
        """An op returning each rank's zeros ``[1, *shape]`` (its operand, a
        bank, is not read)."""
        from torch_tpu._internal.pallas.pallas import TORCH_TO_JAX_DTYPE_MAP

        key = ("carried_zeros", shape, dtype)
        if key not in self._ops:
            jax_dtype = TORCH_TO_JAX_DTYPE_MAP[dtype]
            name = f"{'x'.join(map(str, shape))}_{jnp.dtype(jax_dtype).name}"
            self._ops[key] = register_op(
                f"pallas::k3_carried_zeros_{name}",
                self.mesh,
                lambda _: (jnp.zeros((1, *shape), jax_dtype),),
                (P(AXIS),),
                (P(AXIS),),
                export_key=repr(key),
            )
        return self._ops[key]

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
        """The step ops' operands, a carried commit and a chained verify's
        states committed into the bank first (:meth:`flush_kda`,
        :meth:`settle_states`)."""
        self.flush_kda()
        self.settle_states()
        if any(bank is None for bank in self._banks):
            raise RuntimeError(
                "a verify's deferred KDA states were not committed (AcceptedStates)"
            )
        return (
            *(self.weights[n] for n in self.names),
            *self._banks,
            *self.unified_pools,
            *(() if self.index_cache is None else (self.index_cache,)),
        )

    def post_state_buffer(self) -> torch.Tensor:
        """The recurrent post-states buffer of the verifies that defer their
        KDA states (``KernelConfig.draft_state_commit_shapes`` and
        ``kda_post_state_chain_shapes``), rows enough for the largest; the
        verify op writes it in place and returns it."""
        if self.post_states is None:
            settings = kernel_config.active()
            shapes = (
                settings.draft_state_commit_shapes
                + settings.kda_post_state_chain_shapes
            )
            rows = max(r * k for r, k in shapes)
            self.post_states = torch.zeros(
                (1, rows, KDA_LAYERS, 3, 128, 128), dtype=self.recurrent_dtype
            ).to("tpu")
        return self.post_states

    def conv_post_state_buffer(self) -> torch.Tensor:
        """The convolution post-states buffer of the chained verifies
        (:meth:`chains_states`), as :meth:`post_state_buffer`."""
        if self.conv_post_states is None:
            shapes = kernel_config.active().kda_post_state_chain_shapes
            rows = max(r * k for r, k in shapes)
            self.conv_post_states = torch.zeros(
                (1, rows, *self._banks[0].shape[2:]), dtype=self._banks[0].dtype
            ).to("tpu")
        return self.conv_post_states

    def _deferred_names(self) -> tuple[str, ...]:
        stacked = {n for family in STACKED_FAMILIES for n in family}
        return tuple(n for n in self.names if n not in stacked)

    def _native_weights(self) -> tuple[torch.Tensor, ...]:
        """The weight operands of the verifies that defer or carry their KDA
        states: :data:`STACKED_FAMILIES` groups each as one operand after the
        other weights (concatenated on the layer axis, read in place: the
        stack's ``stacked_norms``). The families and the final norm are FP32,
        exact converts made once: a BF16 ``[layers, 1, hidden]`` parameter's
        device layout tiles eight layers' rows together, so the stack's
        per-layer row copies took a relayout copy of each family every step
        (FP32 rows are untiled), and the final norm lands in the attention
        norm's buffer. Kimi-K3.1's packed MLA norms are FP32 ``[MLA layers,
        lanes]`` rows too, read in place under both names (their BF16 slices
        took a relayout copy each). ``k_conv`` and ``k_dt`` (FP32) come with
        their 3-row axis padded to the 4-row tile: their parameters' device
        layout tiles another axis, so each step took a relayout copy of each."""
        if not self._stacked:
            stacked = []
            for family in STACKED_FAMILIES:
                parts = [self.weights[n] for n in family]
                if len({tuple(part.shape) for part in parts}) != 1:
                    raise ValueError(f"{family}: one shape to stack")
                stack = register_op(
                    "pallas::k3_decode_stack_" + "_".join(family),
                    self.mesh,
                    lambda *parts: (
                        jnp.concatenate(
                            [part[0].astype(jnp.float32) for part in parts]
                        )[None],
                    ),
                    (P(AXIS),) * len(family),
                    (P(AXIS),),
                )
                stacked += stack(*parts)
            self._native = {"final_norm": self._native_weight("final_norm")}
            if PACKED_NORMS in self.weights:  # [MLA layers, lanes] rows
                self._native[PACKED_NORMS] = self._native_weight(
                    PACKED_NORMS, lambda norms: norms.reshape(norms.shape[0], -1)
                )
            for name in ("k_conv", "k_dt"):  # the 3-row axis padded to the 4-row tile
                self._native[name] = self._native_weight(
                    name,
                    lambda value: jnp.pad(
                        value, [(0, 0)] * (value.ndim - 2) + [(0, 1), (0, 0)]
                    ),
                )
            self._stacked = tuple(stacked)
        return (
            *(self._native.get(n, self.weights[n]) for n in self._deferred_names()),
            *self._stacked,
        )

    def _deferred_operands(
        self, chained_rows: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, ...]:
        """A deferred-states verify's operands: :meth:`_operands` with the
        weights in :meth:`_native_weights`' forms, the post-state buffer after
        the banks and, chained, the convolution post-state buffer after it and
        the last verify's rows (:meth:`verify_batched`) after the index
        cache."""
        weights = self._native_weights()
        operands = self._operands()
        count = len(self.names)
        return (
            *weights,
            *operands[count : count + 2],
            self.post_state_buffer(),
            *(() if chained_rows is None else (self.conv_post_state_buffer(),)),
            *operands[count + 2 :],
            *(() if chained_rows is None else (chained_rows,)),
        )

    def _carried_operands(
        self, rows: torch.Tensor, conv: bool = False
    ) -> tuple[torch.Tensor, ...]:
        """A carried-commit verify's operands: :meth:`_operands` with the
        weights in :meth:`_native_weights`' forms, the banks without its own
        carried commit applied, then the post-state buffer, with ``conv`` the
        convolution post-state buffer, and ``rows``, the carried commit's. A
        chained verify's states are committed first (:meth:`settle_states`)."""
        self.settle_states()
        weights = self._native_weights()
        if any(bank is None for bank in self._banks):
            raise RuntimeError(
                "a verify's deferred KDA states were not committed (AcceptedStates)"
            )
        return (
            *weights,
            *self._banks,
            self.carried_state_buffer(),
            *((self.carried_conv_buffer(),) if conv else ()),
            rows,
            *self.unified_pools,
            *(() if self.index_cache is None else (self.index_cache,)),
        )

    def _native_weight(
        self, name: str, view: Callable[[Any], Any] = lambda value: value
    ) -> torch.Tensor:
        """Weight ``name`` as an FP32 operand the stack reads in place (each
        rank's value through ``view``)."""
        (value,) = register_op(
            f"pallas::k3_decode_native_{name}",
            self.mesh,
            lambda value: (view(value[0]).astype(jnp.float32)[None],),
            (P(AXIS),),
            (P(AXIS),),
        )(self.weights[name])
        return value

    def chains_states(self, requests: int, rows_per: int) -> bool:
        """Whether a deferred-states verify of this shape leaves its accepted
        KDA states for the next one (``kda_post_state_chain_shapes``)."""
        settings = kernel_config.active()
        return (
            self.attention_dp == 2
            and settings.kda_skip_null_commits
            and (requests, rows_per) in settings.kda_post_state_chain_shapes
        )

    def settle_states(self) -> None:
        """Commit the last chained verify's accepted convolution and
        recurrent states into the banks (staged through VMEM, the bytes the
        verify's and the draft's commits move)."""
        if self._chain is None:
            return
        (requests, rows_per), _, rows = self._chain
        self._chain = None
        self._banks = list(
            self._build_settle(requests, rows_per)(
                *self._banks, self.conv_post_states, self.post_states, rows
            )
        )

    def _build_settle(self, requests: int, rows_per: int) -> Any:
        key = ("settle", requests, rows_per)
        if key not in self._ops:
            null_period = self._banks[0].shape[1] // self.attention_dp
            paged = self.paged

            def body(conv, recurrent, conv_posts, posts, rows):
                targets, sources = jnp.split(rows[0], 2)
                banks = paged._commit_selected_rows_pipelined(
                    conv[0],
                    recurrent[0],
                    conv_posts[0],
                    posts[0],
                    targets,
                    sources,
                    null_period,
                )
                return tuple(bank[None] for bank in banks)

            self._ops[key] = register_op(
                f"pallas::k3_settle_kda_states_{requests}x{rows_per}",
                self.mesh,
                body,
                (P(AXIS),) * 5,
                (P(AXIS),) * 2,
                donate_argnums=(0, 1),
                export_key=repr(key + (null_period,)),
            )
        return self._ops[key]

    def _unchained_rows(self, requests: int) -> torch.Tensor:
        """A chained verify's rows operand that chains no request."""
        key = ("unchained_rows", requests)
        if key not in self._shared:
            rows = torch.zeros((1, 2 * requests), dtype=torch.int32)
            self._shared[key] = rows.to("tpu")
        return self._shared[key]

    def _adopt(self, conv, recurrent, pools) -> None:
        self._banks = [conv, recurrent]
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
        aux_reads=None,
        following: dict | None = None,
        draft_decided: tuple[tuple[int, int], ...] = (),
    ) -> list:
        """The configured primary decoder graphs, using shape-only operands.
        ``synthetic_rates``: the rates, or ``drafts -> rates`` (per draft
        width), the verify ops are built with. ``masked_ops``: also compile
        the grammar-masked plain steps (structured outputs; with DSpark, the
        steps where a structured request decodes). ``block``: also compile
        the block verify ops. ``deferred_states``: the batched verify shapes
        whose (non-block) op defers its recurrent KDA states (to the draft, or
        chained to the next verify, :meth:`chains_states`, which also compiles
        the commit :meth:`settle_states` runs). ``aux_reads``: as
        :meth:`verify_batched`'s, for the greedy batched verifies. ``following``: by
        shape, the :class:`FollowingCall` a chained verify's op runs
        (:meth:`verify_batched`'s ``then``), compiled in it.
        ``draft_decided``: the batched verify shapes whose greedy carried
        commit the draft decides (:meth:`verify_batched`'s ``draft_decides``)."""
        from vllm_torchtpu.megakernel.compilation import CompileCall

        operands = self._operands()
        calls = []

        def add(
            op,
            rows,
            size,
            sampled=False,
            deferred=False,
            leading=None,
            chained_rows=None,
            followed=(),
        ):
            calls.append(
                CompileCall(
                    op,
                    (
                        *(
                            leading
                            if leading is not None
                            else self._deferred_operands(chained_rows)
                            if deferred
                            else operands
                        ),
                        torch.empty(size, dtype=torch.int32),
                        *followed,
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
            carried = (
                not single
                and not deferred
                and self._carries_kda_commit(requests, rows_per)
            )
            leading = None
            if carried:
                null_rows = self._null_carried_rows(requests)
                carried_conv = self._carries_kda_conv(requests, rows_per)
                leading = self._carried_operands(null_rows, carried_conv)
                calls.append(
                    CompileCall(
                        self._build_kda_conv_flush(requests),
                        (
                            *self._banks,
                            self.carried_conv_buffer(),
                            self.carried_state_buffer(),
                            null_rows,
                        ),
                        {},
                        priority=0,
                    )
                    if carried_conv
                    else CompileCall(
                        self._build_kda_flush(requests),
                        (self._banks[1], self.carried_state_buffer(), null_rows),
                        {},
                        priority=0,
                    )
                )
            chained_rows = None
            if deferred and self.chains_states(requests, rows_per):
                chained_rows = self._unchained_rows(requests)
                calls.append(
                    CompileCall(
                        self._build_settle(requests, rows_per),
                        (
                            *self._banks,
                            self.conv_post_state_buffer(),
                            self.post_state_buffer(),
                            chained_rows,
                        ),
                        {},
                        priority=0,
                    )
                )
            for sampled in (False, True)[: 1 + block]:
                verify_args = (
                    aux_layers,
                    requests,
                    rows_per,
                    control,
                    rates,
                    sampled,
                    not sampled and deferred,
                    not sampled and carried,
                    None if sampled else aux_reads,
                    not sampled and carried and (requests, rows_per) in draft_decided,
                )
                then = None if sampled else (following or {}).get((requests, rows_per))
                if single:
                    op = self._build_verify(aux_layers, control, rates, sampled)
                elif then is not None:
                    if chained_rows is None:
                        raise ValueError("a verify runs a following call only chained")
                    op = self._build_verify_then(
                        self._build_verify_batched(*verify_args, program=True), then
                    )
                else:
                    op = self._build_verify_batched(*verify_args)
                if not sampled:
                    add(
                        op,
                        rows,
                        size,
                        deferred=deferred,
                        leading=leading,
                        chained_rows=chained_rows,
                        followed=then.operands if then is not None else (),
                    )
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
        carry_states=False,
        aux_reads=None,
        draft_decides=False,
        program=False,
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
        stack output returned by the op would be copied whole).
        ``carry_states``: the same outputs, the post-states in
        :meth:`carried_state_buffer`, for the next verify of the shape to read
        where they are: its operands are :meth:`_carried_operands`, and the
        commit rows they end with are carried in (paged.carry_kda_states);
        at :meth:`_carries_kda_conv` shapes the convolution post-states too,
        in :meth:`carried_conv_buffer`, before the rows.
        Chained (:meth:`chains_states`), it also takes the last verify's rows,
        whose requests in the same rows continue from their post-states there,
        and leaves the convolution states uncommitted too, in the donated
        :meth:`conv_post_state_buffer`. ``program``: the op's
        :class:`ShardedProgram` instead (:meth:`verify_batched`'s ``then``)."""
        if defer_states and carry_states:
            raise ValueError(
                "a verify either defers its states to the draft or carries them"
            )
        chained = defer_states and self.chains_states(requests, rows_per)
        carried_conv = carry_states and self._carries_kda_conv(requests, rows_per)
        if draft_decides and not (
            carried_conv
            and (requests, rows_per)
            in kernel_config.active().verify_lm_head_draft_shapes
        ):
            raise ValueError(
                "the draft decides only a verify_lm_head_draft_shapes carried commit"
            )
        key = ("verify", aux_layers, requests, rows_per, control.key(), synthetic_rates)
        key += ("block",) if block else ()
        key += ("defer_states",) if defer_states else ()
        key += ("carry_states",) if carry_states else ()
        key += ("carried_conv",) if carried_conv else ()
        key += ("draft_decides",) if draft_decides else ()
        key += ("chained",) if chained else ()
        key += (("aux_reads", aux_reads),) if aux_reads is not None else ()
        if key in self._ops:
            return self._ops[key + ("program",) if program else key]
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
        # The stack lands the aux rows in request order itself.
        group_aux = (
            self.attention_dp == 2
            and aux_reads is not None
            and (requests, rows_per)
            in kernel_config.active().verify_aux_group_rows_shapes
        )
        if aux_reads is not None:
            options["aux_reads"] = aux_reads
        if group_aux:
            options["aux_group_rows"] = True
        if draft_decides:  # the draft projects the rows (PendingCarry)
            options["final_rows"] = True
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
        transpose_logits = (
            self.attention_dp == 2
            and (requests, rows_per)
            in kernel_config.active().verify_logits_transpose_shapes
        )
        # The stack's aux copies land the rows in request order there.
        (megakernel,) = kernel_modules("decode_megakernel")
        aux_group_major = (
            self.attention_dp == 2
            and (requests, rows_per) in megakernel.AUX_GROUP_MAJOR_SHAPES
        )
        if aux_group_major:
            options["aux_group_major"] = True

        native = defer_states or carry_states  # _native_weights
        if native:
            names = self._deferred_names()
            count = len(names) + len(STACKED_FAMILIES)

        def body(*args):
            weights = {name: args[i][0] for i, name in enumerate(names)}
            post_states = {}
            if native:
                for stacked, family in zip(
                    args[len(names) : count], STACKED_FAMILIES, strict=True
                ):
                    weights.update((name, stacked[0]) for name in family)
            if defer_states:  # the post-state buffer follows the banks
                post_states = {"recurrent_post_states": args[count + 2][0]}
                if chained:  # the convolution post-state buffer follows it
                    post_states["convolution_post_states"] = args[count + 3][0]
                args = args[: count + 2] + args[count + 3 + chained :]
            # The carried verify's post-state buffer and rows follow the banks.
            if carry_states:
                post_states = {"recurrent_post_states": args[count + 2][0]}
                if carried_conv:
                    post_states["convolution_post_states"] = args[count + 3][0]
                carried_rows = args[count + 3 + carried_conv][0]
                args = args[: count + 2] + args[count + 4 + carried_conv :]
            if chained:  # the last verify's rows follow the index cache
                post_states["post_state_rows"] = args[-2][0]
                args = args[:-2] + args[-1:]
            if native and PACKED_NORMS in weights:  # (_native_weights)
                norms = weights.pop(PACKED_NORMS)
                weights.update(m_qnorm=norms, m_knorm=norms)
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
            if carry_states:
                carried = paged.carry_kda_states(
                    recurrent,
                    post_states["recurrent_post_states"],
                    carried_rows,
                    operands[3],
                    attention_dp=self.attention_dp,
                    sequence_rows=rows_per,
                    sequence_parallel_size=options.get("sequence_parallel_size", 4),
                    conv=(conv, post_states["convolution_post_states"])
                    if carried_conv
                    else None,
                )
                if carried_conv:
                    conv, recurrent, post_states["carried_sources"] = carried
                    old_conv = conv
                else:
                    recurrent, post_states["carried_sources"] = carried
                old_recurrent = recurrent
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
                **({"stacked_norms": STACKED_FAMILIES} if native else {}),
            )
            output = logits
            if draft_decides:  # the rows, in the stack's order, for the draft

                def logits():
                    projected = jnp.dot(
                        output, weights["lm_head"], preferred_element_type=jnp.float32
                    )
                    return from_dp_group_rows(projected, self.attention_dp)

            if placed is not None:
                if not draft_decides:
                    output = logits = (
                        from_dp_group_rows(logits, self.attention_dp)
                        if transpose_logits
                        else logits[placed]
                    )
                if not (aux_group_major or group_aux):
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
                defer_states or carry_states,
                chained or carried_conv,
                draft_decides,
            )
            return (
                output[None],
                aux,
                decisions,
                conv[None],
                recurrent[None],
                *pool,
                *committed,
                *(value[None] for value in deferred),
            )

        post = defer_states or carry_states
        # The sharded operands.
        held = count + 2 + post + carry_states + carried_conv + chained + pools + index
        in_specs = (P(AXIS),) * (held + chained) + (P(AXIS) if block else P(),)
        out_specs = (P(AXIS), P(), P(), P(AXIS), P(AXIS)) + (P(AXIS),) * (
            pools + index + 2 * post + carried_conv + chained - draft_decides
        )
        # The carried rows are read, not donated (a null set is reused).
        donated = tuple(
            i
            for i in range(count, held)
            if not (carry_states and i == count + 3 + carried_conv)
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
            + (("carry_states",) if carry_states else ())
            + (("carried_conv",) if carried_conv else ())
            + (("draft_decides",) if draft_decides else ())
            + (("chained",) if chained else ())
        )
        parts = ShardedProgram(
            f"pallas::k3_decode_verify{requests}x{rows_per}{'_block' if block else ''}"
            + ("_states" if defer_states else "")
            + ("_carried" if carry_states else ""),
            body,
            in_specs,
            out_specs,
            donated,
            export_key,
        )
        self._ops[key + ("program",)] = parts
        self._ops[key] = register_op(
            parts.name,
            self.mesh,
            body,
            in_specs,
            out_specs,
            donate_argnums=donated,
            export_key=export_key,
        )
        return self._ops[key + ("program",) if program else key]

    def _build_verify_then(self, verify: ShardedProgram, then: FollowingCall) -> Any:
        """One op running ``verify``'s program and then ``then.fn`` on its
        logits, aux rows and decisions: one device program for both. The op
        returns the verify's other outputs, not those three (a returned output
        is copied out of the program), then ``then``'s."""
        key = ("verify_then", verify.export_key, then.key)
        if key not in self._ops:
            count = len(verify.in_specs)
            mapped = jax.shard_map(
                verify.body,
                mesh=self.mesh,
                in_specs=verify.in_specs,
                out_specs=verify.out_specs,
                check_vma=False,
            )

            def fn(*args):
                outputs = mapped(*args[:count])
                logits, aux, decisions = outputs[:3]
                return (*outputs[3:], *then.fn(aux, logits, decisions, *args[count:]))

            self._ops[key] = register_grouped_global_op(
                f"{verify.name}_{then.name}",
                self.mesh,
                fn,
                verify.in_specs + then.in_specs,
                verify.out_specs[3:] + then.out_specs,
                donate_argnums=verify.donated + tuple(count + i for i in then.donated),
                export_key=repr((verify.export_key, then.key)),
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
        packet=None,
        row_slots=None,
        aux_reads=None,
        then: FollowingCall | None = None,
        draft_decides=False,
    ):
        """Batched verify/accept/commit with only persistent state live out:
        ``(logits, aux, decisions, accepted)``. ``defer_states`` (attention
        DP2): ``accepted`` is an :class:`AcceptedStates` whose recurrent KDA
        states the next op commits (the DP2 draft), else None; at
        :meth:`chains_states` shapes None, the states left for the next
        verify. Otherwise a greedy verify of ``kda_carried_commit_shapes``
        carries its recurrent commit (at :meth:`_carries_kda_conv` shapes the
        convolution commit too) to the next one (:meth:`flush_kda`).
        ``packet``: what :meth:`_build_verify_metadata` returns for ``(ids,
        state, modes)``, built by the caller's op (not with ``bank``).
        ``row_slots``: each plan row's KDA slot (the host's plan); a chained
        verify whose shape and row slots are the last one's continues from its
        post-states, any other first commits them (:meth:`settle_states`).
        ``aux_reads``: what each rank's reader of the aux rows takes of them
        (the draft's ``aux_reads``; the stack's, in the decoder's row order: a
        DP group's requests are its rows), or None for every row. With it the
        returned aux, though replicated in form, may hold on each device only
        what that device's reader takes: read it only there.
        ``then`` (a chained verify): the op runs it after the verify, in one
        device program (:meth:`_build_verify_then`), and returns
        ``then.finish`` of its outputs instead. ``draft_decides``
        (the draft's ``decides_verify``): a carried commit's verify returns its
        final rows for ``logits`` and leaves its greedy decisions and commit
        rows to the draft: ``accepted`` is a :class:`PendingCarry`."""
        block = bank is not None
        shape = (requests, rows_per)
        carry = not (block or defer_states) and self._carries_kda_commit(*shape)
        carried_conv = carry and self._carries_kda_conv(*shape)
        draft_decides = carry and draft_decides
        if packet is None:
            (packet,) = self._build_verify_metadata(
                control, requests, rows_per if block else 0
            )(ids, state, modes, *((bank,) if block else ()))
        elif block:
            raise ValueError("a block verify's packet leads with the bank's scores")
        verify_args = (
            tuple(aux_layers),
            requests,
            rows_per,
            control,
            synthetic_rates,
            block,
            defer_states,
            carry,
            aux_reads,
            draft_decides,
        )
        op = self._build_verify_batched(*verify_args)
        chained = defer_states and self.chains_states(requests, rows_per)
        followed = ()
        if then is not None:
            if not chained:
                raise ValueError("a verify runs a following call only chained")
            op = self._build_verify_then(
                self._build_verify_batched(*verify_args, program=True), then
            )
            followed = then.operands
        chained_rows = None
        if chained:
            key = ((requests, rows_per), row_slots)
            if row_slots is not None and self._chain and self._chain[:2] == key:
                chained_rows = self._chain[2]
                self._chain = None  # this verify reads them in place
            else:  # (_operands commits the last chain first)
                chained_rows = self._unchained_rows(requests)
        if carry:
            if self._carried is not None and self._carried[0] != shape:
                self.flush_kda()
            rows = (
                self._carried[1]
                if self._carried is not None
                else self._null_carried_rows(requests)
            )
            if rows is None:
                raise RuntimeError(_AWAITS_DRAFT)
            self._carried = None
            operands = self._carried_operands(rows, carried_conv)
        elif defer_states:
            operands = self._deferred_operands(chained_rows)
        else:
            operands = self._operands()
        outputs = self._run(op, requests * rows_per, *operands, packet, *followed)
        if then is not None:  # (_build_verify_then: not the logits, aux, decisions)
            sharded = aux = decisions = None
            conv, recurrent, *pools = outputs
            followed = pools[-len(then.out_specs) :]
            pools = pools[: -len(then.out_specs)]
        else:
            sharded, aux, decisions, conv, recurrent, *pools = outputs
        accepted = None
        if carry:
            if draft_decides:  # the conv buffer, written in place; the draft's rows
                *pools, self.carried_states, self.carried_conv_states = pools
                rows = None
            elif carried_conv:  # the buffers, written in place
                *pools, self.carried_states, self.carried_conv_states, rows = pools
            else:
                *pools, self.carried_states, rows = pools
            self._adopt(conv, recurrent, pools)
            self._carried = (shape, rows)
            if draft_decides:
                accepted = PendingCarry(
                    self._banks[0].shape[1] // self.attention_dp,
                    lambda rows: self._decide_carried(shape, rows),
                )
            return sharded, aux, decisions, accepted
        if defer_states:
            if chained:
                *pools, states, conv_states, rows = pools
                self.conv_post_states = conv_states  # donated, written in place
            else:
                *pools, states, rows = pools
            self.post_states = states  # the donated buffer, written in place
            if chained:
                self._chain = ((requests, rows_per), row_slots, rows)
            else:
                accepted = AcceptedStates(
                    recurrent, states, rows, self._adopt_recurrent
                )
                recurrent = None  # the bank is the commit's until it is adopted back
        self._adopt(conv, recurrent, pools)
        if then is not None:
            return then.finish(tuple(followed))
        return sharded, aux, decisions, accepted

    def _adopt_recurrent(self, recurrent) -> None:
        self._banks[1] = recurrent

    def _decide_carried(self, shape: tuple[int, int], rows: torch.Tensor) -> None:
        """The draft's rows of the last verify's carried commit (PendingCarry)."""
        carried = self._carried
        if carried is None or carried[0] != shape or carried[1] is not None:
            raise RuntimeError("K3 decode: no carried commit awaits the draft's rows")
        self._carried = (shape, rows)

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
        chained=False,
        draft_decides=False,
    ):
        """Acceptance and the accepted rows' KDA commit: ``(decisions, conv,
        recurrent)``. ``defer_states`` (attention DP2, null commits skipped):
        only the convolution states are committed; the recurrent bank comes
        back as it was, followed by ``new_recurrent`` and the rows' ``[targets
        | sources]`` for :class:`AcceptedStates`. ``chained``
        (:meth:`DecodeOps.chains_states`, or a carried convolution commit):
        the convolution bank comes back as it was too, ``new_conv`` before the
        rows, for the next verify to read or :meth:`DecodeOps.settle_states`
        (:meth:`DecodeOps.flush_kda`) to commit. ``draft_decides`` (a carried
        commit at ``KernelConfig.verify_lm_head_draft_shapes``): ``logits`` is
        a callable returning them, called only for a step with sampled rows
        (:func:`sampling.draft_decided_acceptance`), and the rows are left out:
        the DP2 draft decides them (:class:`PendingCarry`)."""
        from vllm_torchtpu.megakernel.kimi_k3 import sampling

        requests = modes.shape[0]
        rows_per = tokens.shape[0] // requests
        one_sequence = self._one_sequence(single, tokens.shape[0], rows_per)
        flat_gather = one_sequence or (
            self.attention_dp == 2
            and (requests, rows_per) in kernel_config.active().verify_flat_gather_shapes
        )
        one_reduce = (
            self.attention_dp == 2
            and (requests, rows_per)
            in kernel_config.active().verify_greedy_reduce_shapes
        )
        if draft_decides:
            if drafts is not None:
                raise ValueError("a block verify decides its rows itself")
            decisions = sampling.draft_decided_acceptance(
                logits,
                tokens.reshape(requests, rows_per),
                positions.reshape(requests, rows_per)[:, 0],
                modes,
                control.sampling(plan),
                synthetic_rates=synthetic_rates,
                flat_gather=flat_gather,
                one_reduce=one_reduce,
            )
        elif drafts is not None:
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
                one_reduce=one_reduce,
            )
        if draft_decides:  # the DP2 draft's argmax decides the rows (PendingCarry)
            if not (defer_states and chained):
                raise ValueError("the draft decides only a carried commit's rows")
            return decisions, conv, recurrent, new_recurrent, new_conv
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
            rows = jnp.concatenate((targets, sources)).astype(jnp.int32)
            if chained:
                return decisions, conv, recurrent, new_recurrent, new_conv, rows
            conv = self.paged.commit_selected_conv_rows(
                conv, new_conv, targets, sources, null_period
            )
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


@dataclasses.dataclass
class PendingCarry:
    """A carried-commit verify's accepted rows, decided by the DP2 draft that
    follows it (``KernelConfig.verify_lm_head_draft_shapes``): the draft op
    takes ``bank`` (the KDA slots a DP group) to build each rank's ``[targets |
    sources]`` as :meth:`DecodeOps._finish_verify` does from the decisions
    (``dspark_dp2.make_control_update``'s ``carry_bank``) and hands them to
    ``adopt``. Until then the carried commit cannot be flushed."""

    bank: int
    adopt: Callable[[torch.Tensor], None]


# Weight families a deferred-states or carried-commit verify takes as one operand
# a group (stacked, exact FP32 converts), so its post-state buffers, a chained
# verify's rows and a carried verify's commit rows fit Torch's 64-operand limit;
# the stack reads each family at its offset (stacked_norms).
STACKED_FAMILIES = (("attn_norm", "ffn_norm", "attn_res", "mlp_res"),)


@dataclasses.dataclass(frozen=True)
class ShardedProgram:
    """What :func:`register_op` (``body`` a ``shard_map`` body) or
    :func:`register_global_op` (a global-view function) builds an op from, for
    an op that runs the program inside its own
    (:meth:`DecodeOps._build_verify_then`)."""

    name: str
    body: Callable[..., Any]
    in_specs: tuple
    out_specs: tuple
    donated: tuple[int, ...]
    export_key: str


@dataclasses.dataclass
class FollowingCall:
    """A global-view call that a chained verify's op runs after the verify, in
    its device program (:meth:`DecodeOps.verify_batched`'s ``then``):
    ``fn(aux, logits, decisions, *operands)`` takes the verify's aux rows,
    logits and decisions as its op would (global arrays of the verify's output
    specs) and ``operands`` (``in_specs``, ``donated`` indices into them);
    ``finish`` takes its ``out_specs`` outputs. ``key`` and ``name``: the op's
    static configuration and name, as its own op's."""

    key: str
    name: str
    fn: Callable[..., Any]
    operands: tuple
    in_specs: tuple
    out_specs: tuple
    donated: tuple[int, ...]
    finish: Callable[[tuple], Any] | None  # None: a compilation call's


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
