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
"""DSpark speculative decoding for the K3 decode megakernel.

The draft is ``kernels.dspark``'s fused Pallas kernel
(``RedHatAI/Kimi-K3-speculator.dspark``, a DFlash-style 5-layer block drafter
with a Markov head) on the decoder's 32-rank mesh. After a verify (acceptance
and the KDA state commit done), :meth:`DsparkDraft.step_single` (seven drafts
alone) or :meth:`DsparkDraft.step_batched` (three alone or several requests)
writes the verified rows' context into the draft's ring and proposes the next
drafts after the verifier's bonus token. The emitted tokens are the target's,
whatever the draft proposes, so a cold ring is correct, only slower until it
fills; after a P/D hand-off the decoder starts from the ring the prefill
computed (:meth:`DsparkDraft.from_ring`, ``draft_ring``).

State per speculating sequence (:class:`DraftState`): the ring ``[1, 5,
2048, 128]`` bf16 per rank, its positions ``[1, 2048]`` and the last output
vector ``[1, 128]`` (``kernels.dspark.OUT_*``: drafts, targets, count, bonus).
The draft's kernel-layout shards (``kernels.dspark.save_kernel_shards``) are in
the pre-shard directory, ``dspark-<the speculator revision's first 8
characters>``.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import jax
import numpy as np
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel.bridge import (
    hbm,
    kernel_mesh,
    materialize,
    register_global_op,
    register_op,
    upload,
)
from vllm_torchtpu.megakernel.kimi_k3 import config as kernel_config
from vllm_torchtpu.megakernel.kimi_k3.decode_ops import (
    FollowingCall,
    PendingCarry,
    ShardedProgram,
    call_with_effort,
    decode_effort_options,
    dp_group_rows,
)
from vllm_torchtpu.megakernel.kimi_k3.draft_mla import _bank_scores, _draft_noise
from vllm_torchtpu.megakernel.kimi_k3.program import TP_SIZE, kernel_modules

logger = init_logger(__name__)

AXIS = "tp"
# The kernel weights a shared-head draft takes from the target (attach_target).
SHARED_HEAD_NAMES = ("lm_head", "embed", "mask_embed")


@dataclasses.dataclass
class DraftState:
    """One speculating sequence's draft state (device tensors)."""

    # None while ``stacked`` holds them.
    cache: torch.Tensor | None  # [1, layers, window, 128] bf16, this rank's KV head
    positions: torch.Tensor | None  # [1, window] int32 (replicated), -1 = empty
    own_vector: torch.Tensor | None  # [1, 128] int32 (replicated): ``vector``
    # The ring's KV-head layout: None (cold: any), "tp32" (rank r holds head r // 2:
    # the prefill's, the TP32 kernel's) or a DP group g (the DP2 kernel's: rank r
    # holds head r % 16 for group g's requests).
    layout: Any = None
    # The ring, positions and vector as entry ``index`` of a DP2 draft call's
    # outputs (DsparkDraft._step_dp2, DsparkDraft._own_ring).
    stacked: StackedRings | None = None
    index: int = 0

    @property
    def vector(self) -> torch.Tensor:
        """The last step's output vector (a stacked state's is split out of its
        call's vectors on first use)."""
        if self.own_vector is None:
            assert self.stacked is not None
            self.own_vector = self.stacked.vector(self.index)
        return self.own_vector


class StackedRings:
    """A DP2 draft call's rings ``[1, R, layers, window, 128]``, positions
    ``[1, R, window]`` and vectors ``[1, R, 128]`` on its request axis: passed to
    the next call as they are (``caches`` None then), or split per request once
    (``split``; the vectors by ``unstack_vectors``, ``vector_split``)."""

    def __init__(
        self,
        caches: torch.Tensor,
        positions: torch.Tensor,
        vectors: torch.Tensor,
        unstack_vectors: Any,
    ) -> None:
        from torch_tpu._internal.sync import synchronize

        synchronize([caches, positions, vectors], wait=False)  # as _settled
        self.caches: torch.Tensor | None = caches
        self.positions: torch.Tensor | None = positions
        # Each request's (ring, positions) until its state takes them.
        self.split: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None
        self.vectors: torch.Tensor | None = vectors
        self._unstack_vectors = unstack_vectors
        self.vector_split: tuple[torch.Tensor, ...] | None = None

    def vector(self, index: int) -> torch.Tensor:
        """Request ``index``'s vector (the stacked vectors split once, for all)."""
        if self.vector_split is None:
            assert self.vectors is not None
            self.vector_split = tuple(self._unstack_vectors(self.vectors))
            self.vectors = None  # donated to the split
        return self.vector_split[index]


def _settled(state: DraftState) -> DraftState:  # noqa: D103
    """``state`` with its tensors materialized, so batched draft ops compile
    once rather than per mix of new and continuing states (torch_tpu otherwise
    compiles a tensor's deferred work into the graph of the next op taking it)."""
    from torch_tpu._internal.sync import synchronize

    tensors = (state.cache, state.positions, state.own_vector)
    synchronize([t for t in tensors if t is not None], wait=False)
    return state


def _batched_fn(
    dspark: Any,
    fused: Any,
    control: Any,
    names: tuple[str, ...],
    requests: int,
    rows_per: int,
    first: int = 0,
    verified: int | None = None,
    sampled: bool = False,
    commit_states: bool = False,
    control_update: Any = None,
    pad_logits: bool = True,
    chain_enter: bool = False,
    row_take: bool = False,
    carry_bank: int | None = None,
) -> Any:
    """The batched draft op's global-view function: one ``fused`` call over
    the request dimension (the draft weights stream once for all requests),
    then each request's emitted tokens and control entry. The final operand
    holds the verifier's decisions ``[R, 2]`` (accepted count, bonus token).
    A verify of ``verified`` requests wider than one fused call drafts in
    parts: this one takes its requests ``first .. first + requests - 1``
    (their verify rows, decisions and plan rows).

    The states arrive stacked on a request axis (``caches`` ``[1, R, layers,
    window, 128]`` per rank, ``cache_positions`` ``[1, R, window]``,
    ``vectors`` ``[1, R, 128]``) and leave the same way. Module-level so tests
    can drive it with a stub ``fused``. ``sampled``: Gumbel-max drafts, and a
    trailing bank operand (``DsparkDraft.draft_bank``) gets their scores.
    ``commit_states``: three trailing operands, a verify's
    :class:`~decode_ops.AcceptedStates` ``(bank, states, rows)``, which
    ``fused`` (the DP2 kernel's ``commit_states``) commits; the bank is
    returned last. ``control_update`` (one greedy call of all requests):
    ``(vectors, ids, state) -> (emitted, state)``, the updates below in one
    kernel (``dspark_dp2.make_control_update``). ``pad_logits`` False: ``fused``
    takes the requests' verify logits as they come, not padded to the block.
    ``chain_enter`` (with ``control_update`` built so): a final ``modes``
    operand, and the op also returns the next step's verify ids and packet
    (``dspark_dp2.make_control_update``'s ``chain_enter``). ``row_take`` (with
    ``control_update`` built for it, ``runner_rows``): a final ``index``
    operand, and the emitted tokens come in the runner's rows
    (``KimiDecoder._row_take``'s gather, in the control kernel). ``carry_bank``
    (``decode_ops.PendingCarry``'s, with ``control_update`` built for it): the
    logits operand is the verify's final rows, an operand after the commit's is
    the target's LM head, which ``fused`` (built with ``verify_rows``) projects
    them through, and the op returns each rank's ``[targets | sources]`` of the
    verify's carried commit (the control kernel's) after the control state. The
    kernel matches its argmax to the drafts in ``vectors``, the drafts the
    verify operand carries (``dspark_dp2.make_enter_operand`` builds it from
    the same vectors; placeholder requests are forced to 0)."""
    if control_update is not None and (first or verified is not None or sampled):
        raise ValueError("the control kernel takes one greedy call of all requests")
    if (chain_enter or row_take or carry_bank is not None) and control_update is None:
        raise ValueError(
            "the next operand, the runner rows and the carried rows need the "
            "control kernel"
        )
    width, R, k = dspark.ROWS, requests, rows_per
    total = (requests if verified is None else verified) * k
    rows = slice(first * k, (first + R) * k)
    count = len(names)

    def fn(*args):
        import jax.numpy as jnp

        index = ()
        if row_take:
            args, index = args[:-1], args[-1:]
        modes = ()
        if chain_enter:
            args, modes = args[:-1], args[-1:]
        verify_lm = ()
        if carry_bank is not None:  # the target's LM head
            args, verify_lm = args[:-1], args[-1:]
        commit = ()
        if commit_states:
            args, commit = args[:-3], args[-3:]
        weights = {name: args[i] for i, name in enumerate(names)}
        caches, cache_positions, vectors = args[count], args[count + 1], args[count + 2]
        aux, logits, ids, state, decisions = args[count + 3 : count + 8]
        tokens, positions = ids[:total][rows], ids[total : 2 * total][rows]
        indices = ids[3 * total : 4 * total][rows]
        aux, logits = aux[:, rows], logits[:, rows]
        decisions = decisions[first : first + R]
        plan, _ = control.fields(state, first + R)
        plan = plan[first:]
        bases = positions.reshape(R, k)[:, 0]
        forced_count, forced_anchor = decisions[:, 0], decisions[:, 1]
        # Each request's group padded to the kernel's full block width.
        aux_padded = aux.reshape(aux.shape[0], R, k, aux.shape[-1])
        aux_padded = jnp.pad(aux_padded, ((0, 0), (0, 0), (0, width - k), (0, 0)))
        aux_padded = aux_padded.reshape(aux.shape[0], R * width, aux.shape[-1])
        logits_padded = logits
        if pad_logits:
            logits_padded = logits.reshape(logits.shape[0], R, k, logits.shape[-1])
            padding = ((0, 0), (0, 0), (0, width - k), (0, 0))
            logits_padded = jnp.pad(logits_padded, padding)
        # make_fused_draft's singleton ABI omits the request axis. Keep
        # packing/splitting inside this op so returned Torch state buffers
        # retain the canonical shapes across request joins and departures.
        if R == 1:
            caches = caches[:, 0]
            cache_positions = cache_positions[:, 0]
            vectors = vectors[:, 0]
            logits_padded = logits_padded[:, 0]
        vectors_out, caches_out, positions_out, *scores = fused(
            weights,
            caches,
            cache_positions,
            aux_padded,
            logits_padded,
            vectors,
            bases,
            forced_count,
            forced_anchor,
            **({"noise": _draft_noise(control, plan)} if sampled else {}),
            **({"commit": commit} if commit_states else {}),
            **({"verify_lm_head": verify_lm[0]} if verify_lm else {}),
        )
        if commit_states:
            *scores, bank_out = scores
            commit = (bank_out,)
        if R == 1:
            caches_out = caches_out[:, None]
            positions_out = positions_out[:, None]
        if control_update is not None:
            emitted, state, *enter = control_update(
                vectors_out, ids, state, *modes, *index
            )
            carried = ()
            if carry_bank is not None:
                *enter, carried_rows = enter
                carried = (carried_rows,)
            return (
                vectors_out[None],
                caches_out,
                positions_out,
                emitted,
                state,
                *commit,
                *carried,
                *enter,
            )
        accepted_all = vectors_out[:, dspark.OUT_COUNT]  # [R]
        bonus_all = vectors_out[:, dspark.OUT_BONUS]  # [R]
        tokens_r = tokens.reshape(R, k)
        indices_r = indices.reshape(R, k)
        row = jnp.arange(width, dtype=jnp.int32)[None, :]
        emitted = jnp.where(
            row < accepted_all[:, None],
            tokens_r[:, jnp.minimum(jnp.arange(width) + 1, k - 1)],
            jnp.where(row == accepted_all[:, None], bonus_all[:, None], -1),
        ).astype(jnp.int32)
        slots = plan[:, control.SLOT]
        bank = (_global_bank(args[-1], scores[0], slots, R, k),) if sampled else ()
        # Padding requests share slot zero. Match the sequential updates'
        # last-writer semantics explicitly; a scatter with duplicate indices
        # would not guarantee which request wins.
        writer = jnp.max(
            jnp.where(
                jnp.arange(control.slots)[:, None] == slots[None, :],
                jnp.arange(R)[None, :],
                -1,
            ),
            axis=1,
        )
        updates = jnp.stack(
            (
                bonus_all,
                bases + accepted_all + 1,
                jnp.take_along_axis(indices_r, accepted_all[:, None], axis=1)[:, 0],
            )
        )
        banks = jnp.where(
            writer[None, :] >= 0,
            updates[:, jnp.maximum(writer, 0)],
            state[: control.plan_start].reshape(3, control.slots),
        )
        plan = jnp.where(
            (jnp.arange(control.FIELDS)[None, :] == control.RESET)
            & (slots[:, None] != 0),
            0,
            plan,
        )
        state = jnp.concatenate(
            (
                banks.reshape(-1),
                state[control.plan_start : control.plan_start + first * control.FIELDS],
                plan.reshape(-1),
                state[control.plan_start + (first + R) * control.FIELDS :],
            )
        )
        return (
            vectors_out[None],
            caches_out,
            positions_out,
            emitted,
            state,
            *bank,
            *commit,
        )

    return fn


def _global_bank(bank: Any, scores: Any, slots: Any, requests: int, rows: int) -> Any:
    """``bank`` (global view, ``[32, slots, drafts, vocab / 32]``) with each
    request's draft scores (the fused draft's ``[32 R, fused rows, vocab /
    32]``) at its control slot."""
    import jax

    ranks = bank.shape[0]
    scores = scores.reshape(ranks, requests, -1, scores.shape[-1])[:, :, :rows]
    scores = scores.reshape(ranks, requests * rows, scores.shape[-1])
    return jax.vmap(lambda b, s: _bank_scores(b[None], s, slots, rows)[0])(bank, scores)


# The DP2 draft op's operands after its weights that the verify returns: its aux
# rows, logits and decisions (DsparkDraft._dp2_op).
_DP2_DRAFT_FROM_VERIFY = (3, 4, 7)


def _dp2_draft_operands(count, aux, logits, decisions, operands) -> tuple:
    """The DP2 draft op's operands: ``operands`` (``DsparkDraft._dp2_call``'s,
    after ``count`` weights) with the verify's ``aux``, ``logits`` and
    ``decisions`` at :data:`_DP2_DRAFT_FROM_VERIFY`."""
    return (
        *operands[: count + 3],
        aux,
        logits,
        *operands[count + 3 : count + 5],
        decisions,
        *operands[count + 5 :],
    )


def draft_attention_dp(
    requested: int | None, decoder_dp: int, block_verification: bool = False
) -> int:
    """The GQA draft's attention DP (``draft_attention_dp`` in the decode loader
    config): 2 runs every batched draft as the DP2 kernel (``kernels.dspark_dp2``:
    each DP group's requests at TP16, one call for both groups; greedy drafts
    only), 1 the TP32 kernel's calls of up to 16 requests. ``requested`` None
    takes the decoder's attention DP, or 1 with block verification."""
    if requested is None:
        return 2 if decoder_dp == 2 and not block_verification else 1
    requested = int(requested)
    if requested not in (1, decoder_dp) or requested > 2:
        raise ValueError(
            f"draft_attention_dp={requested}: the DSpark draft runs at attention "
            f"DP 1 or the decoder's ({decoder_dp}), at most 2"
        )
    if requested == 2 and block_verification:
        raise NotImplementedError(
            "the attention DP2 DSpark draft is greedy only: block verification "
            "needs draft_attention_dp=1"
        )
    return requested


def draft_class(checkpoint) -> type:
    """The draft implementation for the speculator checkpoint: the MLA draft
    (``Inferact/Kimi-K3-DSpark``, :mod:`draft_mla`) or :class:`DsparkDraft`
    (``RedHatAI/Kimi-K3-speculator.dspark``)."""
    (mla,) = kernel_modules("dspark_mla")
    if mla.is_mla_draft(Path(checkpoint)):
        from vllm_torchtpu.megakernel.kimi_k3.draft_mla import MlaDsparkDraft

        return MlaDsparkDraft
    return DsparkDraft


class DsparkDraft:
    """The fused DSpark draft: weights, per-sequence rings and the step op."""

    def __init__(
        self,
        max_position: int,
        checkpoint: str,
        presharded: Path,
        synthetic_rates: tuple[float, ...] | None = None,
        synthetic_rates_by_width: dict[int, tuple[float, ...]] | None = None,
        block_verification: bool = False,
        attention_dp: int | None = None,
    ):
        (self.dspark,) = kernel_modules("dspark")
        self.block_verification = block_verification
        self.bank: torch.Tensor | None = None
        self.verify_lm_head: torch.Tensor | None = None  # the target's (attach_target)
        # vLLM's synthetic_acceptance_rates: the op then accepts a drawn number
        # of drafts instead of the leading drafts that match the target.
        # synthetic_rates_by_width gives each draft width its own rates.
        self.synthetic_rates = synthetic_rates
        self.synthetic_rates_by_width = synthetic_rates_by_width
        self.config = self.dspark.DraftConfig.from_checkpoint(checkpoint)
        self.mesh, self.rank = kernel_mesh(AXIS, TP_SIZE)
        if self.rank == 0:
            for width, rates in (synthetic_rates_by_width or {}).items():
                logger.info(
                    "K3 DSpark: synthetic acceptance with %d drafts, rates %s "
                    "(mean length %.2f)",
                    width,
                    list(rates),
                    1 + sum(rates),
                )
            if synthetic_rates is not None and synthetic_rates_by_width is None:
                logger.info(
                    "K3 DSpark: synthetic acceptance, rates %s (mean length %.2f)",
                    list(synthetic_rates),
                    1 + sum(synthetic_rates),
                )
        self.names = tuple(self.dspark.WEIGHT_NAMES)
        self.max_position = int(max_position)
        self.weights: dict[str, torch.Tensor] = {}
        self._presharded = (
            Path(presharded) / f"dspark-{Path(checkpoint).resolve().name[:8]}"
        )
        self._ops: dict[Any, Any] = {}
        self._aux_layers = tuple(int(layer) for layer in self.config.aux_layers)
        # At attention DP2 every batched draft runs the DP2 kernel (draft_attention_dp).
        from vllm_torchtpu.megakernel.kimi_k3 import config as kernel_config

        self.attention_dp = draft_attention_dp(
            attention_dp, kernel_config.active().attention_dp, block_verification
        )
        self.dp2 = None
        if self.attention_dp == 2:
            (self.dp2,) = kernel_modules("dspark_dp2")
            self.names = tuple(self.dp2.WEIGHT_NAMES)
        # The last DP2 call's next verify operand (_step_dp2, chained_operand).
        self._next_operand: tuple | None = None

    @property
    def aux_layers(self) -> tuple[int, ...]:
        return self._aux_layers

    @property
    def aux_reads(self) -> tuple[tuple[tuple[int, int, int], ...], ...] | None:
        """What each rank of a batched draft reads of the verify's aux rows
        (``decode_ops.DecodeOps.verify_batched``'s ``aux_reads``): the DP2
        kernel's (``dspark_dp2.aux_reads``), else None (every row)."""
        return None if self.dp2 is None else self.dp2.aux_reads(self.config.hidden)

    def load_weights(self) -> float:
        """This rank's kernel-layout shard (``kernels.dspark.save_kernel_shards``)
        with the RoPE table regenerated for ``max_position`` (the stored one
        covers 16k positions)."""
        import time

        started = time.perf_counter()
        directory = self._presharded
        index = json.loads((directory / "index.json").read_text())
        if (
            index.get("format") != self.dspark.KERNEL_SHARD_FORMAT
            or int(index.get("ranks", 0)) != 32
        ):
            raise ValueError(f"{directory}: not a 32-rank DSpark kernel shard set")
        if self.dp2 is not None:
            return self._load_dp2_weights(directory, index, started)
        raw = np.fromfile(directory / f"rank{self.rank:02d}.bin", dtype=np.uint8)
        for name in self.names:
            if self.config.shared_head and name in SHARED_HEAD_NAMES:
                continue  # the target's (attach_target)
            if name == "rope":
                value = self.dspark.rope_table(self.config, self.max_position + 96)
            else:
                spec = index["arrays"][name]
                dtype = (
                    np.dtype(spec["dtype"])
                    if spec["dtype"] != "bfloat16"
                    else np.dtype(jax.numpy.bfloat16)
                )
                count = int(np.prod(spec["shape"]))
                value = (
                    raw[spec["offset"] : spec["offset"] + count * dtype.itemsize]
                    .view(dtype)
                    .reshape(spec["shape"])
                )
                if name == "q":
                    # [layers, 192, hidden]: 192 is not a whole lane tile, so
                    # [layers, hidden, 192] was laid out hidden-minor and relaid
                    # on every call; the kernel contracts it transposed.
                    value = np.ascontiguousarray(np.swapaxes(value, -1, -2))
            self.weights[name] = upload(value)
        materialize(self.weights["rope"])
        wall = time.perf_counter() - started
        if self.rank == 0:
            gib = (
                sum(t.numel() * t.element_size() for t in self.weights.values()) / 2**30
            )
            logger.info(
                "K3 DSpark: draft weights resident (%.2f GiB per rank, RoPE to %d) "
                "in %.1f s; HBM %s",
                gib,
                self.max_position,
                wall,
                hbm(self.rank),
            )
        return wall

    def _load_dp2_weights(self, directory: Path, index: dict, started: float) -> float:
        """The DP2 kernel's weights for this rank, built from the TP32 shard files
        of the ranks holding its KV head, its twin's MLP channels and its group
        host's fc columns (``dspark_dp2.dp2_rank_weights``)."""
        import time

        raws: dict[int, np.ndarray] = {}

        def read(source: int, name: str) -> np.ndarray:
            if name == "rope":
                return self.dspark.rope_table(self.config, self.max_position + 96)
            if source not in raws:
                raws[source] = np.memmap(
                    directory / f"rank{source:02d}.bin", dtype=np.uint8, mode="r"
                )
            spec = index["arrays"][name]
            dtype = (
                np.dtype(spec["dtype"])
                if spec["dtype"] != "bfloat16"
                else np.dtype(jax.numpy.bfloat16)
            )
            count = int(np.prod(spec["shape"]))
            return (
                np.asarray(
                    raws[source][
                        spec["offset"] : spec["offset"] + count * dtype.itemsize
                    ]
                )
                .view(dtype)
                .reshape(spec["shape"])
            )

        skip = self.dp2.SHARED_NAMES if self.config.shared_head else ()
        for name, value in self.dp2.dp2_rank_weights(
            self.config, read, self.rank, skip
        ).items():
            self.weights[name] = upload(value)
        materialize(self.weights["rope"])
        wall = time.perf_counter() - started
        if self.rank == 0:
            gib = (
                sum(t.numel() * t.element_size() for t in self.weights.values()) / 2**30
            )
            logger.info(
                "K3 DSpark: DP2 draft weights resident (TP16 per group: %.2f GiB "
                "per rank, RoPE to %d) in %.1f s; HBM %s",
                gib,
                self.max_position,
                wall,
                hbm(self.rank),
            )
        return wall

    def takes_states(self, requests: int, rows_per: int) -> bool:
        """Whether this draft's greedy step after a ``requests`` x ``rows_per``
        verify commits the verify's accepted recurrent KDA states
        (``decode_ops.AcceptedStates``) itself: the DP2 kernel at
        ``KernelConfig.draft_state_commit_shapes``, but not where the next verify
        reads them in place (``kda_post_state_chain_shapes``)."""
        settings, shape = kernel_config.active(), (requests, rows_per)
        return (
            self.dp2 is not None
            and settings.kda_skip_null_commits
            and shape in settings.draft_state_commit_shapes
            and shape not in settings.kda_post_state_chain_shapes
        )

    def decides_verify(self, requests: int, rows_per: int) -> bool:
        """Whether this draft's greedy step after a ``requests`` x ``rows_per``
        verify projects the verify's final rows through the target's LM head and
        decides its carried KDA commit's rows (``decode_ops.PendingCarry``):
        the DP2 kernel at ``KernelConfig.verify_lm_head_draft_shapes``."""
        settings, shape = kernel_config.active(), (requests, rows_per)
        return (
            self.dp2 is not None
            and settings.kda_skip_null_commits
            and shape in settings.verify_lm_head_draft_shapes
            and not self.takes_states(requests, rows_per)
        )

    def chains_enter(self, requests: int, rows_per: int) -> bool:
        """Whether the DP2 draft op after a ``requests`` x ``rows_per`` verify
        also returns the next step's verify operand
        (``KernelConfig.draft_chained_enter_shapes``)."""
        settings, shape = kernel_config.active(), (requests, rows_per)
        return (
            shape in settings.draft_chained_enter_shapes
            and shape in settings.draft_control_kernel_shapes
            and shape in settings.draft_stacked_ring_shapes
            and self.dp2 is not None
        )

    def follows_verify(self, requests: int, rows_per: int) -> bool:
        """Whether the greedy DP2 draft after a chained ``requests`` x
        ``rows_per`` verify (``DecodeOps.chains_states``) runs in the verify's
        op (:meth:`following_dp2`, ``KernelConfig.verify_draft_one_program_shapes``)."""
        shape = (requests, rows_per)
        return (
            self.dp2 is not None
            and shape in kernel_config.active().verify_draft_one_program_shapes
        )

    def takes_rows(self, requests: int, rows_per: int) -> bool:
        """Whether the DP2 draft op after a ``requests`` x ``rows_per`` verify
        returns its tokens in the runner's rows, given their index
        (``KernelConfig.draft_row_take_shapes``)."""
        settings, shape = kernel_config.active(), (requests, rows_per)
        return (
            shape in settings.draft_row_take_shapes
            and shape in settings.draft_control_kernel_shapes
            and self.dp2 is not None
        )

    def chained_operand(self, control_state, vectors, modes) -> tuple | None:
        """``(ids, packet)`` of the next verify the last DP2 draft call
        returned, if it read this ``control_state``, stacked ``vectors``
        (:meth:`batch_vectors`) and ``modes``: what the decoder's enter op
        would build from them. Else None."""
        chained, self._next_operand = self._next_operand, None
        if chained is None:
            return None
        *read, ids, packet = chained
        if all(a is b for a, b in zip(read, (control_state, vectors, modes))):
            return ids, packet
        return None

    def draft_bank(self, control: Any) -> torch.Tensor:
        """The sampled drafts' scores per control slot, for block verification."""
        shape = (1, control.slots, self.dspark.ROWS - 1, self.config.vocab // TP_SIZE)
        if self.bank is None or tuple(self.bank.shape) != shape:
            self.bank = torch.zeros(shape, dtype=torch.float32).to("tpu")
        return self.bank

    def _keep_bank(self, bank: torch.Tensor) -> None:
        if bank is not self.bank:
            assert self.bank is not None
            self.bank.set_(bank)

    def attach_target(self, target_weights: dict[str, torch.Tensor]) -> None:
        """A shared-head draft's LM head and embedding (the decoder's, in the
        kernel's layout already) and the mask token's embedding row from it.
        Every draft keeps the target's LM head shard for :meth:`decides_verify`
        steps."""
        self.verify_lm_head = target_weights["lm_head"]
        if not self.config.shared_head:
            return
        self.weights["lm_head"] = target_weights["lm_head"]
        self.weights["embed"] = target_weights["embedding"]
        mask, vocab = self.config.mask_token, self.config.vocab // TP_SIZE

        def body(embedding):
            import jax.numpy as jnp

            rank = jax.lax.axis_index(AXIS)
            local = mask - rank * vocab
            row = embedding[0][jnp.clip(local, 0, vocab - 1)].astype(jnp.float32)
            row = jnp.where((local >= 0) & (local < vocab), row, 0.0)
            return (jax.lax.psum(row, AXIS).astype(jnp.bfloat16)[None, None],)

        op = register_op(
            "pallas::k3_dspark_mask_embed",
            self.mesh,
            body,
            (P(AXIS),),
            (P(AXIS),),
            export_key=repr(("dspark_mask_embed", mask, vocab)),
        )
        (self.weights["mask_embed"],) = op(self.weights["embed"])
        if self.dp2 is not None:
            # The DP2 rank's LM head and embedding: TP32 vocabulary shards i and
            # i + 16 (its own and its twin's).
            dp2 = self.dp2

            def twins(lm_head, embed):
                return (dp2.twin_vocab(lm_head, 2), dp2.twin_vocab(embed, 1))

            twin_op = register_op(
                "pallas::k3_dspark_dp2_twin_vocab",
                self.mesh,
                twins,
                (P(AXIS), P(AXIS)),
                (P(AXIS), P(AXIS)),
            )
            self.weights["lm_head"], self.weights["embed"] = twin_op(
                self.weights["lm_head"], self.weights["embed"]
            )

    def new_state(self, anchor: int | torch.Tensor) -> DraftState:
        """A cold draft state whose next verify is ``anchor`` followed by
        ``anchor`` repeated as placeholder drafts (they are simply rejected)."""
        c = self.config
        cache = torch.zeros(self.ring_shape(1), dtype=self.ring_dtype).to("tpu")
        positions = torch.full((1, c.window), -1, dtype=torch.int32).to("tpu")
        return _settled(DraftState(cache, positions, self._vector(anchor)))

    @property
    def ring_dtype(self) -> torch.dtype:
        """A ring's dtype: uint8 for the FP8 ring (KernelConfig.draft_ring_fp8,
        ``kernels.dspark.ring_cache_shape``), else bf16."""
        return torch.uint8 if kernel_config.active().draft_ring_fp8 else torch.bfloat16

    def ring_shape(self, *lead: int) -> tuple[int, ...]:
        """``lead`` then one request's ring on a rank, ``[layers, window (+ the
        FP8 ring's scale rows), 128]``."""
        (dspark,) = kernel_modules("dspark")
        fp8 = kernel_config.active().draft_ring_fp8
        return (*lead, *dspark.ring_cache_shape(self.config, fp8))

    def from_ring(
        self,
        cache: torch.Tensor,
        positions: torch.Tensor,
        anchor: int | torch.Tensor,
        vector: torch.Tensor | None = None,
        layout: Any = "tp32",
    ) -> DraftState:
        """A draft state over a ring the prefill computed
        (``KdaImporter.import_ring``: ``cache [1, layers, window, 128]``,
        ``positions [1, window]``); its next verify is ``anchor`` with
        placeholder drafts, like :meth:`new_state`'s. ``vector`` and
        ``layout``: ``KdaImporter.import_join`` 's (its vector of ``anchor``
        and ring layout)."""
        if vector is None:
            vector = self._vector(anchor)
        return _settled(DraftState(cache, positions, vector, layout=layout))

    def _vector(self, anchor: int | torch.Tensor) -> torch.Tensor:
        # Built on the device either way, then settled with its state: the
        # draft ops compile per operand history (see _settled).
        vector = torch.full((1, 128), -1, dtype=torch.int32).to("tpu")
        if not isinstance(anchor, torch.Tensor):
            anchor = torch.tensor([int(anchor)], dtype=torch.int32).to("tpu")
        anchor = anchor.reshape(1).to(torch.int32)
        vector[0, : self.dspark.ROWS - 1] = anchor
        vector[0, self.dspark.OUT_BONUS] = anchor[0]
        # Indexed writes leave a flat backing buffer even after _settled; the
        # clone has draft outputs' [1, 128] backing, so mixes of new and
        # continuing states share an executable.
        return vector.clone()

    def _synthetic_rates(self, drafts: int) -> tuple[float, ...] | None:
        """The synthetic rates a verify of ``drafts`` drafts draws from."""
        if self.synthetic_rates_by_width is not None:
            return self.synthetic_rates_by_width[drafts]
        return self.synthetic_rates

    def _build_single(self, control: Any, sampled: bool = False) -> Any:
        key = ("owned", control.key()) + (("sampled",) if sampled else ())
        if key in self._ops:
            return self._ops[key]

        dspark, rows = self.dspark, self.dspark.ROWS
        fused = dspark.make_fused_draft(
            self.config, self.mesh, rows, requests=1, sampled=sampled
        )
        names = self.names
        count = len(names)

        def fn(*args):
            import jax.numpy as jnp

            weights = {name: args[i] for i, name in enumerate(names)}
            cache, positions, aux, logits, previous, ids, state, decisions = args[
                count : count + 8
            ]
            tokens, base, slot = ids[:rows], ids[rows], ids[2 * rows]
            forced_count, forced_anchor = decisions[0, 0], decisions[0, 1]
            plan = control.fields(state, 1)[0]
            vector, cache, positions, *scores = fused(
                weights,
                cache,
                positions,
                aux,
                logits,
                previous,
                base[None],
                forced_count[None],
                forced_anchor[None],
                **({"noise": _draft_noise(control, plan)} if sampled else {}),
            )
            bank = (
                (_global_bank(args[-1], scores[0], plan[:, control.SLOT], 1, rows),)
                if sampled
                else ()
            )
            accepted, bonus = vector[0, dspark.OUT_COUNT], vector[0, dspark.OUT_BONUS]
            row = jnp.arange(rows, dtype=jnp.int32)
            emitted = jnp.where(
                row < accepted,
                tokens[jnp.minimum(row + 1, rows - 1)],
                jnp.where(row == accepted, bonus, -1),
            ).astype(jnp.int32)
            following = jnp.concatenate(
                (
                    bonus[None],
                    vector[0, dspark.OUT_DRAFTS : dspark.OUT_DRAFTS + rows - 1],
                )
            )
            following_ids = jnp.concatenate(
                (
                    following,
                    base + accepted + 1 + row,
                    ids[2 * rows : 3 * rows],
                    accepted[None],
                    ids[3 * rows + 1 :],
                )
            ).astype(jnp.int32)
            state = state.at[slot].set(bonus)
            state = state.at[control.slots + slot].set(base + accepted + 1)
            state = state.at[2 * control.slots + slot].set(accepted)
            reset = control.plan_start + control.RESET
            state = state.at[reset].set(jnp.where(slot != 0, 0, state[reset]))
            return (
                vector,
                cache,
                positions,
                emitted[None],
                following_ids,
                state,
                *bank,
            )

        in_specs = (
            (P(AXIS),) * count
            + (P(AXIS), P(), P(), P(AXIS), P(), P(), P(), P())
            + (P(AXIS),) * sampled
        )
        out_specs = (P(), P(AXIS), P(), P(), P(), P()) + (P(AXIS),) * sampled
        self._ops[key] = register_global_op(
            f"pallas::k3_dspark_draft_owned{'_sampled' if sampled else ''}",
            self.mesh,
            fn,
            in_specs,
            out_specs,
            donate_argnums=(count,) + (count + 8,) * sampled,
            export_key=repr(
                (
                    "dspark_draft_owned_rq",
                    control.key(),
                    names,
                    self.max_position,
                    dataclasses.astuple(self.config),
                )
                + (("sampled",) if sampled else ())
            ),
        )
        return self._ops[key]

    def _build_metadata(self, requests: int) -> Any:
        """Pack replicated metadata before the large-batch draft boundary.

        Sixteen caches/positions/vectors plus weights exceed Torch's
        64-argument limit; two packed metadata tensors keep that op below it,
        while its outputs stay canonical per-request buffers.
        """
        key = ("metadata", requests)
        if key not in self._ops:

            def fn(*args):
                import jax.numpy as jnp

                return (
                    jnp.stack(args[:requests], axis=1),
                    jnp.stack(args[requests:], axis=1),
                )

            self._ops[key] = register_global_op(
                f"pallas::k3_dspark_metadata_r{requests}",
                self.mesh,
                fn,
                (P(),) * (2 * requests),
                (P(), P()),
                export_key=repr(("dspark_metadata", requests, self.config.window)),
            )
        return self._ops[key]

    @staticmethod
    def parts(requests: int, rows_per: int) -> list[tuple[int, int]]:
        """``(first, count)`` of each fused draft call after a verify of
        ``requests`` requests: the fused kernel drafts at most 16 requests of
        up to four rows, or 8 of more."""
        size = 16 if rows_per <= 4 else 8
        return [
            (first, min(size, requests - first)) for first in range(0, requests, size)
        ]

    def _build_batched(
        self,
        control: Any,
        requests: int,
        rows_per: int,
        first: int = 0,
        verified: int | None = None,
        sampled: bool = False,
    ) -> Any:
        """The draft step after a batched verify (``DecodeOps.
        verify_batched``): one fused kernel call over the request dimension
        (the weights stream once for all requests; ``_batched_fn``), then each
        request's control entry advanced. ``first`` / ``verified``: this
        call's part of a wider verify (``parts``)."""
        verified = requests if verified is None else verified
        key = ("batched", control.key(), requests, rows_per, first, verified)
        key += ("sampled",) if sampled else ()
        if key in self._ops:
            return self._ops[key]
        fused = self.dspark.make_fused_draft(
            self.config, self.mesh, rows_per, requests=requests, sampled=sampled
        )
        batched_fn = _batched_fn(
            self.dspark,
            fused,
            control,
            self.names,
            requests,
            rows_per,
            first,
            verified,
            sampled,
        )
        count = len(self.names)

        def fn(*args):
            import jax.numpy as jnp

            R = requests
            if R > 8:
                positions, previous = args[count + R : count + R + 2]
                tail = args[count + R + 2 :]
            else:
                positions = jnp.stack(args[count + R : count + 2 * R], axis=1)
                previous = jnp.stack(args[count + 2 * R : count + 3 * R], axis=1)
                tail = args[count + 3 * R :]
            vectors, caches, positions, emitted, state, *bank = batched_fn(
                *args[:count],
                jnp.stack(args[count : count + R], axis=1),
                positions,
                previous,
                *tail,
            )
            return (
                *(vectors[:, j] for j in range(R)),
                *(caches[:, j] for j in range(R)),
                *(positions[:, j] for j in range(R)),
                emitted,
                state,
                *bank,
            )

        part = "" if verified == requests else f"_part{first}of{verified}"
        metadata = 2 if requests > 8 else 2 * requests
        self._ops[key] = register_global_op(
            f"pallas::k3_dspark_draft_rbatch{requests}x{rows_per}{part}"
            + ("_sampled" if sampled else ""),
            self.mesh,
            fn,
            (P(AXIS),) * count
            + (P(AXIS),) * requests
            + (P(),) * metadata
            + (P(), P(AXIS), P(), P(), P())
            + (P(AXIS),) * sampled,
            (P(),) * requests
            + (P(AXIS),) * requests
            + (P(),) * requests
            + (P(), P())
            + (P(AXIS),) * sampled,
            donate_argnums=tuple(range(count, count + requests))
            + (count + requests + metadata + 5,) * sampled,
            export_key=repr(
                (
                    "dspark_draft_rbatched",
                    control.key(),
                    requests,
                    rows_per,
                    first,
                    verified,
                    self.names,
                    self.max_position,
                    dataclasses.astuple(self.config),
                )
                + (("sampled",) if sampled else ())
            ),
        )
        return self._ops[key]

    def compilation_calls(
        self,
        control: Any,
        spec_alone: bool,
        spec_shapes: tuple[tuple[int, int], ...],
        state_bank: torch.Tensor | None = None,
        post_states: torch.Tensor | None = None,
        runner_rows: int = 0,
        followed: tuple[tuple[int, int], ...] = (),
    ) -> list:
        """Configured draft graphs with canonical state shapes. ``state_bank``
        and ``post_states``: the decoder's recurrent KDA bank and its verifies'
        post-state buffer, for the draft calls that commit a verify's accepted
        states (:meth:`takes_states`). ``runner_rows``: the length of the row
        index the DP2 calls take at :meth:`takes_rows` shapes. ``followed``: the
        shapes whose draft runs in the verify's op (:meth:`compilation_following`).

        Fresh vectors and returned vectors have the same backing shape, so
        these graphs also cover new/continuing state mixtures. The ordinary
        warmup still validates every transition with real donated buffers.
        """
        from vllm_torchtpu.megakernel.compilation import CompileCall

        c = self.config
        weights = tuple(self.weights[n] for n in self.names)
        cache = torch.empty(self.ring_shape(1), dtype=self.ring_dtype)
        positions = torch.empty((1, c.window), dtype=torch.int32)
        vector = torch.empty((1, 128), dtype=torch.int32)
        state = torch.empty(control.size, dtype=torch.int32)
        calls = []
        if self.dp2 is not None:
            return self._dp2_compilation_calls(
                control,
                spec_shapes,
                cache,
                positions,
                vector,
                state,
                state_bank,
                post_states,
                runner_rows,
                followed,
            )
        drafted = {
            count for r, k in spec_shapes for _, count in self.parts(r, k) if count > 8
        }
        for requests in sorted(drafted):
            calls.append(
                CompileCall(
                    self._build_metadata(requests),
                    ((positions,) * requests + (vector,) * requests),
                    {},
                    priority=0,
                )
            )

        def tail(rows, ids_size, requests):
            return (
                torch.empty(
                    (len(self.aux_layers), rows, c.hidden), dtype=torch.bfloat16
                ),
                torch.empty((1, rows, c.vocab // TP_SIZE), dtype=torch.float32),
                torch.empty(ids_size, dtype=torch.int32),
                state,
                torch.empty((requests, 2), dtype=torch.int32),
            )

        bank = (1, control.slots, self.dspark.ROWS - 1, c.vocab // TP_SIZE)
        for sampled in (False, True)[: 1 + self.block_verification]:
            scores = (torch.empty(bank, dtype=torch.float32),) if sampled else ()
            if spec_alone:
                rows = self.dspark.ROWS
                aux, logits, ids, state_, decisions = tail(
                    rows, 3 * rows + 1 + rows * control.pages, 1
                )
                calls.append(
                    CompileCall(
                        self._build_single(control, sampled),
                        (
                            *weights,
                            cache,
                            positions,
                            aux,
                            logits,
                            vector,
                            ids,
                            state_,
                            decisions,
                            *scores,
                        ),
                        decode_effort_options(),
                        priority=2 * rows,
                    )
                )
            for verified, spec_rows in spec_shapes:
                rows = verified * spec_rows
                for first, requests in self.parts(verified, spec_rows):
                    metadata = (
                        (
                            torch.empty((1, requests, c.window), dtype=torch.int32),
                            torch.empty((1, requests, 128), dtype=torch.int32),
                        )
                        if requests > 8
                        else (positions,) * requests + (vector,) * requests
                    )
                    calls.append(
                        CompileCall(
                            self._build_batched(
                                control, requests, spec_rows, first, verified, sampled
                            ),
                            (
                                *weights,
                                *((cache,) * requests),
                                *metadata,
                                *tail(
                                    rows, 4 * rows + verified * control.pages, verified
                                ),
                                *scores,
                            ),
                            decode_effort_options(),
                            priority=2 * rows,
                        )
                    )
        return calls

    def _dp2_compilation_calls(
        self,
        control,
        spec_shapes,
        cache,
        positions,
        vector,
        state,
        state_bank,
        post_states,
        runner_rows=0,
        followed=(),
    ) -> list:
        """:meth:`compilation_calls` under attention DP2: each spec shape's stack,
        draft and unstack ops, and the ring conversion."""
        from vllm_torchtpu.megakernel.compilation import CompileCall

        c = self.config
        calls = [CompileCall(self._dp2_op("ring", 1), (cache,), {}, priority=0)]
        for verified, spec_rows in spec_shapes:
            R, rows = verified, verified * spec_rows
            stacked = self._stacked_operands(R)
            single = {"cache": cache, "positions": positions, "vector": vector}
            for part in ("cache", "positions", "vector"):
                calls.append(
                    CompileCall(
                        self._dp2_op(f"stack_{part}", R),
                        (single[part],) * R,
                        {},
                        priority=0,
                    )
                )
                calls.append(
                    CompileCall(
                        self._dp2_op(f"unstack_{part}", R),
                        (stacked[part],),
                        {},
                        priority=0,
                    )
                )
            commit = ()
            null_period = carry_bank = None
            if state_bank is not None and self.takes_states(R, spec_rows):
                null_period = state_bank.shape[1] // 2
                commit = (
                    state_bank,
                    post_states,
                    torch.empty((1, 2 * R), dtype=torch.int32),
                )
            elif (R, spec_rows) in followed:
                continue  # in the verify's op (compilation_following)
            verify = torch.empty((1, rows, c.vocab // TP_SIZE), dtype=torch.float32)
            if self.decides_verify(R, spec_rows):  # the verify rows, the target's head
                assert state_bank is not None
                carry_bank = state_bank.shape[1] // 2
                verify = torch.empty((1, rows, c.hidden), dtype=torch.bfloat16)
            key, operands = self._dp2_compile_operands(
                control,
                R,
                spec_rows,
                stacked,
                state,
                commit,
                null_period,
                runner_rows,
                carry_bank,
            )
            calls.append(
                CompileCall(
                    self._dp2_op("draft", *key),
                    _dp2_draft_operands(
                        len(self.names),
                        torch.empty(
                            (len(self.aux_layers), rows, c.hidden), dtype=torch.bfloat16
                        ),
                        verify,
                        torch.empty((verified, 2), dtype=torch.int32),
                        operands,
                    ),
                    {},
                    priority=2 * rows,
                )
            )
        return calls

    def _stacked_operands(self, requests: int) -> dict[str, torch.Tensor]:
        """Canonical stacked ring, positions and vectors of a DP2 draft call."""
        c, R = self.config, requests
        return {
            "cache": torch.empty(self.ring_shape(1, R), dtype=self.ring_dtype),
            "positions": torch.empty((1, R, c.window), dtype=torch.int32),
            "vector": torch.empty((1, R, 128), dtype=torch.int32),
        }

    def _dp2_compile_operands(
        self,
        control,
        R,
        spec_rows,
        stacked,
        state,
        commit,
        null_period,
        runner_rows,
        carry_bank=None,
    ) -> tuple[tuple, tuple]:
        """A DP2 draft call's :meth:`_dp2_op` arguments after the kind and its
        canonical operands without the verify's (as :meth:`_dp2_call`'s)."""
        take = self.takes_rows(R, spec_rows)
        key = (
            R,
            control,
            spec_rows,
            null_period,
            runner_rows if take else 0,
            carry_bank,
        )
        operands = (
            *(self.weights[n] for n in self.names),
            stacked["cache"],
            stacked["positions"],
            stacked["vector"],
            torch.empty(4 * R * spec_rows + R * control.pages, dtype=torch.int32),
            state,
            *commit,
            *((self.verify_lm_head,) if carry_bank is not None else ()),
            *(
                (torch.empty(R, dtype=torch.int32),)
                if self.chains_enter(R, spec_rows)
                else ()
            ),
            *((torch.empty(runner_rows, dtype=torch.int32),) if take else ()),
        )
        return key, operands

    def compilation_following(
        self, control: Any, spec_shapes, runner_rows: int = 0
    ) -> dict:
        """The DP2 draft calls the verify ops of ``spec_shapes`` run
        (:meth:`follows_verify`), with canonical operands, by shape: for
        ``DecodeOps.compilation_calls``; :meth:`compilation_calls` leaves them
        out (its ``followed``)."""
        state = torch.empty(control.size, dtype=torch.int32)
        return {
            (R, spec_rows): self._following(
                *self._dp2_compile_operands(
                    control,
                    R,
                    spec_rows,
                    self._stacked_operands(R),
                    state,
                    (),
                    None,
                    runner_rows,
                ),
                None,
            )
            for R, spec_rows in spec_shapes
        }

    def step_batched(
        self,
        states: list[DraftState],
        aux: torch.Tensor,
        logits: torch.Tensor,
        ids: torch.Tensor,
        control_state: torch.Tensor,
        decisions: torch.Tensor,
        control: Any,
        rows_per: int,
        sampled: bool = False,
        accepted: Any = None,
        modes: torch.Tensor | None = None,
        row_index: torch.Tensor | None = None,
    ) -> tuple[list[DraftState], torch.Tensor, torch.Tensor]:
        """Draft after a batched verify whose packed operand was ``ids``.
        ``decisions`` [R, 2] contains its accepted counts and bonus tokens.
        Packing and splitting happen inside the JAX op; each returned
        Torch state owns a canonical per-request buffer, including after
        requests join or leave (under attention DP2 at
        ``draft_stacked_ring_shapes``, a share of the call's stacked rings until
        it needs its own: ``DraftState.stacked``). Returns ``(states, tokens
        [R, 8] -- each request's accepted drafts then its bonus, -1 padded --
        the control state)``. ``sampled``: Gumbel-max drafts, their scores
        kept in the bank (``draft_bank``) for block verification.
        ``accepted``: the verify's ``decode_ops.AcceptedStates``, committed
        by the draft call (:meth:`takes_states`). ``modes``: the verify's
        modes, which the DP2 call takes for the next operand
        (:meth:`chains_enter`, :meth:`chained_operand`). ``row_index``: each
        runner row's request (``R``: none), by which the DP2 call returns the
        tokens at :meth:`takes_rows` shapes, ``[len(row_index), 8]``."""
        if self.dp2 is not None:
            return self._step_dp2(
                states,
                aux,
                logits,
                ids,
                control_state,
                decisions,
                control,
                rows_per,
                sampled,
                accepted,
                modes,
                row_index,
            )
        if accepted is not None:
            raise ValueError("only the DP2 draft commits a verify's KDA states")
        verified = len(states)
        new, emitted = [], []
        for first, R in self.parts(verified, rows_per):
            part = states[first : first + R]
            op = self._build_batched(control, R, rows_per, first, verified, sampled)
            metadata = tuple(s.positions for s in part) + tuple(s.vector for s in part)
            if R > 8:
                metadata = self._build_metadata(R)(*metadata)
            out = call_with_effort(
                op,
                *(self.weights[n] for n in self.names),
                *(s.cache for s in part),
                *metadata,
                aux,
                logits,
                ids,
                control_state,
                decisions,
                *((self.draft_bank(control),) if sampled else ()),
            )
            if sampled:
                *out, bank = out
                self._keep_bank(bank)
            new += [
                _settled(DraftState(out[R + j], out[2 * R + j], out[j]))
                for j in range(R)
            ]
            emitted.append(out[-2])
            control_state = out[-1]
        emitted = emitted[0] if len(emitted) == 1 else torch.cat(emitted)
        return new, emitted, control_state

    # ------------------------------------------------------------ attention DP2
    def _dp2_op(
        self,
        kind: str,
        requests: int,
        control: Any = None,
        rows_per: int = 0,
        null_period: int | None = None,
        runner_rows: int = 0,
        carry_bank: int | None = None,
        program: bool = False,
    ) -> Any:
        """The DP2 step's ops: ``stack_*`` / ``unstack_*`` (the per-request
        caches, positions and vectors to and from one operand: Torch ops take at
        most 64 arguments), ``ring`` (a TP32-layout ring to the DP2 layout) and
        ``draft`` (one DP2 kernel call for both groups' ``requests``, then the
        control updates: ``_batched_fn``; with ``null_period`` it also commits
        a verify's accepted states, a bank of ``2 null_period`` slots; with
        ``runner_rows`` it returns the tokens in the runner's rows,
        :meth:`takes_rows`; with ``carry_bank`` it projects the verify's rows and
        returns its carried commit's rows, :meth:`decides_verify`). ``program``:
        the draft op's :class:`~decode_ops.ShardedProgram` (its global-view
        function)."""
        key = ("dp2", kind, requests, rows_per) + (
            (control.key(),) if control is not None else ()
        )
        key += (null_period,) if null_period is not None else ()
        key += (("rows", runner_rows),) if runner_rows else ()
        key += (("carry", carry_bank),) if carry_bank is not None else ()
        if program:
            self._dp2_op(
                kind, requests, control, rows_per, null_period, runner_rows, carry_bank
            )
            return self._ops[key + ("program",)]
        if key in self._ops:
            return self._ops[key]
        import jax.numpy as jnp

        c, R = self.config, requests
        spec = {"cache": P(AXIS), "positions": P(), "vector": P()}
        # (Stacking is per rank: shard_map ops on each worker's own [1, ...] tensors.)
        if kind.startswith("stack_"):
            part = spec[kind[6:]]
            op = register_op(
                f"pallas::k3_dspark_dp2_{kind}_r{R}",
                self.mesh,
                lambda *a: (jnp.stack(a, axis=1),),
                (part,) * R,
                (part,),
                export_key=repr(("dspark_dp2", kind, R, dataclasses.astuple(c))),
            )
        elif kind.startswith("unstack_"):
            part = spec[kind[8:]]
            op = register_op(
                f"pallas::k3_dspark_dp2_{kind}_r{R}",
                self.mesh,
                lambda a: tuple(a[:, j] for j in range(R)),
                (part,),
                (part,) * R,
                donate_argnums=(0,),
                export_key=repr(("dspark_dp2", kind, R, dataclasses.astuple(c))),
            )
        elif kind == "ring":
            op = register_op(
                "pallas::k3_dspark_dp2_ring",
                self.mesh,
                lambda a: (self.dp2.ring_to_dp2(a),),
                (P(AXIS),),
                (P(AXIS),),
                donate_argnums=(0,),
                export_key=repr(("dspark_dp2_ring", dataclasses.astuple(c))),
            )
        else:
            commit = null_period is not None
            project = carry_bank is not None
            if project != self.decides_verify(R, rows_per):
                raise ValueError("the carried rows' bank at decides_verify shapes only")
            fused = self.dp2.make_fused_draft_dp2(
                c,
                self.mesh,
                rows_per,
                requests=R,
                commit_states=commit,
                null_period=null_period,
                verify_rows=(
                    tuple(int(row) for row in dp_group_rows(R * rows_per, 2))
                    if project
                    else None
                ),
            )
            settings, shape = kernel_config.active(), (R, rows_per)
            chain = self.chains_enter(R, rows_per)
            take = runner_rows > 0
            if take != self.takes_rows(R, rows_per):
                raise ValueError("the runner rows' index at takes_rows shapes only")
            batched_fn = _batched_fn(
                self.dspark,
                fused,
                control,
                self.names,
                R,
                rows_per,
                commit_states=commit,
                control_update=(
                    self.dp2.make_control_update(
                        control,
                        self.mesh,
                        R,
                        rows_per,
                        chain_enter=chain,
                        runner_rows=runner_rows,
                        carry_bank=carry_bank or 0,
                    )
                    if shape in settings.draft_control_kernel_shapes
                    else None
                ),
                pad_logits=shape not in settings.draft_row_logits_shapes,
                chain_enter=chain,
                row_take=take,
                carry_bank=carry_bank,
            )
            count = len(self.names)
            parts = ShardedProgram(
                f"pallas::k3_dspark_dp2_draft_r{R}x{rows_per}"
                + ("_states" if commit else "")
                + ("_enter" if chain else "")
                + ("_rows" if take else ""),
                batched_fn,
                (P(AXIS),) * count
                + (P(AXIS), P(), P())
                + (P(), P(AXIS), P(), P(), P())
                + (P(AXIS),) * (3 * commit + project)
                + (P(),) * chain
                + (P(),) * take,
                (P(), P(AXIS), P(), P(), P())
                + (P(AXIS),) * (commit + project)
                + (P(),) * (2 * chain),
                (count, count + 8) if commit else (count,),
                repr(
                    (
                        "dspark_dp2_draft",
                        control.key(),
                        R,
                        rows_per,
                        self.names,
                        self.max_position,
                        dataclasses.astuple(c),
                    )
                    + ((("states", null_period),) if commit else ())
                    + (("enter",) if chain else ())
                    + ((("rows", runner_rows),) if take else ())
                    + ((("carry", carry_bank),) if project else ())
                ),
            )
            self._ops[key + ("program",)] = parts
            op = register_global_op(
                parts.name,
                self.mesh,
                batched_fn,
                parts.in_specs,
                parts.out_specs,
                donate_argnums=parts.donated,
                export_key=parts.export_key,
            )
        self._ops[key] = op
        return op

    def _step_dp2(
        self,
        states,
        aux,
        logits,
        ids,
        control_state,
        decisions,
        control,
        rows_per,
        sampled,
        accepted=None,
        modes=None,
        row_index=None,
    ):
        """:meth:`step_batched` under attention DP2: group ``g``'s requests are
        rows ``g R / 2 ..`` (the decoder's placement); one DP2 kernel call drafts
        both groups."""
        key, operands, finish = self._dp2_call(
            states,
            ids,
            control_state,
            control,
            rows_per,
            sampled,
            accepted,
            modes,
            row_index,
        )
        count = len(self.names)
        return finish(
            self._dp2_op("draft", *key)(
                *_dp2_draft_operands(count, aux, logits, decisions, operands)
            )
        )

    def following_dp2(
        self,
        states,
        ids,
        control_state,
        control,
        rows_per,
        modes=None,
        row_index=None,
    ) -> FollowingCall:
        """:meth:`_step_dp2` (greedy, no accepted states: after a chained verify)
        as the call the verify's op runs after it (``DecodeOps.verify_batched``'s
        ``then``); its ``finish`` returns what :meth:`step_batched` does."""
        return self._following(
            *self._dp2_call(
                states,
                ids,
                control_state,
                control,
                rows_per,
                False,
                None,
                modes,
                row_index,
            )
        )

    def _following(self, key, operands, finish) -> FollowingCall:
        """The DP2 draft call of :meth:`_dp2_op` arguments ``key`` on
        ``operands`` (:meth:`_dp2_call`'s) as a ``FollowingCall``."""
        program = self._dp2_op("draft", *key, program=True)
        count = len(self.names)
        placed = {count + i for i in _DP2_DRAFT_FROM_VERIFY}

        def fn(aux, logits, decisions, *operands):
            return program.body(
                *_dp2_draft_operands(count, aux, logits, decisions, operands)
            )

        return FollowingCall(
            program.export_key,
            program.name.split("::")[1],
            fn,
            operands,
            tuple(s for i, s in enumerate(program.in_specs) if i not in placed),
            program.out_specs,
            tuple(d - sum(p < d for p in placed) for d in program.donated),
            finish,
        )

    def _dp2_call(
        self,
        states,
        ids,
        control_state,
        control,
        rows_per,
        sampled,
        accepted,
        modes,
        row_index,
    ):
        """:meth:`_step_dp2`'s draft op: its :meth:`_dp2_op` arguments after
        the kind, its operands other than the verify's aux rows, logits and
        decisions (:func:`_dp2_draft_operands` places them), and the function
        of its outputs that returns the states, tokens and control state."""
        self._next_operand = None
        if sampled:
            raise NotImplementedError(
                "the attention DP2 DSpark draft is greedy only (block verification "
                "needs draft_attention_dp=1)"
            )
        R = len(states)
        share = R // 2
        ready = []
        for j, state in enumerate(states):
            group = j // share
            if state.layout == "tp32":  # the prefill's ring: once, into the DP2 layout
                (cache,) = self._dp2_op("ring", 1)(state.cache)
                state = DraftState(cache, state.positions, state.vector, layout=group)
            elif state.layout not in (None, group):
                raise RuntimeError(
                    f"a draft ring of DP group {state.layout} in group {group}'s rows"
                )
            ready.append(state)
        keep_stacked = (R, rows_per) in kernel_config.active().draft_stacked_ring_shapes
        rings = self._aligned_rings(ready, rows_per)
        if rings is not None:
            # Row j holds the last call's request j: its outputs as they are.
            caches, positions, vectors = rings.caches, rings.positions, rings.vectors
            rings.caches = rings.positions = None  # donated to this call
            # (Not the vectors: the call does not donate them, and a stale state's
            # vector still splits from them.)
        else:
            ready = [self._own_ring(s) for s in ready]
            (caches,) = self._dp2_op("stack_cache", R)(*(s.cache for s in ready))
            (positions,) = self._dp2_op("stack_positions", R)(
                *(s.positions for s in ready)
            )
            vectors = None
        if vectors is None:
            (vectors,) = self._dp2_op("stack_vector", R)(*(s.vector for s in ready))
        commit = ()
        null_period = carry_bank = None
        if isinstance(accepted, PendingCarry):  # the draft decides the verify's rows
            carry_bank = accepted.bank
        elif accepted is not None:
            commit = (accepted.bank, accepted.states, accepted.rows)
            null_period = accepted.bank.shape[1] // 2
        chain = self.chains_enter(R, rows_per)
        if chain and modes is None:
            raise ValueError("the chained draft op takes the verify's modes")
        take = self.takes_rows(R, rows_per)
        if take and row_index is None:
            raise ValueError("the draft op takes the runner rows' index")
        key = (
            R,
            control,
            rows_per,
            null_period,
            row_index.shape[0] if take else 0,
            carry_bank,
        )
        operands = (
            *(self.weights[n] for n in self.names),
            caches,
            positions,
            vectors,
            ids,
            control_state,
            *commit,
            *((self.verify_lm_head,) if carry_bank is not None else ()),
            *((modes,) if chain else ()),
            *((row_index,) if take else ()),
        )

        def finish(outputs):
            return self._dp2_outputs(outputs, R, accepted, chain, keep_stacked, modes)

        return key, operands, finish

    def _dp2_outputs(self, outputs, R, accepted, chain, keep_stacked, modes):
        """:meth:`_dp2_call`'s ``finish``."""
        share = R // 2
        vectors, caches, positions, emitted, control_state, *bank = outputs
        if chain:
            *bank, next_ids, next_packet = bank
        if accepted is not None:
            accepted.adopt(*bank)
        if keep_stacked:
            rings = StackedRings(
                caches, positions, vectors, self._dp2_op("unstack_vector", R)
            )
            if chain:
                self._next_operand = (
                    control_state,
                    vectors,
                    modes,
                    next_ids,
                    next_packet,
                )
            new = [
                DraftState(None, None, None, layout=j // share, stacked=rings, index=j)
                for j in range(R)
            ]
            return new, emitted, control_state
        caches = self._dp2_op("unstack_cache", R)(caches)
        positions = self._dp2_op("unstack_positions", R)(positions)
        vectors = self._dp2_op("unstack_vector", R)(vectors)
        new = [
            _settled(DraftState(caches[j], positions[j], vectors[j], layout=j // share))
            for j in range(R)
        ]
        return new, emitted, control_state

    def _aligned_rings(self, states, rows_per: int) -> StackedRings | None:
        """The last DP2 draft call's stacked outputs when ``states`` are its
        requests in its rows at ``draft_stacked_ring_shapes``: the next call
        takes them as they are."""
        R = len(states)
        rings = states[0].stacked
        if (
            (R, rows_per) in kernel_config.active().draft_stacked_ring_shapes
            and rings is not None
            and rings.caches is not None
            and rings.caches.shape[1] == R
            and all(s.stacked is rings and s.index == j for j, s in enumerate(states))
        ):
            return rings
        return None

    def batch_vectors(self, states, rows_per: int) -> torch.Tensor | None:
        """``states``' vectors as one ``[1, R, 128]`` operand when they are the
        last DP2 draft call's in its rows (``_aligned_rings``), else None."""
        if self.dp2 is None:
            return None
        rings = self._aligned_rings(states, rows_per)
        return rings.vectors if rings is not None else None

    def _own_ring(self, state: DraftState) -> DraftState:
        """``state`` with its own ring and positions tensors: a stacked state's
        draft call outputs are split per request once, for all their states."""
        rings = state.stacked
        if rings is None:
            return state
        if rings.split is None:
            if rings.caches is None or rings.positions is None:
                raise RuntimeError(
                    "a DP2 draft state whose stacked ring a later draft call took"
                )
            R = rings.caches.shape[1]
            rings.split = list(
                zip(
                    self._dp2_op("unstack_cache", R)(rings.caches),
                    self._dp2_op("unstack_positions", R)(rings.positions),
                    strict=True,
                )
            )
            rings.caches = rings.positions = None  # donated to the split
        entry = rings.split[state.index]
        if entry is None:
            raise RuntimeError("a DP2 draft state whose ring another state took")
        rings.split[state.index] = None  # held by its state alone from here
        cache, positions = entry
        return _settled(DraftState(cache, positions, state.vector, layout=state.layout))

    def step_single(
        self,
        state: DraftState,
        aux: torch.Tensor,
        logits: torch.Tensor,
        ids: torch.Tensor,
        control_state: torch.Tensor,
        decisions: torch.Tensor,
        control: Any,
        sampled: bool = False,
    ):
        """Draft after the verify whose packed operand was ``ids``.
        ``decisions`` [1, 2] contains its accepted count and bonus token.
        Returns ``(state, tokens [1, 8] -- the accepted
        drafts then the bonus, -1 padded -- the next verify's packed operand,
        the control state)``, the control recording the slot's next token,
        position and state row (the accepted count)."""
        state = self._own_ring(state)
        op = self._build_single(control, sampled)
        outputs = call_with_effort(
            op,
            *(self.weights[n] for n in self.names),
            state.cache,
            state.positions,
            aux,
            logits,
            state.vector,
            ids,
            control_state,
            decisions,
            *((self.draft_bank(control),) if sampled else ()),
        )
        vector, cache, positions, emitted, following, control_state, *bank = outputs
        if sampled:
            self._keep_bank(bank[0])
        state = _settled(DraftState(cache, positions, vector))
        return state, emitted, following, control_state
