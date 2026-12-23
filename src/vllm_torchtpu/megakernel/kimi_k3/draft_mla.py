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
"""MLA DSpark speculative decoding for the K3 decode megakernel
(``Inferact/Kimi-K3-DSpark``, ``kernels.dspark_mla``).

:class:`MlaDsparkDraft` has :class:`draft.DsparkDraft`'s interface: after a
verify, :meth:`step_single` / :meth:`step_batched` run the fused draft kernel
(``kernels.dspark_mla_kernel``) and commit the verify rows' context latents
to the draft's five pools, then advance the control. The pools are shaped
like the target's MLA pools and read through the target's block tables
(decode context parallel pages), so a request's draft context lives beside
its target pages; a request without them (no prefill-written context) drafts
from what it has, which is only slower (the emitted tokens are the
target's). The draft's per-request state is its last output vector.

A fused call drafts at most 64 rows (under attention DP2, 32 rows of 8-row
verify sequences); a wider verify drafts in parts (:meth:`MlaDsparkDraft.parts`).
Under attention DP2 a request's pages are on its DP group's ranks, which attend
its rows with their two held TP32 shards' heads (``dspark_mla.held_shards``) and
alone commit its latents; each part takes as many requests of each group.

The kernel-layout shards (``kernels.dspark_mla.save_kernel_shards``) are in
the pre-shard directory, ``dspark-<the draft revision's first 8 characters>``;
the target's LM head and embedding are the decoder's own.
"""

from __future__ import annotations

import dataclasses
import functools
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel.bridge import (
    hbm,
    kernel_mesh,
    materialize,
    register_op,
    upload,
)
from vllm_torchtpu.megakernel.kimi_k3 import config as kernel_config
from vllm_torchtpu.megakernel.kimi_k3.program import TP_SIZE, kernel_modules


def _effort_options() -> dict[str, str]:
    from vllm_torchtpu.megakernel.kimi_k3.decode_ops import decode_effort_options

    return decode_effort_options()


def _call_with_effort(op: Any, *args: Any, **kwargs: Any) -> Any:
    from vllm_torchtpu.megakernel.kimi_k3.decode_ops import call_with_effort

    return call_with_effort(op, *args, **kwargs)


logger = init_logger(__name__)

AXIS = "tp"
TARGET_WEIGHTS = {"lm_head": "lm_head", "embed": "embedding"}
MAX_ROWS = 64
# Under attention DP2 a fused call of 8-row sequences drafts at most 32 rows: 64 rows of
# them (B8 x 8) need more VMEM than the draft kernel has.
MAX_DP_ROWS_OF_EIGHT = 32


@dataclasses.dataclass
class MlaDraftState:
    """One speculating sequence's draft state: its last output vector
    ``[1, 128]`` int32 (replicated; ``kernels.dspark.OUT_*``)."""

    vector: torch.Tensor


def _packed_vectors(requests: int) -> bool:
    """Whether a batched draft op takes and returns its requests' vectors as one
    ``[R, 128]`` tensor: above 16 requests (one each would exceed torch's
    64-argument op schemas)."""
    return requests > 16


def _settled(state: MlaDraftState) -> MlaDraftState:
    from torch_tpu._internal.sync import synchronize

    synchronize([state.vector], wait=False)
    return state


def _draft_noise(control: Any, plan: Any) -> Any:
    """The sampled draft's noise operand: FP32 temperature bits, then seeds."""
    import jax
    import jax.numpy as jnp

    temperature, _, _, seed = control.sampling(plan)
    temperature = jnp.where(temperature > 0, temperature, 0.0).astype(jnp.float32)
    return jnp.concatenate((jax.lax.bitcast_convert_type(temperature, jnp.int32), seed))


def _bank_scores(bank: Any, scores: Any, slots: Any, rows: int) -> Any:
    """``bank`` with each request's draft scores at its control slot.

    One select over the bank: a scatter lowers to a loop over the requests.
    """
    import jax.numpy as jnp

    requests, drafts = slots.shape[0], bank.shape[2]
    scores = scores.reshape(requests, rows, scores.shape[-1])[:, : rows - 1]
    scores = jnp.pad(scores, ((0, 0), (0, drafts - rows + 1), (0, 0)))
    writer = jnp.max(
        jnp.where(
            jnp.arange(bank.shape[1])[:, None] == slots[None, :],
            jnp.arange(requests)[None, :],
            -1,
        ),
        axis=1,
    )
    written = (writer[:, None] >= 0) & (jnp.arange(drafts)[None, :] < rows - 1)
    return jnp.where(
        written[None, :, :, None], scores[jnp.maximum(writer, 0)][None], bank
    )


def _batched_fn(
    dspark: Any,
    fused: Any,
    commit: Any,
    control: Any,
    names: tuple[str, ...],
    layers: int,
    index: tuple[int, ...],
    verified: int,
    rows_per: int,
    sampled: bool = False,
) -> Any:
    """The batched draft op's global-view function for the requests
    ``index`` of a verify of ``verified`` requests (``MlaDsparkDraft.parts``):
    their rows of the verify's operands, one ``fused`` call, ``commit`` of
    their context latents, then their control entries. Module-level so tests
    can drive it with stubs. ``sampled``: Gumbel-max drafts."""
    width, pages = dspark.ROWS, control.pages
    count = len(names)
    R, k = len(index), rows_per
    total = R * k
    whole = index == tuple(range(verified))
    picked = np.asarray(index, np.int32)
    rows = (picked[:, None] * k + np.arange(k, dtype=np.int32)[None, :]).reshape(-1)
    packed = _packed_vectors(
        R
    )  # one [R, 128] operand and result (op schemas hold at most 64 arguments)
    nv = 1 if packed else R

    def fn(*args):
        import jax.numpy as jnp

        weights = {name: args[i][0] for i, name in enumerate(names)}
        pools = args[count : count + layers]
        previous = jnp.concatenate(
            args[count + layers : count + layers + nv], axis=0
        )  # [R, 128]
        aux, logits, ids, state, decisions = args[count + layers + nv :][:5]
        n = verified * k  # the verify's rows
        tokens, positions = ids[:n], ids[n : 2 * n]
        indices = ids[3 * n : 4 * n]
        tables = ids[4 * n :].reshape(verified, pages)
        plan_all, _ = control.fields(state, verified)
        plan = plan_all
        if not whole:
            tokens, positions, indices = (x[rows] for x in (tokens, positions, indices))
            aux, logits = aux[:, rows], logits[:, rows]
            tables = tables[picked]
            plan, decisions = plan[picked], decisions[picked]
        bases = positions.reshape(R, k)[:, 0]
        vectors, latents, *scores = fused(
            weights,
            pools,
            aux,
            logits[0].reshape(R, k, logits.shape[-1]),
            previous,
            bases,
            decisions[:, 0],
            decisions[:, 1],
            tables,
            **({"noise": _draft_noise(control, plan)} if sampled else {}),
        )
        row_positions = (
            bases[:, None] + jnp.arange(k, dtype=jnp.int32)[None, :]
        ).reshape(total)
        pools = commit(pools, latents, jnp.repeat(tables, k, axis=0), row_positions)
        accepted_all, bonus_all = (
            vectors[:, dspark.OUT_COUNT],
            vectors[:, dspark.OUT_BONUS],
        )
        tokens_r, indices_r = tokens.reshape(R, k), indices.reshape(R, k)
        row = jnp.arange(width, dtype=jnp.int32)[None, :]
        emitted = jnp.where(
            row < accepted_all[:, None],
            tokens_r[:, jnp.minimum(jnp.arange(width) + 1, k - 1)],
            jnp.where(row == accepted_all[:, None], bonus_all[:, None], -1),
        ).astype(jnp.int32)
        slots = plan[:, control.SLOT]
        bank = (_bank_scores(args[-1], scores[0], slots, k),) if sampled else ()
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
        if not whole:
            plan = plan_all.at[picked].set(plan)
        state = jnp.concatenate(
            (
                banks.reshape(-1),
                plan.reshape(-1),
                state[control.plan_start + verified * control.FIELDS :],
            )
        )
        return (
            *((vectors,) if packed else (vectors[j : j + 1] for j in range(R))),
            *pools,
            emitted,
            state,
            *bank,
        )

    return fn


class MlaDsparkDraft:
    """The fused MLA DSpark draft: weights, pools and the step ops."""

    imports_ring = False  # the context is in the draft pools, not a KDA-row ring

    def takes_states(self, requests: int, rows_per: int) -> bool:
        """The verify commits its KDA states itself (``DsparkDraft.takes_states``)."""
        return False

    def takes_rows(self, requests: int, rows_per: int) -> bool:
        """Tokens in the draft's rows (``DsparkDraft.takes_rows``)."""
        return False

    def decides_verify(self, requests: int, rows_per: int) -> bool:
        """The verify projects its rows and decides (``DsparkDraft.decides_verify``)."""
        return False

    aux_reads = None  # every aux row (DsparkDraft.aux_reads)

    def follows_verify(self, requests: int, rows_per: int) -> bool:
        """Its own op after the verify's (``DsparkDraft.follows_verify``)."""
        return False

    def compilation_following(self, control, spec_shapes, runner_rows=0) -> dict:
        """None in a verify's op (``DsparkDraft.compilation_following``)."""
        return {}

    def chained_operand(self, control_state, vectors, modes) -> None:
        """No next verify operand (``DsparkDraft.chained_operand``)."""
        return None

    def __init__(
        self,
        max_position: int,
        checkpoint: str,
        presharded: Path,
        synthetic_rates: tuple[float, ...] | None = None,
        synthetic_rates_by_width: dict[int, tuple[float, ...]] | None = None,
        block_verification: bool = False,
    ):
        (self.dspark, self.mla, self.kernel, self.paged) = kernel_modules(
            "dspark", "dspark_mla", "dspark_mla_kernel", "paged"
        )
        self.synthetic_rates = synthetic_rates
        self.synthetic_rates_by_width = synthetic_rates_by_width
        self.block_verification = block_verification
        self.bank: torch.Tensor | None = None
        self.config = self.mla.MlaDraftConfig.from_checkpoint(Path(checkpoint))
        self.mesh, self.rank = kernel_mesh(AXIS, TP_SIZE)
        self.attention_dp = kernel_config.active().attention_dp
        if self.attention_dp not in (1, 2):
            raise ValueError("the MLA DSpark draft runs on TP32 or under attention DP2")
        self.max_position = int(max_position)
        self.names = tuple(self.kernel.WEIGHT_NAMES)
        self.weights: dict[str, torch.Tensor] = {}
        self.pools: list[torch.Tensor] = []
        self.owner_table: tuple[int, ...] | None = None
        self._presharded = (
            Path(presharded) / f"dspark-{Path(checkpoint).resolve().name[:8]}"
        )
        self._ops: dict[Any, Any] = {}
        self._aux_layers = tuple(int(layer) for layer in self.config.aux_layers)
        if self.rank == 0:
            logger.info(
                "K3 DSpark (MLA): aux layers %s, block %d, softmax scale %.5f",
                self._aux_layers,
                self.config.block,
                self.config.softmax_scale,
            )

    @property
    def aux_layers(self) -> tuple[int, ...]:
        return self._aux_layers

    def _synthetic_rates(self, drafts: int) -> tuple[float, ...] | None:
        if self.synthetic_rates_by_width is not None:
            return self.synthetic_rates_by_width[drafts]
        return self.synthetic_rates

    # ------------------------------------------------------------ weights and pools
    def load_weights(self) -> float:
        """This rank's kernel shards and the RoPE table (to ``max_position``)."""
        started = time.perf_counter()
        shards = dict(self.mla.load_rank_shards(self._presharded, self.rank))
        if self.attention_dp > 1:
            shards.update(
                self.mla.held_shards(
                    self._presharded, self.rank, self.attention_dp, shards
                )
            )
        # The kernel computes one 128-lane tile of the fused q_a | kv_a
        # projection per rank and gathers the rest.
        shards["qkv_tile"], shards["context_tile"] = self.mla.qkv_tiles(
            shards.pop("qkv_a"), self.rank
        )
        for name, value in shards.items():
            self.weights[name] = upload(np.ascontiguousarray(value))
        self.weights["rope"] = upload(
            self.mla.rope_table(self.config, self.max_position + 96)
        )
        materialize(self.weights["rope"])
        wall = time.perf_counter() - started
        if self.rank == 0:
            gib = (
                sum(t.numel() * t.element_size() for t in self.weights.values()) / 2**30
            )
            logger.info(
                "K3 DSpark (MLA): draft weights resident (%.2f GiB per rank, "
                "RoPE to %d) in %.1f s; HBM %s",
                gib,
                self.max_position,
                wall,
                hbm(self.rank),
            )
        return wall

    def attach_target(self, target_weights: dict[str, torch.Tensor]) -> None:
        """The target's LM head and embedding (the decoder's), and the mask
        token's embedding row from it."""
        for name, target in TARGET_WEIGHTS.items():
            self.weights[name] = target_weights[target]
        mask, vocab = self.config.mask_token, self.config.vocab // TP_SIZE

        def body(embedding):
            import jax
            import jax.numpy as jnp

            rank = jax.lax.axis_index(AXIS)
            local = mask - rank * vocab
            row = embedding[0][jnp.clip(local, 0, vocab - 1)].astype(jnp.float32)
            row = jnp.where((local >= 0) & (local < vocab), row, 0.0)
            return (jax.lax.psum(row, AXIS).astype(jnp.bfloat16)[None, None],)

        op = register_op(
            "pallas::k3_dspark_mla_mask_embed",
            self.mesh,
            body,
            (P(AXIS),),
            (P(AXIS),),
            export_key=repr(("dspark_mla_mask_embed", mask, vocab)),
        )
        (self.weights["mask_embed"],) = op(self.weights["embed"])

    def bind_pools(self, template: torch.Tensor, owner_table, pools=()) -> None:
        """The draft layers' pools: vLLM's (``pools``: the draft layers' KV
        caches, in the target's MLA group, so the connector transfers them),
        else five allocated like the target's MLA pool ``template`` (synthetic
        fixtures). Read through the target's block tables and page owners."""
        self.owner_table = (
            None if owner_table is None else tuple(int(i) for i in owner_table)
        )
        if pools:
            if len(pools) != self.config.layers or any(
                p.shape != template.shape or p.dtype != template.dtype for p in pools
            ):
                raise RuntimeError(
                    f"K3 DSpark (MLA): expected {self.config.layers} draft pools "
                    f"like {tuple(template.shape)} {template.dtype}"
                )
            self.pools = list(pools)
        elif not (self.pools and self.pools[0].shape == template.shape):
            self.pools = [torch.zeros_like(template) for _ in range(self.config.layers)]
        if self.rank == 0:
            logger.info(
                "K3 DSpark (MLA): %d draft pools %s %s; HBM %s",
                len(self.pools),
                tuple(template.shape),
                template.dtype,
                hbm(self.rank),
            )

    # ------------------------------------------------------------ state
    def new_state(self, anchor: int | torch.Tensor) -> MlaDraftState:
        """A state whose next verify is ``anchor`` with placeholder drafts."""
        if not isinstance(anchor, torch.Tensor):
            anchor = torch.tensor([int(anchor)], dtype=torch.int32).to("tpu")
        vector = self._new_vector_op()(anchor.reshape(1).to(torch.int32))[0]
        return _settled(MlaDraftState(vector))

    def _new_vector_op(self) -> Any:
        """Op: ``anchor [1] -> vector [1, 128]``, replicated like the draft
        ops' output vectors. With host-side writes instead, a joining request
        made the batched ops compile new programs."""
        key = ("new_vector",)
        if key not in self._ops:
            dspark = self.dspark

            def body(anchor):
                import jax.numpy as jnp

                vector = jnp.full((1, 128), -1, dtype=jnp.int32)
                vector = vector.at[0, : dspark.ROWS - 1].set(anchor[0])
                vector = vector.at[0, dspark.OUT_BONUS].set(anchor[0])
                return (vector,)

            self._ops[key] = register_op(
                "pallas::k3_dspark_mla_new_vector",
                self.mesh,
                body,
                (P(),),
                (P(),),
                export_key=repr(
                    ("dspark_mla_new_vector", dspark.ROWS, dspark.OUT_BONUS)
                ),
            )
        return self._ops[key]

    def from_ring(
        self, *args
    ) -> MlaDraftState:  # pragma: no cover - the MLA draft has no ring
        raise RuntimeError(
            "the MLA DSpark draft keeps its context in pools, not a ring"
        )

    # ------------------------------------------------------------ ops
    def _operands(self) -> tuple[torch.Tensor, ...]:
        return tuple(self.weights[n] for n in self.names)

    def _commit(self, pools, latents, tables, positions, *, requests):
        """Commit ``latents`` ``[layers, T, 640]`` (T rows at ``positions``,
        ``tables`` ``[T, pages]``) to the draft pools on their owners. Under
        attention DP the rows are group-major and each group commits only its
        own: its ranks' pool rows hold other requests' pages for the other
        groups' block ids. ``requests``: the call's; the commit passes over a tile take
        one request's consecutive tokens."""
        dp = self.attention_dp
        if dp > 1:
            import jax

            group = jax.lax.axis_index(AXIS) // (TP_SIZE // dp)
            size = positions.shape[0] // dp
            latents = jax.lax.dynamic_slice_in_dim(latents, group * size, size, 1)
            tables = jax.lax.dynamic_slice_in_dim(tables, group * size, size)
            positions = jax.lax.dynamic_slice_in_dim(positions, group * size, size)
        rows = latents.transpose(1, 0, 2)
        from vllm_torchtpu.megakernel.kimi_k3 import decode_ops as _decode_ops

        return self.paged.commit_latent_rows(
            pools,
            rows,
            tables,
            positions,
            tuple(range(self.config.layers)),
            tile_passes=(
                dp == 1
                and _decode_ops._INDEXER_MODEL
                and requests == 1
                and rows.shape[0] == 8
            ),
            owner_table=self.owner_table,
        )

    def _build_single(self, control: Any, sampled: bool = False) -> Any:
        key = ("single", control.key()) + (("sampled",) if sampled else ())
        if key in self._ops:
            return self._ops[key]
        dspark, rows, names = self.dspark, self.dspark.ROWS, self.names
        count, layers, pages = len(names), self.config.layers, control.pages
        fused = self.kernel.fused_draft_local(
            self.config,
            requests=1,
            pages=pages,
            owner_table=self.owner_table,
            sampled=sampled,
        )

        def body(*args):
            import jax
            import jax.numpy as jnp

            weights = {name: args[i][0] for i, name in enumerate(names)}
            pools = args[count : count + layers]
            aux, logits, previous, ids, state, decisions = args[count + layers :][:6]
            tokens, base, slot = ids[:rows], ids[rows], ids[2 * rows]
            plan_slots = (
                control.fields(state, 1)[0][:, control.SLOT] if sampled else None
            )
            table = ids[3 * rows + 1 : 3 * rows + 1 + pages]
            noise = (
                {"noise": _draft_noise(control, control.fields(state, 1)[0])}
                if sampled
                else {}
            )
            if self.config.causal:
                vector, latents, emitted, following_ids, state, *scores = fused(
                    weights,
                    pools,
                    aux,
                    logits,
                    previous,
                    ids=ids,
                    decisions=decisions,
                    ids_offsets=(rows, 3 * rows + 1),
                    state=state,
                    epilogue=(control.slots, control.plan_start + control.RESET),
                    **noise,
                )
                positions = base + jnp.arange(rows, dtype=jnp.int32)
                pools = self._commit(
                    pools,
                    latents,
                    jnp.broadcast_to(table[None], (rows, pages)),
                    positions,
                    requests=1,
                )
                plan, _ = control.fields(state, 1)
                head = jnp.concatenate((following_ids, plan.reshape(-1)))
                if sampled:
                    bits = jax.lax.bitcast_convert_type(
                        scores[0][: rows - 1], jnp.int32
                    )
                    head = jnp.concatenate((bits.reshape(-1), head))
                packets = tuple(
                    jnp.concatenate((head, jnp.full((1,), mode, jnp.int32)))
                    for mode in (0, 1)
                )
                if sampled:
                    packets = tuple(packet[None] for packet in packets)
                bank = (
                    (_bank_scores(args[-1], scores[0], plan_slots, rows),)
                    if sampled
                    else ()
                )
                return (
                    vector,
                    *pools,
                    emitted,
                    following_ids,
                    state,
                    *packets,
                    *bank,
                )
            vector, latents, *scores = fused(
                weights,
                pools,
                aux,
                logits,
                previous,
                base[None],
                decisions[:, 0],
                decisions[:, 1],
                table[None],
                **noise,
            )
            positions = base + jnp.arange(rows, dtype=jnp.int32)
            pools = self._commit(
                pools,
                latents,
                jnp.broadcast_to(table[None], (rows, pages)),
                positions,
                requests=1,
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
            bank = (
                (_bank_scores(args[-1], scores[0], plan_slots, rows),)
                if sampled
                else ()
            )
            return (vector, *pools, emitted[None], following_ids, state, *bank)

        in_specs = (
            (P(AXIS),) * (count + layers)
            + (P(), P(AXIS), P(), P(), P(), P())
            + (P(AXIS),) * sampled
        )
        out_specs = (
            (P(),)
            + (P(AXIS),) * layers
            + (P(), P(), P())
            + ((P(AXIS) if sampled else P()),) * (2 * self.config.causal)
            + (P(AXIS),) * sampled
        )
        self._ops[key] = register_op(
            f"pallas::k3_dspark_mla_draft_single{'_sampled' if sampled else ''}",
            self.mesh,
            body,
            in_specs,
            out_specs,
            donate_argnums=tuple(range(count, count + layers))
            + (count + layers + 6,) * sampled,
            export_key=repr(
                (
                    "dspark_mla_single",
                    control.key(),
                    names,
                    self.max_position,
                    dataclasses.astuple(self.config),
                    self.owner_table,
                )
                + (("verify_packets",) if self.config.causal else ())
                + (("sampled",) if sampled else ())
            ),
        )
        return self._ops[key]

    @staticmethod
    def parts(requests: int, dp: int = 1, rows_per: int = 8) -> list[tuple[int, ...]]:
        """The verify's requests each fused call drafts: at most
        ``MAX_ROWS // rows_per`` (``MAX_DP_ROWS_OF_EIGHT // rows_per`` for 8-row
        sequences under attention DP), the last part the rest; under attention DP
        (``dp``) as many of each group's (group ``g``'s are the verify's ``g``-th
        share), group-major as the kernel attends them."""
        share = requests // dp
        max_rows = MAX_DP_ROWS_OF_EIGHT if dp > 1 and rows_per == 8 else MAX_ROWS
        per = min(requests, max_rows // rows_per) // dp
        return [
            tuple(
                g * share + first + i
                for g in range(dp)
                for i in range(min(per, share - first))
            )
            for first in range(0, share, per)
        ]

    def _build_batched(
        self,
        control: Any,
        index: tuple[int, ...],
        verified: int,
        rows_per: int,
        sampled: bool = False,
    ) -> Any:
        """The draft after a batched verify of ``verified`` requests for its
        requests ``index`` (``parts``)."""
        key = ("batched", control.key(), index, verified, rows_per)
        key += ("sampled",) if sampled else ()
        if key in self._ops:
            return self._ops[key]
        names = self.names
        count, layers = len(names), self.config.layers
        dp = self.attention_dp
        R, k = len(index), rows_per
        whole = index == tuple(range(verified))
        fused = self.kernel.fused_draft_local(
            self.config,
            requests=R,
            pages=control.pages,
            block=min(self.config.block, k - 1),
            rows=k,
            owner_table=self.owner_table,
            attention_dp=dp,
            sampled=sampled,
        )
        body = _batched_fn(
            self.dspark,
            fused,
            functools.partial(self._commit, requests=R),
            control,
            names,
            layers,
            index,
            verified,
            k,
            sampled,
        )
        nv = 1 if _packed_vectors(R) else R
        in_specs = (
            (P(AXIS),) * (count + layers)
            + (P(),) * nv
            + (P(), P(AXIS), P(), P(), P())
            + (P(AXIS),) * sampled
        )
        out_specs = (
            (P(),) * nv + (P(AXIS),) * layers + (P(), P()) + (P(AXIS),) * sampled
        )
        part = "" if whole else f"_part{index[0]}of{verified}"
        part += "_sampled" if sampled else ""
        self._ops[key] = register_op(
            f"pallas::k3_dspark_mla_draft_r{R}x{k}{part}",
            self.mesh,
            body,
            in_specs,
            out_specs,
            donate_argnums=tuple(range(count, count + layers))
            + (count + layers + nv + 5,) * sampled,
            export_key=repr(
                (
                    "dspark_mla_batched",
                    control.key(),
                    index,
                    verified,
                    k,
                    dp,
                    names,
                    self.max_position,
                    dataclasses.astuple(self.config),
                    self.owner_table,
                )
                + (("sampled",) if sampled else ())
            ),
        )
        return self._ops[key]

    def _adopt(self, pools) -> None:
        for old, fresh in zip(self.pools, pools, strict=True):
            if fresh is not old:
                old.set_(fresh)

    def draft_bank(self, control: Any) -> torch.Tensor:
        """The sampled drafts' scores per control slot, for block verification."""
        shape = (1, control.slots, self.dspark.ROWS - 1, self.config.vocab // TP_SIZE)
        if self.bank is None or tuple(self.bank.shape) != shape:
            self.bank = torch.zeros(shape, dtype=torch.float32).to("tpu")
        return self.bank

    def step_single(
        self, state, aux, logits, ids, control_state, decisions, control, sampled=False
    ):
        op = self._build_single(control, sampled)
        out = _call_with_effort(
            op,
            *self._operands(),
            *self.pools,
            aux,
            logits,
            state.vector,
            ids,
            control_state,
            decisions,
            *((self.draft_bank(control),) if sampled else ()),
        )
        layers = self.config.layers
        vector, pools = out[0], out[1 : 1 + layers]
        emitted, following, control_state, *packets = out[1 + layers :]
        if sampled:
            *packets, bank = packets
            if bank is not self.bank:
                self.bank.set_(bank)
        self._adopt(pools)
        return (
            _settled(MlaDraftState(vector)),
            emitted,
            following,
            control_state,
            *packets,
        )

    def batch_vectors(self, states, rows_per: int) -> None:
        """As ``DsparkDraft.batch_vectors``: the MLA draft keeps no stacked vectors."""
        return None

    def step_batched(
        self,
        states,
        aux,
        logits,
        ids,
        control_state,
        decisions,
        control,
        rows_per,
        sampled=False,
        accepted=None,
        modes=None,
        row_index=None,
    ):
        if accepted is not None:
            raise ValueError("the MLA draft does not commit a verify's KDA states")
        verified, layers = len(states), self.config.layers
        new: list[Any] = [None] * verified
        emitted, order = [], []
        for index in self.parts(verified, self.attention_dp, rows_per):
            R = len(index)
            nv = 1 if _packed_vectors(R) else R
            op = self._build_batched(control, index, verified, rows_per, sampled)
            given = [states[j].vector for j in index]
            out = _call_with_effort(
                op,
                *self._operands(),
                *self.pools,
                *((torch.cat(given),) if nv == 1 and R > 1 else given),
                aux,
                logits,
                ids,
                control_state,
                decisions,
                *((self.draft_bank(control),) if sampled else ()),
            )
            vectors, pools = out[:nv], out[nv : nv + layers]
            if nv != R:
                vectors = [vectors[0][j : j + 1] for j in range(R)]
            part_emitted, control_state = out[nv + layers : nv + layers + 2]
            if sampled and out[-1] is not self.bank:
                self.bank.set_(out[-1])
            self._adopt(pools)
            for j, vector in zip(index, vectors, strict=True):
                new[j] = _settled(MlaDraftState(vector))
            emitted.append(part_emitted)
            order.extend(index)
        tokens = emitted[0] if len(emitted) == 1 else torch.cat(emitted)
        if order != list(range(verified)):
            tokens = tokens.index_select(0, self._request_rows(tuple(order)))
        return new, tokens, control_state

    def _request_rows(self, order: tuple[int, ...]) -> torch.Tensor:
        """The row of each request in the parts' concatenated tokens."""
        key = ("rows", order)
        if key not in self._ops:
            self._ops[key] = torch.tensor(
                np.argsort(np.asarray(order)), dtype=torch.int64
            ).to("tpu")
        return self._ops[key]

    def compilation_calls(
        self,
        control: Any,
        spec_alone: bool,
        spec_shapes,
        state_bank=None,
        post_states=None,
        runner_rows=0,
        followed=(),
    ) -> list:
        from vllm_torchtpu.megakernel.compilation import CompileCall

        c = self.config
        operands = self._operands()
        vector = torch.empty((1, 128), dtype=torch.int32)
        state = torch.empty(control.size, dtype=torch.int32)
        bank = (1, control.slots, self.dspark.ROWS - 1, c.vocab // TP_SIZE)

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

        calls = []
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
                            *operands,
                            *self.pools,
                            aux,
                            logits,
                            vector,
                            ids,
                            state_,
                            decisions,
                            *scores,
                        ),
                        _effort_options(),
                        priority=2 * rows,
                    )
                )
            for requests, spec_rows in spec_shapes:
                rows = requests * spec_rows
                for index in self.parts(requests, self.attention_dp, spec_rows):
                    calls.append(
                        CompileCall(
                            self._build_batched(
                                control, index, requests, spec_rows, sampled
                            ),
                            (
                                *operands,
                                *self.pools,
                                *(
                                    (torch.empty((len(index), 128), dtype=torch.int32),)
                                    if _packed_vectors(len(index))
                                    else (vector,) * len(index)
                                ),
                                *tail(
                                    rows, 4 * rows + requests * control.pages, requests
                                ),
                                *scores,
                            ),
                            _effort_options(),
                            priority=2 * rows,
                        )
                    )
        return calls
