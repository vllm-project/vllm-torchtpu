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
"""The DSpark draft's ring, computed by the prefill program.

The decoder's draft (:mod:`draft`) attends a ring of the last 2048 positions'
projected keys and values of the target's residual streams entering the aux
layers (block snapshots, or streams the prefill taps: ``PrefillRing.tapped``);
a decoder that starts it empty drafts poorly until
it fills. :class:`PrefillRing` computes it window by window from the prefill
stack's residual streams, the pool writer stores it beside the request's KDA
states (``pools.ring_sites``, ``pools.write_ring``), and the KV transfer
carries it to ``KdaImporter.import_ring``. Each rank gathers the draft's
``fc``, ``kv``, ``kvnorm`` and ``hidden_norm`` shards (``dspark-<revision>`` in
the pre-shard directory) into replicated weights and projects its own window
rows for every KV head (``kernels.dspark.prefill_ring_update``).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel.bridge import hbm, materialize, register_op, upload
from vllm_torchtpu.megakernel.kimi_k3.draft_mla_prefill import (
    ATTN_RES_BLOCK,
    is_snapshot,
)
from vllm_torchtpu.megakernel.kimi_k3.program import kernel_modules

logger = init_logger(__name__)

WEIGHT_ARRAYS = ("fc", "kv", "kvnorm", "hidden_norm")


class PrefillRing:
    """The prefill side of the DSpark ring (see the module docstring)."""

    def __init__(
        self, mesh, rank: int, axis: str, checkpoint: Path, presharded: Path
    ) -> None:
        (self.dspark,) = kernel_modules("dspark")
        self.config = self.dspark.DraftConfig.from_checkpoint(checkpoint)
        self.mesh, self.rank, self.axis = mesh, rank, axis
        self._directory = (
            Path(presharded) / f"dspark-{Path(checkpoint).resolve().name[:8]}"
        )
        self.weights: tuple[torch.Tensor, ...] = ()
        self._ops: dict[Any, Any] = {}
        self._zero: torch.Tensor | None = None

    def load_weights(self) -> None:
        """Read this rank's four arrays of the draft's kernel shard and gather
        the replicated weights."""
        import time

        started = time.perf_counter()
        index = json.loads((self._directory / "index.json").read_text())
        if index.get("format") != self.dspark.KERNEL_SHARD_FORMAT:
            raise ValueError(f"{self._directory}: not a DSpark kernel shard set")
        raw = np.memmap(
            self._directory / f"rank{self.rank:02d}.bin", dtype=np.uint8, mode="r"
        )
        shards = []
        for name in WEIGHT_ARRAYS:
            spec = index["arrays"][name]
            dtype = (
                np.dtype(jnp.bfloat16)
                if spec["dtype"] == "bfloat16"
                else np.dtype(spec["dtype"])
            )
            count = int(np.prod(spec["shape"]))
            value = np.array(
                raw[spec["offset"] : spec["offset"] + count * dtype.itemsize]
            )
            shards.append(upload(value.view(dtype).reshape(spec["shape"])))
        c, axis = self.config, self.axis

        def gather(fc, kv, kvnorm, hidden_norm):  # [1, ...]: this rank's shards
            out = self.dspark.ring_weights_from_shards(
                c, fc[0], kv[0], kvnorm[0], hidden_norm[0], axis
            )
            return tuple(out[name] for name in ("fc", "kv", "k_norm", "hidden_norm"))

        op = register_op(
            "pallas::k3_prefill_draft_ring_weights",
            self.mesh,
            gather,
            (P(axis),) * 4,
            (P(),) * 4,
        )
        self.weights = tuple(op(*shards))
        materialize(self.weights[0])
        if self.rank == 0:
            gib = sum(t.numel() * t.element_size() for t in self.weights) / 2**30
            logger.info(
                "K3 prefill: DSpark ring weights resident (%.2f GiB per rank) in "
                "%.1f s; HBM %s",
                gib,
                time.perf_counter() - started,
                hbm(self.rank),
            )

    @property
    def tapped(self) -> tuple[int, ...]:
        """The aux layers whose streams :meth:`update` takes (the others are
        block snapshots, ``blocks`` slot ``layer // 12``)."""
        return tuple(
            layer for layer in self.config.aux_layers if not is_snapshot(layer)
        )

    def empty(self, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        """A request's ring before any of its rows: ``(cache [1, layers,
        window, 128], meta [2])`` -- it covers ``start`` tokens and holds
        none of them."""
        c = self.config
        cache = torch.zeros(
            (1, c.layers, c.window, 2 * c.head_dim), dtype=torch.bfloat16
        ).to("tpu")
        meta = torch.tensor([start, start], dtype=torch.int32).to("tpu")
        return cache, meta

    def zero(self) -> tuple[torch.Tensor, torch.Tensor]:
        """A shared empty ring for a window's unused sequence slots (never
        donated)."""
        if self._zero is None:
            self._zero = self.empty(0)
        return self._zero

    def update(
        self,
        blocks: torch.Tensor,
        streams: dict[int, torch.Tensor],
        positions: np.ndarray,
        sequences: np.ndarray,
        ends: list[int],
        stops: list[int],
        rings: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[list, list]:
        """One packed window (``slots`` sequences): its residual streams
        (``blocks`` snapshots, and ``streams`` by layer for :attr:`tapped`)
        into each sequence's ring. ``positions`` / ``sequences``
        ``[window]`` per window row (``-1``: padding); ``ends`` / ``stops``
        per sequence (``-1``: no checkpoint). Returns the ``(cache, meta)``
        rings after the window and at the checkpoints."""
        slots, window = len(rings), int(positions.shape[0])

        def device(values) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(values, np.int32)).to("tpu")

        out = self._update_op(window, slots)(
            blocks,
            *(streams[layer] for layer in self.tapped),
            device(positions),
            device(sequences),
            device(ends),
            device(stops),
            *self.weights,
            *(cache for cache, _ in rings),
            *(meta for _, meta in rings),
        )
        after = list(zip(out[:slots], out[2 * slots : 3 * slots], strict=True))
        at = list(zip(out[slots : 2 * slots], out[3 * slots :], strict=True))
        return after, at

    def _update_op(self, window: int, slots: int) -> Any:
        """:meth:`update`'s op for a ``window`` of ``slots`` sequences."""
        key = ("update", window, slots)
        if key not in self._ops:
            c, axis, dspark, tapped = self.config, self.axis, self.dspark, self.tapped

            def body(blocks, *rest):
                taps, rest = rest[: len(tapped)], rest[len(tapped) :]
                positions, sequences, ends, stops, *rest = rest
                weights = dict(
                    zip(("fc", "kv", "k_norm", "hidden_norm"), rest[:4], strict=True)
                )
                caches, metas = rest[4 : 4 + slots], rest[4 + slots :]
                streams = dict(zip(tapped, (tap[0] for tap in taps), strict=True))
                aux = jnp.stack(
                    [
                        blocks[0, layer // ATTN_RES_BLOCK]
                        if is_snapshot(layer)
                        else streams[layer]
                        for layer in c.aux_layers
                    ]
                )
                after, at = dspark.prefill_ring_update(
                    c,
                    weights,
                    aux,
                    positions,
                    sequences,
                    jnp.stack([cache[0] for cache in caches]),
                    ends,
                    stops,
                    axis,
                )
                firsts = [meta[1] for meta in metas]
                return (
                    *(after[s][None] for s in range(slots)),
                    *(at[s][None] for s in range(slots)),
                    *(jnp.stack((ends[s], firsts[s])) for s in range(slots)),
                    *(jnp.stack((stops[s], firsts[s])) for s in range(slots)),
                )

            self._ops[key] = register_op(
                f"pallas::k3_prefill_draft_ring_w{window}_s{slots}",
                self.mesh,
                body,
                (P(axis),) * (1 + len(tapped))
                + (P(),) * 4
                + (P(),) * 4
                + (P(axis),) * slots
                + (P(),) * slots,
                (P(axis),) * (2 * slots) + (P(),) * (2 * slots),
                export_key=repr(
                    (
                        "prefill_draft_ring",
                        window,
                        slots,
                        dataclasses.astuple(c),
                        tapped,
                    )
                ),
            )
        return self._ops[key]


class StageRing(PrefillRing):
    """The DSpark ring on the last stage of a pipelined prefill (``stage``):
    the stage's ``cores`` each hold ``32 / cores`` TP32 ranks, ``held * core
    .. held * (core + 1) - 1``, and so the KV heads of those ranks; a
    request's ring on a core is ``[1, heads, layers, window, 128]``, its
    heads in rank order."""

    def __init__(
        self,
        mesh,
        core: int,
        cores: int,
        axis: str,
        checkpoint: Path,
        presharded: Path,
    ) -> None:
        super().__init__(mesh, core, axis, checkpoint, presharded)
        self.core, self.cores = core, cores
        self.held = self.dspark.RANKS // cores
        share = self.dspark.RANKS // self.config.kv_heads
        if self.held % share:
            raise NotImplementedError(
                f"a core holds {self.held} TP32 ranks, not whole KV heads of {share}"
            )
        self.heads = self.held // share

    def _read(self, rank: int, names) -> dict[str, np.ndarray]:
        index = json.loads((self._directory / "index.json").read_text())
        if index.get("format") != self.dspark.KERNEL_SHARD_FORMAT:
            raise ValueError(f"{self._directory}: not a DSpark kernel shard set")
        raw = np.memmap(
            self._directory / f"rank{rank:02d}.bin", dtype=np.uint8, mode="r"
        )
        out = {}
        for name in names:
            spec = index["arrays"][name]
            dtype = (
                np.dtype(jnp.bfloat16)
                if spec["dtype"] == "bfloat16"
                else np.dtype(spec["dtype"])
            )
            count = int(np.prod(spec["shape"]))
            value = np.array(
                raw[spec["offset"] : spec["offset"] + count * dtype.itemsize]
            )
            out[name] = value.view(dtype).reshape(spec["shape"])
        return out

    def load_weights(self) -> None:
        """Each core reads its ranks' ``fc`` shards and its heads' ``kv``, and
        the cores gather the replicated weights."""
        import time

        started = time.perf_counter()
        c, axis, dspark = self.config, self.axis, self.dspark
        ranks = range(self.held * self.core, self.held * (self.core + 1))
        share = dspark.RANKS // c.kv_heads
        first = self._read(ranks[0], ("kvnorm", "hidden_norm"))
        fc = np.stack([self._read(r, ("fc",))["fc"] for r in ranks])
        kv = np.stack([self._read(r, ("kv",))["kv"] for r in ranks[::share]])
        shards = (
            upload(fc[None]),  # [1, held, FC_IN, CHUNK]
            upload(kv[None]),  # [1, heads, layers, hidden, 2 head_dim]
            upload(first["kvnorm"][None]),
            upload(first["hidden_norm"][None]),
        )
        hosts = c.context_width // dspark.FC_IN
        lanes = c.hidden // dspark.CHUNK

        fc_in, chunk, width = dspark.FC_IN, dspark.CHUNK, 2 * c.head_dim

        def gather(fc, kv, kvnorm, hidden_norm):
            import jax

            # Shapes spelled out: the core's operands may carry extra unit axes.
            full_fc = jax.lax.all_gather(fc.reshape(-1, fc_in, chunk), axis)
            full_fc = (
                full_fc.reshape(hosts, lanes, fc_in, chunk)
                .transpose(0, 2, 1, 3)
                .reshape(c.context_width, c.hidden)
            )  # TP32 rank = host * lanes + lane, the cores' ranks in order
            heads = jax.lax.all_gather(
                kv.reshape(-1, c.layers, c.hidden, width), axis
            ).reshape(c.kv_heads, c.layers, c.hidden, width)
            return (
                full_fc,
                heads.transpose(1, 2, 0, 3),  # [layers, hidden, kv_heads, 2 head_dim]
                kvnorm.reshape(-1, c.layers, width)[0][:, : c.head_dim],
                hidden_norm.reshape(-1, c.hidden)[0],
            )

        op = register_op(
            f"pallas::k3_prefill_stage_ring_weights_c{self.cores}",
            self.mesh,
            gather,
            (P(axis),) * 4,
            (P(),) * 4,
            export_key=repr(("stage_ring_weights", self.cores, dataclasses.astuple(c))),
        )
        self.weights = tuple(op(*shards))
        materialize(self.weights[0])
        if self.core == 0:
            gib = sum(t.numel() * t.element_size() for t in self.weights) / 2**30
            logger.info(
                "K3 prefill stage: DSpark ring weights resident (%.2f GiB per core) "
                "in %.1f s; HBM %s",
                gib,
                time.perf_counter() - started,
                hbm(self.core),
            )

    def empty(self, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        cache = torch.zeros(
            (1, self.heads, c.layers, c.window, 2 * c.head_dim), dtype=torch.bfloat16
        ).to("tpu")
        meta = torch.tensor([start, start], dtype=torch.int32).to("tpu")
        return cache, meta

    def _update_op(self, window: int, slots: int) -> Any:
        key = ("update", window, slots)
        if key not in self._ops:
            c, axis, dspark, tapped = self.config, self.axis, self.dspark, self.tapped
            cores = self.cores

            def body(blocks, *rest):
                taps, rest = rest[: len(tapped)], rest[len(tapped) :]
                positions, sequences, ends, stops, *rest = rest
                weights = dict(
                    zip(("fc", "kv", "k_norm", "hidden_norm"), rest[:4], strict=True)
                )
                caches, metas = rest[4 : 4 + slots], rest[4 + slots :]
                streams = dict(zip(tapped, (tap[0] for tap in taps), strict=True))
                aux = jnp.stack(
                    [
                        blocks[0, layer // ATTN_RES_BLOCK]
                        if is_snapshot(layer)
                        else streams[layer]
                        for layer in c.aux_layers
                    ]
                )
                after, at = dspark.stage_ring_update(
                    c,
                    weights,
                    aux,
                    positions,
                    sequences,
                    jnp.stack([cache[0] for cache in caches]),
                    ends,
                    stops,
                    axis,
                    cores,
                )
                firsts = [meta[1] for meta in metas]
                return (
                    *(after[s][None] for s in range(slots)),
                    *(at[s][None] for s in range(slots)),
                    *(jnp.stack((ends[s], firsts[s])) for s in range(slots)),
                    *(jnp.stack((stops[s], firsts[s])) for s in range(slots)),
                )

            self._ops[key] = register_op(
                f"pallas::k3_prefill_stage_draft_ring_w{window}_s{slots}",
                self.mesh,
                body,
                (P(axis),) * (1 + len(tapped))
                + (P(),) * 4
                + (P(),) * 4
                + (P(axis),) * slots
                + (P(),) * slots,
                (P(axis),) * (2 * slots) + (P(),) * (2 * slots),
                export_key=repr(
                    (
                        "stage_draft_ring",
                        window,
                        slots,
                        cores,
                        dataclasses.astuple(c),
                        tapped,
                    )
                ),
            )
        return self._ops[key]

    def pack(self, caches, metas):
        """(inside an op on this mesh) the rings ``[n, heads, layers, window,
        128]`` of ``n`` sequences and their metas ``[n, 2]`` -> each held TP32
        rank's packed half ``[n, held, RING_STATE_LAYERS, RING_BLOCK_ROWS,
        RING_ROW_LANES]`` (rank ``held * core + g``: head ``g // share``'s
        half ``g % 2``; FP8 ring: ``RING_ROW_WORDS`` int32)."""
        from vllm_torchtpu.megakernel.kimi_k3.config import active

        share = self.dspark.RANKS // self.config.kv_heads
        fp8 = active().draft_ring_fp8  # int32 words of the FP8 ring (pack_ring_fp8)
        return jnp.stack(
            [
                self.dspark.pack_ring_halves(caches[:, g // share], metas, g % 2, fp8)
                for g in range(self.held)
            ],
            axis=1,
        )
