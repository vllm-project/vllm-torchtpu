# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft context of a prefill window's decoder rows.

The prompt side writes the three draft layers' context KV of the positions
the first draft after the prompt reads (``[N - 128, N - 2]``; the decode
program writes ``N - 1``), as the stock ``precompute_and_store_context_kv``:
``main_x = main_norm(main_proj(f))`` for each row's target features ``f``
(the inputs of layers 37-39, ``[R, 15360]`` BF16), then per draft layer
``rope(kv_norm(wkv(main_x)))`` (plain RoPE, theta 10000). ``main_norm``
sums in XLA's order (``xla_forms``: the stock's vLLM RMSNorm is XLA), the
draft layers' ``kv_norm`` in Mosaic's (the stock ``qa_rope`` kernel's).

The rows are the decoder op's ``R`` rows (every rank holds all of them),
in tiles of ``tile`` rows; per tile the draft step's own pieces
(``draft.DraftInput``'s): ``main_proj`` N-split over the ranks (each rank's
window of whole 256-lane tiles around its 640 columns, the stock's per-tile
rounding) and one all-gather per gather piece, vLLM's RMSNorm, then each
layer's KV columns of its fused ``wq_a | wkv`` (per-channel FP8, ``divide``
row quantization), ``kv_norm`` and RoPE. Every rank writes the same
``[3, R, 512]`` BF16 rows (the draft SWA rows its commit writes).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from . import attn_input, collectives, dense, draft, prefill_build, xla_forms

BF16, F32 = jnp.bfloat16, jnp.float32
LANES = 128
HIDDEN = draft.HIDDEN
FEATURES = draft.FEATURES
KV = draft.KV
LAYERS = draft.LAYERS
EPS = draft.EPS
ROPE = 64


@dataclasses.dataclass(frozen=True)
class ContextSpec:
    """The draft context of ``rows`` decoder rows (a multiple of ``tile``);
    ``stock_rows`` the stock call's rows (the context update's padded token
    count, e.g. the stock prefill's decoder bucket): ``main_norm`` sums in XLA's order
    for that count (``xla_forms.block_tiles``)."""

    rows: int
    tile: int = 128
    stock_rows: int | None = None
    ranks: int = 8
    shard_of_rank: tuple[int, ...] = ()
    main_chunk: int = HIDDEN
    main_depth: int = 2
    context_chunk: int = 256
    context_depth: int = 2

    def __post_init__(self):
        if self.rows % self.tile or self.tile % 16:
            raise ValueError(f"{self.rows} rows in tiles of 16-row multiples")

    @property
    def draft(self) -> draft.DraftSpec:
        """The draft step's spec: its main_proj windows and packers."""
        return draft.DraftSpec(
            requests=1, ranks=self.ranks, shard_of_rank=self.shard_of_rank
        )

    @property
    def tiles(self) -> int:
        return self.rows // self.tile

    @property
    def gather_rows(self) -> int:
        return min(self.tile, draft.GATHER_ROWS)

    @property
    def gather_pieces(self) -> int:
        return -(-self.tile // self.gather_rows)

    @property
    def main_proj(self) -> draft.KSplitSpec:
        return draft.KSplitSpec(
            rows=self.tile,
            k=FEATURES,
            n=self.draft.main_window,
            k_chunk=self.main_chunk,
            depth=self.main_depth,
            quant="divide",
        )

    @property
    def main_gather(self) -> collectives.AllGatherSpec:
        return collectives.AllGatherSpec(
            rows=self.gather_rows,
            lanes=self.draft.main_window,
            dtype=BF16,
            ranks=self.ranks,
        )

    @property
    def context_kv(self) -> dense.DenseSpec:
        return dense.DenseSpec(
            rows=self.tile,
            k=HIDDEN,
            n=KV,
            quant="divide",
            chunk_columns=self.context_chunk,
            depth=self.context_depth,
        )

    def scratch(self) -> dict[str, Any]:
        t = self.tile
        refs = {"mp_" + k: v for k, v in self.main_proj.scratch().items()}
        refs |= {"ag_" + k: v for k, v in self.main_gather.scratch().items()}
        refs |= {"ck_" + k: v for k, v in self.context_kv.scratch().items()}
        refs["main_part"] = pltpu.VMEM(
            (self.gather_pieces * self.gather_rows, self.draft.main_window), BF16
        )
        refs["main_x"] = pltpu.VMEM((t, HIDDEN), BF16)
        refs["squares"] = pltpu.VMEM((self.gather_rows, HIDDEN), F32)
        refs["ctx_proj"] = pltpu.VMEM((t, KV), BF16)
        refs["features"] = pltpu.VMEM((min(t, dense.QUANT_BLOCK), FEATURES), BF16)
        refs["rope"] = pltpu.VMEM((t, ROPE), F32)
        refs["kv_out"] = pltpu.VMEM((LAYERS, t, KV), BF16)
        refs["sem"] = pltpu.SemaphoreType.DMA(())
        return refs

    # weights (host): the draft step's packing
    def pack(self, main_w, main_s, layers) -> dict[str, np.ndarray]:
        """Stock ``main_proj`` (FP8 [5120, 15360] as the draft model holds it,
        [out, in]; FP32 [5120]) and the draft layers' ``fused_wqa_wkv``
        (``layers[i] = (weight, scale)``) -> per rank ``main_w`` [ranks, 1,
        15360, window], ``main_s``, and the replicated ``ctx_w`` [3, 5120,
        512], ``ctx_s``."""
        d = self.draft
        main_w = draft.main_proj_in_out(main_w)
        mp = [
            draft.pack_main_proj(d, main_w, main_s, d.shard(r))
            for r in range(self.ranks)
        ]
        ctx = [draft.pack_context(d, w, s) for w, s in layers]
        return {
            "main_w": np.stack([m[0][None] for m in mp]),
            "main_s": np.stack([m[1][None] for m in mp]),
            "ctx_w": np.stack([c[0] for c in ctx]),
            "ctx_s": np.stack([c[1] for c in ctx]),
        }


class Context:
    """The phase over its scratch ``refs`` (names of :meth:`ContextSpec.scratch`)
    and HBM weights ``main_w`` [1, 15360, window], ``main_s``, ``ctx_w`` [3,
    5120, 512], ``ctx_s``."""

    def __init__(self, spec: ContextSpec, weights: dict, refs: dict, rank):
        self.spec, self.refs, self.rank = spec, refs, rank
        sub = lambda p: {k[len(p) :]: v for k, v in refs.items() if k.startswith(p)}  # noqa: E731
        self.main = draft.KSplitStream(
            spec.main_proj, weights["main_w"], weights["main_s"], sub("mp_")
        )
        self.gather = collectives.AllGather(spec.main_gather, sub("ag_"), rank)
        self.context = dense.DenseStream(
            spec.context_kv, weights["ctx_w"], weights["ctx_s"], sub("ck_")
        )

    def __call__(self, features, main_norm, gamma_kv, rope, out) -> None:
        """``features`` HBM [rows, 15360] BF16, ``main_norm`` [1, 5120] BF16
        and ``gamma_kv`` [3, 512] BF16 (VMEM), ``rope`` HBM [rows, 64] FP32
        (``[cos | sin]`` at each row's position) -> ``out`` HBM [3, rows,
        512] BF16."""
        spec, refs = self.spec, self.refs
        d = spec.draft
        t = spec.tile
        source = {d.shard(r): r for r in range(spec.ranks)}

        @pl.loop(0, spec.tiles)
        def _(i):
            base = pl.multiple_of(i * t, 16)

            def feature_rows(start, size):
                copy = pltpu.make_async_copy(
                    features.at[pl.ds(base + start, size)],
                    refs["features"].at[pl.ds(0, size)],
                    refs["sem"],
                )
                copy.start()
                copy.wait()
                return refs["features"][pl.ds(0, size), :]

            rope_copy = pltpu.make_async_copy(
                rope.at[pl.ds(base, t)], refs["rope"], refs["sem"]
            )
            self.main.start(0)
            self.context.start(0)
            self.main(feature_rows, 0, refs["main_part"].at[pl.ds(0, t)])
            rows = spec.gather_rows
            for k in range(spec.gather_pieces):
                first = k * rows
                slot = lax.rem(i * spec.gather_pieces + k, 2)
                gathered = self.gather(refs["main_part"][pl.ds(first, rows), :], slot)
                pieces = []
                for shard in range(spec.ranks):
                    offset = shard * d.main_columns - d.main_window_start(shard)
                    window = gathered[source[shard]]
                    pieces.append(window[:, offset : offset + d.main_columns])
                joined = jnp.concatenate(pieces, axis=1).astype(F32)
                size = min(rows, t - first)
                squares = (
                    refs["squares"]
                    if size == rows
                    else refs["squares"].at[pl.ds(0, size)]
                )
                refs["main_x"][pl.ds(first, size), :] = xla_forms.native_rms_norm(
                    joined[:size], main_norm[...], EPS, spec.stock_rows, squares=squares
                )
            rope_copy.start()
            rope_copy.wait()
            cos, sin = attn_input.rope_coefficients(refs["rope"][...])
            for layer in range(LAYERS):
                nxt = layer + 1 if layer + 1 < LAYERS else None
                self.context(refs["main_x"], layer, refs["ctx_proj"], next_layer=nxt)
                kv = attn_input.native_rms_norm(
                    refs["ctx_proj"][...].astype(F32), gamma_kv[pl.ds(layer, 1), :], EPS
                )
                tail = attn_input.rotate_tail(kv[:, KV - LANES :], cos, sin)
                refs["kv_out"][layer] = jnp.concatenate(
                    (kv[:, : KV - LANES], tail), axis=1
                )
            copy = pltpu.make_async_copy(
                refs["kv_out"], out.at[:, pl.ds(base, t)], refs["sem"]
            )
            copy.start()
            copy.wait()


WEIGHTS = ("main_w", "main_s", "ctx_w", "ctx_s")


def context_call(mesh, spec: ContextSpec):
    """Standalone: ``f(iterations, features, rope, main_norm, gamma_kv,
    main_w, main_s, ctx_w, ctx_s)`` -> every rank's ``[3, rows, 512]``
    (stacked ``[ranks * 3 * rows, 512]``); ``main_w`` / ``main_s`` stacked
    per rank (:meth:`ContextSpec.pack`), the rest replicated."""
    (axis,) = mesh.axis_names
    scratch = spec.scratch()
    names = list(scratch)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)

    def kernel(count_ref, features, rope, main_norm, gamma_kv, *rest):
        weights = dict(zip(WEIGHTS, rest[: len(WEIGHTS)]))
        out = rest[len(WEIGHTS)]
        refs = dict(zip(names, rest[len(WEIGHTS) + 1 :]))
        rank = lax.axis_index(axis)
        collectives.barrier(rank, spec.ranks)
        phase = Context(spec, weights, refs, rank)

        @pl.loop(0, count_ref[0])
        def _(n):
            phase(features, main_norm, gamma_kv, rope, out)

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((LAYERS, spec.rows, KV), BF16),
        in_specs=[smem, hbm, hbm, vmem, vmem, hbm, hbm, hbm, hbm],
        out_specs=hbm,
        scratch_shapes=[scratch[n] for n in names],
        compiler_params=prefill_build.compiler_params(
            collective_id=collectives.COLLECTIVE_ID,
            vmem_limit_bytes=60 << 20,
        ),
        name=f"dsv41_prefill_dspark_r{spec.rows}",
    )

    def local(count, features, rope, main_norm, gamma_kv, main_w, main_s, ctx_w, ctx_s):
        out = call(
            count,
            features,
            rope,
            main_norm,
            gamma_kv,
            main_w[0],
            main_s[0],
            ctx_w,
            ctx_s,
        )
        return out.reshape(-1, KV)

    rep = P()
    return prefill_build.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(rep, rep, rep, rep, rep, P(axis), P(axis), rep, rep),
            out_specs=P(axis),
            check_vma=False,
        )
    )


def ring_rows(rows, slots, positions, draft_first, pieces: int = 16):
    """The context rows in the commit's ``draft_swa`` layout (XLA, between
    this phase and the commit): ``rows`` ``[3, R, 512]`` in decoder-row
    order, ``slots`` / ``positions`` ``[R]`` each row's piece and position
    (``Window.decoder_slots`` / ``decoder_positions``, -1 for padding),
    ``draft_first`` ``[pieces]`` (descriptor field) -> ``[3, pieces, 128,
    512]``, row ``p`` of piece ``k`` at ``[:, k, p % 128]`` for ``p >=
    draft_first[k]``; every other entry zero."""
    safe = jnp.maximum(slots, 0)
    live = (slots >= 0) & (positions >= draft_first[safe])
    target = jnp.where(live, safe, pieces)  # dropped past the last piece
    out = jnp.zeros((rows.shape[0], pieces + 1, 128, rows.shape[-1]), rows.dtype)
    out = out.at[:, target, jnp.maximum(positions, 0) % 128].set(rows)
    return out[:, :pieces]
