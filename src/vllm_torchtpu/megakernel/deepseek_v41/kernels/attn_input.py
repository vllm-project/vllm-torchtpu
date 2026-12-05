# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention input chain in the stock fused-route numerics, for one rank.

From the attention input ``x`` [rows, 5120] BF16 (the collapsed, normalized
residual):

1. ``[qr | kv] = x @ fused_wqa_wkv`` (stock per-channel FP8 [5120, 1792],
   replicated), rows quantized ``amax / 448`` (the stock ``qa_rope`` kernel),
   rounded to BF16 at the linear output;
2. ``qr = rms_norm(qr)`` and ``kv = rms_norm(kv)`` in FP32, rounded to BF16,
   then times the BF16 weight and rounded again (vLLM's native RMSNorm, as
   the stock kernel computes it), eps = the model's ``rms_norm_eps``;
3. interleaved RoPE on ``kv``'s last 64 lanes at the row position: this
   step's SWA row (written to ``kv_out`` for the attention and the commit);
4. ``q = qr @ wq_b[:, heads of this rank]`` (rows quantized ``amax / 448``,
   the stock ``qb_rope`` kernel), BF16, and RoPE on each head's last 64 lanes.

RoPE rows come from the layer's FP32 ``[cos | sin]`` table (64 wide; theta
160000 with YaRN on compressed layers, 10000 plain on SWA-only and draft
layers): :func:`gather_rope_rows` DMAs them from the table in its paired form
(two positions per 512-byte row, ``rope_gather.gather_paired_rows``).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.deepseek_v41.kernels import dense

BF16, F32 = jnp.bfloat16, jnp.float32
LANES = 128
HIDDEN = 5120
Q_LORA = 1280
HEAD_DIM = 512
ROTARY = 64
EPS = 1e-20  # config rms_norm_eps
VMEM_LIMIT = 60 << 20
ROW_BLOCK = 64  # rows of the norm / RoPE epilogues at a time
HEAD_TILE = 16  # heads of one BF16 sublane tile
SCOPED = ("qa_lhs", "qa_row_factor", "qb_lhs", "qb_row_factor", "projected", "q_flat")


@dataclasses.dataclass(frozen=True)
class InputSpec:
    """``rows`` activation rows (a multiple of 16), ``heads`` query heads."""

    rows: int
    heads: int = 8
    qa_chunk: int = 256
    qa_depth: int = 6
    qb_chunk: int = 1024
    qb_depth: int = 4
    eps: float = EPS

    def __post_init__(self):
        if self.rows % 16:
            raise ValueError("rows must be a multiple of 16 (BF16 tiles)")

    @property
    def qa(self) -> dense.DenseSpec:
        return dense.DenseSpec(
            rows=self.rows,
            k=HIDDEN,
            n=Q_LORA + HEAD_DIM,
            quant="divide",
            chunk_columns=self.qa_chunk,
            depth=self.qa_depth,
        )

    @property
    def qb(self) -> dense.DenseSpec:
        return dense.DenseSpec(
            rows=self.rows,
            k=Q_LORA,
            n=self.heads * HEAD_DIM,
            quant="divide",
            chunk_columns=self.qb_chunk,
            depth=self.qb_depth,
        )

    def scratch(self, scoped: bool | None = None) -> dict[str, Any]:
        """The scratch, by name; ``scoped`` True / False selects the part that
        lives only during the call (``SCOPED``) / the weight rings (prefetched
        ahead of the call)."""
        refs = {f"qa_{k}": v for k, v in self.qa.scratch().items()}
        refs |= {f"qb_{k}": v for k, v in self.qb.scratch().items()}
        refs["projected"] = pltpu.VMEM((self.rows, Q_LORA + HEAD_DIM), BF16)
        refs["q_flat"] = pltpu.VMEM((self.rows, self.heads * HEAD_DIM), BF16)
        if scoped is None:
            return refs
        return {k: v for k, v in refs.items() if (k in SCOPED) == scoped}

    def vmem_bytes(self, scoped: bool | None = None) -> int:
        """Static scratch; the caller's x, qr, q and kv rows come on top."""
        return sum(
            math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
            for name, ref in self.scratch(scoped).items()
            if not name.endswith("_sem")
        )


def native_rms_norm(values, gamma, eps):
    """vLLM's native RMSNorm on FP32 ``values`` in a kernel, with Mosaic's sum
    order (the stock Pallas kernel's form; ``xla_forms.native_rms_norm``: XLA's
    order): normalize in FP32, round to BF16, multiply by the BF16 ``gamma``
    and round."""
    inv_rms = lax.rsqrt(jnp.mean(values * values, axis=-1, keepdims=True) + eps)
    normalized = (values * inv_rms).astype(BF16).astype(F32)
    return (normalized * gamma.astype(F32)).astype(BF16)


def rope_coefficients(rope_rows):
    """``[rows, 64]`` packed ``[cos | sin]`` -> lane cos and sign-folded sin
    [rows, 128] for the last 128 lanes of a head (stock
    ``rope_gather.coefficients``: identity on the NoPE lanes, pairs ``l`` and
    ``l ^ 1``, sin negative on even lanes)."""
    rotary = rope_rows.shape[-1]
    half = rotary // 2
    lane = lax.broadcasted_iota(jnp.int32, (rope_rows.shape[0], LANES), 1)
    channel = lane - (LANES - rotary)
    is_rot = channel >= 0
    freq = jnp.maximum(channel, 0) >> 1
    sign = jnp.where((lane & 1) == 0, -1.0, 1.0)
    cos = jnp.take_along_axis(rope_rows, freq, axis=1, mode="promise_in_bounds")
    sin = jnp.take_along_axis(rope_rows, half + freq, axis=1, mode="promise_in_bounds")
    return jnp.where(is_rot, cos, 1.0), jnp.where(is_rot, sin, 0.0) * sign


def rotate_tail(tail, cos, sin):
    """``tail * cos + tail[l ^ 1] * sin`` in FP32 (BF16 ``tail`` widened)."""
    tail = tail.astype(F32)
    partner = jnp.take_along_axis(
        tail,
        jnp.broadcast_to((jnp.arange(LANES) ^ 1)[None, :], tail.shape),
        axis=1,
        mode="promise_in_bounds",
    )
    return (tail * cos + partner * sin).astype(BF16)


def gather_rope_rows(positions, rows: int, pairs_hbm, staging, sem, out) -> None:
    """``out`` [rows, 64] FP32 = table rows at ``positions`` (SMEM [rows]),
    from the paired table ``pairs_hbm`` [ceil(max / 2), 128] (row ``i`` holds
    positions ``2i`` and ``2i + 1``); ``staging`` [rows, 128] FP32 VMEM."""
    copies = []
    for t in range(rows):
        pair = jnp.maximum(positions[t], 0) >> 1
        copy = pltpu.make_async_copy(
            pairs_hbm.at[pl.ds(pair, 1)], staging.at[pl.ds(t, 1)], sem
        )
        copy.start()
        copies.append(copy)
    for copy in copies:
        copy.wait()
    odd = jnp.concatenate(
        [jnp.full((1, 1), positions[t] & 1, jnp.int32) for t in range(rows)], axis=0
    )
    paired = staging[...]
    out[...] = jnp.where(odd == 1, paired[:, ROTARY:], paired[:, :ROTARY])


class AttentionInput:
    """The input chain of ``spec`` over its scratch ``refs`` and the HBM
    weights ``qa_w`` / ``qa_s`` / ``qb_w`` / ``qb_s`` (:func:`pack_layer`)."""

    def __init__(self, spec: InputSpec, weights: dict, refs: dict):
        self.spec, self.refs = spec, refs
        qa_refs = {k[3:]: v for k, v in refs.items() if k.startswith("qa_")}
        qb_refs = {k[3:]: v for k, v in refs.items() if k.startswith("qb_")}
        self.qa = dense.DenseStream(spec.qa, weights["qa_w"], weights["qa_s"], qa_refs)
        self.qb = dense.DenseStream(spec.qb, weights["qb_w"], weights["qb_s"], qb_refs)

    def bind(self, scoped: dict) -> None:
        """Use ``scoped`` (refs of ``scratch(scoped=True)``) for this call."""
        self.refs.update(scoped)
        for prefix, stream in (("qa_", self.qa), ("qb_", self.qb)):
            stream.refs.update(
                {k[len(prefix) :]: v for k, v in scoped.items() if k.startswith(prefix)}
            )

    def positions(self, call):
        """Ring positions ``(qa, qb)`` of chunk 0 in the ``call``-th call of a
        chain that started at position 0."""
        return tuple(
            lax.rem(call * s.chunks, s.slots) for s in (self.spec.qa, self.spec.qb)
        )

    def start(self, layer, bases=(0, 0)) -> None:
        """Prefetch ``layer``'s first weight chunks of both projections."""
        self.qa.start(layer, bases[0])
        self.qb.start(layer, bases[1])

    def wait_started(self, layer, bases=(0, 0)) -> None:
        self.qa.wait_started(layer, bases[0])
        self.qb.wait_started(layer, bases[1])

    def __call__(
        self,
        x,
        layer,
        rope_rows,
        gamma_q,
        gamma_kv,
        qr_out,
        kv_out,
        q_out,
        *,
        bases=(0, 0),
        next_layer=None,
        next_bases=None,
    ) -> None:
        """``x`` [rows, 5120] BF16, ``rope_rows`` [rows, 64] FP32, ``gamma_q``
        [1, 1280] / ``gamma_kv`` [1, 512] BF16 (refs). Writes ``qr_out``
        [rows, 1280] BF16 (the indexer's input), ``kv_out`` [rows, 512] FP32
        (BF16 values: the SWA rows) and ``q_out`` [rows, heads, 512] BF16 (a
        ref, or ``q_out(start, value)`` taking each row block).
        Expects :meth:`start` for ``(layer, bases)``; ``next_layer``
        prefetches into ``next_bases``."""
        spec, refs = self.spec, self.refs
        projected = refs["projected"]
        nb = (None, None) if next_bases is None else next_bases
        self.qa(
            x, layer, projected, base=bases[0], next_layer=next_layer, next_base=nb[0]
        )
        # Every epilogue op is per row: row blocks keep the values small.
        blocks = [
            pl.ds(r, min(ROW_BLOCK, spec.rows - r))
            for r in range(0, spec.rows, ROW_BLOCK)
        ]
        coefficients = []
        for rows in blocks:
            values = projected[rows].astype(F32)
            qr_out[rows] = native_rms_norm(values[:, :Q_LORA], gamma_q[...], spec.eps)
            kv = native_rms_norm(values[:, Q_LORA:], gamma_kv[...], spec.eps)
            cos, sin = rope_coefficients(rope_rows[rows])
            coefficients.append((cos, sin))
            tail = rotate_tail(kv[:, HEAD_DIM - LANES :], cos, sin)
            kv_out[rows] = jnp.concatenate(
                (kv[:, : HEAD_DIM - LANES].astype(F32), tail.astype(F32)), axis=1
            )
        q_flat = refs["q_flat"]
        self.qb(
            qr_out, layer, q_flat, base=bases[1], next_layer=next_layer, next_base=nb[1]
        )
        for rows, (cos, sin) in zip(blocks, coefficients):
            for h in range(spec.heads):
                start = h * HEAD_DIM + HEAD_DIM - LANES
                q_flat[rows, pl.ds(start, LANES)] = rotate_tail(
                    q_flat[rows, pl.ds(start, LANES)], cos, sin
                )
            if spec.heads > HEAD_TILE:  # whole BF16 head tiles: small values
                for h in range(0, spec.heads, HEAD_TILE):
                    columns = pl.ds(h * HEAD_DIM, HEAD_TILE * HEAD_DIM)
                    value = q_flat[rows, columns]
                    value = value.reshape(rows.size, HEAD_TILE, HEAD_DIM)
                    q_out[rows, pl.ds(h, HEAD_TILE)] = value
                continue
            value = q_flat[rows].reshape(rows.size, spec.heads, HEAD_DIM)
            if callable(q_out):
                q_out(rows.start, value)
            else:
                q_out[rows] = value


# -- kernel layout (host side) ------------------------------------------------


def pack_layer(spec: InputSpec, wqa_wkv, wqa_scale, wq_b, wq_b_scale, rank: int):
    """One layer of the HBM weights from the stock-converted arrays:
    ``fused_wqa_wkv`` FP8 [5120, 1792] + FP32 [1792] (replicated) and
    ``wq_b`` FP8 [1280, 64 * 512] + FP32 [32768], of which ``rank`` takes heads
    ``heads * rank .. heads * (rank + 1) - 1`` (a column slice)."""
    cols = slice(rank * spec.heads * HEAD_DIM, (rank + 1) * spec.heads * HEAD_DIM)
    return {
        "qa_w": dense.pack_weight(spec.qa, wqa_wkv),
        "qa_s": dense.pack_scales(spec.qa, wqa_scale),
        "qb_w": dense.pack_weight(spec.qb, wq_b[:, cols]),
        "qb_s": dense.pack_scales(spec.qb, wq_b_scale[cols]),
    }


# -- standalone wrapper -------------------------------------------------------


def input_call(spec: InputSpec, layers: int, *, prefetch: bool = True, interpret=None):
    """``f(iterations, x, rope_rows, gamma_q, gamma_kv, qa_w, qa_s, qb_w,
    qb_s)``: iteration ``i`` runs layer ``i % layers`` (weights stacked on a
    leading layer axis); returns ``(qr, kv, q)`` of the last iteration."""
    scratch = spec.scratch()
    names = list(scratch)

    def kernel(count_ref, x, rope_rows, gq, gkv, qa_w, qa_s, qb_w, qb_s, *rest):
        qr_out, kv_out, q_out, *scratch_refs = rest
        refs = dict(zip(names, scratch_refs))
        weights = {"qa_w": qa_w, "qa_s": qa_s, "qb_w": qb_w, "qb_s": qb_s}
        chain = AttentionInput(spec, weights, refs)
        count = count_ref[0]
        chain.start(0)

        @pl.loop(0, count)
        def _(i):
            layer = lax.rem(i, layers)
            bases, following = chain.positions(i), chain.positions(i + 1)
            nxt = lax.rem(i + 1, layers)
            outs = (qr_out, kv_out, q_out)
            if prefetch:
                chain(
                    x,
                    layer,
                    rope_rows,
                    gq,
                    gkv,
                    *outs,
                    bases=bases,
                    next_layer=nxt,
                    next_bases=following,
                )
            else:
                chain(x, layer, rope_rows, gq, gkv, *outs, bases=bases)
                pl.when(i + 1 < count)(lambda: chain.start(nxt, following))

        if prefetch:
            # Retire the prefetch of the iteration past the last.
            chain.wait_started(lax.rem(count, layers), chain.positions(count))

    vmem = pltpu.MemorySpace.VMEM
    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((spec.rows, Q_LORA), BF16),
            jax.ShapeDtypeStruct((spec.rows, HEAD_DIM), F32),
            jax.ShapeDtypeStruct((spec.rows, spec.heads, HEAD_DIM), BF16),
        ),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)]
        + [pl.BlockSpec(memory_space=vmem)] * 4
        + [pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
        out_specs=(pl.BlockSpec(memory_space=vmem),) * 3,
        scratch_shapes=[scratch[name] for name in names],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=VMEM_LIMIT,
            has_side_effects=True,
            disable_bounds_checks=True,
        ),
        interpret=interpret if interpret is not None else False,
        name="dsv41_attn_input",
    )
    return jax.jit(call)
