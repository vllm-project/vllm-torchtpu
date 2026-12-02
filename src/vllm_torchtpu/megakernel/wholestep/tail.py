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
"""The decode tail: final hyper-connection mixer, `lm_head`, greedy top token per rank.

Stock (`qwen4_exp/model.py:581, 673`, `runner/greedy_top_tokens.py`): `y = HC mixer(x)`
(no
combine, no final RMSNorm, no softcap), local logits `y @ lm_head_r` over this rank's 31
040-entry
vocab shard, per-rank `(max, argmax + rank * shard)`, then an all-gather and an argmax
over ranks
(ties to the lower rank). The kernel emits the per-rank pair (`tail_top [M, 128]`, lane
0 = max,
lane 1 = global index); the 8-way argmax over ranks is a tiny XLA op after the call.

The mixer is `HCSublayer._mix` (the same weights format as every HC sublayer; its
injection columns
are unused here), so the block is an HC sublayer whose inner block returns no partial.

`fp8=True`: the `lm_head` blocks stream as FP8 E4M3 with per-column (vocab entry) f32
scales (`tail_lm_s`), applied to the f32 block logits: half the bytes of the BF16 head.

`ids=True`: the head's columns are a subset of the vocabulary (a draft vocabulary,
VLLM_TPU_DRAFT_VOCAB) and `tail_lm_id` holds each column's token id (f32, exact below
2^24); lane 1 then carries the winning column's id.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives.oneshot_all_gather import oneshot_all_gather

from ..blocks.hc import HCSublayer
from ..exec_spec import ExecSpec
from ..models.qwen38 import QWEN38_SEGMENT, Qwen38Geometry, Qwen38ResidualGeometry
from ..ops import BF16, F32, FP8, I32
from ..spec import (
    Block,
    LayerType,
    ModelSpec,
    ScratchReq,
    SmallField,
    StateDecl,
    WeightDecl,
)

TOP = "tail_top"
LM_HEAD = "lm_head"
LM_SCALE = "tail_lm_s"
LM_ID = "tail_lm_id"
# Widest lm_head column block (one 128-row BF16 tile of a block must fit the bank).
VOCAB_CHUNK = 8192


def vocab_chunk_width(ex: ExecSpec) -> int:
    """lm_head column block width for `ex`'s dense bank (8192 at the 2 MiB bank)."""
    return max(128, min(VOCAB_CHUNK, ex.tiles.bank // (128 * 2) // 128 * 128))


def vocab_chunks(vocab_shard: int, chunk: int = VOCAB_CHUNK) -> list[tuple[str, int, int]]:
    """`[(weight name, first column, width)]` of the lm_head column blocks: widths are
    128-multiples, the last one padded past `vocab_shard` (those columns are masked).
    One block keeps the name `lm_head`; more are `lm_head`, `lm_head1`, ..."""
    padded = -(-vocab_shard // 128) * 128
    out, c0 = [], 0
    while c0 < padded:
        w = min(chunk, padded - c0)
        out.append((LM_HEAD if not out else f"{LM_HEAD}{len(out)}", c0, w))
        c0 += w
    return out


class GreedyHead(Block):
    """`lm_head` on the mixed hidden + this rank's top token; returns no partial."""

    name = "tail"
    reduction = "none"
    input_norm = None

    def __init__(
        self, *, vocab_shard: int, fp8: bool = False, ids: bool = False
    ) -> None:
        self.vocab_shard = vocab_shard
        self.fp8 = fp8
        self.ids = ids

    def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
        dt = FP8 if self.fp8 else BF16
        return [
            WeightDecl(name, K=g.H, N=width, dtype=dt)
            for name, _, width in vocab_chunks(self.vocab_shard, vocab_chunk_width(ex))
        ]

    def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
        chunks = vocab_chunks(self.vocab_shard, vocab_chunk_width(ex))
        width = sum(w for _, _, w in chunks)
        names = [LM_SCALE] if self.fp8 else []
        if self.ids:
            names.append(LM_ID)
        return [SmallField(name, width) for name in names]

    def shared_widths(self, g: Any, ex: ExecSpec) -> dict[str, int]:
        # The dense accumulator holds one lm_head column block's logits.
        return {"acc": max(w for _, _, w in vocab_chunks(self.vocab_shard, vocab_chunk_width(ex)))}

    def outputs(self, g: Any, ex: ExecSpec) -> list[StateDecl]:
        return [StateDecl(TOP, (ex.M, 128), F32, "w", per_layer=False)]

    def host_update_states(self, g, ex, pos, states, raw_outputs):  # noqa: ANN001
        return {TOP: raw_outputs[TOP]}

    def scratch(self, g: Any, ex: ExecSpec, plan: Any) -> list[ScratchReq]:
        return [
            ScratchReq("tl_top", pltpu.VMEM((ex.MB, 128), F32)),
            ScratchReq("tl_sem", pltpu.SemaphoreType.DMA(())),
        ]

    def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
        ex, scr = ctx.ex, ctx.scr
        m = idx = gid = None
        for name, c0, width in vocab_chunks(self.vocab_shard, vocab_chunk_width(ex)):
            with ctx.stream.segment(lazy=False):
                logits = ctx.stream.dmatmul(name, scr["xb"], width)  # [MB, width] f32
            if self.fp8:
                logits = logits * ctx.sm(slot, LM_SCALE)[:, c0 : c0 + width]
            # The stock lm_head (unquantized BF16 linear) returns BF16 logits and the
            # greedy pick is their argmax: pick on the same BF16-rounded values.
            logits = logits.astype(BF16).astype(F32)
            col = jax.lax.broadcasted_iota(I32, logits.shape, 1) + c0
            if c0 + width > self.vocab_shard:  # padded columns never win
                logits = jnp.where(col < self.vocab_shard, logits, -jnp.inf)
            m_c = jnp.max(logits, axis=-1, keepdims=True)
            i_c = jnp.min(
                jnp.where(logits == m_c, col, self.vocab_shard), axis=-1, keepdims=True
            )
            if self.ids:  # the winning column's token id (one lane matches)
                ids = ctx.sm(slot, LM_ID)[:, c0 : c0 + width]
                g_c = jnp.sum(jnp.where(col == i_c, ids, 0.0), axis=-1, keepdims=True)
            else:
                g_c = None
            if m is None:
                m, idx, gid = m_c, i_c, g_c
            else:  # the first maximum: a later block wins only when strictly larger
                better = m_c > m
                m, idx = jnp.where(better, m_c, m), jnp.where(better, i_c, idx)
                if self.ids:
                    gid = jnp.where(better, g_c, gid)
        # Token ids < 2^24: exact in f32.
        gidx = gid if self.ids else (idx + ctx.me * self.vocab_shard).astype(F32)
        lane = jax.lax.broadcasted_iota(I32, (ex.MB, 128), 1)
        scr["tl_top"][...] = jnp.where(lane == 0, m, jnp.where(lane == 1, gidx, 0.0))
        cp = pltpu.make_async_copy(
            scr["tl_top"], ctx.O[TOP].at[pl.ds(0, ex.MB)], scr["tl_sem"]
        )
        cp.start()
        cp.wait()
        return None


def tail_spec(
    g: Qwen38Geometry, R: int, *, vocab_shard: int, fp8: bool = False, ids: bool = False
) -> ModelSpec:
    """One-layer kernel: the final HC mixer (no combine) feeding `GreedyHead`."""
    gi = g.inner(R, 1)
    head = HCSublayer(
        GreedyHead(vocab_shard=vocab_shard, fp8=fp8, ids=ids),
        inner_geometry=gi,
        nhc=g.NHC,
        lowrank=g.LOWRANK,
        allreduce=False,
    )
    return ModelSpec(
        name="qwen38_tail",
        config=Qwen38ResidualGeometry(L=1, H=g.NHC * g.H, eps=g.eps),
        layer_type=LayerType(name=QWEN38_SEGMENT, slots=(head,)),
    )


def _first_max_token(t: jax.Array) -> jax.Array:
    """`[R, M, >=2]` per-rank `(max, index)` pairs -> `[M]` int32: the index of the
    first maximal rank, as `argmax` over ranks then a gather picks it (NaN counts as
    the maximum; ties go to the lower rank). One elementwise pass over the static
    ranks instead of a reduce and a gather."""
    best_v, best_i = t[0, :, 0], t[0, :, 1]
    for r in range(1, t.shape[0]):
        v = t[r, :, 0]
        take = (v > best_v) | (jnp.isnan(v) & ~jnp.isnan(best_v))
        best_v = jnp.where(take, v, best_v)
        best_i = jnp.where(take, t[r, :, 1], best_i)
    return best_i.astype(I32)


def greedy_tokens(top: jax.Array, R: int, M: int) -> jax.Array:
    """`[R*M, 128]` per-rank pairs -> `[M]` int32 tokens: argmax over ranks, ties to
    lower rank."""
    return _first_max_token(top.reshape(R, M, 128))


def mesh_greedy_tokens(mesh: Any, oneshot: bool = False) -> Any:
    """`tokens [M] int32` (replicated) from the tail's per-rank `(max, index)` pairs
    `[R*M, 128]` (tp-sharded): `greedy_tokens` inside the mesh, so each rank
    all-gathers the pairs and takes the first maximal rank (ties to the lower rank).
    Outside shard_map the rank split of the pairs lowers to a partition id, which the
    served SPMD compile refuses (exos j-760b499c: "partitionId instruction is not
    supported for SPMD partitioning"). `oneshot`: the pairs cross the ranks by
    `oneshot_all_gather` instead of XLA's all-gather (same values)."""
    from jax.sharding import PartitionSpec as P

    R = mesh.shape["tp"]

    def per_rank(top):
        # Only lanes 0-1 (max, index) cross the ranks: 1/64 of the pair rows' bytes.
        pairs = top[:, :2]
        t = (  # [R, M, 2]
            oneshot_all_gather(pairs, "tp", R)
            if oneshot
            else jax.lax.all_gather(pairs, "tp")
        )
        return _first_max_token(t)

    return jax.shard_map(
        per_rank, mesh=mesh, in_specs=P("tp"), out_specs=P(), check_vma=False
    )


def tail_reference(
    x: jax.Array, p: dict[str, Any], lm_head: jax.Array, *, nhc: int, eps: float
) -> tuple[jax.Array, jax.Array]:
    """`(tokens [B], logits [B, R*V])` of the stock tail; `lm_head [R, H, V]` per
    rank.
    """
    from ..blocks.hc.reference import hc_mix

    mixed, _ = hc_mix(x, p, nhc=nhc, eps=eps)
    logits = jnp.concatenate(
        [
            jnp.dot(mixed.astype(BF16), lm_head[r], preferred_element_type=F32)
            for r in range(lm_head.shape[0])
        ],
        axis=-1,
    )
    return jnp.argmax(logits, axis=-1).astype(I32), logits
