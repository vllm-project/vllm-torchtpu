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
"""The attention input's all-gather fused with qkv_proj on sequence-parallel
MiniMax-M3 steps (TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS), and the dense layers'
FFN input all-gather fused with their gate_up_proj the same way.

On an SP step each rank holds the e4m3 rows of its token shard; the usual
path all-gathers them (the TensorCore waits for the whole gather) and then
runs qkv_proj on the gathered rows. Here the layer hands attention its
un-gathered rows (`ShardRows`) and one Pallas call
(kernels/collectives/ag_matmul_e4m3.py) gathers them over the TP group while
it multiplies each row block that has landed. Same e4m3 x e4m3 products with
f32 accumulation as `quant._e4m3_rows_matmul` (bit-exact).

Where the query and KV columns come out apart (`ag_qkv_kv_normed`), the
call also norms and ropes the KV heads of each row chunk as it is multiplied
(`qk_norm_rope.RowNormRope`), on the TensorCore the transfers leave idle,
instead of a norm call of its own between the call and the group KV
all-gather.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch import nn
from torch_tpu._internal import pallas
from vllm.distributed import get_tp_group

from vllm_torchtpu import envs
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.kernels.collectives import ag_matmul_e4m3 as agm
from vllm_torchtpu.kernels.collectives import tp_all_reduce
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import sp_o_proj
from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qknr
from vllm_torchtpu.models.minimax_m3.ops.qk_norm_rope import get_qk_norm_rope_op
from vllm_torchtpu.models.minimax_m3.quant import MiniMaxM3Mxfp8LinearMethod

logger = init_logger(__name__)


class ShardRows(NamedTuple):
    """This rank's e4m3 rows [T / TP, K] and their f32 scales [T / TP, 1],
    not yet all-gathered."""

    q: torch.Tensor
    scale: torch.Tensor


# (column widths) -> op, built by `arm` over the Pallas TP all-reduce's mesh.
_OPS: dict[tuple[int, ...], object] = {}
# `_KVNorm` -> the split op that also norms + ropes the KV heads (`arm`).
_NORM_OPS: dict["_KVNorm", object] = {}


class _KVNorm(NamedTuple):
    """An attention layer's head layout, as `ag_qkv_kv_normed` takes it."""

    num_heads: int
    num_kv_heads: int
    head_dim: int
    eps: float

    @classmethod
    def of(cls, attn: nn.Module) -> "_KVNorm":
        return cls(
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            attn.q_norm.variance_epsilon,
        )

    @property
    def widths(self) -> tuple[int, ...]:
        """q columns, then the outputs k, v, index_q (nkv heads each), index_k."""
        kv = self.num_kv_heads * self.head_dim
        return (self.num_heads * self.head_dim, kv, kv, kv, self.head_dim)

    @property
    def epilogue(self) -> qknr.RowNormRope:
        """k, index_q and index_k normed with the KV rows of `qk_norm_rope`'s
        table (`qknr.qk_norm_rope_kv`'s order); v passes through."""
        nkv, d = self.num_kv_heads, self.head_dim
        q_cols = self.num_heads * d
        k = [q_cols + h * d for h in range(nkv)]
        iq = [q_cols + (2 * nkv + h) * d for h in range(nkv)]
        return qknr.RowNormRope(
            cols=(*k, *iq, q_cols + 3 * nkv * d),
            rows=tuple(range(2 * nkv + 1)),
            head_dim=d,
            eps=self.eps,
        )


def _e4m3_linear(linear: nn.Module) -> bool:
    return (
        isinstance(linear.quant_method, MiniMaxM3Mxfp8LinearMethod)
        and linear.weight.dtype == torch.float8_e4m3fn
    )


def _widths(attn: nn.Module, split: bool) -> tuple[int, ...]:
    """The op's output column groups: (query, KV) columns, or all at once."""
    n = sp_o_proj.local_weight(attn.qkv_proj).shape[1]
    return (attn.q_size, n - attn.q_size) if split else (n,)


def applies(attn: nn.Module, num_tokens: int) -> bool:
    """Whether an SP step of ``num_tokens`` tokens runs attn's input gather
    fused with its qkv_proj: a step of at least
    TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS with the e4m3 gather and e4m3 qkv on,
    an e4m3 qkv weight, the op armed, and a shard the kernel tiles."""
    min_tokens = envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS
    if not (min_tokens and _OPS and 0 < min_tokens <= num_tokens):
        return False
    if not (
        envs.TPU_MINIMAX_M3_SP_E4M3_QKV
        and envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER
        and _e4m3_linear(attn.qkv_proj)
    ):
        return False
    tp = get_tp_group().world_size
    k, n = sp_o_proj.local_weight(attn.qkv_proj).shape
    return num_tokens % tp == 0 and agm.applies(num_tokens // tp, k, n)


def mlp_applies(mlp: nn.Module, num_tokens: int) -> bool:
    """Whether a dense layer's SP step of ``num_tokens`` tokens runs its FFN
    input gather fused with ``mlp.gate_up_proj`` (`ag_gate_up`): as
    `applies`, with the FFN's e4m3 gather on and the op armed for the
    gate_up width (`arm`)."""
    min_tokens = envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS
    if not (min_tokens and _OPS and 0 < min_tokens <= num_tokens):
        return False
    proj = mlp.gate_up_proj
    if not (
        envs.TPU_MINIMAX_M3_SP_E4M3_QKV
        and envs.TPU_MINIMAX_M3_SP_FP8_GATHER
        and _e4m3_linear(proj)
    ):
        return False
    k, n = sp_o_proj.local_weight(proj).shape
    tp = get_tp_group().world_size
    return (n,) in _OPS and num_tokens % tp == 0 and agm.applies(num_tokens // tp, k, n)


def ag_gate_up(mlp: nn.Module, rows: ShardRows) -> torch.Tensor:
    """mlp.gate_up_proj of the all-gathered ``rows`` (rank order), the gather
    run inside the matmul (`mlp_applies`): bf16 [T, 2 * I], the bits of
    `quant.MiniMaxM3Mxfp8LinearMethod.apply_e4m3_rows` on the gathered rows."""
    proj = mlp.gate_up_proj
    w8 = sp_o_proj.local_weight(proj)
    rank = pallas_all_reduce.armed_rank(get_tp_group().ranks)
    (out,) = _OPS[(w8.shape[1],)](rows.q, rows.scale, w8, proj.weight_scale, rank)
    return out


def kv_norm_applies(attn: nn.Module, num_tokens: int) -> bool:
    """Whether a split step (`ag_qkv` with ``split``) of ``num_tokens``
    tokens takes `ag_qkv_kv_normed` (TPU_MINIMAX_M3_SP_AG_QKV_KV_NORM): its
    op armed and no query pre-rotation on the step (`qknr.RowNormRope` does
    not rotate)."""
    return (
        envs.TPU_MINIMAX_M3_SP_AG_QKV_KV_NORM
        and _KVNorm.of(attn) in _NORM_OPS
        and not msa_fp4.queries_prerotated(attn.queries_prerotated, num_tokens)
    )


def ag_qkv_kv_normed(
    attn: nn.Module, rows: ShardRows, cos_sin: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """`ag_qkv` with ``split``, the KV columns normed and roped in the call
    (`kv_norm_applies`): (query columns, k, v, index_q, index_k), the latter
    four the bits of ``attn.norm_rope_kv_op(kv_columns, cos_sin, weight)``
    (``cos_sin`` / ``weight``: `attention.norm_rope_inputs`)."""
    qkv = attn.qkv_proj
    op = _NORM_OPS[_KVNorm.of(attn)]
    rank = pallas_all_reduce.armed_rank(get_tp_group().ranks)
    return op(
        rows.q,
        rows.scale,
        sp_o_proj.local_weight(qkv),
        qkv.weight_scale,
        rank,
        cos_sin,
        weight,
    )


def ag_qkv(attn: nn.Module, rows: ShardRows, split: bool) -> tuple[torch.Tensor, ...]:
    """attn.qkv_proj of the all-gathered ``rows`` (rank order), the gather run
    inside the matmul: (query columns, KV columns) with ``split``, else the
    whole qkv output, each bf16 [T, width]."""
    qkv = attn.qkv_proj
    op = _OPS[_widths(attn, split)]
    rank = pallas_all_reduce.armed_rank(get_tp_group().ranks)
    return op(rows.q, rows.scale, sp_o_proj.local_weight(qkv), qkv.weight_scale, rank)


def _make_op(
    mesh, widths: tuple[int, ...], tab: np.ndarray, norm: _KVNorm | None = None
):
    """The fused op of ``widths``; with ``norm`` (its widths are
    ``norm.widths``) the op also takes ``cos_sin`` and the full norm weight
    table, and norms + ropes the KV heads in the call."""
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    specs = (P(axis),) * (5 if norm is None else 7)

    def body(q, scale, w, w_scale, rank, *norm_inputs):
        scale = scale.astype(jnp.float32)
        if agm.takes_scale_view(q.shape[0]):
            scales = tp_all_reduce.all_gather_small_view(scale, rank, n)
        else:
            scales = tp_all_reduce.all_gather_small(scale, rank, n)
        kw = {}
        if norm is not None:
            cos_sin, weight = norm_inputs
            kw = dict(
                epilogue=norm.epilogue,
                row_operands=(cos_sin,),
                constants=qknr.epilogue_constants(
                    weight[norm.num_heads :], norm.head_dim, cos_sin.shape[1]
                ),
            )
        return agm.ag_matmul(
            q, scales, w, w_scale, rank.reshape(-1)[0], tab, widths=widths, **kw
        )

    sharded = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=specs,
        out_specs=(P(axis),) * len(widths),
        check_vma=False,
    )
    # torch_tpu reads a jax_op's operand types from its annotations.
    A = jax.Array

    def place(args):
        return (jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))

    if norm is None:

        def fn(q: A, scale: A, w: A, w_scale: A, rank: A) -> tuple[A, ...]:
            return sharded(*place((q, scale, w, w_scale, rank)))

    else:

        def fn(
            q: A, scale: A, w: A, w_scale: A, rank: A, cos_sin: A, weight: A
        ) -> tuple[A, ...]:
            return sharded(*place((q, scale, w, w_scale, rank, cos_sin, weight)))

    name = "pallas::minimax_m3_sp_ag_qkv_" + "_".join(map(str, widths))
    if norm is not None:
        name += f"_kvnorm_e{norm.eps!r}".replace(".", "p").replace("-", "m")
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(P(axis),) * len(widths),
    )
    op.register_fake(
        lambda q, scale, w, w_scale, rank, *norm_inputs: tuple(
            q.new_empty((q.shape[0] * n, width), dtype=torch.bfloat16)
            for width in widths
        )
    )
    return op


def _selftest(op, widths, rank: torch.Tensor, n: int, hidden: int) -> float:
    """Worst rel L2, over the output groups, of one fused call on known e4m3
    rows (every rank's, from one seed) against the f32 host product: a row
    chunk gathered into the wrong place shows."""
    me = int(rank.reshape(-1)[0].item())
    rows = 4 * agm.ROW_ALIGN  # two chunks per half shard
    cols = sum(widths)
    rng = np.random.default_rng(97)
    q = np.clip(rng.standard_normal((n * rows, hidden)) * 64, -448, 448)
    s = (np.exp(rng.standard_normal((n * rows, 1))) / 448).astype(np.float32)
    w = np.clip(rng.standard_normal((hidden, cols)) * 32, -448, 448)
    ws = np.exp2(rng.integers(-12, -6, (cols,))).astype(np.float32)
    q8 = torch.from_numpy(q.astype(np.float32)).to(torch.float8_e4m3fn)
    w8 = torch.from_numpy(w.astype(np.float32)).to(torch.float8_e4m3fn)
    device = rank.device
    outs = op(
        q8[me * rows : (me + 1) * rows].to(device),
        torch.from_numpy(s[me * rows : (me + 1) * rows]).to(device),
        w8.to(device),
        torch.from_numpy(ws).to(device),
        rank,
    )
    exact = (q8.float().numpy() @ w8.float().numpy()).astype(np.float64) * s * ws
    worst, col = 0.0, 0
    for out, width in zip(outs, widths):
        want = exact[:, col : col + width]
        got = out.double().cpu().numpy()
        worst = max(worst, float(np.linalg.norm(got - want) / np.linalg.norm(want)))
        col += width
    return worst


def _selftest_kv_norm(
    op, split_op, norm: _KVNorm, rank: torch.Tensor, n: int, hidden: int
) -> bool:
    """Whether one call of the KV-norm op gives, bit for bit, the split op's
    query columns and the layer's separate KV norm + rope call
    (`get_qk_norm_rope_op` part "kv") of its KV columns, on known rows."""
    me = int(rank.reshape(-1)[0].item())
    rows = 4 * agm.ROW_ALIGN
    cols = sum(norm.widths)
    d = norm.head_dim
    rng = np.random.default_rng(101)
    q = np.clip(rng.standard_normal((n * rows, hidden)) * 64, -448, 448)
    s = (np.exp(rng.standard_normal((n * rows, 1))) / 448).astype(np.float32)
    w = np.clip(rng.standard_normal((hidden, cols)) * 32, -448, 448)
    ws = np.exp2(rng.integers(-12, -6, (cols,))).astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi, (n * rows, d // 4))
    cos_sin = np.concatenate([np.cos(ang), np.sin(ang)], 1)
    table = 1.0 + 0.1 * rng.standard_normal(
        (norm.num_heads + 2 * norm.num_kv_heads + 1, d)
    )
    device = rank.device
    to = lambda x, dt: torch.from_numpy(np.asarray(x, np.float32)).to(dt).to(device)  # noqa: E731
    args = (
        to(q[me * rows : (me + 1) * rows], torch.float8_e4m3fn),
        to(s[me * rows : (me + 1) * rows], torch.float32),
        to(w, torch.float8_e4m3fn),
        to(ws, torch.float32),
        rank,
    )
    cs, weight = to(cos_sin, torch.bfloat16), to(table, torch.float32)
    q_cols, kv_cols = split_op(*args)
    kv_op = get_qk_norm_rope_op(
        norm.num_heads, norm.num_kv_heads, d, norm.eps, False, part="kv"
    )
    want = (q_cols, *kv_op(kv_cols, cs, weight))
    got = op(*args, cs, weight)
    bits = lambda x: x.cpu().view(torch.int16)  # noqa: E731
    return all(torch.equal(bits(a), bits(b)) for a, b in zip(got, want))


def arm(model: nn.Module) -> int:
    """Build the fused ops (TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS) for the qkv
    widths of the model's attention layers and the gate_up width of its dense
    layers' FFN, over the Pallas TP all-reduce's mesh, after
    `pallas_all_reduce.arm`; returns how many attention layers take it.
    The kernel uses the 8-TensorCore 2x2x1 ring layout table over the armed
    rank-ordered mesh, independent of whether TPU_MINIMAX_M3_SP_QRS is on."""
    from vllm_torchtpu.models.minimax_m3.attention import MiniMaxM3SparseAttention
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3DecoderLayer

    if not (
        envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS
        and envs.TPU_MINIMAX_M3_SP_E4M3_QKV
        and envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER
    ):
        return 0
    layers = [
        m
        for m in model.modules()
        if isinstance(m, MiniMaxM3SparseAttention) and _e4m3_linear(m.qkv_proj)
    ]
    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    tab = pallas_all_reduce.ring_layout_table(armed) if armed is not None else None
    if not layers or armed is None or tab is None:
        logger.info(
            "TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS not armed: needs e4m3 qkv layers and "
            "an 8-core rank-ordered Pallas TP mesh"
        )
        return 0
    mesh = armed.mesh
    hidden = sp_o_proj.local_weight(layers[0].qkv_proj).shape[0]
    wanted = [_widths(attn, split) for attn in layers for split in (True, False)]
    # The dense layers' FFN (`_ffn_sp`'s `self.mlp`).
    mlps = [
        m.mlp
        for m in model.modules()
        if isinstance(m, MiniMaxM3DecoderLayer)
        and not m.is_moe_layer
        and _e4m3_linear(m.mlp.gate_up_proj)
        and sp_o_proj.local_weight(m.mlp.gate_up_proj).shape[0] == hidden
    ]
    if envs.TPU_MINIMAX_M3_SP_FP8_GATHER:
        wanted += [(sp_o_proj.local_weight(m.gate_up_proj).shape[1],) for m in mlps]
    for widths in wanted:
        if widths in _OPS:
            continue
        op = _make_op(mesh, widths, tab)
        worst = _selftest(op, widths, armed.rank, tp.world_size, hidden)
        seen = [None] * tp.world_size
        torch.distributed.all_gather_object(seen, worst, group=tp.cpu_group)
        if max(seen) >= 1e-2:
            raise RuntimeError(f"ag_matmul_e4m3 {widths}: self-test failed: {seen}")
        _OPS[widths] = op
    norms = {_KVNorm.of(attn) for attn in layers}
    if not envs.TPU_MINIMAX_M3_SP_AG_QKV_KV_NORM:
        norms = set()
    for norm in norms:
        if norm in _NORM_OPS:
            continue
        op = _make_op(mesh, norm.widths, tab, norm)
        split_op = _OPS[norm.widths[:1] + (sum(norm.widths[1:]),)]
        exact = _selftest_kv_norm(op, split_op, norm, armed.rank, tp.world_size, hidden)
        seen = [None] * tp.world_size
        torch.distributed.all_gather_object(seen, exact, group=tp.cpu_group)
        if not all(seen):
            raise RuntimeError(f"ag_matmul_e4m3 KV norm {norm}: not bit-exact: {seen}")
        _NORM_OPS[norm] = op
    logger.info(
        "TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS=%d: attention input gather fused with "
        "qkv_proj on %d layers, FFN input gather with gate_up_proj on %d dense "
        "layers (widths %s), KV norm + rope in the call for %s; self-test passed",
        envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS,
        len(layers),
        len(mlps) if envs.TPU_MINIMAX_M3_SP_FP8_GATHER else 0,
        sorted(_OPS),
        sorted(_NORM_OPS) or "none",
    )
    return len(layers)
