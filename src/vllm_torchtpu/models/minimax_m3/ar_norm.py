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
"""MiniMax-M3 decoder layers whose TP all-reduces also run the residual add
+ RMSNorm that follows them (TPU_MINIMAX_M3_AR_NORM_MIN_ROWS / _MAX_ROWS),
in the recursive-halving kernel's epilogue
(kernels/collectives/tp_all_reduce_rh.py `all_reduce_add_norm`,
`all_reduce_add_stats`).

`arm` (once after load, after the Pallas all-reduce armed) gives every decoder
layer two torch ops over the armed all-reduce's mesh:

  stats(x, residual, rank) -> (r, inv_rms): the layer input of a qkv_proj
      that normalizes in its own kernel (`quant.add_norm_deferred`);
  norm(x, residual, weight, rank) -> (normed, r): `ir_ops.fused_add_rms_norm`
      with the GemmaRMSNorm's f32 weight (attention exit, other layer inputs,
      the final norm).

x is a TP partial sum. Each op decides on its static row count: the kernel
epilogue where the armed op reduces those rows with the RH kernel and they
are within the armed rows (`kernel_args`), else the armed op's own reduction and the
same math in XLA, so every bucket traces the same graph. Armed layers stop
reducing o_proj and the FFN (the model owns those reductions, as in a
sequence-parallel trace), so on every other step, of any size, the FFN
returns its partial sum and the op reduces it (paths that read
skip_final_all_reduce, such as `MiniMaxM3MoE._shared_in_combine` on steps of
TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS rows, then see an armed layer).
"""

import faulthandler

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas
from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.model_executor.layers.layernorm import GemmaRMSNorm

from vllm_torchtpu import envs
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import mega_moe
from vllm_torchtpu.models.minimax_m3.residual_ar import (
    _ffn_reduces_itself,
    _ffn_reduction_owner,
)

logger = init_logger(__name__)

SELFTEST_TIMEOUT_S = 300
# normed: one bf16 rounding of the same f32 value, whose inverse RMS may
# differ in its last bits (another f32 summation order).
_SELFTEST_REL_TOL = 2**-7

A = jax.Array
BF16, F32 = jnp.bfloat16, jnp.float32


def kernel_args(
    armed, rows: int, hidden: int, lo: int, hi: int, op: str
) -> dict | None:
    """The epilogue kernel's arguments for op ("stats" / "norm") on [rows,
    hidden], or None for the XLA math: rows within [lo, hi] that the armed op
    reduces with an int8-mode RH kernel, within its VMEM cap. "stats" needs
    rows the int8 mode takes (`rh.q_supported`); "norm" also takes the rows
    that mode runs in bf16 (its bf16 epilogue). f32 / bf16 RH modes keep the
    XLA math."""
    if not lo <= rows <= hi:
        return None
    args = pallas_all_reduce.rh_args(armed, rows, hidden)
    if args is None or args["mode"] not in rh.Q_MODES:
        return None
    mode = args["mode"]
    if rh.q_supported(rows, args["q_group_min_rows"]):
        vmem = rh.q_vmem_bytes(rows, hidden, mode == "i8", op)
    elif op == "stats":
        return None
    else:
        vmem = rh.vmem_bytes(rows, hidden, "bf16", True)
    if vmem + (4 << 20) > pallas_all_reduce.RH_EXT_VMEM_BYTES:
        return None
    return args


def _op_bodies(armed, hidden: int, eps: float, lo: int, hi: int):
    reduce = pallas_all_reduce.reduce_body(armed)
    estimate = envs.TPU_MINIMAX_M3_AR_NORM_COST_ESTIMATE

    def add(y, residual):
        return (y.astype(F32) + residual.astype(F32)).astype(BF16)

    def inv_rms(r):
        rf = r.astype(F32)
        return lax.rsqrt(jnp.mean(rf * rf, axis=-1) + eps)

    def body_stats(x, residual, rank):
        args = kernel_args(armed, x.shape[0], hidden, lo, hi, "stats")
        if args is not None:
            return rh.all_reduce_add_stats(
                x, residual, rank, eps=eps, estimate=estimate, **args
            )
        r = add(reduce(x, rank), residual)
        return r, inv_rms(r)

    def body_norm(x, residual, weight, rank):
        args = kernel_args(armed, x.shape[0], hidden, lo, hi, "norm")
        if args is not None:
            return rh.all_reduce_add_norm(
                x, residual, weight, rank, eps=eps, estimate=estimate, **args
            )
        r = add(reduce(x, rank), residual)
        normed = r.astype(F32) * inv_rms(r)[:, None] * weight.astype(F32)
        return normed.astype(BF16), r

    return body_stats, body_norm


def _make_ops(armed, hidden: int, eps: float, lo: int, hi: int):
    """(stats, norm) as torch ops over the armed all-reduce's mesh."""
    mesh = armed.mesh
    axis = mesh.axis_names[0]
    body_stats, body_norm = _op_bodies(armed, hidden, eps, lo, hi)

    def sharded(body, in_specs, out_specs):
        f = jax.shard_map(
            body, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
        )

        def put(*args):
            return f(
                *(
                    jax.device_put(a, NamedSharding(mesh, sp))
                    for a, sp in zip(args, in_specs)
                )
            )

        return put

    stats_specs = (P(axis), P(axis), P(axis))
    norm_specs = (P(axis), P(axis), P(), P(axis))
    out_specs = (P(axis), P(axis))
    f_stats = sharded(body_stats, stats_specs, out_specs)
    f_norm = sharded(body_norm, norm_specs, out_specs)

    # torch_tpu reads a jax_op's operand types from its annotations.
    def fn_stats(x: A, residual: A, rank: A) -> tuple[A, A]:
        return f_stats(x, residual, rank)

    def fn_norm(x: A, residual: A, weight: A, rank: A) -> tuple[A, A]:
        return f_norm(x, residual, weight, rank)

    def fake_stats(x, residual, rank):
        return torch.empty_like(x), x.new_empty((x.shape[0],), dtype=torch.float32)

    def fake_norm(x, residual, weight, rank):
        return torch.empty_like(x), torch.empty_like(x)

    ops = []
    for name, fn, fake, specs in (
        ("stats", fn_stats, fake_stats, stats_specs),
        ("norm", fn_norm, fake_norm, norm_specs),
    ):
        # pyrefly: ignore[no-matching-overload]
        op = pallas.jax_op(
            f"pallas::minimax_m3_ar_{name}",
            fn,
            mesh=mesh,
            input_partition_specs=specs,
            output_partition_specs=out_specs,
        )
        op.register_fake(fake)
        ops.append(op)
    return tuple(ops)


def _check(name, rows, got, want, exact):
    got, want = got.float().cpu(), want.float().cpu()
    finite = bool(torch.isfinite(got).all())
    diff = (got - want).abs()
    max_abs = float(diff.max()) if diff.numel() else 0.0
    bound = want.abs() * _SELFTEST_REL_TOL + 1e-30
    passed = finite and (
        bool(torch.equal(got, want)) if exact else bool((diff <= bound).all())
    )
    return passed, f"{name}@{rows}: {'ok' if passed else 'FAIL'} max_abs={max_abs:.3g}"


def _selftest(ops, rank, hidden: int, eps: float, rows_list) -> bool:
    """Whether the ops give this rank the armed all-reduce plus the torch
    math (r bitwise, inv_rms and normed within rounding). Collective over the
    TP group; a wrong rank or mesh hangs, so a timeout dumps and exits."""
    op_stats, op_norm = ops
    device = rank.device
    mine = torch.Generator().manual_seed(1 + get_tp_group().rank_in_group)
    shared = torch.Generator().manual_seed(0)

    def rnd(gen, *shape):
        return torch.randn(*shape, generator=gen).to(torch.bfloat16).to(device)

    weight = (1.0 + 0.1 * torch.randn(hidden, generator=shared)).float().to(device)
    results = []
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for rows in rows_list:
            x, res = rnd(mine, rows, hidden), rnd(shared, rows, hidden)
            want_r = (tensor_model_parallel_all_reduce(x).float() + res.float()).to(
                torch.bfloat16
            )
            rf = want_r.float()
            want_inv = torch.rsqrt(rf.pow(2).mean(-1) + eps)
            want_n = (rf * want_inv[:, None] * weight).to(torch.bfloat16)
            got_r, got_inv = op_stats(x, res, rank)
            results.append(_check("stats.r", rows, got_r, want_r, True))
            results.append(_check("stats.inv", rows, got_inv, want_inv, False))
            got_n, got_r = op_norm(x, res, weight, rank)
            results.append(_check("norm.r", rows, got_r, want_r, True))
            results.append(_check("norm.out", rows, got_n, want_n, False))
    finally:
        faulthandler.cancel_dump_traceback_later()
    ok = all(p for p, _ in results)
    (logger.info if ok else logger.warning)(
        "MiniMax-M3 all-reduce + norm self-test: %s", "; ".join(r for _, r in results)
    )
    return ok


def arm(model: torch.nn.Module, lo: int, hi: int) -> int:
    """Arm every MiniMax-M3 decoder layer of `model` (all or none); returns how
    many. Collective over the TP group."""
    from vllm_torchtpu.models.minimax_m3.model import (
        MiniMaxM3DecoderLayer,
        MiniMaxM3Model,
    )

    models = [m for m in model.modules() if isinstance(m, MiniMaxM3Model)]
    if not models:  # another model: every rank returns here alike
        return 0
    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    refusal = None
    layers = []
    if len(models) != 1:
        refusal = f"{len(models)} MiniMaxM3Model modules"
    elif armed is None or armed.mesh is None or tp.world_size == 1:
        refusal = "the Pallas all-reduce is not armed for the TP group"
    elif getattr(models[0], "residual_ar_armed", False):
        refusal = "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR is armed"
    elif envs.TPU_MINIMAX_M3_FP8_CAST_NORM:
        refusal = "TPU_MINIMAX_M3_FP8_CAST_NORM normalizes in its own kernel"
    else:
        layers = [m for m in models[0].layers if isinstance(m, MiniMaxM3DecoderLayer)]
        hidden = models[0].config.hidden_size
        rows_list = [
            r
            for r in range(lo, hi + 1, 32)
            if kernel_args(armed, r, hidden, lo, hi, "norm")
        ]
        if not rows_list:
            refusal = f"no rows in [{lo}, {hi}] take the int8-mode RH all-reduce"
    eps = set()
    for i, layer in enumerate(layers):
        norms = (layer.input_layernorm, layer.post_attention_layernorm)
        if not all(isinstance(n, GemmaRMSNorm) and n.weight.dim() == 1 for n in norms):
            refusal = f"layer {i}'s norms are not GemmaRMSNorm"
        elif not layer.self_attn.o_proj.reduce_results:
            refusal = f"layer {i}'s o_proj does not reduce"
        elif _ffn_reduces_itself(layer):
            refusal = f"layer {i}'s MoE decode kernel reduces its output"
        elif mega_moe.OP_ATTR in layer.__dict__:
            refusal = f"layer {i} runs TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS"
        if refusal:
            break
        eps |= {n.variance_epsilon for n in norms}
    if not refusal and layers:
        final = models[0].norm
        if not isinstance(final, GemmaRMSNorm):
            refusal = "the final norm is not GemmaRMSNorm"
        else:
            eps.add(final.variance_epsilon)
        if len(eps) != 1:
            refusal = f"norm eps differ: {eps}"
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, refusal, group=tp.cpu_group)
    if any(seen) or not layers:
        logger.warning("MiniMax-M3 all-reduce + norm not armed: %s", seen)
        return 0
    (eps,) = eps
    ops = _make_ops(armed, hidden, float(eps), lo, hi)
    # The kernel's rows at both ends, the first of each epilogue kind (the
    # stats op's, and the norm op's in mode bf16), one row count below them.
    stats_rows = [
        r for r in rows_list if kernel_args(armed, r, hidden, lo, hi, "stats")
    ]
    bf16_rows = [r for r in rows_list if r not in stats_rows]
    test_rows = sorted(
        {rows_list[0], rows_list[-1], max(8, lo - 32)}
        | set(stats_rows[:1] + bf16_rows[:1])
    )
    ok = _selftest(ops, armed.rank, hidden, float(eps), test_rows)
    torch.distributed.all_gather_object(seen, ok, group=tp.cpu_group)
    if not all(seen):
        logger.warning("MiniMax-M3 all-reduce + norm: self-test failed %s", seen)
        return 0
    for layer in layers:
        layer._ar_norm_ops = ops
        layer.register_buffer("_mesh_rank", armed.rank, persistent=False)
        layer.self_attn.o_proj.reduce_results = False
        owner, attr, value = _ffn_reduction_owner(layer)
        setattr(owner, attr, value)
    models[0]._ar_norm_ops = ops
    models[0].register_buffer("_mesh_rank", armed.rank, persistent=False)
    models[0].ar_norm_armed = True
    logger.info(
        "MiniMax-M3: %d decoder layers run the residual add + RMSNorm in the RH"
        " all-reduce kernel at %s rows (TPU_MINIMAX_M3_AR_NORM_MIN_ROWS..MAX_ROWS"
        " = %d..%d); self-test passed",
        len(layers),
        ",".join(str(r) for r in rows_list),
        lo,
        hi,
    )
    return len(layers)
