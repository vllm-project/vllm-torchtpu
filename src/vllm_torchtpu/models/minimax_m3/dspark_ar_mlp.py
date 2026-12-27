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
"""TPU_DSPARK_DRAFT_AR_MLP: each MiniMax DSpark draft layer's attention
all-reduce, residual add, post-attention RMSNorm and dense MLP in one Pallas
call (kernels/collectives/tp_all_reduce_rh.py `all_reduce_add_norm_mlp`).

Unfused, the draft MLP's gate_up weight (37.7 MB a rank at TP8) streams from
HBM right after the attention all-reduce, with the down weight's prefetch
beside it, while HBM sat idle during the all-reduce. The kernel starts the
weights' DMAs before the all-reduce and computes the MLP from VMEM tiles.

`arm` (once after load, after the Pallas all-reduce armed) gives every draft
layer one torch op over the armed all-reduce's mesh:

  ar_mlp(x, residual, weight, w_gu, w_dn, rank) -> (y, r)

with x the attention's TP partial (o_proj no longer reduces), r = residual +
all_reduce(x) and y the MLP's TP partial of RMSNorm(r) * weight, which the
layer then all-reduces as before. Each op decides on its static row count:
the kernel up to MAX_ROWS where `rh.mlp_slots` fits it, else the draft
all-reduce and the same math in XLA, so every bucket traces the same graph.
TPU_DSPARK_DRAFT_AR_QKV (`_arm_qkv`) gives every later layer a second op,

  ar_qkv(y, residual, weight, w_qkv, rank) -> (qkv, r)

(`rh.all_reduce_add_norm_linear`): the previous layer's MLP partial y reduced,
r = residual + all_reduce(y), qkv = RMSNorm(r) * weight @ w_qkv, the qkv weight
(15.7 MB a rank at TP8) streaming into VMEM during the all-reduce. Unfused,
qkv_proj read it from HBM after the all-reduce: XLA prefetches it into VMEM
only beside kernels that leave the room, which the MLP op does not.
The all-reduce in the kernel sums in f32 below
TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS rows (the flat and two-level kernels'
precision) and in the draft op's RH mode above; it ignores
TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS, so where the draft op would sum
otherwise the results differ within the self-test's tolerance.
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
from vllm_torchtpu.models.minimax_m3 import norm_hoist

logger = init_logger(__name__)

SELFTEST_TIMEOUT_S = 300
# y: the MLP of a normed input that may differ in its last bit (another f32
# summation order in the norm and the K-tiled gate_up), rounded to bf16 twice.
_SELFTEST_REL_TOL = 2**-5

# The largest draft bucket the kernel takes: its deviceless tpu7x compiles and
# the arm self-test cover 16..320 rows (2 gate_up + 2 down tiles in flight at
# 320; fewer prefetched bytes than the XLA path's weight stream beyond).
MAX_ROWS = 320

A = jax.Array
BF16, F32 = jnp.bfloat16, jnp.float32


def routing() -> dict:
    """The env knobs `kernel_args` routes on, read once at build time."""
    return {
        "rh_min": max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, 1),
        "rh_mode": pallas_all_reduce.draft_rh_mode(
            envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE
        ),
        "parts": max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS, 1),
    }


def _transport(
    rows: int, hidden: int, route: dict, xchg_always: bool = False
) -> dict | None:
    """The all-reduce's mode, third-level exchange and parts for [rows,
    hidden] draft rows (the standalone RH call's per-bucket plan,
    `pallas_all_reduce.rh_transport`), or None for a mode the kernels lack.
    ``xchg_always``: the exchange (the same bits) also at rows no plan entry
    covers; the qkv op's choice (`linear_kernel_args`)."""
    mode = "f32" if rows < route["rh_min"] else route["rh_mode"]
    if mode not in ("f32", "bf16"):
        return None
    xchg, parts = pallas_all_reduce.rh_transport(rows, hidden, route["parts"], mode)
    if xchg_always and rh.planned(rows, pallas_all_reduce.rh_plan(hidden)) is None:
        xchg = True
    return {"mode": mode, "parts": parts, "xchg": xchg}


def kernel_args(rows: int, hidden: int, i2: int, route: dict) -> dict | None:
    """The kernel's mode, exchange and parts for [rows, hidden] draft rows, or
    None for the XLA math (above MAX_ROWS, or `rh.mlp_slots` does not fit
    them). ``route``: `routing`."""
    args = _transport(rows, hidden, route)
    if rows > MAX_ROWS or args is None:
        return None
    if rh.mlp_slots(rows, hidden, i2, args["mode"], args["xchg"]) is None:
        return None
    return args


def _xla_add_norm(reduce, x, residual, weight, rank, eps: float):
    """(normed, r) of the ops' XLA math: r = bf16(residual + reduce(x)) and
    the RMSNorm of r, as the kernels' add + norm epilogue."""
    r = (reduce(x, rank).astype(F32) + residual.astype(F32)).astype(BF16)
    rf = r.astype(F32)
    inv = lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + eps)
    return (rf * inv * weight.astype(F32)).astype(BF16), r


def _body(armed, tab, hidden: int, i2: int, eps: float, act: tuple, route: dict):
    reduce = pallas_all_reduce.draft_reduce_body(armed)
    limit, alpha, beta = act

    def body(x, residual, weight, w_gu, w_dn, rank):
        args = kernel_args(x.shape[0], hidden, i2, route)
        if args is not None:
            return rh.all_reduce_add_norm_mlp(
                x,
                residual,
                weight,
                w_gu,
                w_dn,
                rank,
                tab,
                eps,
                act,
                estimate=True,
                **args,
            )
        normed, r = _xla_add_norm(reduce, x, residual, weight, rank, eps)
        gu = jnp.dot(normed, w_gu, preferred_element_type=F32).astype(BF16).astype(F32)
        g = jnp.minimum(gu[:, : i2 // 2], limit)
        u = jnp.clip(gu[:, i2 // 2 :], -limit, limit)
        a = (g * jax.nn.sigmoid(alpha * g) * (u + beta)).astype(BF16)
        return jnp.dot(a, w_dn, preferred_element_type=F32).astype(BF16), r

    return body


def _make_op(armed, tab, hidden: int, i2: int, eps: float, act: tuple, route: dict):
    mesh = armed.mesh
    axis = mesh.axis_names[0]
    specs = (P(axis), P(axis), P(), P(axis), P(axis), P(axis))
    out_specs = (P(axis), P(axis))
    f = jax.shard_map(
        _body(armed, tab, hidden, i2, eps, act, route),
        mesh=mesh,
        in_specs=specs,
        out_specs=out_specs,
        check_vma=False,
    )

    # torch_tpu reads a jax_op's operand types from its annotations.
    def fn(x: A, residual: A, weight: A, w_gu: A, w_dn: A, rank: A) -> tuple[A, A]:
        args = (x, residual, weight, w_gu, w_dn, rank)
        return f(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::dspark_draft_ar_mlp",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=out_specs,
    )
    op.register_fake(
        lambda x, residual, *args: (torch.empty_like(x), torch.empty_like(x))
    )
    return op


def linear_max_rows(hidden: int, n: int, route: dict) -> int:
    """The largest row count of the contiguous run of multiples of 8 from 8
    up to MAX_ROWS that `rh.linear_fits` takes (0 for none)."""
    top = 0
    for rows in range(8, MAX_ROWS + 1, 8):
        args = _transport(rows, hidden, route, xchg_always=True)
        if args is None or not rh.linear_fits(
            rows, hidden, n, args["mode"], args["xchg"]
        ):
            break
        top = rows
    return top


def linear_kernel_args(rows: int, hidden: int, n: int, route: dict) -> dict | None:
    """`kernel_args` of the all-reduce + norm + linear op: multiples of 8 rows
    up to `linear_max_rows`, else None (the XLA math)."""
    if rows % 8 or rows > linear_max_rows(hidden, n, route):
        return None
    # Also at rows the RH plan does not cover: this op's weight streams
    # within its all-reduce, which then sets its time, so one dependent hop
    # fewer pays (the MLP op's longer weight stream does not gain from it).
    return _transport(rows, hidden, route, xchg_always=True)


def _linear_body(armed, tab, hidden: int, n: int, eps: float, route: dict):
    reduce = pallas_all_reduce.draft_reduce_body(armed)

    def body(x, residual, weight, w_lin, rank):
        args = linear_kernel_args(x.shape[0], hidden, n, route)
        if args is not None:
            return rh.all_reduce_add_norm_linear(
                x, residual, weight, w_lin, rank, tab, eps, estimate=True, **args
            )
        normed, r = _xla_add_norm(reduce, x, residual, weight, rank, eps)
        return jnp.dot(normed, w_lin, preferred_element_type=F32).astype(BF16), r

    return body


def _make_linear_op(armed, tab, hidden: int, n: int, eps: float, route: dict):
    mesh = armed.mesh
    axis = mesh.axis_names[0]
    specs = (P(axis), P(axis), P(), P(axis), P(axis))
    out_specs = (P(axis), P(axis))
    f = jax.shard_map(
        _linear_body(armed, tab, hidden, n, eps, route),
        mesh=mesh,
        in_specs=specs,
        out_specs=out_specs,
        check_vma=False,
    )

    def fn(x: A, residual: A, weight: A, w_lin: A, rank: A) -> tuple[A, A]:
        args = (x, residual, weight, w_lin, rank)
        return f(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::dspark_draft_ar_qkv",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=out_specs,
    )
    op.register_fake(
        lambda x, residual, weight, w_lin, rank: (
            x.new_empty((x.shape[0], w_lin.shape[1])),
            torch.empty_like(x),
        )
    )
    return op


def _check(results: list, name: str, rows: int, got, want) -> None:
    got, want = got.float().cpu(), want.float().cpu()
    err = float((got - want).abs().max())
    scale = float(want.abs().max())
    ok = bool(torch.isfinite(got).all()) and err <= scale * _SELFTEST_REL_TOL
    verdict = "ok" if ok else "FAIL"
    results.append((ok, f"{name}@{rows}: {verdict} max_abs={err:.3g} of {scale:.3g}"))


def _selftest_qkv(op, layer, rank, rows_list) -> bool:
    """Whether the qkv op gives this rank what the unfused path computes: the
    draft all-reduce of the previous layer's MLP partial, the layer's input
    norm (residual add) and its qkv_proj columns. Collective over the TP
    group; a wrong rank or mesh hangs, so a timeout dumps and exits."""
    from vllm_torchtpu.models.minimax_m3.dspark import _flipped_weight

    device = rank.device
    hidden = layer.hidden_size
    mine = torch.Generator().manual_seed(1 + get_tp_group().rank_in_group)
    shared = torch.Generator().manual_seed(0)

    def rnd(gen, *shape, scale=1.0):
        return (
            (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16).to(device)
        )

    w_qkv = _flipped_weight(layer.self_attn.qkv_proj, torch.bfloat16)
    results = []
    prev = pallas_all_reduce.enter_draft_scope()
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for rows in rows_list:
            x, res = rnd(mine, rows, hidden), rnd(shared, rows, hidden, scale=4.0)
            normed, want_r = layer.input_layernorm(
                tensor_model_parallel_all_reduce(x), res.clone()
            )
            want_qkv = torch.matmul(normed, w_qkv)
            got_qkv, got_r = op(x, res, layer._ar_qkv_norm_w, w_qkv, rank)
            _check(results, "r", rows, got_r, want_r)
            _check(results, "qkv", rows, got_qkv, want_qkv)
    finally:
        faulthandler.cancel_dump_traceback_later()
        pallas_all_reduce.exit_draft_scope(prev)
    ok = all(p for p, _ in results)
    (logger.info if ok else logger.warning)(
        "DSpark draft all-reduce + norm + qkv self-test: %s",
        "; ".join(r for _, r in results),
    )
    return ok


def _selftest(op, layer, rank, rows_list) -> bool:
    """Whether the op gives this rank what the unfused layer computes: the
    draft all-reduce, the post-attention norm and the MLP's partial (r and y
    within rounding). Collective over the TP group; a wrong rank or mesh
    hangs, so a timeout dumps and exits."""
    device = rank.device
    hidden = layer.hidden_size
    mine = torch.Generator().manual_seed(1 + get_tp_group().rank_in_group)
    shared = torch.Generator().manual_seed(0)

    def rnd(gen, *shape, scale=1.0):
        return (
            (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16).to(device)
        )

    mlp = layer.mlp
    results = []
    prev = pallas_all_reduce.enter_draft_scope()
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for rows in rows_list:
            x, res = rnd(mine, rows, hidden), rnd(shared, rows, hidden, scale=4.0)
            normed, want_r = layer.post_attention_layernorm(
                tensor_model_parallel_all_reduce(x), res.clone()
            )
            w_gu, w_dn = mlp.gate_up_proj.weight, mlp.down_proj.weight
            want_y = torch.matmul(mlp.activation(normed), w_dn)
            got_y, got_r = op(x, res, layer._ar_mlp_norm_w, w_gu, w_dn, rank)
            _check(results, "r", rows, got_r, want_r)
            _check(results, "y", rows, got_y, want_y)
    finally:
        faulthandler.cancel_dump_traceback_later()
        pallas_all_reduce.exit_draft_scope(prev)
    ok = all(p for p, _ in results)
    (logger.info if ok else logger.warning)(
        "DSpark draft all-reduce + norm + MLP self-test: %s",
        "; ".join(r for _, r in results),
    )
    return ok


def arm(draft_model: torch.nn.Module) -> int:
    """Arm every MiniMax DSpark draft layer of `draft_model` (all or none);
    returns how many. Collective over the TP group."""
    from vllm_torchtpu.models.minimax_m3.dspark import (
        MiniMaxM3DSparkDecoderLayer,
        _flipped_weight,
    )

    layers = [
        m for m in draft_model.modules() if isinstance(m, MiniMaxM3DSparkDecoderLayer)
    ]
    if not layers:  # another drafter: every rank returns here alike
        return 0
    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    tab = None if armed is None else armed.op_args[6]
    route = routing()
    refusal = None
    if armed is None or armed.mesh is None or tp.world_size != 8:
        refusal = "the Pallas all-reduce is not armed for an 8-rank TP group"
    elif tab is None:
        refusal = "the RH all-reduce kernel is not armed"
    hidden = layers[0].hidden_size
    shapes, eps, acts = set(), set(), set()
    for i, layer in enumerate(layers if not refusal else []):
        norm, mlp = layer.post_attention_layernorm, layer.mlp
        w_gu = _flipped_weight(mlp.gate_up_proj, torch.bfloat16)
        w_dn = _flipped_weight(mlp.down_proj, torch.bfloat16)
        if not isinstance(norm, GemmaRMSNorm):
            refusal = f"layer {i}'s post-attention norm is not GemmaRMSNorm"
        elif w_gu is None or w_dn is None:
            refusal = f"layer {i}'s MLP weights are not plain bf16 matrices"
        elif not layer.self_attn.o_proj.reduce_results:
            refusal = f"layer {i}'s o_proj does not reduce"
        elif layer.self_attn.o_proj._parameters.get("bias") is not None:
            refusal = f"layer {i}'s o_proj has a bias (added on one rank)"
        if refusal:
            break
        shapes.add((tuple(w_gu.shape), tuple(w_dn.shape)))
        eps.add(norm.variance_epsilon)
        act = mlp.act_fn
        acts.add((act.swiglu_limit, act.alpha, act.beta))
    if not refusal and (len(shapes) != 1 or len(eps) != 1 or len(acts) != 1):
        refusal = f"draft layers differ: {shapes} {eps} {acts}"
    if not refusal:
        ((gu_shape, dn_shape),) = shapes
        i2 = gu_shape[1]
        if gu_shape[0] != hidden or dn_shape != (i2 // 2, hidden):
            refusal = f"MLP weight shapes {gu_shape}, {dn_shape}"
        elif not any(kernel_args(r, hidden, i2, route) for r in (16, 128)):
            refusal = "the kernel fits no draft bucket"
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, refusal, group=tp.cpu_group)
    if any(seen):
        logger.warning("DSpark draft all-reduce + norm + MLP not armed: %s", seen)
        return 0
    (eps,) = eps
    (act,) = acts
    op = _make_op(armed, tab, hidden, i2, float(eps), act, route)
    for layer in layers:
        layer.register_buffer(
            "_ar_mlp_norm_w",
            norm_hoist.gemma_weight(layer.post_attention_layernorm),
            persistent=False,
        )
    # Both all-reduce modes, a refilling and an all-in-flight gate_up, and
    # the XLA math past the kernel's rows.
    rows_list = [r for r in (16, 64, 128, 320) if kernel_args(r, hidden, i2, route)]
    rows_list.append(MAX_ROWS + 16)  # the XLA math
    ok = _selftest(op, layers[0], armed.rank, rows_list)
    torch.distributed.all_gather_object(seen, ok, group=tp.cpu_group)
    if not all(seen):
        logger.warning(
            "DSpark draft all-reduce + norm + MLP: self-test failed %s", seen
        )
        for layer in layers:
            del layer._ar_mlp_norm_w
        return 0
    for layer in layers:
        layer._ar_mlp_op = op
        layer.register_buffer("_mesh_rank", armed.rank, persistent=False)
        layer.self_attn.o_proj.reduce_results = False
    logger.info(
        "DSpark draft: %d layers run the attention all-reduce, residual add,"
        " post-attention norm and MLP in one kernel up to %d rows"
        " (TPU_DSPARK_DRAFT_AR_MLP); self-test passed at %s rows",
        len(layers),
        max(r for r in range(16, 1025, 16) if kernel_args(r, hidden, i2, route)),
        ",".join(str(r) for r in rows_list),
    )
    if envs.TPU_DSPARK_DRAFT_AR_QKV:
        _arm_qkv(layers, armed, tab, route)
    return len(layers)


def _arm_qkv(layers, armed, tab, route) -> None:
    """Arm the all-reduce + input norm + qkv op on every draft layer after the
    first (all or none): each takes the previous layer's MLP partial, so the
    MLP op must be armed. Collective over the TP group."""
    from vllm_torchtpu.models.minimax_m3.dspark import _flipped_weight

    tp = get_tp_group()
    hidden = layers[0].hidden_size
    later = layers[1:]
    refusal = None if later else "one draft layer"
    shapes, eps = set(), set()
    for i, layer in enumerate(later if not refusal else [], start=1):
        norm, qkv = layer.input_layernorm, layer.self_attn.qkv_proj
        w = _flipped_weight(qkv, torch.bfloat16)
        if not isinstance(norm, GemmaRMSNorm):
            refusal = f"layer {i}'s input norm is not GemmaRMSNorm"
        elif w is None or w.shape[0] != hidden:
            refusal = f"layer {i}'s qkv_proj weight is not a plain bf16 [hidden, n]"
        if refusal:
            break
        shapes.add(tuple(w.shape))
        eps.add(norm.variance_epsilon)
    if not refusal and (len(shapes) != 1 or len(eps) != 1):
        refusal = f"draft layers differ: {shapes} {eps}"
    if not refusal:
        ((_, n),) = shapes
        if not any(linear_kernel_args(r, hidden, n, route) for r in (16, 128)):
            refusal = "the kernel fits no draft bucket"
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, refusal, group=tp.cpu_group)
    if any(seen):
        logger.warning("DSpark draft all-reduce + norm + qkv not armed: %s", seen)
        return
    (eps,) = eps
    op = _make_linear_op(armed, tab, hidden, n, float(eps), route)
    for layer in later:
        layer.register_buffer(
            "_ar_qkv_norm_w",
            norm_hoist.gemma_weight(layer.input_layernorm),
            persistent=False,
        )
    rows_list = [
        r for r in (16, 64, 128, 320) if linear_kernel_args(r, hidden, n, route)
    ]
    rows_list.append(MAX_ROWS + 16)  # the XLA math
    ok = _selftest_qkv(op, later[0], armed.rank, rows_list)
    torch.distributed.all_gather_object(seen, ok, group=tp.cpu_group)
    if not all(seen):
        logger.warning(
            "DSpark draft all-reduce + norm + qkv: self-test failed %s", seen
        )
        for layer in later:
            del layer._ar_qkv_norm_w
        return
    for layer in later:
        layer._ar_qkv_op = op
    logger.info(
        "DSpark draft: %d layers run the previous layer's FFN all-reduce, residual"
        " add, input norm and qkv_proj in one kernel up to %d rows"
        " (TPU_DSPARK_DRAFT_AR_QKV); self-test passed at %s rows",
        len(later),
        linear_max_rows(hidden, n, route),
        ",".join(str(r) for r in rows_list),
    )
