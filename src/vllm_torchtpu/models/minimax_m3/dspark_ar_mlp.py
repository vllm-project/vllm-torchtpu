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


def kernel_args(rows: int, hidden: int, i2: int, route: dict) -> dict | None:
    """The kernel's mode and parts for [rows, hidden] draft rows, or None for
    the XLA math (above MAX_ROWS, or `rh.mlp_slots` does not fit them).
    ``route``: `routing`."""
    mode = "f32" if rows < route["rh_min"] else route["rh_mode"]
    if rows > MAX_ROWS or mode not in ("f32", "bf16"):
        return None
    if rh.mlp_slots(rows, hidden, i2, mode) is None:
        return None
    return {"mode": mode, "parts": route["parts"]}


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
        r = (reduce(x, rank).astype(F32) + residual.astype(F32)).astype(BF16)
        rf = r.astype(F32)
        inv = lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + eps)
        normed = (rf * inv * weight.astype(F32)).astype(BF16)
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
            for name, got, want in (("r", got_r, want_r), ("y", got_y, want_y)):
                got, want = got.float().cpu(), want.float().cpu()
                err = float((got - want).abs().max())
                scale = float(want.abs().max())
                ok = (
                    bool(torch.isfinite(got).all()) and err <= scale * _SELFTEST_REL_TOL
                )
                verdict = "ok" if ok else "FAIL"
                msg = f"{name}@{rows}: {verdict} max_abs={err:.3g} of {scale:.3g}"
                results.append((ok, msg))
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
        elif getattr(layer.self_attn.o_proj, "bias", None) is not None:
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
    return len(layers)
