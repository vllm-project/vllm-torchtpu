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
+ RMSNorm that follows them (ar_norm_min_rows / _MAX_ROWS),
in the recursive-halving kernel's epilogue
(kernels/collectives/tp_all_reduce_rh.py `all_reduce_add_norm`,
`all_reduce_add_stats`).

`arm` (once after load, after the Pallas all-reduce armed) gives every decoder
layer two torch ops over the armed all-reduce's mesh:

  stats(x, residual, rank) -> (r, inv_rms): the layer input of a qkv_proj
      that normalizes in its own kernel (`quant.add_norm_deferred`);
  norm(x, residual, weight, rank) -> (normed, r): `ir_ops.fused_add_rms_norm`
      with the GemmaRMSNorm's f32 weight (attention exit, other layer inputs,
      the final norm);
  norm_o(a, w, s, residual, weight, rank) -> (normed, r): norm of the
      attention heads' o_proj (e4m3 w, column scales s) on the steps whose
      o_proj takes the widening op (ar_norm_o_proj): the
      projection runs in the epilogue kernel's prologue on the rows armed
      for it (`proj_kernel_args`), else as that op's own math
      (`quant.widen_planned_matmul`) before norm's reduction;
  stats_qkv(x, residual, weight, w, s, rank) -> (qkv, r): stats followed by
      qkv_proj of the normalized rows (e4m3 w, column scales s) on the steps
      whose qkv_proj takes `NormedRows` (ar_norm_qkv): the
      projection runs in the stats epilogue per column chunk of r on the
      rows armed for it (`stats_qkv_kernel_args`), else stats then
      qkv_proj's own math (`quant.widen_norm_planned_matmul`), or norm then
      its matmul where that math normalizes in XLA.

x is a TP partial sum. Each op decides on its static row count (the model
branches only where the base graph does): the kernel
epilogue where the armed op reduces those rows with the RH kernel and they
are within the armed rows (`kernel_args`), else the armed op's own reduction and the
same math in XLA, so every bucket traces the same graph. Armed layers stop
reducing o_proj and the FFN (the model owns those reductions, as in a
sequence-parallel trace), so on every other step, of any size, the FFN
returns its partial sum and the op reduces it (paths that read
skip_final_all_reduce, such as `MiniMaxM3MoE._shared_in_combine` on steps of
shared_in_combine_min_tokens rows, then see an armed layer).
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

from vllm_torchtpu import envs  # experimental-env-read: shared lever (envs.py)
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.kernels.collectives import residual_ar as rar
from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import mega_moe, quant, sp_o_proj
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import e4m3_dot
from vllm_torchtpu.models.minimax_m3.experimental.residual_ar import (
    _ffn_reduces_itself,
    _ffn_reduction_owner,
)

logger = init_logger(__name__)

SELFTEST_TIMEOUT_S = 300
# normed: one bf16 rounding of the same f32 value, whose inverse RMS may
# differ in its last bits (another f32 summation order).
_SELFTEST_REL_TOL = 2**-7
# The o_proj prologue's call stays within the VMEM limit the widening kernel
# it replaces keeps to (a limit above it costs time per call,
# kernels/tight_vmem.py).
_PROJ_VMEM_LIMIT = e4m3_dot.MAX_VMEM_LIMIT
# stats_qkv's projection: bf16(r * w) rounds before the inverse RMS where
# qkv_proj's kernel rounds after it.
_SELFTEST_QKV_REL_TOL = 2**-6

A = jax.Array
BF16, F32 = jnp.bfloat16, jnp.float32


# Hard cap on the opt-in small-row fusion path so it never displaces
# fp8_split_vmem_linears (48..96) or RH ar_norm / fp8_widen (64..512).
_SMALL_FUSED_MAX_ROWS = 32


def parse_small_fused(spec: str) -> tuple[str, int]:
    """Parse `TPU_MINIMAX_M3_AR_NORM_SMALL_FUSED`: returns ``(mode, max_rows)``
    where ``mode`` is ``"off"``, ``"norm"`` (fuse AR + add + norm only via
    one-shot / residual_ar at 8..32), or ``"full"`` (also fuse o_proj
    `matmul_ar_norm` and qkv_proj `ar_add_norm_matmul` up to ``max_rows <= 32``)."""
    val = (spec or "").strip().lower()
    if val in ("", "0", "off", "false", "no"):
        return "off", 0
    if val in ("norm", "oneshot"):
        return "norm", _SMALL_FUSED_MAX_ROWS
    if val in ("1", "on", "true", "yes", "full"):
        return "full", _SMALL_FUSED_MAX_ROWS
    try:
        rows = int(val)
    except ValueError as e:
        raise ValueError(
            f"TPU_MINIMAX_M3_AR_NORM_SMALL_FUSED={spec!r}: expected off, norm, "
            f"full, or a multiple of 8 in 8..{_SMALL_FUSED_MAX_ROWS}"
        ) from e
    if not (8 <= rows <= _SMALL_FUSED_MAX_ROWS and rows % 8 == 0):
        raise ValueError(
            f"TPU_MINIMAX_M3_AR_NORM_SMALL_FUSED={spec!r}: row cap must be a "
            f"multiple of 8 in 8..{_SMALL_FUSED_MAX_ROWS}"
        )
    return "full", rows


def small_norm_kind(
    armed, rows: int, hidden: int, small_max_rows: int
) -> str | None:
    """Small-row (<= small_max_rows) fused AR + add + norm kernel choice for
    [rows, hidden]: ``"oneshot"`` (1-round `all_reduce_oneshot_add_norm`) when
    the armed op takes those rows with the one-shot kernel, else
    ``"residual_ar"`` (`residual_ar.ar_add_norm`) when the armed op uses
    rank-ordered flat sums (`pallas_all_reduce.flat_sums`), else None."""
    if not (0 < rows <= small_max_rows) or armed.mesh is None:
        return None
    n = int(armed.mesh.size)
    if pallas_all_reduce.oneshot_takes(
        rows, hidden, n, pallas_all_reduce.oneshot_rows()
    ) and flat.oneshot_add_norm_ok(rows, hidden, n):
        return "oneshot"
    if pallas_all_reduce.flat_sums(armed.op_args, rows, hidden) and rar.supported(
        rows, hidden, n, small_max_rows
    ):
        return "residual_ar"
    return None


def kernel_args(
    armed, rows: int, hidden: int, lo: int, hi: int, op: str
) -> dict | None:
    """The epilogue kernel's arguments for op ("stats" / "norm") on [rows,
    hidden], or None for the XLA math: rows within [lo, hi] that the armed op
    reduces with a payload-mode (i8 / i8rs / e4m3 / e4m3rs) RH kernel, within
    its VMEM cap. "stats" needs rows the payload mode takes (`rh.q_supported`);
    "norm" also takes the rows that mode runs in bf16 (its bf16 epilogue).
    f32 / bf16 RH modes keep the XLA math."""
    if not lo <= rows <= hi:
        return None
    args = pallas_all_reduce.rh_args(armed, rows, hidden)
    if args is None or args["mode"] not in rh.PAYLOAD_MODES:
        return None
    mode = args["mode"]
    if rh.q_supported(rows, args["q_group_min_rows"]):
        vmem = rh.q_vmem_bytes(rows, hidden, rh._q_ag(mode), op)
    elif op == "stats":
        return None
    else:
        vmem = rh.vmem_bytes(rows, hidden, "bf16", True)
    if vmem + (4 << 20) > pallas_all_reduce.RH_EXT_VMEM_BYTES:
        return None
    return args


def proj_kernel_args(
    armed, rows: int, hidden: int, k_in: int, lo: int, hi: int
) -> dict | None:
    """`kernel_args` of the norm epilogue with the o_proj prologue: rows the
    payload-mode kernel takes (`rh.proj_supported`), within the VMEM cap with
    the heads and the e4m3 weight."""
    args = kernel_args(armed, rows, hidden, lo, hi, "norm")
    if args is None or not rh.proj_supported(
        rows, hidden, k_in, args["mode"], args["q_group_min_rows"]
    ):
        return None
    vmem = rh.q_vmem_bytes(rows, hidden, rh._q_ag(args["mode"]), "norm", k_in)
    if vmem + (4 << 20) > _PROJ_VMEM_LIMIT:
        return None
    return args


def stats_qkv_kernel_args(
    armed, rows: int, hidden: int, n: int, lo: int, hi: int
) -> dict | None:
    """`kernel_args` of the stats epilogue with the n-column projection:
    rows `rh.stats_proj_supported` takes, within the VMEM cap with the
    weight and the accumulator."""
    args = kernel_args(armed, rows, hidden, lo, hi, "stats")
    if args is None or not rh.stats_proj_supported(
        rows, hidden, n, args["mode"], args["q_group_min_rows"]
    ):
        return None
    vmem = rh.q_vmem_bytes(rows, hidden, rh._q_ag(args["mode"]), "stats", q_cols=n)
    if vmem + (4 << 20) > pallas_all_reduce.RH_EXT_VMEM_BYTES:
        return None
    return args


def _op_bodies(
    armed,
    hidden: int,
    eps: float,
    lo: int,
    hi: int,
    o_plan=None,
    qkv_plan=None,
    proj_rows=(1, 0),
    qkv_rows=(1, 0),
    small_norm_max_rows: int = 0,
    small_o_max_rows: int = 0,
    small_qkv_max_rows: int = 0,
):
    """The ops' per-device bodies. o_plan / qkv_plan: o_proj's and qkv_proj's
    widening plans (norm_o's and stats_qkv's math outside their kernel rows);
    proj_rows / qkv_rows: the contiguous rows on which norm_o / stats_qkv run
    the RH fused kernel; small_*_max_rows: opt-in <=32 row caps for small-row
    fusion (`oneshot_add_norm` / `residual_ar`) without touching 48..512."""
    reduce = pallas_all_reduce.reduce_body(armed)
    estimate = model_plan.value("ar_norm_cost_estimate")
    n_ranks = int(armed.mesh.size)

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
        rows = x.shape[0]
        args = kernel_args(armed, rows, hidden, lo, hi, "norm")
        if args is not None:
            return rh.all_reduce_add_norm(
                x, residual, weight, rank, eps=eps, estimate=estimate, **args
            )
        small = small_norm_kind(armed, rows, hidden, small_norm_max_rows)
        if small == "oneshot":
            return flat.all_reduce_oneshot_add_norm(
                x, residual, weight, rank, n_ranks, eps, estimate=estimate
            )
        if small == "residual_ar":
            return rar.ar_add_norm(
                x, residual, weight, rank, n_ranks, eps, weight_hoisted=True
            )
        r = add(reduce(x, rank), residual)
        normed = r.astype(F32) * inv_rms(r)[:, None] * weight.astype(F32)
        return normed.astype(BF16), r

    def body_norm_o(a, w, s, residual, weight, rank):
        rows, k_in = a.shape
        if (
            0 < rows <= small_o_max_rows
            and pallas_all_reduce.flat_sums(armed.op_args, rows, hidden)
            and rar.oproj_supported(rows, hidden, n_ranks, small_o_max_rows, w.shape)
        ):
            return rar.matmul_ar_norm(
                a, w, s, residual, weight, rank, n_ranks, eps, weight_hoisted=True
            )
        args = None
        # Where o_proj's own op runs its widening kernel (same bits).
        if (
            o_plan
            and proj_rows[0] <= rows <= proj_rows[1]
            and quant.widen_matmul_kernel(o_plan, rows, k_in, hidden)
        ):
            args = proj_kernel_args(armed, rows, hidden, k_in, lo, hi)
        if args is not None:
            return rh.all_reduce_proj_add_norm(
                a, w, s, residual, weight, rank, eps=eps, estimate=estimate, **args
            )
        proj = (
            quant.widen_planned_matmul(a, w, s, o_plan)
            if o_plan
            else rar.reference_matmul(a, w, s)
        )
        return body_norm(proj, residual, weight, rank)

    def body_stats_qkv(x, residual, weight, w, s, rank):
        rows = x.shape[0]
        if (
            0 < rows <= small_qkv_max_rows
            and pallas_all_reduce.flat_sums(armed.op_args, rows, hidden)
            and rar.qkv_supported(rows, hidden, n_ranks, small_qkv_max_rows, w.shape)
        ):
            return rar.ar_add_norm_matmul(
                x, residual, weight, w, s, rank, n_ranks, eps, weight_hoisted=True
            )
        args = None
        if (
            qkv_plan
            and qkv_rows[0] <= rows <= qkv_rows[1]
            and quant.plan_holds(qkv_plan, rows)
        ):
            args = stats_qkv_kernel_args(armed, rows, hidden, w.shape[1], lo, hi)
        if args is not None:
            return rh.all_reduce_add_norm_proj(
                x, residual, weight, w, s, rank, eps=eps, estimate=estimate, **args
            )
        if not qkv_plan:
            normed, r = body_norm(x, residual, weight, rank)
            return rar.reference_matmul(normed, w, s), r
        epilogues = all(
            kernel_args(armed, rows, hidden, lo, hi, op) is not None
            for op in ("stats", "norm")
        )
        if epilogues and not quant.widen_norm_matmul_kernel(qkv_plan, rows, *w.shape):
            # qkv_proj's own math would normalize the stats epilogue's rows in
            # XLA before its matmul: the norm epilogue writes those rows
            # instead (the same inverse RMS, so the same bits).
            normed, r = body_norm(x, residual, weight, rank)
            return quant.widen_planned_matmul(normed, w, s, qkv_plan), r
        r, inv = body_stats(x, residual, rank)
        return quant.widen_norm_planned_matmul(r, inv, weight, w, s, qkv_plan), r

    return body_stats, body_norm, body_norm_o, body_stats_qkv


def _make_ops(armed, hidden: int, eps: float, lo: int, hi: int, tag: str = "", **plans):
    """(stats, norm, norm_o, stats_qkv) as torch ops over the armed
    all-reduce's mesh; plans: `_op_bodies`' keyword arguments."""
    mesh = armed.mesh
    axis = mesh.axis_names[0]
    body_stats, body_norm, body_norm_o, body_stats_qkv = _op_bodies(
        armed, hidden, eps, lo, hi, **plans
    )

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
    norm_o_specs = (P(axis), P(axis), P(axis), P(axis), P(), P(axis))
    out_specs = (P(axis), P(axis))
    f_stats = sharded(body_stats, stats_specs, out_specs)
    f_norm = sharded(body_norm, norm_specs, out_specs)
    f_norm_o = sharded(body_norm_o, norm_o_specs, out_specs)
    stats_qkv_specs = (P(axis), P(axis), P(), P(axis), P(axis), P(axis))
    f_stats_qkv = sharded(body_stats_qkv, stats_qkv_specs, out_specs)

    # torch_tpu reads a jax_op's operand types from its annotations.
    def fn_stats(x: A, residual: A, rank: A) -> tuple[A, A]:
        return f_stats(x, residual, rank)

    def fn_norm(x: A, residual: A, weight: A, rank: A) -> tuple[A, A]:
        return f_norm(x, residual, weight, rank)

    def fn_norm_o(a: A, w: A, s: A, residual: A, weight: A, rank: A) -> tuple[A, A]:
        return f_norm_o(a, w, s, residual, weight, rank)

    def fn_stats_qkv(x: A, residual: A, weight: A, w: A, s: A, rank: A) -> tuple[A, A]:
        return f_stats_qkv(x, residual, weight, w, s, rank)

    def fake_stats(x, residual, rank):
        return torch.empty_like(x), x.new_empty((x.shape[0],), dtype=torch.float32)

    def fake_norm(x, residual, weight, rank):
        return torch.empty_like(x), torch.empty_like(x)

    def fake_norm_o(a, w, s, residual, weight, rank):
        return torch.empty_like(residual), torch.empty_like(residual)

    def fake_stats_qkv(x, residual, weight, w, s, rank):
        return x.new_empty((x.shape[0], w.shape[1])), torch.empty_like(residual)

    ops = []
    for name, fn, fake, specs in (
        ("stats", fn_stats, fake_stats, stats_specs),
        ("norm", fn_norm, fake_norm, norm_specs),
        ("norm_o", fn_norm_o, fake_norm_o, norm_o_specs),
        ("stats_qkv", fn_stats_qkv, fake_stats_qkv, stats_qkv_specs),
    ):
        # pyrefly: ignore[no-matching-overload]
        op = pallas.jax_op(
            f"pallas::minimax_m3_ar_{name}{tag}",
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


def _check_scaled(name, rows, got, want):
    """got within _SELFTEST_QKV_REL_TOL of want's largest magnitude (a
    projection whose input rounds at another step)."""
    got, want = got.float().cpu(), want.float().cpu()
    scale = float(want.abs().max()) or 1.0
    max_abs = float((got - want).abs().max()) if want.numel() else 0.0
    passed = (
        bool(torch.isfinite(got).all()) and max_abs <= _SELFTEST_QKV_REL_TOL * scale
    )
    return passed, (
        f"{name}@{rows}: {'ok' if passed else 'FAIL'} max_abs={max_abs:.3g} "
        f"scale={scale:.3g}"
    )


def _selftest(
    ops,
    rank,
    hidden: int,
    eps: float,
    rows_list,
    o_proj=None,
    proj_rows=(),
    qkv_proj=None,
    qkv_rows=(),
    small_norm_rows=(),
    small_o_rows=(),
    small_qkv_rows=(),
) -> dict[str, bool]:
    """Per op group, whether the ops give this rank: (stats, norm) the armed
    all-reduce plus the torch math (r bitwise, inv_rms and normed within
    rounding); norm_o at proj_rows the bits of o_proj's own call followed by
    norm; stats_qkv at qkv_rows stats' r and qkv_proj's own call on its
    `NormedRows` within rounding (outside its kernel rows, the norm epilogue
    and qkv_proj's matmul of its rows); and, when small-row fusion is requested,
    small_norm / small_norm_o / small_stats_qkv at <=32 rows. Collective over
    the TP group; a wrong rank or mesh hangs, so a timeout dumps and exits."""
    op_stats, op_norm, op_norm_o, op_stats_qkv = ops
    device = rank.device
    mine = torch.Generator().manual_seed(1 + get_tp_group().rank_in_group)
    shared = torch.Generator().manual_seed(0)

    def rnd(gen, *shape):
        return torch.randn(*shape, generator=gen).to(torch.bfloat16).to(device)

    weight = (1.0 + 0.1 * torch.randn(hidden, generator=shared)).float().to(device)
    results = []  # (group, (passed, line))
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
            results.append(("base", _check("stats.r", rows, got_r, want_r, True)))
            results.append(
                ("base", _check("stats.inv", rows, got_inv, want_inv, False))
            )
            got_n, got_r = op_norm(x, res, weight, rank)
            results.append(("base", _check("norm.r", rows, got_r, want_r, True)))
            results.append(("base", _check("norm.out", rows, got_n, want_n, False)))
        for rows in small_norm_rows:
            x, res = rnd(mine, rows, hidden), rnd(shared, rows, hidden)
            want_r = (tensor_model_parallel_all_reduce(x).float() + res.float()).to(
                torch.bfloat16
            )
            rf = want_r.float()
            want_inv = torch.rsqrt(rf.pow(2).mean(-1) + eps)
            want_n = (rf * want_inv[:, None] * weight).to(torch.bfloat16)
            got_n, got_r = op_norm(x, res, weight, rank)
            results.append(
                ("small_norm", _check("small_norm.r", rows, got_r, want_r, True))
            )
            results.append(
                ("small_norm", _check("small_norm.out", rows, got_n, want_n, False))
            )
        for rows in proj_rows:
            w8 = sp_o_proj.local_weight(o_proj)
            a, res = rnd(mine, rows, w8.shape[0]), rnd(shared, rows, hidden)
            want_n, want_r = op_norm(
                o_proj.quant_method.apply(o_proj, a), res, weight, rank
            )
            got_n, got_r = op_norm_o(a, w8, o_proj.weight_scale, res, weight, rank)
            results.append(("norm_o", _check("norm_o.r", rows, got_r, want_r, True)))
            results.append(("norm_o", _check("norm_o.out", rows, got_n, want_n, True)))
        for rows in small_o_rows:
            w8 = sp_o_proj.local_weight(o_proj)
            a, res = rnd(mine, rows, w8.shape[0]), rnd(shared, rows, hidden)
            want_n, want_r = op_norm(
                o_proj.quant_method.apply(o_proj, a), res, weight, rank
            )
            got_n, got_r = op_norm_o(a, w8, o_proj.weight_scale, res, weight, rank)
            results.append(
                ("small_norm_o", _check_scaled("small_norm_o.r", rows, got_r, want_r))
            )
            results.append(
                (
                    "small_norm_o",
                    _check_scaled("small_norm_o.out", rows, got_n, want_n),
                )
            )
        for rows in qkv_rows:
            w8 = sp_o_proj.local_weight(qkv_proj)
            x, res = rnd(mine, rows, hidden), rnd(shared, rows, hidden)
            want_r, want_inv = op_stats(x, res, rank)
            want_q = qkv_proj.quant_method.apply_normed_rows(
                qkv_proj, quant.NormedRows(want_r, want_inv, weight)
            )
            got_q, got_r = op_stats_qkv(x, res, weight, w8, qkv_proj.weight_scale, rank)
            results.append(
                ("stats_qkv", _check("stats_qkv.r", rows, got_r, want_r, True))
            )
            results.append(
                ("stats_qkv", _check_scaled("stats_qkv.out", rows, got_q, want_q))
            )
        for rows in small_qkv_rows:
            w8 = sp_o_proj.local_weight(qkv_proj)
            x, res = rnd(mine, rows, hidden), rnd(shared, rows, hidden)
            want_n, want_r = op_norm(x, res, weight, rank)
            want_q = qkv_proj.quant_method.apply(qkv_proj, want_n)
            got_q, got_r = op_stats_qkv(x, res, weight, w8, qkv_proj.weight_scale, rank)
            results.append(
                (
                    "small_stats_qkv",
                    _check("small_stats_qkv.r", rows, got_r, want_r, True),
                )
            )
            results.append(
                (
                    "small_stats_qkv",
                    _check_scaled("small_stats_qkv.out", rows, got_q, want_q),
                )
            )
    finally:
        faulthandler.cancel_dump_traceback_later()
    groups = (
        "base",
        "norm_o",
        "stats_qkv",
        "small_norm",
        "small_norm_o",
        "small_stats_qkv",
    )
    ok = {group: all(p for g, (p, _) in results if g == group) for group in groups}
    (logger.info if all(ok.values()) else logger.warning)(
        "MiniMax-M3 all-reduce + norm self-test: %s",
        "; ".join(line for _, (_, line) in results),
    )
    return ok


def arm(model: torch.nn.Module, lo: int, hi: int) -> int:
    """Arm every MiniMax-M3 decoder layer of `model` (all or none); returns how
    many. Collective over the TP group."""
    from vllm_torchtpu.models.minimax_m3.experimental.model import (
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
    elif models[0].residual_ar_armed:
        refusal = "fused_residual_ar is armed"
    elif getattr(models[0], "dp_attention", False):
        refusal = "decode DP attention (kv_rank_partitions) reduces no layer output"
    elif model_plan.value("fp8_cast_norm"):
        refusal = "fp8_cast_norm normalizes in its own kernel"
    else:
        layers = [m for m in models[0].layers if isinstance(m, MiniMaxM3DecoderLayer)]
        hidden = models[0].config.hidden_size
        rows_list = [
            r
            for r in range(lo, hi + 1, 32)
            if kernel_args(armed, r, hidden, lo, hi, "norm")
        ]
        if not rows_list:
            refusal = f"no rows in [{lo}, {hi}] take a payload-mode RH all-reduce"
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
            refusal = f"layer {i} runs mega_moe_max_tokens"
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
    # The kernel's rows at both ends, the first of each epilogue kind (the
    # stats op's, and the norm op's in mode bf16), one row count below them.
    stats_rows = [
        r for r in rows_list if kernel_args(armed, r, hidden, lo, hi, "stats")
    ]
    bf16_rows = [r for r in rows_list if r not in stats_rows]
    small_mode, small_req = parse_small_fused(
        envs.TPU_MINIMAX_M3_AR_NORM_SMALL_FUSED  # experimental-env-read: shared lever (envs.py)
    )
    small_cap = min(small_req, _SMALL_FUSED_MAX_ROWS, lo - 1) if small_req > 0 else 0
    small_norm_rows = [
        r
        for r in range(8, small_cap + 1, 8)
        if small_norm_kind(armed, r, hidden, small_cap) is not None
    ]
    below_lo = max(8, lo - 32)
    if small_norm_rows and below_lo <= small_cap:
        # Keep the base non-kernel check outside small_norm's range (e.g. 48
        # when lo=64 and small_cap=32) so small_norm is verified independently.
        below_lo = max(small_cap + 8, lo - 16)
    test_rows = sorted(
        {rows_list[0], rows_list[-1], below_lo} | set(stats_rows[:1] + bf16_rows[:1])
    )
    o_proj = layers[0].self_attn.o_proj
    o_plan = quant.widen_plan(o_proj)
    w8 = sp_o_proj.local_weight(o_proj)
    o_proj_uniform = bool(
        not model_plan.value("dcp_heads_fold_max_tokens")
        and o_proj.weight.dtype == torch.float8_e4m3fn
        and o_proj._parameters.get("bias") is None
        and all(
            quant.widen_plan(m.self_attn.o_proj) == o_plan
            and m.self_attn.o_proj.weight.dtype == o_proj.weight.dtype
            and m.self_attn.o_proj._parameters.get("bias") is None
            for m in layers
        )
    )
    # A folded DCP step (dcp_heads_fold_max_tokens) has no
    # per-rank heads to hand the all-reduce. The other conditions are what
    # `apply` checks before the widening op besides the rows, which the model
    # compares with `quant.widen_norm_applies`.
    o_proj_on = bool(model_plan.value("ar_norm_o_proj") and o_plan and o_proj_uniform)
    k_in = w8.shape[0]
    proj_rows = [
        r for r in rows_list if o_proj_on and quant.widen_kernel_applies(o_proj, r)
    ]
    # The rows whose call fits the prologue (contiguous: its VMEM grows with
    # the rows); norm_o runs o_proj's own math on the other buckets.
    proj_kernel = [
        r for r in proj_rows if proj_kernel_args(armed, r, hidden, k_in, lo, hi)
    ]
    # Each kind of call norm_o makes: the kernel's rows at both ends, and one
    # row count it leaves to the widening op's own math.
    proj_test = sorted(
        set(proj_kernel[:1] + proj_kernel[-1:])
        | set([r for r in proj_rows if r not in proj_kernel][:1])
    )
    qkv_proj = layers[0].self_attn.qkv_proj
    qkv_plan = quant.widen_plan(qkv_proj)
    qkv_min_override = envs.TPU_MINIMAX_M3_AR_NORM_QKV_MIN_ROWS  # experimental-env-read: shared lever (envs.py)
    qkv_lo, qkv_hi = (
        (
            qkv_min_override
            if qkv_min_override > 0
            else model_plan.value("ar_norm_qkv_min_rows"),
            model_plan.value("ar_norm_qkv_max_rows"),
        )
        if model_plan.value("ar_norm_qkv")
        and qkv_plan
        and all(quant.widen_plan(m.self_attn.qkv_proj) == qkv_plan for m in layers)
        else (1, 0)
    )
    qkv_n = sp_o_proj.local_weight(qkv_proj).shape[1]
    qkv_rows = [
        r
        for r in stats_rows
        if qkv_lo <= r <= qkv_hi and quant.widen_norm_applies(qkv_proj, r)
    ]
    qkv_kernel = [
        r for r in qkv_rows if stats_qkv_kernel_args(armed, r, hidden, qkv_n, lo, hi)
    ]
    qkv_test = sorted(
        set(qkv_kernel[:1] + qkv_kernel[-1:])
        | set([r for r in qkv_rows if r not in qkv_kernel][:1])
    )
    qkv_uniform = bool(
        qkv_proj.weight.dtype == torch.float8_e4m3fn
        and qkv_proj._parameters.get("bias") is None
        and all(
            m.self_attn.qkv_proj.weight.dtype == qkv_proj.weight.dtype
            and m.self_attn.qkv_proj._parameters.get("bias") is None
            for m in layers
        )
    )
    n_ranks = int(armed.mesh.size)
    small_o_rows = (
        [
            r
            for r in small_norm_rows
            if o_proj_uniform
            and pallas_all_reduce.flat_sums(armed.op_args, r, hidden)
            and rar.oproj_supported(r, hidden, n_ranks, small_cap, (k_in, hidden))
        ]
        if small_mode == "full"
        else []
    )
    small_qkv_rows = (
        [
            r
            for r in small_norm_rows
            if qkv_uniform
            and pallas_all_reduce.flat_sums(armed.op_args, r, hidden)
            and rar.qkv_supported(r, hidden, n_ranks, small_cap, (hidden, qkv_n))
        ]
        if small_mode == "full"
        else []
    )
    small_norm_test = sorted(set(small_norm_rows[:1] + small_norm_rows[-1:]))
    small_o_test = sorted(set(small_o_rows[:1] + small_o_rows[-1:]))
    small_qkv_test = sorted(set(small_qkv_rows[:1] + small_qkv_rows[-1:]))
    ops = _make_ops(
        armed,
        hidden,
        float(eps),
        lo,
        hi,
        o_plan=o_plan,
        qkv_plan=qkv_plan,
        proj_rows=(proj_kernel[0], proj_kernel[-1]) if proj_kernel else (1, 0),
        qkv_rows=(qkv_kernel[0], qkv_kernel[-1]) if qkv_kernel else (1, 0),
        small_norm_max_rows=small_norm_rows[-1] if small_norm_rows else 0,
        small_o_max_rows=small_o_rows[-1] if small_o_rows else 0,
        small_qkv_max_rows=small_qkv_rows[-1] if small_qkv_rows else 0,
    )
    ok = _selftest(
        ops,
        armed.rank,
        hidden,
        float(eps),
        test_rows,
        o_proj,
        proj_test,
        qkv_proj,
        qkv_test,
        small_norm_rows=small_norm_test,
        small_o_rows=small_o_test,
        small_qkv_rows=small_qkv_test,
    )
    torch.distributed.all_gather_object(seen, ok, group=tp.cpu_group)
    passed = {group: all(s[group] for s in seen) for group in ok}
    if not passed["base"]:
        logger.warning("MiniMax-M3 all-reduce + norm: self-test failed %s", seen)
        return 0
    rebuild = False
    if small_norm_rows and not passed["small_norm"]:
        logger.warning(
            "MiniMax-M3 all-reduce + norm: small-row fusion stays out (%s)", seen
        )
        small_norm_rows, small_o_rows, small_qkv_rows = [], [], []
        rebuild = True
    # An op whose own checks failed is left out; the rest stays armed. An op
    # with no kernel rows would only regroup the base math: left out too.
    if proj_kernel and not passed["norm_o"]:
        logger.warning("MiniMax-M3 all-reduce + norm: o_proj stays out (%s)", seen)
        proj_kernel = []
        rebuild = True
    if small_o_rows and not passed["small_norm_o"]:
        logger.warning(
            "MiniMax-M3 all-reduce + norm: small o_proj fusion stays out (%s)", seen
        )
        small_o_rows = []
        rebuild = True
    o_proj_on = bool(proj_kernel) or bool(small_o_rows)
    if qkv_kernel and not passed["stats_qkv"]:
        logger.warning("MiniMax-M3 all-reduce + norm: qkv_proj stays out (%s)", seen)
        qkv_kernel = []
        rebuild = True
    if small_qkv_rows and not passed["small_stats_qkv"]:
        logger.warning(
            "MiniMax-M3 all-reduce + norm: small qkv_proj fusion stays out (%s)", seen
        )
        small_qkv_rows = []
        rebuild = True
    qkv_on = bool(qkv_kernel) or bool(small_qkv_rows)
    if rebuild:
        ops = _make_ops(
            armed,
            hidden,
            float(eps),
            lo,
            hi,
            tag="_fb",
            o_plan=o_plan,
            qkv_plan=qkv_plan,
            proj_rows=(proj_kernel[0], proj_kernel[-1]) if proj_kernel else (1, 0),
            qkv_rows=(qkv_kernel[0], qkv_kernel[-1]) if qkv_kernel else (1, 0),
            small_norm_max_rows=small_norm_rows[-1] if small_norm_rows else 0,
            small_o_max_rows=small_o_rows[-1] if small_o_rows else 0,
            small_qkv_max_rows=small_qkv_rows[-1] if small_qkv_rows else 0,
        )
    small_o_cap = small_o_rows[-1] if small_o_rows else 0
    small_qkv_cap = small_qkv_rows[-1] if small_qkv_rows else 0
    for layer in layers:
        layer._ar_norm_ops = ops[:2]
        layer._ar_norm_proj_op = ops[2] if o_proj_on else None
        layer._ar_norm_qkv_op = ops[3] if qkv_on else None
        layer._ar_norm_small_o_max_rows = small_o_cap
        layer._ar_norm_small_qkv_max_rows = small_qkv_cap
        layer.register_buffer("_mesh_rank", armed.rank, persistent=False)
        layer.self_attn.o_proj.reduce_results = False
        owner, attr, value = _ffn_reduction_owner(layer)
        setattr(owner, attr, value)
    models[0]._ar_norm_ops = ops[:2]
    models[0].register_buffer("_mesh_rank", armed.rank, persistent=False)
    models[0].ar_norm_armed = True
    small_note = (
        f", small-row fused norm at {','.join(str(r) for r in small_norm_rows)}"
        f" (o_proj={','.join(str(r) for r in small_o_rows) or 'no'},"
        f" qkv_proj={','.join(str(r) for r in small_qkv_rows) or 'no'})"
        if small_norm_rows
        else ""
    )
    logger.info(
        "MiniMax-M3: %d decoder layers run the residual add + RMSNorm in the RH"
        " all-reduce kernel at %s rows (ar_norm_min_rows..MAX_ROWS"
        " = %d..%d), o_proj in its attention-exit call at %s rows"
        " (ar_norm_o_proj), qkv_proj in its stats call at %s rows"
        " (ar_norm_qkv)%s; self-test passed",
        len(layers),
        ",".join(str(r) for r in rows_list),
        lo,
        hi,
        ",".join(str(r) for r in proj_kernel) or "no",
        ",".join(str(r) for r in qkv_kernel) or "no",
        small_note,
    )
    return len(layers)
