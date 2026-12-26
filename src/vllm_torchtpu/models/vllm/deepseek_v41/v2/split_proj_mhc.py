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
"""DeepSeek-V4.1 split output-projection + mHC + MoE FP8 all-gather overlap.

On eligible TPU v7 prefill buckets (``t_loc >= 1536`` and divisible by 256),
splits each armed decoder layer's CSA2 output projection and shifted mHC into
two halves so the first half's MoE FP8 activation ``all_gather`` overlaps the
second half's output projection and mHC compute.

Decode buckets and ineligible prefill buckets never enter this module's op;
they run the existing upstream ``project_out``, ``shifted_post_pre_rms``, and
``fused_moe_ep`` ops unchanged.
"""

from __future__ import annotations

import logging
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import fused_moe_ep
from vllm_torchtpu.layers.adapter.fused_moe_ep import EP_AXIS_NAME

logger = logging.getLogger(__name__)

# Half-split fraction (8 / 16 = 50% / 50%) and bucket eligibility bounds.
# The alignments are kernel limits; the 1536-row minimum is not. The kernels also
# accept the halves of 1024 and 1280 rows, but the overlap was timed at 2048 rows
# only, so small buckets stay unsplit. The minimum has to stay below 2048, the
# largest bucket: Dynamo traces the row count as a range, and a bound equal to its
# maximum pins the count to one value and fails the compile.
_SPLIT_NUM = 8
_SPLIT_DENOM = 16
_MIN_SPLIT_ROWS = 1536
_SPLIT_ROW_ALIGN = 256
_SPLIT_HALF_ALIGN = 128

# Per-layer tracing handoff state between:
#   1. DeepseekV41DecoderLayer.forward (begin_layer / end_layer)
#   2. csa2_adapter.project_out (maybe_defer_project_out)
#   3. common/mhc.shifted_post_pre (pop_deferred_project_out + set_routed)
#   4. fused_moe_ep (pop_routed callback registered for armed MoE ops)
_SPLIT_STATE: dict[str, Any] = {"defer": False, "proj": None, "routed": None}
_SPLIT_PROJ_MHC_OP: Any = None


def _split_halves(t_loc: int) -> tuple[int, int]:
    """Return ``(s0, s1)`` row counts for the two halves of ``t_loc``."""
    s0 = (t_loc * _SPLIT_NUM + _SPLIT_DENOM - 1) // _SPLIT_DENOM
    s1 = (t_loc * (_SPLIT_DENOM - _SPLIT_NUM) + _SPLIT_DENOM - 1) // _SPLIT_DENOM
    return s0, s1


def _is_split_eligible(t_loc: int, s0: int, s1: int) -> bool:
    """True for a large enough bucket whose halves meet both kernels' alignment."""
    return (
        t_loc >= _MIN_SPLIT_ROWS
        and t_loc % _SPLIT_ROW_ALIGN == 0
        and s0 + s1 == t_loc
        and s0 % _SPLIT_HALF_ALIGN == 0
        and s1 % _SPLIT_HALF_ALIGN == 0
    )


def is_eligible_tokens(t_loc: int) -> bool:
    """Return True when a bucket's local token count takes the split path."""
    s0, s1 = _split_halves(t_loc)
    return _is_split_eligible(t_loc, s0, s1)


def begin_layer() -> None:
    """Arm output-projection deferral for the current decoder layer forward."""
    if _SPLIT_STATE["proj"] is not None or _SPLIT_STATE["routed"] is not None:
        raise RuntimeError("split_proj_mhc.begin_layer: stale state from prior layer")
    _SPLIT_STATE["defer"] = True


def end_layer(check_empty: bool = False) -> None:
    """Clear per-layer handoff state and optionally assert full consumption."""
    proj = _SPLIT_STATE["proj"]
    routed = _SPLIT_STATE["routed"]
    _SPLIT_STATE["defer"] = False
    _SPLIT_STATE["proj"] = None
    _SPLIT_STATE["routed"] = None
    if check_empty and (proj is not None or routed is not None):
        raise RuntimeError(
            "split_proj_mhc.end_layer: unconsumed state "
            f"proj={proj is not None} routed={routed is not None}"
        )


def maybe_defer_project_out(output, wa, sa, wb, sb):
    """Defer CSA2 output projection when armed so mHC runs it in two halves."""
    if not _SPLIT_STATE["defer"]:
        return None
    _SPLIT_STATE["defer"] = False
    placeholder = output.reshape(output.shape[0], -1)
    _SPLIT_STATE["proj"] = (placeholder, (output, wa, sa, wb, sb))
    return placeholder


def pop_deferred_project_out(x):
    """Pop deferred output-projection operands if ``x`` is the placeholder."""
    proj = _SPLIT_STATE["proj"]
    if proj is not None and x is proj[0]:
        _SPLIT_STATE["proj"] = None
        return proj[1]
    return None


def set_routed(routed) -> None:
    """Store split-gathered ``(g0, g1, rs0, rs1)`` for the layer's MoE call."""
    if _SPLIT_STATE["routed"] is not None:
        raise RuntimeError("split_proj_mhc.set_routed: previous routed unconsumed")
    _SPLIT_STATE["routed"] = routed


def pop_routed():
    """Pop the stashed ``(g0, g1, rs0, rs1)`` tuple for ``fused_moe_ep``."""
    routed = _SPLIT_STATE["routed"]
    _SPLIT_STATE["routed"] = None
    return routed


def get_split_proj_mhc_op():
    """Return the registered ``dsv41_split_proj_mhc_ag`` custom op."""
    return _SPLIT_PROJ_MHC_OP


def _split_proj_mhc_local(
    out_l: jax.Array,
    wa_r: jax.Array,
    sa_r: jax.Array,
    wb_r: jax.Array,
    sb_r: jax.Array,
    flat_l: jax.Array,
    post_l: jax.Array,
    comb_l: jax.Array,
    w_r: jax.Array,
    sc_r: jax.Array,
    b_r: jax.Array,
    pre_l: jax.Array,
    nw_r: jax.Array,
    *,
    rms_eps: float,
    pre_eps: float,
    sinkhorn_eps: float,
    post_multiplier: float,
    repeats: int,
    norm_eps: float,
    early_prep: bool,
):
    """Shard-local two-half projection + mHC + FP8 activation all-gather."""
    from vllm_torchtpu.kernels.deepseek_v41 import output_projection as op_mod
    from vllm_torchtpu.kernels.deepseek_v41.mhc import (
        shifted_post_pre_rms as mhc_mod,
    )

    t_loc, mult = pre_l.shape
    dim = flat_l.shape[1] // mult
    s0, s1 = _split_halves(t_loc)
    sa_1d = sa_r.reshape(-1)
    if not (
        _is_split_eligible(t_loc, s0, s1)
        and op_mod.is_supported(out_l, wa_r, sa_1d, wb_r, sb_r)
        and mhc_mod.is_supported_shape(t_loc, mult, dim)
        and out_l.shape[0] >= t_loc
    ):
        raise ValueError(
            f"dsv41_split_proj_mhc_ag requires eligible v7 prefill shape; "
            f"got t={t_loc} out={out_l.shape} mult={mult} dim={dim}"
        )
    mhc_kw = dict(
        rms_eps=rms_eps,
        hc_pre_eps=pre_eps,
        hc_sinkhorn_eps=sinkhorn_eps,
        hc_post_mult_value=post_multiplier,
        sinkhorn_repeat=repeats,
        norm_weight=nw_r,
        norm_eps=norm_eps,
        early_prep=early_prep,
        return_fp8=True,
    )
    po0 = op_mod.fused_output_projection(
        out_l, wa_r, sa_1d, wb_r, sb_r, row_start=0, row_count=s0
    ).astype(flat_l.dtype)
    carry, q0, rs0 = mhc_mod.shifted_post_pre_rms(
        po0,
        flat_l,
        post_l,
        comb_l,
        w_r,
        sc_r,
        b_r,
        pre_l,
        row_start=0,
        row_count=s0,
        return_raw_carry=True,
        **mhc_kw,
    )
    g0 = jax.lax.all_gather(
        q0.reshape(s0, dim // 128, 128), EP_AXIS_NAME, axis=0, tiled=True
    )
    po1 = op_mod.fused_output_projection(
        out_l, wa_r, sa_1d, wb_r, sb_r, row_start=s0, row_count=s1
    ).astype(flat_l.dtype)
    fn_l, np_l, nc_l, val_l, npr_l, q1, rs1 = mhc_mod.shifted_post_pre_rms(
        po1,
        flat_l,
        post_l,
        comb_l,
        w_r,
        sc_r,
        b_r,
        pre_l,
        row_start=s0,
        row_count=s1,
        out_buffers_in=carry,
        **mhc_kw,
    )
    # Keep g0's all-gather overlapping po1 + half-2 mHC and prevent XLA from
    # coalescing or hoisting g1 ahead of g0's completion.
    g0, q1 = jax.lax.optimization_barrier((g0, q1))
    g1 = jax.lax.all_gather(
        q1.reshape(s1, dim // 128, 128), EP_AXIS_NAME, axis=0, tiled=True
    )
    return (
        fn_l,
        np_l,
        nc_l,
        val_l,
        npr_l,
        jax.lax.bitcast_convert_type(g0, jnp.uint8),
        jax.lax.bitcast_convert_type(g1, jnp.uint8),
        rs0,
        rs1,
    )


def get_or_build_split_proj_mhc_op(mesh):
    """Build and cache the ``pallas::dsv41_split_proj_mhc_ag`` custom op."""
    global _SPLIT_PROJ_MHC_OP
    if _SPLIT_PROJ_MHC_OP is not None:
        return _SPLIT_PROJ_MHC_OP

    ep = int(mesh.shape[EP_AXIS_NAME])
    p = PartitionSpec(EP_AXIS_NAME)
    r = PartitionSpec()
    in_sp = (p, r, r, r, r, p, p, p, r, r, r, p, r)

    def _split_fn(
        output: jax.Array,
        wa: jax.Array,
        sa: jax.Array,
        wb: jax.Array,
        sb: jax.Array,
        flat: jax.Array,
        post: jax.Array,
        comb: jax.Array,
        weight: jax.Array,
        scale: jax.Array,
        base: jax.Array,
        pre: jax.Array,
        norm_weight: jax.Array,
        rms_eps: float,
        pre_eps: float,
        sinkhorn_eps: float,
        post_multiplier: float,
        repeats: int,
        norm_eps: float,
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        early_prep = envs.TPU_DEEPSEEK_V41_MHC_EARLY_PREP

        def _local(*args):
            return _split_proj_mhc_local(
                *args,
                rms_eps=rms_eps,
                pre_eps=pre_eps,
                sinkhorn_eps=sinkhorn_eps,
                post_multiplier=post_multiplier,
                repeats=repeats,
                norm_eps=norm_eps,
                early_prep=early_prep,
            )

        return jax.shard_map(
            _local, mesh=mesh, in_specs=in_sp, out_specs=(p,) * 9, check_vma=False
        )(
            output,
            wa,
            sa,
            wb,
            sb,
            flat,
            post,
            comb,
            weight,
            scale,
            base,
            pre,
            norm_weight,
        )

    op = jax_op(
        "pallas::dsv41_split_proj_mhc_ag",
        _split_fn,
        mesh=mesh,
        input_partition_specs=in_sp + (None,) * 6,
        output_partition_specs=(p,) * 9,
    )

    def _fake(
        output, wa, sa, wb, sb, flat, post, comb, weight, scale, base, pre, *args
    ):
        tokens, mult = pre.shape
        dim = flat.shape[1] // mult
        s0, s1 = _split_halves(tokens)
        return (
            torch.empty_like(flat),
            scale.new_empty((tokens, mult, 1)),
            scale.new_empty((tokens, mult, mult)),
            flat.new_empty((tokens, dim)),
            scale.new_empty((tokens, mult)),
            flat.new_empty((ep * s0, dim // 128, 128), dtype=torch.uint8),
            flat.new_empty((ep * s1, dim // 128, 128), dtype=torch.uint8),
            flat.new_empty((s0, 1), dtype=torch.float32),
            flat.new_empty((s1, 1), dtype=torch.float32),
        )

    op.register_fake(_fake)
    _SPLIT_PROJ_MHC_OP = op
    logger.info(
        "Built split_proj_mhc_ag op | ep=%d split_num=%d/%d",
        ep,
        _SPLIT_NUM,
        _SPLIT_DENOM,
    )
    return op


def _kernel_envelope_problem(layer: Any) -> str | None:
    """Why the split kernels cannot run this layer, or None if they can.

    Asks the kernels' own admission checks at the smallest split bucket, so a
    change to either envelope reaches the arming decision too.
    """
    from vllm_torchtpu.kernels.deepseek_v41 import output_projection as op_mod
    from vllm_torchtpu.kernels.deepseek_v41.mhc import (
        shifted_post_pre_rms as mhc_mod,
    )

    if layer.use_sequence_parallel or layer.fuse_mhc_all_reduce:
        return "sequence parallelism or a fused mHC all-reduce is on"
    attn = layer.attn
    if not (attn._csa2 and attn._fused_wo_b):
        return "the layer does not use the fused CSA2 output projection"
    if not mhc_mod.is_supported_shape(
        _MIN_SPLIT_ROWS, layer.hc_mult, layer.hidden_size
    ):
        return f"mHC shape mult={layer.hc_mult} dim={layer.hidden_size}"
    weights: list[Any] = [
        getattr(proj, name, None)
        for proj in (attn.wo_a, attn.wo_b)
        for name in ("weight", "weight_scale")
    ]
    if not all(isinstance(w, torch.Tensor) for w in weights):
        return "an output projection weight or scale is missing"
    wa, sa, wb, sb = weights
    dtypes = {torch.float8_e4m3fn: jnp.float8_e4m3fn, torch.float32: jnp.float32}
    if any(w.dtype not in dtypes for w in weights):
        return "output projection weights are not FP8 with FP32 scales"
    # The op flattens wo_a's scale before it reaches the kernel.
    shapes = (tuple(wa.shape), (sa.numel(),), tuple(wb.shape), tuple(sb.shape))
    x = jax.ShapeDtypeStruct(
        (_MIN_SPLIT_ROWS, attn.n_local_heads, attn.head_dim), jnp.bfloat16
    )
    specs: list[Any] = [
        jax.ShapeDtypeStruct(shape, dtypes[w.dtype])
        for shape, w in zip(shapes, weights, strict=True)
    ]
    if not op_mod.is_supported(cast(Any, x), *specs):
        return "the output projection kernel does not support this chip or shape"
    return None


def try_arm_layer(layer: Any) -> str | None:
    """Arm split projection+mHC+all-gather overlap on one DSv4.1 decoder layer.

    Must be called outside ``torch.compile`` after weight loading completes.
    Returns None once armed. Otherwise returns the reason, and the layer keeps
    the upstream path: its shapes, chip version or MoE configuration (such as
    dynamic EPLB) fall outside the split kernels' envelope.
    """
    problem = _kernel_envelope_problem(layer)
    if problem is not None:
        return problem
    ffn = getattr(layer, "ffn", None)
    experts = getattr(ffn, "experts", None)
    routed_experts = getattr(experts, "routed_experts", None)
    quant_method = getattr(routed_experts, "quant_method", None)
    if quant_method is None:
        return "the layer has no routed experts"
    mesh = fused_moe_ep.arm_split_routed_op(quant_method, pop_routed=pop_routed)
    if mesh is None:
        return "the MoE op has no split form (dynamic EPLB or another MoE kernel)"
    get_or_build_split_proj_mhc_op(mesh)
    return None
