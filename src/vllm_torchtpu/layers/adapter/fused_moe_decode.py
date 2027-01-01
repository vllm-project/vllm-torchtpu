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
"""Serve a MoE layer's decode steps with the fused MoE decode kernel.

Under MoE tensor parallelism vLLM computes the shared expert separately, adds
it to the routed output and all-reduces the sum. Expert parallelism with TP
attention (DP 1) ends the same way, so its layers are served too, each rank
with its own expert range. With ``FUSED_MOE_DECODE_KERNEL=1`` an eligible
layer runs ``fused_moe_decode`` under shard_map over the mesh for up to
``FUSED_MOE_DECODE_KERNEL_MAX_TOKENS`` tokens: shared + routed experts and the
all-reduce in one Pallas call per rank.

Arming happens once after the model is loaded (``arm_fused_moe_decode``), when
the shared expert's linears have their final FP8 per-channel layout, in one of
two ways:

- Decode steps only (the target model). The runner keeps its shared expert,
  routed scale and all-reduce, and ``VllmMoERunner.forward`` (in
  ``layers/adapter/custom_ops/moe_runner.py``) hands a step of at most the
  token cap to ``fused_moe_decode_forward``. The branch is on the token count,
  so the backbone warmup traces each side once (``compilation.shape_variants``)
  and every larger step compiles to the program the kernel-off server runs.
  Every tensor the kernel side reads is a parameter or buffer of the layer, so
  both traces take the same graph inputs.
- Every step (the drafter, whose compile traces one path). The runner is told
  it has no shared expert (the kernel owns it), and
  ``MoERunner._fused_output_is_reduced`` reports True, so vLLM issues neither
  the shared MLP nor any all-reduce. Above the token cap the same exported
  program computes what the runner would have with the kernel off: the
  regular GMM MoE (``fused_moe_func``, as the GMM custom op calls it), the
  shared expert and one all-reduce of their sum.

Two shared-expert conventions are served, each as vLLM's MoERunner computes it
with the kernel off: a shared expert gated by sigmoid(x . w_g) (Qwen3.5,
``expert_gate``) or an ungated one (GLM-5.2's ``DeepseekV2MLP``, or GLM-5.3's
``Glm5NextMLP`` with the ``swiglu_limit`` of its clamped SwiGLU). Routed
experts on the clamped SwiGLU GMM activation (``silu_and_mul_with_clamp``) are
served when the shared expert clamps at the same limit. A
``runner.routed_scaling_factor`` (GLM-5.2: 2.5) scales the ROUTED output only,
before the shared output is added (``_maybe_apply_routed_scale_to_output``);
the op applies it the same way. Every-step arming sets the runner's factor to
1.0, since the runner would otherwise scale the op's shared + routed sum;
decode-steps arming keeps it for the runner's own steps, and
``fused_moe_decode_forward`` returns the op's output unscaled.

Every rank must arm the same layers: the kernel's collectives start at entry,
and a rank serving a layer with the GMM path leaves its peers waiting. Arming
compares a signature across the EP group and raises on any mismatch.
"""

import functools
import time
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

import vllm_torchtpu.envs as envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME, build_ep_mesh, ep_mesh_index
from vllm_torchtpu.distributed.row_chunked_all_reduce import row_chunks
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    ROUTED_MAX_ROWS,
    fused_moe_decode_routed,
    plan_weight_ring,
    replica_holder_block,
    replica_source_block,
    vmem_bytes,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode as _kernel_body,
)
from vllm_torchtpu.kernels.megablox.gmm_v2 import SILU_AND_MUL_CLAMP_LIMIT
from vllm_torchtpu.layers.adapter import moe_routing, token_padding
from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    fused_moe_func_with_replicas,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Every-step arming: the op apply_monolithic calls, and the runner's mark.
FUSED_MOE_DECODE_OP_ATTR = "_fused_moe_decode_op"
_RUNNER_ARMED_ATTR = "_fused_moe_decode_armed"
# Decode-steps arming: the op fused_moe_decode_forward calls, and the runner's
# token cap.
_DECODE_STEPS_OP_ATTR = "_fused_moe_decode_steps_op"
_RUNNER_MAX_TOKENS_ATTR = "_fused_moe_decode_max_tokens"
# defer_gmm_reduce's request, and the token cap above which an every-step op
# armed on it returns the GMM path's output TP-partial.
_RUNNER_DEFER_GMM_REDUCE_ATTR = "_fused_moe_decode_defer_gmm_reduce"
_RUNNER_GMM_PARTIAL_ABOVE_ATTR = "_fused_moe_decode_gmm_partial_above"
# Such a layer's op that all-reduces every step, for traces that cannot branch
# on the token count (vLLM's memory-profiling run compiles one outside the
# backbone warmup).
_REDUCED_OP_ATTR = "_fused_moe_decode_reduced_op"
# The shared expert's tensors become non-persistent buffers of the routed layer,
# so they stay module state Dynamo traces like any weight (a tensor reached
# through a plain attribute makes traces of the same graph disagree on inputs).
_SHARED_BUFFERS = (
    "_fmd_w1s",
    "_fmd_s1s",
    "_fmd_w2s",
    "_fmd_s2s",
    "_fmd_wg",
)
# Replica slots of a layer armed with FUSED_MOE_DECODE_REPLICAS, as buffers of
# the routed layer for the same reason. They are copies made at arming: a
# weight update after load would leave them stale.
_REPLICA_BUFFERS = ("_fmd_rw1", "_fmd_rw2", "_fmd_rw1s", "_fmd_rw2s")
# A layer whose op routes in the kernel: its routing (scoring function, top-k,
# renormalize, routed_scaling_factor) on the quant method, and its correction
# bias (zeros for none) as an f32 buffer of the routed layer, copied at arming
# (a weight update after load would leave it stale, as the replica slots).
_ROUTE_ATTR = "_fused_moe_decode_route"
_ROUTE_BIAS_BUFFER = "_fmd_bias"
# A target-model layer that routes in the kernel also reads the runner's
# token-padding mask, which describes the target's rows (a drafter's forward
# has its own).
_PADDING_ATTR = "_fused_moe_decode_reads_padding"
# Rows the in-kernel router takes; larger steps up to the token cap route in
# XLA.
_ROUTE_IN_KERNEL_MAX_ROWS = ROUTED_MAX_ROWS

# One exported program per distinct closure; the mesh never enters a traced
# frame (ops are built at arming time and only looked up in forward).
_OPS: dict[tuple, Any] = {}
# Per rank [[mesh index, first global expert]]: the kernel addresses peers by
# mesh index, and the expert range follows vLLM's EP placement, which is not
# tied to mesh order.
_RANK_BUFFER: Any = None
_RANK_BUFFER_START = 0
_RANK_BUFFER_INDEX: int | None = None


def fused_moe_decode_supported(quant_method: Any) -> bool:
    """Whether apply_monolithic serves this layer with the op (every-step
    arming)."""
    return getattr(quant_method, FUSED_MOE_DECODE_OP_ATTR, None) is not None


def fused_moe_decode_serves(runner: Any, x: torch.Tensor) -> bool:
    """Whether the kernel serves this step of a layer armed for decode steps:
    at most its token cap, in a trace that may branch on the token count."""
    max_tokens = getattr(runner, _RUNNER_MAX_TOKENS_ATTR, None)
    return (
        max_tokens is not None
        and shape_variants.can_branch_on_token_count()
        and x.shape[0] <= max_tokens
    )


def defer_gmm_reduce(runner: Any) -> None:
    """Ask that `runner`'s layer, if armed for every step, return its steps
    above the token cap TP-partial: its caller all-reduces them (beside what
    consumes them). Decode steps stay reduced in the kernel. Before arming."""
    object.__setattr__(runner, _RUNNER_DEFER_GMM_REDUCE_ATTR, True)


def gmm_output_is_partial(runner: Any, x: torch.Tensor) -> bool:
    """Whether `runner`'s output for `x` is TP-partial (`defer_gmm_reduce`,
    armed for every step, above the token cap). Never in a trace that cannot
    branch on the token count: `fused_moe_decode` then runs the layer's
    all-reducing op."""
    max_tokens = getattr(runner, _RUNNER_GMM_PARTIAL_ABOVE_ATTR, None)
    if max_tokens is None or not shape_variants.can_branch_on_token_count():
        return False
    return x.shape[0] > max_tokens


def _gmm_layer(
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    tw,
    ti,
    start,
    *,
    topk,
    shared_gated,
    routed_scale,
    swiglu_limit,
    reduce=True,
    replica_weights=None,
    n_ranks=0,
):
    """Above the cap: the layer as the runner computes it with the kernel off,
    shared expert + routed GMM MoE (scaled by routed_scale), all-reduced. Per
    rank, inside shard_map. With replica_weights (the kernel's replica slots
    over n_ranks expert blocks), the routed GMM MoE balances each step's
    routes over every replicated expert's two holders."""
    activation = "silu" if swiglu_limit is None else "silu_and_mul_with_clamp"
    # A TP-partial output is all-reduced by the caller in the row chunks of
    # `row_chunked_all_reduce.row_chunks` on an output of x's width and dtype
    # (the routed blocks and the shared + routed sums come per chunk).
    tokens = x.shape[0]
    chunks = 1 if reduce else row_chunks(tokens, x.shape[1] * x.dtype.itemsize)
    common = dict(
        topk=topk,
        activation=activation,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        skip_padded_tokens=envs.TPU_MOE_SKIP_PADDED_TOKENS,
    )
    if replica_weights is not None and start is not None:
        routed = fused_moe_func_with_replicas(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            tw,
            ti,
            start,
            tuple(replica_weights),
            replica_blocks=n_ranks,
            row_splits=chunks,
            **common,
        )
    else:
        routed = fused_moe_func(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            None,
            None,
            tw,
            ti,
            jnp.zeros((), jnp.int32) if start is None else start,
            use_ep=start is not None,
            rhs_quant_dtype=None,
            **common,
        )
    # The routed output's rows of each chunk.
    routed = routed if isinstance(routed, tuple) else tuple(jnp.split(routed, chunks))

    # Qwen2MoeMLP.forward: FP8 gate_up / down linears, SiluAndMul, and the
    # sigmoid of the replicated expert_gate linear (DeepseekV2MLP: no gate).
    i_s = shared_w2.shape[0]
    gate_up = _quantized_matmul_jax(x, shared_w1, shared_w1_scale.reshape(-1))
    gate, up = gate_up[:, :i_s], gate_up[:, i_s:]
    if swiglu_limit is None:
        act = jax.nn.silu(gate) * up
    else:
        # As GLM-5.3's shared expert rounds it (glm5_next _clamped_swiglu_jax):
        # SiLU in f32, rounded once to the activation dtype.
        gate = jnp.minimum(gate, swiglu_limit)
        up = jnp.clip(up, -swiglu_limit, swiglu_limit)
        act = jax.nn.silu(gate.astype(jnp.float32)).astype(gate.dtype) * up

    def shared_plus_routed(rows: slice, routed: jax.Array) -> jax.Array:
        """Shared + routed output of `rows`, given the routed output there."""
        if routed_scale != 1.0:
            routed = routed * routed_scale
        shared = _quantized_matmul_jax(
            act[rows], shared_w2, shared_w2_scale.reshape(-1)
        )
        if shared_gated:
            gate_logit = jnp.dot(
                x[rows], shared_gate_weight.reshape(-1, 1).astype(x.dtype)
            )
            shared = jax.nn.sigmoid(gate_logit) * shared
        return shared + routed

    if chunks == 1:
        out = shared_plus_routed(slice(None), routed[0])
        return jax.lax.psum(out, EP_AXIS_NAME) if reduce else out
    # Each chunk's routed rows (post-processed by their own op, see
    # `ragged_gather_reduce_v2`), down projection and sum are its own ops, so
    # that chunk's reduction starts once they are done and the later chunks'
    # run beside it; the caller's split of the concatenation into those
    # chunks is then no copy. The quantization is per row, so the values are
    # the same.
    step = tokens // chunks
    return jnp.concatenate(
        [
            shared_plus_routed(slice(k * step, (k + 1) * step), part)
            for k, part in enumerate(routed)
        ]
    )


def _layer(
    rank,
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    tw,
    ti,
    *,
    n_ranks,
    topk,
    expert_parallel,
    max_tokens,
    shared_gated=True,
    routed_scale=1.0,
    swiglu_limit=None,
    replica_weights=None,
    route=None,
    scores=None,
    score_bias=None,
    padding=None,
    gmm_reduce=True,
):
    """Per-rank body of the op: the kernel up to `max_tokens`, GMM MoE above
    (all-reduced unless not `gmm_reduce`).
    An ungated layer still passes its placeholder shared_gate_weight operand
    (fixed op arity); shared_gated=False ignores it. replica_weights: the
    replica slots, which the kernel and the GMM MoE both balance over. route:
    (topk, renormalize, route_scale) when the kernel routes from `scores` and
    `score_bias` itself, up to _ROUTE_IN_KERNEL_MAX_ROWS rows; tw and ti then
    serve the larger steps only. padding: the token-padding mask (bool, True
    on a padding row, at least as long as the step) with `route`: in the
    kernel's steps a padding row routes nowhere, so the experts only padding
    rows pick are neither streamed nor counted in the replica balance."""
    start = rank[0, 1] if expert_parallel else None
    if x.shape[0] > max_tokens:
        return _gmm_layer(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            shared_gate_weight,
            tw,
            ti,
            start,
            topk=topk,
            shared_gated=shared_gated,
            routed_scale=routed_scale,
            swiglu_limit=swiglu_limit,
            reduce=gmm_reduce,
            replica_weights=replica_weights,
            n_ranks=n_ranks,
        )
    # Trace-time, once per token bucket: the evidence that the kernel serves
    # this shape, and in which mode (the kernel's name carries it too).
    ib, nb = plan_weight_ring(
        x.shape[0] + (-x.shape[0]) % 16,
        x.shape[1],
        w2.shape[1],
        shared_w2.shape[0],
        w2.shape[0] + (0 if replica_weights is None else replica_weights[0].shape[0]),
        n_ranks,
        w1.dtype,
    )
    routed = (
        route is not None
        and x.shape[0] + (-x.shape[0]) % 16 <= _ROUTE_IN_KERNEL_MAX_ROWS
    )
    if padding is not None:
        # A zero route weight is a route the kernel skips; a zero score is
        # the routed kernel's zero weight.
        live = jnp.logical_not(padding[: x.shape[0], None])
        if routed:
            scores = jnp.where(live, scores, jnp.zeros_like(scores))
        else:
            tw = jnp.where(live, tw, jnp.zeros_like(tw))
    logger.info(
        "Fused MoE decode kernel traced for %d tokens (%s, ring %d, routing in %s)",
        x.shape[0],
        "whole experts" if ib is None else f"blocked ib={ib}",
        nb,
        "the kernel" if routed else "XLA",
    )
    if routed:
        topk_, renormalize, route_scale = route
        return fused_moe_decode_routed(
            rank[0, :1],
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            shared_w1,
            shared_w1_scale.reshape(1, -1),
            shared_w2,
            shared_w2_scale.reshape(1, -1),
            scores,
            score_bias,
            topk=topk_,
            renormalize=renormalize,
            n_ranks=n_ranks,
            expert_start=start,
            route_scale=route_scale,
            routed_scale=routed_scale,
            swiglu_limit=swiglu_limit,
            replica_weights=replica_weights,
        )
    return _kernel_body(
        rank[0, :1],
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale.reshape(1, -1),
        shared_w2,
        shared_w2_scale.reshape(1, -1),
        shared_gate_weight.reshape(-1, 1) if shared_gated else None,
        tw,
        ti,
        n_ranks=n_ranks,
        expert_start=start,
        routed_scale=routed_scale,
        swiglu_limit=swiglu_limit,
        replica_weights=replica_weights,
    )


def _build_op(
    mesh,
    n_ranks: int,
    topk: int,
    expert_parallel: bool,
    max_tokens: int,
    shared_gated: bool = True,
    routed_scale: float = 1.0,
    swiglu_limit: float | None = None,
    replicas: bool = False,
    route: tuple[int, bool, float] | None = None,
    gmm_reduce: bool = True,
    padding: bool = False,
):
    """replicas: the op takes the layer's replica slots (w1, w2, w1 scale,
    w2 scale, each [R, ...]) as four more per-rank operands. route: (topk,
    renormalize, route_scale): the op also takes the router's scores [T, nE]
    f32 and correction bias [nE] f32, replicated, last, and decode steps
    route in the kernel (see _layer); with `padding`, then the token-padding
    mask, replicated. gmm_reduce=False: steps above the token cap come out
    TP-partial (`defer_gmm_reduce`)."""
    key = (
        id(mesh),
        n_ranks,
        topk,
        expert_parallel,
        max_tokens,
        shared_gated,
        routed_scale,
        swiglu_limit,
        replicas,
        route,
        gmm_reduce,
        padding,
    )
    op = _OPS.get(key)
    if op is not None:
        return op
    spec = PartitionSpec(EP_AXIS_NAME)
    local = functools.partial(
        _layer,
        n_ranks=n_ranks,
        topk=topk,
        expert_parallel=expert_parallel,
        max_tokens=max_tokens,
        shared_gated=shared_gated,
        routed_scale=routed_scale,
        swiglu_limit=swiglu_limit,
        route=route,
        gmm_reduce=gmm_reduce,
    )

    specs = (
        (spec,) * 9
        + (PartitionSpec(), spec, spec, spec)
        + (spec,) * (4 * replicas)
        + (PartitionSpec(),) * ((2 + padding) * (route is not None))
    )

    def per_rank(*a):
        # (13 operands, rank last) [+ 4 replica slot arrays]
        # [+ scores, bias, padding mask]
        rank = a[12]
        repl = tuple(a[13 : 13 + 4 * replicas]) or None
        routing = (*a[13 + 4 * replicas :], None, None, None)
        return local(
            rank,
            *a[:12],
            replica_weights=repl,
            scores=routing[0],
            score_bias=routing[1],
            padding=routing[2],
        )

    def run(*operands):
        body = jax.shard_map(
            per_rank, mesh=mesh, in_specs=specs, out_specs=spec, check_vma=False
        )
        operands = list(operands)
        operands[11] = operands[11].astype(jnp.int32)
        return body(*operands)

    assert route is None or replicas, "in-kernel routing needs replica slots"
    if route is not None and padding:
        # Same operands as the replica op below, then the routing's two and
        # the token-padding mask.

        def fn(
            x: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            shared_w1: jax.Array,
            shared_w1_scale: jax.Array,
            shared_w2: jax.Array,
            shared_w2_scale: jax.Array,
            shared_gate_weight: jax.Array,
            tw: jax.Array,
            ti: jax.Array,
            rank: jax.Array,
            replica_w1: jax.Array,
            replica_w2: jax.Array,
            replica_w1_scale: jax.Array,
            replica_w2_scale: jax.Array,
            scores: jax.Array,
            score_bias: jax.Array,
            padding_mask: jax.Array,
        ) -> jax.Array:
            return run(
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                shared_w1,
                shared_w1_scale,
                shared_w2,
                shared_w2_scale,
                shared_gate_weight,
                tw,
                ti,
                rank,
                replica_w1,
                replica_w2,
                replica_w1_scale,
                replica_w2_scale,
                scores,
                score_bias,
                padding_mask,
            )

    elif route is not None:
        # Same operands as the replica op below, then the routing's two.

        def fn(
            x: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            shared_w1: jax.Array,
            shared_w1_scale: jax.Array,
            shared_w2: jax.Array,
            shared_w2_scale: jax.Array,
            shared_gate_weight: jax.Array,
            tw: jax.Array,
            ti: jax.Array,
            rank: jax.Array,
            replica_w1: jax.Array,
            replica_w2: jax.Array,
            replica_w1_scale: jax.Array,
            replica_w2_scale: jax.Array,
            scores: jax.Array,
            score_bias: jax.Array,
        ) -> jax.Array:
            return run(
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                shared_w1,
                shared_w1_scale,
                shared_w2,
                shared_w2_scale,
                shared_gate_weight,
                tw,
                ti,
                rank,
                replica_w1,
                replica_w2,
                replica_w1_scale,
                replica_w2_scale,
                scores,
                score_bias,
            )

    # torch_tpu infers static arguments from annotations: every operand is a
    # jax.Array. Per-rank operands are sharded on axis 0; the gate is replicated.
    elif not replicas:

        def fn(
            x: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            shared_w1: jax.Array,
            shared_w1_scale: jax.Array,
            shared_w2: jax.Array,
            shared_w2_scale: jax.Array,
            shared_gate_weight: jax.Array,
            tw: jax.Array,
            ti: jax.Array,
            rank: jax.Array,
        ) -> jax.Array:
            return run(
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                shared_w1,
                shared_w1_scale,
                shared_w2,
                shared_w2_scale,
                shared_gate_weight,
                tw,
                ti,
                rank,
            )

    else:

        def fn(
            x: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            shared_w1: jax.Array,
            shared_w1_scale: jax.Array,
            shared_w2: jax.Array,
            shared_w2_scale: jax.Array,
            shared_gate_weight: jax.Array,
            tw: jax.Array,
            ti: jax.Array,
            rank: jax.Array,
            replica_w1: jax.Array,
            replica_w2: jax.Array,
            replica_w1_scale: jax.Array,
            replica_w2_scale: jax.Array,
        ) -> jax.Array:
            return run(
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                shared_w1,
                shared_w1_scale,
                shared_w2,
                shared_w2_scale,
                shared_gate_weight,
                tw,
                ti,
                rank,
                replica_w1,
                replica_w2,
                replica_w1_scale,
                replica_w2_scale,
            )

    name = "pallas::fused_moe_decode" + (f"_{len(_OPS)}" if _OPS else "")
    # torch_tpu types the partition specs as tuples of axis names, but takes
    # (and fused_moe_ep passes) jax PartitionSpecs.
    # pyrefly: ignore[no-matching-overload]
    op = jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=spec,
    )

    def _fake(x, *_args, **_kwargs):
        return torch.empty_like(x)

    op.register_fake(_fake)
    _OPS[key] = op
    return op


def _build_decode_steps_op(
    mesh,
    n_ranks: int,
    topk: int,
    max_tokens: int,
    shared_gated: bool,
    routed_scale: float,
    swiglu_limit: float | None,
    mesh_index_by_block: tuple[int, ...],
):
    """The op of an EP layer armed for decode steps. Its operands are the
    tensors the kernel-off path reads (see fused_moe_decode_forward): the gate
    weight only when the shared expert is gated, and, in place of a rank
    buffer, the layer's 0-d experts_start (each rank's own value, under a
    replicated spec since it has no axis to shard); the rank's mesh index is
    that of its expert block, mesh_index_by_block[experts_start // E]."""
    key = (
        "decode_steps",
        id(mesh),
        n_ranks,
        topk,
        max_tokens,
        shared_gated,
        routed_scale,
        swiglu_limit,
        mesh_index_by_block,
    )
    op = _OPS.get(key)
    if op is not None:
        return op
    spec = PartitionSpec(EP_AXIS_NAME)

    def per_rank(start, x, w1, w2, w1s, w2s, sw1, sw1s, sw2, sw2s, gate, tw, ti):
        first = start.reshape(()).astype(jnp.int32)
        index = jnp.asarray(mesh_index_by_block, jnp.int32)[first // w2.shape[0]]
        return _layer(
            jnp.stack([index, first]).reshape(1, 2),
            x,
            w1,
            w2,
            w1s,
            w2s,
            sw1,
            sw1s,
            sw2,
            sw2s,
            gate,
            tw,
            ti,
            n_ranks=n_ranks,
            topk=topk,
            expert_parallel=True,
            max_tokens=max_tokens,
            shared_gated=shared_gated,
            routed_scale=routed_scale,
            swiglu_limit=swiglu_limit,
        )

    # torch_tpu infers static arguments from annotations: every operand is a
    # jax.Array. Per-rank operands are sharded on axis 0; the gate is replicated.
    if shared_gated:
        # experts_start has no axis to shard: each rank passes its own value
        # under a replicated spec, and the body only reads it.
        specs = (spec,) * 9 + (PartitionSpec(), spec, spec, PartitionSpec())

        def fn(
            x: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            shared_w1: jax.Array,
            shared_w1_scale: jax.Array,
            shared_w2: jax.Array,
            shared_w2_scale: jax.Array,
            shared_gate_weight: jax.Array,
            tw: jax.Array,
            ti: jax.Array,
            experts_start: jax.Array,
        ) -> jax.Array:
            body = jax.shard_map(
                lambda *a: per_rank(a[-1], *a[:-1]),
                mesh=mesh,
                in_specs=specs,
                out_specs=spec,
                check_vma=False,
            )
            return body(
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                shared_w1,
                shared_w1_scale,
                shared_w2,
                shared_w2_scale,
                shared_gate_weight,
                tw,
                ti.astype(jnp.int32),
                experts_start,
            )

    else:
        specs = (spec,) * 11 + (PartitionSpec(),)

        def fn(
            x: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            shared_w1: jax.Array,
            shared_w1_scale: jax.Array,
            shared_w2: jax.Array,
            shared_w2_scale: jax.Array,
            tw: jax.Array,
            ti: jax.Array,
            experts_start: jax.Array,
        ) -> jax.Array:
            body = jax.shard_map(
                lambda *a: per_rank(a[-1], *a[:9], None, *a[9:-1]),
                mesh=mesh,
                in_specs=specs,
                out_specs=spec,
                check_vma=False,
            )
            return body(
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                shared_w1,
                shared_w1_scale,
                shared_w2,
                shared_w2_scale,
                tw,
                ti.astype(jnp.int32),
                experts_start,
            )

    name = "pallas::fused_moe_decode" + (f"_{len(_OPS)}" if _OPS else "")
    # pyrefly: ignore[no-matching-overload]
    op = jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=spec,
    )

    def _fake(x, *_args, **_kwargs):
        return torch.empty_like(x)

    op.register_fake(_fake)
    _OPS[key] = op
    return op


def _shared_mlp_is_ungated_silu(mlp) -> bool:
    """A shared expert with no gate of its own: gate_up -> SiluAndMul -> down
    (vLLM's DeepseekV2MLP, GLM-5.2's shared expert), nothing else in forward."""
    from vllm.model_executor.layers.activation import SiluAndMul

    return (
        type(mlp).__name__ == "DeepseekV2MLP"
        and isinstance(getattr(mlp, "act_fn", None), SiluAndMul)
        and getattr(mlp, "expert_gate", None) is None
    )


def _shared_mlp_swiglu_limit(mlp) -> float | None:
    """The clamp limit L of an ungated shared expert known to compute gate_up ->
    SiLU(min(gate, L)) * clip(up, -L, L) -> down and nothing else (GLM-5.3's
    Glm5NextMLP, L its ``swiglu_limit``). None for any other MLP."""
    if type(mlp).__name__ != "Glm5NextMLP":
        return None
    limit = getattr(mlp, "swiglu_limit", None)
    if limit is None or getattr(mlp, "expert_gate", None) is not None:
        return None
    return float(limit)


def _shared_slice(runner, swiglu_limit: float | None = None) -> tuple | None:
    """This rank's shared-expert tensors in the kernel's layout, or None. The
    last entry, the gate weight, is None for an ungated shared expert. The
    shared expert must apply the routed experts' activation: SwiGLU clamped at
    ``swiglu_limit``, or plain SwiGLU when it is None."""
    shared = getattr(runner, "_shared_experts", None)
    mlp = getattr(shared, "_layer", None)
    if mlp is None:
        return None
    gate_up = getattr(mlp, "gate_up_proj", None)
    down = getattr(mlp, "down_proj", None)
    gate = getattr(mlp, "expert_gate", None)
    if gate_up is None or down is None:
        return None
    if swiglu_limit is None:
        if gate is None and not _shared_mlp_is_ungated_silu(mlp):
            return None
    elif _shared_mlp_swiglu_limit(mlp) != swiglu_limit:
        return None
    shared_w1, shared_w1_scale = (
        getattr(gate_up, "weight", None),
        getattr(gate_up, "weight_scale", None),
    )
    shared_w2, shared_w2_scale = (
        getattr(down, "weight", None),
        getattr(down, "weight_scale", None),
    )
    if (
        shared_w1 is None
        or shared_w1_scale is None
        or shared_w2 is None
        or shared_w2_scale is None
    ):
        return None
    # Per-channel FP8 linears are stored K-major ([in, out]) with a 1-D scale.
    if (
        shared_w1_scale.dim() != 1
        or shared_w2_scale.dim() != 1
        or shared_w1.dtype != torch.float8_e4m3fn
    ):
        return None
    shared_gate_weight = None if gate is None else getattr(gate, "weight", None)
    if gate is not None and (
        shared_gate_weight is None
        or getattr(gate, "bias", None) is not None
        or shared_gate_weight.dim() != 2
        or shared_gate_weight.shape[0] != 1
    ):
        return None
    # Hand over the parameters themselves, never torch views of them: a view
    # passed to the op is re-materialized by an eager as_strided program on
    # every call (measured: one per layer per step, ~48 us of host dispatch
    # each). The kernel's [1, N] / [H, 1] shapes are made inside the program.
    return (
        shared_w1.data,
        shared_w1_scale.data,
        shared_w2.data,
        shared_w2_scale.data,
        None if shared_gate_weight is None else shared_gate_weight.data,
    )


def _admit(runner, n_ranks: int) -> tuple[tuple, bool, float, float | None] | None:
    """(shared-expert tensors, expert_parallel, routed scale, SwiGLU clamp
    limit or None) for an eligible layer, else None."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported
    from vllm_torchtpu.layers.adapter.quantization.fp8 import (
        VllmFp8MoEMethodTPU,
        moe_owns_collectives,
    )

    cfg = runner.moe_config
    par = cfg.moe_parallel_config
    qm = runner._quant_method
    layer = runner.routed_experts
    expert_parallel = bool(par.use_ep)
    if expert_parallel:
        sharded_ok = par.ep_size == n_ranks and par.dp_size == 1
    else:
        sharded_ok = par.tp_size == n_ranks
    # TP attention over the whole mesh: every rank holds every token and one
    # shared-expert slice, and MoERunner runs no DP/PCP collective after the op.
    sharded_ok = sharded_ok and get_tensor_model_parallel_world_size() == n_ranks
    if not isinstance(qm, VllmFp8MoEMethodTPU) or not sharded_ok:
        return None
    if qm._tpu_activation_str == "silu":
        swiglu_limit = None
    elif qm._tpu_activation_str == "silu_and_mul_with_clamp":
        swiglu_limit = SILU_AND_MUL_CLAMP_LIMIT
    else:
        return None
    if qm._tpu_topk_weights_float32:
        # The kernel rounds the top-k weights to bfloat16.
        return None
    # apply_monolithic dispatches to an armed fused EP kernel first, so arming
    # here would strip the runner's shared expert and routed scale for an op
    # that never runs.
    if qm._use_adaptive_fused_moe or fused_moe_ep_supported(qm):
        logger.info_once(
            "FUSED_MOE_DECODE_KERNEL: a fused EP MoE kernel serves this layer; "
            "the fused MoE decode kernel stands down on it."
        )
        return None
    # With vLLM's collectives (TPU_MOE_COLLECTION_CHUNK_SIZE > 0 or
    # TPU_MOE_FP8_ALL_GATHER), apply_monolithic returns the pipelined GMM before
    # the decode branch: the same stand-down as above.
    if moe_owns_collectives():
        logger.info_once(
            "FUSED_MOE_DECODE_KERNEL: the MoE takes vLLM's collectives "
            "(TPU_MOE_COLLECTION_CHUNK_SIZE > 0 or TPU_MOE_FP8_ALL_GATHER); "
            "the fused MoE decode kernel stands down."
        )
        return None
    if getattr(layer, "w13_bias", None) is not None or (
        getattr(layer, "w2_bias", None) is not None
    ):
        return None
    if getattr(cfg, "is_sequence_parallel", False) or getattr(
        cfg, "skip_final_all_reduce", False
    ):
        return None
    if (
        runner.routed_input_transform is not None
        or runner.routed_output_transform is not None
    ):
        return None
    if runner.shared_expert_gate is not None:
        return None
    routed_scale = float(getattr(runner, "routed_scaling_factor", 1.0))
    if routed_scale != 1.0 and getattr(cfg, "in_dtype", None) == torch.float16:
        # FP16: vLLM divides the shared output instead; not mirrored here.
        return None
    shared = _shared_slice(runner, swiglu_limit)
    if shared is None:
        return None
    shared_w1, _, shared_w2, _, shared_gate_weight = shared
    w1, w2 = layer.w13_weight, layer.w2_weight
    w1_scale, w2_scale = layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
    e, h, two_i = w1.shape
    i = two_i // 2
    i_s = shared_w2.shape[0]  # the shared expert is a TP slice, even under EP
    if (
        w1.dtype != torch.float8_e4m3fn
        or tuple(w2.shape) != (e, i, h)
        or tuple(w1_scale.shape) != (e, 1, 1, two_i)
        or tuple(w2_scale.shape) != (e, 1, 1, h)
        or i % 128
        or h % (n_ranks * 128)
        or i_s % 128
        or i_s > i
        or tuple(shared_w1.shape) != (h, 2 * i_s)
        or (shared_gate_weight is not None and shared_gate_weight.numel() != h)
        # MoERunner pads narrower hidden states to the experts' width; the
        # decode-steps forward does not.
        or getattr(cfg, "hidden_dim_unpadded", h) != h
    ):
        return None
    return shared, expert_parallel, routed_scale, swiglu_limit


def _check_vmem(
    max_tokens: int, layer, i_s: int, n_ranks: int, replicas: int = 0
) -> None:
    """Refuse a token cap the kernel cannot be built for, at arming rather than
    as a Mosaic VMEM error when the first bucket above it compiles."""
    e, h, two_i = layer.w13_weight.shape
    e += replicas
    weight_dtype = jnp.dtype(str(layer.w13_weight.dtype).removeprefix("torch."))
    need = vmem_bytes(max_tokens, h, two_i // 2, i_s, e, n_ranks, weight_dtype)
    have = pltpu.get_tpu_info().vmem_capacity_bytes
    if need > have:
        raise ValueError(
            f"FUSED_MOE_DECODE_KERNEL_MAX_TOKENS={max_tokens} needs "
            f"{need / 2**20:.1f} MiB of VMEM for this layer (experts {e}, "
            f"hidden {h}, intermediate {two_i // 2}, {n_ranks} ranks) and the "
            f"TPU has {have / 2**20:.1f} MiB; lower it."
        )


def _check_same_arming_on_every_rank(signature: tuple, what: str) -> None:
    """Raise unless every EP rank computed the same arming signature: a rank
    that serves a layer with the GMM path while its peers run the kernel hangs
    the slice, so failing at load with every rank's answer is the safe outcome."""
    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    group = get_ep_group()
    if group is None:
        return
    gathered: list = [None] * int(group.world_size)
    torch.distributed.all_gather_object(gathered, signature, group=group.cpu_group)
    if any(g != gathered[0] for g in gathered):
        summary = sorted({(len(g[1]), str(g)[:120]) for g in gathered})
        raise RuntimeError(
            f"fused MoE decode kernel ({what}): EP ranks disagree on which layers "
            f"to arm; refusing to serve a collective kernel on some ranks only: "
            f"{summary}"
        )


def _in_kernel_route(runner, n_ranks: int) -> tuple | None:
    """(scoring function, topk, renormalize, routed layer's
    routed_scaling_factor) when the layer's decode steps may route inside
    the kernel (fused_moe_decode_routed), else None.

    The kernel reproduces moe_routing.select_experts' last branch only: top-k
    of the scores plus an optional per-expert correction bias, the weights
    gathered from the scores. A custom routing function, hash routing, grouped
    top-k, a capture hook, a routing-simulation strategy other than
    uniform_random (handed to the kernel as noise, see _route_operands), or
    zeroed padding routes (TPU_MOE_SKIP_PADDED_TOKENS, whose mask a drafter's
    layer does not read) keep the XLA routing. Without it a target-model
    layer still routes its padding rows nowhere (see _layer)."""
    from vllm_torchtpu.layers.adapter import moe_routing

    if not envs.FUSED_MOE_DECODE_ROUTE_IN_KERNEL or envs.TPU_MOE_SKIP_PADDED_TOKENS:
        return None
    layer = runner.routed_experts
    bias = getattr(layer, "e_score_correction_bias", None)
    if (
        layer.custom_routing_function is not None
        or getattr(layer, "hash_indices_table", None) is not None
        or getattr(layer, "capture_fn", None) is not None
        or (
            layer.use_grouped_topk
            and layer.num_expert_group > 1
            and layer.topk_group < layer.num_expert_group
        )
        or layer.scoring_func not in ("softmax", "sigmoid", "sqrtsoftplus")
        or layer.global_num_experts != n_ranks * layer.w13_weight.shape[0]
        or (bias is not None and tuple(bias.shape) != (layer.global_num_experts,))
        or (
            moe_routing._SIMULATION_STRATEGY is not None
            and not moe_routing.is_uniform_random_simulation()
        )
    ):
        return None
    return (
        layer.scoring_func,
        layer.moe_config.experts_per_token,
        bool(layer.renormalize),
        float(layer.routed_scaling_factor),
    )


def _route_operands(layer, router_logits: torch.Tensor, scoring_func: str):
    """The in-kernel router's scores [T, nE] f32 and bias [nE] f32: the
    layer's scoring function of the logits, as select_experts scores them.
    Under uniform_random routing simulation, the noise whose top-k is the
    simulated draw and a zero bias, as fused_moe_ep's
    _simulated_routing_operands hands its kernel: the experts are the
    simulation's draw, the route weights the renormalized noise rather than
    the GMM path's ones (profiling only)."""
    from vllm_torchtpu.layers.adapter import moe_routing

    bias = getattr(layer, _ROUTE_BIAS_BUFFER)
    if moe_routing.is_uniform_random_simulation():
        return moe_routing.uniform_random_logits(router_logits), torch.zeros_like(bias)
    return moe_routing._apply_scoring_fn(scoring_func, router_logits.float()), bias


def reads_padding_mask(model: torch.nn.Module) -> bool:
    """Whether a layer of `model` reads the runner's token-padding mask (a
    target-model layer that routes in the kernel); the runner then keeps one."""
    return any(
        getattr(getattr(m, "_quant_method", None), _PADDING_ATTR, False)
        for m in model.modules()
    )


def _padding_mask() -> torch.Tensor:
    state = token_padding._padding_state
    if state is None:
        raise RuntimeError(
            "fused MoE decode kernel: in-kernel routing needs the token-padding "
            "mask, which the model runner keeps once reads_padding_mask() holds"
        )
    return state.local_padding_mask


def arm_fused_moe_decode(
    model: torch.nn.Module, what: str = "model", *, decode_steps_only: bool = False
) -> int:
    """Arm every eligible MoE layer of `model`; returns how many were armed.
    decode_steps_only: an EP layer's kernel serves steps up to the token cap
    and its runner keeps every larger one (see the module docstring); every
    other layer gets one op for every step.

    Collective over the EP group when EP is on: every rank must call it."""
    if not envs.FUSED_MOE_DECODE_KERNEL:
        return 0
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    runners = [m for m in model.modules() if isinstance(m, MoERunner)]
    if not runners:
        return 0
    try:
        mesh = build_ep_mesh()
    except Exception as exc:  # refuse rather than serve a wrong reduction
        logger.warning("Fused MoE decode kernel not armed: no mesh (%s)", exc)
        mesh = None
    n_ranks = mesh.shape[EP_AXIS_NAME] if mesh is not None else 0
    global _RANK_BUFFER, _RANK_BUFFER_START, _RANK_BUFFER_INDEX
    from vllm_torchtpu.layers.adapter.moe_routing import get_experts_start

    max_tokens = envs.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS
    if max_tokens < 1:
        raise ValueError(
            f"FUSED_MOE_DECODE_KERNEL_MAX_TOKENS={max_tokens}: must be >= 1."
        )
    plan = []
    for runner in runners if mesh is not None else ():
        admitted = _admit(runner, n_ranks)
        if admitted is not None:
            plan.append((runner, *admitted))
    # Replica slots change the op's operands and the arming collectives.
    signature = (
        n_ranks,
        envs.FUSED_MOE_DECODE_REPLICAS,
        tuple(
            (
                getattr(r, "layer_name", "?"),
                ep,
                shared[4] is not None,
                scale,
                limit,
                getattr(r, _RUNNER_DEFER_GMM_REDUCE_ATTR, False),
            )
            for r, shared, ep, scale, limit in plan
        ),
    )
    _check_same_arming_on_every_rank(signature, what)
    armed = 0
    block_ranks = block_experts = None
    replica_seconds = 0.0
    routed_in_kernel = 0
    for runner, shared, expert_parallel, routed_scale, swiglu_limit in plan:
        layer = runner.routed_experts
        w13_weight = cast(torch.Tensor, layer.w13_weight)
        replicas = envs.FUSED_MOE_DECODE_REPLICAS if expert_parallel else 0
        _check_vmem(max_tokens, layer, shared[2].shape[0], n_ranks, replicas)
        start = get_experts_start(layer) or 0
        if _RANK_BUFFER is None:
            _RANK_BUFFER_INDEX = ep_mesh_index()
            _RANK_BUFFER = torch.tensor(
                [[_RANK_BUFFER_INDEX, start]],
                dtype=torch.int32,
                device=w13_weight.device,
            )
            _RANK_BUFFER_START = start
        elif start != _RANK_BUFFER_START:
            # A collective kernel must arm on every rank or none.
            raise RuntimeError(
                "fused MoE decode kernel: layers on this rank start at different "
                f"experts ({_RANK_BUFFER_START} vs {start})"
            )
        shared_gated = shared[4] is not None
        # Replica slots are graph inputs the kernel-off path does not read, so
        # a layer with them cannot hand larger steps back to the runner.
        if (decode_steps_only and expert_parallel) or replicas:
            if block_ranks is None:
                block_experts = w13_weight.shape[0]
                block_ranks = _expert_block_ranks(n_ranks, start, block_experts)
            if w13_weight.shape[0] != block_experts:
                raise RuntimeError(
                    "fused MoE decode kernel: MoE layers hold different local "
                    f"expert counts ({block_experts} vs {w13_weight.shape[0]})"
                )
        if decode_steps_only and expert_parallel and not replicas:
            setattr(
                runner._quant_method,
                _DECODE_STEPS_OP_ATTR,
                _build_decode_steps_op(
                    mesh,
                    n_ranks,
                    layer.moe_config.experts_per_token,
                    max_tokens,
                    shared_gated,
                    routed_scale,
                    swiglu_limit,
                    block_ranks[0],
                ),
            )
            object.__setattr__(runner, _RUNNER_MAX_TOKENS_ATTR, max_tokens)
            armed += 1
            continue
        if not shared_gated:
            # Placeholder for the op's fixed gate operand; the program ignores it.
            shared = (
                *shared[:4],
                torch.zeros(
                    (1, w13_weight.shape[1]),
                    dtype=torch.bfloat16,
                    device=w13_weight.device,
                ),
            )
        route = (
            _in_kernel_route(runner, n_ranks) if replicas and not shared_gated else None
        )
        # decode_steps_only marks the target model, whose rows the runner's
        # padding mask describes.
        padding = route is not None and decode_steps_only
        build_op = functools.partial(
            _build_op,
            mesh,
            n_ranks,
            layer.moe_config.experts_per_token,
            expert_parallel,
            max_tokens,
            shared_gated,
            routed_scale,
            swiglu_limit,
            bool(replicas),
            route[1:] if route is not None else None,
            padding=padding,
        )
        gmm_reduce = not getattr(runner, _RUNNER_DEFER_GMM_REDUCE_ATTR, False)
        if not gmm_reduce:
            object.__setattr__(runner, _RUNNER_GMM_PARTIAL_ABOVE_ATTR, max_tokens)
            setattr(runner._quant_method, _REDUCED_OP_ATTR, build_op(True))
        setattr(runner._quant_method, FUSED_MOE_DECODE_OP_ATTR, build_op(gmm_reduce))
        for name, tensor in zip(_SHARED_BUFFERS, shared):
            layer.register_buffer(name, tensor, persistent=False)
        if route is not None:
            setattr(runner._quant_method, _ROUTE_ATTR, route)
            setattr(runner._quant_method, _PADDING_ATTR, padding)
            bias = getattr(layer, "e_score_correction_bias", None)
            layer.register_buffer(
                _ROUTE_BIAS_BUFFER,
                torch.zeros(
                    (layer.global_num_experts,),
                    dtype=torch.float32,
                    device=w13_weight.device,
                )
                if bias is None
                else bias.detach().to(torch.float32).contiguous(),
                persistent=False,
            )
            routed_in_kernel += 1
        if replicas:
            started = time.perf_counter()
            copies = _gather_replicas(
                layer, replicas, start // w13_weight.shape[0], block_ranks[1]
            )
            replica_seconds += time.perf_counter() - started
            for name, tensor in zip(_REPLICA_BUFFERS, copies):
                layer.register_buffer(name, tensor, persistent=False)
        runner._shared_experts = None
        # The op scales the routed experts only; the runner would scale the
        # op's shared + routed sum.
        runner.routed_scaling_factor = 1.0
        runner._forward_entry = runner._select_forward()
        object.__setattr__(runner, _RUNNER_ARMED_ATTR, True)
        armed += 1
    # Every rank logs: the evidence that all ranks armed the same layers.
    logger.info(
        "Armed the fused MoE decode kernel on %d of %d MoE layers of the %s "
        "(ep_mesh_index %s, experts_start %s, %d ranks, shared gate %s, "
        "routed_scale %s, swiglu_limit %s, %d replica slots, up to %d tokens, "
        "%d routing in the kernel up to %d tokens; %s above)",
        armed,
        len(runners),
        what,
        _RANK_BUFFER_INDEX if armed else None,
        _RANK_BUFFER_START if armed else None,
        n_ranks,
        sorted({s[2] for s in signature[2]}),
        sorted({s[3] for s in signature[2]}),
        sorted({str(s[4]) for s in signature[2]}),
        envs.FUSED_MOE_DECODE_REPLICAS,
        max_tokens,
        routed_in_kernel,
        min(max_tokens, _ROUTE_IN_KERNEL_MAX_ROWS),
        "the runner's own path"
        if decode_steps_only and not envs.FUSED_MOE_DECODE_REPLICAS
        else "GMM MoE in the op",
    )
    if replica_seconds:
        logger.info(
            "Fused MoE decode replicas of the %s gathered in %.1f s",
            what,
            replica_seconds,
        )
    return armed


def fused_moe_decode(
    quant_method: Any,
    layer: Any,
    x: torch.Tensor,
    topk_weights,
    topk_ids,
    router_logits: torch.Tensor,
) -> torch.Tensor:
    """apply_monolithic of a layer armed for every step: the all-reduced
    (shared + routed) output.

    One torch op for every token count; above the cap the exported program
    runs the GMM MoE path (with its own all-reduce, unless the layer asked
    `defer_gmm_reduce`), so an armed layer returns the reduced sum. A layer
    that routes in the kernel also hands the op the router's scores and bias;
    in the steps the kernel routes, nothing reads topk_weights and topk_ids.
    """
    shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_gate_weight = (
        getattr(layer, name) for name in _SHARED_BUFFERS
    )
    op = getattr(quant_method, FUSED_MOE_DECODE_OP_ATTR)
    if not shape_variants.can_branch_on_token_count():
        # `gmm_output_is_partial` says reduced in such a trace.
        op = getattr(quant_method, _REDUCED_OP_ATTR, op)
    replica_slots = (
        [getattr(layer, name) for name in _REPLICA_BUFFERS]
        if hasattr(layer, _REPLICA_BUFFERS[0])
        else []
    )
    route = getattr(quant_method, _ROUTE_ATTR, None)
    routing = (
        [] if route is None else list(_route_operands(layer, router_logits, route[0]))
    )
    if getattr(quant_method, _PADDING_ATTR, False):
        routing.append(_padding_mask())
    return op(
        x,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_gate_weight,
        topk_weights,
        topk_ids,
        _RANK_BUFFER,
        *replica_slots,
        *routing,
    )


def fused_moe_decode_forward(
    runner: Any, x: torch.Tensor, router_logits: torch.Tensor
) -> torch.Tensor:
    """MoERunner.forward of a decode step that fused_moe_decode_serves: the
    all-reduced (shared + routed) output, routed as the GMM path routes. The
    gate and logits steps are MoERunner._forward_impl's; admission leaves none
    of its routed transforms, shared-expert gate, SP, DP or PCP collectives,
    and the op takes the layer's hidden width (no hidden-dim padding).

    Both sides of the token-count branch must take the same graph inputs in
    the same order (compilation.shape_variants hands buckets between their
    traces), and a trace's inputs are ordered by their first use in a graph op.
    So this uses exactly the tensors the kernel-off path uses, in its order:
    the router gate, the shared expert's linears (MoERunner runs the shared
    expert before routing; aliasing them here is that first use), the
    router's state, the routed experts, then experts_start, which the op
    therefore takes as is (0-d)."""
    if runner.gate is not None:
        router_logits, _ = runner.gate(x)
    router_logits = runner.router.prepare_monolithic_logits(router_logits)
    mlp = runner.shared_experts._layer
    shared = [
        mlp.gate_up_proj.weight,
        mlp.gate_up_proj.weight_scale,
        mlp.down_proj.weight,
        mlp.down_proj.weight_scale,
    ]
    if getattr(mlp, "expert_gate", None) is not None:
        shared.append(mlp.expert_gate.weight)
    shared = [torch.ops.aten.alias(t) for t in shared]
    quant_method = runner._quant_method
    layer = runner.routed_experts
    topk_weights, topk_ids = moe_routing.route_for_gmm(
        layer,
        x,
        router_logits,
        topk_weights_float32=quant_method._tpu_topk_weights_float32,
        is_local_tensor=False,
    )
    routed = (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
    )
    out = getattr(quant_method, _DECODE_STEPS_OP_ATTR)(
        x,
        *routed,
        *shared,
        topk_weights,
        topk_ids,
        layer._experts_start,
    )
    return runner._maybe_add_zero_expert_output(out)


def _gather_replicas(
    layer: Any, replicas: int, block: int, group_rank_by_block: tuple[int, ...]
) -> list[torch.Tensor]:
    """This rank's replica slots of the layer's routed experts: (w13, w2, w13
    scale, w2 scale), each [replicas, ...] on the layer's device, slot j being
    local expert j of block replica_source_block(block, j, n). Each rank sends
    its expert j < replicas to that expert's other holder and receives its
    slots from their owners, point to point over the EP group's CPU group,
    once at arming. Collective over the EP group."""
    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    n_ranks = len(group_rank_by_block)
    local_experts = layer.w13_weight.shape[0]
    if not 0 < replicas < local_experts or n_ranks < 2:
        raise ValueError(
            f"FUSED_MOE_DECODE_REPLICAS={replicas}: needs 0 < N < {local_experts} "
            f"(local experts) and expert parallelism over 2+ ranks ({n_ranks})"
        )
    group = get_ep_group().cpu_group
    dist = torch.distributed

    def peer(b):
        return dist.get_global_rank(group, group_rank_by_block[b])

    started = time.perf_counter()
    copies = []
    for tensor in (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
    ):
        own = tensor[:replicas].cpu().contiguous()
        # gloo moves bytes; FP8 has no gloo dtype.
        own = own.view(torch.uint8) if own.element_size() == 1 else own
        slots = torch.empty_like(own)
        works = []
        for j in range(replicas):
            holder = replica_holder_block(block, j, n_ranks)
            source = replica_source_block(block, j, n_ranks)
            works.append(dist.isend(own[j], peer(holder), group=group, tag=j))
            works.append(dist.irecv(slots[j], peer(source), group=group, tag=j))
        for work in works:
            work.wait()
        copies.append(slots.view(tensor.dtype).to(tensor.device))
    logger.debug(
        "Fused MoE decode replicas: %d experts of %s in %.2f s",
        replicas,
        getattr(layer, "layer_name", "a layer"),
        time.perf_counter() - started,
    )
    return copies


def _expert_block_ranks(
    n_ranks: int, experts_start: int, local_experts: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(mesh index, EP group rank) of the rank holding each block of
    local_experts experts, the same on every rank: the decode-steps op names a
    rank by its experts_start, a tensor the kernel-off path reads, rather than
    by a rank buffer, and replicas move between blocks' ranks. Collective over
    the EP group."""
    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    mine = (ep_mesh_index(), experts_start)
    group = get_ep_group()
    pairs: list = [mine]
    if group is not None:
        pairs = [None] * int(group.world_size)
        torch.distributed.all_gather_object(pairs, mine, group=group.cpu_group)
    mesh_index: list = [None] * n_ranks
    group_rank: list = [None] * n_ranks
    for rank, (index, start) in enumerate(pairs):
        block, rest = divmod(start, local_experts)
        if rest or not 0 <= block < n_ranks or mesh_index[block] is not None:
            raise RuntimeError(
                "fused MoE decode kernel: EP ranks do not hold whole, distinct "
                f"blocks of {local_experts} experts: {sorted(pairs)}"
            )
        mesh_index[block], group_rank[block] = index, rank
    if None in mesh_index:
        raise RuntimeError(
            f"fused MoE decode kernel: {len(pairs)} EP ranks for {n_ranks} "
            f"expert blocks: {sorted(pairs)}"
        )
    return tuple(mesh_index), tuple(group_rank)


def arm_runner_models(model_runner: Any) -> int:
    """Arm the target model and, when it is a separate module, the drafter's
    model (the MTP layer). Called once after the drafter has loaded, when every
    module has its final weight layout."""
    # The backbone warmup traces each side of the target's token-count branch;
    # the drafter compiles one trace outside it.
    armed = arm_fused_moe_decode(
        model_runner.model, "target model", decode_steps_only=True
    )
    # `drafter` only: the runner's `_async_drafter` is the same object behind an
    # isinstance assert, which raises (not AttributeError, so getattr's default
    # does not catch it) without a DFlash/Eagle3 drafter: no spec decoding, or
    # n-gram. Every model-backed TPU proposer keeps its module in draft_model.
    draft = getattr(getattr(model_runner, "drafter", None), "draft_model", None)
    if isinstance(draft, torch.nn.Module) and draft is not model_runner.model:
        armed += arm_fused_moe_decode(draft, "draft model")
    return armed
