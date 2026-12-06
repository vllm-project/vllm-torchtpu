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
the shared expert's linears have their final FP8 per-channel layout. On
``VllmMoERunner`` with ``dp_size == 1`` and ``pcp_size == 1``, arming keeps
``_shared_experts`` and ``routed_scaling_factor`` intact so
``VllmMoERunner.forward`` dispatches ``m <= max_tokens`` to the fused op
(``fused_moe_decode_runner_forward``) and ``m > max_tokens`` to unmodified stock
``MoERunner`` / ``fused_moe_gmm`` at trace time during backbone warmup,
anchoring ``_RANK_BUFFER`` into the fallback graph so both traces match under
``compilation.shape_variants``. Modules compiled outside warmup (such as the
MTP drafter) skip the trace-time branch and still run the op's in-op GMM
fallback above the cap.

On non-static layers (``dp_size > 1``, ``pcp_size > 1``, or plain
``MoERunner``), arming instead clears ``_shared_experts`` (the op owns it),
sets ``routed_scaling_factor`` to 1.0 (since the op scales the routed term
only and the runner would otherwise scale the shared + routed sum), and
``MoERunner._fused_output_is_reduced`` reports True (see ``VllmMoERunner`` in
``layers/adapter/custom_ops/moe_runner.py``). Above the token cap the same
exported program runs the regular GMM MoE (``fused_moe_func``), the shared
expert and one all-reduce of their sum. With ``FUSED_MOE_PREFILL_KERNEL=1``
the steps above the cap of a TP-expert layer run ``fused_moe_prefill`` instead
of the GMM path, in the same program and with the same conventions; such a
layer keeps the op's own branch rather than static dispatch, and EP layers keep
the GMM path for now.

Two shared-expert conventions are served, each as vLLM's MoERunner computes it
with the kernel off: a shared expert gated by sigmoid(x . w_g) (Qwen3.5,
``expert_gate``) or an ungated ``DeepseekV2MLP`` (GLM-5.2). A
``runner.routed_scaling_factor`` (GLM-5.2: 2.5) scales the ROUTED output only,
before the shared output is added (``_maybe_apply_routed_scale_to_output``);
the op applies it the same way, and on the static-dispatch path stock
``MoERunner`` keeps and applies the runner's factor directly above the cap.

Every rank must arm the same layers: the kernel's collectives start at entry,
and a rank serving a layer with the GMM path leaves its peers waiting. Arming
compares a signature across the EP group and raises on any mismatch.
"""

import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME, build_ep_mesh, ep_mesh_index
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode as _kernel_body,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    plan_weight_ring,
    vmem_bytes,
)
from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
    fused_moe_prefill,
    plan_blocks,
)
from vllm_torchtpu.kernels.experimental.fused_moe_prefill.fused_moe_prefill_kernel_v2 import (  # noqa: E501
    fused_moe_prefill_stage_a,
)
from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

FUSED_MOE_DECODE_OP_ATTR = "_fused_moe_decode_op"
# Distinct attributes by owner object: quant_method vs VllmMoERunner.
_QM_STATIC_DISPATCH_ATTR = "_fused_moe_decode_qm_static_dispatch"
RUNNER_ARMED_ATTR = "_fused_moe_decode_armed"
RUNNER_STATIC_DISPATCH_ATTR = "_fused_moe_decode_runner_static_dispatch"
RUNNER_MAX_TOKENS_ATTR = "_fused_moe_decode_runner_max_tokens"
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
    """True when the quant method's monolithic forward should call fused_moe_decode
    (False under static dispatch, where calls reaching it are m > max_tokens)."""
    return getattr(
        quant_method, FUSED_MOE_DECODE_OP_ATTR, None
    ) is not None and not getattr(quant_method, _QM_STATIC_DISPATCH_ATTR, False)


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
):
    """Above the cap: the layer as the runner computes it with the kernel off,
    shared expert + routed GMM MoE (scaled by routed_scale), all-reduced. Per
    rank, inside shard_map."""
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
        topk=topk,
        activation="silu",
        use_ep=start is not None,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=None,
        skip_padded_tokens=envs.TPU_MOE_SKIP_PADDED_TOKENS,
    )
    if routed_scale != 1.0:
        routed = routed * routed_scale
    # Qwen2MoeMLP.forward: FP8 gate_up / down linears, SiluAndMul, and the
    # sigmoid of the replicated expert_gate linear (DeepseekV2MLP: no gate).
    i_s = shared_w2.shape[0]
    gate_up = _quantized_matmul_jax(x, shared_w1, shared_w1_scale.reshape(-1))
    shared = _quantized_matmul_jax(
        jax.nn.silu(gate_up[:, :i_s]) * gate_up[:, i_s:],
        shared_w2,
        shared_w2_scale.reshape(-1),
    )
    if shared_gated:
        shared = (
            jax.nn.sigmoid(
                jnp.dot(x, shared_gate_weight.reshape(-1, 1).astype(x.dtype))
            )
            * shared
        )
    return jax.lax.psum(shared + routed, EP_AXIS_NAME)


def _prefill_layer(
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
    shared_gated,
    routed_scale,
):
    """Above the cap of a layer armed with the prefill kernel (TP experts with
    FUSED_MOE_PREFILL_KERNEL=1): the fused MoE prefill kernel, all-reduced.
    Per rank, inside shard_map."""
    # Trace-time, once per token bucket: the evidence that the prefill kernel
    # serves this shape, and in which mode (the kernel's name carries it too).
    blocks = plan_blocks(
        x.shape[0], x.shape[1], w2.shape[1], shared_w2.shape[0], w1.dtype
    )
    # FUSED_MOE_PREFILL_KERNEL_V2: the stage-A build (per-row activation
    # scales), whole experts only.
    v2 = envs.FUSED_MOE_PREFILL_KERNEL_V2 and blocks is None
    logger.info(
        "Fused MoE prefill kernel%s traced for %d tokens (%s)",
        " (V2, stage A)" if v2 else "",
        x.shape[0],
        "whole experts"
        if blocks is None
        else "blocked ib={} ring={} chunk_rows={}".format(*blocks),
    )
    return (fused_moe_prefill_stage_a if v2 else fused_moe_prefill)(
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_gate_weight if shared_gated else None,
        # Route weights rounded to the activation dtype, as the decode kernel
        # and the GMM path round them.
        tw.astype(x.dtype),
        ti,
        axis_name=EP_AXIS_NAME,
        expert_start=start,
        routed_scale=routed_scale,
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
    prefill_kernel=False,
):
    """Per-rank body of the op: the kernel up to `max_tokens`; above, the
    prefill kernel when `prefill_kernel`, else GMM MoE. Gated layers pass
    `shared_gate_weight` (13-operand op); ungated layers (`shared_gated=False`)
    pass `None` from the 12-operand `_ungated_fn` op."""
    start = rank[0, 1] if expert_parallel else None
    if x.shape[0] > max_tokens:
        above = (
            _prefill_layer
            if prefill_kernel
            else functools.partial(_gmm_layer, topk=topk)
        )
        return above(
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
            shared_gated=shared_gated,
            routed_scale=routed_scale,
        )
    # Trace-time, once per token bucket: the evidence that the kernel serves
    # this shape, and in which mode (the kernel's name carries it too).
    ib, nb = plan_weight_ring(
        x.shape[0] + (-x.shape[0]) % 16,
        x.shape[1],
        w2.shape[1],
        shared_w2.shape[0],
        w2.shape[0],
        n_ranks,
        w1.dtype,
    )
    logger.info(
        "Fused MoE decode kernel traced for %d tokens (%s, ring %d)",
        x.shape[0],
        "whole experts" if ib is None else f"blocked ib={ib}",
        nb,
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
    )


def _build_op(
    mesh,
    n_ranks: int,
    topk: int,
    expert_parallel: bool,
    max_tokens: int,
    shared_gated: bool = True,
    routed_scale: float = 1.0,
    prefill_kernel: bool = False,
):
    key = (
        id(mesh),
        n_ranks,
        topk,
        expert_parallel,
        max_tokens,
        shared_gated,
        routed_scale,
        prefill_kernel,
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
        prefill_kernel=prefill_kernel,
    )

    # torch_tpu infers static arguments from annotations: every operand is a
    # jax.Array. Per-rank operands are sharded on axis 0; the gate is replicated.
    in_specs = (spec,) * 9 + (PartitionSpec(), spec, spec, spec)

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
        body = jax.shard_map(
            lambda *a: local(a[-1], *a[:-1]),
            mesh=mesh,
            in_specs=in_specs,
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
            rank,
        )

    op_fn: Any = fn
    if not shared_gated:
        # Omit the unused gate operand so ungated decode/prefill traces lift the
        # same graph placeholders (and avoid allocating a dummy zero buffer).
        in_specs = (spec,) * 12

        def _ungated_body(*a: jax.Array) -> jax.Array:
            x_, w1_, w2_, w1s_, w2s_, sw1_, sw1s_, sw2_, sw2s_, tw_, ti_, rk_ = a
            return local(
                rk_, x_, w1_, w2_, w1s_, w2s_, sw1_, sw1s_, sw2_, sw2s_, None, tw_, ti_
            )

        def _ungated_fn(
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
            rank: jax.Array,
        ) -> jax.Array:
            body = jax.shard_map(
                _ungated_body,
                mesh=mesh,
                in_specs=in_specs,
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
                rank,
            )

        op_fn = _ungated_fn

    name = "pallas::fused_moe_decode" + (f"_{len(_OPS)}" if _OPS else "")
    # torch_tpu types the partition specs as tuples of axis names, but takes
    # (and fused_moe_ep passes) jax PartitionSpecs.
    # pyrefly: ignore[no-matching-overload]
    op = jax_op(
        name,
        op_fn,
        mesh=mesh,
        input_partition_specs=in_specs,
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


def _shared_slice(runner) -> tuple | None:
    """This rank's shared-expert tensors in the kernel's layout, or None. The
    last entry, the gate weight, is None for an ungated shared expert."""
    shared = getattr(runner, "_shared_experts", None)
    mlp = getattr(shared, "_layer", None)
    if mlp is None:
        return None
    gate_up = getattr(mlp, "gate_up_proj", None)
    down = getattr(mlp, "down_proj", None)
    gate = getattr(mlp, "expert_gate", None)
    if gate_up is None or down is None:
        return None
    if gate is None and not _shared_mlp_is_ungated_silu(mlp):
        return None
    if getattr(gate_up, "bias", None) is not None or (
        getattr(down, "bias", None) is not None
    ):
        return None
    if getattr(down, "reduce_results", False):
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


def _admit(runner, n_ranks: int) -> tuple[tuple, bool, float] | None:
    """(shared-expert tensors, expert_parallel, routed scale) for an eligible
    layer, else None."""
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
    if qm._tpu_activation_str != "silu":
        return None
    if qm._tpu_topk_weights_float32:
        # The kernel rounds the top-k weights to bfloat16.
        return None
    # apply_monolithic dispatches to an armed fused EP kernel first, so arming
    # here would strip the runner's shared expert and routed scale for an op
    # that never runs (and static dispatch would run decode ahead of fused EP).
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
    if getattr(layer, "hash_indices_table", None) is not None:
        logger.debug("fused_moe_decode: skipping hash-routed layer")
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
    shared = _shared_slice(runner)
    if shared is None:
        return None
    shared_w1, _, shared_w2, _, shared_gate_weight = shared
    w1, w2 = layer.w13_weight, layer.w2_weight
    w1_scale, w2_scale = layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
    e, h, two_i = w1.shape
    i = two_i // 2
    i_s = shared_w2.shape[0]  # the shared expert is a TP slice, even under EP
    # Decline padded hidden dims on every armed layer: the static-dispatch fast
    # path skips MoERunner._maybe_pad_hidden_states and output truncation, and
    # the decode kernel requires unpadded hidden_dim == w1.shape[1].
    if (
        cfg.hidden_dim != h
        or (cfg.hidden_dim_unpadded not in (None, 0) and cfg.hidden_dim_unpadded != h)
        or qm.has_unpadded_output
    ):
        return None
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
    ):
        return None
    return shared, expert_parallel, routed_scale


def _check_vmem(max_tokens: int, layer, i_s: int, n_ranks: int) -> None:
    """Refuse a token cap the kernel cannot be built for, at arming rather than
    as a Mosaic VMEM error when the first bucket above it compiles."""
    e, h, two_i = layer.w13_weight.shape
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


def _supports_static_dispatch(runner: Any, vllm_runner_cls: type) -> bool:
    """Whether `runner` qualifies for trace-time static dispatch."""
    par = runner.moe_config.moe_parallel_config
    return (
        isinstance(runner, vllm_runner_cls) and par.dp_size == 1 and par.pcp_size == 1
    )


def _warn_sc_all_reduce_floor(min_tokens: int, hidden: int) -> None:
    """With the prefill kernel on by default (env_override.py lowers the
    SparseCore all-reduce floor only when FUSED_MOE_PREFILL_KERNEL is set),
    warn when the effective floor would keep the kernel's smallest all-reduce
    (bf16 [min_tokens, hidden]) on the TensorCore, where MTP draft acceptance
    collapsed with GLM-5.2."""
    if envs.is_set("FUSED_MOE_PREFILL_KERNEL"):
        return  # env_override.py lowered the floor or warned at import
    from vllm_torchtpu.env_override import SC_ALL_REDUCE_FLAG, sc_all_reduce_floor

    smallest = min_tokens * hidden * 2
    floor = sc_all_reduce_floor()
    if floor is not None and floor.isdigit() and int(floor) <= smallest:
        return
    logger.warning(
        "Fused MoE prefill kernel armed (on by default) but the SparseCore "
        "all-reduce offload floor is %s, above its smallest all-reduce (%d "
        "bytes); with GLM-5.2 + MTP pass %s=2097152 in LIBTPU_INIT_ARGS (the "
        "AgentX launch does) or set FUSED_MOE_PREFILL_KERNEL=1 explicitly. "
        "See env_override.py.",
        floor or "libtpu's default",
        smallest,
        SC_ALL_REDUCE_FLAG,
    )


def _serves_prefill_kernel(expert_parallel: bool) -> bool:
    """FUSED_MOE_PREFILL_KERNEL applies to TP-expert layers only for now: an EP
    layer keeps the GMM path above the cap, which at GLM-5.2 shapes was faster
    than the prefill kernel's blocked mode at 4,096 tokens."""
    return envs.FUSED_MOE_PREFILL_KERNEL and not expert_parallel


def arm_fused_moe_decode(model: torch.nn.Module, what: str = "model") -> int:
    """Arm every eligible MoE layer of `model`; returns how many were armed.

    Collective over the EP group when EP is on: every rank must call it."""
    if not envs.FUSED_MOE_DECODE_KERNEL:
        return 0
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
        VllmMoERunner,
        check_upstream_forward_signature,
    )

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
    signature = (
        n_ranks,
        tuple(
            (getattr(r, "layer_name", "?"), ep, shared[4] is not None, scale)
            for r, shared, ep, scale in plan
        ),
    )
    _check_same_arming_on_every_rank(signature, what)
    if any(_supports_static_dispatch(r, VllmMoERunner) for r, *_ in plan):
        check_upstream_forward_signature()
    armed = 0
    static_armed = 0
    for runner, shared, expert_parallel, routed_scale in plan:
        layer = runner.routed_experts
        w13_weight = cast(torch.Tensor, layer.w13_weight)
        _check_vmem(max_tokens, layer, shared[2].shape[0], n_ranks)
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
        qm = runner._quant_method
        setattr(
            qm,
            FUSED_MOE_DECODE_OP_ATTR,
            _build_op(
                mesh,
                n_ranks,
                layer.moe_config.experts_per_token,
                expert_parallel,
                max_tokens,
                shared_gated,
                routed_scale,
                _serves_prefill_kernel(expert_parallel),
            ),
        )
        # A layer that serves the prefill kernel above the cap keeps the op's
        # own branch: static dispatch would send those steps to stock MoERunner.
        can_static_dispatch = _supports_static_dispatch(
            runner, VllmMoERunner
        ) and not _serves_prefill_kernel(expert_parallel)
        setattr(qm, _QM_STATIC_DISPATCH_ATTR, can_static_dispatch)
        if can_static_dispatch:
            # Keep runner._shared_experts and runner.routed_scaling_factor
            # intact so VllmMoERunner.forward dispatches m <= max_tokens to the
            # kernel and m > max_tokens to the unmodified stock MoERunner path.
            object.__setattr__(runner, RUNNER_STATIC_DISPATCH_ATTR, True)
            object.__setattr__(runner, RUNNER_MAX_TOKENS_ATTR, max_tokens)
            static_armed += 1
        else:
            for name, tensor in zip(_SHARED_BUFFERS, shared):
                layer.register_buffer(name, tensor, persistent=False)
            runner._shared_experts = None
            # The op scales the routed experts only; the runner would scale the
            # op's shared + routed sum.
            runner.routed_scaling_factor = 1.0
        runner._forward_entry = runner._select_forward()
        object.__setattr__(runner, RUNNER_ARMED_ATTR, True)
        armed += 1
    in_op = (
        "the fused MoE prefill kernel"
        if any(_serves_prefill_kernel(s[1]) for s in signature[1])
        else "in-op GMM MoE"
    )
    if static_armed == armed and armed:
        above_cap = "stock MoERunner above"
    elif static_armed:
        above_cap = (
            f"stock MoERunner above on {static_armed}, "
            f"{in_op} above on {armed - static_armed}"
        )
    else:
        above_cap = f"{in_op} above"
    # Every rank logs: the evidence that all ranks armed the same layers.
    logger.info(
        "Armed the fused MoE decode kernel on %d of %d MoE layers of the %s "
        "(static dispatch %d/%d, ep_mesh_index %s, experts_start %s, %d ranks, "
        "shared gate %s, routed_scale %s, up to %d tokens; %s)",
        armed,
        len(runners),
        what,
        static_armed,
        armed,
        _RANK_BUFFER_INDEX if armed else None,
        _RANK_BUFFER_START if armed else None,
        n_ranks,
        sorted({s[2] for s in signature[1]}),
        sorted({s[3] for s in signature[1]}),
        max_tokens,
        above_cap,
    )
    if armed and any(_serves_prefill_kernel(s[1]) for s in signature[1]):
        hidden = getattr(runners[0].moe_config, "hidden_dim", None)
        if hidden:
            # The prefill kernel serves the buckets above the cap.
            _warn_sc_all_reduce_floor(max_tokens + 1, int(hidden))
    if envs.FUSED_MOE_PREFILL_KERNEL and any(s[1] for s in signature[1]):
        logger.info(
            "FUSED_MOE_PREFILL_KERNEL applies to TP-expert layers only: the EP "
            "layers keep the GMM MoE path above %d tokens",
            max_tokens,
        )
    return armed


def _invoke_op(
    op: Any,
    base_args: tuple[torch.Tensor, ...],
    shared_gate_weight: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    if shared_gate_weight is not None:
        return op(*base_args, shared_gate_weight, topk_weights, topk_ids, _RANK_BUFFER)
    return op(*base_args, topk_weights, topk_ids, _RANK_BUFFER)


def fused_moe_decode(
    quant_method: Any, layer: Any, x: torch.Tensor, topk_weights, topk_ids
) -> torch.Tensor:
    """Forward for an armed layer: the all-reduced (shared + routed) output.

    One torch op for every token count; above the cap the exported program
    runs the prefill kernel or the GMM MoE path (each with its own
    all-reduce), so an armed layer always returns the reduced sum.
    """
    shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_gate_weight = (
        getattr(layer, name) for name in _SHARED_BUFFERS
    )
    op = getattr(quant_method, FUSED_MOE_DECODE_OP_ATTR)
    base_args = (
        x,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
    )
    return _invoke_op(op, base_args, shared_gate_weight, topk_weights, topk_ids)


def _anchor_tensors_for_trace(
    out: torch.Tensor, *anchors: torch.Tensor | None
) -> torch.Tensor:
    """Force ``anchors`` into the traced FX graph as bitwise-identity no-ops.

    Relies on three assumptions:
    1. Dynamo lifts parameter/buffer placeholders in FX first-read order.
    2. No FX pass before ``split_module`` simplifies ``torch.where(c, x, x)``
       (which would drop the anchored placeholders from the subgraph).
    3. The dead ``select(c, out, out) -> out`` is folded at lowering (or by
       XLA) before codegen so anchoring adds zero runtime cost.

    Breaking (1) or (2) fails loudly at startup with
    ``ShapeSpecializationError`` (subgraph inputs differ across traces).
    """
    if not torch.compiler.is_compiling():
        return out
    live = [a for a in anchors if a is not None]
    if not live:
        return out
    elem = out if out.ndim == 0 else out[(0,) * out.ndim]
    cond = elem.to(torch.float32) < 0
    for anchor in live:
        a = anchor if anchor.ndim == 0 else anchor[(0,) * anchor.ndim]
        cond = torch.logical_or(cond, a.to(torch.float32) < 0)
    return torch.where(cond, out, out)


def anchor_rank_buffer_for_trace(out: torch.Tensor) -> torch.Tensor:
    """Anchor ``_RANK_BUFFER`` into ``m > max_tokens`` FX inputs for
    ``shape_variants`` parity (XLA folds ``select(p, out, out) -> out``)."""
    return _anchor_tensors_for_trace(out, _RANK_BUFFER)


def fused_moe_decode_runner_forward(
    runner: Any,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
) -> torch.Tensor:
    """Runner-level ``m <= max_tokens`` entry point for static dispatch.

    Reads and FX-anchors live parameters in ``MoERunner.forward``'s exact
    consumption order so ``split_module`` lifts identical ordered placeholders
    across traces (and in-place weight updates apply without re-arming).

    Mirrors vLLM ``MoERunner`` + ``VllmFp8MoEMethodTPU.apply_monolithic``:
    1. ``layer._ensure_moe_quant_config_init()``
    2. ``runner.gate(hidden_states)`` (when present)
    3. Shared-expert FX anchor (``shared_w1..shared_gate`` before routing)
    4. ``runner.router.prepare_monolithic_logits(router_logits)``
    5. ``moe_routing.route(...)`` & ``zero_routing_weights_for_padding(...)``
    6. EP routed-weight + ``_experts_start`` anchor (before ``_RANK_BUFFER``)
    7. ``runner._maybe_add_zero_expert_output(out)``
    """
    from vllm_torchtpu.layers.adapter import moe_routing, token_padding

    layer = runner.routed_experts
    layer._ensure_moe_quant_config_init()
    if runner.gate is not None:
        assert not getattr(runner, "_fse_fuse_gate", False), (
            "fused_moe_decode does not admit fused shared_expert_gate"
        )
        router_logits, _ = runner.gate(hidden_states)

    mlp = runner._shared_experts._layer
    shared_w1, shared_w1_scale = mlp.gate_up_proj.weight, mlp.gate_up_proj.weight_scale
    shared_w2, shared_w2_scale = mlp.down_proj.weight, mlp.down_proj.weight_scale
    gate = getattr(mlp, "expert_gate", None)
    shared_gate_weight = None if gate is None else gate.weight
    hidden_states = _anchor_tensors_for_trace(
        hidden_states,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_gate_weight,
    )

    router_logits = runner.router.prepare_monolithic_logits(router_logits)
    qm = runner._quant_method
    topk_weights, topk_ids = moe_routing.route(
        layer,
        hidden_states,
        router_logits,
        topk_weights_float32=getattr(qm, "_tpu_topk_weights_float32", False),
    )
    if envs.TPU_MOE_SKIP_PADDED_TOKENS:
        topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
            topk_ids, topk_weights, is_local_tensor=False
        )

    routed_args = (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
    )
    experts_start = getattr(layer, "_experts_start", None)
    if experts_start is not None:
        topk_ids = _anchor_tensors_for_trace(topk_ids, *routed_args, experts_start)
    base_args = (
        hidden_states,
        *routed_args,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
    )
    out = _invoke_op(
        getattr(qm, FUSED_MOE_DECODE_OP_ATTR),
        base_args,
        shared_gate_weight,
        topk_weights,
        topk_ids,
    )
    return runner._maybe_add_zero_expert_output(out)


def arm_runner_models(model_runner: Any) -> int:
    """Arm the target model and, when it is a separate module, the drafter's
    model (the MTP layer). Called once after the drafter has loaded, when every
    module has its final weight layout."""
    armed = arm_fused_moe_decode(model_runner.model, "target model")
    # `drafter` only: the runner's `_async_drafter` is the same object behind an
    # isinstance assert, which raises (not AttributeError, so getattr's default
    # does not catch it) without a DFlash/Eagle3 drafter: no spec decoding, or
    # n-gram. A model-backed TPU proposer keeps its module in draft_model or
    # model.
    drafter = getattr(model_runner, "drafter", None)
    draft = getattr(drafter, "draft_model", None) or getattr(drafter, "model", None)
    if isinstance(draft, torch.nn.Module) and draft is not model_runner.model:
        armed += arm_fused_moe_decode(draft, "draft model")
    return armed
