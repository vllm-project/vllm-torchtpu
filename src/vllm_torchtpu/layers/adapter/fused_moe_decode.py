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
the shared expert's linears have their final layout: FP8 per-channel, or bf16
K-major with no scales (a bf16 checkpoint with
``QUANTIZE_ON_LOAD_PREFIXES=experts`` quantizes only the routed experts). Only
``VllmMoERunner`` layers with ``dp_size == 1`` and ``pcp_size == 1`` are
admitted. Arming keeps ``_shared_experts`` and ``routed_scaling_factor`` intact
so ``VllmMoERunner.forward`` dispatches ``m <= max_tokens`` to the fused op
(``fused_moe_decode_runner_forward``) and ``m > max_tokens`` to unmodified stock
``MoERunner`` / ``fused_moe_gmm`` at trace time during backbone warmup,
anchoring ``_RANK_BUFFER`` into the fallback graph so both traces match under
``compilation.shape_variants``. Modules compiled outside warmup (such as the
MTP drafter) skip the trace-time branch and use the op's in-op ``_gmm_layer``
fallback above the cap, with the grouped matmul schedule a model rule set
before arming.

Two shared-expert conventions are served, each as vLLM's MoERunner computes it
with the kernel off: a shared expert gated by sigmoid(x . w_g) (Qwen3.5,
``expert_gate``) or an ungated ``DeepseekV2MLP`` (GLM-5.2). A
``runner.routed_scaling_factor`` (GLM-5.2: 2.5) scales the ROUTED output only,
before the shared output is added (``_maybe_apply_routed_scale_to_output``);
the op applies it the same way, while stock ``MoERunner`` keeps and applies the
runner's factor directly above the cap.

Every rank must arm the same layers: the kernel's collectives start at entry,
and a rank serving a layer with the GMM path leaves its peers waiting. Arming
compares a signature across the EP group and raises on any mismatch.
"""

import functools
import inspect
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec
from torch.tpu.pallas import jax_op

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    build_single_rank_mesh,
    ep_mesh_index,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    Q_BLOCK,
    plan_weight_ring,
    vmem_bytes,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode as _kernel_body,
)
from vllm_torchtpu.layers.adapter import expert_placement
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
    _quantized_matmul_jax,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    GmmFp8MoeSchedule,
    fused_moe_func,
    gmm_fp8_moe_schedule,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

FUSED_MOE_DECODE_OP_ATTR = "_fused_moe_decode_op"
# Intentionally duplicates FUSED_MOE_DECODE_OP_ATTR (always True whenever the
# op attribute is set) to stay compatible with external weight-sync readers
# (e.g. verl-hardware-plugin) that check it to verify shared-expert weights
# remain live on runner._shared_experts rather than copied buffers.
_QM_STATIC_DISPATCH_ATTR = "_fused_moe_decode_qm_static_dispatch"
RUNNER_ARMED_ATTR = "_fused_moe_decode_armed"
RUNNER_MAX_TOKENS_ATTR = "_fused_moe_decode_runner_max_tokens"
# Whether the armed layer's shared expert is FP8 with scales (else bf16), as
# arming decided it; the forward reads the scales only when it is.
RUNNER_SHARED_QUANTIZED_ATTR = "_fused_moe_decode_shared_quantized"
# One exported program per distinct closure; the mesh never enters a traced
# frame (ops are built at arming time and only looked up in forward).
_OPS: dict[tuple, Any] = {}
# Per rank [[mesh index, first global expert]]: the kernel addresses peers by
# mesh index, and the expert range follows vLLM's EP placement, which is not
# tied to mesh order.
_RANK_BUFFER: Any = None
_RANK_BUFFER_START = 0
_RANK_BUFFER_INDEX: int | None = None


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
    gmm_schedule: GmmFp8MoeSchedule,
):
    """In-op fallback above `max_tokens` for modules compiled outside backbone
    warmup (such as MTP drafters and `profile_run`'s throwaway HBM-profiling
    compile, where `shape_variants` does not branch on token count): shared
    expert + routed GMM MoE (scaled by `routed_scale`), all-reduced per rank
    inside `shard_map`. Serving target-model steps above the cap take stock
    `MoERunner` at trace time instead, so any minor numerical drift here only
    affects speculative acceptance or discarded profile outputs, not serving
    target logprobs. The routed GMM MoE takes the grouped matmul schedule the
    GMM custom op would (``gmm_schedule``)."""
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
        gmm_rhs_stream=gmm_schedule.rhs_stream,
        gmm_tuned_fp8_moe=gmm_schedule.tuned_fp8_moe,
    )
    if routed_scale != 1.0:
        routed = routed * routed_scale
    # Qwen2MoeMLP.forward: gate_up / down linears, SiluAndMul, and the sigmoid
    # of the replicated expert_gate linear (DeepseekV2MLP: no gate). FP8
    # linears with per-channel scales, or bf16 ones (no scales) as
    # VllmUnquantizedLinearMethod computes them: bf16 matmuls on [in, out].
    i_s = shared_w2.shape[0]
    if shared_w1_scale is None:
        gate_up = jnp.dot(x, shared_w1)
        shared = jnp.dot(jax.nn.silu(gate_up[:, :i_s]) * gate_up[:, i_s:], shared_w2)
    else:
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
    gmm_schedule: GmmFp8MoeSchedule | None = None,
    shared_gated=True,
    routed_scale=1.0,
):
    """Per-rank body of the op: the kernel up to `max_tokens`, and the in-op
    GMM fallback above `max_tokens` for modules compiled outside backbone
    warmup (e.g. MTP drafters). Ungated layers (`shared_gated=False`) pass
    `shared_gate_weight=None`, and a bf16 shared expert passes None for both
    shared scales (their operands are left out of the op, see _op_operands)."""
    start = rank[0, 1] if expert_parallel else None
    # Target-model steps above max_tokens dispatch to stock MoERunner at trace
    # time (VllmMoERunner.forward). This in-op fallback only serves modules
    # compiled outside shape_variants.warmup() (such as MTP drafters), where
    # slight numerical drift affects speculative acceptance, not target
    # logprobs.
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
            # None: the schedule off, as main's direct callers trace it.
            gmm_schedule=gmm_schedule or GmmFp8MoeSchedule(),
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
        shared_dtype=w1.dtype if shared_w1_scale is not None else shared_w1.dtype,
    )
    logger.info(
        "Fused MoE decode kernel traced for %d tokens (%s, ring %d, %s shared expert)",
        x.shape[0],
        "whole experts" if ib is None else f"blocked ib={ib}",
        nb,
        "FP8" if shared_w1_scale is not None else "bf16",
    )
    return _kernel_body(
        rank[0, :1],
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        None if shared_w1_scale is None else shared_w1_scale.reshape(1, -1),
        shared_w2,
        None if shared_w2_scale is None else shared_w2_scale.reshape(1, -1),
        shared_gate_weight.reshape(-1, 1) if shared_gated else None,
        tw,
        ti,
        n_ranks=n_ranks,
        expert_start=start,
        routed_scale=routed_scale,
    )


def _op_operands(shared_gated: bool, shared_quantized: bool) -> tuple[str, ...]:
    """The op's operands in order, the order the static-dispatch trace reads
    them in. An ungated layer has no gate operand and a bf16 shared expert no
    scale operands: each trace lifts only the placeholders it uses, and no
    dummy buffer is allocated."""
    return (
        "x",
        "w1",
        "w2",
        "w1_scale",
        "w2_scale",
        "shared_w1",
        *(("shared_w1_scale",) if shared_quantized else ()),
        "shared_w2",
        *(("shared_w2_scale",) if shared_quantized else ()),
        *(("shared_gate_weight",) if shared_gated else ()),
        "tw",
        "ti",
        "rank",
    )


def _build_op(
    mesh,
    n_ranks: int,
    topk: int,
    expert_parallel: bool,
    max_tokens: int,
    shared_gated: bool = True,
    routed_scale: float = 1.0,
    shared_quantized: bool = True,
):
    # The GMM MoE above the cap runs the grouped matmul schedule set at load,
    # as the GMM custom op does; it is baked into the program, so it is part
    # of the key.
    gmm_schedule = gmm_fp8_moe_schedule()
    key = (
        id(mesh),
        n_ranks,
        topk,
        expert_parallel,
        max_tokens,
        shared_gated,
        routed_scale,
        shared_quantized,
        gmm_schedule,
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
        gmm_schedule=gmm_schedule,
        shared_gated=shared_gated,
        routed_scale=routed_scale,
    )
    names = _op_operands(shared_gated, shared_quantized)
    # Per-rank operands are sharded on axis 0; the gate is replicated.
    in_specs = tuple(
        PartitionSpec() if name == "shared_gate_weight" else spec for name in names
    )

    def per_rank(*operands: jax.Array) -> jax.Array:
        a = dict(zip(names, operands, strict=True))
        return local(
            a["rank"],
            a["x"],
            a["w1"],
            a["w2"],
            a["w1_scale"],
            a["w2_scale"],
            a["shared_w1"],
            a.get("shared_w1_scale"),
            a["shared_w2"],
            a.get("shared_w2_scale"),
            a.get("shared_gate_weight"),
            a["tw"],
            a["ti"].astype(jnp.int32),
        )

    def fn(*operands: jax.Array) -> jax.Array:
        return jax.shard_map(
            per_rank,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=spec,
            check_vma=False,
        )(*operands)

    # torch_tpu infers static arguments from the signature's annotations:
    # every operand is a jax.Array.
    fn.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [
            inspect.Parameter(
                name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
            )
            for name in names
        ],
        return_annotation=jax.Array,
    )

    name = "pallas::fused_moe_decode" + (f"_{len(_OPS)}" if _OPS else "")
    op = jax_op(
        name,
        fn,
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
    gate weight (last entry) is None for an ungated shared expert, and both
    scales are None for a bf16 one."""
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedLinearMethod,
    )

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
    if shared_w1 is None or shared_w2 is None:
        return None
    if shared_w1_scale is None and shared_w2_scale is None:
        # A bf16 shared expert (e.g. a bf16 checkpoint with
        # QUANTIZE_ON_LOAD_PREFIXES=experts): VllmUnquantizedLinearMethod, whose
        # math the GMM fallback copies, with no scales and the weights flipped
        # to K-major ([in, out]) at load.
        if (
            shared_w1.dtype != torch.bfloat16
            or shared_w2.dtype != torch.bfloat16
            or not all(
                isinstance(
                    getattr(lin, "quant_method", None), VllmUnquantizedLinearMethod
                )
                and getattr(lin, WEIGHT_FLIPPED_ATTR, False)
                and not getattr(lin, KEEP_VLLM_LAYOUT_ATTR, False)
                for lin in (gate_up, down)
            )
        ):
            return None
    elif (
        shared_w1_scale is None
        or shared_w2_scale is None
        # Per-channel FP8 linears are stored K-major ([in, out]) with a 1-D
        # scale.
        or shared_w1_scale.dim() != 1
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
        None if shared_w1_scale is None else shared_w1_scale.data,
        shared_w2.data,
        None if shared_w2_scale is None else shared_w2_scale.data,
        None if shared_gate_weight is None else shared_gate_weight.data,
    )


def _admit(runner, n_ranks: int) -> tuple[tuple, bool, float] | None:
    """(shared-expert tensors, expert_parallel, routed scale) for an eligible
    layer, else None."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
    from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported
    from vllm_torchtpu.layers.adapter.quantization.fp8 import (
        VllmFp8MoEMethodTPU,
        moe_owns_collectives,
    )
    from vllm_torchtpu.layers.adapter.routing_moe import routing_moe_supported

    if not isinstance(runner, VllmMoERunner):
        return None
    cfg = runner.moe_config
    par = cfg.moe_parallel_config
    qm = runner._quant_method
    layer = runner.routed_experts
    if par.dp_size != 1 or par.pcp_size != 1:
        return None
    expert_parallel = bool(par.use_ep)
    sharded_ok = par.ep_size == n_ranks if expert_parallel else par.tp_size == n_ranks
    # TP attention over the whole mesh: every rank holds every token and one
    # shared-expert slice, and MoERunner runs no DP/PCP collective after the op.
    sharded_ok = sharded_ok and get_tensor_model_parallel_world_size() == n_ranks
    if not isinstance(qm, VllmFp8MoEMethodTPU) or not sharded_ok:
        return None
    if qm.served_before_fused_decode(layer) is not None:
        # apply_monolithic serves the layer by another path before this
        # kernel's check; armed as well, the runner would drop the shared
        # expert and the all-reduce that path's output needs.
        return None
    slots = cast(torch.Tensor, layer.w13_weight).shape[0]
    if expert_placement.primary_experts(layer) not in (None, slots):
        # The layer holds copy slots after its primaries (an expert placement
        # with copies); the kernel would serve every slot as a primary.
        return None
    if qm._tpu_activation_str != "silu":
        return None
    if qm._tpu_topk_weights_float32:
        # The kernel rounds the top-k weights to bfloat16.
        return None
    # Stand down when a fused EP or routing MoE kernel serves this layer so
    # runner-level decode dispatch does not run decode ahead of
    # apply_monolithic's kernel path.
    if (
        qm._use_adaptive_fused_moe
        or fused_moe_ep_supported(qm)
        or routing_moe_supported(qm)
    ):
        logger.info_once(
            "FUSED_MOE_DECODE_KERNEL: a fused EP or routing MoE kernel serves "
            "this layer; the fused MoE decode kernel stands down on it."
        )
        return None
    # Stand down when the MoE takes vLLM's collectives
    # (TPU_MOE_COLLECTION_CHUNK_SIZE > 0 or TPU_MOE_FP8_ALL_GATHER), so those
    # layers keep pipelined_fused_moe_gmm for every token count.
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
    shared_w1, shared_w1_scale, shared_w2, _, shared_gate_weight = shared
    if shared_w1_scale is None and getattr(cfg, "in_dtype", None) != torch.bfloat16:
        # The kernel feeds the bf16 shared expert the hidden states as they
        # are, so they must be bf16 too.
        return None
    w1 = cast(torch.Tensor, layer.w13_weight)
    w2 = cast(torch.Tensor, layer.w2_weight)
    w1_scale = cast(torch.Tensor, layer.w13_weight_scale_inv)
    w2_scale = cast(torch.Tensor, layer.w2_weight_scale_inv)
    e, h, two_i = w1.shape
    i = two_i // 2
    i_s = shared_w2.shape[0]  # the shared expert is a TP slice, even under EP
    # Decline padded hidden dims on every armed layer: the runner-level decode
    # dispatch fast path skips MoERunner._maybe_pad_hidden_states and output
    # truncation, and the decode kernel requires unpadded
    # hidden_dim == w1.shape[1].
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
        or h % Q_BLOCK
        or h % (n_ranks * 128)
        or i_s % 128
        or i_s > i
        or tuple(shared_w1.shape) != (h, 2 * i_s)
        or (shared_gate_weight is not None and shared_gate_weight.numel() != h)
    ):
        return None
    return shared, expert_parallel, routed_scale


def _check_vmem(
    max_tokens: int, layer, i_s: int, n_ranks: int, shared_bf16: bool = False
) -> None:
    """Refuse a token cap the kernel cannot be built for, at arming rather than
    as a Mosaic VMEM error when the first bucket above it compiles."""
    e, h, two_i = layer.w13_weight.shape
    weight_dtype = jnp.dtype(str(layer.w13_weight.dtype).removeprefix("torch."))
    need = vmem_bytes(
        max_tokens,
        h,
        two_i // 2,
        i_s,
        e,
        n_ranks,
        weight_dtype,
        shared_dtype=jnp.bfloat16 if shared_bf16 else None,
    )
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


def arm_fused_moe_decode(model: torch.nn.Module, what: str = "model") -> int:
    """Arm every eligible MoE layer of `model`; returns how many were armed.

    Collective over the EP group when EP is on: every rank must call it."""
    if not envs.FUSED_MOE_DECODE_KERNEL:
        return 0
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
        check_upstream_forward_signature,
    )

    runners = [m for m in model.modules() if isinstance(m, MoERunner)]
    if not runners:
        return 0
    try:
        mesh = build_ep_mesh()
        if mesh is None:
            mesh = build_single_rank_mesh()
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
            (
                getattr(r, "layer_name", "?"),
                ep,
                shared[4] is not None,
                scale,
                shared[1] is not None,
            )
            for r, shared, ep, scale in plan
        ),
    )
    _check_same_arming_on_every_rank(signature, what)
    if plan:
        check_upstream_forward_signature()
    armed = 0
    for runner, shared, expert_parallel, routed_scale in plan:
        layer = runner.routed_experts
        w13_weight = cast(torch.Tensor, layer.w13_weight)
        shared_quantized = shared[1] is not None
        _check_vmem(
            max_tokens, layer, shared[2].shape[0], n_ranks, not shared_quantized
        )
        start = get_experts_start(layer) or 0
        if _RANK_BUFFER is None:
            _RANK_BUFFER_INDEX = 0 if n_ranks == 1 else ep_mesh_index()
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
                shared_quantized,
            ),
        )
        setattr(qm, _QM_STATIC_DISPATCH_ATTR, True)
        # Keep runner._shared_experts and runner.routed_scaling_factor intact
        # so VllmMoERunner.forward dispatches m <= max_tokens to the kernel and
        # m > max_tokens to the unmodified stock MoERunner path.
        object.__setattr__(runner, RUNNER_MAX_TOKENS_ATTR, max_tokens)
        object.__setattr__(runner, RUNNER_SHARED_QUANTIZED_ATTR, shared_quantized)
        object.__setattr__(runner, RUNNER_ARMED_ATTR, True)
        armed += 1
    # Every rank logs: the evidence that all ranks armed the same layers.
    logger.info(
        "Armed the fused MoE decode kernel on %d of %d MoE layers of the %s "
        "(ep_mesh_index %s, experts_start %s, %d ranks, "
        "shared gate %s, shared FP8 %s, routed_scale %s, up to %d tokens; "
        "stock MoERunner above in warmup/eager, in-op GMM for modules "
        "compiled outside warmup)",
        armed,
        len(runners),
        what,
        _RANK_BUFFER_INDEX if armed else None,
        _RANK_BUFFER_START if armed else None,
        n_ranks,
        sorted({s[2] for s in signature[1]}),
        sorted({s[4] for s in signature[1]}),
        sorted({s[3] for s in signature[1]}),
        max_tokens,
    )
    return armed


def _invoke_op(
    op: Any,
    base_args: tuple[torch.Tensor | None, ...],
    shared_gate_weight: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    # A bf16 shared expert's scales are None; the op has no operands for them
    # (_op_operands).
    args = [a for a in base_args if a is not None]
    if shared_gate_weight is not None:
        return op(*args, shared_gate_weight, topk_weights, topk_ids, _RANK_BUFFER)
    return op(*args, topk_weights, topk_ids, _RANK_BUFFER)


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
    """Runner-level ``m <= max_tokens`` entry point for decode dispatch.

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
    # A bf16 shared expert, as arming found it, has no scales (None, left
    # out of the op).
    shared_quantized = getattr(runner, RUNNER_SHARED_QUANTIZED_ATTR, True)
    shared_w1 = mlp.gate_up_proj.weight
    shared_w1_scale = mlp.gate_up_proj.weight_scale if shared_quantized else None
    shared_w2 = mlp.down_proj.weight
    shared_w2_scale = mlp.down_proj.weight_scale if shared_quantized else None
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
    # n-gram. Every model-backed TPU proposer keeps its module in draft_model.
    draft = getattr(getattr(model_runner, "drafter", None), "draft_model", None)
    if isinstance(draft, torch.nn.Module) and draft is not model_runner.model:
        armed += arm_fused_moe_decode(draft, "draft model")
    return armed
