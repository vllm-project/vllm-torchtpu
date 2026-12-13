# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Torch bridge for kernels/experimental/moe_tp_decode (USE_MOE_TP_DECODE_KERNEL).

Under MoE tensor parallelism vLLM runs the shared expert, scales and adds the
routed output, and all-reduces the sum over the TP group. For an armed layer
one torch op does all of it: at the token counts the kernel admits (16, 32 and 64)
one Pallas call per rank covers routing, the shared expert, the routed experts
and the all-reduce (counts below 16, and with TPU_MOE_TP_DECODE_PAD_ROWS counts
between two of them, run it on the next count with trailing padding rows);
every other count runs the usual TP path (router top-k, fused_moe_func, the
shared expert's linears) and a psum in the same exported program. The token
count is static there, so one torch op serves every bucket. The op's output
is reduced, so arming also takes the shared expert and the routed scale off
the runner, and VllmMoERunner._fused_output_is_reduced turns the runner's
all-reduce off for that layer.

`arm` runs once at the end of TPUModelRunner.load_model, when the weights,
the MTP drafter and the token-padding mask exist. It is collective over the TP
group: every rank must arm the same layers (a rank that skips the kernel would
leave its peers waiting in its barrier), so the ranks compare an arming
signature and raise on a mismatch, then run the kernel's all-reduce once on
known inputs through the op's mesh and rank operand.

Expert range: with --enable-expert-parallel and TPU_MOE_EP_TP_SIZE (EP between
groups of consecutive ranks, TP inside one), a rank holds its group's block of
experts at its TP slice of I. The kernel then takes the block's first global
expert id (runtime data) and computes those experts only; routing still runs
over every expert and the in-kernel all-reduce still sums every rank of the
op's mesh (the whole EP x TP world), whose partials together cover every
(expert, column) once. Other token counts run the layer's EP path
(fused_moe_func with use_ep and experts_start: SparseCore ragged gather, local
grouped GEMMs, ragged gather-reduce) plus the shared expert and a psum, so
prefill and mixed batches keep the EP x TP routed kernels.

Prefill kernel: with FUSED_MOE_PREFILL_KERNEL=1, a TP-expert layer (no EP)
runs the steps of more than FUSED_MOE_DECODE_KERNEL_MAX_TOKENS tokens through
kernels/experimental/fused_moe_prefill (routed and shared experts, combine and
all-reduce) instead of the usual path and a psum: the same kernel and the same
cut-over as under FUSED_MOE_DECODE_KERNEL, which this op stands down for.
FUSED_MOE_PREFILL_KERNEL_V2 swaps in its stage-A build (per-row activation
scales) where the layer's experts fit whole.

Row-gathered kernel: with TPU_MOE_TP_DECODE_RG_MIN_ROWS, token counts from
there up run kernels/experimental/moe_tp_decode/kernel_rg.py instead of the
kernel: the same operands, routing, all-reduce and output bits, but each
streamed expert multiplies only its routed rows.
TPU_MOE_TP_DECODE_INCUMBENT_MAX_ROWS keeps the kernel to the smaller counts,
so a count kernel_rg does not admit takes the usual path.
"""

import dataclasses
import faulthandler
import hashlib
import os
import weakref
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas
from vllm.distributed import parallel_state

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh, ep_mesh_index, get_ep_group
from vllm_torchtpu.kernels.experimental import moe_tp_decode as kernel
from vllm_torchtpu.kernels.experimental import rotated_collectives
from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
    combine_scatter,
    fused_moe_prefill,
    plan_blocks,
    row_all_gather,
)
from vllm_torchtpu.kernels.experimental.fused_moe_prefill.fused_moe_prefill_kernel_v2 import (  # noqa: E501
    _as_words,
    _from_words,
    _quantize_rows,
    fused_moe_prefill_stage_a,
    gather_routes,
    gather_rows,
    own_rows,
    rotated_scatter_rows,
    scatter_rows,
    token_chunks,
)
from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce, kernel_rg
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.kernels.router_topk import select as router_select
from vllm_torchtpu.kernels.router_topk import select_bias as router_select_bias
from vllm_torchtpu.layers.adapter import moe_routing, token_padding
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_OP_ATTR = "_moe_tp_decode_op"
# TPU_FUSED_ADD_RMSNORM_QUANT_MOE: the op variant that also takes the norm's fp8
# rows and scales (set by rmsnorm.arm_prequant_moe), and the slot it reads them
# from on the FusedMoE layer.
_OP_PREQUANT_ATTR = "_moe_tp_decode_op_prequant"
PREQUANT_MOE_ATTR = "_tpu_prequant_moe_slot"
# TPU_PREFILL_SEQ_PARALLEL: the op variants that take and return this core's
# rows of the step (set by arm_token_split_op), and the slot on the FusedMoE
# layer through which the decoder layer asks for them.
_OP_SPLIT_ATTR = "_moe_tp_decode_op_split"
_OP_SPLIT_PREQUANT_ATTR = "_moe_tp_decode_op_split_prequant"
TOKEN_SPLIT_MOE_ATTR = "_tpu_token_split_moe_slot"
# Non-persistent buffers of an armed layer: the shared expert's tensors (the
# parameters themselves, not views: a view handed to the op is re-materialized
# on every call), the f32 correction bias and this rank's mesh index.
_BUFFERS = (
    "_moe_tp_decode_sw13",
    "_moe_tp_decode_ss13",
    "_moe_tp_decode_sw2",
    "_moe_tp_decode_ss2",
    "_moe_tp_decode_bias",
    "_moe_tp_decode_rank",
    "_moe_tp_decode_e0",
)
# A wrong rank or mesh hangs the self-test's all-reduce: dump every stack and
# exit instead.
SELFTEST_TIMEOUT_S = 300
_SUM_FLOOR = 1e-20
# fused_moe_prefill quantizes x per 512 columns; the hidden size must divide.
_PREFILL_Q_BLOCK = 512

_OPS: dict[tuple, Any] = {}
_SELFTEST_OPS: dict[all_reduce.AllReduceSpec, Any] = {}
_RANK_BUFFER: torch.Tensor | None = None
# TPU_MOE_TP_DECODE_SHARED_META: one experts_start buffer per (device, value).
_E0_BUFFERS: dict[tuple[str, int], torch.Tensor] = {}
# TPU_MOE_PREFILL_ROTATED_COLLECTIVES: (chip coords, core on chip) per mesh
# index of each op mesh the rotated collectives run over (None: XLA's).
_ROTATED_PLACES: dict[Any, list | None] = {}
# TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER: the same per EP op mesh, found
# by arm_token_split_op (None: XLA's reduce-scatter).
_EP_SCATTER_PLACES: dict[Any, list | None] = {}
_SELFTEST_DONE = False
_SELFTESTED_BUCKETS: set[tuple[int, int]] = set()
_RUNNER_REF_ATTR = "_tpu_moe_runner_ref"


@dataclasses.dataclass(frozen=True)
class _Topology:
    mesh: Any
    mesh_index: int
    dp_size: int = 1


@dataclasses.dataclass(frozen=True)
class _OpStatics:
    topk: int
    routed_scale: float
    activation: str
    use_sparse_core: bool
    onehot_threshold: int
    # Expert range: weights hold a linear block of experts per EP group, and
    # the psum path runs the EP routed path (use_ep, experts_start).
    use_ep: bool = False
    # TPU_MOE_ROUTER_TOPK_BIAS: the psum path picks experts as the layer does
    # (router_topk.select_bias; same ids and weights as select on scores+bias).
    router_bias: bool = False
    # FUSED_MOE_PREFILL_KERNEL on a TP-expert layer: token counts above this
    # run the fused MoE prefill kernel instead of the psum path. None = off.
    prefill_above: int | None = None
    # TPU_MOE_TP_DECODE_FAST: the kernel's fast schedule (same output bits).
    fast: bool = False
    # TPU_MOE_TP_DECODE_HBM_OPERANDS: the kernel's 8 weight operands constrained
    # to HBM (it DMAs them itself; no XLA VMEM staging copy). Same bits.
    hbm_operands: bool = False
    # TPU_MOE_TP_DECODE_AG_PAIRS: the all-reduce paths that exchange at least
    # this many rows all-gather by chip pairs (0: none). Same bits.
    ag_pairs: int = 0
    # TPU_MOE_TP_DECODE_EXCHANGE_PIECES: the all-reduce paths that exchange at
    # least this many rows exchange by lane-group piece (reduce-scatter and
    # all-gather overlap; 0: none). Same bits.
    exchange_pieces: int = 0
    # TPU_MOE_TP_DECODE_RS_PAIRS / TPU_MOE_TP_DECODE_AR_WIRE: the all-reduce
    # paths that exchange at least rs_pairs rows run a 2-stage chip-paired
    # reduce-scatter over ar_wire ("bf16", "int16", or "int8"; 0: flat RS).
    rs_pairs: int = 0
    ar_wire: str = "bf16"
    ar_fast_pairs: bool = False
    # Opt-in all-reduce schedule knobs (read via os.getenv, default off).
    ar_hop_xor: int = 0
    ar_fp_pieces: int = 1
    ar_flat_opt: bool = False
    ar_small_fold: str = ""
    # TPU_MOE_TP_DECODE_PAD_ROWS: a token count between two kernel row counts
    # runs the kernel on the next one (see _kernel_rows). Same bits per row.
    pad_rows: bool = False
    # TPU_MOE_TP_DECODE_HALF_N_CHUNK: above 64 rows, the kernel's second
    # matmul in 256-column output chunks instead of 512. Same bits.
    half_n_chunk: bool = False
    # TPU_MOE_TP_DECODE_GATHER_DOWN: the kernel's second matmul and its
    # accumulation on the 8-row groups holding the expert's rows only. Same
    # bits (finite weights and scales).
    gather_down: bool = False
    # TPU_MOE_TP_DECODE_MXU_ORDER: each ring step interleaves the next
    # expert's gate_up blocks with the current expert's second-matmul chunks
    # in program order. Same bits; no effect with gather_down.
    mxu_order: bool = False
    # Packed FP4 routed weights (MOE_REQUANTIZE_WEIGHT_DTYPE=fp4, gmm_v2 path)
    # under TPU_PREFILL_SEQ_PARALLEL_EP: jnp.float4_e2m1fn, else None (FP8).
    rhs_quant_dtype: Any = None
    # TPU_MOE_TP_DECODE_RG_MIN_ROWS: row counts from here up run the row-gathered
    # kernel (fast schedule only; same output bits). 0 = off.
    rg_min_rows: int = 0
    # TPU_MOE_TP_DECODE_INCUMBENT_MAX_ROWS: the incumbent kernel only up to this
    # many rows (0 = no cap); above it, rows the row-gathered kernel does not
    # take run the usual path.
    incumbent_max_rows: int = 0


def _resolve_ar_rs_pairs(ag_pairs: int) -> tuple[int, str]:
    """Resolve ``(rs_pairs, ar_wire)`` from env.

    An explicit ``TPU_MOE_TP_DECODE_RS_PAIRS`` always wins (``0`` disables
    chip-paired reduce-scatter). If unset and ``TPU_MOE_TP_DECODE_AR_WIRE``
    selects a non-default wire (``int16`` or ``int8``) alongside
    ``TPU_MOE_TP_DECODE_AG_PAIRS > 0``, inherit ``ag_pairs``.
    """
    rs_pairs = int(envs.TPU_MOE_TP_DECODE_RS_PAIRS)
    ar_wire = (envs.TPU_MOE_TP_DECODE_AR_WIRE or "bf16").strip().lower()
    if (
        rs_pairs == 0
        and not envs.is_set("TPU_MOE_TP_DECODE_RS_PAIRS")
        and ar_wire != "bf16"
        and ag_pairs > 0
    ):
        return ag_pairs, ar_wire
    return rs_pairs, (ar_wire if rs_pairs > 0 else "bf16")


def _env_bool(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def _resolve_ar_opts(
    rs_pairs: int, ar_fast_pairs: bool
) -> tuple[bool, int, bool, str]:
    """Resolve opt-in all-reduce schedule overrides via os.getenv without
    registering new envs.py keys (preserves compile caches when unset)."""
    ar_hop_opt = _env_bool("TPU_MOE_TP_DECODE_AR_HOP_OPT")
    raw_fp_pieces = os.getenv("TPU_MOE_TP_DECODE_AR_FP_PIECES", "").strip()
    ar_fp_pieces = int(raw_fp_pieces) if raw_fp_pieces else 1
    if not (ar_fast_pairs and rs_pairs > 0) or ar_fp_pieces < 2:
        ar_fp_pieces = 1
    ar_flat_opt = _env_bool("TPU_MOE_TP_DECODE_AR_FLAT_OPT")
    ar_small_fold = os.getenv("TPU_MOE_TP_DECODE_AR_SMALL_FOLD", "").strip().lower()
    return ar_hop_opt, ar_fp_pieces, ar_flat_opt, ar_small_fold


def _ar_opt_kwargs(
    ar_hop_xor: int,
    ar_fp_pieces: int,
    ar_flat_opt: bool,
    ar_small_fold: str,
) -> dict[str, Any]:
    """Non-default all-reduce kwargs (empty when all opt-in knobs are off)."""
    out: dict[str, Any] = {}
    if ar_hop_xor:
        out["ar_hop_xor"] = ar_hop_xor
    if ar_fp_pieces > 1:
        out["ar_fp_pieces"] = ar_fp_pieces
    if ar_flat_opt:
        out["ar_flat_opt"] = True
    if ar_small_fold:
        out["ar_small_fold"] = ar_small_fold
    return out


@dataclasses.dataclass(frozen=True)
class _Admitted:
    shared: tuple[Any, ...]  # sw13, ss13, sw2, ss2
    rows: tuple[int, ...]  # the token counts the kernel admits
    hidden: int
    statics: _OpStatics
    experts_start: int  # first global expert of this rank's block (0 under TP)


def bind_routed_experts_runner(runner: Any) -> None:
    """Link ``runner.routed_experts`` back to ``runner`` via a weakref so
    load-time weight hooks can run the same runner-level admission check as
    ``arm()`` without creating an ``nn.Module`` cycle."""
    routed = getattr(runner, "routed_experts", None)
    if routed is not None:
        setattr(routed, _RUNNER_REF_ATTR, weakref.ref(runner))


def routed_experts_runner(layer: Any) -> Any | None:
    """Return the ``MoERunner`` owning ``layer``, or ``None`` if unbound."""
    ref = getattr(layer, _RUNNER_REF_ATTR, None)
    return None if ref is None else ref()


def moe_tp_decode_supported(quant_method: Any) -> bool:
    """Whether arming gave this layer's quant method the op."""
    return getattr(quant_method, _OP_ATTR, None) is not None


def _sds(t: torch.Tensor | jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
    if isinstance(t, jax.ShapeDtypeStruct):
        return t
    shape = tuple(t.shape)
    if (
        hasattr(torch, "float4_e2m1fn_x2")
        and t.dtype == torch.float4_e2m1fn_x2
        and shape
    ):
        shape = (*shape[:-1], shape[-1] * 2)
    return jax.ShapeDtypeStruct(shape, pallas.pallas.TORCH_TO_JAX_DTYPE_MAP[t.dtype])


def _topology() -> _Topology | str:
    """The op's 1-D mesh over the TP group and this rank's index in it, or a
    refusal reason. Collective: build_ep_mesh gathers device ids."""
    try:
        tp = parallel_state.get_tp_group()
    except (AssertionError, AttributeError, RuntimeError):
        return "the TP group is not initialized"
    ep = get_ep_group()
    if ep is None:
        return "no EP group (the TP group has one device)"
    tp_ranks = tuple(int(r) for r in tp.ranks)
    ep_ranks = tuple(int(r) for r in ep.ranks)
    if tp_ranks != ep_ranks:
        return f"TP ranks {tp_ranks} != EP ranks {ep_ranks} (needs dp 1, pcp 1)"
    try:
        world = torch.distributed.get_world_size()
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        return "torch.distributed is not initialized"
    if len(tp_ranks) != world:
        return f"the TP group has {len(tp_ranks)} of {world} ranks"
    mesh = build_ep_mesh()
    mesh_index = ep_mesh_index()
    assert mesh is not None and mesh_index is not None  # the EP group exists
    return _Topology(mesh=mesh, mesh_index=mesh_index)


def _unflipped_fp8_linear_sds(
    lin: Any,
) -> tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct] | str:
    """Predict post-load ``(weight, weight_scale)`` shapes/dtypes for a
    shared-expert ``VllmFp8LinearMethodTPU`` whose ``process_weights_after_loading``
    has not run yet (``MoERunner`` registers ``routed_experts`` before
    ``_shared_experts``)."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import _get_linear_quant_config

    qm = lin.quant_method
    quant_cfg = getattr(qm, "quant_config", None)
    online_fp8 = bool(getattr(qm, "online_fp8", False))
    linear_quant_cfg = getattr(qm, "_linear_quant_config", None)
    if quant_cfg is None and not online_fp8 and linear_quant_cfg is None:
        return "a shared-expert weight is not K-major"
    if getattr(lin, "weight", None) is None or lin.weight.dim() != 2:
        return "a shared-expert weight is not K-major"
    n_out, k_in = (int(d) for d in lin.weight.shape)
    is_fp8_ckpt = bool(getattr(quant_cfg, "is_checkpoint_fp8_serialized", False))
    if not is_fp8_ckpt and online_fp8:
        policy = getattr(qm, "online_fp8_policy", None)
        if lin.weight.dtype != torch.bfloat16 or policy is None:
            return "the shared expert is not FP8 with per-channel scales"
        if policy.weight_scheme == "per_block":
            return "the shared expert is not FP8 with per-channel scales"
        scale_shape = (1,) if policy.weight_scheme == "per_tensor" else (n_out,)
    else:
        if linear_quant_cfg is None:
            linear_quant_cfg = _get_linear_quant_config(
                getattr(qm, "linear_config", None)
            )
        _name, requant_dtype, requant_block_size, blockwise_kernel = linear_quant_cfg
        if requant_block_size is not None and k_in < requant_block_size:
            blockwise_kernel = False
        if requant_dtype != torch.float8_e4m3fn or blockwise_kernel:
            return "the shared expert is not FP8 with per-channel scales"
        scale_shape = (n_out,)
    return (
        jax.ShapeDtypeStruct((k_in, n_out), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct(scale_shape, jnp.float32),
    )


def _shared_slice(runner: Any, *, pre_load: bool = False) -> tuple[Any, ...] | str:
    """This rank's shared-expert tensors (w13 [D, 2Fs], s13 [2Fs], w2 [Fs, D],
    s2 [D]), or a refusal reason."""
    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        WEIGHT_FLIPPED_ATTR,
    )
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    if runner.shared_experts is None:
        return "no shared expert"
    mlp = runner.shared_experts._layer
    gate_up = getattr(mlp, "gate_up_proj", None)
    down = getattr(mlp, "down_proj", None)
    if gate_up is None or down is None:
        return "the shared expert has no gate_up_proj / down_proj"
    out: list[Any] = []
    for lin in (gate_up, down):
        if not isinstance(lin.quant_method, VllmFp8LinearMethodTPU):
            return "a shared-expert linear is not VllmFp8LinearMethodTPU"
        flipped = getattr(lin, WEIGHT_FLIPPED_ATTR, False)
        if getattr(lin, KEEP_VLLM_LAYOUT_ATTR, False) or (not flipped and not pre_load):
            return "a shared-expert weight is not K-major"
        if lin.bias is not None:
            return "a shared-expert linear has a bias"
        if flipped:
            if lin.weight.dtype != torch.float8_e4m3fn or lin.weight_scale.dim() != 1:
                return "the shared expert is not FP8 with per-channel scales"
            out.extend((lin.weight.data, lin.weight_scale.data))
        else:
            predicted = _unflipped_fp8_linear_sds(lin)
            if isinstance(predicted, str):
                return predicted
            out.extend(predicted)
    if down.reduce_results:
        return "the shared expert reduces its own output"
    return tuple(out)


def _admit(runner, n_ranks: int) -> _Admitted | str:
    """What arming needs for this runner, or why it keeps the usual path."""
    from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
        ZeroExpertRouter,
    )

    from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported
    from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
        enable_pipelined_collective_and_compute,
    )
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

    layer = runner.routed_experts
    qm = layer.quant_method
    cfg = runner.moe_config
    par = cfg.moe_parallel_config
    if type(qm) is not VllmFp8MoEMethodTPU:
        return f"quant method {type(qm).__name__} is not VllmFp8MoEMethodTPU"
    if qm._tpu_activation_str != "silu":
        return f"activation {qm._tpu_activation_str!r} is not silu"
    if qm._use_adaptive_fused_moe or fused_moe_ep_supported(qm):
        return "a fused EP MoE kernel serves this layer"
    if envs.FUSED_MOE_DECODE_KERNEL:
        return "FUSED_MOE_DECODE_KERNEL is set; moe_tp_decode stands down"
    # Same test as apply_monolithic's owns_collectives: those paths run their own
    # collectives, so the layer keeps them.
    if enable_pipelined_collective_and_compute() or envs.TPU_MOE_FP8_ALL_GATHER:
        return (
            "the MoE path owns its collectives "
            "(TPU_MOE_COLLECTION_CHUNK_SIZE or TPU_MOE_FP8_ALL_GATHER)"
        )
    if par.use_ep:
        # Expert range over EP x TP weights: the partials of all ep x tp ranks
        # meet in the kernel's all-reduce over the op's n_ranks mesh.
        if par.ep_size * par.tp_size != n_ranks:
            return (
                f"needs EP x TP MoE over {n_ranks} ranks "
                f"(ep {par.ep_size}, tp {par.tp_size})"
            )
        if getattr(layer, "expert_placement_strategy", "linear") != "linear":
            return "EP placement is not linear"
        if layer.w13_weight.shape[0] * par.ep_size != layer.global_num_experts:
            return (
                f"{layer.w13_weight.shape[0]} local experts x ep {par.ep_size} != "
                f"{layer.global_num_experts} experts"
            )
        experts_start = moe_routing.get_experts_start(layer)
        assert experts_start is not None  # use_ep
    elif par.tp_size != n_ranks:
        return f"needs TP MoE over {n_ranks} ranks (ep {par.ep_size}, tp {par.tp_size})"
    else:
        experts_start = 0
    if par.dp_size != 1 or par.pcp_size != 1 or cfg.is_sequence_parallel:
        return "needs dp 1, pcp 1 and no sequence-parallel MoE"
    if par.enable_eplb:
        return "EPLB is on"
    if runner.gate is None or runner.shared_expert_gate is not None:
        return "needs the runner to hold the gate and no shared-expert gate"
    if runner.routed_input_transform is not None:
        return "a routed input transform is set"
    if runner.routed_output_transform is not None:
        return "a routed output transform is set"
    if cfg.skip_final_all_reduce:
        return "skip_final_all_reduce is set"
    if isinstance(runner.router, ZeroExpertRouter):
        return "zero-expert router"
    if (
        getattr(layer, "w13_bias", None) is not None
        or getattr(layer, "w2_bias", None) is not None
    ):
        return "the routed experts have biases"
    grouped = (
        layer.use_grouped_topk
        and layer.num_expert_group > 1
        and layer.topk_group < layer.num_expert_group
    )
    if layer.scoring_func != "sigmoid" or not layer.renormalize or grouped:
        return "routing is not sigmoid + renormalized ungrouped top-k"
    if layer.e_score_correction_bias is None:
        return "no e_score_correction_bias"
    if layer.custom_routing_function is not None:
        return "custom routing function"
    if getattr(layer, "hash_indices_table", None) is not None:
        return "hash routing"
    if moe_routing._SIMULATION_STRATEGY is not None:
        return "routing simulation is on"
    if moe_routing._ROUTER_TOPK != "rowmax":
        return f"TPU_MOE_ROUTER_TOPK={moe_routing._ROUTER_TOPK} (needs rowmax)"
    if layer.routed_scaling_factor != 1.0:
        return f"layer routed_scaling_factor {layer.routed_scaling_factor} != 1"
    if not kernel.exact_in_bf16(runner.routed_scaling_factor):
        return f"routed_scaling_factor {runner.routed_scaling_factor} is not bf16"
    shared = _shared_slice(runner)
    if isinstance(shared, str):
        return shared
    hidden = shared[0].shape[0]
    experts = layer.global_num_experts
    topk = int(cfg.experts_per_token)
    gather_down = bool(envs.TPU_MOE_TP_DECODE_GATHER_DOWN)
    mxu_order = bool(envs.TPU_MOE_TP_DECODE_MXU_ORDER)
    rhs_quant_dtype = getattr(qm, "_rhs_quant_dtype", None)
    if rhs_quant_dtype is not None and (
        rhs_quant_dtype != jnp.float4_e2m1fn or layer.w13_weight.dtype != torch.uint8
    ):
        return "packed FP4 routed weights need uint8 float4_e2m1fn weights"
    fast = bool(envs.TPU_MOE_TP_DECODE_FAST)
    ag_pairs = int(envs.TPU_MOE_TP_DECODE_AG_PAIRS)
    exchange_pieces = int(envs.TPU_MOE_TP_DECODE_EXCHANGE_PIECES)
    rs_pairs, ar_wire = _resolve_ar_rs_pairs(ag_pairs)
    ar_fast_pairs = bool(envs.TPU_MOE_TP_DECODE_AR_FAST_PAIRS) and rs_pairs > 0
    _, ar_fp_pieces, ar_flat_opt, ar_small_fold = _resolve_ar_opts(
        rs_pairs, ar_fast_pairs
    )
    ar_opts = _ar_opt_kwargs(0, ar_fp_pieces, ar_flat_opt, ar_small_fold)
    rg_min_rows = int(envs.TPU_MOE_TP_DECODE_RG_MIN_ROWS)
    incumbent_max_rows = int(envs.TPU_MOE_TP_DECODE_INCUMBENT_MAX_ROWS)
    if rhs_quant_dtype is not None and par.use_ep:
        rows = ()
    else:
        weights = (
            layer.e_score_correction_bias,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale_inv,
            layer.w2_weight_scale_inv,
            *shared,
        )
        w_sds = tuple(_sds(t) for t in weights)

        def _row_served(m: int) -> bool:
            if not _kernel_row_ok(m):
                return False
            x_sds = jax.ShapeDtypeStruct((m, hidden), jnp.bfloat16)
            s_sds = jax.ShapeDtypeStruct((m, experts), jnp.float32)
            if (
                rg_min_rows
                and fast
                and m >= rg_min_rows
                and kernel_rg.can_use_moe_tp_decode_rg(
                    x_sds,
                    s_sds,
                    *w_sds,
                    topk=topk,
                    n_ranks=n_ranks,
                    ag_pairs=ag_pairs,
                    exchange_pieces=exchange_pieces,
                    rs_pairs=rs_pairs,
                    ar_wire=ar_wire,
                    ar_fast_pairs=ar_fast_pairs,
                )
            ):
                return True
            if incumbent_max_rows and m > incumbent_max_rows:
                return False
            return kernel.can_use_moe_tp_decode(
                x_sds,
                s_sds,
                *w_sds,
                topk=topk,
                n_ranks=n_ranks,
                gather_down=gather_down,
                mxu_order=mxu_order,
                ag_pairs=ag_pairs,
                exchange_pieces=exchange_pieces,
                rs_pairs=rs_pairs,
                ar_wire=ar_wire,
                ar_fast_pairs=ar_fast_pairs,
                **ar_opts,
            )

        rows = tuple(m for m in kernel.row_buckets() if _row_served(m))
        if not rows:
            return (
                f"the kernel admits no token count (w13 {list(layer.w13_weight.shape)} "
                f"{layer.w13_weight.dtype}, shared w13 {list(shared[0].shape)})"
            )
    statics = _OpStatics(
        topk=topk,
        routed_scale=float(runner.routed_scaling_factor),
        activation=qm._tpu_activation_str,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_threshold=resolve_onehot_permute_threshold(),
        use_ep=bool(par.use_ep),
        router_bias=bool(moe_routing._ROUTER_TOPK_BIAS),
        prefill_above=(
            envs.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS
            if envs.FUSED_MOE_PREFILL_KERNEL
            and not par.use_ep
            and rhs_quant_dtype is None
            and hidden % _PREFILL_Q_BLOCK == 0
            else None
        ),
        fast=fast,
        ag_pairs=ag_pairs,
        exchange_pieces=exchange_pieces,
        rs_pairs=rs_pairs,
        ar_wire=ar_wire,
        ar_fast_pairs=ar_fast_pairs,
        ar_fp_pieces=ar_fp_pieces,
        ar_flat_opt=ar_flat_opt,
        ar_small_fold=ar_small_fold,
        pad_rows=bool(envs.TPU_MOE_TP_DECODE_PAD_ROWS),
        half_n_chunk=bool(envs.TPU_MOE_TP_DECODE_HALF_N_CHUNK),
        gather_down=gather_down,
        mxu_order=mxu_order,
        rhs_quant_dtype=rhs_quant_dtype,
        rg_min_rows=rg_min_rows,
        incumbent_max_rows=incumbent_max_rows,
    )
    return _Admitted(
        shared=shared,
        rows=rows,
        hidden=hidden,
        statics=statics,
        experts_start=int(experts_start),
    )


def _route(x, scores, bias, is_pad, st):
    """select_experts as the unarmed path runs it (ids from the biased scores,
    renormalized unbiased weights in bf16), then
    zero_routing_weights_for_padding: (weights, ids)."""
    bias = bias.astype(jnp.float32)
    if st.router_bias:
        w, ids = router_select_bias(scores, bias[None, :], st.topk)
    else:
        _, ids = router_select(scores + bias[None, :], st.topk)
        w = jnp.take_along_axis(scores, ids, axis=-1)
    total = jnp.sum(w, axis=-1, keepdims=True)
    # torch.clamp(min=1e-20) keeps NaN; a fused jnp.maximum may not (XLA CPU).
    total = jnp.where(jnp.isnan(total), total, jnp.maximum(total, _SUM_FLOOR))
    w = (w / total).astype(x.dtype)
    w = jnp.where(is_pad[:, None], jnp.zeros_like(w), w)
    return w, ids


def _prefill_chain(
    x,
    scores,
    bias,
    is_pad,
    w13,
    w2,
    s13,
    s2,
    sw13,
    ss13,
    sw2,
    ss2,
    st,
    axis,
    x_q=None,
    x_scale=None,
):
    """The layer's output, summed over `axis`, from the fused MoE prefill
    kernel (FUSED_MOE_PREFILL_KERNEL) on this op's routing, as
    fused_moe_decode's prefill path calls it. GLM-5.2's shared expert is
    ungated; routed_scale is folded into the route weights by the kernel.
    FUSED_MOE_PREFILL_KERNEL_V2: the stage-A build (per-row activation scales)
    where the experts fit whole. `x_q` / `x_scale` (TPU_FUSED_ADD_RMSNORM_QUANT_MOE):
    x's per-row fp8 rows and scales from the norm, which the stage-A build
    takes in place of its own quantization; the default build (512-column
    scales) quantizes x itself."""
    prefill = fused_moe_prefill
    if envs.FUSED_MOE_PREFILL_KERNEL_V2 and (
        plan_blocks(x.shape[0], x.shape[1], w2.shape[1], sw2.shape[0], w13.dtype)
        is None
    ):
        prefill = fused_moe_prefill_stage_a
    # Trace-time, once per token bucket: the evidence that the kernel serves it.
    logger.info(
        "moe_tp_decode: fused MoE prefill kernel%s traced for %d tokens",
        " (V2, stage A)" if prefill is fused_moe_prefill_stage_a else "",
        x.shape[0],
    )
    w, ids = _route(x, scores, bias, is_pad, st)
    prequant = {}
    if x_q is not None and prefill is fused_moe_prefill_stage_a:
        prequant = {"x_q": x_q, "x_scale": x_scale}
    return prefill(
        x,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        None,
        w,
        ids.astype(jnp.int32),
        axis_name=axis,
        expert_start=None,
        routed_scale=st.routed_scale,
        **prequant,
    )


def _tp_chain(
    x, scores, bias, is_pad, w13, w2, s13, s2, sw13, ss13, sw2, ss2, st, e0=None
):
    """This rank's partial as the unarmed path computes it: _route, then
    _routed_partial."""
    w, ids = _route(x, scores, bias, is_pad, st)
    return _routed_partial(x, w, ids, w13, w2, s13, s2, sw13, ss13, sw2, ss2, st, e0)


def _routed_partial(x, w, ids, w13, w2, s13, s2, sw13, ss13, sw2, ss2, st, e0=None):
    """This rank's partial of rows x routed to (w, ids): fused_moe_func (under
    EP with experts_start e0, so the SparseCore EP dispatch and combine), the
    shared expert's two quantized linears around SiluAndMul, and shared +
    scale * routed in bf16."""
    routed = fused_moe_func(
        x,
        w13,
        w2,
        s13,
        s2,
        None,
        None,
        w,
        ids,
        e0 if st.use_ep else None,
        topk=st.topk,
        activation=st.activation,
        use_ep=st.use_ep,
        use_sparse_core=st.use_sparse_core,
        onehot_moe_permute_threshold=st.onehot_threshold,
        rhs_quant_dtype=st.rhs_quant_dtype,
        skip_padded_tokens=True,  # admission requires TPU_MOE_SKIP_PADDED_TOKENS
    )
    gate_up = xla_quantized_matmul(x, sw13, ss13)
    fs = sw2.shape[0]
    act = jax.nn.silu(gate_up[:, :fs].astype(jnp.float32)).astype(x.dtype)
    shared = xla_quantized_matmul(act * gate_up[:, fs:], sw2, ss2)
    return shared + routed * st.routed_scale


def _kernel_row_ok(m: int) -> bool:
    """Whether TPU_MOE_TP_DECODE_MAX_ROWS lets the fused kernel run `m` rows
    (0, the default: every kernel row count)."""
    cap = envs.TPU_MOE_TP_DECODE_MAX_ROWS
    return cap <= 0 or m <= cap


def _kernel_rows(n: int, pad_rows: bool) -> int:
    """The row count the kernel runs an n-row call on: n when the kernel has
    that size; the smallest size above n when n is below the smallest size,
    or, with pad_rows, between two sizes; otherwise n (the usual path)."""
    buckets = kernel.row_buckets()
    larger = [m for m in buckets if m > n]
    if n in buckets or not larger:
        return n
    if n < buckets[0] or pad_rows:
        return larger[0]
    return n


def _op_body(statics: _OpStatics, n_ranks: int, axis: str):
    """The op's per-rank body under shard_map over `axis`: the fused kernel at
    the token counts it admits, else this rank's partial from the usual path
    and a psum."""
    ar_opts = _ar_opt_kwargs(
        statics.ar_hop_xor,
        statics.ar_fp_pieces,
        statics.ar_flat_opt,
        statics.ar_small_fold,
    )

    def body(
        x,
        scores,
        bias,
        pad_mask,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        rank,
        e0,
        *prequant,
    ):
        n = x.shape[0]  # static: torch_tpu exports one program per token count
        is_pad = pad_mask[:n]  # replicated, so n_valid agrees on every rank
        n_valid = n - jnp.sum(is_pad.astype(jnp.int32))
        weights = (w13, w2, s13, s2, sw13, ss13, sw2, ss2)
        m = _kernel_rows(n, statics.pad_rows)
        allow_kernel = not (statics.use_ep and statics.rhs_quant_dtype is not None)
        if allow_kernel and m != n and _kernel_row_ok(m):
            # A decode bucket the kernel has no size for (4 and 8 from
            # TPU_TOKEN_BUCKET_EXTRA, below its smallest size; 48, between
            # sizes, with TPU_MOE_TP_DECODE_PAD_ROWS): run the kernel on `m`
            # rows, the extra rows trailing padding. The kernel skips rows >=
            # n_valid (admission requires TPU_MOE_SKIP_PADDED_TOKENS) and every
            # row is independent, so the first n rows are bit for bit the m-row
            # bucket's; the plain-XLA fallback below costs far more.
            # TPU_MOE_TP_DECODE_RG_MIN_ROWS and TPU_MOE_TP_DECODE_INCUMBENT_MAX_ROWS
            # govern `m` just as they govern an exact `n` bucket below.
            xp = jnp.pad(x, ((0, m - n), (0, 0)))
            sp = jnp.pad(scores, ((0, m - n), (0, 0)))
            if (
                statics.rg_min_rows
                and statics.fast
                and m >= statics.rg_min_rows
                and kernel_rg.can_use_moe_tp_decode_rg(
                    xp,
                    sp,
                    bias,
                    *weights,
                    topk=statics.topk,
                    n_ranks=n_ranks,
                    ag_pairs=statics.ag_pairs,
                    exchange_pieces=statics.exchange_pieces,
                    rs_pairs=statics.rs_pairs,
                    ar_wire=statics.ar_wire,
                    ar_fast_pairs=statics.ar_fast_pairs,
                )
            ):
                return kernel_rg.moe_tp_decode_rg(
                    xp,
                    sp,
                    bias,
                    n_valid,
                    rank.reshape(()),
                    *weights,
                    e0.reshape(()),
                    routed_scale=statics.routed_scale,
                    topk=statics.topk,
                    n_ranks=n_ranks,
                    hbm_operands=statics.hbm_operands,
                    ag_pairs=statics.ag_pairs,
                    exchange_pieces=statics.exchange_pieces,
                    rs_pairs=statics.rs_pairs,
                    ar_wire=statics.ar_wire,
                    ar_fast_pairs=statics.ar_fast_pairs,
                )[:n]
            if (
                not statics.incumbent_max_rows or m <= statics.incumbent_max_rows
            ) and kernel.can_use_moe_tp_decode(
                xp,
                sp,
                bias,
                *weights,
                topk=statics.topk,
                n_ranks=n_ranks,
                gather_down=statics.gather_down,
                mxu_order=statics.mxu_order,
                ag_pairs=statics.ag_pairs,
                exchange_pieces=statics.exchange_pieces,
                rs_pairs=statics.rs_pairs,
                ar_wire=statics.ar_wire,
                ar_fast_pairs=statics.ar_fast_pairs,
                **ar_opts,
            ):
                return kernel.moe_tp_decode(
                    xp,
                    sp,
                    bias,
                    n_valid,
                    rank.reshape(()),
                    *weights,
                    e0.reshape(()),
                    routed_scale=statics.routed_scale,
                    topk=statics.topk,
                    n_ranks=n_ranks,
                    fast=statics.fast,
                    hbm_operands=statics.hbm_operands,
                    ag_pairs=statics.ag_pairs,
                    exchange_pieces=statics.exchange_pieces,
                    rs_pairs=statics.rs_pairs,
                    ar_wire=statics.ar_wire,
                    ar_fast_pairs=statics.ar_fast_pairs,
                    **ar_opts,
                    half_n_chunk=statics.half_n_chunk,
                    gather_down=statics.gather_down,
                    mxu_order=statics.mxu_order,
                )[:n]
        if (
            allow_kernel
            and _kernel_row_ok(n)
            and statics.rg_min_rows
            and statics.fast
            and n >= statics.rg_min_rows
            and kernel_rg.can_use_moe_tp_decode_rg(
                x,
                scores,
                bias,
                *weights,
                topk=statics.topk,
                n_ranks=n_ranks,
                ag_pairs=statics.ag_pairs,
                exchange_pieces=statics.exchange_pieces,
                rs_pairs=statics.rs_pairs,
                ar_wire=statics.ar_wire,
                ar_fast_pairs=statics.ar_fast_pairs,
            )
        ):
            # Row-gathered expert compute: the same output bits as the
            # incumbent's fast schedule, without its dense pass over all rows.
            return kernel_rg.moe_tp_decode_rg(
                x,
                scores,
                bias,
                n_valid,
                rank.reshape(()),
                *weights,
                e0.reshape(()),
                routed_scale=statics.routed_scale,
                topk=statics.topk,
                n_ranks=n_ranks,
                hbm_operands=statics.hbm_operands,
                ag_pairs=statics.ag_pairs,
                exchange_pieces=statics.exchange_pieces,
                rs_pairs=statics.rs_pairs,
                ar_wire=statics.ar_wire,
                ar_fast_pairs=statics.ar_fast_pairs,
            )
        if (
            allow_kernel
            and _kernel_row_ok(n)
            and (not statics.incumbent_max_rows or n <= statics.incumbent_max_rows)
            and kernel.can_use_moe_tp_decode(
                x,
                scores,
                bias,
                *weights,
                topk=statics.topk,
                n_ranks=n_ranks,
                gather_down=statics.gather_down,
                mxu_order=statics.mxu_order,
                ag_pairs=statics.ag_pairs,
                exchange_pieces=statics.exchange_pieces,
                rs_pairs=statics.rs_pairs,
                ar_wire=statics.ar_wire,
                ar_fast_pairs=statics.ar_fast_pairs,
                **ar_opts,
            )
        ):
            return kernel.moe_tp_decode(
                x,
                scores,
                bias,
                n_valid,
                rank.reshape(()),
                *weights,
                e0.reshape(()),
                routed_scale=statics.routed_scale,
                topk=statics.topk,
                n_ranks=n_ranks,
                fast=statics.fast,
                hbm_operands=statics.hbm_operands,
                ag_pairs=statics.ag_pairs,
                exchange_pieces=statics.exchange_pieces,
                rs_pairs=statics.rs_pairs,
                ar_wire=statics.ar_wire,
                ar_fast_pairs=statics.ar_fast_pairs,
                **ar_opts,
                half_n_chunk=statics.half_n_chunk,
                gather_down=statics.gather_down,
                mxu_order=statics.mxu_order,
            )
        if statics.prefill_above is not None and n > statics.prefill_above:
            return _prefill_chain(
                x, scores, bias, is_pad, *weights, statics, axis, *prequant
            ).astype(x.dtype)
        partial = _tp_chain(x, scores, bias, is_pad, *weights, statics, e0.reshape(()))
        return lax.psum(partial, axis)

    return body


def _split_body(statics: _OpStatics, n_ranks: int, axis: str, rotated=None):
    """The op's per-rank body for TPU_PREFILL_SEQ_PARALLEL: x, scores and the
    optional x_q / x_scale hold this core's rows of the step (`own_rows`), and
    so does the output. Each core routes and quantizes its own rows, the fp8
    rows, scales and routes are all-gathered, and the fused MoE prefill kernel
    runs as in _prefill_chain, without the all-gather after its
    reduce-scatter. Every row's routing, quantization and sum are the ones
    _op_body computes for it. `rotated` (TPU_MOE_PREFILL_ROTATED_COLLECTIVES):
    the peer tables (all-gather, reduce-scatter, and the fused combine's or None
    without TPU_MOE_PREFILL_COMBINE_SCATTER) of the rotated collectives
    over the op's mesh, numpy int32; the core's mesh index comes from `rank`."""

    def body(
        x,
        scores,
        bias,
        pad_mask,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        rank,
        e0,
        *prequant,
    ):
        del e0
        n = x.shape[0] * n_ranks
        if statics.prefill_above is None or n <= statics.prefill_above:
            raise ValueError(
                f"the split MoE op serves only the prefill kernel's token counts, "
                f"not {n}"
            )
        if plan_blocks(n, x.shape[1], w2.shape[1], sw2.shape[0], w13.dtype) is not None:
            raise NotImplementedError(
                "the split MoE op needs the stage-A prefill build (whole experts)"
            )
        logger.info(
            "moe_tp_decode: split fused MoE prefill kernel traced for %d tokens", n
        )
        # The rank operand, not lax.axis_index: its partition-id is refused by
        # XLA's SPMD partitioner in the model's whole-graph compile.
        is_pad = own_rows(pad_mask[:n], rank.reshape(()), n_ranks)
        w, ids = _route(x, scores, bias, is_pad, statics)
        x_q, x_scale = prequant if prequant else _quantize_rows(x, w13.dtype)
        core_major = envs.TPU_MOE_PREFILL_GATHER_ONCE
        if core_major:
            w, ids, x_scale = gather_routes(w, ids, x_scale, axis)
            if rotated is not None and row_all_gather.supports(
                x_q.shape, x_q.dtype, cores=n_ranks
            ):
                x_q = row_all_gather.all_gather(
                    x_q,
                    rank.reshape(1),
                    jnp.asarray(rotated[0]),
                    axis=axis,
                    vmem=bool(envs.TPU_PREFILL_ROTATED_AG_VMEM),
                )
            else:
                x_q = lax.all_gather(x_q, axis, axis=0, tiled=True)
        else:
            x_q, x_scale, w, ids = (
                gather_rows(a, axis) for a in (x_q, x_scale, w, ids.astype(jnp.int32))
            )
        return fused_moe_prefill_stage_a(
            None,
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            None,
            w,
            ids,
            axis_name=axis,
            expert_start=None,
            routed_scale=statics.routed_scale,
            x_q=x_q,
            x_scale=x_scale,
            scatter=True,
            core_major=core_major,
            rank=rank.reshape(1) if rotated is not None and core_major else None,
            rs_table=rotated[1] if rotated is not None and core_major else None,
            cs_table=rotated[2] if rotated is not None and core_major else None,
        ).astype(x.dtype)

    return body


def _ep_rotated_gather(
    x, routes, rank, ag_table, axis: str, n_ranks: int, gather_fp8: bool
):
    """Gather `(x, routes)` across `axis` in token order using one rotated
    all-gather per combine chunk when supported, else XLA's `gather_rows`.

    When `gather_fp8` is False, both `x` and `routes` are gathered bit-for-bit
    identically to `gather_rows`. When `gather_fp8` is True and `x.shape[1]` is
    a multiple of `_PREFILL_Q_BLOCK` (512), each core quantizes its own rows of
    `x` to block-512 FP8 with bf16 scales before the rotated all-gather, cutting
    activation wire bytes in half and reconstructing bf16 `x` after the gather.
    """
    spec = rotated_collectives.spec_for_table(ag_table)
    cores = spec.cores
    n = x.shape[0] * n_ranks
    chunks = token_chunks(n)
    chunk = x.shape[0] // chunks
    min_cols = spec.nsub * rotated_collectives.LANES
    r_u16 = lax.bitcast_convert_type(routes, jnp.uint16).reshape(x.shape[0], -1)
    if gather_fp8 and x.shape[1] % _PREFILL_Q_BLOCK == 0 and x.dtype == jnp.bfloat16:
        blocks = x.shape[1] // _PREFILL_Q_BLOCK
        xb = x.reshape(x.shape[0], blocks, _PREFILL_Q_BLOCK)
        amax = jnp.max(jnp.abs(xb), axis=2)
        fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
        scale = (amax.astype(jnp.float32) / fp8_max).astype(jnp.bfloat16)
        inv = jnp.where(
            scale > 0, 1.0 / jnp.where(scale > 0, scale.astype(jnp.float32), 1.0), 0.0
        )
        x_q = (
            (xb.astype(jnp.float32) * inv[:, :, None])
            .astype(jnp.float8_e4m3fn)
            .reshape(x.shape)
        )
        s_u16 = lax.bitcast_convert_type(scale, jnp.uint16)
        meta = jnp.concatenate([r_u16, s_u16], axis=1)
        pad = (
            max(
                min_cols,
                -(-meta.shape[1] // rotated_collectives.LANES)
                * rotated_collectives.LANES,
            )
            - meta.shape[1]
        )
        meta_pad = jnp.pad(meta, ((0, 0), (0, pad))) if pad else meta
        if rotated_collectives.all_gather_supports(
            chunk, x_q.shape[1], x_q.dtype, cores=cores
        ) and rotated_collectives.all_gather_supports(
            chunk, meta_pad.shape[1], meta_pad.dtype, cores=cores
        ):
            gq, gmeta = rotated_collectives.all_gather_many_chunks(
                (x_q, meta_pad),
                rank,
                jnp.asarray(ag_table),
                axis=axis,
                chunk=chunk,
                vmem=bool(envs.TPU_PREFILL_ROTATED_AG_VMEM),
            )
            gr_u16 = gmeta[:, : r_u16.shape[1]].reshape(n, routes.shape[1], 2)
            gs_u16 = gmeta[:, r_u16.shape[1] : r_u16.shape[1] + blocks]
            gscale = lax.bitcast_convert_type(gs_u16, jnp.bfloat16)
            gx = (
                gq.astype(jnp.bfloat16).reshape(n, blocks, _PREFILL_Q_BLOCK)
                * gscale[:, :, None]
            ).reshape(n, x.shape[1])
            return gx, lax.bitcast_convert_type(gr_u16, jnp.int32)

    pad = (
        max(
            min_cols,
            -(-r_u16.shape[1] // rotated_collectives.LANES) * rotated_collectives.LANES,
        )
        - r_u16.shape[1]
    )
    r_pad = jnp.pad(r_u16, ((0, 0), (0, pad))) if pad else r_u16
    if rotated_collectives.all_gather_supports(
        chunk, x.shape[1], x.dtype, cores=cores
    ) and rotated_collectives.all_gather_supports(
        chunk, r_pad.shape[1], r_pad.dtype, cores=cores
    ):
        gx, gr_pad = rotated_collectives.all_gather_many_chunks(
            (x, r_pad),
            rank,
            jnp.asarray(ag_table),
            axis=axis,
            chunk=chunk,
            vmem=bool(envs.TPU_PREFILL_ROTATED_AG_VMEM),
        )
        gr_u16 = gr_pad[:, : r_u16.shape[1]].reshape(n, routes.shape[1], 2)
        return gx, lax.bitcast_convert_type(gr_u16, jnp.int32)
    return gather_rows(x, axis), gather_rows(routes, axis)


def _ep_split_body(
    statics: _OpStatics,
    n_ranks: int,
    axis: str,
    rs_table=None,
    ag_table=None,
    gather_fp8: bool = False,
):
    """The op's per-rank body for TPU_PREFILL_SEQ_PARALLEL_EP on an
    expert-parallel layer: x and scores hold this core's rows of the step
    (`own_rows`), and so does the output. Each core routes its own rows; the
    rows and their routes are all-gathered back in token order, this rank's
    experts and its slice of the shared expert run on every row as in
    _op_body's psum path, and the partials are reduce-scattered to each core's
    rows instead of all-reduced. Every row's routing and every sum's terms are
    the ones _op_body computes for it. `rs_table`
    (TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER): the rotated reduce-scatter's
    peer table over the op's mesh, numpy int32; `ag_table`
    (TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_GATHER): the rotated all-gather's peer
    table over the op's mesh, fusing the row and route gathers."""

    def body(
        x,
        scores,
        bias,
        pad_mask,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        rank,
        e0,
    ):
        n = x.shape[0] * n_ranks
        logger.info("moe_tp_decode: split EP MoE traced for %d tokens", n)
        # The rank operand, not lax.axis_index: its partition-id is refused by
        # XLA's SPMD partitioner in the model's whole-graph compile.
        is_pad = own_rows(pad_mask[:n], rank.reshape(()), n_ranks)
        w, ids = _route(x, scores, bias, is_pad, statics)
        topk = ids.shape[1]
        raw_routes = jnp.concatenate([ids.astype(jnp.int32), _as_words(w)], 1)
        if ag_table is not None:
            gx, routes = _ep_rotated_gather(
                x, raw_routes, rank.reshape(1), ag_table, axis, n_ranks, gather_fp8
            )
        else:
            routes = gather_rows(raw_routes, axis)
            gx = gather_rows(x, axis)
        partial = _routed_partial(
            gx,
            _from_words(routes[:, topk:], w.dtype),
            routes[:, :topk],
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            statics,
            e0.reshape(()),
        )
        if rs_table is not None:
            return rotated_scatter_rows(partial, rank.reshape(1), rs_table, axis)
        return scatter_rows(partial, axis)

    return body


def _get_op(mesh, statics: _OpStatics, prequant: bool = False, split: bool = False):
    """One jax_op per distinct closure; built at arming, never in a trace.
    `prequant`: the variant with two more per-rank operands, x_q [T, h/128,
    128] fp8 and x_scale [T] f32 (TPU_FUSED_ADD_RMSNORM_QUANT_MOE). `split`:
    the variant over this core's rows of the step (`_split_body`)."""
    ep_flags = (
        (
            bool(envs.TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER),
            bool(envs.TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_GATHER),
            bool(envs.TPU_PREFILL_SEQ_PARALLEL_EP_GATHER_FP8),
        )
        if split and statics.use_ep
        else ()
    )
    key = (mesh, statics, prequant, split, ep_flags)
    op = _OPS.get(key)
    if op is not None:
        return op
    axis = mesh.axis_names[0]
    # Operands as moe_tp_decode_forward passes them; bias and the padding mask
    # are replicated, everything else is per rank.
    specs = (P(axis), P(axis), P(), P()) + (P(axis),) * (12 if prequant else 10)
    if split and statics.use_ep:
        assert not prequant
        places = _EP_SCATTER_PLACES.get(mesh)
        rs_table = (
            None
            if places is None or not envs.TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER
            else rotated_collectives.peer_table(places, "reduce_scatter")
        )
        ag_table = (
            None
            if places is None or not envs.TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_GATHER
            else rotated_collectives.peer_table(places, "all_gather")
        )
        body = _ep_split_body(
            statics,
            int(mesh.size),
            axis,
            rs_table,
            ag_table,
            bool(envs.TPU_PREFILL_SEQ_PARALLEL_EP_GATHER_FP8),
        )
    elif split:
        body = _split_body(statics, int(mesh.size), axis, _rotated_tables(mesh))
    else:
        body = _op_body(statics, int(mesh.size), axis)

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    def run(*args):
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # torch_tpu reads the operand types from these annotations.
    def fn(
        x: jax.Array,
        scores: jax.Array,
        bias: jax.Array,
        pad_mask: jax.Array,
        w13: jax.Array,
        w2: jax.Array,
        s13: jax.Array,
        s2: jax.Array,
        sw13: jax.Array,
        ss13: jax.Array,
        sw2: jax.Array,
        ss2: jax.Array,
        rank: jax.Array,
        e0: jax.Array,
    ) -> jax.Array:
        return run(
            x, scores, bias, pad_mask, w13, w2, s13, s2, sw13, ss13, sw2, ss2, rank, e0
        )

    def fn_prequant(
        x: jax.Array,
        scores: jax.Array,
        bias: jax.Array,
        pad_mask: jax.Array,
        w13: jax.Array,
        w2: jax.Array,
        s13: jax.Array,
        s2: jax.Array,
        sw13: jax.Array,
        ss13: jax.Array,
        sw2: jax.Array,
        ss2: jax.Array,
        rank: jax.Array,
        e0: jax.Array,
        x_q: jax.Array,
        x_scale: jax.Array,
    ) -> jax.Array:
        return run(
            x,
            scores,
            bias,
            pad_mask,
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            rank,
            e0,
            x_q,
            x_scale,
        )

    name = "pallas::moe_tp_decode" + (f"_{len(_OPS)}" if _OPS else "")
    # torch_tpu annotates the partition specs as tuples of axis-name tuples, but
    # jax_op takes PartitionSpecs at runtime, as main's other call sites pass them.
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        name,
        fn_prequant if prequant else fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    # vLLM traces with a dynamic token dimension; rows in == rows out.
    op.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
    _OPS[key] = op
    return op


def _selftest_op(mesh, spec: all_reduce.AllReduceSpec):
    op = _SELFTEST_OPS.get(spec)
    if op is not None:
        return op
    axis = mesh.axis_names[0]
    specs = (P(axis), P(axis), P())
    call = all_reduce.standalone(spec)

    def body(x, rank, n_valid):
        meta = jnp.stack([n_valid.reshape(()), rank.reshape(())]).astype(jnp.int32)
        return call(meta, x)

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    def fn(x: jax.Array, rank: jax.Array, n_valid: jax.Array) -> jax.Array:
        args = (x, rank, n_valid)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # PartitionSpecs, as in _get_op (torch_tpu's annotation is narrower).
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::moe_tp_decode_selftest_{len(_SELFTEST_OPS)}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
    _SELFTEST_OPS[spec] = op
    return op


def _rank_tensor(device: torch.device, mesh_index: int) -> torch.Tensor:
    """This rank's mesh index as int32 [1, 1] data (one tensor per process), so
    every rank compiles the same program."""
    global _RANK_BUFFER
    if _RANK_BUFFER is None:
        _RANK_BUFFER = torch.tensor([[mesh_index]], dtype=torch.int32, device=device)
    return _RANK_BUFFER


def _e0_tensor(device: torch.device, experts_start: int) -> torch.Tensor:
    """experts_start as int32 [1, 1] data. TPU_MOE_TP_DECODE_SHARED_META: one
    tensor per value, shared by every layer, so each layer's meta stack is the
    same HLO value and CSE keeps one; else a fresh tensor per layer."""
    if not envs.TPU_MOE_TP_DECODE_SHARED_META:
        return torch.tensor([[experts_start]], dtype=torch.int32, device=device)
    key = (str(device), int(experts_start))
    t = _E0_BUFFERS.get(key)
    if t is None:
        t = torch.tensor([[experts_start]], dtype=torch.int32, device=device)
        _E0_BUFFERS[key] = t
    return t


def _selftest(
    topo: _Topology,
    buckets,
    device,
    ag_pairs: int = 0,
    pieces: int = 0,
    rs_pairs: int = 0,
    ar_wire: str = "bf16",
    ar_fast_pairs: bool = False,
    ar_hop_xor: int = 0,
    ar_fp_pieces: int = 1,
    ar_flat_opt: bool = False,
    ar_small_fold: str = "",
) -> list[tuple[int, int, int]]:
    """Run the kernel's all-reduce alone for every armed (rows, hidden) and row
    path through the op's mesh and rank operand, with the kernel's chip-pair
    and piece settings; returns this rank's failing (rows, hidden, n_valid).
    Collective: every rank makes the same calls."""
    n_ranks = int(topo.mesh.size)
    rank = _rank_tensor(device, topo.mesh_index)
    failures = []
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for m, h in buckets:
            spec = all_reduce.make_spec(
                n_ranks,
                m,
                h,
                ag_pairs,
                pieces,
                rs_pairs,
                ar_wire,
                fast_pairs=ar_fast_pairs,
                hop_xor=ar_hop_xor,
                fp_pieces=ar_fp_pieces,
                flat_opt=ar_flat_opt,
                small_fold=ar_small_fold,
            )
            op = _selftest_op(topo.mesh, spec)
            x = all_reduce.selftest_inputs(spec)
            mine = torch.from_numpy(x[topo.mesh_index]).to(torch.bfloat16).to(device)
            for nv in all_reduce.selftest_row_counts(spec):
                n_valid = torch.tensor([nv], dtype=torch.int32, device=device)
                out = op(mine, rank, n_valid).to(torch.float32).cpu().numpy()
                if not all_reduce.selftest_ok(spec, x, out, nv):
                    failures.append((m, h, nv))
    finally:
        faulthandler.cancel_dump_traceback_later()
    return failures


def _chip_places(
    topo: _Topology, gather_fn: Callable[[Any], list] | None = None
) -> list[tuple[tuple[int, ...], int]]:
    """(chip coords, core on chip) at each index of the op's mesh, gathered
    over the TP (or EP) group (small_all_reduce_op._chip_places). Collective."""
    from vllm_torchtpu.layers.adapter import small_all_reduce_op

    return small_all_reduce_op._chip_places(
        topo.mesh, topo.mesh_index, gather_fn or _gather, who="moe_tp_decode"
    )


def _rotated_places(topo: _Topology) -> list | None:
    """TPU_MOE_PREFILL_ROTATED_COLLECTIVES: (chip coords, core on chip) per
    index of the op's mesh when it is a 2x2x2 slice of 2-core chips, else None
    with the reason logged (XLA's collectives). Collective: every rank gathers
    every rank's device, and all get the same answer."""
    from vllm_torchtpu.layers.adapter import small_all_reduce_op

    if not envs.TPU_MOE_PREFILL_GATHER_ONCE:
        raise ValueError(
            "TPU_MOE_PREFILL_ROTATED_COLLECTIVES needs TPU_MOE_PREFILL_GATHER_ONCE=1"
        )
    return small_all_reduce_op.rotated_places(
        topo.mesh,
        topo.mesh_index,
        "TPU_MOE_PREFILL_ROTATED_COLLECTIVES",
        "the split MoE op's fp8 row all-gather and last reduce-scatter",
        _gather,
    )


def _ep_scatter_places(mesh) -> list | None:
    """TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER: the EP op mesh's chip
    places over the EP group, as prefill_token_split finds them for
    TPU_PREFILL_ROTATED_COLLECTIVES (small_all_reduce_op.rotated_places), or
    None and XLA's reduce-scatter."""
    from vllm_torchtpu.layers.adapter import small_all_reduce_op

    if (index := ep_mesh_index()) is None:
        logger.warning(
            "TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER: there is no EP group; "
            "XLA's collectives"
        )
        return None
    return small_all_reduce_op.rotated_places(
        mesh,
        index,
        "TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER",
        "the split EP MoE's reduce-scatters",
    )


def _rotated_tables(mesh) -> tuple | None:
    """The rotated collectives' peer tables (all-gather, reduce-scatter) over
    `mesh`, numpy int32, when arming found it a 2x2x2 or 2x2x1 slice; else None."""
    places = _ROTATED_PLACES.get(mesh)
    if places is None:
        return None
    return (
        rotated_collectives.peer_table(places, "all_gather"),
        rotated_collectives.peer_table(places, "reduce_scatter"),
        combine_scatter.scatter_table(places)
        if envs.TPU_MOE_PREFILL_COMBINE_SCATTER
        and len(places) in combine_scatter.SUPPORTED_CORES
        else None,
    )


def _gather(obj) -> list:
    """all_gather_object over the TP group's CPU group."""
    tp = parallel_state.get_tp_group()
    if tp.world_size == 1:
        return [obj]
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, obj, group=tp.cpu_group)
    return seen


def _check_ranks_agree(
    entry: dict, gather_fn: Callable[[Any], list] | None = None
) -> None:
    """Raise unless every TP (or EP) rank arms the same layers with the same
    statics and, when any layer is armed, the mesh indices are 0..n-1 once each
    (the kernel addresses peers, and orders its f32 sum, by mesh index)."""
    seen = (gather_fn or _gather)(entry)
    problems = []
    if any(s["sig"] != seen[0]["sig"] for s in seen):
        problems.append("arming signatures differ")
    indices = sorted(s["mesh_index"] for s in seen)
    if any(s["armed"] for s in seen) and indices != list(range(len(seen))):
        problems.append(f"mesh indices {indices} are not 0..{len(seen) - 1}")
    if problems:
        raise RuntimeError(
            f"moe_tp_decode: TP ranks disagree ({'; '.join(problems)}); their "
            f"programs and the kernel's barrier would not match. Per rank: {seen}"
        )


def should_arm() -> bool:
    """Whether load_model should call `arm` at all.

    USE_MOE_TP_DECODE_KERNEL is on by default, and without
    TPU_MOE_SKIP_PADDED_TOKENS every layer refuses (the op reads n_valid from
    the padding mask), so the default skips arming and its collectives there.
    An explicit setting still arms and logs why each layer was refused.
    """
    if not envs.USE_MOE_TP_DECODE_KERNEL:
        return False
    return envs.TPU_MOE_SKIP_PADDED_TOKENS or envs.is_set("USE_MOE_TP_DECODE_KERNEL")


def arm(model: torch.nn.Module, draft_model: torch.nn.Module | None = None) -> int:
    """Arm every admitted MoE layer of `model` and of `draft_model` (the MTP
    drafter); returns how many were armed. Collective over the TP group."""
    global _SELFTEST_DONE
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    topo = _topology()  # collective: first, on every rank
    target = [m for m in model.modules() if isinstance(m, MoERunner)]
    known = {id(r) for r in target}
    drafter = (
        []
        if draft_model is None
        else [
            m
            for m in draft_model.modules()
            if isinstance(m, MoERunner) and id(m) not in known
        ]
    )
    plan, refused = [], {}
    for runner in target + drafter:
        if moe_tp_decode_supported(runner._quant_method):
            continue
        if isinstance(topo, str):
            res = topo
        elif (
            not envs.TPU_MOE_SKIP_PADDED_TOKENS or token_padding._padding_state is None
        ):
            res = "needs TPU_MOE_SKIP_PADDED_TOKENS=1 (n_valid comes from its mask)"
        else:
            res = _admit(runner, int(topo.mesh.size))
        if isinstance(res, str):
            refused[res] = refused.get(res, 0) + 1
        else:
            plan.append((runner, res))
    buckets = sorted({(m, adm.hidden) for _, adm in plan for m in adm.rows})
    entries = [(r.layer_name, repr(adm.statics)) for r, adm in plan]
    sig = hashlib.sha256(
        repr((entries, len(target), len(drafter), buckets)).encode()
    ).hexdigest()[:16]
    mesh_index = -1 if isinstance(topo, str) else topo.mesh_index
    _check_ranks_agree(dict(sig=sig, mesh_index=mesh_index, armed=len(plan)))
    ag_pairs = int(envs.TPU_MOE_TP_DECODE_AG_PAIRS)
    pieces = int(envs.TPU_MOE_TP_DECODE_EXCHANGE_PIECES)
    rs_pairs, ar_wire = _resolve_ar_rs_pairs(ag_pairs)
    ar_fast_pairs = bool(envs.TPU_MOE_TP_DECODE_AR_FAST_PAIRS) and rs_pairs > 0
    ar_hop_opt, ar_fp_pieces, ar_flat_opt, ar_small_fold = _resolve_ar_opts(
        rs_pairs, ar_fast_pairs
    )
    ar_hop_xor = 0
    if plan and (ag_pairs > 0 or rs_pairs > 0 or ar_hop_opt):
        assert not isinstance(topo, str)
        places = _chip_places(topo)
        if ag_pairs > 0 or rs_pairs > 0:
            all_reduce.check_chip_pairs(places)
            ids = [int(d.id) for d in topo.mesh.devices.flat]
            logger.info(
                "moe_tp_decode: chip-pair all-reduce pairs (mesh indices: device "
                "ids @ chip coords): %s",
                "; ".join(
                    f"{i},{i + 1}: {ids[i]},{ids[i + 1]} @ {places[i][0]}"
                    for i in range(0, len(ids), 2)
                ),
            )
        if ar_hop_opt:
            ar_hop_xor = all_reduce.detect_2x2_diag_xor(places)
    if plan and envs.TPU_MOE_PREFILL_ROTATED_COLLECTIVES:
        assert not isinstance(topo, str)
        if topo.mesh not in _ROTATED_PLACES:
            _ROTATED_PLACES[topo.mesh] = _rotated_places(topo)
    if plan and not _SELFTEST_DONE:
        assert not isinstance(topo, str)
        device = plan[0][0].routed_experts.w13_weight.device
        has_ar_opts = bool(
            ar_hop_xor or ar_fp_pieces > 1 or ar_flat_opt or ar_small_fold
        )
        failures = (
            _selftest(
                topo,
                buckets,
                device,
                ag_pairs,
                pieces,
                rs_pairs,
                ar_wire,
                ar_fast_pairs,
                ar_hop_xor,
                ar_fp_pieces,
                ar_flat_opt,
                ar_small_fold,
            )
            if has_ar_opts
            else _selftest(
                topo,
                buckets,
                device,
                ag_pairs,
                pieces,
                rs_pairs,
                ar_wire,
                ar_fast_pairs,
            )
            if rs_pairs
            else _selftest(topo, buckets, device, ag_pairs, pieces)
        )
        seen = _gather(dict(mesh_index=topo.mesh_index, failures=failures))
        if any(s["failures"] for s in seen):
            raise RuntimeError(
                "moe_tp_decode: the all-reduce self-test failed (per rank: mesh "
                f"index, failing (rows, hidden, n_valid)): {seen}"
            )
        _SELFTEST_DONE = True
        _SELFTESTED_BUCKETS.update(buckets)
    for runner, adm in plan:
        assert not isinstance(topo, str)
        layer = runner.routed_experts
        # An alias of the f32 parameter: to() and contiguous() are no-ops.
        bias = layer.e_score_correction_bias.detach().to(torch.float32).contiguous()
        rank = _rank_tensor(layer.w13_weight.device, topo.mesh_index)
        # [1, 1] like the rank: per-rank data, one program on every rank.
        e0 = _e0_tensor(layer.w13_weight.device, adm.experts_start)
        for name, tensor in zip(_BUFFERS, (*adm.shared, bias, rank, e0)):
            layer.register_buffer(name, tensor, persistent=False)
        statics = adm.statics
        # TPU_MOE_TP_DECODE_HBM_OPERANDS: "drafter" (MTP layer only) or "all".
        mode = envs.TPU_MOE_TP_DECODE_HBM_OPERANDS
        if mode not in ("", "0", "drafter", "all"):
            raise ValueError(
                f"TPU_MOE_TP_DECODE_HBM_OPERANDS={mode!r}: use '', 'drafter' or 'all'"
            )
        if mode == "all" or (mode == "drafter" and id(runner) not in known):
            statics = dataclasses.replace(statics, hbm_operands=True)
        if ar_hop_xor:
            statics = dataclasses.replace(statics, ar_hop_xor=ar_hop_xor)
        setattr(layer.quant_method, _OP_ATTR, _get_op(topo.mesh, statics))
        runner._shared_experts = None
        runner._forward_entry = runner._select_forward()
        runner.routed_scaling_factor = 1.0
    armed_drafter = sum(1 for r, _ in plan if id(r) not in known)
    # On by default, so a model it does not serve is the common case there.
    log = (
        logger.info
        if plan or not envs.is_set("USE_MOE_TP_DECODE_KERNEL")
        else logger.warning
    )
    log(
        "moe_tp_decode: armed %d/%d target and %d/%d drafter MoE layers (mesh "
        "index %d, kernel token counts %s, chip-pair all-gather %s, chip-pair "
        "reduce-scatter %s, piece exchange %s, sig %s); refused: %s",
        len(plan) - armed_drafter,
        len(target),
        armed_drafter,
        len(drafter),
        mesh_index,
        sorted({m for m, _ in buckets}),
        f"from {ag_pairs} rows" if ag_pairs else "off",
        (
            f"from {rs_pairs} rows ({ar_wire}{', fast_pairs' if ar_fast_pairs else ''})"
            if rs_pairs
            else "off"
        ),
        f"from {pieces} rows" if pieces else "off",
        sig,
        refused or "none",
    )
    return len(plan)


def moe_tp_decode_forward(
    quant_method: Any, layer: Any, x: torch.Tensor, router_logits: torch.Tensor
) -> torch.Tensor:
    """Forward of an armed layer: shared + routed_scaling_factor * routed,
    already all-reduced over the TP group."""
    padding = token_padding._padding_state
    assert padding is not None, "moe_tp_decode needs the token-padding mask"
    sw13, ss13, sw2, ss2, bias, rank, e0 = (getattr(layer, n) for n in _BUFFERS)
    # The usual path's scoring function; everything after it is the op.
    scores = moe_routing._apply_scoring_fn(layer.scoring_func, router_logits)
    # TPU_FUSED_ADD_RMSNORM_QUANT_MOE: the norm that produced `x` filled the slot
    # only on its Pallas (prefill-sized) branch, so this is not a token-count
    # branch of its own; the rows are the stage-A kernel's own quantization,
    # bit for bit.
    slot = getattr(layer, PREQUANT_MOE_ATTR, None)
    prequant = None if slot is None else slot.value
    # TPU_PREFILL_SEQ_PARALLEL: the decoder layer fills this slot when x holds
    # this core's rows of the step; the output then holds them too.
    split_slot = getattr(layer, TOKEN_SPLIT_MOE_ATTR, None)
    split = split_slot is not None and split_slot.value is not None
    if split:
        assert split_slot is not None
        split_slot.value = None
    op = getattr(quant_method, _OP_SPLIT_ATTR if split else _OP_ATTR)
    extra: tuple = ()
    if slot is not None and prequant is not None:
        slot.value = None
        op = getattr(
            quant_method, _OP_SPLIT_PREQUANT_ATTR if split else _OP_PREQUANT_ATTR
        )
        extra = tuple(prequant)
    return op(
        x,
        scores,
        bias,
        padding.local_padding_mask,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        sw13,
        ss13,
        sw2,
        ss2,
        rank,
        e0,
        *extra,
    )


def arm_prequant_op(layer: Any) -> int | None:
    """TPU_FUSED_ADD_RMSNORM_QUANT_MOE: build (at load, outside Dynamo) the
    prequant variant of an armed layer's op. Returns the token count above
    which its prefill kernel runs (`prefill_above`), or None when the layer is
    not armed, has no prefill kernel, or FUSED_MOE_PREFILL_KERNEL_V2 is off
    (only the stage-A build takes per-row rows: nothing to pair)."""
    if not envs.FUSED_MOE_PREFILL_KERNEL_V2:
        return None
    op = getattr(layer.quant_method, _OP_ATTR, None)
    if op is None:
        return None
    entry = next(((k, v) for k, v in _OPS.items() if v is op), None)
    if entry is None:
        return None
    (mesh, statics, prequant, split, *_), _ = entry
    if prequant or split or statics.prefill_above is None:
        return None
    setattr(layer.quant_method, _OP_PREQUANT_ATTR, _get_op(mesh, statics, True))
    return statics.prefill_above


def arm_token_split_op(layer: Any, slot: Any) -> tuple[Any, int, torch.Tensor] | None:
    """TPU_PREFILL_SEQ_PARALLEL: build (at load, outside Dynamo) the split
    variants of an armed layer's op and hand the layer `slot`, which the
    decoder layer fills to ask for them. Returns the op's mesh, the token
    count above which its prefill kernel runs and this rank's mesh index
    operand (int32 [1, 1]), or None when the layer is not armed or has no
    stage-A prefill kernel (FUSED_MOE_PREFILL_KERNEL_V2). An expert-parallel
    layer arms under TPU_PREFILL_SEQ_PARALLEL_EP, above the kernel's largest
    token count, where its op runs the EP path; with
    TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER or
    TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_GATHER the first such layer finds its
    mesh's chip places (collective) for the rotated collectives, which need
    TPU_PREFILL_SEQ_PARALLEL_EP."""
    want_rotated = False
    for switch in ("ROTATED_SCATTER", "ROTATED_GATHER"):
        if getattr(envs, f"TPU_PREFILL_SEQ_PARALLEL_EP_{switch}"):
            want_rotated = True
            if not envs.TPU_PREFILL_SEQ_PARALLEL_EP:
                raise ValueError(
                    f"TPU_PREFILL_SEQ_PARALLEL_EP_{switch} needs "
                    "TPU_PREFILL_SEQ_PARALLEL_EP=1"
                )
    op = getattr(layer.quant_method, _OP_ATTR, None)
    if op is None:
        return None
    entry = next(((k, v) for k, v in _OPS.items() if v is op), None)
    if entry is None:
        return None
    (mesh, statics, _, _, *_), _ = entry
    if statics.use_ep:
        if not envs.TPU_PREFILL_SEQ_PARALLEL_EP:
            return None
        if want_rotated and mesh not in _EP_SCATTER_PLACES:
            _EP_SCATTER_PLACES[mesh] = _ep_scatter_places(mesh)
        setattr(layer.quant_method, _OP_SPLIT_ATTR, _get_op(mesh, statics, split=True))
        setattr(layer, TOKEN_SPLIT_MOE_ATTR, slot)
        return mesh, max(kernel.row_buckets()), layer._moe_tp_decode_rank
    if not envs.FUSED_MOE_PREFILL_KERNEL_V2 or statics.prefill_above is None:
        return None
    method = layer.quant_method
    setattr(method, _OP_SPLIT_ATTR, _get_op(mesh, statics, split=True))
    if getattr(method, _OP_PREQUANT_ATTR, None) is not None:
        setattr(method, _OP_SPLIT_PREQUANT_ATTR, _get_op(mesh, statics, True, True))
    setattr(layer, TOKEN_SPLIT_MOE_ATTR, slot)
    return mesh, statics.prefill_above, layer._moe_tp_decode_rank


def _admit_common(
    runner: Any,
    n_ranks: int,
    *,
    quant_cls: type,
    pre_check: Callable[[], str | None],
    get_scales: Callable[[Any], tuple[Any, Any] | str],
    row_buckets: tuple[int, ...],
    can_use_fn: Callable[..., bool],
    no_rows_msg: Callable[[Any, tuple[Any, Any], tuple[Any, ...]], str],
    build_statics: Callable[
        [
            dict[str, Any],
            Any,
            int,
            int,
            tuple[Any, Any],
            tuple[Any, ...],
        ],
        _OpStatics | str,
    ],
    accept_qm: Callable[[Any, Any], str | None] | None = None,
    proposed_routed: tuple[Any, Any, tuple[Any, Any]] | None = None,
    pre_load: bool = False,
    allow_dp: bool = False,
) -> _Admitted | str:
    """Shared admission checks across TP decode MoE adapters."""
    from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
        ZeroExpertRouter,
    )

    from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported

    layer = runner.routed_experts
    qm = layer.quant_method
    cfg = runner.moe_config
    par = cfg.moe_parallel_config
    if accept_qm is not None:
        qm_reason = accept_qm(qm, layer)
        if qm_reason is not None:
            return qm_reason
    elif type(qm) is not quant_cls:
        return f"quant method {type(qm).__name__} is not {quant_cls.__name__}"
    if qm._tpu_activation_str != "silu":
        return f"activation {qm._tpu_activation_str!r} is not silu"
    if qm._use_adaptive_fused_moe or fused_moe_ep_supported(qm):
        return "a fused EP MoE kernel serves this layer"
    reason = pre_check()
    if reason is not None:
        return reason
    if par.use_ep:
        if par.ep_size * par.tp_size != n_ranks:
            return (
                f"needs EP x TP MoE over {n_ranks} ranks "
                f"(ep {par.ep_size}, tp {par.tp_size})"
            )
        if getattr(layer, "expert_placement_strategy", "linear") != "linear":
            return "EP placement is not linear"
        local_experts = (
            proposed_routed[0].shape[0]
            if proposed_routed is not None
            else layer.w13_weight.shape[0]
        )
        if local_experts * par.ep_size != layer.global_num_experts:
            return (
                f"{local_experts} local experts x ep {par.ep_size} != "
                f"{layer.global_num_experts} experts"
            )
        experts_start = moe_routing.get_experts_start(layer)
        assert experts_start is not None
    elif par.tp_size != n_ranks:
        return f"needs TP MoE over {n_ranks} ranks (ep {par.ep_size}, tp {par.tp_size})"
    else:
        experts_start = 0
    if (
        par.pcp_size != 1
        or cfg.is_sequence_parallel
        or (not allow_dp and par.dp_size != 1)
    ):
        return "needs dp 1, pcp 1 and no sequence-parallel MoE"
    if par.dp_size != 1 and not par.use_ep:
        return "DP decode MoE needs expert parallelism"
    if par.enable_eplb:
        return "EPLB is on"
    if runner.gate is None or runner.shared_expert_gate is not None:
        return "needs the runner to hold the gate and no shared-expert gate"
    if runner.routed_input_transform is not None:
        return "a routed input transform is set"
    if runner.routed_output_transform is not None:
        return "a routed output transform is set"
    if cfg.skip_final_all_reduce:
        return "skip_final_all_reduce is set"
    if isinstance(runner.router, ZeroExpertRouter):
        return "zero-expert router"
    if (
        getattr(layer, "w13_bias", None) is not None
        or getattr(layer, "w2_bias", None) is not None
    ):
        return "the routed experts have biases"
    grouped = (
        layer.use_grouped_topk
        and layer.num_expert_group > 1
        and layer.topk_group < layer.num_expert_group
    )
    if layer.scoring_func != "sigmoid" or not layer.renormalize or grouped:
        return "routing is not sigmoid + renormalized ungrouped top-k"
    if layer.e_score_correction_bias is None:
        return "no e_score_correction_bias"
    if layer.custom_routing_function is not None:
        return "custom routing function"
    if getattr(layer, "hash_indices_table", None) is not None:
        return "hash routing"
    if moe_routing._SIMULATION_STRATEGY is not None:
        return "routing simulation is on"
    if moe_routing._ROUTER_TOPK != "rowmax":
        return f"TPU_MOE_ROUTER_TOPK={moe_routing._ROUTER_TOPK} (needs rowmax)"
    if layer.routed_scaling_factor != 1.0:
        return f"layer routed_scaling_factor {layer.routed_scaling_factor} != 1"
    if not kernel.exact_in_bf16(runner.routed_scaling_factor):
        return f"routed_scaling_factor {runner.routed_scaling_factor} is not bf16"
    shared = _shared_slice(runner, pre_load=True) if pre_load else _shared_slice(runner)
    if isinstance(shared, str):
        return shared
    if proposed_routed is not None:
        w13, w2, scales = proposed_routed
    else:
        w13, w2 = layer.w13_weight, layer.w2_weight
        scales = get_scales(layer)
        if isinstance(scales, str):
            return scales
    hidden = int(_sds(w13).shape[1])
    experts = layer.global_num_experts
    topk = int(cfg.experts_per_token)
    weights = (
        layer.e_score_correction_bias,
        w13,
        w2,
        *scales,
        *shared,
    )
    rows = tuple(
        m
        for m in row_buckets
        if _kernel_row_ok(m)
        and can_use_fn(
            jax.ShapeDtypeStruct((m, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((m, experts), jnp.float32),
            *(_sds(t) for t in weights),
            topk=topk,
            n_ranks=n_ranks,
        )
    )
    if not rows:
        return no_rows_msg(w13, scales, shared)
    ag_pairs = int(envs.TPU_MOE_TP_DECODE_AG_PAIRS)
    rs_pairs, ar_wire = _resolve_ar_rs_pairs(ag_pairs)
    ar_fast_pairs = bool(envs.TPU_MOE_TP_DECODE_AR_FAST_PAIRS) and rs_pairs > 0
    _, ar_fp_pieces, ar_flat_opt, ar_small_fold = _resolve_ar_opts(
        rs_pairs, ar_fast_pairs
    )
    base_statics = dict(
        topk=topk,
        routed_scale=float(runner.routed_scaling_factor),
        activation=qm._tpu_activation_str,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_threshold=resolve_onehot_permute_threshold(),
        use_ep=bool(par.use_ep),
        router_bias=bool(moe_routing._ROUTER_TOPK_BIAS),
        fast=bool(envs.TPU_MOE_TP_DECODE_FAST),
        ag_pairs=ag_pairs,
        exchange_pieces=int(envs.TPU_MOE_TP_DECODE_EXCHANGE_PIECES),
        rs_pairs=rs_pairs,
        ar_wire=ar_wire,
        ar_fast_pairs=ar_fast_pairs,
        ar_fp_pieces=ar_fp_pieces,
        ar_flat_opt=ar_flat_opt,
        ar_small_fold=ar_small_fold,
        pad_rows=bool(envs.TPU_MOE_TP_DECODE_PAD_ROWS),
    )
    statics = build_statics(base_statics, runner, hidden, topk, scales, shared)
    if isinstance(statics, str):
        return statics
    return _Admitted(
        shared=shared,
        rows=rows,
        hidden=hidden,
        statics=statics,
        experts_start=int(experts_start),
    )


def _admit_runner(
    runner: Any,
    topo: _Topology | str,
    admit_fn: Callable[[Any, int], _Admitted | str],
    *,
    pre_load: bool = False,
) -> _Admitted | str:
    """Run topology, padding-mask, and layer admission gates for ``runner``."""
    if isinstance(topo, str):
        return topo
    if not envs.TPU_MOE_SKIP_PADDED_TOKENS or (
        not pre_load and token_padding._padding_state is None
    ):
        return "needs TPU_MOE_SKIP_PADDED_TOKENS=1 (n_valid comes from its mask)"
    return admit_fn(runner, int(topo.mesh.size))


def _kernel_rows_for(n: int, pad_rows: bool, row_buckets: tuple[int, ...]) -> int:
    """Row count to run an ``n``-row call on over ``row_buckets``."""
    larger = [m for m in row_buckets if m > n]
    if n in row_buckets or not larger:
        return n
    if n < row_buckets[0] or pad_rows:
        return larger[0]
    return n


def _make_op_body(
    statics: _OpStatics,
    n_ranks: int,
    axis: str,
    *,
    row_buckets: tuple[int, ...],
    can_use_fn: Callable[..., bool],
    decode_fn: Callable[..., jax.Array],
    above_fn: Callable[..., jax.Array] | None = None,
    carry: bool = False,
):
    """Per-rank body under ``shard_map`` over ``axis``. ``carry``: the last
    operand is passed through and returned beside the output; ``decode_fn``
    takes it as ``carry=`` and returns ``(out, carry)``."""

    def body(
        x,
        scores,
        bias,
        pad_mask,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        rank,
        e0,
        *extra,
    ):
        prequant, carried = (extra[:-1], extra[-1]) if carry else (extra, None)
        kw = {"carry": carried} if carry else {}
        n = x.shape[0]
        is_pad = pad_mask[:n]
        n_valid = n - jnp.sum(is_pad.astype(jnp.int32))
        weights = (w13, w2, s13, s2, sw13, ss13, sw2, ss2)
        m = _kernel_rows_for(n, statics.pad_rows, row_buckets)
        if m != n:
            xp = jnp.pad(x, ((0, m - n), (0, 0)))
            sp = jnp.pad(scores, ((0, m - n), (0, 0)))
            if _kernel_row_ok(m) and can_use_fn(xp, sp, bias, *weights):
                out = decode_fn(
                    xp,
                    sp,
                    bias,
                    n_valid,
                    rank.reshape(()),
                    *weights,
                    e0.reshape(()),
                    **kw,
                )
                return (out[0][:n], out[1]) if carry else out[:n]
        if _kernel_row_ok(n) and can_use_fn(x, scores, bias, *weights):
            return decode_fn(
                x,
                scores,
                bias,
                n_valid,
                rank.reshape(()),
                *weights,
                e0.reshape(()),
                **kw,
            )
        if (
            above_fn is not None
            and statics.prefill_above is not None
            and n > statics.prefill_above
        ):
            out = above_fn(
                x,
                scores,
                bias,
                is_pad,
                *weights,
                statics=statics,
                axis=axis,
                e0=e0,
                prequant=prequant,
            ).astype(x.dtype)
        else:
            partial = _tp_chain(
                x, scores, bias, is_pad, *weights, statics, e0.reshape(())
            )
            out = lax.psum(partial, axis)
        return (out, carried) if carry else out

    return body


def _build_jax_op(
    cache: dict[tuple, Any],
    mesh: Any,
    statics: _OpStatics,
    *,
    op_prefix: str,
    make_body: Callable[[Any, int, str], Any],
    prequant: bool = False,
    split: bool = False,
    sharded_pad_mask: bool = False,
    extra_key: tuple[Any, ...] = (),
    carry: bool = False,
):
    """``carry``: the op takes one more, replicated operand and returns it
    beside the output (``make_body`` takes ``carry=True``); not with
    ``prequant``."""
    if carry and prequant:
        raise ValueError("carry is not built for the prequant op")
    use_sharded_pad = sharded_pad_mask or getattr(statics, "dp_size", 1) > 1
    key = (mesh, statics, prequant, split, extra_key, carry)
    op = cache.get(key)
    if op is not None:
        return op
    axis = mesh.axis_names[0]
    pad_spec = P(axis) if use_sharded_pad else P()
    specs = (P(axis), P(axis), P(), pad_spec) + (P(axis),) * (12 if prequant else 10)
    out_specs: Any = P(axis)
    if carry:
        specs += (P(),)
        out_specs = (P(axis), P())
        body = make_body(statics, int(mesh.size), axis, carry=True)
    else:
        body = make_body(statics, int(mesh.size), axis)

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=out_specs, check_vma=False
    )

    def run(*args):
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    def fn(
        x: jax.Array,
        scores: jax.Array,
        bias: jax.Array,
        pad_mask: jax.Array,
        w13: jax.Array,
        w2: jax.Array,
        s13: jax.Array,
        s2: jax.Array,
        sw13: jax.Array,
        ss13: jax.Array,
        sw2: jax.Array,
        ss2: jax.Array,
        rank: jax.Array,
        e0: jax.Array,
    ) -> jax.Array:
        return run(
            x, scores, bias, pad_mask, w13, w2, s13, s2, sw13, ss13, sw2, ss2, rank, e0
        )

    def fn_prequant(
        x: jax.Array,
        scores: jax.Array,
        bias: jax.Array,
        pad_mask: jax.Array,
        w13: jax.Array,
        w2: jax.Array,
        s13: jax.Array,
        s2: jax.Array,
        sw13: jax.Array,
        ss13: jax.Array,
        sw2: jax.Array,
        ss2: jax.Array,
        rank: jax.Array,
        e0: jax.Array,
        x_q: jax.Array,
        x_scale: jax.Array,
    ) -> jax.Array:
        return run(
            x,
            scores,
            bias,
            pad_mask,
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            rank,
            e0,
            x_q,
            x_scale,
        )

    def fn_carry(
        x: jax.Array,
        scores: jax.Array,
        bias: jax.Array,
        pad_mask: jax.Array,
        w13: jax.Array,
        w2: jax.Array,
        s13: jax.Array,
        s2: jax.Array,
        sw13: jax.Array,
        ss13: jax.Array,
        sw2: jax.Array,
        ss2: jax.Array,
        rank: jax.Array,
        e0: jax.Array,
        carried: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return run(
            x,
            scores,
            bias,
            pad_mask,
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            rank,
            e0,
            carried,
        )

    name = op_prefix + (f"_{len(cache)}" if cache else "")
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        name,
        fn_carry if carry else fn_prequant if prequant else fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=out_specs,
    )
    if carry:
        op.register_fake(
            lambda x, *args, **kwargs: (torch.empty_like(x), torch.empty_like(args[-1]))
        )
    else:
        op.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
    cache[key] = op
    return op


def _arm_layers(
    model: torch.nn.Module,
    draft_model: torch.nn.Module | None,
    *,
    is_already_armed: Callable[[Any], bool],
    admit_fn: Callable[..., _Admitted | str],
    get_op_fn: Callable[[Any, Any], Any],
    op_attr: str,
    buffers: tuple[str, ...],
    env_flag: str,
    log_tag: str,
    log_obj: Any,
    topology_fn: Callable[[], _Topology | str] | None = None,
    gather_fn: Callable[[Any], list] | None = None,
    on_arm_fn: Callable[[Any, _Admitted, _Topology], None] | None = None,
) -> int:
    """Shared arm loop across TP decode MoE adapters."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    topo = (topology_fn or _topology)()  # collective: first, on every rank
    active_gather = gather_fn
    if (
        active_gather is None
        and not isinstance(topo, str)
        and getattr(topo, "dp_size", 1) > 1
    ):
        ep = get_ep_group()
        if ep is not None and getattr(ep, "cpu_group", None) is not None:

            def _ep_gather(obj: Any) -> list:
                if ep.world_size == 1:
                    return [obj]
                seen = [None] * int(ep.world_size)
                torch.distributed.all_gather_object(seen, obj, group=ep.cpu_group)
                return seen

            active_gather = _ep_gather
    target = [m for m in model.modules() if isinstance(m, MoERunner)]
    known = {id(r) for r in target}
    drafter = (
        []
        if draft_model is None
        else [
            m
            for m in draft_model.modules()
            if isinstance(m, MoERunner) and id(m) not in known
        ]
    )
    plan: list[tuple[Any, _Admitted]] = []
    refused: dict[str, int] = {}
    admit_for_topo = (
        admit_fn
        if isinstance(topo, str)
        else (
            lambda r, n: (
                admit_fn(r, n, dp_size=getattr(topo, "dp_size", 1))
                if "dp_size" in admit_fn.__code__.co_varnames
                else admit_fn(r, n)
            )
        )
    )
    for runner in target + drafter:
        if is_already_armed(runner._quant_method):
            continue
        res = _admit_runner(runner, topo, admit_for_topo)
        if isinstance(res, str):
            refused[res] = refused.get(res, 0) + 1
        else:
            plan.append((runner, res))
    buckets = sorted({(m, adm.hidden) for _, adm in plan for m in adm.rows})
    entries = [(r.layer_name, repr(adm.statics)) for r, adm in plan]
    sig = hashlib.sha256(
        repr((entries, len(target), len(drafter), buckets)).encode()
    ).hexdigest()[:16]
    mesh_index = -1 if isinstance(topo, str) else topo.mesh_index
    entry_msg = dict(sig=sig, mesh_index=mesh_index, armed=len(plan))
    if active_gather is None:
        _check_ranks_agree(entry_msg)
    else:
        _check_ranks_agree(entry_msg, gather_fn=active_gather)
    ag_pairs = int(envs.TPU_MOE_TP_DECODE_AG_PAIRS)
    pieces = int(envs.TPU_MOE_TP_DECODE_EXCHANGE_PIECES)
    rs_pairs, ar_wire = _resolve_ar_rs_pairs(ag_pairs)
    ar_fast_pairs = bool(envs.TPU_MOE_TP_DECODE_AR_FAST_PAIRS) and rs_pairs > 0
    ar_hop_opt, ar_fp_pieces, ar_flat_opt, ar_small_fold = _resolve_ar_opts(
        rs_pairs, ar_fast_pairs
    )
    ar_hop_xor = 0
    if plan and (ag_pairs > 0 or rs_pairs > 0 or ar_hop_opt):
        assert not isinstance(topo, str)
        places = (
            _chip_places(topo)
            if active_gather is None
            else _chip_places(topo, gather_fn=active_gather)
        )
        if ag_pairs > 0 or rs_pairs > 0:
            all_reduce.check_chip_pairs(places)
        if ar_hop_opt:
            ar_hop_xor = all_reduce.detect_2x2_diag_xor(places)
    if plan and envs.TPU_MOE_PREFILL_ROTATED_COLLECTIVES:
        assert not isinstance(topo, str)
        if topo.mesh not in _ROTATED_PLACES:
            _ROTATED_PLACES[topo.mesh] = _rotated_places(topo)
    uncovered = [b for b in buckets if b not in _SELFTESTED_BUCKETS]
    if plan and uncovered:
        assert not isinstance(topo, str)
        device = plan[0][0].routed_experts.w13_weight.device
        has_ar_opts = bool(
            ar_hop_xor or ar_fp_pieces > 1 or ar_flat_opt or ar_small_fold
        )
        failures = (
            _selftest(
                topo,
                uncovered,
                device,
                ag_pairs,
                pieces,
                rs_pairs,
                ar_wire,
                ar_fast_pairs,
                ar_hop_xor,
                ar_fp_pieces,
                ar_flat_opt,
                ar_small_fold,
            )
            if has_ar_opts
            else _selftest(
                topo,
                uncovered,
                device,
                ag_pairs,
                pieces,
                rs_pairs,
                ar_wire,
                ar_fast_pairs,
            )
            if rs_pairs
            else _selftest(topo, uncovered, device, ag_pairs, pieces)
            if (ag_pairs or pieces)
            else _selftest(topo, uncovered, device)
        )
        seen = (active_gather or _gather)(
            dict(mesh_index=topo.mesh_index, failures=failures)
        )
        if any(s["failures"] for s in seen):
            raise RuntimeError(
                f"{log_tag}: the all-reduce self-test failed (per rank: mesh "
                f"index, failing (rows, hidden, n_valid)): {seen}"
            )
        _SELFTESTED_BUCKETS.update(uncovered)
    for runner, adm in plan:
        assert not isinstance(topo, str)
        layer = runner.routed_experts
        bias = layer.e_score_correction_bias.detach().to(torch.float32).contiguous()
        rank = _rank_tensor(layer.w13_weight.device, topo.mesh_index)
        e0 = _e0_tensor(layer.w13_weight.device, adm.experts_start)
        for name, tensor in zip(buffers, (*adm.shared, bias, rank, e0)):
            layer.register_buffer(name, tensor, persistent=False)
        statics = adm.statics
        mode = envs.TPU_MOE_TP_DECODE_HBM_OPERANDS
        if mode not in ("", "0", "drafter", "all"):
            raise ValueError(
                f"TPU_MOE_TP_DECODE_HBM_OPERANDS={mode!r}: use '', 'drafter' or 'all'"
            )
        if mode == "all" or (mode == "drafter" and id(runner) not in known):
            statics = dataclasses.replace(statics, hbm_operands=True)
        if ar_hop_xor:
            statics = dataclasses.replace(statics, ar_hop_xor=ar_hop_xor)
        setattr(layer.quant_method, op_attr, get_op_fn(topo.mesh, statics))
        if on_arm_fn is not None:
            on_arm_fn(runner, adm, topo)
        runner._shared_experts = None
        runner._forward_entry = runner._select_forward()
        runner.routed_scaling_factor = 1.0
    armed_drafter = sum(1 for r, _ in plan if id(r) not in known)
    log = log_obj.info if plan or not envs.is_set(env_flag) else log_obj.warning
    log(
        f"{log_tag}: armed %d/%d target and %d/%d drafter MoE layers (mesh "
        "index %d, kernel token counts %s, sig %s); refused: %s",
        len(plan) - armed_drafter,
        len(target),
        armed_drafter,
        len(drafter),
        mesh_index,
        sorted({m for m, _ in buckets}),
        sig,
        refused or "none",
    )
    return len(plan)


def _forward_armed(
    quant_method: Any,
    layer: Any,
    x: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    op_attr: str,
    buffers: tuple[str, ...],
    scale_attrs: tuple[str, str],
    log_tag: str,
    op_prequant_attr: str | None = None,
    op_split_attr: str | None = None,
    op_split_prequant_attr: str | None = None,
    carry: tuple[Any, torch.Tensor, Any] | None = None,
) -> torch.Tensor:
    """``carry``: ``(op, tensor, slot)``. Where no split or prequant op is
    taken, ``op`` (the layer's op built with ``carry``) runs instead and the
    carried tensor it returns goes to ``slot.value``."""
    padding = token_padding._padding_state
    assert padding is not None, f"{log_tag} needs the token-padding mask"
    sw13, ss13, sw2, ss2, bias, rank, e0 = (getattr(layer, n) for n in buffers)
    scores = moe_routing._apply_scoring_fn(layer.scoring_func, router_logits)
    split = False
    if op_split_attr is not None:
        split_slot = getattr(layer, TOKEN_SPLIT_MOE_ATTR, None)
        split = split_slot is not None and split_slot.value is not None
        if split:
            assert split_slot is not None
            split_slot.value = None
    op = getattr(quant_method, op_split_attr if split else op_attr)
    extra: tuple = ()
    if op_prequant_attr is not None:
        slot = getattr(layer, PREQUANT_MOE_ATTR, None)
        prequant = None if slot is None else slot.value
        if slot is not None and prequant is not None:
            slot.value = None
            target_attr = (
                op_split_prequant_attr
                if split and op_split_prequant_attr is not None
                else op_prequant_attr
            )
            op = getattr(quant_method, target_attr)
            extra = tuple(prequant)
    s13_attr, s2_attr = scale_attrs
    slot = None
    if carry is not None and not split and not extra:
        op, carried, slot = carry
        extra = (carried,)
    out = op(
        x,
        scores,
        bias,
        padding.local_padding_mask,
        layer.w13_weight,
        layer.w2_weight,
        getattr(layer, s13_attr),
        getattr(layer, s2_attr),
        sw13,
        ss13,
        sw2,
        ss2,
        rank,
        e0,
        *extra,
    )
    if slot is None:
        return out
    out, slot.value = out
    return out
