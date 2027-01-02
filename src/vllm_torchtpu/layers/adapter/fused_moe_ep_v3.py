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
"""The v3 fused expert-parallel MoE kernel behind vLLM's MoE layer: the torch
bridge and the kernel binding.

The default MoE path pays the expert-parallel exchange as two separate
collectives around a per-rank compute chain: vLLM all-gathers the tokens, this
rank routes them, permutes, runs two grouped matmuls, combines, and then vLLM
reduce-scatters the result, with that reduce-scatter fully exposed while the
all-gather hides behind the compute.

This path hands the whole layer to one SPMD program instead. The kernel selects
its own top-k, pushes each routed row straight to the rank that owns its
expert, runs the expert matmuls, and pushes results back, so the transport
overlaps the matmuls rather than bracketing them. It replaces, per layer: the
router's full sort, both routed-row argsorts, the SparseCore permute, both
grouped matmuls, the combine, and both collectives.

``MOE_FUSED_EP_KERNEL_MIN_TOKENS`` decides once, at weight load, against the
scheduler's largest batch, whether to build this operation for the deployment.
When it is built, ``step_min_tokens()`` (a per-layout table) keeps smaller
compiled token shapes on the few-token kernel or the grouped-matmul path while
larger shapes use this fully fused path.

The kernel binding. `kernels/fused_moe/v3` is the kernel's own package, whose
entry point is `fused_ep_moe`. `_build_op` below gives the op a `run_moe`
over global arrays sharded on the EP axis: x [tokens, hidden], w1 [E, hidden,
2 * inter], w2 [E, inter, hidden], the per-output-channel fp8 scales [E, N],
the router logits [tokens, E], this rank's mesh index and the per-rank
valid-token prefix, returning one [tokens, hidden] output sharded like x. The
scale squeeze and PCP width helpers come from `fused_moe_ep`. The binding
uses the kernel's `top_k`, `tile_rows`, and `activation` arguments, with
these export and padding constraints:
- the rank tensor is handed to the kernel as its shard-index operand,
  because `lax.axis_index` lowers to a partition-id the export path refuses;
- with padding skipped (`TPU_MOE_SKIP_PADDED_TOKENS`), each rank's valid-row
  count is the kernel's `valid_tokens` operand: the select kernel routes a
  row past it nowhere and the transport zeroes its input row, so nothing of
  it travels; its output row comes back as zero (`fused_ep_moe`'s contract)
  and is padding the caller drops. A rank with no valid rows still takes part
  in every collective.
"""

import dataclasses
from collections.abc import Mapping
from typing import Any

import jax
import torch
from jax.sharding import PartitionSpec

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    ep_rank_order,
)
from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
from vllm_torchtpu.kernels.fused_moe.v3 import (
    LANES,
    MESH_AXIS,
    SUPPORTED_GENERATIONS,
    Config,
    fused_ep_moe,
    supported_on,
    transport,
)
from vllm_torchtpu.kernels.fused_moe.v3.layer import expert_buffers_that_fit
from vllm_torchtpu.layers.adapter.fused_moe_ep import (
    _max_node_tokens,
    _pcp_size,
    _squeeze_channel_scale,
    _squeeze_channel_scale_checked,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The FFN tile height (the kernel's `tile_rows`); smaller tiles are far
# slower with the kernel's DMA strategy, so it is not a knob.
TILE_ROWS = 128
WEIGHT_FORMAT = "fp8"


# Kernel settings beyond Config.for_shape, per Qwen3.5 decode layout
# (data_parallel_size, tensor_parallel_size). (4, 2) is what the DP4 x TP2
# decode legs ran: the combine over real tokens, the sort-index live mask, the
# reordered program chain, and the dense-slots layer for calls of at most
# Config.dense_slots_max_tokens rows per shard.
# Other models, and other layouts, keep for_shape's settings: these paths were
# validated on Qwen3.5 only.
QWEN3_5_CONFIG_BY_LAYOUT: dict[tuple[int, int], dict[str, Any]] = {
    (4, 2): {
        "combine_real_tokens": True,
        "sort_index_compare": True,
        "reorder_chain": True,
        "dense_slots": True,
    },
}
# The overrides prebuild_fused_moe_ep selected for this process, applied by
# served_config; empty until then.
_CONFIG_OVERRIDES: dict[str, Any] = {}


def layout_overrides(vllm_config: Any) -> dict[str, Any]:
    """The Qwen3.5 layout table's entry for this engine: empty for another
    model, a layout without an entry, or no engine config (None, or a config
    without a model yet)."""
    from vllm_torchtpu.layers.adapter import sequence_parallel
    from vllm_torchtpu.models.qwen3_5 import settings as qwen3_5_settings

    if vllm_config is None or getattr(vllm_config, "model_config", None) is None:
        return {}
    if not qwen3_5_settings.is_qwen3_5(vllm_config.model_config):
        return {}
    layout = sequence_parallel.parallel_layout(vllm_config.parallel_config)
    return dict(QWEN3_5_CONFIG_BY_LAYOUT.get(layout, {})) if layout else {}


def apply_config_overrides(config: Config, overrides: Mapping[str, Any]) -> Config:
    """`config` with the named fields replaced. Empty: `config` unchanged. An
    unknown field, or a value the Config refuses, raises."""
    if not overrides:
        return config
    known = {f.name for f in dataclasses.fields(Config)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ValueError(f"fused EP v3: unknown Config fields {unknown}")
    return dataclasses.replace(config, **overrides)


def served_config(
    *, hidden: int, inter: int, experts_per_shard: int, top_k: int, log: bool = True
) -> Config:
    """The kernel's own settings for this shape (Config.for_shape), logged
    once so every precision and structural choice is on record. The
    weight-load check passes log=False: a layer it refuses never runs these
    settings, so they are logged when the operation is built."""
    config = Config.for_shape(
        hidden=hidden, inter=inter, experts_per_shard=experts_per_shard, top_k=top_k
    )
    config = apply_config_overrides(config, _CONFIG_OVERRIDES)
    if not log:
        return config
    logger.info_once(
        "Fused EP MoE (latest kernel) settings for hidden=%d inter=%d "
        "experts_per_shard=%d top_k=%d: tile_rows=%d weight_format=%s "
        "result_rows=%s elementwise=%s combine=%s row_scale_dtype=%s "
        "sorted_rows=%s token_block=%s weight_slots=%d weight_prefetch=%d "
        "result_slots=%d row_fetch_ahead=%d vmem_fraction=%s",
        hidden,
        inter,
        experts_per_shard,
        top_k,
        TILE_ROWS,
        WEIGHT_FORMAT,
        config.result_rows,
        config.elementwise_dtype,
        config.combine_dtype,
        config.row_scale_dtype,
        config.sorted_rows,
        config.token_block,
        config.weight_slots,
        config.weight_prefetch,
        config.result_slots,
        config.row_fetch_ahead,
        config.vmem_fraction,
    )
    return config


def run_moe_v3(
    mesh,
    topk: int,
    renormalize: bool,
    activation: str,
    *,
    hidden: int,
    inter: int,
    experts_per_shard: int,
):
    """The `run_moe` the adapter's op wraps, on the latest kernel."""
    if MESH_AXIS not in mesh.axis_names:
        raise ValueError(
            f"the latest kernel splits the experts over the mesh axis named "
            f"{MESH_AXIS!r}; the adapter's mesh has {mesh.axis_names}"
        )
    ep = mesh.shape[MESH_AXIS]
    config = served_config(
        hidden=hidden, inter=inter, experts_per_shard=experts_per_shard, top_k=topk
    )

    # The dense-slots layer (models/qwen3_5/kernels/dense_slots.py): off by
    # default; the Qwen3.5 layout table turns it on at DP4 x TP2 for calls of
    # at most Config.dense_slots_max_tokens rows per shard, a multiple of 8
    # (every sequence-parallel step the fused EP gate admits there), and
    # other calls keep the v3 layer.
    dense_on, dense_max = config.dense_slots, config.dense_slots_max_tokens
    if dense_on:
        logger.info_once(
            "Fused EP MoE: dense-slots layer ON for calls of <= %d rows per "
            "shard; larger calls keep the v3 layer",
            dense_max,
        )

    def run_moe(x, w1, w2, w1_scale, w2_scale, gating, rank, valid_tokens):
        # The torch bridge exports the whole op as one jitted function, and
        # the export path's SPMD partitioner refuses the layer's own inner
        # jit, a side-effecting custom call without a sharding (these
        # programs' outputs carry their dependencies), and `lax.axis_index`
        # as a partition-id. So the layer runs without its jit and without
        # side effects, and the shard's index goes in as data: rank, int32
        # [ep, 1], each shard's mesh index, the adapter's device tensor.
        # A row with a NaN logit routes nowhere, as in main's fused EP v2
        # kernel, whose softmax leaves such a row no finite score; rows past
        # valid_tokens route nowhere without it.
        if (
            dense_on
            and x.shape[0] // ep <= dense_max
            and (x.shape[0] // ep) % 8 == 0
            and activation == "silu"
            and WEIGHT_FORMAT == "fp8"
        ):
            logger.info_once(
                "Fused EP MoE: dense-slots layer traced for %d rows (%d per shard)",
                x.shape[0],
                x.shape[0] // ep,
            )
            # Only the Qwen3.5 layout table turns the dense-slots layer on,
            # and the layer lives with the Qwen3.5 kernels.
            from vllm_torchtpu.models.qwen3_5.kernels import dense_slots

            return dense_slots.dense_slots_moe(
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                gating,
                top_k=topk,
                renormalize=renormalize,
                mesh=mesh,
                tile_rows=TILE_ROWS,
                config=config,
                experts_per_shard=experts_per_shard,
                shard_index=rank,
                valid_tokens=valid_tokens,
                drop_nan_rows=True,
                side_effects=False,
            )
        return fused_ep_moe(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            top_k=topk,
            renormalize=renormalize,
            mesh=mesh,
            tile_rows=TILE_ROWS,
            weight_format=WEIGHT_FORMAT,
            activation=activation,
            drop_nan_rows=True,
            config=config,
            shard_index=rank,
            experts_per_shard=experts_per_shard,
            valid_tokens=valid_tokens,
            side_effects=False,
            wrap_in_jit=False,
        )

    return run_moe


# One op for every shape: the v3 kernel derives its routing block from the
# operands when they are not given, so nothing here has to vary
# with the token count -- which is what keeps the token count out of the traced
# graph.
FUSED_MOE_EP_OP_NAME = "pallas::fused_moe_ep"

# One op for the process, built at weight-load time. The compiled forward may
# only look it up: a `jax.sharding.Mesh` holds a
# numpy object array of TpuDevice, and Dynamo tries to turn anything it sees
# into a tensor, so the mesh must never appear in a traced frame.
_OP: Any = None
# The shape and routing the op was built for; a layer whose own differ is
# not eligible (`fused_moe_ep_supported`).
_OP_CONTRACT: tuple | None = None
_EP_SIZE: int | None = None
_SKIP_PADDED_TOKENS = False
# This rank's mesh index, as a device tensor. The kernel needs it as data;
# see the note in the v3 kernel on why a value computed inside the traced
# function turns into a `partition-id` XLA will not accept.
_RANK_BUFFER: Any = None
# Which EP rank's expert block sits at each mesh index, or None for the
# identity. See `_to_mesh_expert_order`.
_EXPERT_ORDER: Any = None


def fused_moe_ep_supported(owner: Any = None) -> bool:
    """Whether `prebuild_fused_moe_ep` armed the fused path.

    Shape selection belongs to the FP8 method, which owns the EP exchange and
    selects the fused kernel, the few-token kernel or the grouped-matmul path
    for each compiled static shape.
    With no `owner` this reports whether the operation exists at all. `owner`
    is the MoE layer `prebuild_fused_moe_ep` was given, or an object that
    holds a copy of its mark: prebuild marks the layer eligible when its
    shape and routing match the operation, which is built once for the
    process from the first eligible layer, and a quant method that calls
    prebuild copies the layer's mark onto itself before it asks about itself
    (as v2's quant methods record the op prebuild returns). A layer that was
    refused, or whose shape differs, is answered False and takes the
    grouped-matmul path.
    """
    if _OP is None:
        return False
    if owner is None:
        return True
    return bool(getattr(owner, "_tpu_fused_ep_eligible", False))


def _build_op(
    mesh,
    topk: int,
    renormalize: bool,
    activation: str,
    skip_padded_tokens: bool,
    *,
    hidden: int,
    inter: int,
    local_experts: int,
):
    run_moe = run_moe_v3(
        mesh,
        topk,
        renormalize,
        activation,
        hidden=hidden,
        inter=inter,
        experts_per_shard=local_experts,
    )

    # Add the valid-prefix operand only when padding is skipped.
    if skip_padded_tokens:

        def moe(
            x: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            gating: jax.Array,
            valid_tokens: jax.Array,
            rank: jax.Array,
        ) -> jax.Array:
            return run_moe(x, w1, w2, w1_scale, w2_scale, gating, rank, valid_tokens)

        input_specs = (PartitionSpec(EP_AXIS_NAME),) * 8
    else:

        def moe(
            x: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            gating: jax.Array,
            rank: jax.Array,
        ) -> jax.Array:
            return run_moe(x, w1, w2, w1_scale, w2_scale, gating, rank, None)

        input_specs = (PartitionSpec(EP_AXIS_NAME),) * 7

    spec = PartitionSpec(EP_AXIS_NAME)

    def _fake(x, *_args, **_kwargs):
        # Shaped like x without an export: a fake that exported at the
        # operands' concrete shapes would pin the caller's token count.
        return torch.empty_like(x)

    # Use shard-local output shapes: the stock bridge sizes outputs from
    # export avals that record shard_map results as replicated, which can
    # assign the mesh-wide row count to each rank's output.
    op = sharded_jax_op(
        FUSED_MOE_EP_OP_NAME,
        moe,
        mesh=mesh,
        # x, w1, w2, w1_scale, w2_scale, gating, rank and, with padding
        # skipped, valid_tokens -- every operand is sharded on axis 0 over the
        # EP axis, and so is the single output.
        input_partition_specs=input_specs,
        output_partition_specs=spec,
        fake=_fake,
    )
    global _OP, _SKIP_PADDED_TOKENS
    _OP = op
    _SKIP_PADDED_TOKENS = skip_padded_tokens
    return op


# Smallest per-rank row count of a step the kernel takes, keyed on
# (data_parallel_size, tensor_parallel_size); other layouts use the default.
# The entries are the values the Qwen3.5 decode layouts ran at: DP4 x TP2
# (32) and TP8 (33).
DEFAULT_STEP_MIN_TOKENS = 64
STEP_MIN_TOKENS_BY_LAYOUT: dict[tuple[int, int], int] = {(4, 2): 32, (1, 8): 33}


def step_min_tokens(parallel_config: Any = None) -> int:
    """The per-rank row gate for the layout of ``parallel_config``, or of this
    process's model-parallel groups when it is None."""
    from vllm_torchtpu.layers.adapter import sequence_parallel as _sp

    layout = _sp.parallel_layout(parallel_config)
    if layout is None:
        return DEFAULT_STEP_MIN_TOKENS
    return STEP_MIN_TOKENS_BY_LAYOUT.get(layout, DEFAULT_STEP_MIN_TOKENS)


def _step_min_tokens() -> int:
    return step_min_tokens()


_NO_VALID_COUNT = (
    "fused EP padding skipping is enabled but the runner installed no padding "
    "state that tracks valid tokens (TokenPaddingState track_valid_tokens)"
)


def fused_moe_ep(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    router_logits: torch.Tensor,
) -> torch.Tensor:
    """Run one MoE layer through the fused EP kernel.

    Takes this rank's own tokens and returns this rank's own tokens: the
    dispatch and combine happen inside the program, so the caller must not
    all-gather the input or reduce-scatter the output. Only call it when
    `fused_moe_ep_supported` said yes.
    """
    args = (
        hidden_states,
        w1,
        w2,
        _squeeze_channel_scale_checked(w1_scale),
        _squeeze_channel_scale_checked(w2_scale),
        _to_mesh_expert_order(router_logits),
    )
    if _SKIP_PADDED_TOKENS:
        from vllm_torchtpu.layers.adapter import token_padding

        # Under tensor parallelism the kernel takes only sequence-parallel
        # steps (`prebuild_fused_moe_ep`), whose rows are this TP rank's shard
        # of the step, so it gets that shard's count, not the step's.
        valid_tokens = token_padding.valid_tokens_for(
            hidden_states.shape[0], tensor_parallel_size() > 1
        )
        if valid_tokens is None:
            raise RuntimeError(_NO_VALID_COUNT)
        return _OP(*args, valid_tokens, _RANK_BUFFER)
    return _OP(*args, _RANK_BUFFER)


def reads_valid_count() -> bool:
    """Whether the built op takes each rank's valid-row count: it was armed
    with padded-row skipping (`TPU_MOE_SKIP_PADDED_TOKENS` on when its first
    layer was armed). The runner's padding state then tracks the count
    (`track_valid_tokens`), which the op's calls and
    `retain_fused_ep_graph_inputs` read."""
    return _OP is not None and _SKIP_PADDED_TOKENS


def retain_fused_ep_graph_inputs(output: torch.Tensor) -> torch.Tensor:
    """Keep fused-EP buffers stable across shape-specific graphs."""
    graph_inputs = [_RANK_BUFFER, _EXPERT_ORDER]
    if _SKIP_PADDED_TOKENS:
        from vllm_torchtpu.layers.adapter import token_padding

        # As fused_moe_ep reads it: under tensor parallelism, this rank's
        # share of the step's count, which reads the rank's row offset too,
        # so both sides of the step gate keep the same graph inputs.
        valid_tokens = token_padding.valid_tokens_for(
            output.shape[0], tensor_parallel_size() > 1
        )
        if valid_tokens is None:
            raise RuntimeError(_NO_VALID_COUNT)
        graph_inputs.append(valid_tokens)

    marker = None
    for graph_input in graph_inputs:
        if graph_input is None:
            continue
        value = graph_input.reshape(-1)[0].to(output.dtype)
        zero = value - value
        marker = zero if marker is None else marker + zero
    return output if marker is None else output + marker


def _to_mesh_expert_order(router_logits: torch.Tensor) -> torch.Tensor:
    """Reindex the expert axis from EP-rank order to mesh order.

    The kernel reads a token's expert id as `mesh_index * experts_per_shard +
    j`, but vLLM numbers experts by EP rank, and the mesh is ordered by device
    id (see `ep_mesh.ep_rank_order`). Where those two orders differ, the block
    of logits for EP rank r has to move to the position of the mesh index that
    rank sits at. The output is per token, so nothing has to be undone
    afterwards. `_EXPERT_ORDER` is None when the orders already agree, which is
    every deployment whose EP ranks come up in device-id order.
    """
    if _EXPERT_ORDER is None:
        return router_logits
    # Split and rejoin the expert axis without naming the token axis: reading
    # `shape[0]` here would put the token count in the traced graph.
    blocks = router_logits.unflatten(-1, (_EP_SIZE, -1))
    return blocks.index_select(-2, _EXPERT_ORDER).flatten(-2)


def _expert_block_permutation(ep: int, device) -> torch.Tensor | None:
    """Which EP rank's expert block belongs at each mesh index, or None.

    None means the identity, so the hot path can skip the gather entirely.
    """
    order = ep_rank_order()
    if order is None or tuple(order) == tuple(range(ep)):
        return None
    if sorted(order) != list(range(ep)):
        raise ValueError(f"EP rank order {order} is not a permutation of range({ep})")
    # A tuple, not a list: `info_once` keys its cache on the arguments.
    logger.info_once(
        "Fused EP MoE: EP ranks are not in device-id order, so the expert "
        "axis is reindexed to mesh order | ep_rank_at_mesh_index=%s",
        order,
    )
    return torch.tensor(order, dtype=torch.int32, device=device)


def sequence_parallel_rows_per_rank(tp: int, parallel_config: Any = None) -> int:
    """The fewest rows per rank a sequence-parallel step has under tensor
    parallelism: a step is sliced from the layout's row threshold
    (``sequence_parallel.min_rows``) up, over ``tp`` ranks. The layout is
    ``parallel_config``'s, or this process's model-parallel groups' when it
    is None. The FP8 method's step gate, the load-time warning below and
    ``check_kernel_threshold`` all read it, so they agree on whether every
    sequence-parallel step reaches the fused kernel's per-rank gate."""
    from vllm_torchtpu.layers.adapter import sequence_parallel as _sp

    return _sp.min_rows(parallel_config) // tp


def step_gate_reads_rows(tp: int, parallel_config: Any = None) -> bool:
    """Whether the FP8 method's step gate (``fp8._fused_kernel_takes``)
    compares a step's traced row count with this kernel's per-rank gate at
    the layout of ``parallel_config``: always without tensor parallelism, and
    under it while the sequence-parallel row threshold leaves a sliced step
    fewer rows per rank than the gate. Dynamo turns that comparison into a
    guard on the token count, so a graph traced once serves only the buckets
    on the side of the gate it was traced at."""
    if tp <= 1:
        return True
    return sequence_parallel_rows_per_rank(tp, parallel_config) < step_min_tokens(
        parallel_config
    )


def _traced_per_bucket_group() -> bool:
    """Whether the module being loaded is the backbone, the one module the
    runner re-traces once per bucket group (``_precompile_backbone``), so each
    side of a token-count branch gets its own graph.

    Read off vLLM's compile model tag. A speculative drafter's load runs
    under its own tag (``set_model_tag("eagle_head")`` in the Eagle3/MTP
    proposer, ``"dflash_head"`` in DFlash), around both the model's
    construction and its weight load, and the same tag keys the drafter's
    compile cache. The drafter is then compiled once for every bucket. The
    DCP attention merge reads this tag for the same reason."""
    from vllm.compilation import backends as vllm_compilation_backends

    return vllm_compilation_backends.model_tag == "backbone"


def _kernel_threshold_rule(ep: int, tp: int, cap: int) -> tuple[bool, str]:
    """Whether the few-token kernel at ``cap`` rows meets this kernel's step
    gate, and the rule that names both ranges. Row counts are per MoE call
    across the node, the few-token cap's units."""
    # The layout `tp` was read from (see `_current_parallel_config`).
    parallel_config = _current_parallel_config()
    gate = step_min_tokens(parallel_config)
    if tp > 1:
        from vllm_torchtpu.layers.adapter import sequence_parallel as _sp

        # Under tensor parallelism this kernel takes only the sequence-parallel
        # steps (at least `start` rows, split over `tp` ranks); a smaller step
        # stays replicated and takes the few-token kernel up to `cap` rows and
        # the routed grouped-matmul path above it.
        start = _sp.min_rows(parallel_config)
        meets = gate <= sequence_parallel_rows_per_rank(tp, parallel_config)
        if cap * 2 >= start:
            rule = (
                f"the few-token kernel up to {cap} rows, sequence parallelism "
                f"and the fused EP kernel from {start} rows ({gate} per rank)"
            )
        else:
            rule = (
                f"the few-token kernel up to {cap} rows, routed grouped-matmul "
                f"in ({cap}, {start}), and sequence parallelism + fused EP "
                f"from {start} rows ({gate} per rank)"
            )
        return meets, rule
    # An engine's rows below the gate are gathered from all ep engines.
    meets = cap >= ep * max(gate - 1, 0)
    rule = (
        f"the few-token kernel up to {cap} rows across the node, the "
        f"fused EP kernel from {gate} rows per engine "
        f"({ep * gate} across the node)"
    )
    return meets, rule


def check_kernel_threshold(ep: int, tp: int, lowtok_cap: int = 0) -> None:
    """Refuse a few-token cap that leaves steps between the few-token kernel
    and this one. ``lowtok_cap`` is 0 when the few-token kernel is not armed;
    then the grouped-matmul path is the kernel below this one by choice."""
    if lowtok_cap <= 0:
        return
    meets, rule = _kernel_threshold_rule(ep, tp, int(lowtok_cap))
    if not meets:
        raise ValueError(
            "The MoE kernel thresholds leave steps between the two kernels ("
            f"{rule}). The few-token cap and this layout's entries in "
            "STEP_MIN_TOKENS_BY_LAYOUT and sequence_parallel's row table "
            "must meet."
        )
    logger.info_once("MoE kernels: %s.", rule)


def lowtok_cap_gap(layer, cap: int) -> str | None:
    """The rule ``check_kernel_threshold`` would refuse for the few-token kernel
    at ``cap`` rows and this kernel on ``layer``, or None: when they meet, or
    when this kernel would not take the layer's steps by the layout checks
    ``prebuild_fused_moe_ep`` makes first (v3 requested, no prefill context
    parallelism, sequence parallelism under tensor parallelism). Its later
    checks (a module compiled once, expert parallelism, the EP mesh, which is
    a collective, the layer's weights and routing, the op's contract) are not
    repeated here: a layer they refuse can still get a rule, which only keeps
    the few-token kernel off that layer. Without expert parallelism the
    expert-parallel size is 1, where the Qwen3.5 rule sets no cap, so this is
    not asked."""
    if not (envs.USE_MOE_FUSED_EP_KERNEL and envs.MOE_FUSED_EP_KERNEL_IMPL == "v3"):
        return None
    if _pcp_size(layer) > 1:
        return None
    tp = _tensor_parallel_size()
    from vllm_torchtpu.layers.adapter import sequence_parallel as _sp

    if tp > 1 and not (_sp.enabled() and layer.moe_config.is_sequence_parallel):
        return None
    meets, rule = _kernel_threshold_rule(int(layer.moe_config.ep_size), tp, cap)
    return None if meets else rule


def prebuild_fused_moe_ep(layer, topk: int, renormalize: bool, activation: str) -> None:
    """Resolve the mesh and register the fused-EP op, once per process.

    Called once per layer from `process_weights_after_loading`. Everything here
    is forbidden inside a compiled forward: mapping EP ranks to TPU device ids
    is an `all_gather_object`, and a `Mesh` cannot survive Dynamo's tracing.
    """
    global _OP_CONTRACT, _TP_SIZE, _EP_SIZE, _RANK_BUFFER, _EXPERT_ORDER
    global _CONFIG_OVERRIDES
    layer._tpu_fused_ep_eligible = False
    if not envs.USE_MOE_FUSED_EP_KERNEL:
        return
    from vllm.config import get_current_vllm_config_or_none

    # Under the loader's config context: the Qwen3.5 layout table's entry.
    _CONFIG_OVERRIDES = layout_overrides(get_current_vllm_config_or_none())
    # Under tensor parallelism the kernel arms for the sequence-parallel steps,
    # where each rank holds its own slice of the batch; a replicated step
    # stays off the kernel (`_fused_kernel_takes` in the FP8 method), since
    # the op would do ep_size times the expert work for one batch of output.
    # Prefill context parallelism retains vLLM's outer PCP all-gather and
    # reduce-scatter when `pcp_size > 1 and not use_all2all_kernels`.
    # `_patch_moe_explicit_pcp_collectives` enforces that condition for
    # `use_ep and pcp_size > 1 and dp_size == 1`. The fused kernel already
    # combines every expert contribution, so the outer reduce-scatter
    # would multiply its result by pcp_size. Refuse this combination.
    pcp = _pcp_size(layer)
    if pcp > 1:
        logger.warning_once(
            "Fused EP MoE not engaged: prefill context parallelism "
            "(pcp_size=%d) keeps vLLM's own all-gather/reduce-scatter around "
            "the layer, and this kernel already combines over every expert, "
            "so arming both would multiply the MoE output by %d.",
            pcp,
            pcp,
        )
        return

    # Read here, under the loader's config context, and kept with the op for
    # the traced forward (`_TP_SIZE`): the warm-up traces run outside any
    # config context, where this lookup reads 1. The row gates below are read
    # for the same layout, not off the TP group, which a draft's weight load
    # collapses to width 1.
    tp = _tensor_parallel_size()
    parallel_config = _current_parallel_config()
    if tp > 1 and not (
        envs.TPU_MOE_SEQUENCE_PARALLEL and layer.moe_config.is_sequence_parallel
    ):
        logger.warning_once(
            "Fused EP MoE not engaged on layer %s: under tensor parallelism "
            "(tp_size=%d) without sequence parallelism (layer_is_sp=%s) the "
            "batch is replicated on every rank, so the kernel would do %dx "
            "the expert work per batch. Replicated-input MoE paths serve "
            "these steps.",
            getattr(layer, "layer_name", "<unnamed>"),
            tp,
            layer.moe_config.is_sequence_parallel,
            tp,
        )
        return
    if tp > 1:
        # With sequence parallelism each rank passes its own rows to the kernel.
        gate = step_min_tokens(parallel_config)
        logger.info_once(
            "Fused EP MoE under tensor parallelism (tp_size=%d) with sequence "
            "parallelism: each rank's own rows, steps of at least %d rows "
            "per rank.",
            tp,
            gate,
        )
        from vllm_torchtpu.layers.adapter import sequence_parallel as _sp

        rows_per_rank = sequence_parallel_rows_per_rank(tp, parallel_config)
        if rows_per_rank < gate:
            logger.warning_once(
                "Fused EP MoE: the sequence-parallel row threshold of %d rows "
                "guarantees %d rows per rank on a sequence-parallel step, "
                "below this layout's step gate of %d (STEP_MIN_TOKENS_BY_LAYOUT), "
                "so a traced row-count guard decides which sequence-parallel "
                "steps take the kernel, and a compile size of exactly %d tokens "
                "may fail to trace. Give this layout a row threshold of at least "
                "%d rows in sequence_parallel's row table.",
                _sp.min_rows(parallel_config),
                rows_per_rank,
                gate,
                gate * tp,
                gate * tp,
            )

    # A module compiled once for every token bucket, such as a speculative
    # drafter, cannot branch on the token count: the backbone is the only
    # module re-traced per bucket group, and the first bucket on the other
    # side of such a branch fails to compile (ShapeSpecializationError). So
    # while the step gate reads the traced row count, the drafter's layers
    # keep vLLM's dispatch and combine at every size and the backbone keeps
    # this kernel. Once the sequence-parallel threshold gives every sliced
    # step the gate's rows per rank (with a drafter, once its proposer
    # records each draft's form: sequence_parallel.DRAFT_RECORDS_STEP_FORM),
    # the gate no longer reads the row count and the drafter arms too.
    if not _traced_per_bucket_group() and step_gate_reads_rows(tp, parallel_config):
        from vllm.compilation import backends as vllm_compilation_backends

        from vllm_torchtpu.layers.adapter import sequence_parallel as _sp

        logger.warning_once(
            "Fused EP MoE not engaged on layer %s of the %r module: that "
            "module is compiled once for every token bucket, and at this "
            "layout (tp_size=%d, a sequence-parallel row threshold of %d rows) "
            "the step gate of %d rows per rank compares the traced row count, "
            "which would tie its graph to one side of the gate. The layer "
            "takes vLLM's dispatch and combine at every size.",
            getattr(layer, "layer_name", "<unnamed>"),
            vllm_compilation_backends.model_tag,
            tp,
            _sp.min_rows(parallel_config),
            step_min_tokens(parallel_config),
        )
        return

    # The experts have to be expert-parallel, and this is checked before the
    # mesh: vLLM builds an EP group for every MoE model whether or not expert
    # parallelism is on, and `build_ep_mesh` gathers device ids over it.
    if not layer.moe_config.moe_parallel_config.use_ep:
        logger.warning_once(
            "Fused EP MoE not engaged: the experts are replicated, not "
            "expert-parallel; the kernel addresses experts by shard."
        )
        return

    mesh = build_ep_mesh()
    if mesh is None:
        logger.info_once(
            "Fused EP MoE requested but there is no EP group; "
            "the grouped-matmul path serves every step."
        )
        return
    ep = mesh.shape[EP_AXIS_NAME]

    w1, w2 = layer.w13_weight, layer.w2_weight
    w1_scale = layer.w13_weight_scale_inv
    w2_scale = layer.w2_weight_scale_inv
    # Under a copies placement the rank's tensors carry copy slots after its
    # primaries. The op is built for the primaries alone (experts_per_shard),
    # and routing selects primaries only; the FP8 method's forward passes the
    # layer's full tensors, the copy slots included.
    from vllm_torchtpu.layers.adapter import expert_placement as _placement

    n_prim = getattr(layer, _placement.PRIMARY_EXPERTS_ATTR, None)
    if n_prim is not None and int(n_prim) < int(w1.shape[0]):
        n_prim = int(n_prim)
        w1, w2, w1_scale, w2_scale = (
            w1[:n_prim],
            w2[:n_prim],
            w1_scale[:n_prim],
            w2_scale[:n_prim],
        )
    local_experts, hidden = w1.shape[0], w1.shape[1]
    inter = w1.shape[2] // 2

    # Build fused EP only when the largest batch justifies it. The EP group
    # holds ep // tp scheduler batches: the TP ranks of a DP rank split one
    # batch's rows between them (sequence parallelism) rather than adding one.
    max_node_tokens = _max_node_tokens(ep // tp)
    if max_node_tokens < envs.MOE_FUSED_EP_KERNEL_MIN_TOKENS:
        logger.info_once(
            "Fused EP MoE not engaged: the largest node-wide batch is %d "
            "tokens, below MOE_FUSED_EP_KERNEL_MIN_TOKENS=%d.",
            max_node_tokens,
            envs.MOE_FUSED_EP_KERNEL_MIN_TOKENS,
        )
        return

    from vllm_torchtpu.layers.adapter import moe_routing

    reason = (
        _unsupported_layer_reason(layer, local_experts, ep)
        or moe_routing.plain_softmax_topk_unsupported(layer, renormalize=renormalize)
        or _unsupported_reason(
            w1, w2, w1_scale, w2_scale, local_experts, hidden, inter, activation
        )
        or _unsupported_kernel_reason(
            mesh, topk=topk, hidden=hidden, inter=inter, local_experts=local_experts
        )
    )
    if reason is not None:
        logger.warning_once("Fused EP MoE not engaged: %s", reason)
        return

    idx = ep_mesh_index()
    if idx is None or not (0 <= idx < ep):
        logger.warning_once(
            "Fused EP MoE not engaged: ep_mesh_index()=%s out of range [0, %d).",
            idx,
            ep,
        )
        return

    # The parallel widths are part of the contract: the op and the state kept
    # with it (`_TP_SIZE`, `_EP_SIZE`) are for one layout.
    contract = (
        topk,
        bool(renormalize),
        activation,
        hidden,
        inter,
        local_experts,
        bool(envs.TPU_MOE_SKIP_PADDED_TOKENS),
        ep,
        tp,
    )
    if _OP is not None and contract != _OP_CONTRACT:
        logger.warning_once(
            "Fused EP MoE not engaged for a layer whose shape, routing or "
            "parallel widths %s differ from the operation's %s; that layer "
            "takes the grouped-matmul path.",
            contract,
            _OP_CONTRACT,
        )
        return
    # Only for a layer the kernel takes: a refused layer keeps the
    # grouped-matmul path, whatever the few-token kernel's cap. The FP8
    # method arms the few-token kernel before this, so its cap is known.
    from vllm_torchtpu.layers.adapter.quantization import moe_lowtok_scores

    check_kernel_threshold(ep, tp, lowtok_cap=moe_lowtok_scores.armed_max_tokens())
    if _OP is None:  # built once, from the first eligible layer
        _build_op(
            mesh,
            topk,
            renormalize,
            activation,
            envs.TPU_MOE_SKIP_PADDED_TOKENS,
            hidden=hidden,
            inter=inter,
            local_experts=local_experts,
        )
        # The process-wide state the op's calls read is set with the op and
        # never by a later layer, refused or admitted. The kernel's index is
        # this rank's position in the mesh, which is ordered by device id,
        # not its EP rank.
        _OP_CONTRACT = contract
        _TP_SIZE = tp
        _EP_SIZE = ep
        _RANK_BUFFER = torch.tensor(
            [[idx]], dtype=torch.int32, device=layer.w13_weight.device
        )
        _EXPERT_ORDER = _expert_block_permutation(ep, layer.w13_weight.device)
    layer._tpu_fused_ep_eligible = True
    logger.info_once(
        "Fused EP MoE armed | kernel=%s hidden=%d inter=%d local_experts=%d "
        "ep=%d topk=%d tile_rows=%d skip_padded_tokens=%s",
        "v3",
        hidden,
        inter,
        local_experts,
        ep,
        topk,
        TILE_ROWS,
        envs.TPU_MOE_SKIP_PADDED_TOKENS,
    )


def _unsupported_layer_reason(layer, local_experts: int, ep: int) -> str | None:
    """Why this layer's parallel layout or biases cannot go through the
    kernel, or None. Whether the experts are expert-parallel at all is
    checked before the mesh is built (`prebuild_fused_moe_ep`)."""
    if layer.global_num_experts != local_experts * ep:
        return (
            f"{layer.global_num_experts} experts do not split evenly "
            f"over {ep} shards of {local_experts}"
        )
    if (
        getattr(layer, "w13_bias", None) is not None
        or getattr(layer, "w2_bias", None) is not None
    ):
        return "the bridge passes no expert biases"
    return None


def _unsupported_reason(
    w1, w2, w1_scale, w2_scale, local_experts, hidden, inter, activation
) -> str | None:
    """Why this layer cannot use the fused kernel, or None if it can."""
    if (
        w1.ndim != 3
        or w2.ndim != 3
        or w2.shape[0] < local_experts
        or w1.shape[0] != w2.shape[0]
    ):
        return f"weight rank/expert mismatch {tuple(w1.shape)} {tuple(w2.shape)}"
    if w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        return (
            f"the kernel's fp8 form takes float8_e4m3fn expert weights, "
            f"got {w1.dtype} / {w2.dtype}"
        )
    if w2.shape[1] != inter or w2.shape[2] != hidden:
        return f"w2 {tuple(w2.shape)} is not [E, {inter}, {hidden}]"
    if activation != "silu":
        return f"activation {activation!r} is not wired to the kernel's ACT_FNS"
    if _squeeze_channel_scale(w1_scale, local_experts, 2 * inter) is None:
        return (
            "w1_scale is not the per-output-channel form the kernel takes; "
            "a block-scaled weight is a different kernel format"
        )
    if _squeeze_channel_scale(w2_scale, local_experts, hidden) is None:
        return "w2_scale is not the per-output-channel form the kernel takes"
    return None


def _unsupported_kernel_reason(
    mesh, *, topk: int, hidden: int, inter: int, local_experts: int
) -> str | None:
    """Why the kernel would refuse this layer when its first forward is
    traced, or None.

    These are the kernel's checks that read only the chip, the mesh and the
    layer's widths, never a step's token count. Inside the compiled forward
    they can only raise, so they are made here, and a layer they refuse
    keeps the grouped-matmul path.
    """
    device = mesh.devices.flat[0]
    # JAX's chip-record read (`pltpu.get_tpu_info`, which `supported_on` and
    # the VMEM fit make) takes the chip from the abstract mesh in context and,
    # with none, from JAX's own default device, whatever mesh the caller
    # holds. Under this mesh's abstract mesh it reads the chip the mesh's
    # devices name, which is what the kernel's shard bodies read: in serving,
    # torch_tpu's compile-only devices, named after the chip its runtime
    # reports.
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        # JAX raises when the record cannot be read (a device kind it does
        # not know); the kernel's checks cannot run then, and neither could
        # the kernel, so the layer is refused rather than the load failing.
        try:
            supported = supported_on(device)
        except (ValueError, RuntimeError) as error:
            return f"the TPU chip record could not be read at weight load: {error}"
        if not supported:
            return (
                f"the kernel is built and tested on TPU generations "
                f"{SUPPORTED_GENERATIONS} only, and the mesh's devices are "
                f"{device.device_kind}"
            )
        # The FFN program's build check: rows of whole LANES-lane blocks and
        # experts at least one block wide.
        if hidden < LANES or hidden % LANES or inter < LANES:
            return (
                f"hidden={hidden}, inter={inter}: the kernel's FFN takes rows "
                f"of whole {LANES}-lane blocks and an intermediate width of at "
                f"least {LANES}"
            )
        config = served_config(
            hidden=hidden,
            inter=inter,
            experts_per_shard=local_experts,
            top_k=topk,
            log=False,
        )
        try:
            transport.check_width(mesh.shape[EP_AXIS_NAME])
            expert_buffers_that_fit(
                local_experts,
                TILE_ROWS,
                hidden,
                inter,
                config=config,
                weight_format=WEIGHT_FORMAT,
                activation_block=config.activation_block,
                result_rows=config.result_rows,
                token_block=config.token_rows_block,
            )
        except ValueError as error:
            # Each raises ValueError only to refuse: a mesh width the
            # transport cannot take, or not even two whole-expert weight
            # slots in VMEM.
            return str(error)
    return None


_TP_SIZE: int | None = None


def tensor_parallel_size() -> int:
    """This deployment's tensor-parallel width as recorded at weight loading
    (`prebuild_fused_moe_ep`), or the config's answer before that."""
    return _TP_SIZE if _TP_SIZE is not None else _tensor_parallel_size()


def _tensor_parallel_size() -> int:
    """This deployment's tensor-parallel width, or 1 if it cannot be read.

    Read off the config, not off `get_tp_group()`: the group coordinator is a
    mutable singleton that a draft model's weight load rewrites to width 1.
    """
    parallel_config = _current_parallel_config()
    if parallel_config is None:
        return 1
    return int(parallel_config.tensor_parallel_size)


def _current_parallel_config() -> Any:
    """The parallel config of the vLLM config in context, or None outside one.

    Weight load reads the layout here rather than off the model-parallel
    groups (`sequence_parallel.parallel_layout(None)`), for the reason
    `_tensor_parallel_size` gives.
    """
    from vllm.config import get_current_vllm_config

    try:
        return get_current_vllm_config().parallel_config
    except AssertionError:
        # vLLM raises this when no config is set: outside a
        # set_current_vllm_config() context, as in the warm-up traces.
        return None
