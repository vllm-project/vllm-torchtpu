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
"""The few-token MoE kernel's entries for the FP8 MoE method.

Where a model's rule set a row cap for the layer's expert-parallel size
(docs/user_guide/parallelism.md), a layer whose routing is a plain softmax
top-k hands its router scores to one JAX op: at or below the cap it runs
`moe_lowtok` with the router in the kernel, above it top-k in JAX and
`fused_moe_func`. The row-count fork is inside the op, so the torch trace has
no shape guard. The ops are `pallas::moe_lowtok_scores_k{k}[_p{n}]` and, for a
layer a placement table gives copy slots,
`pallas::moe_lowtok_scores_copies_k{k}_r{r}_o{o}`, suffixed `_gmm{s}{t}` under
a grouped matmul schedule other than the default.
"""

from __future__ import annotations

import functools
from collections import Counter
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import torch
from torch_tpu._internal.pallas import jax_op
from vllm.config import get_current_vllm_config_or_none

from vllm_torchtpu import envs
from vllm_torchtpu.additional_config_flags import moe_routing_counts_dir
from vllm_torchtpu.kernels.experimental.moe_lowtok import (
    HOT_SLOTS,
    MOE_LOWTOK_MAX_TOKENS,
    can_use_moe_lowtok,
    hot_onehot,
    hot_tables,
    moe_lowtok,
    pack_tables,
    slot_table,
)
from vllm_torchtpu.kernels.router_topk import router_topk
from vllm_torchtpu.layers.adapter import expert_placement, moe_routing, token_padding
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    GmmFp8MoeSchedule,
    armed_lowtok_max_tokens,
    fused_moe_func,
    gmm_fp8_moe_schedule,
    lowtok_row_cap,
    resolve_onehot_permute_threshold,
    set_lowtok_max_tokens,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.moe_reference_parity import get_moe_reference_parity

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts

logger = init_logger(__name__)
_OPS: dict[Any, torch.library.CustomOpDef] = {}


class _Verdict(NamedTuple):
    method: Any
    layer_name: str
    entry: str | None  # "scores", "ids", or None when the kernel cannot serve it
    reason: str | None


_LAYERS: list[_Verdict] = []


def _jax_dtype(dtype: torch.dtype) -> jnp.dtype:
    return jnp.dtype(str(dtype).removeprefix("torch."))


def _struct(t: torch.Tensor | None) -> jax.ShapeDtypeStruct | None:
    return None if t is None else jax.ShapeDtypeStruct(t.shape, _jax_dtype(t.dtype))


def armed_max_tokens() -> int:
    """The row cap the kernel is armed with in this process, 0 if it is not."""
    return armed_lowtok_max_tokens()


class OpStatics(NamedTuple):
    """What a scores op's body runs by, read when the op is built and bound
    into it: the armed row cap, the grouped fallback's router
    (TPU_MOE_ROUTER_TOPK), its SparseCore, padded-token, one-hot and top-k
    weight dtype options (fused_moe_func's; the dtype from
    additional_config["tpu_moe_topk_weights_float32"]) and its grouped matmul
    schedule."""

    max_tokens: int
    router: str
    use_sparse_core: bool
    skip_padded_tokens: bool
    onehot_moe_permute_threshold: int
    topk_weights_float32: bool
    gmm_rhs_stream: bool
    gmm_tuned_fp8_moe: bool


def op_statics() -> OpStatics:
    """This process's OpStatics, read now."""
    gmm = gmm_fp8_moe_schedule()
    return OpStatics(
        max_tokens=armed_lowtok_max_tokens(),
        router=envs.TPU_MOE_ROUTER_TOPK,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        skip_padded_tokens=envs.TPU_MOE_SKIP_PADDED_TOKENS,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        topk_weights_float32=get_moe_reference_parity(
            get_current_vllm_config_or_none()
        ).topk_weights_float32,
        gmm_rhs_stream=gmm.rhs_stream,
        gmm_tuned_fp8_moe=gmm.tuned_fp8_moe,
    )


def _copy_placement(layer: RoutedExperts) -> expert_placement.Placement | None:
    """The copy-enabled placement table that places `layer` with copy slots,
    or None."""
    layer = cast("TpuRoutedExperts", layer)
    placement = expert_placement.current()
    if placement is None or placement.copies_per_rank == 0:
        return None
    layer_idx = expert_placement.layer_index(layer.layer_name)
    if layer_idx is None or placement.ranks(layer_idx) is None:
        return None
    if (
        int(layer.w13_weight.shape[0]) != placement.slots_per_rank
        or int(layer.global_num_experts) != placement.experts
        or int(layer.moe_config.ep_size) != placement.shards
    ):
        return None
    # The kernel serves a copied expert only through its hot table, and
    # hot_tables refuses more copied experts than the table's HOT_SLOTS.
    if placement.copies_per_rank * placement.shards > HOT_SLOTS:
        return None
    return placement


def _install_copy_tables(
    layer: RoutedExperts, placement: expert_placement.Placement
) -> None:
    """Attach per-layer holder tables as buffers on `layer`."""
    layer = cast("TpuRoutedExperts", layer)
    layer_idx = expert_placement.layer_index(layer.layer_name)
    assert layer_idx is not None
    rank = int(layer.moe_config.ep_rank)
    owned = placement.per_rank
    n_global = int(layer.global_num_experts)
    gid, prim, copy = placement.holder_tables(layer_idx, rank)
    order = placement.hot_order(layer_idx)
    hot, hprim, hcopy = (np.asarray(t) for t in hot_tables(prim, copy, order))
    dev = (
        torch.device("cpu")
        if layer.w13_weight.device.type == "meta"
        else layer.w13_weight.device
    )
    layer._lowtok_has_copies = True
    layer.register_buffer(
        "_lowtok_prim",
        torch.tensor(prim, dtype=torch.int32, device=dev),
        persistent=False,
    )
    layer.register_buffer(
        "_lowtok_copy",
        torch.tensor(copy, dtype=torch.int32, device=dev),
        persistent=False,
    )
    layer.register_buffer(
        "_lowtok_hot1h",
        torch.tensor(
            np.asarray(hot_onehot(hot, n_global)).astype(np.float32),
            dtype=torch.bfloat16,
            device=dev,
        ),
        persistent=False,
    )
    layer.register_buffer(
        "_lowtok_tables",
        torch.tensor(
            pack_tables(
                rank * owned,
                gid,
                hot,
                hprim,
                hcopy,
                np.asarray(slot_table(gid, len(gid), n_global)),
            ),
            dtype=torch.int32,
            device=dev,
        ),
        persistent=False,
    )


def _unsupported_reason(layer: RoutedExperts, activation: str) -> str | None:
    """Why the kernel cannot serve this layer at all, or None."""
    layer = cast("TpuRoutedExperts", layer)
    if not layer.moe_config.moe_parallel_config.use_ep:
        return "it needs expert parallelism"
    w13, w2 = layer.w13_weight, layer.w2_weight
    s13, s2 = layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
    in_dtype = layer.moe_config.in_dtype
    hidden = jax.ShapeDtypeStruct(
        (MOE_LOWTOK_MAX_TOKENS, layer.hidden_size), _jax_dtype(in_dtype)
    )
    if not can_use_moe_lowtok(
        hidden,
        _struct(w13),
        _struct(w2),
        _struct(s13),
        _struct(s2),
        _struct(getattr(layer, "w13_bias", None)),
        _struct(getattr(layer, "w2_bias", None)),
        activation=activation,
        rhs_quant_dtype=None,
    ):
        return (
            f"activation={activation}, w13={tuple(w13.shape)} {w13.dtype}, "
            f"w13_scale={tuple(s13.shape)}, hidden={layer.hidden_size} "
            f"{in_dtype} is outside its envelope (silu, bf16 activations, "
            "FP8 weights with per-channel scales, no bias, at most 128 local "
            "experts, hidden width a multiple of 128, gate|up width a multiple "
            "of 512, a chip with an FP8 x FP8 matmul)"
        )
    return None


def _routing_unsupported_reason(layer: RoutedExperts) -> str | None:
    """Why the in-kernel router would not reproduce this layer's routing, or
    would hide it from what records the routes."""
    layer = cast("TpuRoutedExperts", layer)
    reason = moe_routing.plain_softmax_topk_unsupported(
        layer, renormalize=layer.renormalize
    )
    if reason is not None:
        return reason
    # Either option makes the FP8 method claim the DP/PCP exchange
    # (supports_internal_mk), so vLLM skips its all-gather and the router
    # input stays rank-local; only the grouped path's pipelined_fused_moe_gmm
    # gathers it, and the scores entry would serve this rank's rows alone.
    if enable_pipelined_collective_and_compute():
        return "MoE chunk pipelining keeps the router input rank-local"
    if envs.TPU_MOE_FP8_ALL_GATHER:
        return "TPU_MOE_FP8_ALL_GATHER keeps the router input rank-local"
    if (
        int(layer.w13_weight.shape[0]) * int(layer.moe_config.ep_size)
        != int(layer.global_num_experts)
        and _copy_placement(layer) is None
    ):
        return "the layer holds extra copy slots"
    # Routed-experts capture and routing counts record the experts
    # `moe_routing.route` picks. The scores entry never calls it: its op
    # picks them itself at every row count (the kernel's router up to the
    # cap, top-k in JAX above it). With either on, the layer keeps route()
    # and the routed-ids entry. Each setting is read as its reader reads it:
    # `aux_output_config.enabled` directly, so a config without the field
    # fails here, and the counts directory through moe_routing_counts_dir.
    # With no current config, picks_experts_in_route refuses a layer that
    # holds a scores op once capture or counts asks.
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is not None and vllm_config.aux_output_config.enabled:
        return "routed-experts capture records the experts route() picks"
    if moe_routing_counts_dir(vllm_config):
        return "MoE routing counts record the experts route() picks"
    return None


def _moe_scores_fn(
    x: jax.Array,
    scores: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    w13_scale: jax.Array,
    w2_scale: jax.Array,
    experts_start: jax.Array,
    tables: jax.Array | None = None,
    prim: jax.Array | None = None,
    copy: jax.Array | None = None,
    hot1h: jax.Array | None = None,
    *,
    topk: int,
    ranks: int = 8,
    owned: int = 64,
    has_copies: bool = False,
    num_primary_experts: int | None = None,
    max_tokens: int,
    router: str,
    use_sparse_core: bool,
    skip_padded_tokens: bool,
    onehot_moe_permute_threshold: int,
    topk_weights_float32: bool,
    gmm_rhs_stream: bool,
    gmm_tuned_fp8_moe: bool,
) -> jax.Array:
    """The scores op's body; the keywords from ``max_tokens`` on are an
    OpStatics. Above the row cap the grouped fallback bounds the layer's local
    slots at ``owned`` for the copy-aware op, else at ``num_primary_experts``
    (``expert_placement.primary_experts``). The kernel's routing weights take
    the top-k weight dtype fused_moe_func gives its own: float32 with
    ``topk_weights_float32``, else the activations' dtype."""
    if x.shape[0] <= max_tokens:
        topk_weights_dtype = jnp.float32 if topk_weights_float32 else x.dtype
        if has_copies:
            return moe_lowtok(
                x,
                scores,
                w13,
                w13_scale,
                w2,
                w2_scale,
                experts_start,
                tables,
                prim,
                copy,
                hot1h,
                topk=topk,
                ranks=ranks,
                owned=owned,
                has_copies=True,
                from_logits=True,
                topk_weights_dtype=topk_weights_dtype,
            )
        return moe_lowtok(
            x,
            scores,
            w13,
            w13_scale,
            w2,
            w2_scale,
            experts_start,
            topk=topk,
            from_logits=True,
            topk_weights_dtype=topk_weights_dtype,
        )
    logits_f32 = scores.astype(jnp.float32)
    if router == "rowmax":
        topk_logits, topk_ids = router_topk(logits_f32, topk)
    else:
        topk_logits, topk_ids = jax.lax.top_k(logits_f32, topk)
    valid_row = topk_logits[:, :1] > -3.0e38
    topk_weights = jnp.where(valid_row, jax.nn.softmax(topk_logits, axis=-1), 0.0)
    return fused_moe_func(
        x,
        w13,
        w2,
        w13_scale,
        w2_scale,
        None,
        None,
        topk_weights,
        topk_ids,
        experts_start,
        topk=topk,
        activation="silu",
        use_ep=True,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=None,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        num_primary_experts=owned if has_copies else num_primary_experts,
        gmm_rhs_stream=gmm_rhs_stream,
        gmm_tuned_fp8_moe=gmm_tuned_fp8_moe,
    )


def gmm_op_name_suffix(gmm: GmmFp8MoeSchedule) -> str:
    """The op name's part for a grouped matmul schedule other than the
    default: ops built under different schedules are different ops."""
    if gmm == GmmFp8MoeSchedule():
        return ""
    return f"_gmm{int(gmm.rhs_stream)}{int(gmm.tuned_fp8_moe)}"


def _gmm(statics: OpStatics) -> GmmFp8MoeSchedule:
    return GmmFp8MoeSchedule(statics.gmm_rhs_stream, statics.gmm_tuned_fp8_moe)


def free_op_name(name: str) -> str:
    """``name``, or ``name`` with the first suffix ``_1``, ``_2``, ... that no
    torch op has. ``jax_op`` registers a torch custom op under the name, and a
    second registration under a taken name replaces the first op's program;
    an op built under other statics than an earlier op of its name gets the
    suffix."""
    ns, base = name.split("::")
    ops = getattr(torch.ops, ns)
    taken, n = base, 0
    while hasattr(ops, taken):
        n += 1
        taken = f"{base}_{n}"
    return f"{ns}::{taken}"


def _build_op(topk: int, num_primary_experts: int | None) -> torch.library.CustomOpDef:
    # The statics read at load are bound into the op's body, so they are part
    # of the key, as in the fused MoE op's cache.
    statics = op_statics()
    key = (topk, num_primary_experts, statics)
    op = _OPS.get(key)
    if op is not None:
        return op
    body = functools.partial(
        _moe_scores_fn,
        topk=topk,
        num_primary_experts=num_primary_experts,
        **statics._asdict(),
    )

    # Operands follow the grouped path's order so both sides of the row-count
    # fork lift the layer's buffers in the same order.
    def moe(
        x: jax.Array,
        scores: jax.Array,
        w13: jax.Array,
        w2: jax.Array,
        w13_scale: jax.Array,
        w2_scale: jax.Array,
        experts_start: jax.Array,
    ) -> jax.Array:
        return body(x, scores, w13, w2, w13_scale, w2_scale, experts_start)

    name = f"pallas::moe_lowtok_scores_k{topk}"
    if num_primary_experts is not None:
        name += f"_p{num_primary_experts}"
    op = jax_op(free_op_name(name + gmm_op_name_suffix(_gmm(statics))), moe)

    def _fake(x, *_args):
        return torch.empty_like(x)

    op.register_fake(_fake)
    _OPS[key] = op
    return op


def _build_copies_op(topk: int, ranks: int, owned: int) -> torch.library.CustomOpDef:
    statics = op_statics()
    key = (topk, ranks, owned, statics)
    op = _OPS.get(key)
    if op is not None:
        return op
    body = functools.partial(
        _moe_scores_fn,
        topk=topk,
        ranks=ranks,
        owned=owned,
        has_copies=True,
        **statics._asdict(),
    )

    def moe(
        x: jax.Array,
        scores: jax.Array,
        w13: jax.Array,
        w2: jax.Array,
        w13_scale: jax.Array,
        w2_scale: jax.Array,
        experts_start: jax.Array,
        tables: jax.Array,
        prim: jax.Array,
        copy: jax.Array,
        hot1h: jax.Array,
    ) -> jax.Array:
        return body(
            x,
            scores,
            w13,
            w2,
            w13_scale,
            w2_scale,
            experts_start,
            tables,
            prim,
            copy,
            hot1h,
        )

    name = f"pallas::moe_lowtok_scores_copies_k{topk}_r{ranks}_o{owned}"
    op = jax_op(free_op_name(name + gmm_op_name_suffix(_gmm(statics))), moe)

    def _fake(x, *_args):
        return torch.empty_like(x)

    op.register_fake(_fake)
    _OPS[key] = op
    return op


def prebuild(
    method: Any, layer: RoutedExperts, activation: str
) -> torch.library.CustomOpDef | None:
    """Record the layer's entry when the few-token kernel is enabled; the
    scores op if routing moves into the kernel. log_summary() reports once all
    MoE layers, draft included, are loaded.
    """
    # Every layer the FP8 method prebuilds carries the flag (adaptive fused
    # MoE's are not prebuilt here), so its forward reads it directly; only the
    # copy-table install below turns it on.
    cast("TpuRoutedExperts", layer)._lowtok_has_copies = False
    # Under TPU_USE_ROUTING_MOE routing_moe serves every step of the layer
    # before either entry is reached (apply_monolithic), so nothing is armed:
    # no op, no row cap (it enters the compile key), no summary line.
    if envs.TPU_USE_ROUTING_MOE:
        return None
    # A model's rule sets the caps where the kernel was measured; any other
    # model or expert-parallel size (1 without expert parallelism) keeps the
    # default MoE path.
    cap = lowtok_row_cap(int(layer.moe_config.ep_size))
    if not cap:
        return None
    from vllm_torchtpu.layers.adapter import fused_moe_ep_v3

    gap = fused_moe_ep_v3.lowtok_cap_gap(layer, cap)
    if gap is not None:
        # The few-token kernel is on by rule, so thresholds that do not meet
        # fused EP v3's gate keep it off rather than fail the load.
        logger.warning_once(
            "moe_lowtok: not armed. Under MOE_FUSED_EP_KERNEL_IMPL=v3 the "
            "thresholds leave steps between the two kernels (%s); the default "
            "MoE path serves the steps below the fused kernel's gate.",
            gap,
        )
        return None
    armed = armed_lowtok_max_tokens()
    if armed not in (0, cap):
        raise ValueError(
            f"moe_lowtok: MoE layers of one model have row caps {armed} "
            f"and {cap}; one expert-parallel size per process is supported"
        )
    set_lowtok_max_tokens(cap)
    unsupported = _unsupported_reason(layer, activation)
    routing = None
    if not unsupported:
        routing = _routing_unsupported_reason(layer)
    entry = None if unsupported else ("ids" if routing else "scores")
    _LAYERS.append(_Verdict(method, layer.layer_name, entry, unsupported or routing))
    if entry != "scores":
        return None
    placement = _copy_placement(layer)
    if placement is not None:
        _install_copy_tables(layer, placement)
        return _build_copies_op(
            layer.moe_config.experts_per_token,
            int(layer.moe_config.ep_size),
            placement.per_rank,
        )
    return _build_op(
        layer.moe_config.experts_per_token, expert_placement.primary_experts(layer)
    )


def _owner(method: Any, entry: str | None) -> str | None:
    """The fused path that serves the layer's steps instead of ``entry``.

    Fused EP v2 takes every step before either entry is reached. Fused EP v3
    takes only the steps at or above its row gate; the steps below it reach an
    armed entry, so v3 owns only a layer without one. (The FP8 method does not
    call prebuild for a layer adaptive fused MoE serves, and prebuild records
    no layer under routing_moe, which serves every step.)
    """
    from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported
    from vllm_torchtpu.layers.adapter.fused_moe_ep_v3 import (
        fused_moe_ep_supported as fused_moe_ep_v3_supported,
    )

    if fused_moe_ep_supported(method) or (
        entry is None and fused_moe_ep_v3_supported(method)
    ):
        return "the fused EP kernel owns the layer"
    return None


def log_summary() -> None:
    """Log which entry each MoE layer armed; refuse layers nothing else owns.

    Called once after the target and draft models are loaded.
    """
    if not _LAYERS:
        return
    armed: Counter[str] = Counter()
    declined: Counter[str] = Counter()
    unservable = []
    for verdict in _LAYERS:
        owner = _owner(verdict.method, verdict.entry)
        if owner is not None:
            declined[owner] += 1
        elif verdict.entry is None:
            unservable.append(f"{verdict.layer_name}: {verdict.reason}")
        else:
            armed[verdict.entry] += 1
            if verdict.reason is not None:
                declined[f"scores declined, ids armed: {verdict.reason}"] += 1
    total = len(_LAYERS)
    _LAYERS.clear()
    if unservable:
        # The kernel is on by rule, not by request, so a layer it cannot
        # serve keeps the default MoE path.
        logger.warning(
            "moe_lowtok cannot serve these MoE layers, which keep the default "
            "MoE path: %s",
            "; ".join(unservable),
        )
    reasons = "".join(f"; {n} x {reason}" for reason, n in sorted(declined.items()))
    logger.info(
        "moe_lowtok: %d/%d MoE layers armed (scores %d, ids %d)%s | rows<=%d",
        armed.total(),
        total,
        armed["scores"],
        armed["ids"],
        reasons,
        armed_lowtok_max_tokens(),
    )


def apply(
    op: torch.library.CustomOpDef,
    layer: RoutedExperts,
    x: torch.Tensor,
    router_logits: torch.Tensor,
) -> torch.Tensor:
    logits = router_logits
    if envs.TPU_MOE_SKIP_PADDED_TOKENS:
        is_padding = token_padding.padding_mask_for(logits.shape[0])
        if is_padding is not None:
            logits = torch.where(
                is_padding[:, None],
                torch.full_like(logits, float("-inf")),
                logits,
            )
    if layer._lowtok_has_copies:
        return op(
            x,
            logits,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale_inv,
            layer.w2_weight_scale_inv,
            layer._experts_start,
            layer._lowtok_tables,
            layer._lowtok_prim,
            layer._lowtok_copy,
            layer._lowtok_hot1h,
        )
    return op(
        x,
        logits,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        layer._experts_start,
    )
