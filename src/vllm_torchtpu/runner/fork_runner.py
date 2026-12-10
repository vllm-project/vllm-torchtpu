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
"""Dedicated compiled fork-prefill runner sharing loaded backbone weights.

Executes zero-decode shared-prefix ``ForkStepPlan`` steps through an isolated
``torch.compile(..., backend="tpu", fullgraph=True, dynamic=False)`` callable
that invokes each loaded decoder layer's upstream ``forward`` inside a
``ForkAttentionMetadata`` forward context (zero weight duplication in HBM and
zero per-model attention/decoder forward duplication).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch import nn
from vllm.forward_context import set_forward_context

from vllm_torchtpu import additional_config_flags, envs
from vllm_torchtpu.core.fork_plan import (
    DEFAULT_MAX_FORK_BRANCHES,
    DEFAULT_MAX_FORK_PREFIXES,
    ForkGroup,
    ForkSchedulerOutput,
    ForkStepPlan,
    resolve_fork_bucket_ladder,
)
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl
from vllm_torchtpu.layers.adapter.custom_ops.fork_attention_op import (
    get_fork_attention_op,
)
from vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op import (
    VllmGatedDeltaNetAttention,
)
from vllm_torchtpu.layers.adapter.custom_ops.gdn_fork_op import get_fork_gdn_op
from vllm_torchtpu.layers.adapter.fork_metadata import ForkAttentionMetadata
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.utils import (
    dp_engines_in_lockstep,
    synchronize_tensors,
    uses_mxfp4_moe,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Per-layer, per-bucket compiled XLA executable & metadata reserve (bytes).
_EXEC_BYTES_PER_LAYER_PER_BUCKET = 1536 * 1024  # 1.5 MiB


@dataclass(frozen=True)
class _FullAttnBinding:
    layer_name: str
    num_heads: int
    num_kv_heads: int
    head_dim: int
    scaling: float
    tpu_op: Callable[..., torch.Tensor] | None


@dataclass(frozen=True)
class _GdnBinding:
    layer_name: str
    n_kq: int
    n_v: int
    d_k: int
    d_v: int
    kernel_size: int
    has_conv_bias: bool
    tpu_op: Callable[..., torch.Tensor] | None


_MODEL_TYPE_TO_ARCHITECTURE: dict[str, str] = {
    "qwen3_5": "Qwen3_5ForConditionalGeneration",
    "qwen3_moe": "Qwen3MoeForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "llama": "LlamaForCausalLM",
}
SUPPORTED_FORK_ARCHITECTURES: frozenset[str] = frozenset(
    _MODEL_TYPE_TO_ARCHITECTURE.values()
)
SUPPORTED_FORK_MODEL_TYPES: frozenset[str] = frozenset(_MODEL_TYPE_TO_ARCHITECTURE)


def _resolve_supported_architecture(
    vllm_config: VllmConfig,
) -> tuple[str | None, str]:
    """Return ``(matched_arch, reason)`` from the single allowlist table."""
    model_config = vllm_config.model_config
    hf_config = model_config.hf_config if model_config is not None else None
    if hf_config is None:
        return None, "model_config.hf_config is required to validate architecture"

    archs = (
        tuple(hf_config.architectures or ())
        if hasattr(hf_config, "architectures")
        else ()
    )
    if archs:
        for arch in archs:
            if arch in SUPPORTED_FORK_ARCHITECTURES:
                return arch, "ok"
        return (
            None,
            f"architecture {archs!r} is not in SUPPORTED_FORK_ARCHITECTURES",
        )

    text_cfg = getattr(hf_config, "text_config", None)
    model_types = [
        mt
        for cfg in (hf_config, text_cfg)
        if cfg is not None and (mt := getattr(cfg, "model_type", None))
    ]
    for mt in model_types:
        matched = _MODEL_TYPE_TO_ARCHITECTURE.get(str(mt).lower())
        if matched is not None:
            return matched, "ok"

    return (
        None,
        f"model_type {model_types or type(hf_config).__name__!r} is not "
        "in SUPPORTED_FORK_MODEL_TYPES",
    )


def _unwrap_backbone(model: nn.Module, arch: str) -> nn.Module | None:
    """Unwrap an allowlisted model to its text decoder backbone explicitly."""
    if arch == "Qwen3_5ForConditionalGeneration":
        if not hasattr(model, "language_model"):
            return None
        lm = cast(Any, model).language_model
        if not hasattr(lm, "model"):
            return None
        backbone = lm.model
    else:
        if not hasattr(model, "model"):
            return None
        backbone = cast(Any, model).model
    if (
        hasattr(backbone, "embed_tokens")
        and hasattr(backbone, "layers")
        and hasattr(backbone, "norm")
    ):
        return cast(nn.Module, backbone)
    return None


def _resolve_gdn_local_heads(gdn: Any) -> tuple[int, int]:
    """Read local TP GDN head counts directly from ``VllmGatedDeltaNetAttention``."""
    geom = gdn.tp_head_geometry
    return int(geom.local_num_kq_heads), int(geom.local_num_v_heads)


def _inspect_decoder_layers(
    active_layers: Sequence[nn.Module],
) -> tuple[bool, str, list[Any], list[Any]]:
    """Inspect active decoder layers for supported Pallas attention & GDN adapters.

    Returns ``(ok, reason, full_attn_modules, gdn_modules)`` without assuming
    any specific upstream decoder-layer subclass.
    """
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.model_executor.layers.mamba.abstract import MambaBase

    full_attn_modules: list[Any] = []
    gdn_modules: list[Any] = []
    seen_layer_names: set[str] = set()

    for idx, layer in enumerate(active_layers):
        layer_any: Any = layer
        if (
            hasattr(layer, "use_attn_reduce_scatter_for_moe")
            and layer_any.use_attn_reduce_scatter_for_moe is True
        ):
            return (
                False,
                f"layer {idx}.use_attn_reduce_scatter_for_moe is not supported",
                [],
                [],
            )
        if (
            hasattr(layer, "uses_sharded_residual")
            and layer_any.uses_sharded_residual is True
        ):
            return (
                False,
                f"layer {idx}.uses_sharded_residual is not supported",
                [],
                [],
            )
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and (
            (hasattr(mlp, "is_sequence_parallel") and mlp.is_sequence_parallel is True)
            or (
                hasattr(mlp, "experts")
                and hasattr(mlp.experts, "moe_config")
                and mlp.experts.moe_config.is_sequence_parallel is True
            )
        ):
            return (
                False,
                f"layer {idx}.mlp sequence-parallel MoE is not supported",
                [],
                [],
            )

        layer_bound_count = 0
        for mod in layer.modules():
            if (
                hasattr(mod, "dual_chunk_attention_config")
                and mod.dual_chunk_attention_config is not None
            ):
                return (
                    False,
                    f"layer {idx} dual_chunk_attention is not supported",
                    [],
                    [],
                )

            if isinstance(mod, VllmGatedDeltaNetAttention):
                name = str(mod.prefix)
                if not name or name in seen_layer_names:
                    return (
                        False,
                        f"layer {idx}.linear_attn invalid or duplicate prefix {name!r}",
                        [],
                        [],
                    )
                seen_layer_names.add(name)
                gdn_modules.append(mod)
                layer_bound_count += 1
                continue

            if isinstance(mod, MambaBase):
                return (
                    False,
                    f"layer {idx} unsupported linear-attention class "
                    f"{type(mod).__name__}",
                    [],
                    [],
                )

            if isinstance(mod, AttentionLayerBase):
                vllm_attn: Any = mod
                impl: Any = vllm_attn.impl
                if not isinstance(impl, PallasAttentionBackendImpl):
                    return (
                        False,
                        f"layer {idx} unsupported attention backend "
                        f"{type(impl).__name__}",
                        [],
                        [],
                    )
                if not vllm_attn.use_direct_call:
                    return (
                        False,
                        f"layer {idx} attention use_direct_call=False is not supported",
                        [],
                        [],
                    )
                if vllm_attn.kv_sharing_target_layer_name is not None:
                    return (
                        False,
                        f"layer {idx} KV sharing is not supported",
                        [],
                        [],
                    )
                if vllm_attn.sliding_window is not None or (
                    impl.sliding_window is not None
                ):
                    return (
                        False,
                        f"layer {idx} sliding_window is not supported",
                        [],
                        [],
                    )
                if impl.logits_soft_cap is not None:
                    return (
                        False,
                        f"layer {idx} logits_soft_cap is not supported",
                        [],
                        [],
                    )
                if impl.sinks is not None:
                    return (
                        False,
                        f"layer {idx} attention sinks are not supported",
                        [],
                        [],
                    )
                if impl.kv_sharing_target_layer_name is not None:
                    return (
                        False,
                        f"layer {idx} KV sharing is not supported",
                        [],
                        [],
                    )
                if impl.use_causal_mask is False:
                    return (
                        False,
                        f"layer {idx} non-causal attention is not supported",
                        [],
                        [],
                    )
                name = str(vllm_attn.layer_name)
                if not name or name in seen_layer_names:
                    return (
                        False,
                        f"layer {idx} invalid or duplicate attention layer_name "
                        f"{name!r}",
                        [],
                        [],
                    )
                seen_layer_names.add(name)
                full_attn_modules.append(vllm_attn)
                layer_bound_count += 1

        if layer_bound_count == 0:
            return (
                False,
                f"layer {idx} has no supported Pallas attention or GDN module",
                [],
                [],
            )

    return True, "ok", full_attn_modules, gdn_modules


def validate_fork_prefill_config(vllm_config: VllmConfig) -> None:
    """Fail fast on server configs or architectures incompatible with fork prefill."""
    parallel_config = vllm_config.parallel_config
    if parallel_config.nnodes > 1:
        raise NotImplementedError(
            "tpu_fork_prefill only supports single-host TPU slices "
            f"(nnodes={parallel_config.nnodes})."
        )
    if parallel_config.pipeline_parallel_size > 1:
        raise NotImplementedError(
            "tpu_fork_prefill does not support pipeline parallelism "
            f"(pipeline_parallel_size={parallel_config.pipeline_parallel_size})."
        )
    if (
        parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
    ):
        raise NotImplementedError(
            "tpu_fork_prefill does not support context parallelism "
            f"(pcp={parallel_config.prefill_context_parallel_size}, "
            f"dcp={parallel_config.decode_context_parallel_size})."
        )
    if dp_engines_in_lockstep(parallel_config):
        raise NotImplementedError("tpu_fork_prefill does not support EP/DP lockstep.")
    if parallel_config.use_sequence_parallel_moe:
        raise NotImplementedError(
            "tpu_fork_prefill does not support sequence-parallel MoE."
        )
    if (
        vllm_config.aux_output_config is not None
        and vllm_config.aux_output_config.enabled
    ):
        raise NotImplementedError(
            "tpu_fork_prefill does not support aux_output_config / "
            "routed experts capture."
        )
    if vllm_config.lora_config is not None:
        raise NotImplementedError("tpu_fork_prefill does not support LoRA adapters.")
    if vllm_config.speculative_config is not None:
        raise NotImplementedError(
            "tpu_fork_prefill does not support speculative decoding."
        )
    if vllm_config.kv_transfer_config is not None:
        raise NotImplementedError(
            "tpu_fork_prefill does not support KV transfer connectors."
        )
    cache_config = vllm_config.cache_config
    if cache_config is not None:
        if cache_config.kv_offloading_size is not None:
            raise NotImplementedError(
                "tpu_fork_prefill does not support KV offloading "
                f"(kv_offloading_size={cache_config.kv_offloading_size})."
            )
        if str(cache_config.cache_dtype).lower().startswith("fp8"):
            raise NotImplementedError(
                "tpu_fork_prefill does not support FP8 KV cache "
                f"(cache_dtype={cache_config.cache_dtype!r}); fork steps "
                "attend over unquantized BF16 K/V."
            )
    if vllm_config.model_config is not None:
        if vllm_config.model_config.runner_type == "pooling":
            raise NotImplementedError(
                "tpu_fork_prefill does not support pooling models."
            )
        hf_config = vllm_config.model_config.hf_config
        for cfg in (hf_config, getattr(hf_config, "text_config", None)):
            if (
                cfg is not None
                and getattr(cfg, "dual_chunk_attention_config", None) is not None
            ):
                raise NotImplementedError(
                    "tpu_fork_prefill does not support dual_chunk_attention_config."
                )
    scheduler_config = vllm_config.scheduler_config
    if scheduler_config is not None:
        if scheduler_config.async_scheduling is False:
            raise NotImplementedError(
                "tpu_fork_prefill requires async_scheduling=True."
            )
        if scheduler_config.policy != "fcfs":
            raise NotImplementedError(
                "tpu_fork_prefill requires FCFS scheduling policy "
                f"(got policy={scheduler_config.policy!r})."
            )
    if additional_config_flags.additional_config_bool(
        vllm_config, additional_config_flags.DENSE_SEQUENCE_PARALLEL_KEY
    ):
        raise NotImplementedError(
            "tpu_fork_prefill cannot be combined with tpu_dense_sequence_parallel."
        )
    for flag_name, active in (
        ("TPU_ATTN_MOE_OVERLAP", envs.TPU_ATTN_MOE_OVERLAP),
        ("TPU_MOE_SEQUENCE_PARALLEL", envs.TPU_MOE_SEQUENCE_PARALLEL),
        ("TPU_MOE_SKIP_PADDED_TOKENS", envs.TPU_MOE_SKIP_PADDED_TOKENS),
    ):
        if active:
            raise NotImplementedError(
                f"tpu_fork_prefill is incompatible with {flag_name}=1."
            )
    arch, arch_reason = _resolve_supported_architecture(vllm_config)
    if arch is None:
        raise NotImplementedError(f"tpu_fork_prefill: {arch_reason}")
    # Fail fast before spawning workers if token budget / compile_sizes cannot
    # produce at least one 512-aligned fork bucket.
    resolve_fork_bucket_ladder(vllm_config)


def check_model_compatibility(
    model: nn.Module, vllm_config: VllmConfig
) -> tuple[bool, str]:
    """Return ``(is_supported, reason)`` for fork-prefill execution."""
    try:
        validate_fork_prefill_config(vllm_config)
    except (NotImplementedError, ValueError) as exc:
        return False, str(exc)

    if uses_mxfp4_moe(model):
        return False, "MXFP4 MoE requires token-padding state unsupported by fork"

    arch, arch_reason = _resolve_supported_architecture(vllm_config)
    if arch is None:
        return False, arch_reason

    backbone = _unwrap_backbone(model, arch)
    if backbone is None:
        return False, f"model {type(model).__name__} lacks expected backbone path"

    layers = cast(Sequence[nn.Module], backbone.layers)
    if not layers:
        return False, "backbone has no decoder layers"
    start_layer = int(cast(Any, backbone).start_layer)
    end_layer = int(cast(Any, backbone).end_layer)
    active_layers = list(layers[start_layer:end_layer])
    if not active_layers:
        return False, "backbone has empty active layer slice"

    ok, reason, _, _ = _inspect_decoder_layers(active_layers)
    return ok, reason


def stage_fork_plan(
    plan: ForkStepPlan,
    req_ids_order: Sequence[str],
    *,
    bucket_len: int,
    uses_mrope: bool,
    p_max: int = DEFAULT_MAX_FORK_PREFIXES,
    b_max: int = DEFAULT_MAX_FORK_BRANCHES,
    r_max: int | None = None,
    buffers: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Pack a ``ForkStepPlan`` into fixed-shape static-bucket NumPy arrays.

    The returned ``reads`` array (shape ``[r_max]``) is ordered identically to
    ``req_ids_order`` (``input_batch.req_ids[:num_reqs]``), so gathered hidden
    states and computed logits align 1-to-1 with ``TPUModelRunner.sample_tokens``.
    When ``uses_mrope=True``, ``positions`` is staged with shape ``(3, bucket_len)``
    carrying identical 1D text positions across all three M-RoPE axes.
    """
    num_reqs = len(req_ids_order)
    effective_r_max = num_reqs if r_max is None else int(r_max)
    if num_reqs > effective_r_max:
        raise ValueError(
            f"Fork step has {num_reqs} requests exceeding r_max={effective_r_max}"
        )
    if len(plan.groups) > p_max:
        raise ValueError(
            f"Fork step has {len(plan.groups)} prefix groups exceeding p_max={p_max}"
        )

    if buffers is not None:
        ids = buffers["input_ids"]
        pos_1d = buffers["_pos_1d"]
        ranges = buffers["ranges"]
        prefix_cu = buffers["prefix_cu"]
        branch_cu = buffers["branch_cu"]
        branch_parent_idx = buffers["branch_parent_idx"]
        reads = buffers["reads"]
        n_prefixes_arr = buffers["n_prefixes"]
        n_branches_arr = buffers["n_branches"]
        ids.fill(0)
        pos_1d.fill(0)
        ranges.fill(0)
        prefix_cu.fill(0)
        branch_cu.fill(0)
        branch_parent_idx.fill(0)
        reads.fill(0)
    else:
        ids = np.zeros(bucket_len, dtype=np.int32)
        pos_1d = np.zeros(bucket_len, dtype=np.int32)
        ranges = np.zeros((4, bucket_len), dtype=np.int32)
        prefix_cu = np.zeros(p_max + 1, dtype=np.int32)
        branch_cu = np.zeros(b_max + 1, dtype=np.int32)
        branch_parent_idx = np.zeros(b_max, dtype=np.int32)
        reads = np.zeros(effective_r_max, dtype=np.int32)
        n_prefixes_arr = np.zeros(1, dtype=np.int32)
        n_branches_arr = np.zeros(1, dtype=np.int32)

    # 1. Lay out all prefix segments contiguously starting at 0.
    at = 0
    prefix_starts: list[int] = []
    n_pre = len(plan.groups)
    for j, group in enumerate(plan.groups):
        pre = group.prefix_token_ids
        n = len(pre)
        if at + n > bucket_len:
            raise ValueError(
                f"Fork prefix tokens ({at + n}) exceed bucket_len={bucket_len}"
            )
        seg = slice(at, at + n)
        ar = np.arange(n, dtype=np.int32)
        ids[seg] = pre
        pos_1d[seg] = ar
        ranges[0, seg] = at
        ranges[1, seg] = at + ar + 1
        ranges[2:, seg] = 0
        prefix_cu[j] = at
        prefix_starts.append(at)
        at += n
    prefix_cu[n_pre:] = at

    # 2. Lay out all non-empty branch segments contiguously after prefixes.
    req_id_to_read_pos: dict[str, int] = {}
    b = 0
    for j, group in enumerate(plan.groups):
        n = len(group.prefix_token_ids)
        p0 = prefix_starts[j]
        if (
            len(group.branch_req_ids) == 1
            and len(group.branch_suffix_token_ids[0]) == 0
        ):
            req_id_to_read_pos[group.branch_req_ids[0]] = p0 + max(n - 1, 0)
            continue

        for req_id, sfx in zip(group.branch_req_ids, group.branch_suffix_token_ids):
            m = len(sfx)
            if m == 0:
                req_id_to_read_pos[req_id] = p0 + max(n - 1, 0)
                continue
            if b >= b_max:
                raise ValueError(f"Fork step branch count exceeds b_max={b_max}")
            if at + m > bucket_len:
                raise ValueError(
                    f"Fork packed tokens ({at + m}) exceed bucket_len={bucket_len}"
                )
            seg = slice(at, at + m)
            ar = np.arange(m, dtype=np.int32)
            ids[seg] = sfx
            pos_1d[seg] = ar + n
            ranges[0, seg] = p0
            ranges[1, seg] = p0 + n
            ranges[2, seg] = at
            ranges[3, seg] = at + ar + 1
            branch_cu[b] = at
            branch_parent_idx[b] = j
            req_id_to_read_pos[req_id] = at + m - 1
            at += m
            b += 1
    branch_cu[b:] = at

    # 3. Padding tokens keep empty [0, 0) ranges (already zeroed) so all-padding
    # Q-blocks elide K/V DMAs and padded keys are never attended to (zero NaN
    # leakage; fork attention outputs finite zeros for empty-range queries).

    # 4. Map read positions in exact input_batch.req_ids[:num_reqs] order.
    for idx, req_id in enumerate(req_ids_order):
        if req_id not in req_id_to_read_pos:
            raise KeyError(
                f"Request {req_id!r} present in input_batch but missing from "
                "ForkStepPlan"
            )
        reads[idx] = req_id_to_read_pos[req_id]

    n_prefixes_arr[0] = n_pre
    n_branches_arr[0] = b
    if uses_mrope:
        if buffers is not None:
            positions = buffers["positions"]
            positions[0] = pos_1d
            positions[1] = pos_1d
            positions[2] = pos_1d
        else:
            positions = np.broadcast_to(pos_1d[None, :], (3, bucket_len)).copy()
    else:
        positions = pos_1d

    return {
        "input_ids": ids,
        "positions": positions,
        "ranges": ranges,
        "prefix_cu": prefix_cu,
        "n_prefixes": n_prefixes_arr,
        "branch_cu": branch_cu,
        "branch_parent_idx": branch_parent_idx,
        "n_branches": n_branches_arr,
        "reads": reads,
    }


class ForkPrefillRunner:
    """Dedicated compiled zero-decode fork-prefill runner for ``TPUModelRunner``."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        max_num_reqs: int,
        uses_mrope: bool,
        enforce_eager: bool = False,
        bucket_ladder: tuple[int, ...] | None = None,
        p_max: int = DEFAULT_MAX_FORK_PREFIXES,
        b_max: int = DEFAULT_MAX_FORK_BRANCHES,
        mesh: Any = None,
    ) -> None:
        self.vllm_config = vllm_config
        self.device = device
        self.mesh = mesh
        self.r_max = max(1, int(max_num_reqs))
        self.uses_mrope = bool(uses_mrope)
        self.enforce_eager = bool(enforce_eager)
        self.bucket_ladder: tuple[int, ...] = (
            bucket_ladder or resolve_fork_bucket_ladder(vllm_config)
        )
        # Bound GDN scratch slots by max_num_reqs so small-batch servers do not
        # allocate unused prefix state slots on every GDN layer.
        self.p_max = min(int(p_max), self.r_max)
        self.b_max = min(int(b_max), self.r_max)

        self.supported: bool = False
        self.unsupported_reason: str = "model not bound"
        self._embed_tokens: nn.Module | None = None
        self._layers: list[nn.Module] = []
        self._norm: nn.Module | None = None
        self._full_attn_bindings: list[_FullAttnBinding] = []
        self._gdn_bindings: list[_GdnBinding] = []
        self._per_layer_meta: dict[str, ForkAttentionMetadata] = {}
        self._compiled_backbone: Callable[..., torch.Tensor] | None = None
        self._row_index_buffers: dict[int, torch.Tensor] = {}
        self._staging_buffers: dict[int, dict[str, np.ndarray]] = {}
        self._compiled_buckets: set[int] = set()

    def _model_elem_bytes(self) -> int:
        mc = self.vllm_config.model_config
        dtype = mc.dtype if mc is not None else None
        if dtype is not None and isinstance(dtype, torch.dtype):
            return int(dtype.itemsize)
        return 2

    def hbm_reserve_bytes(self) -> int:
        """Estimate HBM needed for fork-prefill peak scratch and executables.

        Derived from model layer count, hidden dimension, TP degree, bound GDN
        ``(p_max + 1)`` state-pool dimensions, and the active bucket ladder.
        Always includes peak single-step scratch (even under ``--enforce-eager``)
        because ``profile_run`` runs the generative graph and skips fork scratch.
        """
        mc = self.vllm_config.model_config
        pc = self.vllm_config.parallel_config
        tp_size = max(1, int(pc.tensor_parallel_size)) if pc is not None else 1
        hidden_size = int(mc.get_hidden_size()) if mc is not None else 0
        elem_bytes = self._model_elem_bytes()
        if self._layers:
            num_layers = len(self._layers)
        elif mc is not None and pc is not None:
            num_layers = int(mc.get_num_layers(pc))
        else:
            num_layers = 0

        max_bucket = max(self.bucket_ladder)
        # Peak single-step activation scratch (replicated hidden/residual +
        # TP-sharded QKV/output buffers at the largest fork bucket).
        sharded_hidden = max(1, hidden_size // tp_size) if hidden_size else 0
        peak_step_scratch = (
            (4 * hidden_size + 4 * sharded_hidden) * max_bucket * elem_bytes
        )

        # Peak GDN two-pass scratch: Pass 2 reads directly from the (p_max + 1)
        # FP32 prefix conv/recurrent state pool (double-buffered factor 2 for
        # XLA overlap).
        gdn_scratch = 0
        if self._gdn_bindings:
            max_layer_gdn_state = max(
                (
                    (2 * b.n_kq * b.d_k + b.n_v * b.d_v) * max(b.kernel_size - 1, 1) * 4
                    + b.n_v * b.d_k * b.d_v * 4
                )
                for b in self._gdn_bindings
            )
            gdn_scratch = 2 * (self.p_max + 1) * max_layer_gdn_state

        compiled_exec_bytes = (
            0
            if self.enforce_eager
            else len(self.bucket_ladder) * num_layers * _EXEC_BYTES_PER_LAYER_PER_BUCKET
        )
        return peak_step_scratch + gdn_scratch + compiled_exec_bytes

    def bind_model(
        self,
        model: nn.Module,
        *,
        device: torch.device | None = None,
        uses_mrope: bool | None = None,
    ) -> None:
        """Bind loaded model submodules in place (zero weight duplication)."""
        if device is not None:
            self.device = device
        if uses_mrope is not None:
            self.uses_mrope = bool(uses_mrope)
        ok, reason = check_model_compatibility(model, self.vllm_config)
        self.supported = ok
        self.unsupported_reason = reason
        if not ok:
            raise NotImplementedError(
                f"tpu_fork_prefill is not supported for this model: {reason}"
            )

        arch, _ = _resolve_supported_architecture(self.vllm_config)
        assert arch is not None
        backbone = _unwrap_backbone(model, arch)
        assert backbone is not None
        self._embed_tokens = cast(nn.Module, backbone.embed_tokens)
        self._norm = cast(nn.Module, backbone.norm)

        layers = cast(Sequence[nn.Module], backbone.layers)
        start_layer = int(cast(Any, backbone).start_layer)
        end_layer = int(cast(Any, backbone).end_layer)
        active_layers = list(layers[start_layer:end_layer])
        ok_layers, reason_layers, full_attn_modules, gdn_modules = (
            _inspect_decoder_layers(active_layers)
        )
        assert ok_layers, reason_layers

        is_tpu = self.device.type == "tpu"
        elem_bytes = self._model_elem_bytes()
        max_bucket = max(self.bucket_ladder)

        full_bindings: list[_FullAttnBinding] = []
        for vllm_attn in full_attn_modules:
            impl: PallasAttentionBackendImpl = vllm_attn.impl
            num_heads = int(impl.num_heads)
            num_kv_heads = int(impl.num_kv_heads)
            head_dim = int(impl.head_size)
            scaling = float(impl.scale)
            if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
                raise ValueError(
                    f"num_heads ({num_heads}) must be divisible by "
                    f"num_kv_heads ({num_kv_heads})"
                )
            tpu_op: Callable[..., torch.Tensor] | None = (
                get_fork_attention_op(
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    scaling,
                    elem_bytes=elem_bytes,
                    seq_len=max_bucket,
                )
                if is_tpu
                else None
            )
            full_bindings.append(
                _FullAttnBinding(
                    layer_name=str(vllm_attn.layer_name),
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    scaling=scaling,
                    tpu_op=tpu_op,
                )
            )

        gdn_bindings: list[_GdnBinding] = []
        for gdn in gdn_modules:
            n_kq, n_v = _resolve_gdn_local_heads(gdn)
            d_k = int(gdn.head_k_dim)
            d_v = int(gdn.head_v_dim)
            kernel_size = int(gdn.conv1d.weight.shape[-1])
            has_conv_bias = gdn.conv1d.bias is not None
            gdn_tpu_op = (
                get_fork_gdn_op(
                    n_kq,
                    n_v,
                    d_k,
                    d_v,
                    kernel_size,
                )
                if is_tpu
                else None
            )
            gdn_bindings.append(
                _GdnBinding(
                    layer_name=str(gdn.prefix),
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    has_conv_bias=has_conv_bias,
                    tpu_op=gdn_tpu_op,
                )
            )

        self._layers = active_layers
        self._full_attn_bindings = full_bindings
        self._gdn_bindings = gdn_bindings
        placeholder = torch.empty((4, 0), dtype=torch.int32)
        self._per_layer_meta = {
            attn_b.layer_name: ForkAttentionMetadata(
                ranges=placeholder, attn_tpu_op=attn_b.tpu_op
            )
            for attn_b in full_bindings
        }
        for gdn_b in gdn_bindings:
            self._per_layer_meta[gdn_b.layer_name] = ForkAttentionMetadata(
                ranges=placeholder, gdn_tpu_op=gdn_b.tpu_op
            )
        if is_tpu and not self.enforce_eager:
            self._compiled_backbone = torch.compile(
                self._fork_forward_backbone,
                backend="tpu",
                fullgraph=True,
                dynamic=False,
            )
        else:
            self._compiled_backbone = self._fork_forward_backbone

        logger.info(
            "ForkPrefillRunner bound %d layers (%d full-attn, %d GDN; "
            "ladder=%s, r_max=%d, uses_mrope=%s)",
            len(self._layers),
            len(self._full_attn_bindings),
            len(self._gdn_bindings),
            self.bucket_ladder,
            self.r_max,
            self.uses_mrope,
        )

    def _fork_forward_backbone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        reads: torch.Tensor,
    ) -> torch.Tensor:
        """Model-agnostic backbone forward returning ``[r_max, H]``.

        Invokes each bound decoder layer's upstream ``forward`` inside a
        ``ForkAttentionMetadata`` forward context so ``PallasAttentionBackendImpl``
        and ``VllmGatedDeltaNetAttention`` dispatch directly to the ephemeral
        fork ops while staying isolated from ``VLLM_COMPILE``'s generative graph.
        """
        assert self._embed_tokens is not None
        assert self._norm is not None

        hidden_states = self._embed_tokens(input_ids)
        residual: torch.Tensor | None = None
        for layer in self._layers:
            # Keyword arguments match all allowlisted decoder layers despite
            # differing positional parameter orders (Qwen3_5DecoderLayer takes
            # (hidden_states, residual, positions), whereas Llama/Qwen2/Qwen3
            # take (positions, hidden_states, residual)).
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )

        if residual is not None:
            hidden_states, _ = self._norm(hidden_states, residual)
        else:
            hidden_states = self._norm(hidden_states)

        return torch.index_select(hidden_states, 0, reads)

    def _select_bucket(self, total_packed_tokens: int) -> int:
        for bucket in self.bucket_ladder:
            if bucket >= total_packed_tokens:
                return bucket
        raise ValueError(
            f"Fork step packed tokens ({total_packed_tokens}) exceed maximum "
            f"fork bucket {self.bucket_ladder[-1]} (ladder={self.bucket_ladder})"
        )

    def _row_indices_for(self, padded_num_reqs: int) -> torch.Tensor:
        buf = self._row_index_buffers.get(padded_num_reqs)
        if buf is None:
            buf = torch.arange(padded_num_reqs, dtype=torch.int32, device=self.device)
            self._row_index_buffers[padded_num_reqs] = buf
        return buf

    def _get_staging_buffers(self, bucket_len: int) -> dict[str, np.ndarray]:
        bufs = self._staging_buffers.get(bucket_len)
        if bufs is None:
            bufs = {
                "input_ids": np.zeros(bucket_len, dtype=np.int32),
                "_pos_1d": np.zeros(bucket_len, dtype=np.int32),
                "ranges": np.zeros((4, bucket_len), dtype=np.int32),
                "prefix_cu": np.zeros(self.p_max + 1, dtype=np.int32),
                "n_prefixes": np.zeros(1, dtype=np.int32),
                "branch_cu": np.zeros(self.b_max + 1, dtype=np.int32),
                "branch_parent_idx": np.zeros(self.b_max, dtype=np.int32),
                "n_branches": np.zeros(1, dtype=np.int32),
                "reads": np.zeros(self.r_max, dtype=np.int32),
            }
            if self.uses_mrope:
                bufs["positions"] = np.zeros((3, bucket_len), dtype=np.int32)
            self._staging_buffers[bucket_len] = bufs
        return bufs

    def _update_step_metadata(
        self, staged: dict[str, np.ndarray]
    ) -> dict[str, ForkAttentionMetadata]:
        """Update persistent per-layer ``ForkAttentionMetadata`` in place."""
        dev = self.device
        ranges_dev = torch.from_numpy(staged["ranges"]).to(dev)

        meta = self._per_layer_meta
        for attn_b in self._full_attn_bindings:
            meta[attn_b.layer_name].ranges = ranges_dev

        if self._gdn_bindings:
            prefix_cu_dev = torch.from_numpy(staged["prefix_cu"]).to(dev)
            n_prefixes_dev = torch.from_numpy(staged["n_prefixes"]).to(dev)
            branch_cu_dev = torch.from_numpy(staged["branch_cu"]).to(dev)
            branch_parent_idx_dev = torch.from_numpy(staged["branch_parent_idx"]).to(
                dev
            )
            n_branches_dev = torch.from_numpy(staged["n_branches"]).to(dev)
            for gdn_b in self._gdn_bindings:
                entry = meta[gdn_b.layer_name]
                entry.ranges = ranges_dev
                entry.prefix_cu = prefix_cu_dev
                entry.n_prefixes = n_prefixes_dev
                entry.branch_cu = branch_cu_dev
                entry.branch_parent_idx = branch_parent_idx_dev
                entry.n_branches = n_branches_dev
        return meta

    @torch.no_grad()
    def _run_compiled_backbone(
        self,
        staged: dict[str, np.ndarray],
        bucket_len: int,
    ) -> torch.Tensor:
        """Execute ``_compiled_backbone`` inside vLLM & TPU model-wrapper contexts."""
        assert self._compiled_backbone is not None
        dev = self.device
        input_ids_dev = torch.from_numpy(staged["input_ids"]).to(dev)
        positions_dev = torch.from_numpy(staged["positions"]).to(dev)
        reads_dev = torch.from_numpy(staged["reads"]).to(dev)
        per_layer_meta = self._update_step_metadata(staged)

        with ExitStack() as stack:
            stack.enter_context(
                set_forward_context(
                    per_layer_meta, self.vllm_config, num_tokens=bucket_len
                )
            )
            if self.mesh is not None:
                stack.enter_context(
                    set_vllm_model_wrapper_context(
                        mesh=self.mesh,
                        vllm_config=self.vllm_config,
                        kv_cache_bundle=None,
                    )
                )
            return self._compiled_backbone(input_ids_dev, positions_dev, reads_dev)

    @torch.no_grad()
    def precompile(
        self,
        num_reqs_paddings: Sequence[int],
        *,
        hidden_states_dtype: torch.dtype | None = None,
        select_sample_hidden_states: Callable[
            [torch.Tensor, torch.Tensor], torch.Tensor
        ]
        | None = None,
    ) -> None:
        """AOT-compile the fork backbone across all configured token buckets."""
        if not self.supported or self._compiled_backbone is None:
            return
        if self.enforce_eager:
            return

        logger.info(
            "Precompiling ForkPrefillRunner across buckets %s...",
            self.bucket_ladder,
        )
        mc = self.vllm_config.model_config
        cfg_max_len = mc.max_model_len if mc is not None else None
        for bucket in self.bucket_ladder:
            if bucket in self._compiled_buckets:
                continue
            t0 = time.perf_counter()
            max_pos_len = (
                min(bucket, int(cfg_max_len))
                if cfg_max_len is not None and cfg_max_len > 0
                else bucket
            )
            if self.r_max >= 2 and bucket >= 4 and max_pos_len >= 3:
                # Warmup with 1 shared prefix + 2 branches so both GDN passes and
                # partial/full attention tiles trace cleanly, while keeping every
                # staged position < max_model_len (required under
                # TPU_ROPE_CACHE_TRUNCATE=1).
                p_len = max(2, min(bucket // 2, max_pos_len - 1))
                b_len = max(1, min(32, (bucket - p_len) // 2, max_pos_len - p_len))
                req_ids = ["_fork_warmup_0", "_fork_warmup_1"]
                dummy_plan = ForkStepPlan(
                    groups=[
                        ForkGroup(
                            prefix_token_ids=[1] * p_len,
                            branch_req_ids=req_ids,
                            branch_suffix_token_ids=[[2] * b_len, [3] * b_len],
                        )
                    ],
                    total_packed_tokens=p_len + 2 * b_len,
                    num_reqs=2,
                )
            else:
                p_len = max(1, min(max_pos_len, max(1, bucket // 2)))
                req_ids = ["_fork_warmup_0"]
                dummy_plan = ForkStepPlan(
                    groups=[
                        ForkGroup(
                            prefix_token_ids=[1] * p_len,
                            branch_req_ids=req_ids,
                            branch_suffix_token_ids=[[]],
                        )
                    ],
                    total_packed_tokens=p_len,
                    num_reqs=1,
                )
            staged = stage_fork_plan(
                dummy_plan,
                req_ids,
                bucket_len=bucket,
                uses_mrope=self.uses_mrope,
                p_max=self.p_max,
                b_max=self.b_max,
                r_max=self.r_max,
                buffers=self._get_staging_buffers(bucket),
            )
            out = self._run_compiled_backbone(staged, bucket)
            synchronize_tensors(out)
            self._compiled_buckets.add(bucket)
            logger.info(
                "  -- fork bucket T=%d compiled in %.1fs",
                bucket,
                time.perf_counter() - t0,
            )

        # Warm TPUModelRunner.select_sample_hidden_states for every padded
        # request count so fork steps reuse the runner's existing compiled op.
        if select_sample_hidden_states is not None:
            hsize = self.vllm_config.model_config.get_hidden_size()
            raw_dtype = (
                hidden_states_dtype
                if hidden_states_dtype is not None
                else self.vllm_config.model_config.dtype
            )
            assert isinstance(raw_dtype, torch.dtype), (
                f"Expected resolved torch.dtype for hidden states, got {raw_dtype!r}"
            )
            dummy_selected = torch.zeros(
                (self.r_max, hsize),
                dtype=raw_dtype,
                device=self.device,
            )
            for padded_reqs in num_reqs_paddings:
                if padded_reqs >= self.r_max:
                    continue
                sliced = select_sample_hidden_states(
                    dummy_selected, self._row_indices_for(int(padded_reqs))
                )
                synchronize_tensors(sliced)

    @torch.no_grad()
    def execute(
        self,
        runner: Any,
        scheduler_output: ForkSchedulerOutput,
    ) -> None:
        """Execute one fork-prefill step and populate ``runner.execute_model_state``."""
        if not self.supported or self._compiled_backbone is None:
            raise RuntimeError(
                f"ForkPrefillRunner cannot execute fork step: {self.unsupported_reason}"
            )
        # Deferred import breaks circular dependency: tpu_runner imports
        # ForkPrefillRunner.
        from vllm_torchtpu.runner.tpu_runner import (
            ExecuteModelState,
            _get_padded_num_reqs_with_upper_limit,
        )

        fork_plan = scheduler_output.fork_plan
        assert fork_plan is not None
        num_reqs = int(runner.input_batch.num_reqs)
        req_ids = [cast(str, rid) for rid in runner.input_batch.req_ids[:num_reqs]]
        bucket_len = self._select_bucket(fork_plan.total_packed_tokens)
        staged = stage_fork_plan(
            fork_plan,
            req_ids,
            bucket_len=bucket_len,
            uses_mrope=self.uses_mrope,
            p_max=self.p_max,
            b_max=self.b_max,
            r_max=self.r_max,
            buffers=self._get_staging_buffers(bucket_len),
        )
        selected_hidden = self._run_compiled_backbone(staged, bucket_len)

        padded_num_reqs = _get_padded_num_reqs_with_upper_limit(
            num_reqs, runner.max_num_reqs
        )
        if padded_num_reqs == self.r_max:
            last_hidden_padded = selected_hidden
        else:
            last_hidden_padded = runner.select_sample_hidden_states(
                selected_hidden, self._row_indices_for(padded_num_reqs)
            )

        logits = runner.compute_logits_from_hidden_states(last_hidden_padded)
        runner.execute_model_state = ExecuteModelState(
            scheduler_output=scheduler_output,
            logits_list=[logits],
            pooler_output_list=[],
            num_reqs_list=[num_reqs],
            spec_decode_metadata_list=[None],
            mamba_state_indices_list=[None],
            mamba_boundary_plans=[None],
            top_tokens=False,
            distributed_sampling_modes=[None],
            kv_save_nan_check=None,
            prompt_logprobs_chunks=[],
        )
