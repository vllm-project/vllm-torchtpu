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
"""Model-agnostic ``weight_mapping`` manifest generator via layer reflection.

Walks ``model.named_parameters(remove_duplicate=False)`` and dispatches each
parameter by its exact owning vLLM/TorchTPU module class (plus 1D head-sharded
``A_log``/``dt_bias`` leaf names), resolving HF source keys via
``hf_to_vllm_mapper`` and ``packed_modules_mapping``. Fails closed with
``NotImplementedError`` on unsupported layers, quantization, PP/PCP/DCP > 1,
EPLB, LoRA, speculative decoding, DP vocab parallel, custom expert placement,
active vision/MTP, or unclaimed parameters. No top-level JAX imports (``utils``
is imported lazily in ``_resolve_parallel`` only when ``parallel_config`` is
supplied).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.weight_sync.weight_conversion import (
    SCHEMA_VERSION,
    TMP_KEY_PREFIX,
    OpSpec,
    validate_manifest,
)

# Mirrored from layers/adapter/linear_common.py and dp_vocab_parallel.py to avoid
# importing torch_tpu / JAX on CPU-only hosts.
WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"
DP_VOCAB_ATTR = "_tpu_dp_vocab"

ALLOWED_SYNC_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})
_ALLOWED_QUANT_METHODS = frozenset(
    {
        "UnquantizedLinearMethod",
        "VllmUnquantizedLinearMethod",
        "UnquantizedEmbeddingMethod",
        "UnquantizedFusedMoEMethod",
        "VllmUnquantizedFusedMoEMethod",
    }
)
_UNQUANTIZED_NAMES = frozenset({"", "none", "unquantized", "tpu-unquantized"})

# Routed experts that the FP8 MoE method requantized on load
# (MOE_REQUANTIZE_WEIGHT_DTYPE): native fp4 (`float4_e2m1fn_x2`, two values per
# element along the last axis, so the logical [E, K, N] weight has torch shape
# [E, K, N // 2]) or FP8, K-major, with fp32 [E, K // block, 1, N] scales. They
# sync as stored: identity rules keyed by the vLLM name, sharded over EP only.
# Raiden reads only `target_keys` and `sharding`; HF -> serving conversion
# (`from_hf` / `apply_converted_weights`) is not implemented for them.
FP4_PACKED_DTYPE = torch.float4_e2m1fn_x2
QUANTIZED_EXPERT_DTYPES = frozenset({FP4_PACKED_DTYPE, torch.uint8, torch.float8_e4m3fn})
SYNCABLE_DTYPES = ALLOWED_SYNC_DTYPES | QUANTIZED_EXPERT_DTYPES
_QUANTIZED_EXPERT_METHODS = frozenset(
    {"VllmFp8MoEMethodTPU", "VllmDeepseekV4Mxfp4MoEMethod"}
)
_QUANTIZED_LINEAR_METHODS = frozenset({"VllmFp8LinearMethodTPU"})
_QUANTIZED_EXPERT_WEIGHTS = ("w13_weight", "w2_weight")
_QUANTIZED_EXPERT_SCALES = (
    "w13_weight_scale_inv",
    "w2_weight_scale_inv",
    "w13_weight_scale",
    "w2_weight_scale",
)
_SUPPORTED_QUANT_NAMES = frozenset({"fp8", "deepseek_v4_fp8"})
_SKIPPED_NON_TRAINABLE_LEAVES = frozenset({"tid2eid", "e_score_correction_bias"})
_MHC_NON_QUANT_LEAVES = frozenset({"hc_head_scale", "hc_attn_scale", "hc_ffn_scale"})
_DSV4_REPLICATED_CLASSES = frozenset(
    {
        "DeepseekV4GroupedWoA",
        "DeepseekV4CompressorKVScoreLinear",
        "VllmDeepseekV4MLAAttention",
        "VllmDeepseekCompressor",
        "VllmDeepseekV4Indexer",
        "DeepseekV4DecoderLayer",
        "DeepseekV4Model",
    }
)

# Exact-class whitelists (by class name so CPU tests work without torch_tpu).
_VOCAB_CLASSES = frozenset({"VocabParallelEmbedding", "ParallelLMHead"})
_ROW_LINEAR_CLASSES = frozenset({"RowParallelLinear", "TpuRowParallelLinear"})
_REPLICATED_LINEAR_CLASSES = frozenset(
    {"ReplicatedLinear", "GateLinear", "TpuGateLinear", "Linear"}
)
_COL_LINEAR_CLASSES = frozenset({"ColumnParallelLinear"})
_MERGED_COL_CLASSES = frozenset({"MergedColumnParallelLinear"})
_QKV_CLASSES = frozenset({"QKVParallelLinear"})
_GDN_INTERLEAVED_CLASSES = frozenset({"GdnInterleavedColumnParallelLinear"})
_GDN_SEG_CLASSES = frozenset({"GdnColumnParallelLinear"})
_ROUTED_EXPERTS_CLASSES = frozenset({"RoutedExperts"})
_NORM_CLASSES = frozenset(
    {
        "RMSNorm",
        "GemmaRMSNorm",
        "RMSNormGated",
        "LayerNorm",
    }
)
_HEAD_SHARDED_1D_LEAVES = frozenset({"A_log", "dt_bias"})
_DEFAULT_PACKED: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
}


def _exact_div(total: int, divisor: int, context: str) -> int:
    if divisor < 1 or total % divisor != 0:
        raise ValueError(f"{context}: {total} is not evenly divisible by {divisor}")
    return total // divisor


def _check_leaf(name: str, leaf: str, allowed: tuple[str, ...]) -> None:
    if leaf not in allowed:
        raise NotImplementedError(
            f"Unsupported parameter {name!r} (expected one of {allowed})."
        )


def _rule(
    source_keys: list[str],
    target_keys: list[str],
    ops: list[OpSpec],
    sharding: list[str | None] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "source_keys": source_keys,
        "target_keys": target_keys,
        "ops": ops,
    }
    if sharding is not None:
        out["sharding"] = sharding
    return out


# ---------------------------------------------------------------------------
# TP-interleaved fused column helpers (sequential rule chaining via __tmp__:*
# intermediate keys so per-segment repeat/reshape runs before TP concat)
# ---------------------------------------------------------------------------


def _tp_interleave_ops(
    num_segments: int, tp_size: int, local_seg_width: int, tail: list[int]
) -> list[OpSpec]:
    """Reorder concatenated equal-width segments into per-TP-rank blocks.

    Axis trace:
      [num_segments * tp * local_w, *tail]
      -> reshape   [num_segments, tp, local_w, *tail]
      -> transpose [tp, num_segments, local_w, *tail]
      -> reshape   [tp * num_segments * local_w, *tail]
    """
    total = num_segments * tp_size * local_seg_width
    tail_axes = list(range(3, 3 + len(tail)))
    return [
        {
            "reshape": {
                "src_shape": [total, *tail],
                "dst_shape": [num_segments, tp_size, local_seg_width, *tail],
            }
        },
        {"transpose": {"axes": [1, 0, 2, *tail_axes]}},
        {
            "reshape": {
                "src_shape": [tp_size, num_segments, local_seg_width, *tail],
                "dst_shape": [total, *tail],
            }
        },
    ]


def _fused_col_rules(
    name: str,
    src_keys: list[str],
    seg_sizes: list[int],
    reps: list[int],
    tp_size: int,
    tail: list[int],
    *,
    flipped: bool,
) -> list[dict[str, Any]]:
    """Build fused column-parallel rules via ``__tmp__:*`` sequential chaining.

    Each input segment is optionally replicated and reshaped to ``[tp, local_w, ...]``
    under a temporary ``__tmp__:*`` key before a final rule concatenates all segments
    along the per-rank width axis so TP sharding stays contiguous.
    """
    is_matrix = len(tail) == 1
    if tp_size == 1:
        ops: list[OpSpec] = (
            [{"concat": {"axis": 0, "sizes": seg_sizes}}] if len(src_keys) > 1 else []
        )
        if flipped:
            ops.append({"transpose": {"axes": [1, 0]}})
        return [_rule(src_keys, [name], ops, [None] * (1 + len(tail)))]

    sharding: list[str | None] = (
        ([None, "tp"] if flipped else ["tp", None])
        if is_matrix
        else ["tp", *([None] * len(tail))]
    )
    # Fast path for equal-width, non-replicated segments (e.g. gate_up_proj):
    # concat on axis 0, then interleave [seg, tp, local_w] -> [tp, seg, local_w].
    if len(set(seg_sizes)) == 1 and all(r == 1 for r in reps) and len(src_keys) > 1:
        local_w = _exact_div(seg_sizes[0], tp_size, f"{name} segment width")
        ops = [
            {"concat": {"axis": 0, "sizes": seg_sizes}},
            *_tp_interleave_ops(len(seg_sizes), tp_size, local_w, tail),
        ]
        if flipped:
            ops.append({"transpose": {"axes": [1, 0]}})
        return [_rule(src_keys, [name], ops, sharding)]

    # Heterogeneous / replicated segments (e.g. GQA qkv_proj, GDN in_proj_qkvz):
    # emit one __tmp__:* rule per segment shaped [tp, local_w_i, *tail], then
    # concat along axis 1 so each TP rank owns a contiguous slice of all segs.
    rules: list[dict[str, Any]] = []
    tmp_keys: list[str] = []
    local_widths: list[int] = []
    for idx, (src_k, size, rep) in enumerate(
        zip(src_keys, seg_sizes, reps, strict=True)
    ):
        tmp_k = f"{TMP_KEY_PREFIX}{name}:seg{idx}"
        seg_ops: list[OpSpec] = []
        if rep > 1:
            # Replicated (e.g. GQA K/V when tp > num_kv_heads):
            # [size, *tail] -> [num_groups, local_w, *tail] -> [tp, local_w, *tail]
            num_groups = _exact_div(tp_size, rep, f"{name} seg[{idx}] tp/rep")
            local_w = _exact_div(size, num_groups, f"{name} seg[{idx}] width")
            seg_ops.extend(
                [
                    {
                        "reshape": {
                            "src_shape": [size, *tail],
                            "dst_shape": [num_groups, local_w, *tail],
                        }
                    },
                    {"repeat": {"axis": 0, "times": rep}},
                ]
            )
        else:
            # Unreplicated: [size, *tail] -> [tp, local_w, *tail]
            local_w = _exact_div(size, tp_size, f"{name} seg[{idx}] width")
            seg_ops.append(
                {
                    "reshape": {
                        "src_shape": [size, *tail],
                        "dst_shape": [tp_size, local_w, *tail],
                    }
                }
            )
        rules.append(_rule([src_k], [tmp_k], seg_ops))
        tmp_keys.append(tmp_k)
        local_widths.append(local_w)

    # Merge per-rank segments:
    # [tp, local_w_i, *tail] -> concat(axis=1) [tp, sum(local_w), *tail]
    # -> [tp * sum(local_w), *tail] -> optional PWAL transpose [in, out].
    total_local = sum(local_widths)
    merge_ops: list[OpSpec] = [
        {"concat": {"axis": 1, "sizes": local_widths}},
        {
            "reshape": {
                "src_shape": [tp_size, total_local, *tail],
                "dst_shape": [tp_size * total_local, *tail],
            }
        },
    ]
    if flipped:
        merge_ops.append({"transpose": {"axes": [1, 0]}})
    rules.append(_rule(tmp_keys, [name], merge_ops, sharding))
    return rules


# ---------------------------------------------------------------------------
# Fail-closed support checks, parallelism, and HF key mapping
# ---------------------------------------------------------------------------


def _is_quantized_experts(mod: torch.nn.Module) -> bool:
    return (
        type(mod).__name__ in _ROUTED_EXPERTS_CLASSES
        and type(getattr(mod, "quant_method", None)).__name__
        in _QUANTIZED_EXPERT_METHODS
    )


def has_quantized_experts(model: torch.nn.Module) -> bool:
    """Whether `model` holds routed experts requantized on load (fp4 / FP8)."""
    return any(_is_quantized_experts(m) for m in model.modules())


def staged_fp4_expert_bytes(model: torch.nn.Module) -> int:
    """Bytes of the FP4 routed-expert weights the Raiden weight sync stages
    (one uint8 buffer of the same bytes per weight)."""
    return sum(
        param.numel() * param.element_size()
        for mod in model.modules()
        if _is_quantized_experts(mod)
        for leaf, param in mod.named_parameters(recurse=False)
        if leaf in _QUANTIZED_EXPERT_WEIGHTS and param.dtype == FP4_PACKED_DTYPE
    )


def _is_quantized_linear(mod: torch.nn.Module) -> bool:
    return (
        type(getattr(mod, "quant_method", None)).__name__
        in _QUANTIZED_LINEAR_METHODS
    )


def _quantized_linear_param_names(model: torch.nn.Module) -> set[str]:
    """Names of FP8 dense linear weights and per-channel FP32 scales."""
    names: set[str] = set()
    for mod_name, mod in model.named_modules():
        if not _is_quantized_linear(mod):
            continue
        prefix = f"{mod_name}." if mod_name else ""
        for leaf, param in mod.named_parameters(recurse=False):
            if leaf in _SKIPPED_NON_TRAINABLE_LEAVES:
                continue
            name = prefix + leaf
            if leaf == "weight" and param.dtype == torch.float8_e4m3fn:
                names.add(name)
            elif leaf == "weight_scale" and param.dtype == torch.float32:
                names.add(name)
    return names


def _quantized_expert_param_names(model: torch.nn.Module) -> set[str]:
    """Names of the weights and scales of requantized routed experts."""
    names: set[str] = set()
    for mod_name, mod in model.named_modules():
        if not _is_quantized_experts(mod):
            continue
        prefix = f"{mod_name}." if mod_name else ""
        for leaf, param in mod.named_parameters(recurse=False):
            if leaf in _SKIPPED_NON_TRAINABLE_LEAVES:
                continue
            name = prefix + leaf
            if leaf in _QUANTIZED_EXPERT_WEIGHTS:
                if param.dtype not in QUANTIZED_EXPERT_DTYPES:
                    raise NotImplementedError(
                        f"Unsupported dtype {param.dtype} on quantized expert "
                        f"weight {name!r}; expected fp4 (float4_e2m1fn_x2) or "
                        "float8_e4m3fn."
                    )
            elif leaf in _QUANTIZED_EXPERT_SCALES:
                if param.dtype != torch.float32:
                    raise NotImplementedError(
                        f"Unsupported dtype {param.dtype} on expert scale "
                        f"{name!r}; expected float32."
                    )
            else:
                raise NotImplementedError(
                    f"Unsupported quantized RoutedExperts parameter {name!r}."
                )
            names.add(name)
    return names


def _check_supported(
    model: torch.nn.Module,
    parallel_config: Any,
    model_config: Any,
    vllm_config: Any = None,
) -> None:
    if parallel_config is not None:
        for attr, label in (
            ("pipeline_parallel_size", "PP"),
            ("prefill_context_parallel_size", "PCP"),
            ("decode_context_parallel_size", "DCP"),
        ):
            if int(getattr(parallel_config, attr, 1) or 1) > 1:
                raise NotImplementedError(f"{label} > 1 is not supported.")
        if getattr(parallel_config, "enable_eplb", False):
            raise NotImplementedError("EPLB is not supported.")
        eplb_cfg = getattr(parallel_config, "eplb_config", None)
        if int(getattr(eplb_cfg, "num_redundant_experts", 0) or 0) > 0:
            raise NotImplementedError("EPLB redundant experts are not supported.")

    if envs.TPU_EXPERT_PLACEMENT:
        raise NotImplementedError(
            f"TPU_EXPERT_PLACEMENT={envs.TPU_EXPERT_PLACEMENT!r} is not supported."
        )
    if envs.TPU_MOE_HIERARCHICAL_EP:
        raise NotImplementedError("TPU_MOE_HIERARCHICAL_EP is not supported.")

    if model_config is not None:
        quant = getattr(model_config, "quantization", None)
        if (
            quant is not None
            and str(quant).lower() not in _UNQUANTIZED_NAMES
            and not (
                str(quant).lower() in _SUPPORTED_QUANT_NAMES
                and has_quantized_experts(model)
            )
        ):
            raise NotImplementedError(f"Quantization ({quant!r}) is not supported.")
        hf_cfg = getattr(model_config, "hf_config", None)
        hf_qcfg = (
            getattr(hf_cfg, "quantization_config", None)
            if hf_cfg is not None
            else None
        )
        if hf_qcfg:
            hf_qmethod = (
                hf_qcfg.get("quant_method")
                if isinstance(hf_qcfg, Mapping)
                else getattr(hf_qcfg, "quant_method", None)
            )
            if not (
                str(hf_qmethod or "").lower() in _SUPPORTED_QUANT_NAMES
                and has_quantized_experts(model)
            ):
                raise NotImplementedError("Quantization (hf_config) is not supported.")

    if vllm_config is not None:
        if getattr(vllm_config, "lora_config", None) is not None:
            raise NotImplementedError(
                "LoRA (vllm_config.lora_config) is not supported."
            )
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise NotImplementedError("Speculative decoding is not supported.")
    if getattr(model, "lora_config", None):
        raise NotImplementedError("LoRA (model.lora_config) is not supported.")
    model_qc = getattr(model, "quant_config", None)
    if model_qc is not None:
        qc_fn = getattr(model_qc, "get_name", None)
        qc_name = str(qc_fn()).lower() if callable(qc_fn) else None
        if (
            type(model_qc).__name__ != "VllmUnquantizedConfig"
            and qc_name not in _UNQUANTIZED_NAMES
            and not (
                qc_name in _SUPPORTED_QUANT_NAMES and has_quantized_experts(model)
            )
        ):
            raise NotImplementedError(
                f"Quantization (model.quant_config={type(model_qc).__name__!r}) "
                "is not supported."
            )

    for mod_name, mod in model.named_modules():
        if "lora" in type(mod).__name__.lower():
            raise NotImplementedError(f"LoRA module {mod_name!r} is not supported.")
        qm = getattr(mod, "quant_method", None)
        if (
            qm is not None
            and type(qm).__name__ not in _ALLOWED_QUANT_METHODS
            and not _is_quantized_experts(mod)
            and not _is_quantized_linear(mod)
        ):
            raise NotImplementedError(
                f"Quantized method {type(qm).__name__!r} on {mod_name!r} "
                "is not supported."
            )
        orig_h = getattr(mod, "orig_total_num_heads", None)
        tot_h = getattr(mod, "total_num_heads", None)
        if isinstance(orig_h, int) and isinstance(tot_h, int) and orig_h != tot_h:
            raise NotImplementedError(
                f"GQA query-head zero-padding ({orig_h} -> {tot_h}) on "
                f"{mod_name!r} is not supported."
            )

    quantized_expert_names = _quantized_expert_param_names(model)
    quantized_linear_names = _quantized_linear_param_names(model)
    for name, param in model.named_parameters(remove_duplicate=True):
        if name.startswith(("visual.", "mtp.", "model.visual.", "model.mtp.")):
            raise NotImplementedError(
                f"Active vision/MTP parameter {name!r} is not supported."
            )
        parts = name.split(".")
        if parts[-1] in _SKIPPED_NON_TRAINABLE_LEAVES:
            continue
        if "lora" in name.lower() or "base_layer" in parts:
            raise NotImplementedError(f"LoRA parameter {name!r} is not supported.")
        if name in quantized_expert_names or name in quantized_linear_names:
            continue  # dtype and leaf already checked above
        if param.dtype not in ALLOWED_SYNC_DTYPES:
            raise NotImplementedError(
                f"Unsupported dtype {param.dtype} on {name!r}; "
                "only unquantized bf16/fp16/fp32 are supported."
            )
        leaf_lower = parts[-1].lower()
        if leaf_lower not in _MHC_NON_QUANT_LEAVES and (
            leaf_lower == "scales"
            or leaf_lower.endswith(("_scale", "_scale_inv", "_scales"))
        ):
            raise NotImplementedError(
                f"Quantization scale parameter {name!r} is not supported."
            )
        if leaf_lower in ("qzeros", "qweight", "g_idx"):
            raise NotImplementedError(
                f"Quantization parameter {name!r} is not supported."
            )


def _resolve_parallel(
    model: torch.nn.Module,
    parallel_config: Any,
    tp_size: int | None,
    dp_size: int | None,
    ep_size: int | None,
) -> tuple[int, int, int]:
    tp = (
        int(tp_size)
        if tp_size is not None
        else int(getattr(parallel_config, "tensor_parallel_size", 1) or 1)
    )
    if dp_size is not None:
        dp = int(dp_size)
    elif parallel_config is not None:
        from vllm_torchtpu.utils import get_dp_size

        dp = int(get_dp_size(parallel_config))
    else:
        dp = 1

    if ep_size is not None:
        ep = int(ep_size)
    elif parallel_config is not None and getattr(
        parallel_config, "enable_expert_parallel", False
    ):
        ep = tp * dp
    elif parallel_config is None:
        ep = 1
        for mod in model.modules():
            qm = getattr(mod, "quant_method", None)
            moe_cfg = getattr(mod, "moe_config", None) or getattr(qm, "moe", None)
            if moe_cfg is not None:
                moe_p = getattr(moe_cfg, "moe_parallel_config", None)
                if getattr(moe_p, "use_ep", False):
                    mod_ep = getattr(moe_cfg, "ep_size", None)
                    if isinstance(mod_ep, int) and mod_ep > ep:
                        ep = mod_ep
    else:
        ep = 1

    if tp_size is None and parallel_config is None:
        for mod in model.modules():
            mod_tp = getattr(mod, "tp_size", None)
            if isinstance(mod_tp, int) and mod_tp > tp:
                tp = mod_tp
    return tp, dp, ep


_QKV_SHARD_ORDER = {"q": 0, "k": 1, "v": 2}


def _validate_orig_to_new_stacked(
    stacked: Any,
    packed: Mapping[str, tuple[str, ...]],
) -> None:
    """Allow ``orig_to_new_stacked`` only when it mirrors ``packed_modules_mapping``.

    Standard vLLM models (e.g. ``Qwen2Model``, ``LlamaModel``, ``Gemma2Model``,
    ``Qwen3_5Model``) declare ``orig_to_new_stacked`` for the same fused
    projections already expanded via ``packed_modules_mapping`` /
    ``_DEFAULT_PACKED`` during module reflection. Fail closed on custom
    targets, list fan-out shard IDs, multi-segment rewrites, or mismatched
    shard ordering.
    """
    if not isinstance(stacked, Mapping):
        raise NotImplementedError(
            "hf_to_vllm_mapper.orig_to_new_stacked must be a mapping."
        )
    grouped: dict[str, list[tuple[str, tuple[int, ...], str]]] = {}
    for orig_sub, target in stacked.items():
        if (
            not isinstance(orig_sub, str)
            or not isinstance(target, tuple)
            or len(target) != 2
            or not isinstance(target[0], str)
        ):
            raise NotImplementedError(
                "hf_to_vllm_mapper.orig_to_new_stacked entry "
                f"{orig_sub!r}: {target!r} is not supported."
            )
        new_sub, shard_id = target
        orig_leaf = orig_sub.removeprefix(".")
        new_leaf = new_sub.removeprefix(".")
        if not orig_leaf or not new_leaf or "." in orig_leaf or "." in new_leaf:
            raise NotImplementedError(
                "hf_to_vllm_mapper.orig_to_new_stacked multi-segment entry "
                f"{orig_sub!r} -> {new_sub!r} is not supported."
            )
        if isinstance(shard_id, str) and shard_id in _QKV_SHARD_ORDER:
            kind, slots = "qkv", (_QKV_SHARD_ORDER[shard_id],)
        elif isinstance(shard_id, int) and not isinstance(shard_id, bool):
            kind, slots = "int", (shard_id,)
        elif (
            isinstance(shard_id, tuple)
            and shard_id
            and all(isinstance(s, int) and not isinstance(s, bool) for s in shard_id)
            and shard_id == tuple(range(shard_id[0], shard_id[-1] + 1))
        ):
            kind, slots = "int", shard_id
        else:
            raise NotImplementedError(
                "hf_to_vllm_mapper.orig_to_new_stacked shard_id "
                f"{shard_id!r} for {orig_sub!r} is not supported."
            )
        grouped.setdefault(new_leaf, []).append((kind, slots, orig_leaf))

    for new_leaf, entries in grouped.items():
        expected = packed.get(new_leaf) or _DEFAULT_PACKED.get(new_leaf)
        if expected is None:
            raise NotImplementedError(
                f"hf_to_vllm_mapper.orig_to_new_stacked target {new_leaf!r} "
                "is not covered by packed_modules_mapping."
            )
        kinds = {kind for kind, _, _ in entries}
        all_slots = [idx for _, slots, _ in entries for idx in slots]
        ordered = tuple(
            orig for _, _, orig in sorted(entries, key=lambda item: item[1][0])
        )
        if (
            len(kinds) != 1
            or len(set(all_slots)) != len(all_slots)
            or set(all_slots) != set(range(len(all_slots)))
            or ordered != expected
        ):
            raise NotImplementedError(
                f"hf_to_vllm_mapper.orig_to_new_stacked for {new_leaf!r} "
                f"does not match packed_modules_mapping {expected!r}."
            )


def _make_to_hf_key(
    model: torch.nn.Module,
    packed: Mapping[str, tuple[str, ...]] | None = None,
) -> Callable[[str], str]:
    """Invert vLLM's ``hf_to_vllm_mapper`` prefixes (with VLM fallback)."""
    mapper = getattr(model, "hf_to_vllm_mapper", None)
    if type(model).__name__ != "DeepseekV4ForCausalLM":
        for attr in (
            "orig_to_new_substr",
            "orig_to_new_suffix",
            "orig_to_new_regex",
            "orig_to_new_renaming",
        ):
            if getattr(mapper, attr, None):
                raise NotImplementedError(
                    f"hf_to_vllm_mapper.{attr} is not supported; "
                    "only orig_to_new_prefix can be inverted safely."
                )
    stacked = getattr(mapper, "orig_to_new_stacked", None)
    if stacked:
        _validate_orig_to_new_stacked(
            stacked,
            packed if packed is not None else _collect_packed_mapping(model),
        )
    prefixes = getattr(mapper, "orig_to_new_prefix", None)
    inv_prefixes: list[tuple[str, str]] = (
        [(new, orig) for orig, new in prefixes.items() if new and new != orig]
        if isinstance(prefixes, dict)
        else []
    )
    inv_prefixes.sort(key=lambda pair: len(pair[0]), reverse=True)

    def _to_hf(key: str) -> str:
        key = key.replace(".experts.routed_experts.", ".experts.")
        if key.endswith(".experts.routed_experts"):
            key = key[: -len(".routed_experts")]
        for new_pfx, orig_pfx in inv_prefixes:
            if key.startswith(new_pfx):
                return orig_pfx + key[len(new_pfx) :]
        if key.startswith("language_model.model."):
            return "model.language_model." + key[len("language_model.model.") :]
        if key.startswith("language_model."):
            return key[len("language_model.") :]
        return key

    return _to_hf


def _collect_packed_mapping(model: torch.nn.Module) -> dict[str, tuple[str, ...]]:
    lm = getattr(model, "language_model", None)
    merged: dict[str, Any] = {
        **(getattr(model, "packed_modules_mapping", None) or {}),
        **(getattr(lm, "packed_modules_mapping", None) or {}),
    }
    return {k: tuple(v) for k, v in merged.items() if v}


# ---------------------------------------------------------------------------
# Layer-class rule builders (dispatched by exact owning nn.Module class)
# ---------------------------------------------------------------------------


def _embedding_rule(
    name: str,
    leaf: str,
    param: torch.Tensor,
    mod: torch.nn.Module,
    tp_size: int,
    to_hf: Callable[[str], str],
) -> list[dict[str, Any]]:
    _check_leaf(name, leaf, ("weight", "bias"))
    if bool(getattr(mod, DP_VOCAB_ATTR, False)):
        raise NotImplementedError(
            f"{name!r}: TPU_DP_VOCAB_PARALLEL ({DP_VOCAB_ATTR}) is not supported."
        )
    layer_tp = int(getattr(mod, "tp_size", tp_size))
    tp_ax = "tp" if layer_tp > 1 else None
    org_vocab = getattr(mod, "org_vocab_size", None)
    padded_vocab = getattr(mod, "num_embeddings_padded", None)
    global_vocab = (
        int(padded_vocab)
        if isinstance(padded_vocab, int)
        else int(param.shape[0]) * layer_tp
    )
    pad_right = global_vocab - int(org_vocab) if isinstance(org_vocab, int) else 0
    if pad_right < 0:
        raise ValueError(
            f"{name!r}: global_vocab={global_vocab} < org_vocab_size={org_vocab}."
        )
    ops: list[OpSpec] = (
        [{"pad": {"axis": 0, "sizes": [0, pad_right]}}] if pad_right > 0 else []
    )
    sharding: list[str | None] = [tp_ax, None] if leaf == "weight" else [tp_ax]
    return [_rule([to_hf(name)], [name], ops, sharding)]


def _linear_rule(
    name: str,
    leaf: str,
    mod: torch.nn.Module,
    tp_size: int,
    to_hf: Callable[[str], str],
    *,
    shard_dim: int | None,
) -> list[dict[str, Any]]:
    _check_leaf(name, leaf, ("weight", "bias"))
    layer_tp = int(getattr(mod, "tp_size", tp_size))
    tp_ax = "tp" if layer_tp > 1 else None
    is_w = leaf == "weight"
    flipped = is_w and bool(getattr(mod, WEIGHT_FLIPPED_ATTR, False))
    ops: list[OpSpec] = [{"transpose": {"axes": [1, 0]}}] if flipped else []
    if not is_w:
        sharding: list[str | None] = [tp_ax if shard_dim == 0 else None]
    elif tp_ax is None or shard_dim is None:
        sharding = [None, None]
    else:
        dim = 1 - shard_dim if flipped else shard_dim
        sharding = [tp_ax if i == dim else None for i in range(2)]
    return [_rule([to_hf(name)], [name], ops, sharding)]


def _qkv_or_merged_col_rule(
    name: str,
    leaf: str,
    param: torch.Tensor,
    mod: torch.nn.Module,
    mod_prefix: str,
    tp_size: int,
    to_hf: Callable[[str], str],
    packed: dict[str, tuple[str, ...]],
) -> list[dict[str, Any]]:
    _check_leaf(name, leaf, ("weight", "bias"))
    mod_any: Any = mod
    mod_tp = int(getattr(mod, "tp_size", tp_size))
    parent_pfx, mod_leaf = (
        mod_prefix.rsplit(".", 1) if "." in mod_prefix else ("", mod_prefix)
    )
    cls_name = type(mod).__name__
    if cls_name in _QKV_CLASSES:
        hs = int(mod_any.head_size)
        v_hs_raw = getattr(mod_any, "v_head_size", None)
        if v_hs_raw is not None and int(v_hs_raw) != hs:
            raise NotImplementedError(
                f"{name!r}: QKVParallelLinear with v_head_size={int(v_hs_raw)} != "
                f"head_size={hs} is not supported."
            )
        q_w = int(mod_any.total_num_heads) * hs
        kv_w = int(mod_any.total_num_kv_heads) * hs
        kv_rep = int(
            getattr(
                mod_any,
                "num_kv_head_replicas",
                max(1, mod_tp // int(mod_any.total_num_kv_heads)),
            )
        )
        src_names = packed.get(mod_leaf, _DEFAULT_PACKED["qkv_proj"])
        seg_sizes, reps = [q_w, kv_w, kv_w], [1, kv_rep, kv_rep]
    else:
        src_names = packed.get(mod_leaf) or _DEFAULT_PACKED.get(mod_leaf)
        if not src_names:
            raise NotImplementedError(
                f"{name!r}: MergedColumnParallelLinear {mod_leaf!r} missing from "
                "packed_modules_mapping."
            )
        seg_sizes = [int(x) for x in mod_any.output_sizes]
        reps = [1] * len(seg_sizes)

    flipped = leaf == "weight" and bool(getattr(mod, WEIGHT_FLIPPED_ATTR, False))
    tail = (
        [int(param.shape[0] if flipped else param.shape[1])] if leaf == "weight" else []
    )
    pfx = f"{parent_pfx}." if parent_pfx else ""
    src_keys = [to_hf(f"{pfx}{s}.{leaf}") for s in src_names]
    rules = _fused_col_rules(
        name, src_keys, seg_sizes, reps, mod_tp, tail, flipped=flipped
    )
    actual_local_out = int(param.shape[1] if flipped else param.shape[0])
    expected_global_out = sum(s * r for s, r in zip(seg_sizes, reps, strict=True))
    if actual_local_out * mod_tp != expected_global_out:
        raise ValueError(
            f"{name!r}: parameter output width {actual_local_out} * tp={mod_tp} "
            f"!= sum(seg_sizes * reps)={expected_global_out} "
            f"(seg_sizes={seg_sizes}, reps={reps})."
        )
    return rules


def _gdn_rule(
    name: str,
    leaf: str,
    param: torch.Tensor,
    mod: torch.nn.Module,
    mod_prefix: str,
    tp_size: int,
    to_hf: Callable[[str], str],
    packed: dict[str, tuple[str, ...]],
) -> list[dict[str, Any]]:
    mod_any: Any = mod
    layer_tp = int(getattr(mod, "tp_size", tp_size))
    parent_pfx, mod_leaf = (
        mod_prefix.rsplit(".", 1) if "." in mod_prefix else ("", mod_prefix)
    )
    packed_leaves = packed.get(mod_leaf)

    if type(mod).__name__ in _GDN_INTERLEAVED_CLASSES:
        # Interleaved by head group in HF (e.g. GdnInterleaved in_proj_ba):
        # [num_g * n_segs * seg_w, H] -> [num_g, n_segs, seg_w, H]
        # -> transpose [n_segs, num_g, seg_w, H] -> [n_segs * total_seg, H]
        # -> optional TP interleave [tp, n_segs, local_seg, H] -> optional flip.
        _check_leaf(name, leaf, ("weight",))
        sizes = [int(x) for x in mod_any.group_sizes]
        if len(set(sizes)) != 1 or any(mod_any.replicated_segments):
            raise NotImplementedError(
                f"Heterogeneous/replicated GDN interleaved {mod_prefix!r} "
                "is not supported."
            )
        num_g, n_segs, seg_w = int(mod_any.geometry.num_kq_heads), len(sizes), sizes[0]
        total_seg = num_g * seg_w
        flipped = bool(getattr(mod, WEIGHT_FLIPPED_ATTR, False))
        hidden = int(param.shape[0] if flipped else param.shape[1])
        ops: list[OpSpec] = [
            {
                "reshape": {
                    "src_shape": [num_g * n_segs * seg_w, hidden],
                    "dst_shape": [num_g, n_segs, seg_w, hidden],
                }
            },
            {"transpose": {"axes": [1, 0, 2, 3]}},
            {
                "reshape": {
                    "src_shape": [n_segs, num_g, seg_w, hidden],
                    "dst_shape": [n_segs * total_seg, hidden],
                }
            },
        ]
        if layer_tp > 1:
            local_seg = _exact_div(total_seg, layer_tp, f"{name} total_per_seg")
            ops.extend(_tp_interleave_ops(n_segs, layer_tp, local_seg, [hidden]))
        if flipped:
            ops.append({"transpose": {"axes": [1, 0]}})
        tp_ax = "tp" if layer_tp > 1 else None
        sharding: list[str | None] = [None, tp_ax] if flipped else [tp_ax, None]
        return [_rule([to_hf(name)], [name], ops, sharding)]

    # Segmented GDN projection (GdnColumnParallelLinear: 2D in_proj_qkvz or
    # 3D conv1d). Handles three HF checkpoint packing layouts below:
    #   1. 2 packed HF tensors for 4 logical segments (in_proj_qkv + in_proj_z)
    #   2. 1 HF tensor per logical segment (len(packed_leaves) == len(sizes))
    #   3. Single fused HF tensor (e.g. conv1d), split when tp > 1.
    _check_leaf(name, leaf, ("weight", "bias"))
    sizes = [int(x) for x in mod_any.checkpoint_sizes]
    reps = [int(x) for x in mod_any.replication_factors]
    flipped = param.ndim == 2 and bool(getattr(mod, WEIGHT_FLIPPED_ATTR, False))
    if param.ndim == 1:
        tail: list[int] = []
    elif param.ndim == 2:
        tail = [int(param.shape[0] if flipped else param.shape[1])]
    elif param.ndim == 3:
        tail = [int(param.shape[1]), int(param.shape[2])]
    else:
        raise NotImplementedError(
            f"Unsupported GDN parameter rank {param.ndim} on {name!r}."
        )
    pfx = f"{parent_pfx}." if parent_pfx else ""
    if layer_tp == 1:
        if packed_leaves and len(packed_leaves) == 2 and len(sizes) == 4:
            # e.g. in_proj_qkvz from (in_proj_qkv, in_proj_z)
            src_keys = [to_hf(f"{pfx}{s}.{leaf}") for s in packed_leaves]
            seg_s = [sum(sizes[:3]), sizes[3]]
        elif packed_leaves and len(packed_leaves) == len(sizes):
            # Already split into one HF tensor per segment
            src_keys = [to_hf(f"{pfx}{s}.{leaf}") for s in packed_leaves]
            seg_s = sizes
        elif not packed_leaves:
            # Single fused HF tensor (e.g. conv1d)
            src_keys, seg_s = [to_hf(name)], [sum(sizes)]
        else:
            raise NotImplementedError(
                f"Unsupported packed_modules_mapping {packed_leaves!r} for "
                f"GDN parameter {name!r} with {len(sizes)} segments."
            )
        return _fused_col_rules(
            name, src_keys, seg_s, [1] * len(src_keys), 1, tail, flipped=flipped
        )

    rules: list[dict[str, Any]] = []
    if packed_leaves and len(packed_leaves) == 2 and len(sizes) == 4:
        # e.g. in_proj_qkvz: split in_proj_qkv -> [Q, K, V] before TP interleave
        qkv_src = to_hf(f"{pfx}{packed_leaves[0]}.{leaf}")
        z_src = to_hf(f"{pfx}{packed_leaves[1]}.{leaf}")
        raw = [f"{TMP_KEY_PREFIX}{name}:raw{i}" for i in range(3)]
        rules.append(
            _rule([qkv_src], raw, [{"split": {"axis": 0, "sizes": sizes[:3]}}])
        )
        seg_inputs = [*raw, z_src]
    elif packed_leaves and len(packed_leaves) == len(sizes):
        # One HF tensor per segment; pass straight into _fused_col_rules
        seg_inputs = [to_hf(f"{pfx}{s}.{leaf}") for s in packed_leaves]
    elif not packed_leaves:
        # Single fused HF tensor (e.g. conv1d): split into segments for TP
        raw = [f"{TMP_KEY_PREFIX}{name}:raw{i}" for i in range(len(sizes))]
        rules.append(
            _rule([to_hf(name)], raw, [{"split": {"axis": 0, "sizes": sizes}}])
        )
        seg_inputs = raw
    else:
        raise NotImplementedError(
            f"Unsupported packed_modules_mapping {packed_leaves!r} for "
            f"GDN parameter {name!r} with {len(sizes)} segments."
        )
    rules.extend(
        _fused_col_rules(name, seg_inputs, sizes, reps, layer_tp, tail, flipped=flipped)
    )
    return rules


def _routed_experts_rule(
    name: str,
    leaf: str,
    param: torch.Tensor,
    experts: torch.nn.Module,
    mod_prefix: str,
    tp_size: int,
    ep_size: int,
    to_hf: Callable[[str], str],
    *,
    expert_axis_grouped: bool,
) -> tuple[list[dict[str, Any]], int, int]:
    qm = getattr(experts, "quant_method", None)
    moe_cfg = getattr(experts, "moe_config", None) or getattr(qm, "moe", None)
    if moe_cfg is None:
        raise NotImplementedError(
            f"RoutedExperts {mod_prefix!r} is missing moe_config."
        )
    if getattr(moe_cfg, "has_bias", False):
        raise NotImplementedError(
            f"RoutedExperts with bias ({mod_prefix!r}) is not supported."
        )
    placement = getattr(experts, "expert_placement_strategy", "linear")
    if placement != "linear":
        raise NotImplementedError(
            f"RoutedExperts {mod_prefix!r}: expert_placement_strategy={placement!r} "
            "is not supported."
        )
    num_e = int(moe_cfg.num_experts)
    num_logical = int(getattr(moe_cfg, "num_logical_experts", num_e))
    if num_e - num_logical > 0:
        raise NotImplementedError(
            f"RoutedExperts {mod_prefix!r}: redundant experts "
            f"({num_e - num_logical}) are not supported."
        )
    emm = getattr(experts, "expert_map_manager", None)
    if int(getattr(emm, "num_fused_shared_experts", 0) or 0) > 0:
        raise NotImplementedError(
            f"RoutedExperts {mod_prefix!r}: fused shared experts are not supported."
        )
    for act in (
        getattr(moe_cfg, "activation", None),
        getattr(experts, "activation", None),
        getattr(qm, "_tpu_activation_str", None),
    ):
        if act is not None and "swigluoai" in str(getattr(act, "value", act)).lower():
            raise NotImplementedError(
                f"RoutedExperts with swigluoai ({mod_prefix!r}) is not supported."
            )

    explicit_flip = getattr(experts, WEIGHT_FLIPPED_ATTR, None)
    if explicit_flip is not None:
        transposed_hint: bool | None = bool(explicit_flip)
    elif qm is not None and type(qm).__name__ == "VllmUnquantizedFusedMoEMethod":
        transposed_hint = True
    elif qm is not None and type(qm).__name__ == "UnquantizedFusedMoEMethod":
        transposed_hint = False
    else:
        transposed_hint = None

    moe_p = getattr(moe_cfg, "moe_parallel_config", None)
    use_ep = bool(getattr(moe_p, "use_ep", ep_size > 1))
    ep_layer = int(getattr(moe_cfg, "ep_size", ep_size)) if use_ep else 1
    moe_tp = int(getattr(moe_cfg, "tp_size", 1 if use_ep else tp_size))
    unpadded = int(moe_cfg.intermediate_size_per_partition)
    hidden = int(moe_cfg.hidden_dim)
    inter_total = unpadded * moe_tp
    ep_ax = "ep" if ep_layer > 1 else None
    tp_ax = "moe_tp" if moe_tp > 1 else None
    hf_pfx = to_hf(mod_prefix)

    if _is_quantized_experts(experts):
        rules = _quantized_experts_rule(
            name,
            leaf,
            param,
            num_e=num_e,
            ep_layer=ep_layer,
            moe_tp=moe_tp,
            hidden=hidden,
            unpadded=unpadded,
        )
        return rules, ep_layer, moe_tp

    if param.ndim != 3:
        raise ValueError(
            f"{name!r}: expected 3D expert weight, got {tuple(param.shape)}."
        )
    if param.shape[0] * ep_layer != num_e:
        raise ValueError(
            f"{name!r}: local_e={param.shape[0]} * ep={ep_layer} != {num_e}"
        )

    def _resolve_transposed(t_axis: int, nt_axis: int) -> bool:
        shape = tuple(param.shape)
        if transposed_hint is not None:
            exp_ax = t_axis if transposed_hint else nt_axis
            if shape[exp_ax] != hidden:
                raise ValueError(
                    f"{name!r}: shape {shape} != hidden={hidden} at axis {exp_ax}"
                )
            return transposed_hint
        mt, mnt = shape[t_axis] == hidden, shape[nt_axis] == hidden
        if mt and mnt:
            raise NotImplementedError(
                f"{name!r}: ambiguous square expert shape {shape} with "
                f"hidden={hidden} and no {WEIGHT_FLIPPED_ATTR!r} or quant_method."
            )
        if mt:
            return True
        if mnt:
            return False
        raise ValueError(f"{name!r}: shape {shape} does not match hidden={hidden}.")

    if leaf == "w13_weight":
        transposed = _resolve_transposed(t_axis=1, nt_axis=2)
        aligned = _exact_div(
            param.shape[2] if transposed else param.shape[1], 2, f"{name} w13 width"
        )
        pad_amt = aligned - unpadded
        if pad_amt < 0:
            raise ValueError(f"{name!r}: aligned {aligned} < unpadded {unpadded}.")
        if expert_axis_grouped:
            src_keys = [f"{hf_pfx}.gate_proj.weight", f"{hf_pfx}.up_proj.weight"]
            head_op: OpSpec = {"concat": {"axis": 0, "sizes": [num_e, num_e]}}
        else:
            src_keys = [f"{hf_pfx}.{e}.gate_proj.weight" for e in range(num_e)] + [
                f"{hf_pfx}.{e}.up_proj.weight" for e in range(num_e)
            ]
            head_op = {"stack": {"axis": 0}}
        # Axis trace for w13_weight:
        #   head_op   -> [2 * E, inter_total, H]  (all gate_proj, then up_proj)
        #   reshape   -> [2 (gate/up), E, moe_tp, unpadded, H]
        #   transpose -> [E, moe_tp, 2 (gate/up), unpadded, H]
        #   pad(ax=3) -> [E, moe_tp, 2 (gate/up), aligned, H]  (128-lane align)
        #   reshape   -> [E, moe_tp * 2 * aligned, H]
        #   transpose -> [E, H, moe_tp * 2 * aligned]  (if PWAL-flipped)
        ops: list[OpSpec] = [
            head_op,
            {
                "reshape": {
                    "src_shape": [2 * num_e, inter_total, hidden],
                    "dst_shape": [2, num_e, moe_tp, unpadded, hidden],
                }
            },
            {"transpose": {"axes": [1, 2, 0, 3, 4]}},
            *([{"pad": {"axis": 3, "sizes": [0, pad_amt]}}] if pad_amt > 0 else []),
            {
                "reshape": {
                    "src_shape": [num_e, moe_tp, 2, aligned, hidden],
                    "dst_shape": [num_e, moe_tp * 2 * aligned, hidden],
                }
            },
            *([{"transpose": {"axes": [0, 2, 1]}}] if transposed else []),
        ]
        sharding: list[str | None] = (
            [ep_ax, None, tp_ax] if transposed else [ep_ax, tp_ax, None]
        )
        return [_rule(src_keys, [name], ops, sharding)], ep_layer, moe_tp

    if leaf == "w2_weight":
        transposed = _resolve_transposed(t_axis=2, nt_axis=1)
        aligned = param.shape[1] if transposed else param.shape[2]
        pad_amt = aligned - unpadded
        if pad_amt < 0:
            raise ValueError(f"{name!r}: aligned {aligned} < unpadded {unpadded}.")
        if expert_axis_grouped:
            src_keys = [f"{hf_pfx}.down_proj.weight"]
            ops = []
        else:
            src_keys = [f"{hf_pfx}.{e}.down_proj.weight" for e in range(num_e)]
            ops = [{"stack": {"axis": 0}}]
        if pad_amt > 0:
            # Pad per-rank intermediate dim:
            # [E, H, inter_total] -> [E, H, moe_tp, unpadded]
            # -> pad(ax=3) [E, H, moe_tp, aligned] -> [E, H, moe_tp * aligned]
            ops.extend(
                [
                    {
                        "reshape": {
                            "src_shape": [num_e, hidden, inter_total],
                            "dst_shape": [num_e, hidden, moe_tp, unpadded],
                        }
                    },
                    {"pad": {"axis": 3, "sizes": [0, pad_amt]}},
                    {
                        "reshape": {
                            "src_shape": [num_e, hidden, moe_tp, aligned],
                            "dst_shape": [num_e, hidden, moe_tp * aligned],
                        }
                    },
                ]
            )
        if transposed:
            # PWAL flip: [E, H, moe_tp * aligned] -> [E, moe_tp * aligned, H]
            ops.append({"transpose": {"axes": [0, 2, 1]}})
        sharding = [ep_ax, tp_ax, None] if transposed else [ep_ax, None, tp_ax]
        return [_rule(src_keys, [name], ops, sharding)], ep_layer, moe_tp

    raise NotImplementedError(f"Unsupported RoutedExperts param {name!r}.")


def _quantized_experts_rule(
    name: str,
    leaf: str,
    param: torch.Tensor,
    *,
    num_e: int,
    ep_layer: int,
    moe_tp: int,
    hidden: int,
    unpadded: int,
) -> list[dict[str, Any]]:
    """Identity rule for a requantized expert weight or scale (see
    `QUANTIZED_EXPERT_DTYPES`), checked against the FP8 MoE method's layout:
    w13 [E, H, 2 * I_al], w2 [E, I_al, H] K-major (I_al = I rounded up to 128,
    w13's N laid out [gate | pad | up | pad]) and scales [E, K // block, 1, N].
    """
    if moe_tp > 1:
        # Per-channel / K-block scales are computed over each rank's own
        # contracting slice of w2, which a sharded global tensor cannot express.
        raise NotImplementedError(
            f"{name!r}: requantized (fp4/FP8) routed experts sync with expert "
            f"parallelism only, got moe_tp={moe_tp}; use --enable-expert-parallel."
        )
    if param.shape[0] * ep_layer != num_e:
        raise ValueError(
            f"{name!r}: local_e={param.shape[0]} * ep={ep_layer} != {num_e}"
        )

    aligned = -(-unpadded // 128) * 128
    if leaf in _QUANTIZED_EXPERT_WEIGHTS:
        if param.ndim != 3:
            raise ValueError(
                f"{name!r}: expected 3D expert weight, got {tuple(param.shape)}."
            )
        packing = 2 if param.dtype in (FP4_PACKED_DTYPE, torch.uint8) else 1
        k, n = int(param.shape[1]), int(param.shape[2]) * packing
        expected = (hidden, 2 * aligned) if leaf == "w13_weight" else (aligned, hidden)
        if (k, n) != expected:
            raise ValueError(
                f"{name!r}: logical [K, N]={[k, n]} (torch shape "
                f"{tuple(param.shape)}, {param.dtype}) != expected {list(expected)}."
            )
    elif leaf in _QUANTIZED_EXPERT_SCALES:
        n = (
            2 * aligned
            if leaf in ("w13_weight_scale_inv", "w13_weight_scale")
            else hidden
        )
        if param.ndim != 4 or param.shape[2] != 1 or param.shape[3] != n:
            raise ValueError(
                f"{name!r}: expected scale [E, K // block, 1, {n}], "
                f"got {tuple(param.shape)}."
            )
    else:
        raise NotImplementedError(f"Unsupported RoutedExperts param {name!r}.")
    sharding = ["ep" if ep_layer > 1 else None] + [None] * (param.ndim - 1)
    return [_rule([name], [name], [], sharding)]


# ---------------------------------------------------------------------------
# Public entry points (model-agnostic parameter walk)
# ---------------------------------------------------------------------------


def generate_manifest_dict(
    model: torch.nn.Module,
    parallel_config: Any = None,
    model_config: Any = None,
    *,
    vllm_config: Any = None,
    tp_size: int | None = None,
    dp_size: int | None = None,
    ep_size: int | None = None,
    expert_axis_grouped: bool = True,
) -> dict[str, Any]:
    """Generate a validated ``weight_mapping`` manifest dict for ``model``."""
    if parallel_config is None and vllm_config is not None:
        parallel_config = getattr(vllm_config, "parallel_config", None)
    if model_config is None and vllm_config is not None:
        model_config = getattr(vllm_config, "model_config", None)
    _check_supported(model, parallel_config, model_config, vllm_config=vllm_config)
    tp, _, ep = _resolve_parallel(model, parallel_config, tp_size, dp_size, ep_size)
    packed = _collect_packed_mapping(model)
    to_hf = _make_to_hf_key(model, packed)
    modules_by_name = dict(model.named_modules())

    rules: list[dict[str, Any]] = []
    tied_keys: list[list[str]] = []
    seen_ids: dict[int, str] = {}
    has_moe, resolved_ep, resolved_moe_tp = False, ep, tp

    quantized_linear_names = _quantized_linear_param_names(model)
    for name, param in model.named_parameters(remove_duplicate=False):
        if id(param) in seen_ids:
            tied_keys.append([seen_ids[id(param)], name])
            continue
        seen_ids[id(param)] = name

        mod_prefix, leaf = name.rsplit(".", 1) if "." in name else ("", name)
        if leaf in _SKIPPED_NON_TRAINABLE_LEAVES:
            continue
        mod = modules_by_name[mod_prefix]
        cls_name = type(mod).__name__

        if name in quantized_linear_names:
            if tp > 1:
                raise NotImplementedError(
                    f"{name!r}: quantized FP8 linear sync currently requires tp=1, got tp={tp}."
                )
            rules.append(_rule([name], [name], [], [None] * param.ndim))
        elif cls_name in _DSV4_REPLICATED_CLASSES:
            rules.append(_rule([name], [name], [], [None] * param.ndim))
        elif cls_name in _VOCAB_CLASSES:
            rules.extend(_embedding_rule(name, leaf, param, mod, tp, to_hf))
        elif cls_name in _QKV_CLASSES or cls_name in _MERGED_COL_CLASSES:
            rules.extend(
                _qkv_or_merged_col_rule(
                    name, leaf, param, mod, mod_prefix, tp, to_hf, packed
                )
            )
        elif cls_name in _GDN_INTERLEAVED_CLASSES or cls_name in _GDN_SEG_CLASSES:
            rules.extend(
                _gdn_rule(name, leaf, param, mod, mod_prefix, tp, to_hf, packed)
            )
        elif cls_name in _ROW_LINEAR_CLASSES:
            rules.extend(_linear_rule(name, leaf, mod, tp, to_hf, shard_dim=1))
        elif cls_name in _COL_LINEAR_CLASSES:
            rules.extend(_linear_rule(name, leaf, mod, tp, to_hf, shard_dim=0))
        elif cls_name in _REPLICATED_LINEAR_CLASSES:
            rules.extend(_linear_rule(name, leaf, mod, tp, to_hf, shard_dim=None))
        elif cls_name in _ROUTED_EXPERTS_CLASSES:
            exp_rules, layer_ep, layer_moe_tp = _routed_experts_rule(
                name,
                leaf,
                param,
                mod,
                mod_prefix,
                tp,
                ep,
                to_hf,
                expert_axis_grouped=expert_axis_grouped,
            )
            if has_moe and (layer_ep, layer_moe_tp) != (resolved_ep, resolved_moe_tp):
                raise ValueError(
                    f"{name!r}: MoE stripes ({layer_ep}, {layer_moe_tp}) != "
                    f"({resolved_ep}, {resolved_moe_tp}) from earlier layer."
                )
            if ep_size is not None and int(ep_size) != layer_ep:
                raise ValueError(
                    f"{name!r}: explicit ep_size={int(ep_size)} does not match "
                    f"layer ep_size={layer_ep}."
                )
            if (
                dp_size is not None
                and layer_ep > 1
                and layer_ep * layer_moe_tp != tp * int(dp_size)
            ):
                raise ValueError(
                    f"{name!r}: explicit dp_size={int(dp_size)} "
                    f"(tp * dp = {tp * int(dp_size)}) does not match layer "
                    f"ep_size * moe_tp_size = {layer_ep * layer_moe_tp}."
                )
            has_moe, resolved_ep, resolved_moe_tp = True, layer_ep, layer_moe_tp
            rules.extend(exp_rules)
        elif cls_name in _NORM_CLASSES:
            _check_leaf(name, leaf, ("weight", "bias"))
            rules.append(_rule([to_hf(name)], [name], [], [None] * param.ndim))
        elif leaf in _HEAD_SHARDED_1D_LEAVES and param.ndim == 1:
            mod_tp = int(getattr(mod, "tp_size", tp))
            rules.append(
                _rule([to_hf(name)], [name], [], ["tp" if mod_tp > 1 else None])
            )
        else:
            raise NotImplementedError(
                f"Unsupported layer {cls_name!r} for parameter {name!r}."
            )

    stripes: dict[str, int] = {"tp_size": tp}
    if has_moe:
        stripes["ep_size"] = resolved_ep
        stripes["moe_tp_size"] = resolved_moe_tp

    return validate_manifest(
        {
            "schema_version": SCHEMA_VERSION,
            "expert_axis_grouped": has_moe and expert_axis_grouped,
            "stripes": stripes,
            "tied_keys": tied_keys,
            "dropped_keys": [],
            "rules": rules,
        }
    )


def generate_manifest(
    model: torch.nn.Module,
    parallel_config: Any = None,
    model_config: Any = None,
    *,
    vllm_config: Any = None,
    tp_size: int | None = None,
    dp_size: int | None = None,
    ep_size: int | None = None,
    expert_axis_grouped: bool = True,
) -> str:
    """Generate a serialized JSON ``weight_mapping`` manifest for ``model``."""
    return json.dumps(
        generate_manifest_dict(
            model,
            parallel_config=parallel_config,
            model_config=model_config,
            vllm_config=vllm_config,
            tp_size=tp_size,
            dp_size=dp_size,
            ep_size=ep_size,
            expert_axis_grouped=expert_axis_grouped,
        )
    )
