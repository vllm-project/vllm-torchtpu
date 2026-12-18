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
"""AOT exporter lowering ExportableModel / ExportableTextOnlyLLM to StableHLO."""

from __future__ import annotations

import dataclasses
import fnmatch
import functools
import inspect
import json
import math
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from typing import Any

from vllm_torchtpu import env_override, envs
from vllm_torchtpu.experimental.export import (
    api,
    case_compose,
    checkpoint,
    sampling,
    tpu_lowering,
    validator,
    weight_mapper,
)
from vllm_torchtpu.experimental.export.trace import trace

# User inputs of forward_bucket{B}.mlir, in @main order; also the keyword names
# of `ExportableTextOnlyLLM.forward`.
_USER_INPUT_NAMES = (
    "input_ids",
    "positions",
    "kv_lens",
    "block_tables",
    "query_start_loc",
    "req_dist",
)
_NUM_USER_INPUTS = len(_USER_INPUT_NAMES)
# `draft_bucket{B}` takes the forward's user inputs, `input_ids` shifted by
# one token, and then the row of each request's last accepted token.
_LAST_TOKEN_INDICES = "last_token_indices"


@dataclasses.dataclass(frozen=True)
class _Drafter:
    """How the export lowers the drafter of a `speculative_config.method`."""

    # The drafter's own weights among the model's `abstract_params()`.
    param_prefix: str
    # The model methods declaring its paged KV and drafting K tokens.
    states_fn: str
    draft_fn: str
    # The `forward` intermediates it reads, which it takes by name.
    intermediates: tuple[str, ...]
    # Its states are `{state_name}_layer_{i}`.
    state_name: str
    # The optional model method naming, for a drafter that reads the target's
    # KV instead of keeping its own, the target state each of its states is.
    shared_states_fn: str | None = None


_DRAFTERS = {
    # The MTP draft reads the target's last hidden state: the model's own MTP
    # layer, keeping its own KV, or a separate draft reading the target's KV
    # (Gemma 4's assistant).
    "mtp": _Drafter(
        "mtp.",
        "mtp_abstract_states",
        "mtp_draft",
        ("hidden_states",),
        "mtp_kv_cache",
        "mtp_state_indices",
    ),
    # A separate DSpark draft model reads the target's residual stream at a few
    # layers (`forward_extra_outputs()`).
    "dspark": _Drafter(
        "draft.",
        "dspark_abstract_states",
        "dspark_draft",
        ("aux_hidden_states",),
        "draft_kv_cache",
    ),
}

# Mesh axes of the artifact. Expert parallelism runs on the tensor-parallel
# devices, so expert dimensions are split over `model` too.
_AXIS_NAMES = ("data", "model")
_MESH_AXIS_BY_ALIAS = {"dp": "data", "tp": "model", "ep": "model"}

# Module types are shard-local: each module is the program one device runs,
# with collectives written explicitly in the graph.
_MLIR_SHAPES = "shard_local"

Sharding = list[str | list[str] | None]

# Files outside the serving contract: the runtime reads nothing here unless a
# debug mode asks for it, and the validator does not check it.
ASSETS_EXTRA_DIR = "assets.extra"
# Debug-tap modules and their manifest (`export(debug_taps=...)`).
DEBUG_TAPS_DIR = f"{ASSETS_EXTRA_DIR}/debug"
DEBUG_TAPS_MANIFEST = "taps.json"


@dataclasses.dataclass
class _DebugTaps:
    """Modules whose outputs the debug variants of `forward` and `draft`
    return, and the manifest entries those variants add."""

    forward: dict[str, Any]
    draft: dict[str, Any]
    output_dir: str
    functions: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)

    def write(
        self, function: str, bucket: int, mlir: str, names: Sequence[str], base: int
    ) -> None:
        """Writes `function`'s debug module for `bucket` and its manifest entry:
        results from `base` on are the taps `names`."""
        file = f"{function}_debug_bucket{bucket}.mlir"
        os.makedirs(os.path.join(self.output_dir, DEBUG_TAPS_DIR), exist_ok=True)
        with open(os.path.join(self.output_dir, DEBUG_TAPS_DIR, file), "w") as f:
            f.write(mlir)
        _, outs = validator.parse_mlir_main_signature(mlir)
        self.functions.setdefault(function, {})[str(bucket)] = {
            "file_path": f"{DEBUG_TAPS_DIR}/{file}",
            "num_outputs": base,
            "taps": [
                {
                    "name": name,
                    "output_index": base + i,
                    "shape": [int(d) for d in outs[base + i]["shape"]],
                    "dtype": tpu_lowering.dtype_name(outs[base + i]["dtype"]),
                }
                for i, name in enumerate(names)
            ],
        }


def _debug_tap_modules(
    model: api.ExportableTextOnlyLLM, patterns: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The target's and its drafter's modules matching the glob `patterns`.

    Target modules are named as in the wrapped model's `named_modules()`; the
    drafter's as in the checkpoint, `mtp.` (MTP draft) or `draft.` (separate
    draft model) for its `model.`.
    """
    from vllm_torchtpu.experimental.export import draft_model, universal_adapter

    # The wrapped `nn.Module`; a model that wraps none is one itself.
    target: Any = getattr(model, "model", model)
    named = {n: m for n, m in target.named_modules() if n}
    draft_named: dict[str, Any] = {}
    for attr, prefix in (
        (universal_adapter.MTP_DRAFT_ATTR, "mtp."),
        (draft_model.DRAFT_MODEL_ATTR, draft_model.DRAFT_PARAM_PREFIX),
    ):
        draft = getattr(target, attr, None)
        if draft is not None:
            draft_named.update(
                {
                    prefix + n.removeprefix("model."): m
                    for n, m in draft.named_modules()
                    if n
                }
            )
    forward: dict[str, Any] = {}
    drafter: dict[str, Any] = {}
    for pattern in patterns:
        hits = {n: m for n, m in named.items() if fnmatch.fnmatchcase(n, pattern)}
        draft_hits = {
            n: m for n, m in draft_named.items() if fnmatch.fnmatchcase(n, pattern)
        }
        if not hits and not draft_hits:
            sample = ", ".join(list(named)[:8] + list(draft_named)[:4])
            raise ValueError(
                f"debug tap {pattern!r} matches no module; modules are named like "
                f"{sample}"
            )
        forward.update(hits)
        drafter.update(draft_hits)
    return forward, drafter


def _xla_option_overrides() -> dict[str, bool | int | float | str]:
    """The XLA flags libtpu runs with, for `env_option_overrides`.

    A runtime that does not import vLLM compiles with them from
    `metadata.json` instead. Non-XLA libtpu flags are skipped.
    """
    overrides: dict[str, bool | int | float | str] = {}
    for token in env_override.experimental_libtpu_init_args():
        if not token.startswith("--xla_"):
            continue
        name, sep, value = token.removeprefix("--").partition("=")
        overrides[name] = _option_value(value) if sep else True
    return overrides


def _option_value(text: str) -> bool | int | float | str:
    if text in ("true", "false"):
        return text == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        return text
    # JSON has no infinity or NaN.
    return number if math.isfinite(number) else text


def _axis_sizes(cfg: api.TextOnlyLLMExportConfig) -> dict[str, int]:
    """Size of each mesh axis, keyed by `_AXIS_NAMES`."""
    dp_size = cfg.data_parallel_size
    return {"data": dp_size, "model": cfg.tensor_parallel_size}


def _replicated(rank: int) -> Sharding:
    return [None] * rank


def _mesh_sharding(raw: Any, rank: int) -> Sharding:
    """Converts `weight_mapper.infer_weight_sharding` output to a mesh sharding.

    The result has one entry per dimension: `None` or a mesh axis name.
    """
    if raw is None:
        return _replicated(rank)
    if isinstance(raw, str):
        # Rank-0 shardings name the axis a per-device value varies along; such
        # values are constants, which `_tensor_layouts` lays out from their values.
        if rank == 0 or raw.strip() in ("", "None", "{replicated}", "replicated"):
            return _replicated(rank)
        raise ValueError(f"unsupported sharding {raw!r} for a rank-{rank} tensor")
    entries = list(raw)
    if len(entries) != rank:
        raise ValueError(f"sharding {entries} has {len(entries)} entries, rank {rank}")
    return [
        None if e is None else _MESH_AXIS_BY_ALIAS.get(str(e), str(e)) for e in entries
    ]


def _axes_size(entry: str | list[str] | None, axis_sizes: Mapping[str, int]) -> int:
    if entry is None:
        return 1
    axes = [entry] if isinstance(entry, str) else list(entry)
    return math.prod(axis_sizes[a] for a in axes)


def _global_shape(
    local_shape: Sequence[int], sharding: Sharding, axis_sizes: Mapping[str, int]
) -> list[int]:
    """The global shape whose shards, cut along `sharding`, are `local_shape`."""
    return [
        int(d) * _axes_size(entry, axis_sizes)
        for d, entry in zip(local_shape, sharding, strict=True)
    ]


def _state_sharding(shape: Sequence[int], tp_size: int) -> Sharding:
    """KV cache shards hold this device's KV heads, the third dimension."""
    sharding = _replicated(len(shape))
    if tp_size > 1 and len(shape) >= 3:
        sharding[2] = "model"
    return sharding


@dataclasses.dataclass(frozen=True)
class _TensorLayout:
    """How a weight or constant appears globally and in the lowered modules."""

    shape: list[int]  # Global shape, as declared in metadata.json.
    sharding: Sharding
    lowered_shape: tuple[int, ...]  # Shard-local `@main` argument shape.
    # Shape `model.forward` reads, when it differs from `lowered_shape`.
    reshape: tuple[int, ...] | None = None


def _tensor_layouts(
    model: api.ExportableTextOnlyLLM,
    params_map: Mapping[str, Any],
    constants: frozenset[str],
    axis_sizes: Mapping[str, int],
) -> dict[str, _TensorLayout]:
    """Lays out every weight and constant as a global, sharded tensor.

    A constant whose value differs between devices becomes a global array with a
    leading dimension split over `model`: each device holds a `[1, ...]` shard,
    which `model.forward` reads back in its own shape. Gathering constant values
    is collective, so every rank runs this with the same `params_map`.
    """
    tp_size = axis_sizes["model"]
    layouts: dict[str, _TensorLayout] = {}
    for name, spec in params_map.items():
        local = tuple(int(d) for d in spec.shape)
        if name in constants:
            values = model.constant_axis_values(name)  # type: ignore[attr-defined]
            if any(v != values[0] for v in values):
                layouts[name] = _TensorLayout(
                    shape=[len(values), *local],
                    sharding=["model", *_replicated(len(local))],
                    lowered_shape=(1, *local),
                    reshape=local,
                )
            else:
                layouts[name] = _TensorLayout(
                    shape=list(local),
                    sharding=_replicated(len(local)),
                    lowered_shape=local,
                )
            continue
        if not local and getattr(spec, "sharding", None) in ("model", ["model"]):
            layouts[name] = _TensorLayout(
                shape=[tp_size],
                sharding=["model"],
                lowered_shape=(1,),
                reshape=(),
            )
            continue
        sharding = _mesh_sharding(
            weight_mapper.infer_weight_sharding(
                name,
                local,
                explicit_sharding=getattr(spec, "sharding", None),
                tp_size_hint=tp_size,
            ),
            len(local),
        )
        layouts[name] = _TensorLayout(
            shape=_global_shape(local, sharding, axis_sizes),
            sharding=sharding,
            lowered_shape=local,
        )
    return layouts


def _lowered_params(
    params_map: Mapping[str, Any], layouts: Mapping[str, _TensorLayout]
) -> dict[str, api.ShapeDtypeStruct]:
    """Param specs with the shard-local shapes the modules are lowered with."""
    return {
        n: api.ShapeDtypeStruct(
            shape=layouts[n].lowered_shape,
            dtype=tpu_lowering.dtype_name(s.dtype),
        )
        for n, s in params_map.items()
    }


def _weight_reshapes(
    layouts: Mapping[str, _TensorLayout],
) -> dict[str, tuple[int, ...]]:
    return {n: lay.reshape for n, lay in layouts.items() if lay.reshape is not None}


def _io_entry(
    *,
    arg_index: int,
    index: int,
    name: str,
    shape: Sequence[int],
    dtype: Any,
    argument_type: str,
    sharding: Sharding | None = None,
    buffer_donor: bool = False,
    is_input: bool = True,
) -> dict[str, Any]:
    """A `metadata.json` entry for a non-weight input or output."""
    entry: dict[str, Any] = {
        "arg_index": arg_index,
        "index": index,
        "name": name,
        "shape": [int(d) for d in shape],
        "dtype": tpu_lowering.dtype_name(dtype),
        "sharding": _replicated(len(shape)) if sharding is None else sharding,
        "argument_type": argument_type,
    }
    if is_input:
        entry["is_weight"] = False
        entry["weight_name"] = ""
    entry["buffer_donor"] = buffer_donor
    return entry


def _is_mamba_state_blocks_input(name: str) -> bool:
    return name == "mamba_state_blocks" or name.endswith("_mamba_state_blocks")


def _req_dist_len(model: api.ExportableTextOnlyLLM) -> int:
    """Elements of `req_dist`: 3 for the attention kernel, and 3 more for the
    recurrent kernels of a speculating recurrent model.

    The attention kernel's decode segment takes every leading request whose
    query is at most `attention_decode_query_size` tokens, single-token decodes
    and verify windows alike; longer queries and prefill chunks are mixed. The
    recurrent kernels' windowed segment takes each verify window as one
    segment."""
    recurrent = any(
        n == "mamba_state_indices" or _is_mamba_state_blocks_input(n)
        for n, _ in _extra_user_inputs(model)
    )
    return 6 if recurrent and model.export_config.recurrent_window > 1 else 3


def _kv_cache_groups(model: api.ExportableTextOnlyLLM) -> list[api.KvCacheGroup]:
    """The model's KV cache groups; none when every layer reads `block_tables`."""
    groups_fn = getattr(model, "kv_cache_groups", None)
    return list(groups_fn()) if callable(groups_fn) else []


def _block_tables_name(model: api.ExportableTextOnlyLLM) -> str:
    """The name of the fourth user input: `block_tables`, or with KV cache
    groups the first group's page table (the others follow the state)."""
    groups = _kv_cache_groups(model)
    return f"{groups[0].name}_block_tables" if groups else "block_tables"


def _kv_cache_groups_serving_config(
    model: api.ExportableTextOnlyLLM,
) -> dict[str, list[dict[str, Any]]]:
    """`kv_cache_groups` for a model with KV cache groups, else nothing."""
    groups = _kv_cache_groups(model)
    if not groups:
        return {}
    return {
        "kv_cache_groups": [
            {
                "name": g.name,
                "retention": "all" if g.window is None else {"window": g.window},
            }
            for g in groups
        ]
    }


def _user_inputs(
    cfg: api.TextOnlyLLMExportConfig,
    bucket_size: int,
    req_dist_len: int = 3,
    block_tables_name: str = "block_tables",
) -> list[tuple[str, tuple[int, ...]]]:
    """Returns `(name, shape)` of the int32 user inputs of `forward_bucket{B}`."""
    pos_shape = (3, bucket_size) if cfg.uses_mrope else (bucket_size,)
    shapes = (
        (bucket_size,),
        pos_shape,
        (cfg.max_num_seqs,),
        (cfg.max_num_pages,),
        (cfg.max_cu_seqs,),
        (req_dist_len,),
    )
    names = tuple(
        block_tables_name if n == "block_tables" else n for n in _USER_INPUT_NAMES
    )
    return list(zip(names, shapes, strict=True))


def _weight_slots(
    params_map: Mapping[str, Any],
) -> dict[str, int]:
    """Assigns each param its serving slot, after the user inputs."""
    return {name: _NUM_USER_INPUTS + i for i, name in enumerate(params_map)}


def _weight_input_entry(
    name: str,
    spec: Any,
    layout: _TensorLayout,
    *,
    arg_index: int,
    slot: int,
    buffer_donor: bool,
    constant: bool = False,
) -> dict[str, Any]:
    """Returns the `metadata.json` input entry for a weight or constant argument."""
    return {
        "arg_index": arg_index,
        "index": slot,
        "name": name,
        "shape": list(layout.shape),
        "dtype": tpu_lowering.dtype_name(spec.dtype),
        "sharding": list(layout.sharding),
        "argument_type": "constant" if constant else "weight",
        "is_weight": True,
        "weight_name": name,
        "buffer_donor": buffer_donor,
    }


def _export_abstract_params(
    params_map: Mapping[str, Any],
    layouts: Mapping[str, _TensorLayout],
    output_dir: str,
    *,
    constants: frozenset[str] = frozenset(),
    subdir: str = "subgraphs",
) -> tuple[dict[str, Any], dict[str, int]]:
    """Lowers the `abstract_params.mlir` identity, input `i` aliased to output `i`."""
    mlir_text = tpu_lowering.lower_abstract_params_mlir(
        list(_lowered_params(params_map, layouts).items())
    )

    target_dir = os.path.join(output_dir, subdir) if subdir else output_dir
    os.makedirs(target_dir, exist_ok=True)
    file_name = "abstract_params.mlir"
    rel_path = f"{subdir}/{file_name}" if subdir else file_name
    with open(os.path.join(target_dir, file_name), "w") as f:
        f.write(mlir_text)

    inputs_meta: list[dict[str, Any]] = []
    outputs_meta: list[dict[str, Any]] = []
    weight_slots = _weight_slots(params_map)

    for i, (name, spec) in enumerate(params_map.items()):
        inp_entry = _weight_input_entry(
            name,
            spec,
            layouts[name],
            arg_index=i,
            slot=weight_slots[name],
            buffer_donor=True,
            constant=name in constants,
        )
        inputs_meta.append(inp_entry)
        outputs_meta.append(
            {
                "arg_index": i,
                "index": inp_entry["index"],
                "name": name,
                "shape": inp_entry["shape"],
                "dtype": inp_entry["dtype"],
                "sharding": inp_entry["sharding"],
                "argument_type": inp_entry["argument_type"],
                "buffer_donor": False,
            }
        )

    spec_dict = {
        "file_path": rel_path,
        "inputs": inputs_meta,
        "outputs": outputs_meta,
    }
    return spec_dict, weight_slots


def _lm_head_name(params_map: Mapping[str, Any]) -> str:
    """The weight `compute_logits` projects with (tied embeddings fall back).

    Multimodal models nest the language model, e.g. `language_model.lm_head.weight`.
    """
    for cand in ("lm_head.weight", "model.embed_tokens.weight"):
        if cand in params_map:
            return cand
        nested = [n for n in params_map if n.endswith(f".{cand}")]
        if len(nested) == 1:
            return nested[0]
    return next(iter(params_map))


def _norm_params(params_map: Mapping[str, Any]) -> dict[str, api.ShapeDtypeStruct]:
    return {
        n: api.ShapeDtypeStruct(
            shape=tuple(int(d) for d in s.shape),
            dtype=tpu_lowering.dtype_name(s.dtype),
            sharding=getattr(s, "sharding", None),
        )
        for n, s in params_map.items()
    }


def _state_specs(model: api.ExportableTextOnlyLLM) -> list[api.ShapeDtypeStruct]:
    """Per-layer KV cache specs, from the model when it reports them."""
    cfg = model.export_config
    abstract_states_fn = getattr(model, "abstract_states", None)
    if not callable(abstract_states_fn):
        default_kv_shape = (
            cfg.num_blocks,
            cfg.block_size,
            cfg.num_kv_heads * 2,
            cfg.head_dim,
        )
        act_dtype_str = tpu_lowering.dtype_name(cfg.dtype)
        return [
            api.ShapeDtypeStruct(default_kv_shape, act_dtype_str)
            for _ in range(cfg.num_layers)
        ]
    raw_states = list(abstract_states_fn())
    if not raw_states:
        raise ValueError(f"{type(model).__name__}.abstract_states() returned no state")
    return [
        api.ShapeDtypeStruct(
            shape=tuple(int(d) for d in s.shape),
            dtype=tpu_lowering.dtype_name(s.dtype),
            sharding=s.sharding,
        )
        for s in raw_states
    ]


def _extra_user_inputs(
    model: api.ExportableTextOnlyLLM,
) -> list[tuple[str, tuple[int, ...]]]:
    """`(name, shape)` of the int32 control inputs the model takes after its state.

    Recurrent models take `mamba_state_indices`; they follow the state arguments
    so that the weight and state arguments keep their indices.
    """
    extra_fn = getattr(model, "extra_user_inputs", None)
    return list(extra_fn()) if callable(extra_fn) else []


def _attention_decode_query_size(model: api.ExportableTextOnlyLLM) -> int:
    """The longest query, in tokens, in the decode segment of `req_dist`.

    The model's `attention_decode_query_size()`, or 1 for a model without one.
    """
    size_fn = getattr(model, "attention_decode_query_size", None)
    size = int(size_fn()) if callable(size_fn) else 1
    if size < 1:
        raise ValueError(f"attention_decode_query_size must be >= 1, got {size}")
    return size


def _recurrent_serving_config(model: api.ExportableTextOnlyLLM) -> dict[str, int]:
    """Recurrent pool metadata for `serving_config`: either
    `recurrent_pages_per_slot` (unified hybrid page pool) or `num_state_slots`
    (legacy separate recurrent state pool), never both.
    """
    extras = _extra_user_inputs(model)
    has_legacy_slots = any(n == "mamba_state_indices" for n, _ in extras)
    has_unified_blocks = any(_is_mamba_state_blocks_input(n) for n, _ in extras)
    cfg = model.export_config
    if cfg.recurrent_pages_per_slot is not None:
        if cfg.recurrent_pages_per_slot <= 0:
            raise ValueError(
                "recurrent_pages_per_slot must be > 0, got "
                f"{cfg.recurrent_pages_per_slot}"
            )
        if has_legacy_slots:
            raise ValueError(
                "cannot declare both recurrent_pages_per_slot (unified pool) "
                "and mamba_state_indices (num_state_slots)"
            )
        return {"recurrent_pages_per_slot": cfg.recurrent_pages_per_slot}
    if has_unified_blocks:
        raise ValueError(
            "mamba_state_blocks requires export_config.recurrent_pages_per_slot "
            "to be set"
        )
    if not has_legacy_slots:
        return {}
    if cfg.num_state_slots == cfg.num_blocks:
        raise ValueError(
            f"num_blocks ({cfg.num_blocks}) equals num_state_slots "
            f"(max_num_seqs x {cfg.recurrent_window} + 1), "
            "so the runtime could not tell KV pools from recurrent state pools; pass "
            "another --num-blocks"
        )
    return {"num_state_slots": cfg.num_state_slots}


def _main_args_read(mlir_text: str) -> set[int]:
    """Indices of the `@main` arguments that its body reads."""
    header = re.search(r"func\.func public @main\((.*)\)[^\n]*\{\n", mlir_text)
    if header is None:
        raise ValueError("MLIR module has no public @main")
    num_args = len(re.findall(r"%arg\d+:", header.group(1)))
    depth, end = 1, header.end()
    while depth and end < len(mlir_text):
        depth += {"{": 1, "}": -1}.get(mlir_text[end], 0)
        end += 1
    body = mlir_text[header.end() : end]
    return {k for k in range(num_args) if re.search(rf"%arg{k}\b", body)}


@trace("export.params_read_by_forward")
def _params_read_by_forward(
    model: api.ExportableTextOnlyLLM, params_map: Mapping[str, Any]
) -> dict[str, Any]:
    """Drops the forward weights that no forward bucket or case branch reads.

    Candidates include buffers used only in some configurations, bucket ranges
    (e.g. sequence-parallel prefill vs small-batch decode), or composed
    `forward_case_variants` branches (e.g. megakernel vs layer fallback). Both
    the smallest and largest forward buckets—and every case branch on those
    buckets—are lowered once and only parameters unread across all of them are
    removed.
    """
    cfg = model.export_config
    lm_head_name = _lm_head_name(params_map)
    names = [n for n in params_map if n != lm_head_name]
    norm_params = _norm_params(params_map)
    req_dist_len = _req_dist_len(model)
    block_tables_name = _block_tables_name(model)
    state_specs = _state_specs(model)
    trailing_user_inputs = _extra_user_inputs(model)
    case_fn = getattr(model, "forward_case_variants", None)
    read: set[int] = set()
    for bucket in dict.fromkeys((min(cfg.token_buckets), max(cfg.token_buckets))):
        user_inputs = _user_inputs(cfg, bucket, req_dist_len, block_tables_name)
        case_spec = case_fn(bucket) if callable(case_fn) else None
        targets = case_spec[1] if case_spec is not None else [model]
        for target in targets:
            mlir_text = tpu_lowering.lower_torch_forward_to_mlir(
                target,
                user_inputs=user_inputs,
                forward_names=names,
                params_map=norm_params,
                state_specs=state_specs,
                bucket_size=bucket,
                trailing_user_inputs=trailing_user_inputs,
            )
            read |= _main_args_read(mlir_text)
    kept = {n for i, n in enumerate(names) if _NUM_USER_INPUTS + i in read}
    return {n: s for n, s in params_map.items() if n == lm_head_name or n in kept}


def _drafter(cfg: api.TextOnlyLLMExportConfig) -> tuple[str, _Drafter] | None:
    """The method and drafter the artifact declares (`speculative_config`), if
    it declares one the export lowers."""
    method = (cfg.speculative_config or {}).get("method")
    drafter = _DRAFTERS.get(method) if isinstance(method, str) else None
    return None if drafter is None else (str(method), drafter)


def _forward_extra_outputs(
    model: api.ExportableTextOnlyLLM,
) -> list[tuple[str, int] | tuple[str, int, str]]:
    """`(name, width)` or `(name, width, dtype)` of the intermediates `forward`
    returns after `hidden_states`, each `[B, width]`. Omitted `dtype` defaults
    to the activation dtype."""
    extra_fn = getattr(model, "forward_extra_outputs", None)
    return list(extra_fn()) if callable(extra_fn) else []


def _forward_intermediates(
    model: api.ExportableTextOnlyLLM, bucket_size: int
) -> dict[str, api.ShapeDtypeStruct]:
    """The intermediates `forward_bucket{B}` returns, by name, in order."""
    cfg = model.export_config
    act = tpu_lowering.dtype_name(cfg.dtype)
    specs: dict[str, api.ShapeDtypeStruct] = {
        "hidden_states": api.ShapeDtypeStruct((bucket_size, cfg.hidden_size), act)
    }
    for entry in _forward_extra_outputs(model):
        if len(entry) == 3:
            name, width, dtype = entry
            dtype_str = tpu_lowering.dtype_name(dtype)
        else:
            name, width = entry
            dtype_str = act
        specs[name] = api.ShapeDtypeStruct((bucket_size, int(width)), dtype_str)
    return specs


def _draft_intermediates(
    model: api.ExportableTextOnlyLLM, drafter: _Drafter, bucket_size: int
) -> list[tuple[str, api.ShapeDtypeStruct]]:
    """The `forward` intermediates `draft_bucket{B}` takes, in order."""
    returned = _forward_intermediates(model, bucket_size)
    override_fn = getattr(model, "drafter_intermediates", None)
    names = tuple(override_fn()) if callable(override_fn) else drafter.intermediates
    missing = [n for n in names if n not in returned]
    if missing:
        raise ValueError(
            f"the drafter reads {missing}, which forward does not return; "
            f"forward returns {list(returned)}"
        )
    return [(n, returned[n]) for n in names]


def draft_slot_counts(bucket_size: int, max_num_seqs: int) -> list[int]:
    """The request counts `N` `draft_bucket{bucket_size}` drafts for, one branch
    each: powers of two below `min(bucket_size, max_num_seqs)`, the most
    requests a step of `bucket_size` tokens holds, and that count. A step runs
    the smallest `N` that holds its requests, so the drafter computes for at
    most twice the step's requests instead of every slot.
    """
    full = min(bucket_size, max_num_seqs)
    counts = []
    n = 1
    while n < full:
        counts.append(n)
        n *= 2
    return [*counts, full]


def _draft_user_inputs(
    model: api.ExportableTextOnlyLLM, bucket_size: int
) -> list[tuple[str, tuple[int, ...]]]:
    """`(name, shape)` of the int32 user inputs of `draft_bucket{B}`."""
    cfg = model.export_config
    inputs: list[tuple[str, tuple[int, ...]]] = [
        *_user_inputs(cfg, bucket_size, _req_dist_len(model)),
        (_LAST_TOKEN_INDICES, (cfg.max_num_seqs,)),
    ]
    spec = cfg.speculative_config or {}
    drafter = _DRAFTERS.get(spec.get("method", ""))
    draft_fn = getattr(model, drafter.draft_fn, None) if drafter is not None else None
    if callable(draft_fn):
        params = inspect.signature(draft_fn).parameters
        for name, shape in _extra_user_inputs(model):
            if (
                name == "mamba_state_indices" or _is_mamba_state_blocks_input(name)
            ) and name in params:
                inputs.append((name, shape))
    return inputs


@trace("export.draft_params")
def _draft_params(
    model: api.ExportableTextOnlyLLM,
    params: Mapping[str, Any],
    method: str,
    drafter: _Drafter,
) -> tuple[dict[str, Any], list[str]]:
    """The drafter's own weights, and every weight its draft function reads, in
    order.

    The own weights are the ones of `params`, the model's `abstract_params`,
    under the drafter's prefix (`mtp.` for an MTP layer). The target weights the
    draft shares (embedding, LM head) are read off its graph: the smallest
    bucket is lowered once with every candidate, as for the forward. A shared
    weight binds the target's slot, so the artifact stores it once.
    """
    for fn in (drafter.states_fn, drafter.draft_fn):
        if not callable(getattr(model, fn, None)):
            raise ValueError(
                f"speculative_config method {method!r} needs a model with {fn}()"
            )
    own = {n: s for n, s in params.items() if n.startswith(drafter.param_prefix)}
    if not own:
        raise ValueError(
            f"speculative_config method {method!r} needs the drafter's weights "
            f"among abstract_params(), but it has no {drafter.param_prefix!r} "
            "parameters"
        )
    cfg = model.export_config
    names = [n for n in params if n not in own] + list(own)
    norm_params = _norm_params(params)
    state_specs = list(getattr(model, drafter.states_fn)())
    read: set[int] = set()
    num_user = 0
    case_fn = getattr(model, "draft_case_variants", None)
    for bucket in dict.fromkeys((min(cfg.token_buckets), max(cfg.token_buckets))):
        user_inputs = _draft_user_inputs(model, bucket)
        num_user = len(user_inputs)
        case_spec = case_fn(bucket) if callable(case_fn) else None
        targets = case_spec[1] if case_spec is not None else [model]
        for target in targets:
            mlir_text = tpu_lowering.lower_torch_draft_to_mlir(
                target,
                draft_fn=drafter.draft_fn,
                user_inputs=user_inputs,
                weight_names=names,
                params_map=norm_params,
                state_specs=state_specs,
                intermediates=_draft_intermediates(model, drafter, bucket),
                bucket_size=bucket,
            )
            read |= _main_args_read(mlir_text)
    names = [n for i, n in enumerate(names) if num_user + i in read]
    return {n: own[n] for n in names if n in own}, names


def _export_text_only_llm_functions(
    model: api.ExportableTextOnlyLLM,
    params_map: Mapping[str, Any],
    layouts: Mapping[str, _TensorLayout],
    weight_slots: Mapping[str, int],
    output_dir: str,
    *,
    constants: frozenset[str] = frozenset(),
    subdir: str = "subgraphs",
    draft_weight_names: Sequence[str] = (),
    draft_own: frozenset[str] = frozenset(),
    debug_taps: _DebugTaps | None = None,
) -> dict[str, dict[str, Any]]:
    """Lowers `forward`, `compute_logits`, the samplers and, with a drafter,
    `draft` across all buckets, plus `debug_taps`' variants of `forward`
    and `draft` for the smallest bucket."""
    cfg: api.TextOnlyLLMExportConfig = model.export_config
    act_dtype_str = tpu_lowering.dtype_name(cfg.dtype)
    tp_size = cfg.tensor_parallel_size
    axis_sizes = _axis_sizes(cfg)

    target_dir = os.path.join(output_dir, subdir) if subdir else output_dir
    os.makedirs(target_dir, exist_ok=True)

    lm_head_name = _lm_head_name(params_map)
    forward_names = [
        n for n in params_map if n != lm_head_name and n not in draft_own
    ] or list(params_map)
    lm_head_spec = params_map[lm_head_name]
    lm_head_entry = _weight_input_entry(
        lm_head_name,
        lm_head_spec,
        layouts[lm_head_name],
        arg_index=1,
        slot=weight_slots[lm_head_name],
        buffer_donor=False,
    )
    state_specs = _state_specs(model)
    state_shardings = [
        _state_sharding(s.shape, tp_size) if s.sharding is None else list(s.sharding)
        for s in state_specs
    ]
    state_entries = [
        (_global_shape(s.shape, sharding, axis_sizes), sharding, s.dtype)
        for s, sharding in zip(state_specs, state_shardings, strict=True)
    ]
    extra_inputs = _extra_user_inputs(model)
    extra_outputs = _forward_extra_outputs(model)

    num_fwd_weights = len(forward_names)
    state_start = _NUM_USER_INPUTS + num_fwd_weights

    lowered = _lowered_params(params_map, layouts)
    reshapes = _weight_reshapes(layouts)

    forward_variants: dict[str, Any] = {}
    for b_idx, bucket_size in enumerate(cfg.token_buckets):
        user_inputs = _user_inputs(
            cfg, bucket_size, _req_dist_len(model), _block_tables_name(model)
        )
        case_fn = getattr(model, "forward_case_variants", None)
        case_spec = case_fn(bucket_size) if callable(case_fn) else None
        if case_spec is not None:
            selector_fn, branch_models = case_spec
            branch_mlirs = [
                tpu_lowering.lower_torch_forward_to_mlir(
                    branch_model,
                    user_inputs=user_inputs,
                    forward_names=forward_names,
                    params_map=lowered,
                    state_specs=state_specs,
                    bucket_size=bucket_size,
                    weight_reshapes=reshapes,
                    trailing_user_inputs=extra_inputs,
                )
                for branch_model in branch_models
            ]
            # Selector takes the user inputs + trailing user inputs only.
            sel_specs = [
                api.ShapeDtypeStruct((s,) if isinstance(s, int) else tuple(s), "i32")
                for _, s in user_inputs
            ]
            sel_mlir = tpu_lowering.lower_torch_callable_to_mlir(
                selector_fn,
                sel_specs,
                module_name=f"forward_bucket{bucket_size}_selector",
            )
            fwd_mlir = case_compose.compose_by_selector(
                branch_mlirs,
                sel_mlir,
                selector_args=tuple(range(len(user_inputs))),
            )
            fwd_mlir = re.sub(
                r"^module @[\w.$-]+",
                f"module @forward_bucket{bucket_size}",
                fwd_mlir,
                count=1,
                flags=re.M,
            )
        else:
            fwd_mlir = tpu_lowering.lower_torch_forward_to_mlir(
                model,
                user_inputs=user_inputs,
                forward_names=forward_names,
                params_map=lowered,
                state_specs=state_specs,
                bucket_size=bucket_size,
                weight_reshapes=reshapes,
                trailing_user_inputs=extra_inputs,
            )
        fwd_file = f"forward_bucket{bucket_size}.mlir"
        fwd_rel = f"{subdir}/{fwd_file}" if subdir else fwd_file
        with open(os.path.join(target_dir, fwd_file), "w") as f:
            f.write(fwd_mlir)
        if debug_taps is not None and debug_taps.forward and b_idx == 0:
            tap_names: list[str] = []
            debug_mlir = tpu_lowering.lower_torch_forward_to_mlir(
                model,
                user_inputs=user_inputs,
                forward_names=forward_names,
                params_map=lowered,
                state_specs=state_specs,
                bucket_size=bucket_size,
                weight_reshapes=reshapes,
                trailing_user_inputs=extra_inputs,
                taps=debug_taps.forward,
                tap_names=tap_names,
            )
            debug_taps.write(
                "forward",
                bucket_size,
                debug_mlir,
                tap_names,
                len(state_specs) + 1 + len(extra_outputs),
            )

        fwd_inputs: list[dict[str, Any]] = [
            _io_entry(
                arg_index=k,
                index=k,
                name=u_name,
                shape=u_shape,
                dtype="i32",
                argument_type="user_io",
            )
            for k, (u_name, u_shape) in enumerate(user_inputs)
        ]
        for w_i, w_name in enumerate(forward_names):
            fwd_inputs.append(
                _weight_input_entry(
                    w_name,
                    params_map[w_name],
                    layouts[w_name],
                    arg_index=_NUM_USER_INPUTS + w_i,
                    slot=weight_slots[w_name],
                    buffer_donor=False,
                    constant=w_name in constants,
                )
            )
        for s_i, (s_shape, s_sharding, s_dtype) in enumerate(state_entries):
            fwd_inputs.append(
                _io_entry(
                    arg_index=state_start + s_i,
                    index=s_i,
                    name=f"kv_cache_layer_{s_i}",
                    shape=s_shape,
                    dtype=s_dtype,
                    argument_type="state",
                    sharding=s_sharding,
                    buffer_donor=True,
                )
            )
        extra_start = state_start + len(state_entries)
        for e_i, (e_name, e_shape) in enumerate(extra_inputs):
            fwd_inputs.append(
                _io_entry(
                    arg_index=extra_start + e_i,
                    index=extra_start + e_i,
                    name=e_name,
                    shape=e_shape,
                    dtype="i32",
                    argument_type="user_io",
                )
            )

        fwd_outputs: list[dict[str, Any]] = [
            _io_entry(
                arg_index=s_i,
                index=s_i,
                name=f"kv_cache_out_layer_{s_i}",
                shape=s_shape,
                dtype=s_dtype,
                argument_type="state",
                sharding=s_sharding,
                is_input=False,
            )
            for s_i, (s_shape, s_sharding, s_dtype) in enumerate(state_entries)
        ]
        for o_i, (o_name, o_spec) in enumerate(
            _forward_intermediates(model, bucket_size).items()
        ):
            fwd_outputs.append(
                _io_entry(
                    arg_index=len(state_entries) + o_i,
                    index=0,
                    name=o_name,
                    shape=o_spec.shape,
                    dtype=o_spec.dtype,
                    argument_type="intermediate",
                    is_input=False,
                )
            )

        forward_variants[str(bucket_size)] = {
            "file_path": fwd_rel,
            "subgraph_index": b_idx,
            "compile_size": bucket_size,
            "inputs": fwd_inputs,
            "outputs": fwd_outputs,
        }

    logits_variants: dict[str, Any] = {}
    # Sampler function -> request bucket -> variant, as export_samplers names them.
    sampler_variants: dict[str, dict[str, Any]] = {}

    lm_head_struct = lowered[lm_head_name]

    for r_idx, req_size in enumerate(cfg.req_buckets):
        # 1. compute_logits_req{R}.mlir
        def _logits_entry(hidden_states: Any, lm_head_w: Any) -> Any:
            return model.compute_logits(hidden_states, lm_head_w)

        hidden_spec = api.ShapeDtypeStruct((req_size, cfg.hidden_size), act_dtype_str)
        logits_mlir = tpu_lowering.lower_torch_callable_to_mlir(
            _logits_entry,
            [hidden_spec, lm_head_struct],
            module_name=f"compute_logits_req{req_size}",
        )
        _, mlir_outs = validator.parse_mlir_main_signature(logits_mlir)
        if mlir_outs:
            logits_shape = tuple(int(d) for d in mlir_outs[0]["shape"])
            logits_dtype_str = tpu_lowering.dtype_name(mlir_outs[0]["dtype"])
        else:
            logits_shape = (req_size, cfg.vocab_size)
            logits_dtype_str = act_dtype_str

        logits_file = f"compute_logits_req{req_size}.mlir"
        logits_rel = f"{subdir}/{logits_file}" if subdir else logits_file
        with open(os.path.join(target_dir, logits_file), "w") as f:
            f.write(logits_mlir)

        # `compute_logits` gathers the vocabulary shards, so logits are replicated.
        logits_variants[str(req_size)] = {
            "file_path": logits_rel,
            "subgraph_index": r_idx,
            "compile_size": req_size,
            "inputs": [
                _io_entry(
                    arg_index=0,
                    index=0,
                    name="hidden_states",
                    shape=[req_size, cfg.hidden_size],
                    dtype=act_dtype_str,
                    argument_type="intermediate",
                ),
                lm_head_entry,
            ],
            "outputs": [
                _io_entry(
                    arg_index=0,
                    index=0,
                    name="logits",
                    shape=logits_shape,
                    dtype=logits_dtype_str,
                    # Stays on device: the samplers take it as an intermediate input.
                    argument_type="intermediate",
                    is_input=False,
                )
            ],
        }

        # 2. Samplers over the device-resident logits
        samplers = sampling.export_samplers(
            output_dir,
            r_idx,
            logits_shape,
            tpu_lowering.torch_dtype(logits_dtype_str),
            logits_dtype_str,
            cfg.max_model_len,
            subdir=subdir,
            topk_candidates=envs.TPU_SAMPLER_TOPK_CANDIDATES,
        )
        for function, variant in samplers.items():
            sampler_variants.setdefault(function, {})[str(req_size)] = variant

    functions: dict[str, dict[str, Any]] = {
        "forward": forward_variants,
        "compute_logits": logits_variants,
        **sampler_variants,
    }
    declared = _drafter(cfg)
    if draft_weight_names and declared is not None:
        functions["draft"] = _export_draft(
            model,
            declared[1],
            params_map,
            layouts,
            weight_slots,
            target_dir,
            subdir,
            draft_weight_names=draft_weight_names,
            first_state_index=len(state_entries),
            constants=constants,
            debug_taps=debug_taps,
        )
    return functions


def _export_draft(
    model: api.ExportableTextOnlyLLM,
    drafter: _Drafter,
    params_map: Mapping[str, Any],
    layouts: Mapping[str, _TensorLayout],
    weight_slots: Mapping[str, int],
    target_dir: str,
    subdir: str,
    *,
    draft_weight_names: Sequence[str],
    first_state_index: int,
    constants: frozenset[str],
    debug_taps: _DebugTaps | None = None,
) -> dict[str, Any]:
    """Lowers the drafter `draft_bucket{B}` for every forward bucket, and `debug_taps`'
    variant for the smallest.

    Inputs: the forward's user inputs with `input_ids` shifted by one token,
    `last_token_indices`, the weights the drafter reads (shared ones bound to
    the target's slots), its paged KV (states numbered after the target's, each
    donated) and the forward intermediates it reads (`hidden_states` for an MTP
    layer, `aux_hidden_states` for a DSpark draft model).
    Outputs: the updated states and `draft_tokens` `[max_num_seqs, k]`.

    A drafter reading the target's KV (`shared_states_fn`) takes those states
    instead: each is the forward's state of that index, under its name.
    """
    cfg: api.TextOnlyLLMExportConfig = model.export_config
    axis_sizes = _axis_sizes(cfg)
    k = int(cfg.speculative_config["num_speculative_tokens"])  # type: ignore[index]
    state_specs = list(getattr(model, drafter.states_fn)())
    shared_fn = (
        getattr(model, drafter.shared_states_fn, None)
        if drafter.shared_states_fn
        else None
    )
    shared = shared_fn() if callable(shared_fn) else None
    if shared is None:
        state_ids = [
            (first_state_index + s_i, f"{drafter.state_name}_layer_{s_i}")
            for s_i in range(len(state_specs))
        ]
    else:
        state_ids = [(i, f"kv_cache_layer_{i}") for i in shared]
    if len(state_ids) != len(state_specs):
        raise ValueError(
            f"the drafter reads {len(state_ids)} target states but declares "
            f"{len(state_specs)}"
        )
    state_entries = []
    for spec in state_specs:
        sharding = (
            _state_sharding(spec.shape, cfg.tensor_parallel_size)
            if spec.sharding is None
            else list(spec.sharding)
        )
        state_entries.append(
            (_global_shape(spec.shape, sharding, axis_sizes), sharding, spec.dtype)
        )
    lowered = _lowered_params(params_map, layouts)
    reshapes = _weight_reshapes(layouts)

    # A draft function taking `draft_slots` is lowered once per request count and
    # the variants are composed into one module (`draft_slot_counts`).
    slot_variants = (
        "draft_slots" in inspect.signature(getattr(model, drafter.draft_fn)).parameters
    )
    variants: dict[str, Any] = {}
    for b_idx, bucket_size in enumerate(cfg.token_buckets):
        user_inputs = _draft_user_inputs(model, bucket_size)
        intermediates = _draft_intermediates(model, drafter, bucket_size)
        lower = functools.partial(
            tpu_lowering.lower_torch_draft_to_mlir,
            model,
            draft_fn=drafter.draft_fn,
            user_inputs=user_inputs,
            weight_names=draft_weight_names,
            params_map=lowered,
            state_specs=state_specs,
            intermediates=intermediates,
            bucket_size=bucket_size,
            weight_reshapes=reshapes,
        )
        counts = draft_slot_counts(bucket_size, cfg.max_num_seqs)
        case_fn = getattr(model, "draft_case_variants", None)
        case_spec = case_fn(bucket_size) if callable(case_fn) else None
        if case_spec is not None:
            selector_fn, branch_models = case_spec
            branch_mlirs = [
                tpu_lowering.lower_torch_draft_to_mlir(
                    branch_model,
                    draft_fn=drafter.draft_fn,
                    user_inputs=user_inputs,
                    weight_names=draft_weight_names,
                    params_map=lowered,
                    state_specs=state_specs,
                    intermediates=intermediates,
                    bucket_size=bucket_size,
                    weight_reshapes=reshapes,
                )
                for branch_model in branch_models
            ]
            sel_specs = [
                api.ShapeDtypeStruct((s,) if isinstance(s, int) else tuple(s), "i32")
                for _, s in user_inputs
            ]
            sel_mlir = tpu_lowering.lower_torch_callable_to_mlir(
                selector_fn,
                sel_specs,
                module_name=f"draft_bucket{bucket_size}_selector",
            )
            mlir = case_compose.compose_by_selector(
                branch_mlirs,
                sel_mlir,
                selector_args=tuple(range(len(user_inputs))),
            )
            mlir = re.sub(
                r"^module @[\w.$-]+",
                f"module @draft_bucket{bucket_size}",
                mlir,
                count=1,
                flags=re.M,
            )
        elif not slot_variants:
            mlir = lower()
        elif len(counts) == 1:
            mlir = lower(draft_slots=counts[0])
        else:
            mlir = case_compose.compose_by_request_count(
                {n: lower(draft_slots=n) for n in counts},
                req_dist_arg=[n for n, _ in user_inputs].index("req_dist"),
            )
            # The module takes the plain name, not its largest variant's.
            mlir = re.sub(
                r"^module @[\w.$-]+",
                f"module @draft_bucket{bucket_size}",
                mlir,
                count=1,
                flags=re.M,
            )
        file = f"draft_bucket{bucket_size}.mlir"
        rel = f"{subdir}/{file}" if subdir else file
        with open(os.path.join(target_dir, file), "w") as f:
            f.write(mlir)
        if debug_taps is not None and debug_taps.draft and b_idx == 0:
            tap_names: list[str] = []
            debug_mlir = tpu_lowering.lower_torch_draft_to_mlir(
                model,
                draft_fn=drafter.draft_fn,
                user_inputs=user_inputs,
                weight_names=draft_weight_names,
                params_map=lowered,
                state_specs=state_specs,
                intermediates=intermediates,
                bucket_size=bucket_size,
                weight_reshapes=reshapes,
                taps=debug_taps.draft,
                tap_names=tap_names,
            )
            debug_taps.write(
                "draft", bucket_size, debug_mlir, tap_names, len(state_specs) + 1
            )

        inputs: list[dict[str, Any]] = [
            _io_entry(
                arg_index=i,
                index=i,
                name=name,
                shape=shape,
                dtype="i32",
                argument_type="user_io",
            )
            for i, (name, shape) in enumerate(user_inputs)
        ]
        weight_start = len(user_inputs)
        for w_i, w_name in enumerate(draft_weight_names):
            inputs.append(
                _weight_input_entry(
                    w_name,
                    params_map[w_name],
                    layouts[w_name],
                    arg_index=weight_start + w_i,
                    slot=weight_slots[w_name],
                    buffer_donor=False,
                    constant=w_name in constants,
                )
            )
        state_start = weight_start + len(draft_weight_names)
        for s_i, (s_shape, s_sharding, s_dtype) in enumerate(state_entries):
            inputs.append(
                _io_entry(
                    arg_index=state_start + s_i,
                    index=state_ids[s_i][0],
                    name=state_ids[s_i][1],
                    shape=s_shape,
                    dtype=s_dtype,
                    argument_type="state",
                    sharding=s_sharding,
                    buffer_donor=True,
                )
            )
        for i_i, (i_name, i_spec) in enumerate(intermediates):
            inputs.append(
                _io_entry(
                    arg_index=state_start + len(state_entries) + i_i,
                    index=0,
                    name=i_name,
                    shape=i_spec.shape,
                    dtype=i_spec.dtype,
                    argument_type="intermediate",
                )
            )
        outputs: list[dict[str, Any]] = [
            _io_entry(
                arg_index=s_i,
                index=state_ids[s_i][0],
                name=state_ids[s_i][1].replace("_layer_", "_out_layer_"),
                shape=s_shape,
                dtype=s_dtype,
                argument_type="state",
                sharding=s_sharding,
                is_input=False,
            )
            for s_i, (s_shape, s_sharding, s_dtype) in enumerate(state_entries)
        ]
        outputs.append(
            _io_entry(
                arg_index=len(state_entries),
                index=0,
                name="draft_tokens",
                shape=[cfg.max_num_seqs, k],
                dtype="i32",
                argument_type="user_io",
                is_input=False,
            )
        )
        variants[str(bucket_size)] = {
            "file_path": rel,
            "subgraph_index": b_idx,
            "compile_size": bucket_size,
            "inputs": inputs,
            "outputs": outputs,
        }
    return variants


# `serving_config` key, file name, and whether a checkpoint must have it, of each
# checkpoint file the artifact carries verbatim. The serving runtime requires the
# HuggingFace config files for every HTTP frontend.
_COPIED_HF_FILES = (
    ("generation_config", "generation_config.json", False),
    ("hf_config", "config.json", True),
    ("hf_tokenizer_config", "tokenizer_config.json", True),
)

# The checkpoint files export reads: `tokenizer.json` and `_COPIED_HF_FILES`.
HF_COMPANION_FILES = (
    "config.json",
    "tokenizer.json",
    "generation_config.json",
    "tokenizer_config.json",
)


def _emit_model_companion_files(
    cfg: api.TextOnlyLLMExportConfig, output_dir: str
) -> dict[str, Any]:
    """Copies companion files into the artifact; returns their `serving_config` entries.

    `tokenizer.json` (required unless a byte tokenizer is emitted), the HuggingFace
    `config.json` and `tokenizer_config.json` (required when exporting from a
    checkpoint), and `generation_config.json` and the chat template (as
    `chat_template.jinja`) when the checkpoint has them, are written and declared in
    `serving_config` by path; the runtime reads no other file. With the HuggingFace
    files the artifact directory also loads as a HuggingFace model directory, which
    a frontend reads for the model type and the tokenizer's special tokens.
    """
    serving_config: dict[str, Any] = {}

    tokenizer_written = False
    if cfg.hf_checkpoint_dir and os.path.isdir(cfg.hf_checkpoint_dir):
        src_tok = os.path.join(cfg.hf_checkpoint_dir, "tokenizer.json")
        if os.path.isfile(src_tok):
            shutil.copyfile(src_tok, os.path.join(output_dir, "tokenizer.json"))
            tokenizer_written = True

    if not tokenizer_written and cfg.emit_byte_tokenizer:
        vocab = {
            chr(i) if 33 <= i <= 126 else f"<0x{i:02x}>": i
            for i in range(cfg.vocab_size)
        }
        tokenizer_doc = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [],
            "normalizer": None,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": None,
            "decoder": None,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "<0x00>",
            },
        }
        with open(os.path.join(output_dir, "tokenizer.json"), "w") as f:
            json.dump(tokenizer_doc, f, indent=2)
        tokenizer_written = True

    if tokenizer_written:
        serving_config["tokenizer_config"] = {
            "source": {"TokenizerPath": {"path": "tokenizer.json"}}
        }
    else:
        # The serving runtime reads the tokenizer only from this record.
        raise FileNotFoundError(
            f"no tokenizer.json in the checkpoint directory "
            f"{cfg.hf_checkpoint_dir!r}; the serving artifact requires one"
        )

    if cfg.hf_checkpoint_dir and os.path.isdir(cfg.hf_checkpoint_dir):
        for key, name, required in _COPIED_HF_FILES:
            src = os.path.join(cfg.hf_checkpoint_dir, name)
            if os.path.isfile(src):
                shutil.copyfile(src, os.path.join(output_dir, name))
                serving_config[key] = {"path": name}
            elif required:
                raise FileNotFoundError(
                    f"no {name} in the checkpoint directory "
                    f"{cfg.hf_checkpoint_dir!r}; the serving artifact requires one"
                )

        chat_template = _hf_chat_template(cfg.hf_checkpoint_dir)
        if chat_template is not None:
            with open(os.path.join(output_dir, "chat_template.jinja"), "w") as f:
                f.write(chat_template)
            serving_config["chat_template"] = {"path": "chat_template.jinja"}

    return serving_config


def _hf_chat_template(hf_checkpoint_dir: str) -> str | None:
    """The checkpoint's chat template, as HuggingFace finds it.

    `chat_template.jinja` takes precedence over `tokenizer_config.json`'s
    `chat_template`, which is a template or a list of named templates (`default` is
    the one chat requests use).
    """
    jinja_path = os.path.join(hf_checkpoint_dir, "chat_template.jinja")
    if os.path.isfile(jinja_path):
        with open(jinja_path) as f:
            return f.read()
    config_path = os.path.join(hf_checkpoint_dir, "tokenizer_config.json")
    if not os.path.isfile(config_path):
        return None
    with open(config_path) as f:
        template = json.load(f).get("chat_template")
    if isinstance(template, list):
        named = {t.get("name"): t.get("template") for t in template}
        template = named.get("default")
    return template if isinstance(template, str) else None


@trace("export.export")
def export(
    model: api.ExportableTextOnlyLLM,
    output_dir: str,
    *,
    subdir: str = "subgraphs",
    debug_taps: Sequence[str] = (),
) -> None:
    """Exports an `ExportableTextOnlyLLM` to a serving artifact directory.

    Args:
        model: The model to export.
        output_dir: Artifact directory; created if missing.
        subdir: Subdirectory of `output_dir` for `.mlir` files (default `'subgraphs'`).
        debug_taps: Glob patterns of module names. For the smallest token bucket,
            `forward` and `draft` are also exported with the matching
            modules' outputs as extra results, under `assets.extra/debug/` with a
            `taps.json` manifest; the serving artifact itself is unchanged.
    """
    if not isinstance(model, api.ExportableTextOnlyLLM):
        raise TypeError(
            "model must implement the ExportableTextOnlyLLM protocol; "
            f"got {type(model).__name__}"
        )

    cfg = model.export_config
    if not isinstance(cfg, api.TextOnlyLLMExportConfig):
        raise TypeError(
            "model.export_config must be a TextOnlyLLMExportConfig; "
            f"got {type(cfg).__name__}"
        )

    taps = None
    if debug_taps:
        forward_taps, draft_taps = _debug_tap_modules(model, debug_taps)
        taps = _DebugTaps(forward_taps, draft_taps, output_dir)

    tp_size = cfg.tensor_parallel_size
    dp_size = cfg.data_parallel_size
    pp_size = cfg.pipeline_parallel_size
    all_params = model.abstract_params()
    if cfg.speculative_config:
        # Verify rows are some of a step's tokens.
        k = int(cfg.speculative_config["num_speculative_tokens"])
        rows = min(cfg.max_num_seqs * (k + 1), max(cfg.token_buckets))
        if max(cfg.req_buckets) < rows:
            raise ValueError(
                f"the largest request bucket ({max(cfg.req_buckets)}) is below the "
                f"{rows} LM-head rows a speculative step can take (max_num_seqs x "
                "(num_speculative_tokens + 1), within the largest token bucket); "
                "pass larger --req-buckets"
            )
    declared = _drafter(cfg)
    draft_prefix = declared[1].param_prefix if declared else None
    params_map = _params_read_by_forward(
        model,
        {
            n: s
            for n, s in all_params.items()
            if not (draft_prefix and n.startswith(draft_prefix))
        },
    )
    draft_own: dict[str, Any] = {}
    draft_weight_names: list[str] = []
    if declared is not None:
        draft_own, draft_weight_names = _draft_params(model, all_params, *declared)
        # Every weight the drafter reads needs a slot, a shared one the forward
        # does not read included.
        for name in draft_weight_names:
            params_map.setdefault(name, all_params[name])
    constant_names_fn = getattr(model, "constant_names", None)
    constants = frozenset(
        constant_names_fn() if callable(constant_names_fn) else ()
    ) & frozenset(params_map)
    layouts = _tensor_layouts(model, params_map, constants, _axis_sizes(cfg))

    os.makedirs(output_dir, exist_ok=True)

    abs_spec, weight_slots = _export_abstract_params(
        params_map, layouts, output_dir, constants=constants, subdir=subdir
    )

    functions_dict: dict[str, dict[str, Any]] = {
        "abstract_params": {
            "default": abs_spec,
        }
    }

    llm_funcs = _export_text_only_llm_functions(
        model,
        params_map,
        layouts,
        weight_slots,
        output_dir,
        constants=constants,
        subdir=subdir,
        draft_weight_names=draft_weight_names,
        draft_own=frozenset(draft_own),
        debug_taps=taps,
    )
    functions_dict.update(llm_funcs)
    if taps is not None:
        # Each debug variant takes its serving variant's inputs
        # (`metadata.json` `functions.<function>.<bucket>.inputs`).
        os.makedirs(os.path.join(output_dir, DEBUG_TAPS_DIR), exist_ok=True)
        with open(
            os.path.join(output_dir, DEBUG_TAPS_DIR, DEBUG_TAPS_MANIFEST), "w"
        ) as f:
            json.dump(
                {
                    "format_version": 1,
                    "mlir_shapes": _MLIR_SHAPES,
                    "functions": taps.functions,
                },
                f,
                indent=2,
            )
    # `serving_config` holds only what the runtime reads: the capacities the
    # executables were exported with, then the companion files. Token buckets are
    # the `functions.forward` variants and are not repeated here.
    serving_config = {
        "vocab_size": cfg.vocab_size,
        "eos_token_id": cfg.eos_token_id,
        "max_num_seqs": cfg.max_num_seqs,
        "max_num_pages": cfg.max_num_pages,
        "max_cu_seqs": cfg.max_cu_seqs,
        "block_size": cfg.block_size,
        "num_blocks": cfg.num_blocks,
        **_recurrent_serving_config(model),
        **_kv_cache_groups_serving_config(model),
        "max_model_len": cfg.max_model_len,
        "tensor_parallel_size": tp_size,
        "pipeline_parallel_size": pp_size,
        "data_parallel_size": dp_size,
        "attention_decode_query_size": _attention_decode_query_size(model),
        **_emit_model_companion_files(cfg, output_dir),
        # How a checkpoint of this artifact is stored (Zarr v2 arrays in OCDBT).
        "checkpoint_config": {"format": checkpoint.CHECKPOINT_FORMAT},
    }
    if cfg.hbm_reserve_bytes_per_device is not None:
        serving_config["hbm_reserve_bytes_per_device"] = (
            cfg.hbm_reserve_bytes_per_device
        )
    if cfg.speculative_config is not None:
        serving_config["speculative_config"] = cfg.speculative_config
    if cfg.additional_config:
        serving_config["additional_config"] = dict(cfg.additional_config)

    metadata_doc: dict[str, Any] = {
        "format_version": 2,
        "model_name": cfg.model_name,
        "target_tpu": cfg.target_tpu,
        "mlir_shapes": _MLIR_SHAPES,
        "mesh": {
            "mesh_shape": [dp_size, tp_size],
            "axis_names": list(_AXIS_NAMES),
        },
        "serving_config": serving_config,
        "compile_options": {
            "num_replicas": cfg.num_replicas,
            "num_partitions": cfg.num_partitions,
            "use_spmd_partitioning": cfg.use_spmd_partitioning,
        },
        "functions": functions_dict,
    }
    xla_options = _xla_option_overrides()
    compile_env_fn = getattr(model, "compile_env", None)
    if callable(compile_env_fn):
        xla_options = {**xla_options, **dict(compile_env_fn())}
    libtpu_args_fn = getattr(model, "libtpu_init_args", None)
    if callable(libtpu_args_fn):
        libtpu_args = [tok for raw in libtpu_args_fn() if (tok := str(raw).strip())]
        if libtpu_args:
            metadata_doc["libtpu_init_args"] = libtpu_args
        for token in libtpu_args:
            if not token.startswith("--xla_"):
                continue
            name, sep, value = token.removeprefix("--").partition("=")
            xla_options[name] = _option_value(value) if sep else True
    if xla_options:
        metadata_doc["compile_options"]["env_option_overrides"] = xla_options
    device_assignment_fn = getattr(model, "device_assignment", None)
    if callable(device_assignment_fn):
        assignment = device_assignment_fn()
        if assignment is not None:
            _validate_ep_mesh_order_for_export(assignment)
            metadata_doc["compile_options"]["device_assignment"] = [
                int(d) for d in assignment
            ]

    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata_doc, f, indent=2)

    validator.validate_exported_model_dir(output_dir)


def _validate_ep_mesh_order_for_export(
    device_assignment: Sequence[int] | None,
    ep_rank_order: Sequence[int] | None = None,
) -> None:
    """Fails fast when exported device_assignment conflicts with EP mesh order.

    On TPU7x hosts, PCI enumeration maps local ranks 0..7 to non-identity device
    IDs ``[0, 1, 4, 5, 6, 7, 2, 3]``. Exported modules with a rank-ordered
    ``compile_options.device_assignment`` address Pallas ``DeviceIdType.MESH``
    peers by XLA partition index (0..ep-1). If ``ep_rank_order()`` is permuted
    (``MOE_FUSED_EP_SORTED_GATHER=0``), ``adaptive_fused_moe`` writes device-id
    indices into ``_RANK_BUFFER`` and relabels experts for the ascending-id
    mesh, causing an 8-core ICI semaphore deadlock at runtime.
    """
    if device_assignment is None or len(device_assignment) <= 1:
        return
    if ep_rank_order is None:
        try:
            from vllm_torchtpu.distributed import ep_mesh

            ep_rank_order = ep_mesh.ep_rank_order()
        except Exception:
            return
    if ep_rank_order is None:
        return
    expected = tuple(range(len(ep_rank_order)))
    actual = tuple(int(r) for r in ep_rank_order)
    if actual != expected:
        raise RuntimeError(
            f"Exported module uses device_assignment={list(device_assignment)} "
            f"but ep_rank_order()={actual} != {expected}. Set "
            "MOE_FUSED_EP_SORTED_GATHER=1 so fused EP MoE kernels stay on the "
            "rank-ordered mesh matching compile_options.device_assignment."
        )
