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
"""FX graph code normalization and fingerprinting for TPU peer-artifact replay."""

import hashlib
from typing import Any

import torch
import torch.fx as fx

from vllm_torchtpu.distributed.utils import _canonicalize_process_group_name
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# get_attr tensors up to this size are hashed by value; bigger ones, which are
# weights rather than constants, by dtype and shape.
_FINGERPRINT_MAX_NUMEL = 1 << 16

_GROUP_ARG_NAMES = frozenset({"group_name", "group"})

_SYMMETRIC_COLLECTIVE_SCHEMAS = frozenset(
    {
        "_c10d_functional::all_reduce",
        "_c10d_functional::all_reduce_",
        "_c10d_functional::all_reduce_coalesced",
        "_c10d_functional::all_reduce_coalesced_",
        "_c10d_functional::all_gather_into_tensor",
        "_c10d_functional::all_gather_into_tensor_out",
        "_c10d_functional::all_gather_into_tensor_coalesced",
        "_c10d_functional::reduce_scatter_tensor",
        "_c10d_functional::reduce_scatter_tensor_out",
        "_c10d_functional::reduce_scatter_tensor_coalesced",
        "_c10d_functional::all_to_all_single",
        "_c10d_functional_autograd::all_gather_into_tensor",
        "_c10d_functional_autograd::reduce_scatter_tensor",
        "_c10d_functional_autograd::all_to_all_single",
        "tpu::_all_gather_dim",
        "tpu::_reduce_scatter_dim",
        "vllm::all_reduce",
        "vllm::all_gather",
        "vllm::reduce_scatter",
        "vllm::patched_fused_scaled_matmul_reduce_scatter",
    }
)


def _node_schema(target: Any) -> Any | None:
    if isinstance(target, torch._ops.OpOverload):
        return target._schema
    if (
        isinstance(target, torch._ops.OpOverloadPacket)
        and "default" in target.overloads()
    ):
        return target.default._schema
    return None


def _normalized_module_code(
    module: fx.GraphModule,
    canonical_by_raw: dict[str, str] | None = None,
) -> str:
    """Return `module.code` with symmetric collective `group_name`s canonicalized.

    Only symmetric subgroup collectives in `_SYMMETRIC_COLLECTIVE_SCHEMAS` are
    canonicalized; rooted, point-to-point, or unlisted ops with a
    `group_name`/`group` string argument raise `ValueError` so
    `_graph_fingerprint` returns `None`.
    """
    saved: list[tuple[fx.Node, tuple[Any, ...], dict[str, Any]]] = []
    saved_types: list[tuple[fx.Node, Any]] = []
    if canonical_by_raw is None:
        canonical_by_raw = {}

    def _canonical(raw: str) -> str:
        token = canonical_by_raw.get(raw)
        if token is None:
            token = _canonicalize_process_group_name(raw, len(canonical_by_raw))
            canonical_by_raw[raw] = token
        return token

    try:
        for node in module.graph.nodes:
            # Normalize Tensor subclass placeholder annotations (FakeTensor in
            # CPU compile-only tracing vs Tensor/Parameter on live TPU) so the
            # same graph hashes identically across CPU precompile and TPU load.
            if (
                node.op == "placeholder"
                and isinstance(node.type, type)
                and node.type is not torch.Tensor
                and issubclass(node.type, torch.Tensor)
            ):
                saved_types.append((node, node.type))
                node.type = torch.Tensor
                continue
            if node.op != "call_function":
                continue
            schema = _node_schema(node.target)
            if schema is None:
                continue
            new_args: list[Any] | None = None
            new_kwargs: dict[str, Any] | None = None

            for idx, arg_spec in enumerate(schema.arguments):
                if arg_spec.name not in _GROUP_ARG_NAMES:
                    continue
                has_pos_str = idx < len(node.args) and isinstance(node.args[idx], str)
                val = node.kwargs.get(arg_spec.name)
                has_kw_str = isinstance(val, str)
                if not has_pos_str and not has_kw_str:
                    continue
                if schema.name not in _SYMMETRIC_COLLECTIVE_SCHEMAS:
                    raise ValueError(
                        f"Cannot canonicalize non-symmetric collective {schema.name!r}"
                    )
                if has_pos_str:
                    if new_args is None:
                        new_args = list(node.args)
                    new_args[idx] = _canonical(node.args[idx])
                if has_kw_str:
                    if new_kwargs is None:
                        new_kwargs = dict(node.kwargs)
                    new_kwargs[arg_spec.name] = _canonical(val)

            if new_args is not None or new_kwargs is not None:
                saved.append((node, node.args, node.kwargs))
                if new_args is not None:
                    node.args = tuple(new_args)
                if new_kwargs is not None:
                    node.kwargs = new_kwargs

        if not saved and not saved_types:
            return module.code
        return module.graph.python_code(root_module="self").src
    finally:
        for node, orig_type in saved_types:
            node.type = orig_type
        for node, orig_args, orig_kwargs in saved:
            node.args = orig_args
            node.kwargs = orig_kwargs


# Ops whose result depends on the calling rank even though the traced code is
# the same on every rank (vLLM's `sequence_parallel_chunk` calls this op, which
# keeps this rank's shard): a graph calling one is never replayed across ranks.
_RANK_DEPENDENT_SCHEMAS = frozenset({"vllm::sequence_parallel_chunk_impl"})
# Schema-name prefixes a model directory marks rank-dependent with
# `mark_rank_dependent`: its custom ops whose lowering depends on the calling
# rank although the traced call is the same on every rank (e.g. a JAX callable
# over the TP mesh specialised to the rank's mesh position).
_RANK_DEPENDENT_SCHEMA_PREFIXES: set[str] = set()


def mark_rank_dependent(schema_prefix: str) -> None:
    """Never replay across ranks a graph that calls an op whose schema name
    starts with `schema_prefix` (`"<namespace>::<name prefix>"`).

    `schema_prefix` must have a non-empty namespace and a non-empty name
    prefix around exactly one `::`; anything else raises ValueError.

    The registry is per process: every rank must call this, in every process
    that compiles (worker included), before the first compile of a graph that
    calls such an op, such as from the runner's `__init__` (like
    `tpu_compiler.register_compile_cache_key`). A rank that has not called it
    computes an unsalted fingerprint for the graph, so it could replay a
    peer's artifact, and it skips the compile agreement its peers enter.
    """
    namespace, sep, name_prefix = schema_prefix.partition("::")
    if not sep or not namespace or not name_prefix or "::" in name_prefix:
        raise ValueError(
            f"mark_rank_dependent takes a schema-name prefix "
            f"'<namespace>::<name prefix>', got {schema_prefix!r}"
        )
    _RANK_DEPENDENT_SCHEMA_PREFIXES.add(schema_prefix)


def _schema_is_rank_dependent(name: str) -> bool:
    return name in _RANK_DEPENDENT_SCHEMAS or any(
        name.startswith(prefix) for prefix in _RANK_DEPENDENT_SCHEMA_PREFIXES
    )


def _rank_salt(module: fx.GraphModule) -> str:
    """The rank, if a call node of `module` runs a rank-dependent op; else ""."""
    for node in module.graph.nodes:
        if node.op != "call_function":
            continue
        schema = _node_schema(node.target)
        if schema is not None and _schema_is_rank_dependent(schema.name):
            break
    else:
        return ""
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    return f"\nrank-dependent:{rank}"


def graph_is_rank_dependent(graph: fx.GraphModule) -> bool:
    """Whether `graph` (or a submodule) calls a rank-dependent op: its
    fingerprint is salted with the rank, so no peer ever replays its artifacts
    and waiting for a peer's is pointless."""
    return any(
        _rank_salt(module)
        for _, module in graph.named_modules()
        if isinstance(module, fx.GraphModule)
    )


def _graph_fingerprint(graph: fx.GraphModule) -> str | None:
    """Hash of the code of `graph` and its submodules and of their constants.

    Two ranks with the same fingerprint traced the same program, so either can
    replay the other's artifact. A rank-dependent value baked into the graph,
    e.g. a Python int from `rank_in_group`, changes the code and so the hash;
    a call to a rank-dependent op (`_RANK_DEPENDENT_SCHEMAS`, or a prefix passed to
    `mark_rank_dependent`) salts it with the rank.
    Rank-local `c10d` `group_name` identifiers on symmetric subgroup collectives
    are canonicalized via `_normalized_module_code` because TorchTPU lowers
    symmetric subgroup collectives into global SPMD HLO covering all partitions.
    None if the graph cannot be hashed (including when a group cannot be
    resolved or a non-symmetric collective is present); its artifact is then
    only replayed by the rank that saved it.
    """
    try:
        h = hashlib.sha256()
        canonical_by_raw: dict[str, str] = {}
        for name, module in graph.named_modules():
            if not isinstance(module, fx.GraphModule):
                continue
            code = _normalized_module_code(module, canonical_by_raw)
            h.update(f"{name}\n{code}{_rank_salt(module)}".encode())
            for node in module.graph.nodes:
                if node.op != "get_attr":
                    continue
                value = module
                for atom in str(node.target).split("."):
                    value = getattr(value, atom)
                h.update(str(node.target).encode())
                if not isinstance(value, torch.Tensor):
                    h.update(type(value).__qualname__.encode())
                    continue
                h.update(f"{value.dtype}{tuple(value.shape)}".encode())
                if value.numel() <= _FINGERPRINT_MAX_NUMEL:
                    flat = value.detach().to("cpu").contiguous().reshape(-1)
                    h.update(flat.view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    except Exception as e:
        logger.warning("[TpuCompilerAdaptor] Could not fingerprint graph: %s", e)
        return None
