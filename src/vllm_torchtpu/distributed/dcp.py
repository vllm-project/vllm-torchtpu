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
"""DCP (Decode Context Parallelism) process-group accessors.

Mirrors the role of distributed/pcp.py for PCP: a narrow, safe accessor
layer every call site shares, rather than each re-deriving group state
independently. The group layout the two axes have in common lives in
mesh_utils.py.

"""

from __future__ import annotations

import copy
from typing import Any

from vllm_torchtpu.distributed.dcp_architectures import (
    KV_HEAD_SPANNING_DCP_ARCHITECTURES,
)
from vllm_torchtpu.distributed.mesh_utils import CpGroupLayout, get_cp_group_layout
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The JAX mesh axis the DCP kernels shard the KV cache over.
DCP_AXIS_NAME = "dcp"
# The TP lanes DCP does not shard over. No kernel collects over it; it is
# there so the mesh spans the world, which torch_tpu requires of a Pallas
# kernel mesh.
DCP_LANE_AXIS_NAME = "dcp_lane"

# DCP builds its own mesh rather than going through Torchtpu-free helpers, so
# it keeps its own cache for the same reason pcp.py does: the key is the mesh
# shape and the group, not a device list.
_MESH_CACHE: dict[tuple, Any] = {}


def get_dcp_group() -> Any | None:
    """Return vLLM's DCP GroupCoordinator, or None if not initialized."""
    try:
        from vllm.distributed.parallel_state import get_dcp_group as _get_group

        return _get_group()
    except (AssertionError, ImportError):
        return None


def get_tp_group_or_none() -> Any | None:
    """Return vLLM's TP GroupCoordinator, or None if not initialized."""
    try:
        from vllm.distributed.parallel_state import get_tp_group as _get_group

        return _get_group()
    except (AssertionError, ImportError):
        return None


def get_dcp_rank() -> int:
    group = get_dcp_group()
    return 0 if group is None else int(group.rank_in_group)


def get_dcp_world_size() -> int:
    group = get_dcp_group()
    return 1 if group is None else int(group.world_size)


def get_dcp_group_layout() -> CpGroupLayout:
    """The DCP group's rank order and the TPU device each rank sits on."""
    return get_cp_group_layout(get_dcp_group())


def _validate_dcp_rank_alignment(group: Any, dcp_size: int) -> None:
    """Check DCP is the fastest-varying factor of the global rank.

    ``get_pallas_mesh`` numbers mesh positions by PyTorch rank, so a
    ``(lane, dcp)`` mesh only describes the DCP grouping when
    ``global_rank == lane * dcp_size + dcp_rank``. If it does not, the mesh
    still builds and the kernels still run -- they collect over the wrong
    partners, which is a wrong answer rather than an error.
    """
    import torch.distributed as dist

    rank = int(dist.get_rank())
    lane, dcp_rank = divmod(rank, dcp_size)
    expected = tuple(range(lane * dcp_size, (lane + 1) * dcp_size))
    actual = tuple(int(value) for value in group.ranks)
    if actual != expected or int(group.rank_in_group) != dcp_rank:
        raise RuntimeError(
            "DCP groups must be contiguous runs of ranks so the mesh's last "
            f"axis is the DCP axis: global rank {rank} with "
            f"dcp_size={dcp_size} expects ranks {expected} at position "
            f"{dcp_rank}, got {actual} at position {group.rank_in_group}."
        )


def _single_device_dcp_mesh(axis_names: tuple[str, str]) -> Any:
    """The mesh before distributed init: one device, both axes length 1."""
    import jax
    import numpy as np
    from jax.sharding import Mesh

    devices = np.asarray(jax.local_devices()[:1]).reshape(1, 1)
    return Mesh(devices, axis_names=axis_names)


def get_or_create_dcp_mesh(axis_name: str | None = None) -> Any:
    """Build the full-world ``(lane, DCP)`` mesh the DCP Pallas ops run on.

    torch_tpu requires a Pallas kernel's mesh to span the whole world, so the
    mesh carries a leading axis for the TP lanes DCP does not shard over. The
    kernels still collect only over `axis_name`, which gives one independent
    DCP group per lane. Under `dcp == tp` the shape is `(1, world)` and the
    device order is the one the single-axis builder used to produce.

    The axis name defaults to `DCP_AXIS_NAME`; the kernels take the same
    constant from here, so a caller that overrides it has to override it in
    both places or the mesh and the partition specs will not agree.
    """
    import torch.distributed as dist

    if axis_name is None:
        axis_name = DCP_AXIS_NAME
    axis_names = (DCP_LANE_AXIS_NAME, axis_name)
    group = get_dcp_group()
    if group is None or not dist.is_initialized():
        return _single_device_dcp_mesh(axis_names)

    dcp_size = int(group.world_size)
    world_size = int(dist.get_world_size())
    if dcp_size <= 0 or world_size % dcp_size:
        raise NotImplementedError(
            f"dcp_size={dcp_size} must divide the torch.distributed world of "
            f"{world_size}."
        )
    _validate_dcp_rank_alignment(group, dcp_size)

    shape = (world_size // dcp_size, dcp_size)
    ranks = tuple(int(value) for value in group.ranks)
    cache_key = (axis_names, shape, ranks)
    cached = _MESH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    from torch.tpu.pallas import get_pallas_mesh

    # No device array: get_pallas_mesh numbers mesh positions by PyTorch rank,
    # which is the binding torch_tpu#3522 guarantees.
    mesh = get_pallas_mesh(axis_names=axis_names, mesh_shape=shape)
    logger.info(
        "DCP device mesh | axes=%s shape=%s rank_in_group=%d ranks=%s",
        axis_names,
        shape,
        int(group.rank_in_group),
        ranks,
    )
    _MESH_CACHE[cache_key] = mesh
    return mesh


# Architectures whose attention runs DCP groups wider than a KV head's TP
# replicas (each rank then stores several KV heads for its share of the
# blocks). vLLM caps GQA DCP at tensor_parallel_size // num_kv_heads.
# The set lives in the framework-free `dcp_architectures` so model directories
# can fill it from their import-free `register()` in every process.
_KV_HEAD_SPANNING_DCP_ARCHITECTURES: set[str] = KV_HEAD_SPANNING_DCP_ARCHITECTURES


def register_kv_head_spanning_dcp_architectures(*architectures: str) -> None:
    """Declare that these architectures support DCP up to the TP size.

    `_patch_vllm_gqa_dcp_limit` (the "plugin_load" stage of
    `patch_registry.PATCHES`) then lets their DCP exceed vLLM's GQA cap.

    Stock vLLM still sizes and reads the KV cache with one KV head per rank
    (`ModelConfig.get_num_kv_heads`, `layers/adapter/cp_attention.py`), so the
    caller must own the attention kernel and the `KVCacheSpec` of every layer
    that uses the wider DCP group: each rank stores ``dcp // (tp //
    num_kv_heads)`` KV heads per page. A page then holds that many times the
    bytes, and a scheduler block holds ``block_size * dcp`` tokens, so the
    HBM held by a request's partly filled last block (the tail) grows too.
    """
    _KV_HEAD_SPANNING_DCP_ARCHITECTURES.update(architectures)


def dcp_group_spans_kv_heads(vllm_config: Any) -> bool:
    """Whether a registered architecture runs a DCP group wider than a KV
    head's TP replicas (`register_kv_head_spanning_dcp_architectures`).

    A stock attention kernel then reads one KV head per rank and would attend
    over another KV head's keys, so such a layer must use the model's own
    kernel.
    """
    # Read the configs before the empty-registry return so a caller that
    # passes a config without them fails the same way whether or not a model
    # directory registered an architecture earlier in the process.
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    if not _KV_HEAD_SPANNING_DCP_ARCHITECTURES:
        return False
    if model_config is None or model_config.use_mla:
        return False
    if not any(
        a in _KV_HEAD_SPANNING_DCP_ARCHITECTURES
        for a in (model_config.architectures or ())
    ):
        return False
    dcp = parallel_config.decode_context_parallel_size
    tp = parallel_config.tensor_parallel_size
    cap = tp // max(1, model_config.get_total_num_kv_heads())
    return cap >= 1 and dcp > cap


def _patch_vllm_gqa_dcp_limit() -> None:
    """Let registered GQA architectures run DCP wider than a KV head's
    replicas.

    `ModelConfig.verify_with_parallel_config` rejects GQA DCP beyond
    ``tensor_parallel_size // num_kv_heads``: a stock attention backend keeps
    one KV head per rank. For a registered architecture, the wider DCP must
    divide the TP size and be a multiple of that cap, so that each DCP group
    holds whole KV heads; vLLM's check then runs with DCP clamped to the cap,
    so its other checks still apply. The method only reads `parallel_config`,
    so running it on a shallow copy loses no writes. Unregistered
    architectures keep vLLM's check unchanged.
    """
    from vllm.config.model import ModelConfig

    if getattr(
        ModelConfig.verify_with_parallel_config, "_tpu_gqa_dcp_limit_patch", False
    ):
        return

    original = ModelConfig.verify_with_parallel_config

    def verify_with_parallel_config(self, parallel_config):
        dcp = parallel_config.decode_context_parallel_size
        if (
            dcp > 1
            and not self.use_mla
            and any(
                a in _KV_HEAD_SPANNING_DCP_ARCHITECTURES for a in self.architectures
            )
        ):
            tp = parallel_config.tensor_parallel_size
            num_kv_heads = self.get_total_num_kv_heads()
            cap = tp // max(1, num_kv_heads)
            if cap >= 1 and dcp > cap:
                if tp % dcp != 0 or dcp % cap != 0:
                    raise ValueError(
                        f"`--decode-context-parallel-size` ({dcp}) must divide "
                        f"`--tensor-parallel-size` ({tp}) and be a multiple of "
                        f"its replicas per KV head ({tp} // {num_kv_heads} = "
                        f"{cap}) for {self.architectures}, so that each DCP "
                        "group holds whole KV heads."
                    )
                logger.info_once(
                    "GQA DCP %d spans KV heads for %s (TP %d, %d KV heads); "
                    "vLLM's check runs with DCP %d.",
                    dcp,
                    ", ".join(self.architectures),
                    tp,
                    num_kv_heads,
                    cap,
                )
                clamped = copy.copy(parallel_config)
                clamped.decode_context_parallel_size = cap
                return original(self, clamped)
        return original(self, parallel_config)

    verify_with_parallel_config._tpu_gqa_dcp_limit_patch = True  # type: ignore[attr-defined]
    ModelConfig.verify_with_parallel_config = verify_with_parallel_config
    logger.info("Applied TPU patch: GQA DCP up to the TP size for registered models.")
