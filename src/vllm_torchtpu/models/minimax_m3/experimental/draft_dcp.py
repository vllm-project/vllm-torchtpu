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
"""The DSpark draft's DCP-sharded sliding-window attention, through the shared
drafter hook (`layers/adapter/draft_dcp_attention`, #3947). The served
reference built the same state in the shared attention backend
(`enable_sharded_draft_dcp` / `write_sharded_draft_kv` / the forward's
sharded branch); here it is the drafter's implementation object, which keeps
the reference's dict state (`impl.sharded_draft_dcp["ops"]` etc.) so the
moved cp_draft_attention code reads it unchanged."""

from typing import Any

import torch

from vllm_torchtpu.distributed.dcp import _validate_dcp_rank_alignment, get_dcp_group
from vllm_torchtpu.models.minimax_m3.experimental import cp_draft_attention

# additional_config key: "sharded" / "replicated" / "auto" (default: sharded
# under any DCP), as in the served reference.
DRAFT_KV_OVER_DCP_KEY = "draft_kv_over_dcp"

_KV_HEAD_GROUPS: dict[int, Any] = {}


def get_dcp_kv_head_group(head_ranks: int) -> Any | None:
    """The ``head_ranks`` consecutive ranks of this rank's DCP group holding
    its KV head, or None for one rank (the DCP group itself when it is one
    head's). Built once per size and collectively: every rank must first call
    this at the same point."""
    if head_ranks == 1:
        return None
    group = get_dcp_group()
    assert group is not None and int(group.world_size) % head_ranks == 0
    if head_ranks == int(group.world_size):
        return group
    if head_ranks not in _KV_HEAD_GROUPS:
        import torch.distributed as dist
        from vllm.distributed.parallel_state import (
            get_world_group,
            init_model_parallel_group,
        )

        # Rank r of the group sits at global rank lane * dcp + r.
        _validate_dcp_rank_alignment(group, int(group.world_size))
        world = get_world_group()
        size = int(world.world_size)
        _KV_HEAD_GROUPS[head_ranks] = init_model_parallel_group(
            [list(range(i, i + head_ranks)) for i in range(0, size, head_ranks)],
            world.local_rank,
            dist.get_backend(world.device_group),
            group_name=f"dcp_kv_head_{head_ranks}",
        )
    return _KV_HEAD_GROUPS[head_ranks]


class MiniMaxCpDraftAttention(dict):
    """`DraftDcpAttention` of one DSpark layer (`cp_draft_attention`)."""

    def __init__(
        self,
        layer: torch.nn.Module,
        attn_impl: Any,
        *,
        dcp: int,
        kv_head_replicas: int,
        max_query_len: int,
        uniform_blocks: bool = True,
    ) -> None:
        if attn_impl.sliding_window is None:
            raise NotImplementedError("sharded draft DCP needs a sliding-window layer")
        quantized = bool(attn_impl.kv_cache_quantized_dtype)
        k_scale = layer._k_scale_float if quantized else None
        v_scale = layer._v_scale_float if quantized else None
        head_ranks = min(dcp, kv_head_replicas)
        super().__init__(
            dcp=dcp,
            kv_head_replicas=kv_head_replicas,
            head_group=get_dcp_kv_head_group(head_ranks),
            k_scale=k_scale,
            v_scale=v_scale,
            # Built here, outside any compiled forward (see `build_ops`).
            ops=cp_draft_attention.build_ops(
                dcp=dcp,
                head_ranks=head_ranks,
                max_query_len=max_query_len,
                sliding_window=attn_impl.sliding_window,
                sm_scale=attn_impl.scale,
                causal=attn_impl.use_causal_mask,
                # pyrefly: ignore[bad-argument-type]
                k_scale=k_scale,
                # pyrefly: ignore[bad-argument-type]
                v_scale=v_scale,
                uniform_blocks=uniform_blocks,
            ),
        )
        self._impl = attn_impl

    def _args(self, layer: torch.nn.Module) -> dict[str, Any]:
        return dict(
            dcp_rank=layer.draft_dcp_rank,
            # Set by `cp_draft_attention.arm_pair_merge` (TPU_DRAFT_DCP_PAIR_MERGE).
            pair_meta=getattr(layer, "draft_pair_meta", None),
            **self,
        )

    def write(self, layer, key, value, kv_cache, attn_metadata) -> None:
        cp_draft_attention.write_with_dcp(
            key=key,
            value=value,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            dcp_rank=layer.draft_dcp_rank,
            ops=self["ops"],
        )

    def forward(self, layer, query, key, value, kv_cache, attn_metadata):
        impl = self._impl
        # As the reference backend: pad q/k/v out to the page width of the
        # pool the layer writes into (zeros change neither QK nor the kept V
        # columns).
        if kv_cache.ndim == 4:
            pool_head_dim = impl.head_size
        elif getattr(impl, "_pool_is_seq_along_lane", False):
            pool_head_dim = kv_cache.shape[-3] * kv_cache.shape[-2]
        else:
            pool_head_dim = kv_cache.shape[-1]
        if pool_head_dim > impl.head_size:
            pad_size = pool_head_dim - impl.head_size
            query = torch.nn.functional.pad(query, (0, pad_size))
            key = torch.nn.functional.pad(key, (0, pad_size))
            value = torch.nn.functional.pad(value, (0, pad_size))
        return cp_draft_attention.forward_with_dcp(
            query=query,
            key=key,
            value=value,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            **self._args(layer),
        )


def draft_kv_mode(vllm_config: Any) -> str:
    additional = getattr(vllm_config, "additional_config", None)
    mode = (additional if isinstance(additional, dict) else {}).get(
        DRAFT_KV_OVER_DCP_KEY, "auto"
    )
    if mode not in ("auto", "sharded", "replicated"):
        raise ValueError(
            f"additional_config.{DRAFT_KV_OVER_DCP_KEY} must be auto, sharded or "
            f"replicated, got {mode!r}"
        )
    return mode
