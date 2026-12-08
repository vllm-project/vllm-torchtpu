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
"""Cross-stage exchange that fills each PP identity unit's decode-rank staging pages."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from . import pp_identity as ppi
from .pp_identity_staging import IDX, MLA

AXIS = "pp"
_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


def layer_index(name: str) -> int:
    match = _LAYER_RE.match(name)
    if match is None:
        raise ValueError(f"no layer index in {name}")
    return int(match.group(1))


@dataclasses.dataclass(frozen=True)
class ExchangePlan:
    """Which stage holds each decode cache, and its slot in that stage's stack."""

    stages: int
    stage_dcp: int
    page_tokens: int
    interleave: int
    chunk_pages: int
    mla: tuple[tuple[str, ...], ...]
    idx: tuple[tuple[str, ...], ...]

    @property
    def dst_dcp(self) -> int:
        return self.stages * self.stage_dcp

    @property
    def ratio(self) -> int:
        return self.dst_dcp // self.stage_dcp

    @property
    def src_chunk_pages(self) -> int:
        return self.ratio * self.chunk_pages

    @property
    def max_mla(self) -> int:
        return max(len(names) for names in self.mla)

    @property
    def max_idx(self) -> int:
        return max(1, max(len(names) for names in self.idx))


def build_plan(
    kinds: Mapping[str, str],
    stage_ranges: Sequence[tuple[int, int]],
    *,
    stage_dcp: int,
    page_tokens: int,
    interleave: int,
    chunk_pages: int,
) -> ExchangePlan:
    """Assigns every decode cache to the stage whose [start, end) holds its layer."""
    stages = len(stage_ranges)
    mla: list[list[str]] = [[] for _ in range(stages)]
    idx: list[list[str]] = [[] for _ in range(stages)]
    for name, kind in kinds.items():
        layer = layer_index(name)
        owners = [s for s, (lo, hi) in enumerate(stage_ranges) if lo <= layer < hi]
        if len(owners) != 1:
            raise ValueError(f"{name} is held by stages {owners}")
        (mla if kind == MLA else idx)[owners[0]].append(name)
    if chunk_pages <= 0 or page_tokens % interleave:
        raise ValueError("chunk_pages must be positive and interleave divide the page")
    return ExchangePlan(
        stages=stages,
        stage_dcp=stage_dcp,
        page_tokens=page_tokens,
        interleave=interleave,
        chunk_pages=chunk_pages,
        mla=tuple(tuple(sorted(n, key=layer_index)) for n in mla),
        idx=tuple(tuple(sorted(n, key=layer_index)) for n in idx),
    )


def num_chunks(plan: ExchangePlan, num_tokens: int) -> int:
    pages = ppi.request_pages(num_tokens, plan.page_tokens, plan.dst_dcp)
    return -(-pages // plan.chunk_pages)


def chunk_token_index(
    plan: ExchangePlan, num_tokens: int, stage_rank: int, chunk: int
) -> np.ndarray:
    """[stages, C * page] chunk source slot per target slot; the last row fills."""
    page = plan.page_tokens
    fill = plan.src_chunk_pages * page
    out = np.full((plan.stages, plan.chunk_pages * page), fill, dtype=np.int32)
    dst_lo = chunk * plan.chunk_pages * page
    src_lo = chunk * plan.src_chunk_pages * page
    for target in range(plan.stages):
        unit = ppi.emulated_unit(target, stage_rank, plan.stage_dcp)
        dst_pos, src_pos = ppi.decode_rank_token_map(
            num_tokens,
            interleave=plan.interleave,
            src_dcp=plan.stage_dcp,
            src_rank=stage_rank,
            dst_dcp=plan.dst_dcp,
            dst_rank=unit,
        )
        dst = dst_pos.numpy()
        src = src_pos.numpy()
        keep = (dst >= dst_lo) & (dst < dst_lo + plan.chunk_pages * page)
        rel_src = src[keep] - src_lo
        if rel_src.size and (rel_src.min() < 0 or rel_src.max() >= fill):
            raise ValueError("a chunk's tokens fall outside its source pages")
        out[target, dst[keep] - dst_lo] = rel_src
    return out


def chunk_source_blocks(
    plan: ExchangePlan, block_ids: Sequence[int], chunk: int
) -> tuple[list[int], int]:
    """The chunk's source blocks, padded by repeating block 0, and how many are real."""
    lo = chunk * plan.src_chunk_pages
    real = list(block_ids[lo : lo + plan.src_chunk_pages])
    if not real:
        raise ValueError(f"chunk {chunk} has no source pages")
    pad = [int(block_ids[0])] * (plan.src_chunk_pages - len(real))
    return [int(b) for b in real] + pad, len(real)


# ---------------------------------------------------------------------------
# Device program (JAX): repack every target unit's pages, then all-to-all.
# ---------------------------------------------------------------------------


def _jnp():
    import jax.numpy as jnp

    return jnp


def _rows_to_tokens(x, page_tokens):
    """[L, P, rows, words] -> [L, P * page, words_per_token]."""
    lay, pages = x.shape[0], x.shape[1]
    return x.reshape(lay, pages * page_tokens, -1)


def _lanes_to_tokens(x, page_tokens):
    """[L, P, a, b, page] -> [L, P * page, a * b]."""
    jnp = _jnp()
    lay, pages = x.shape[0], x.shape[1]
    moved = jnp.moveaxis(x, -1, 2)
    return moved.reshape(lay, pages * page_tokens, -1)


def _repack(tokens, index, stages, chunk_pages, page_tokens, page_shape, lanes):
    """Gathers each target's slots and lays them out as [stages, L, C, *page]."""
    jnp = _jnp()
    lay = tokens.shape[0]
    fill = jnp.zeros((lay, 1, tokens.shape[2]), tokens.dtype)
    padded = jnp.concatenate([tokens, fill], axis=1)
    picked = jnp.take(padded, index.reshape(-1), axis=1)
    picked = picked.reshape(lay, stages, chunk_pages, page_tokens, -1)
    if lanes:
        a, b, _ = page_shape
        pages = picked.reshape(lay, stages, chunk_pages, page_tokens, a, b)
        pages = jnp.moveaxis(pages, 3, -1)
    else:
        pages = picked.reshape(lay, stages, chunk_pages, *page_shape)
    return jnp.swapaxes(pages, 0, 1)


def exchange_body(
    plan: ExchangePlan, lead: int, positions: tuple[int, ...], nope, rope, idx, index
):
    """Per-device body under shard_map over AXIS; operands carry ``lead`` unit axes."""
    import jax

    page = plan.page_tokens
    c = plan.chunk_pages
    s = plan.stages
    index = index.reshape(index.shape[lead:])
    outs = []
    for x, lanes in ((nope, False), (rope, False), (idx, True)):
        x = x.reshape(x.shape[lead:])
        page_shape = tuple(x.shape[2:])
        tokens = _lanes_to_tokens(x, page) if lanes else _rows_to_tokens(x, page)
        packed = _repack(tokens, index, s, c, page, page_shape, lanes)
        # Mesh position p receives slot p; route by stage, then read back by stage.
        by_pos = packed[np.argsort(np.asarray(positions))]
        moved = jax.lax.all_to_all(by_pos, AXIS, 0, 0, tiled=True)
        moved = moved[np.asarray(positions)]
        outs.append(moved.reshape((1,) * lead + moved.shape))
    return tuple(outs)


def make_exchange_fn(plan: ExchangePlan, mesh, spec, lead: int = 1, positions=None):
    """The jitted exchange over ``mesh``; ``spec`` shards the ``lead`` unit axes."""
    import functools

    import jax
    from jax.experimental.shard_map import shard_map

    positions = tuple(range(plan.stages)) if positions is None else tuple(positions)
    body = functools.partial(exchange_body, plan, lead, positions)
    mapped = shard_map(
        body,
        mesh=mesh,
        in_specs=(spec,) * 4,
        out_specs=(spec,) * 3,
        check_rep=False,
    )
    return jax.jit(mapped)


def make_torch_exchange_op(plan: ExchangePlan):
    """Torch op running the exchange over this column's pipeline mesh (pp_shift's)."""
    import functools
    import inspect

    import jax
    from jax.experimental.shard_map import shard_map
    from jax.sharding import PartitionSpec
    from torch_tpu._internal.pallas import jax_op

    from vllm_torchtpu.distributed.mesh_utils import _get_tpu_global_device_id
    from vllm_torchtpu.distributed.pp_shift import get_or_create_pp_mesh, pp_positions

    mesh = get_or_create_pp_mesh()
    spec = PartitionSpec(AXIS)
    body = functools.partial(exchange_body, plan, 1, tuple(pp_positions()))

    def exchange(nope, rope, idx, index):
        return shard_map(
            body,
            mesh=mesh,
            in_specs=(spec,) * 4,
            out_specs=(spec,) * 3,
            check_rep=False,
        )(nope, rope, idx, index)

    exchange.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [
            inspect.Parameter(
                n, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
            )
            for n in ("nope", "rope", "idx", "index")
        ],
        return_annotation=tuple[jax.Array, jax.Array, jax.Array],
    )
    # Per-column, per-device program name, as pp_shift does for the hand-off.
    devices = "_".join(str(int(d.id)) for d in mesh.devices.flat)
    shape = f"l{plan.max_mla}i{plan.max_idx}c{plan.chunk_pages}p{plan.page_tokens}"
    tag = f"{shape}_dev{devices}_on{_get_tpu_global_device_id()}"
    exchange.__name__ = f"pp_identity_exchange_{tag}"
    return jax_op(
        f"vllm_torchtpu::pp_identity_exchange_{tag}",
        exchange,
        mesh=mesh,
        input_partition_specs=(spec,) * 4,
        output_partition_specs=(spec,) * 3,
    )


# ---------------------------------------------------------------------------
# Source stacks and staging scatter (torch, also used by the host fallback).
# ---------------------------------------------------------------------------


def _zeros_like_page(template: torch.Tensor, count: int) -> torch.Tensor:
    return torch.zeros(
        (count, *template.shape[1:]), dtype=template.dtype, device=template.device
    )


def source_stacks(
    plan: ExchangePlan,
    stage: int,
    caches: Mapping[str, Any],
    blocks: Sequence[int],
    idx_template: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """This stage's chunk pages stacked [L, P, *page] per class, padded to the plan."""
    index = torch.as_tensor(list(blocks), dtype=torch.int64)
    first = caches[plan.mla[stage][0]][0] if plan.mla[stage] else None
    if first is None:
        raise ValueError(f"stage {stage} holds no MLA layer")
    pages = len(blocks)
    index = index.to(first.device)

    def stack(tensors, count, template):
        rows = [t.index_select(0, index) for t in tensors]
        rows += [_zeros_like_page(template, pages)] * (count - len(rows))
        return torch.stack(rows)

    nope = stack([caches[n][0] for n in plan.mla[stage]], plan.max_mla, first)
    rope_t = caches[plan.mla[stage][0]][1]
    rope = stack([caches[n][1] for n in plan.mla[stage]], plan.max_mla, rope_t)
    idx_t = caches[plan.idx[stage][0]] if plan.idx[stage] else idx_template
    if idx_t is None:
        raise ValueError("no indexer page template")
    idx = stack([caches[n] for n in plan.idx[stage]], plan.max_idx, idx_t)
    return nope, rope, idx


def scatter_to_staging(
    plan: ExchangePlan,
    staging: Mapping[str, Any],
    received: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    staging_blocks: Sequence[int],
) -> None:
    """Writes [stages, L, C, *page] slices into the unit's staging blocks."""
    nope, rope, idx = received
    count = len(staging_blocks)
    if count > plan.chunk_pages:
        raise ValueError("more staging blocks than chunk pages")
    dst = torch.as_tensor(list(staging_blocks), dtype=torch.int64)
    for stage in range(plan.stages):
        for slot, name in enumerate(plan.mla[stage]):
            n, r = staging[name]
            n.index_copy_(0, dst.to(n.device), nope[stage, slot, :count].to(n.device))
            r.index_copy_(0, dst.to(r.device), rope[stage, slot, :count].to(r.device))
        for slot, name in enumerate(plan.idx[stage]):
            t = staging[name]
            t.index_copy_(0, dst.to(t.device), idx[stage, slot, :count].to(t.device))


def host_repack(
    plan: ExchangePlan,
    stacks: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    index: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch twin of the device repack: [stages, L, C, *page] per class."""
    page = plan.page_tokens
    outs = []
    idx_t = torch.as_tensor(index.reshape(-1), dtype=torch.int64)
    for x, lanes in zip(stacks, (False, False, True), strict=True):
        lay, pages = x.shape[0], x.shape[1]
        page_shape = tuple(x.shape[2:])
        if lanes:
            tokens = x.movedim(-1, 2).reshape(lay, pages * page, -1)
        else:
            tokens = x.reshape(lay, pages * page, -1)
        fill = torch.zeros((lay, 1, tokens.shape[2]), dtype=x.dtype, device=x.device)
        padded = torch.cat([tokens, fill], dim=1)
        picked = padded.index_select(1, idx_t.to(x.device))
        picked = picked.reshape(lay, plan.stages, plan.chunk_pages, page, -1)
        if lanes:
            a, b, _ = page_shape
            out = picked.reshape(lay, plan.stages, plan.chunk_pages, page, a, b)
            out = out.movedim(3, -1)
        else:
            out = picked.reshape(lay, plan.stages, plan.chunk_pages, *page_shape)
        outs.append(out.transpose(0, 1).contiguous())
    return tuple(outs)


def host_all_to_all(
    send: tuple[torch.Tensor, ...], group: Any
) -> tuple[torch.Tensor, ...]:
    """Host fallback of the device all-to-all over a CPU process group."""
    import torch.distributed as dist

    outs = []
    for x in send:
        cpu = x.detach().to("cpu").contiguous()
        out = torch.empty_like(cpu)
        dist.all_to_all_single(out, cpu, group=group)
        outs.append(out.to(x.device))
    return tuple(outs)


__all__ = [
    "AXIS",
    "IDX",
    "MLA",
    "ExchangePlan",
    "build_plan",
    "chunk_source_blocks",
    "chunk_token_index",
    "exchange_body",
    "host_all_to_all",
    "host_repack",
    "layer_index",
    "make_exchange_fn",
    "make_torch_exchange_op",
    "num_chunks",
    "scatter_to_staging",
    "source_stacks",
]
