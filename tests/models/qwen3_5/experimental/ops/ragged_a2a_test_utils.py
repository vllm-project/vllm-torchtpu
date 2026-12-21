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
"""Which exchange a ragged all-to-all run with capacity sizes returns, the
capacity checks its programs make, NaN rows that show at runtime which
exchange a run's result came from, and the fused expert kernels of each
exchange in a lowered program."""

import re

import jax.numpy as jnp

from vllm_torchtpu.models.qwen3_5.experimental.ops import ragged_a2a_core as ram
from vllm_torchtpu.models.qwen3_5.experimental.ops.exchange_gmm import (
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import (
    CAPACITY_EXCHANGE_COLLECTIVE_ID,
    FULL_EXCHANGE_COLLECTIVE_ID,
    _capacity_overflow,
    exchange_capacity,
)

# The collective ids of the fused expert kernels in a lowered program.
SCATTER_KERNEL_ID = re.compile(r"gmm_v2_mlp_scatter-[A-Za-z0-9_\-]*?-c(\d+)\b")


def capacity_branch(
    ids,
    *,
    dp_size,
    tp_size,
    num_tokens,
    topk,
    local_num_experts,
    capacity_factor,
    route_factor,
):
    """``(rows, routes, branch)``: the capacity exchange's sizes and the
    exchange whose result a run with them returns for the routing ``ids``
    (the ranks' [S, K] routing stacked rank-major), sized as the tests' runs
    size it (SparseCore, the one-hot threshold of the step's routes): "full"
    (the sizes hold every token slot), "overflow" (the full-size exchange
    after the capacity one overflows) or "capacity"."""
    rows, routes = exchange_capacity(
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=local_num_experts,
        factor=capacity_factor,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(
            dp_size * num_tokens * topk
        ),
        use_sparse_core=True,
        route_factor=route_factor,
    )
    if rows >= dp_size * num_tokens:
        return rows, routes, "full"
    # The TP ranks of an engine hold the same routing.
    overflow = _capacity_overflow(
        ids.reshape(dp_size, tp_size, num_tokens, topk)[:, 0],
        tp_size=tp_size,
        local_num_experts=local_num_experts,
        rows=rows,
        routes=routes,
    )
    return rows, routes, "overflow" if bool(overflow) else "capacity"


def capacity_checks(monkeypatch):
    """The ``(rows, routes)`` of every capacity check that the programs
    traced from here on make."""
    sizes = []
    real = ram._capacity_overflow

    def check(gathered_ids, **kwargs):
        sizes.append((kwargs["rows"], kwargs["routes"]))
        return real(gathered_ids, **kwargs)

    monkeypatch.setattr(ram, "_capacity_overflow", check)
    return sizes


def poison_exchange(monkeypatch, exchange):
    """Makes the ``exchange`` ("full" or "capacity") of the programs traced
    from here on return NaN rows, after running it as before: a run whose
    result came from it is NaN everywhere."""
    name = {"full": "_full_exchange", "capacity": "_capacity_exchange"}[exchange]
    real = getattr(ram, name)

    def poisoned(*args, **kwargs):
        return real(*args, **kwargs) + jnp.nan

    monkeypatch.setattr(ram, name, poisoned)


def poison_other_exchange(monkeypatch, branch):
    """`poison_exchange` of the exchange whose result a run that takes
    ``branch`` (as `capacity_branch` names it) must not return: the
    full-size one for "capacity", else the capacity one. The result of such
    a run is finite only if the program took ``branch``."""
    poison_exchange(monkeypatch, "full" if branch == "capacity" else "capacity")


def exchange_collective_id(branch):
    """The collective id of the fused expert kernel of the exchange whose
    result a run that takes ``branch`` (as `capacity_branch` names it)
    returns."""
    if branch == "capacity":
        return CAPACITY_EXCHANGE_COLLECTIVE_ID
    return FULL_EXCHANGE_COLLECTIVE_ID


def scatter_kernel(collective_id=None, *, bucket_ms=None, stage_slots=None, tail=False):
    """A fused expert kernel (`gmm_v2_mlp_scatter`) in a lowered program, by
    its name: on ``collective_id`` (any where None), with the row buckets
    ``bucket_ms`` (its matmuls' row counts, ascending, the last its row tile)
    and ``stage_slots`` row stage slots where given, and with the owner tail
    (the name's last suffix) with ``tail``."""
    bm = r"\d+(?:_\d+)*" if bucket_ms is None else "_".join(map(str, bucket_ms))
    slots = r"\d+" if stage_slots is None else str(stage_slots)
    cid = r"\d+" if collective_id is None else str(collective_id)
    # The suffixes after the collective id: landing rows (-wr), the rows sent
    # at entry (-x), fp8 combine rows (-f8c), then the owner tail (-t).
    end = r"(?:-[a-z0-9]+)*-t\b" if tail else r"\b"
    return re.compile(
        rf"gmm_v2_mlp_scatter-[A-Za-z0-9_\-]*?-bm_{bm}-p_\d+-s{slots}-c{cid}{end}"
    )
