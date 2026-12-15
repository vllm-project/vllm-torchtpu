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
"""Decode DP step plan: which rank owns which request and step row.

With decode DP attention (`decode_dp_attention`: additional_config
``kv_rank_partitions`` = TP size, DCP 1) each request's whole KV lives on
one rank of the TP group, its *owner*: the
engine sees ``group`` times one rank's pages, and block ``b`` is page ``b %
pages_per_rank`` of rank ``b // pages_per_rank`` (every block of a request
comes from its owner's range). The residual stream of a step is then held
owner-major: rank ``o`` holds ``cap = num_tokens // group`` row slots, its
requests' rows in step order followed by padding.

`plan` derives, once per step and for every rank alike (it only reads the
replicated step metadata):

- ``owner [S]``: each request slot's owner, ``-1`` for an empty slot;
- ``row_src [group * cap]``: the step row each owner-major slot holds
  (``num_tokens`` = a padding slot, reads a zero row);
- ``row_dst [num_tokens]``: the owner-major slot of each step row
  (``group * cap`` for a row past the step's requests);
- per owner, the local attention metadata of its requests in step order:
  ``seq_lens [group, S_r]``, ``block_tables [group, S_r * P]`` (page ids in
  the owner's cache), ``query_start_loc [group, S_r + 1]`` (rows within the
  owner's slots), ``distribution [group, 3]`` (the step's distribution
  classes counted over the owner's requests), ``counts [group]``.

``S_r = min(S, cap)``: every request has at least one row. A step whose
busiest owner has more than ``cap`` rows cannot be laid out; the runner
pads such steps to ``group * max rows per owner`` (`padded_rows`), so in a
served step it does not happen (rows past ``cap`` would be dropped).
"""

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The engine knob that turns decode DP attention on: the block pool split per
# rank (`core.partitioned_block_pool`), read by the worker, scheduler and here.
CONFIG_KEY = "kv_rank_partitions"

# Set once a layer is built with decode DP attention (`set_active`): kernels
# that pick a lowering at trace time read it (`active`).
_ACTIVE = False

# Levers that do not apply under decode DP attention: the DP path ignores
# them (DCP-group kernels are not built at DCP 1; the layer-fused TP
# all-reduce, mega-MoE and sequence-parallel paths are refused or skipped;
# the widening plan is dropped for the replicated qkv_proj / o_proj).
IGNORED_ENVS: dict[str, str] = {
    "TPU_MINIMAX_M3_DECODE_GLUE_K25": "DCP glue; inert under DP",
    "TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS": "DCP group only",
    "TPU_MINIMAX_M3_DCP_HEADS_MERGE_RH_MAX_TOKENS": "DCP group only",
    "TPU_MINIMAX_M3_DCP_HEADS_MERGE_RH_I8_MIN_TOKENS": "DCP group only",
    "TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS": "DCP group only",
    "TPU_MINIMAX_M3_DCP_FUSED_COMMS": "DCP group only",
    "TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS": "DCP group only",
    "TPU_MINIMAX_M3_DCP4_FUSED_DECODE_MAX_TOKENS": "DCP group only",
    "TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS": "DCP group only",
    "TPU_MINIMAX_M3_DCP_QCAND_GATHER_MAX_TOKENS": "DCP group only",
    "TPU_MINIMAX_M3_DCP_MERGE_A2A_MAX_TOKENS": "DCP group only",
    "TPU_MINIMAX_M3_DCP_KV_OWNER_WRITE": "DCP group only",
    "TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS": "DCP group only",
    "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER": "DCP group only",
    "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS": "DCP group only",
    "TPU_MINIMAX_M3_KV4_SHARED_SCALES": "needs DCP > 1; one scale page per layer",
    "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR": "fuses per-layer TP all-reduces; not armed",
    "TPU_MINIMAX_M3_AR_NORM_MAX_ROWS": "fuses per-layer TP all-reduces; not armed",
    "TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS": "fuses the o_proj all-reduce; not armed",
    "TPU_MINIMAX_M3_SP_MIN_TOKENS": "sequence parallelism; off under DP",
    "TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS": "sequence parallelism; not armed",
    "TPU_MINIMAX_M3_FP8_CAST_NORM": "TP layer path only",
    "TPU_MINIMAX_M3_FP8_WIDEN_LINEARS": "dropped for the replicated qkv_proj/o_proj",
}

# Levers that would change the DP layer's FFN output path: refused at init.
FATAL_ENVS: dict[str, str] = {
    "TPU_MINIMAX_M3_SHARED_IN_COMBINE": (
        "the shared expert inside the TensorCore combine would take over the "
        "DP layer's unreduced FFN output (untested); unset it"
    ),
}

# A fatal lever that only applies from a step size on: inert (logged, not
# refused) when that size exceeds the engine's largest step.
FATAL_MIN_TOKENS: dict[str, str] = {
    "TPU_MINIMAX_M3_SHARED_IN_COMBINE": "TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS",
}


def partitions(vllm_config: Any) -> int:
    """``additional_config["kv_rank_partitions"]`` (0 when unset)."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    if not isinstance(extra, Mapping):
        return 0
    return int(extra.get(CONFIG_KEY, 0) or 0)


def decode_dp_attention(vllm_config: Any) -> bool:
    """Whether MiniMax M3 runs decode DP attention: on iff
    ``additional_config["kv_rank_partitions"] > 1`` (request-owned KV). It
    needs ``kv_rank_partitions`` equal to the tensor parallel size, DCP 1
    and PP 1; anything else raises."""
    parts = partitions(vllm_config)
    if parts <= 1:
        return False
    parallel = vllm_config.parallel_config
    tp = int(parallel.tensor_parallel_size)
    dcp = int(getattr(parallel, "decode_context_parallel_size", 1) or 1)
    pp = int(getattr(parallel, "pipeline_parallel_size", 1) or 1)
    if parts != tp or dcp != 1 or pp != 1:
        raise ValueError(
            "MiniMax M3 decode DP attention (additional_config "
            f"{CONFIG_KEY}={parts}) needs {CONFIG_KEY} == "
            "--tensor-parallel-size, --decode-context-parallel-size 1 and "
            f"--pipeline-parallel-size 1; got tp={tp}, dcp={dcp}, pp={pp}."
        )
    return True


def set_active() -> None:
    """Mark decode DP attention on in this process (`active`)."""
    global _ACTIVE
    _ACTIVE = True


def active() -> bool:
    """Whether a layer of this process runs decode DP attention: 16 query
    heads per KV head on every rank, DCP 1 (read by kernels at trace time)."""
    return _ACTIVE


def check_envs(max_step_tokens: int = 0) -> None:
    """Refuse `FATAL_ENVS` and log the set `IGNORED_ENVS` (model init).
    ``max_step_tokens`` (> 0, the engine's max_num_batched_tokens): a fatal
    lever whose `FATAL_MIN_TOKENS` threshold is above it never applies, so it
    is only logged (e.g. the stack's shared-in-combine default at 4096 rows
    on a 512-token decode)."""
    from vllm_torchtpu import envs

    def is_set(name: str) -> bool:
        try:
            value = getattr(envs, name)
        except AttributeError:
            return False
        return bool(value) and str(value).strip() not in ("", "0")

    def inert(name: str) -> bool:
        threshold = FATAL_MIN_TOKENS.get(name)
        return (
            threshold is not None
            and max_step_tokens > 0
            and int(getattr(envs, threshold)) > max_step_tokens
        )

    fatal = [
        f"{name} ({why})"
        for name, why in FATAL_ENVS.items()
        if is_set(name) and not inert(name)
    ]
    if fatal:
        raise ValueError(
            "MiniMax M3 decode DP attention (kv_rank_partitions) does not "
            "combine with: " + "; ".join(fatal)
        )
    ignored = [f"{name} ({why})" for name, why in IGNORED_ENVS.items() if is_set(name)]
    ignored += [
        f"{name} (its {FATAL_MIN_TOKENS[name]} is above the {max_step_tokens}-token step)"
        for name in FATAL_ENVS
        if is_set(name) and inert(name)
    ]
    if ignored:
        logger.warning(
            "MiniMax M3 decode DP attention ignores these levers (set, or on "
            "by default): %s",
            "; ".join(ignored),
        )


def owners(
    block_tables: jax.Array, seq_lens: jax.Array, pages_per_rank: int
) -> jax.Array:
    """``[S]`` owner rank of each request slot (its first block's rank), -1
    for an empty slot. ``block_tables [S, P]``."""
    first = block_tables[:, 0]
    return jnp.where(seq_lens > 0, first // pages_per_rank, -1).astype(jnp.int32)


def owner_slots(num_seqs: int, cap: int, max_reqs: int = 0) -> int:
    """Per-owner request slots of a step: at most the step's requests, its
    row slots per owner, and (``max_reqs`` > 0) the per-rank request cap."""
    s_r = min(num_seqs, cap)
    return min(s_r, max_reqs) if max_reqs > 0 else s_r


def plan(
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    distribution: jax.Array,
    *,
    num_tokens: int,
    group: int,
    pages_per_rank: int,
    max_reqs: int = 0,
) -> dict[str, jax.Array]:
    """The step's owner-major layout (module docstring). ``block_tables``
    ``[S, P]`` (or flat ``[S * P]``), global block ids. ``max_reqs`` (> 0):
    the most requests an owner holds (the partitioned pool's per-rank cap),
    which bounds the per-owner metadata and so the SMEM page table."""
    num_seqs = seq_lens.shape[0]
    block_tables = block_tables.reshape(num_seqs, -1)
    width = block_tables.shape[1]
    assert num_tokens % group == 0, (num_tokens, group)
    cap = num_tokens // group
    s_r = owner_slots(num_seqs, cap, max_reqs)
    cu = query_start_loc.astype(jnp.int32)
    n_rows = cu[1:] - cu[:-1]
    owner = owners(block_tables, seq_lens, pages_per_rank)
    real = (owner >= 0) & (n_rows > 0)
    key = jnp.where(real, owner, group)
    ranks = jnp.arange(group, dtype=jnp.int32)
    mine = key[None, :] == ranks[:, None]  # [group, S]
    # Row offset of each request among its owner's rows (step order).
    rows_mine = jnp.where(mine, n_rows[None, :], 0)
    excl = jnp.cumsum(rows_mine, axis=1) - rows_mine
    off = jnp.sum(jnp.where(mine, excl, 0), axis=0)  # [S]
    # Step rows -> owner-major slots.
    r = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_of_row = jnp.clip(jnp.searchsorted(cu, r, side="right") - 1, 0, num_seqs - 1)
    in_step = r < cu[num_seqs]
    row_ok = in_step & real[seq_of_row]
    within = off[seq_of_row] + r - cu[seq_of_row]
    row_ok &= within < cap
    dst = jnp.where(row_ok, key[seq_of_row] * cap + within, group * cap)
    src = jnp.full((group * cap,), num_tokens, jnp.int32)
    src = src.at[dst].set(r, mode="drop")
    # Each owner's requests in step order.
    order = jnp.argsort(key, stable=True).astype(jnp.int32)
    counts = jnp.sum(mine, axis=1).astype(jnp.int32)
    starts = jnp.cumsum(counts) - counts
    i = jnp.arange(s_r, dtype=jnp.int32)
    idx = jnp.minimum(starts[:, None] + i[None, :], num_seqs - 1)
    valid = i[None, :] < jnp.minimum(counts, s_r)[:, None]
    local_seq = jnp.where(valid, order[idx], 0)
    sl = jnp.where(valid, seq_lens[local_seq], 0).astype(seq_lens.dtype)
    local_bt = block_tables[local_seq] - (ranks * pages_per_rank)[:, None, None]
    local_bt = jnp.where(valid[..., None], local_bt, 0).astype(block_tables.dtype)
    local_rows = jnp.where(valid, n_rows[local_seq], 0)
    local_cu = jnp.concatenate(
        [jnp.zeros((group, 1), jnp.int32), jnp.cumsum(local_rows, axis=1)], axis=1
    )
    local_cu = jnp.minimum(local_cu, cap)
    slot = jnp.arange(num_seqs, dtype=jnp.int32)
    local_dist = jnp.sum(
        mine[:, None, :] & (slot[None, None, :] < distribution[None, :, None]),
        axis=2,
    ).astype(jnp.int32)
    local_dist = jnp.minimum(local_dist, s_r)
    return {
        "owner": owner,
        "row_src": src,
        "row_dst": dst,
        "seq_lens": sl,
        "block_tables": local_bt.reshape(group, s_r * width),
        "query_start_loc": local_cu,
        "distribution": local_dist,
        "counts": jnp.minimum(counts, s_r),
    }


def to_owner_rows(x: jax.Array, row_src: jax.Array, rank: jax.Array, cap: int) -> jax.Array:
    """This rank's ``cap`` owner-major rows of step rows ``x [T, ...]``
    (padding slots zero)."""
    pad = jnp.concatenate([x, jnp.zeros((1,) + x.shape[1:], x.dtype)])
    src = jax.lax.dynamic_slice_in_dim(row_src, rank * cap, cap)
    return pad[jnp.minimum(src, x.shape[0])]


def to_step_rows(gathered: jax.Array, row_dst: jax.Array) -> jax.Array:
    """Step rows ``[T, ...]`` from all ranks' owner-major rows ``[group *
    cap, ...]`` (an all-gather of every rank's slots); rows past the step's
    requests come out zero."""
    pad = jnp.concatenate([gathered, jnp.zeros((1,) + gathered.shape[1:], gathered.dtype)])
    return pad[jnp.minimum(row_dst, gathered.shape[0])]


def padded_rows(rows_per_owner: np.ndarray, group: int) -> int:
    """Step rows a runner must pad to so the busiest owner fits its slots:
    ``group * max(rows per owner)``."""
    return int(group * (int(np.max(rows_per_owner)) if len(rows_per_owner) else 0))


def reference_plan(
    cu, seq_lens, block_tables, distribution, num_tokens, group, ppr, max_reqs=0
):
    """NumPy reference of `plan` (tests)."""
    cu = np.asarray(cu)
    seq_lens = np.asarray(seq_lens)
    num_seqs = len(seq_lens)
    bt = np.asarray(block_tables).reshape(num_seqs, -1)
    cap = num_tokens // group
    s_r = owner_slots(num_seqs, cap, max_reqs)
    owner = np.where(seq_lens > 0, bt[:, 0] // ppr, -1)
    src = np.full(group * cap, num_tokens)
    dst = np.full(num_tokens, group * cap)
    fill = [0] * group
    reqs = [[] for _ in range(group)]
    for s in range(num_seqs):
        n = cu[s + 1] - cu[s]
        o = owner[s]
        if o < 0 or n <= 0:
            continue
        reqs[o].append(s)
        for j in range(n):
            if fill[o] < cap:
                src[o * cap + fill[o]] = cu[s] + j
                dst[cu[s] + j] = o * cap + fill[o]
                fill[o] += 1
    out_sl = np.zeros((group, s_r), seq_lens.dtype)
    out_bt = np.zeros((group, s_r, bt.shape[1]), bt.dtype)
    out_cu = np.zeros((group, s_r + 1), np.int32)
    out_dist = np.zeros((group, 3), np.int32)
    for o in range(group):
        mine = reqs[o][:s_r]
        acc = 0
        for i, s in enumerate(mine):
            out_sl[o, i] = seq_lens[s]
            out_bt[o, i] = bt[s] - o * ppr
            acc += cu[s + 1] - cu[s]
            out_cu[o, i + 1] = min(acc, cap)
        out_cu[o, len(mine) + 1 :] = min(acc, cap)
        for c in range(3):
            out_dist[o, c] = min(sum(1 for s in reqs[o] if s < distribution[c]), s_r)
    return {
        "owner": owner,
        "row_src": src,
        "row_dst": dst,
        "seq_lens": out_sl,
        "block_tables": out_bt.reshape(group, -1),
        "query_start_loc": out_cu,
        "distribution": out_dist,
    }
