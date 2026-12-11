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
"""Scheduler-free fork-prefill plan types, bucket ladder, and prefix planner.

Kept separate from ``prefix_fork_scheduler.py`` (mirroring ``core/pp_chunks.py``
vs. ``core/pp_chunk_scheduler.py``) so worker/runner modules import plan types
and bucket resolution without pulling in ``AsyncScheduler``.
"""

from __future__ import annotations

import math
from collections.abc import Buffer, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_torchtpu.kernels.fork_attention.plan import (
    DEFAULT_BLOCK_K,
    DEFAULT_BLOCK_Q,
)

FORK_SCHEDULER_CLS = "vllm_torchtpu.core.prefix_fork_scheduler.PrefixForkScheduler"
DEFAULT_MIN_PREFIX_LEN = 256
DEFAULT_MAX_FORK_PREFIXES = 64
DEFAULT_MAX_FORK_BRANCHES = 256
# Maximum packed context length targeted by the fork-prefill bucket ladder.
# At T=20480 with (512, 512) tiles (nq=40, nk=40), the 1D int32 SMEM plan
# tables take 2 * 40 * 40 * 4 = 12,800 B (12.5 KiB, < 1.3% of 1 MiB SMEM).
MAX_TARGET_PACKED_TOKENS = 20480
DEFAULT_FORK_LADDER: tuple[int, ...] = (
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    MAX_TARGET_PACKED_TOKENS,
)


def resolve_fork_bucket_ladder(vllm_config: Any | None = None) -> tuple[int, ...]:
    """Derive static 512-aligned fork-prefill token buckets from server config.

    On TPU, ``TpuPlatform.check_and_update_config`` always populates
    ``compilation_config.compile_sizes``, so fork buckets are the 512-aligned
    entries of ``compile_sizes`` in ``[512, min(max_model_len,
    max_num_batched_tokens, MAX_TARGET_PACKED_TOKENS)]``. Operators can add
    intermediate buckets (for example ``18432`` for 16k-prefix bundles) via
    ``compilation_config.compile_sizes`` or ``TPU_TOKEN_BUCKET_EXTRA``. Falls
    back to ``DEFAULT_FORK_LADDER`` only when ``compile_sizes`` is unset (e.g.,
    standalone non-TPU callers or unit tests).
    """
    if vllm_config is None:
        return DEFAULT_FORK_LADDER

    limits: list[int] = []
    mc = vllm_config.model_config
    if mc is not None and mc.max_model_len is not None:
        limits.append(int(mc.max_model_len))
    sc = vllm_config.scheduler_config
    if sc is not None and sc.max_num_batched_tokens is not None:
        limits.append(int(sc.max_num_batched_tokens))

    cap = min(limits) if limits else MAX_TARGET_PACKED_TOKENS
    cap = min(cap, MAX_TARGET_PACKED_TOKENS)

    align = math.lcm(DEFAULT_BLOCK_Q, DEFAULT_BLOCK_K)
    if cap < align:
        raise ValueError(
            "Fork prefill requires min(max_model_len, max_num_batched_tokens) "
            f">= {align}, got {cap}."
        )

    raw_compile_sizes = vllm_config.compilation_config.compile_sizes
    if raw_compile_sizes is not None:
        kept_from_compile = sorted(
            {
                int(size)
                for size in raw_compile_sizes
                if isinstance(size, int)
                and not isinstance(size, bool)
                and align <= size <= cap
                and size % align == 0
            }
        )
        if not kept_from_compile:
            raise ValueError(
                "Fork prefill requires at least one compilation_config.compile_sizes "
                f"entry that is a multiple of {align} in [{align}, {cap}], got "
                f"{list(raw_compile_sizes)!r}."
            )
        return tuple(kept_from_compile)

    # Fallback only when compilation_config.compile_sizes is None (standalone
    # non-TPU callers); matches TpuPlatform._get_token_paddings filtering <= cap.
    return tuple(b for b in DEFAULT_FORK_LADDER if b <= cap)


@dataclass
class ForkGroup:
    """One prefix-sharing group inside a fork-prefill step.

    For a singleton (no shared prefix partner), ``len(branch_req_ids) == 1`` and
    ``branch_suffix_token_ids == [[]]``: the full prompt runs as one prefix-only
    segment with zero branch segments.

    For a shared-prefix group (``len(branch_req_ids) >= 2``), ``prefix_token_ids``
    runs once in Pass 1 and each branch suffix runs in Pass 2 forked from the
    shared prefix state.
    """

    prefix_token_ids: list[int]
    branch_req_ids: list[str]
    branch_suffix_token_ids: list[list[int]]


@dataclass
class ForkStepPlan:
    """Packed prefix/branch layout for one ephemeral fork-prefill step."""

    groups: list[ForkGroup]
    total_packed_tokens: int
    num_reqs: int


@dataclass
class ForkSchedulerOutput(SchedulerOutput):
    """``SchedulerOutput`` subclass carrying an optional ``ForkStepPlan``.

    Defined at module top level so ``pickle`` and ``dataclasses.replace``
    preserve ``fork_plan`` across IPC and runner state updates.
    """

    fork_plan: ForkStepPlan | None = None


def _as_token_view(tokens: Sequence[int] | np.ndarray) -> np.ndarray:
    """Return a zero-copy 1D NumPy view for buffer-backed token containers."""
    if isinstance(tokens, np.ndarray):
        return tokens
    if isinstance(tokens, Buffer):
        # Zero-copy view over array.array / vLLM TokenBuffer.
        mv = memoryview(tokens)
        if mv.ndim == 1 and mv.format:
            return np.frombuffer(mv, dtype=np.dtype(mv.format))
    return np.asarray(tokens, dtype=np.int64)


def longest_common_prefix_len(
    a: Sequence[int] | np.ndarray, b: Sequence[int] | np.ndarray
) -> int:
    """Return the exact length of the longest common prefix of ``a`` and ``b``."""
    va = _as_token_view(a)
    vb = _as_token_view(b)
    limit = min(int(va.shape[0]), int(vb.shape[0]))
    if limit == 0:
        return 0
    idx = 0
    step = 64
    while idx + step <= limit and np.array_equal(
        va[idx : idx + step], vb[idx : idx + step]
    ):
        idx += step
    if idx == limit:
        return limit
    end = min(idx + step, limit)
    diffs = np.flatnonzero(va[idx:end] != vb[idx:end])
    return idx + int(diffs[0]) if diffs.size > 0 else end


@dataclass
class _MutableGroup:
    prefix: np.ndarray
    reqs: list[Any]
    prompts: list[np.ndarray]


def build_fork_step_plan(
    candidates: Sequence[Any],
    *,
    max_tokens: int,
    max_reqs: int,
    min_prefix_len: int = DEFAULT_MIN_PREFIX_LEN,
    max_prefixes: int = DEFAULT_MAX_FORK_PREFIXES,
    max_branches: int = DEFAULT_MAX_FORK_BRANCHES,
) -> tuple[ForkStepPlan, list[Any]]:
    """Group eligible candidates by longest common prefix within step limits.

    Compares zero-copy ``np.frombuffer`` views over ``TokenBuffer``/``array``
    prompt buffers and materializes Python lists only for the final plan.
    """
    groups: list[_MutableGroup] = []
    selected_reqs: list[Any] = []
    packed_tokens = 0
    num_prefixes = 0
    num_branches = 0

    for req in candidates:
        if len(selected_reqs) >= max_reqs or packed_tokens >= max_tokens:
            break
        prompt = _as_token_view(req.prompt_token_ids)
        prompt_len = int(prompt.shape[0])
        if prompt_len == 0 or prompt_len > max_tokens:
            continue

        best_group_idx = -1
        best_lcp = 0
        best_added_tokens = prompt_len
        best_added_branches = 0

        if prompt_len >= min_prefix_len:
            for g_idx, grp in enumerate(groups):
                if int(grp.prefix.shape[0]) < min_prefix_len:
                    continue
                lcp = longest_common_prefix_len(grp.prefix, prompt)
                if lcp < min_prefix_len:
                    continue
                if len(grp.reqs) == 1:
                    # Converting a singleton into a 1-prefix + 2-branch group:
                    # previously `len(grp.prefix)` tokens; now
                    # `lcp + (len(grp.prefix) - lcp) + (prompt_len - lcp)`.
                    added_tokens = prompt_len - lcp
                    added_branches = 2
                else:
                    delta = int(grp.prefix.shape[0]) - lcp
                    added_tokens = delta * (len(grp.reqs) - 1) + (prompt_len - lcp)
                    added_branches = 1
                if added_tokens >= prompt_len:
                    continue
                if packed_tokens + added_tokens > max_tokens:
                    continue
                if num_branches + added_branches > max_branches:
                    continue
                if (
                    best_group_idx < 0
                    or added_tokens < best_added_tokens
                    or (added_tokens == best_added_tokens and lcp > best_lcp)
                ):
                    best_group_idx = g_idx
                    best_lcp = lcp
                    best_added_tokens = added_tokens
                    best_added_branches = added_branches

        if best_group_idx >= 0:
            grp = groups[best_group_idx]
            if best_lcp < int(grp.prefix.shape[0]):
                grp.prefix = grp.prefix[:best_lcp]
            grp.reqs.append(req)
            grp.prompts.append(prompt)
            packed_tokens += best_added_tokens
            num_branches += best_added_branches
            selected_reqs.append(req)
            continue

        # No existing prefix group matched; pack as a singleton prefix-only
        # segment if capacity allows.
        if (
            num_prefixes + 1 <= max_prefixes
            and packed_tokens + prompt_len <= max_tokens
        ):
            groups.append(_MutableGroup(prefix=prompt, reqs=[req], prompts=[prompt]))
            packed_tokens += prompt_len
            num_prefixes += 1
            selected_reqs.append(req)

    fork_groups: list[ForkGroup] = []
    for grp in groups:
        if len(grp.reqs) == 1:
            fork_groups.append(
                ForkGroup(
                    prefix_token_ids=grp.prefix.tolist(),
                    branch_req_ids=[grp.reqs[0].request_id],
                    branch_suffix_token_ids=[[]],
                )
            )
        else:
            prefix_len = int(grp.prefix.shape[0])
            fork_groups.append(
                ForkGroup(
                    prefix_token_ids=grp.prefix.tolist(),
                    branch_req_ids=[r.request_id for r in grp.reqs],
                    branch_suffix_token_ids=[
                        p[prefix_len:].tolist() for p in grp.prompts
                    ],
                )
            )

    plan = ForkStepPlan(
        groups=fork_groups,
        total_packed_tokens=packed_tokens,
        num_reqs=len(selected_reqs),
    )
    return plan, selected_reqs
