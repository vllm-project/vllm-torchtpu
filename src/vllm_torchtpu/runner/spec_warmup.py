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
"""Real two-phase speculative-decoding and adaptive-verification warmup."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.core.kv_cache_compat import group_max_num_blocks_per_req
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import candidate_sampling
from vllm_torchtpu.runner.model_adapters import model_hooks
from vllm_torchtpu.spec_decode.adaptive_verification import StepCostTable
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dspark import DSparkProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)


def spec_warmup_num_output_tokens(requests: Any, req_ids: list[str]) -> list[int]:
    """Report each synthetic request's current output length.

    A smaller count truncates the request back to it, which under async
    scheduling drops the optimistic placeholders the next rollback expects.
    """
    return [len(requests[req_id].output_token_ids) for req_id in req_ids]


def spec_warmup_block_ids(group_nblks: list[int], first: int) -> tuple[list[int], ...]:
    """Disjoint block ids for one synthetic warmup request, one range per
    kv-cache group, laid out back to back from ``first``.

    Ids must not repeat across groups, as serving's block pool never repeats
    them: in a unified pool (one memory pool behind every group) a block id is
    one pool page for every group, so a shared id makes the warmup request's
    groups (e.g. attention KV and GDN state) overwrite each other's pages.
    """
    ids, lo = [], first
    for g_nblk in group_nblks:
        ids.append(list(range(lo, lo + g_nblk)))
        lo += g_nblk
    return tuple(ids)


def spec_warmup_sampling(runner: TPUModelRunner) -> list[dict[str, Any]]:
    """The sampling keywords of `warmup_one_spec_request` and
    `warmup_spec_batch`, one per verify+sample program family: greedy and
    non-greedy, and, once `_candidate_head` is set, non-greedy requests at
    each candidate width's top_k cap (`candidate_sampling.CANDIDATE_WIDTHS`),
    so every width's candidate verify runs."""
    arms: list[dict[str, Any]] = [{"greedy": True}, {"greedy": False}]
    if runner._candidate_head is not None:
        arms += [
            {"greedy": False, "top_k": cap}
            for _, cap in candidate_sampling.CANDIDATE_WIDTHS
        ]
    return arms


def warmup_spec_decode(runner: TPUModelRunner) -> None:
    """Warm the real spec-decode dispatch so the first request doesn't recompile.

    The isolated AOT precompile (``drafter.precompile`` /
    ``_precompile_rejection_sampler``) emits *standalone* fused programs, but
    torch-tpu's DEFER_AND_FUSE fuses the per-step propose + verify + sampling
    ops into *combined* programs that depend on the live dispatch sequence —
    which an isolated precompile cannot reproduce. The only way to emit those
    exact fused programs is to run the real two-phase execute path once. We
    do that here on synthetic requests -- both greedy and non-greedy
    (do_sampling=True), since the two verify+sample paths fuse into distinct
    programs -- then fully tear each request down so serving starts from a
    clean batch. execute_model / sample_tokens
    branch internally on async_scheduling, so this same body warms whichever
    mode the process is configured for: in async it auto-routes through the
    real async dispatch (the unified device-seeded propose and
    _assemble_async_spec_substitution), which an isolated precompile
    likewise can't reproduce. The cross-step subtract/extract are compiled
    programs keyed on shapes alone, so `_precompile_async_spec_glue` warms
    them at every step shape, reading sources parked at one fixed length
    (`_async_spec_source_rows()`, `_park_async_spec_source`). The
    contiguous prefill + >=2 decode steps form the async cross-step chain
    (step N reads the AsyncPreResults parked by step N-1).

    Bounded + value-insensitive: only shapes matter, so token/position VALUES
    are irrelevant. Wrapped so a failure degrades to "no warmup" (the first
    request just pays the bounded recompiles, as before) rather than breaking
    serving, unless the model's `ModelHooks.warmup_failure_is_fatal` says
    that failure is fatal: then it is re-raised after the synthetic
    requests are torn down.
    """
    # Avoids a top-level import cycle with tpu_runner.py.
    from vllm_torchtpu.runner import tpu_runner

    if not envs.SPEC_WARMUP:
        return  # escape hatch / A-B toggle
    if runner.enforce_eager:
        return
    if not (runner._is_async_drafter):
        return
    if runner.input_batch.num_reqs != 0:
        logger.warning("skip spec-decode warmup: input_batch not empty")
        return

    n0 = runner.num_xla_graphs
    # These SchedulerOutputs are built locally and therefore have no
    # scheduler-generated kv_connector_metadata. They must not start real
    # PD transfers or bind synthetic requests into the connector.
    with (
        tpu_runner._suspend_kv_transfer_group(),
        runner._precompile_timed("spec-decode real warmup"),
    ):
        # (1) First-pass / first-decode shapes depend on the prompt length:
        # sweep one synthetic request per prompt-token bucket at nr=1. Each
        # runs the REAL two-phase propose+verify+sampling dispatch, so
        # torch-tpu emits the same fused programs serving will hit.
        for i, P in enumerate(runner.num_tokens_paddings):
            # A single request's prompt can't exceed max_model_len; skip
            # token buckets above it (they only arise as batched totals,
            # covered by the num_reqs sweep below). Without this, a P >
            # max_model_len synthetic prompt overflows token_ids_cpu
            # (shape [.., max_model_len]) when max_num_batched_tokens >
            # max_model_len, e.g. small max_model_len configs.
            if int(P) > runner.max_model_len:
                continue
            # Greedy and non-greedy (do_sampling=True) verify+sample are
            # DISTINCT fused programs, so sweep each at every prompt bucket.
            for sampling in spec_warmup_sampling(runner):
                if not runner._warmup_one_spec_request(
                    int(P), idx=i, quiet=True, **sampling
                ):
                    # First attempt cold-compiles the draft forward; a
                    # SymInt from that cold compile can leak into the
                    # dynamic=False gather wrapper on the first bucket. Retry
                    # once now that the forward is compiled and returns
                    # concrete-shaped tensors (this attempt logs loudly if it
                    # also fails).
                    runner._warmup_one_spec_request(int(P), idx=i, **sampling)
        # (2) Batched spec steps. A bucketed-draft proposer depends on no
        # exact request count, so one count per program-bucket combination
        # (`spec_warmup_bucket_grid`), each with a short decode run and a
        # mixed verify+prefill step, covers every count serving visits.
        # Other drafters keep the full count sweep below.
        if runner.scheduler_config.max_num_seqs > 1 and getattr(
            getattr(runner, "drafter", None), "bucketed_drafts", False
        ):
            P_small = int(runner.num_tokens_paddings[0])
            sweep = runner._spec_warmup_bucket_grid(mixed=True)
            logger.info(
                "spec-decode warmup: bucket grid of %d request counts %s",
                len(sweep),
                sweep,
            )
            plan = spec_warmup_mixed_plan(runner, sweep, P_small)
            logger.info(
                "spec-decode warmup: %d extra steps, %d of them of prompts alone",
                sum(len(steps) for steps in plan.values()),
                len(plan[0]),
            )
            for R in sweep:
                for sampling in spec_warmup_sampling(runner):
                    runner._warmup_spec_batch(
                        int(R),
                        P_small,
                        short=True,
                        mixed=True,
                        extra=plan[R],
                        **sampling,
                    )
            if plan[0]:
                for sampling in spec_warmup_sampling(runner):
                    warmup_spec_prompt_steps(runner, plan[0], **sampling)
        elif runner.scheduler_config.max_num_seqs > 1:
            max_reqs = int(runner.scheduler_config.max_num_seqs)
            prompt_buckets = [
                int(P)
                for P in runner.num_tokens_paddings
                if int(P) <= runner.max_model_len
            ]
            paddings = [
                int(R) for R in runner.num_reqs_paddings if 1 < int(R) <= max_reqs
            ]
            counts = (
                range(2, max_reqs + 1)
                if runner.scheduler_config.async_scheduling
                else paddings
            )
            for R in counts:
                for sampling in spec_warmup_sampling(runner):
                    runner._warmup_spec_batch(R, prompt_buckets[0], **sampling)
            if prompt_buckets[-1] != prompt_buckets[0]:
                for R in paddings:
                    for sampling in spec_warmup_sampling(runner):
                        runner._warmup_spec_batch(R, prompt_buckets[-1], **sampling)
    logger.info("spec-decode warmup compiled %d graphs", runner.num_xla_graphs - n0)


def spec_warmup_bucket_grid(runner: TPUModelRunner, mixed: bool) -> list[int]:
    """Request counts to warm: the first count at which any program bucket
    of a verify step changes (request pad, token bucket, logits-row bucket,
    draft-row bucket), for decode-only steps and, with `mixed`,
    verify+prefill steps. With bucketed drafts the programs are keyed on
    these buckets only, so one count per combination covers every count."""
    # Avoids a top-level import cycle with tpu_runner.py.
    from vllm_torchtpu.runner import tpu_runner

    assert runner.speculative_config is not None
    K = runner.speculative_config.num_speculative_tokens
    drafter = runner.drafter
    block = int(getattr(drafter, "block_size", K + 1))
    # A step holds at most max_num_seqs requests, and the input batch may
    # hold no more. runner.max_num_reqs is raised to MIN_NUM_SEQS for request
    # padding, so it caps the pad, as in serving, but not the count.
    max_seqs = int(runner.scheduler_config.max_num_seqs)
    max_reqs = int(runner.max_num_reqs)
    budget = int(runner.max_num_tokens)
    pads = list(runner.num_tokens_paddings)

    def tok_bucket(n: int) -> int:
        return tpu_runner._get_padded_token_len(pads, n) if n <= pads[-1] else pads[-1]

    seen: set[tuple] = set()
    grid: list[int] = []
    for R in range(1, max_seqs + 1):
        keys = []
        if budget >= R * (1 + K):
            keys.append(
                (
                    "decode",
                    tpu_runner._get_padded_num_reqs_with_upper_limit(R, max_reqs),
                    tok_bucket(R * (1 + K)),
                    tok_bucket(R * block),
                )
            )
        if mixed and max_seqs >= R + 1 and budget >= R * (1 + K) + 1:
            keys.append(
                (
                    "mixed",
                    tpu_runner._get_padded_num_reqs_with_upper_limit(R + 1, max_reqs),
                    tok_bucket(R * (1 + K) + 1),
                    tok_bucket((R + 1) * block),
                )
            )
        new = [k for k in keys if k not in seen]
        if new:
            seen.update(new)
            grid.append(R)
    return grid


def spec_warmup_full_budget_prefills(
    runner: TPUModelRunner, R: int, P: int
) -> list[list[int]]:
    """Prompt lengths of the mixed steps that `warmup_spec_batch` runs at the
    full step budget beside R decoders: one prompt that fills the budget,
    then two that share it, each at least P tokens."""
    assert runner.speculative_config is not None
    K = runner.speculative_config.num_speculative_tokens
    max_seqs = int(runner.scheduler_config.max_num_seqs)
    P_mix = int(runner.max_num_tokens) - R * (1 + K)
    if max_seqs < R + 1 or P_mix < P:
        return []
    P_mix = max(P, min(P_mix, runner.max_model_len - (1 + K) - 1))
    prefills = [[P_mix]]
    if max_seqs >= R + 2 and P_mix >= 2 * P:
        prefills.append([P_mix // 2, P_mix - P_mix // 2])
    return prefills


def spec_warmup_mixed_plan(
    runner: TPUModelRunner, grid: list[int], P: int
) -> dict[int, list[list[int]]]:
    """The extra steps of the batch warm-up, as prompt lengths per step: for
    each request count R of `grid`, the mixed steps that run beside its R
    decoders, and under 0 the steps of prompts alone.

    A bucketed drafter builds its draft inputs in one program per token
    bucket, request pad and draft-row bucket of the step
    (`DFlashProposer._tpu_build_dflash_inputs_next_tokens`, its rows padded
    to `DFlashProposer.draft_forward_buckets`), and only a real step
    compiles it. A served step of n requests holds n to max_num_tokens
    tokens, so it can land in any token bucket from the one that holds n.
    The plan adds one step for each such key that the decode steps and the
    full-budget mixed steps (`P`-token prompts) don't reach. The step holds
    R decoders' verify windows plus n - R prompts of at most
    max_model_len - 1 - K tokens, and takes the most tokens that fit the
    bucket and max_num_tokens. The plan picks a verify step first, then the
    fewest prompts. A step without a verify window builds the seed-path
    program (`_tpu_build_dflash_inputs_seed`) instead, so the single-request
    sweep and each batch's first prefill don't count. A key that no verify
    window fits gets a step of prompts alone, unless those steps reach it.
    """
    # Avoids a top-level import cycle with tpu_runner.py.
    from vllm_torchtpu.runner import tpu_runner

    assert runner.speculative_config is not None
    K = runner.speculative_config.num_speculative_tokens
    drafter = runner.drafter
    assert isinstance(drafter, DFlashProposer)
    block = drafter.block_size
    max_seqs = int(runner.scheduler_config.max_num_seqs)
    max_reqs = int(runner.max_num_reqs)
    budget = int(runner.max_num_tokens)
    max_len = int(runner.max_model_len)
    pads = [int(p) for p in runner.num_tokens_paddings]
    draft_pads = drafter.draft_forward_buckets()
    # A prompt drafts after its prefill, writing positions up to its length
    # plus K.
    longest = max_len - 1 - K

    def bucket(paddings: list[int], n: int) -> int:
        if n > paddings[-1]:
            return paddings[-1]
        return tpu_runner._get_padded_token_len(paddings, n)

    def tok_bucket(n: int) -> int:
        return bucket(pads, n)

    def key(n: int, tokens: int) -> tuple[int, int, int]:
        return (
            tok_bucket(tokens),
            tpu_runner._get_padded_num_reqs_with_upper_limit(n, max_reqs),
            bucket(draft_pads, n * block),
        )

    prompt_only = {key(1, p) for p in pads if p <= max_len}
    covered = {key(1, 1 + K)}
    per_chunk = max(1, budget // P)
    for R in grid:
        for c0 in range(0, R, per_chunk):
            c = min(per_chunk, R - c0)
            prompt_only.add(key(c, c * P))
        covered.add(key(R, R * (1 + K)))
        for prefills in spec_warmup_full_budget_prefills(runner, R, P):
            covered.add(key(R + len(prefills), R * (1 + K) + sum(prefills)))
    counts: dict[tuple[int, int, int], list[int]] = {}
    for n in range(2, max_seqs + 1):
        for b in pads:
            if tok_bucket(n) <= b <= tok_bucket(budget):
                counts.setdefault(key(n, b), []).append(n)
    plan: dict[int, list[list[int]]] = {R: [] for R in (0, *grid)}
    for k in sorted(counts.keys() - covered):
        below = max((p for p in pads if p < k[0]), default=0)
        best: tuple[bool, int, int, int] | None = None
        for n in counts[k]:
            for R in (0, *grid):
                if n <= R:
                    break
                m, windows = n - R, R * (1 + K)
                # The step's tokens land in the bucket: past the bucket
                # below, up to the bucket's size or the budget, and at most
                # m prompts of `longest` tokens. It takes the most that fit.
                lo = max(below + 1, windows + m)
                hi = min(k[0], budget, windows + m * longest)
                # A verify step first, then the fewest prompts.
                if lo <= hi and (best is None or (R == 0, m) < best[:2]):
                    best = (R == 0, m, R, hi - windows)
        if best is None or (best[0] and k in prompt_only):
            continue
        _, m, R, room = best
        q, r = divmod(room, m)
        plan[R].append([q + (j < r) for j in range(m)])
    return plan


def init_adaptive_verification(runner: TPUModelRunner) -> None:
    """Profile the step costs adaptive verification budgets against, then
    warm the trimmed verify steps it can schedule."""
    manager = runner._adaptive_verification
    assert manager is not None
    warmup_plan, max_num_reqs = runner._adaptive_verification_warmup_plan()
    manager.max_num_reqs = max_num_reqs
    manager.cost_table = profile_adaptive_verification_costs(runner, max_num_reqs)
    warmup_adaptive_verification(runner, warmup_plan)
    manager.reset()


def profile_adaptive_verification_costs(
    runner: TPUModelRunner, max_num_reqs: int
) -> StepCostTable:
    """Time the decode-shaped verify steps of
    `_adaptive_verification_profile_plan` and the draft forward at every
    draft bucket.

    Every TP rank must choose the same budget, so the ranks agree on the
    slowest timing of each point."""
    import vllm.envs as vllm_envs
    from vllm.distributed.parallel_state import get_tp_group

    # Avoids a top-level import cycle with tpu_runner.py.
    from vllm_torchtpu.runner import tpu_runner

    assert runner.speculative_config is not None
    drafter = runner.drafter
    assert isinstance(drafter, DSparkProposer)
    K = runner.speculative_config.num_speculative_tokens
    pads = list(runner.num_tokens_paddings)
    # Every request sits behind the profiled context, as far as the
    # model length leaves room for a full window.
    context_len = vllm_envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
    prefix = max(0, min(context_len, runner.max_model_len - (1 + K)))
    plan = runner._adaptive_verification_profile_plan(max_num_reqs)
    draft_buckets = drafter.draft_forward_buckets()
    timings: list[float] = []
    with runner._precompile_timed("adaptive verification cost profile"):
        for _, num_tokens, query_lens in plan:
            runs = []
            # The first run may still compile; keep the fastest.
            for _ in range(3):
                elapsed_ms = runner._dummy_run(
                    tpu_runner._get_padded_token_len(pads, num_tokens),
                    # The attention metadata's request rows, as in a
                    # serving step and the backbone warmup; the query
                    # lengths say how many are live.
                    runner.num_reqs_max_model_len,
                    runner.max_num_blocks_per_req,
                    use_max_model_len=True,
                    profile_prefix=prefix,
                    profile_decode_query_lens=query_lens,
                )
                assert elapsed_ms is not None
                runs.append(elapsed_ms)
            timings.append(min(runs))
        timings.extend(drafter.profile_draft_ms(b) for b in draft_buckets)
    synced = torch.tensor(timings, dtype=torch.float64)
    tp_group = get_tp_group()
    if tp_group.world_size > 1:
        torch.distributed.all_reduce(
            synced, op=torch.distributed.ReduceOp.MAX, group=tp_group.cpu_group
        )
    verify = [
        (num_reqs, num_tokens, ms)
        for (num_reqs, num_tokens, _), ms in zip(plan, synced[: len(plan)].tolist())
    ]
    draft = list(zip(draft_buckets, synced[len(plan) :].tolist()))
    by_reqs: dict[int, list[str]] = {}
    for num_reqs, num_tokens, ms in verify:
        by_reqs.setdefault(num_reqs, []).append(f"{num_tokens}: {ms:.2f}")
    logger.info(
        "Adaptive verification step costs (ms by tokens): verify %s; draft %s",
        "; ".join(f"{n} reqs {', '.join(v)}" for n, v in by_reqs.items()),
        ", ".join(f"{b}: {ms:.2f}" for b, ms in draft),
    )
    return StepCostTable.from_samples(pads, verify, draft)


def adaptive_verification_profile_plan(
    runner: TPUModelRunner, max_num_reqs: int
) -> list[tuple[int, int, list[int]]]:
    """(request count, real tokens, query lengths) of each decode-shaped
    verify step the cost profile times, for steps of up to `max_num_reqs`
    requests.

    Request counts run in powers of two up to the most a trimmed step
    holds, so neighbors differ by at most 2 <= 1 + K and their token spans
    overlap (see `StepCostTable.verify_cost`). For each, the token counts
    run from one token per request to a full window each, at both ends of
    every token bucket on the way. A step's drafts are spread evenly over
    its requests."""
    assert runner.speculative_config is not None
    K = runner.speculative_config.num_speculative_tokens
    pads = list(runner.num_tokens_paddings)
    max_window_tokens = min(pads[-1], int(runner.max_num_tokens))
    max_reqs = min(max_num_reqs, int(runner.num_reqs_max_model_len))
    grid = sorted({1 << i for i in range(max_reqs.bit_length())} | {max_reqs})
    plan: list[tuple[int, int, list[int]]] = []
    for num_reqs in grid:
        lo, hi = num_reqs, min(num_reqs * (1 + K), max_window_tokens)
        points = {lo, hi}
        for bucket in pads:
            if lo <= bucket < hi:
                points.update((bucket, bucket + 1))
        for num_tokens in sorted(points):
            drafts, extra = divmod(num_tokens - num_reqs, num_reqs)
            query_lens = [2 + drafts] * extra + [1 + drafts] * (num_reqs - extra)
            # The step layout's order: single tokens, full verify
            # windows, then partial ones.
            query_lens.sort(key=lambda q: (q != 1, q != runner._static_verify_q_len))
            plan.append((num_reqs, num_tokens, query_lens))
    return plan


def adaptive_verification_warmup_plan(
    runner: TPUModelRunner,
) -> tuple[list[tuple[int, int]], int]:
    """(request count, draft budget) pairs covering the program buckets of
    every trimmed decode step that the full-window warmup leaves cold, and
    the most requests a step may hold to be trimmed.

    A trimmed step keeps its request pad and draft-row bucket but drops to
    a lower token (and logits-row) bucket, or verifies no draft at all and
    takes the non-spec sampling path. The pairs run through full windows,
    so they reach only request counts whose full windows fit the largest
    token bucket. A step with more requests, whose windows the token
    budget cut short, is trimmed only while every shape trimming can give
    it is already warmed."""
    # Avoids a top-level import cycle with tpu_runner.py.
    from vllm_torchtpu.runner import tpu_runner

    assert runner.speculative_config is not None
    K = runner.speculative_config.num_speculative_tokens
    drafter = runner.drafter
    assert isinstance(drafter, DSparkProposer)
    pads = list(runner.num_tokens_paddings)
    max_reqs = int(runner.max_num_reqs)

    # The same program-bucket key as `spec_warmup_bucket_grid`'s decode
    # steps, plus whether any draft is verified.
    def key(num_reqs: int, budget: int) -> tuple:
        return (
            budget > 0,
            tpu_runner._get_padded_num_reqs_with_upper_limit(num_reqs, max_reqs),
            tpu_runner._get_padded_token_len(pads, num_reqs + budget),
            tpu_runner._get_padded_token_len(pads, num_reqs * drafter.block_size),
        )

    max_window_tokens = min(pads[-1], int(runner.max_num_tokens))
    max_seqs = int(runner.scheduler_config.max_num_seqs)
    counts = [
        num_reqs
        for num_reqs in range(1, max_seqs + 1)
        if num_reqs * (1 + K) <= max_window_tokens
    ]
    warmed = {key(num_reqs, num_reqs * K) for num_reqs in counts}
    plan: list[tuple[int, int]] = []
    for num_reqs in counts:
        for budget in range(num_reqs * K):
            if (k := key(num_reqs, budget)) not in warmed:
                warmed.add(k)
                plan.append((num_reqs, budget))
    max_num_reqs = len(counts)
    for num_reqs in range(max_num_reqs + 1, min(max_seqs, max_window_tokens) + 1):
        # Such a step schedules at most the drafts that fit beside its
        # tokens, and a trimmed one verifies fewer.
        if num_reqs * drafter.block_size > pads[-1] or any(
            key(num_reqs, budget) not in warmed
            for budget in range(max_window_tokens - num_reqs)
        ):
            break
        max_num_reqs = num_reqs
    return plan, max_num_reqs


def warmup_adaptive_verification(
    runner: TPUModelRunner, plan: list[tuple[int, int]]
) -> None:
    """Run `_adaptive_verification_warmup_plan`'s pairs through the real
    spec-decode path, the manager forced to each pair's budget."""
    # Avoids a top-level import cycle with tpu_runner.py.
    from vllm_torchtpu.runner import tpu_runner

    manager = runner._adaptive_verification
    assert manager is not None
    if not envs.SPEC_WARMUP:
        return
    logger.info(
        "adaptive verification warmup: %d (requests, drafts) steps %s",
        len(plan),
        plan,
    )
    P = int(runner.num_tokens_paddings[0])
    n0 = runner.num_xla_graphs
    with (
        tpu_runner._suspend_kv_transfer_group(),
        runner._precompile_timed("adaptive verification warmup"),
    ):
        for R, budget in plan:
            manager.forced_budget = budget
            try:
                for sampling in spec_warmup_sampling(runner):
                    runner._warmup_spec_batch(R, P, short=True, **sampling)
            finally:
                manager.forced_budget = None
    logger.info(
        "adaptive verification warmup compiled %d graphs",
        runner.num_xla_graphs - n0,
    )


def warmup_spec_batch(
    runner: TPUModelRunner,
    R: int,
    P: int,
    greedy: bool = True,
    *,
    short: bool = False,
    mixed: bool = False,
    top_k: int = 0,
    extra: Sequence[Sequence[int]] = (),
) -> None:
    """Warm an nr=R decode batch: prefill R synthetic requests then decode
    them together so the multi-request fused programs are compiled.

    greedy=False routes the non-greedy (do_sampling=True) verify+sample
    fusion, which is a distinct set of programs from the greedy path;
    ``top_k`` is the non-greedy requests' top_k (0: none).
    `extra`: with `mixed`, the prompt lengths of more mixed steps, run after
    the full-budget ones (`spec_warmup_mixed_plan`)."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import (
        CachedRequestData,
        NewRequestData,
        SchedulerOutput,
    )

    assert runner.speculative_config is not None
    assert runner.kv_cache_config is not None
    K = runner.speculative_config.num_speculative_tokens
    room = runner.max_model_len - P
    n_decode = min(3 if short else max(5, K + 2), max(0, room // (1 + K) - 1))
    variants: list[list[int]] = []
    if mixed:
        variants = spec_warmup_full_budget_prefills(runner, R, P)
        variants += [list(prefills) for prefills in extra]
        # Each mixed step is one more verify step of the R decoders. It
        # commits up to 1 + K tokens to their token ids, past the P prompt
        # tokens and the first sampled one. That bound also keeps each verify
        # window (positions nct..nct+K) below max_model_len.
        fits = max(0, (runner.max_model_len - P - 1) // (1 + K) - n_decode)
        if len(variants) > fits:
            logger.warning(
                "spec-decode warmup R=%d: %d of %d mixed steps skipped: "
                "past max_model_len",
                R,
                len(variants) - fits,
                len(variants),
            )
            variants = variants[:fits]
    # The decoders' blocks cover every step they verify in: the decode
    # steps, then one per mixed step. nct moves on by one a step, so the last
    # step needs K positions past its own; the decode steps' n_decode *
    # (1 + K) holds them, and mixed steps alone need them added.
    last_k = K if variants and n_decode == 0 else 0
    max_pos = min(runner.max_model_len, P + n_decode * (1 + K) + len(variants) + last_k)
    # Per-group block counts in the group's own block-table units (see
    # _warmup_one_spec_request); a request's groups take back-to-back
    # ranges (_spec_warmup_block_ids), so ids stay disjoint across groups
    # and requests.
    group_nblks = [
        group_max_num_blocks_per_req(group, runner.vllm_config, max_pos)
        for group in runner.kv_cache_config.kv_cache_groups
    ]
    nblk = sum(group_nblks)
    top = int(runner.kv_cache_config.num_blocks)
    if top <= R * nblk + 1:
        logger.warning("skip spec-decode warmup R=%d: not enough kv blocks", R)
        return
    rids = [f"__spec_warmup_b{R}_{j}__" for j in range(R)]
    mix_rid = f"__spec_warmup_b{R}_mix"
    mix_ids: list[str] = []
    sp = SamplingParams(temperature=0.0 if greedy else 1.0, top_k=top_k)
    logger.info(
        "spec-decode warmup batch: R=%d P=%d greedy=%s top_k=%d",
        R,
        P,
        greedy,
        top_k,
    )
    try:
        # Match the low-block working set that vLLM's LIFO reuse of freed
        # blocks keeps in service. High physical block ids can trigger the v7x SC2
        # indexed-KV halt even though they are inside the allocated pool.
        # Warmup runs before serving, with no live scheduler requests;
        # reserve block 0 and keep each synthetic request's range disjoint.
        new_reqs = []
        for j, rid in enumerate(rids):
            lo = 1 + j * nblk
            new_reqs.append(
                NewRequestData(
                    req_id=rid,
                    prompt_token_ids=[0] * P,
                    mm_features=[],
                    sampling_params=sp,
                    pooling_params=None,
                    block_ids=spec_warmup_block_ids(group_nblks, lo),
                    num_computed_tokens=0,
                    lora_request=None,
                    prefill_token_ids=[0] * P,
                )
            )
        # Prefill in chunks that respect the pre-allocated host token buffers.
        # A single R*P prefill overflows positions_np ([max_num_tokens]) when
        # Decode below schedules R*(1+K) <= max_num_tokens, so only
        # the prefill needs chunking; the nr=R decode shape is unchanged.
        reqs_per_chunk = max(1, runner.max_num_tokens // P)
        for c0 in range(0, R, reqs_per_chunk):
            chunk = new_reqs[c0 : c0 + reqs_per_chunk]
            so = SchedulerOutput.make_empty()
            so.scheduled_new_reqs = chunk
            so.num_scheduled_tokens = {r.req_id: P for r in chunk}
            so.total_num_scheduled_tokens = len(chunk) * P
            assert runner.execute_model(so) is None
            runner.sample_tokens(None)
            runner.take_draft_token_ids()
        # ---- decode all R together: real nr=R propose + verify + sample ---
        nct = [P] * R
        for t in range(n_decode):
            creq = CachedRequestData(
                req_ids=list(rids),
                new_token_ids=[],
                new_block_ids=[None] * R,
                num_computed_tokens=list(nct),
                num_output_tokens=spec_warmup_num_output_tokens(runner.requests, rids),
            )
            so = SchedulerOutput.make_empty()
            so.scheduled_cached_reqs = creq
            so.num_scheduled_tokens = {rid: 1 + K for rid in rids}
            so.total_num_scheduled_tokens = R * (1 + K)
            so.scheduled_spec_decode_tokens = {rid: [0] * K for rid in rids}
            assert runner.execute_model(so) is None
            runner.sample_tokens(None)
            runner.take_draft_token_ids()
            nct = [x + 1 for x in nct]
        if variants:
            # Mixed verify+prefill steps: R verify windows plus one prefill
            # chunk filling the budget, then two prefill requests sharing the
            # step while the first finishes, then the planned extra steps.
            # Serving runs these shapes; the decode-only steps above never
            # compile them.
            prev_ids: list[str] = []
            # Each prompt takes the blocks of its own length, after the
            # decoders' and the earlier prompts'.
            lo = 1 + R * nblk
            for vi, plist in enumerate(variants):
                extras = []
                for k_, Pk in enumerate(plist):
                    mix_nblks = [
                        group_max_num_blocks_per_req(
                            g, runner.vllm_config, min(Pk + 1 + K, runner.max_model_len)
                        )
                        for g in runner.kv_cache_config.kv_cache_groups
                    ]
                    extras.append(
                        NewRequestData(
                            req_id=f"{mix_rid}{vi}_{k_}",
                            prompt_token_ids=[0] * Pk,
                            mm_features=[],
                            sampling_params=sp,
                            pooling_params=None,
                            block_ids=spec_warmup_block_ids(mix_nblks, lo),
                            num_computed_tokens=0,
                            lora_request=None,
                            prefill_token_ids=[0] * Pk,
                        )
                    )
                    lo += sum(mix_nblks)
                if top <= lo + 1:
                    logger.warning(
                        "spec-decode warmup R=%d: %d of %d mixed steps "
                        "skipped: not enough kv blocks",
                        R,
                        len(variants) - vi,
                        len(variants),
                    )
                    break
                mix_ids.extend(e.req_id for e in extras)
                creq = CachedRequestData(
                    req_ids=list(rids),
                    new_token_ids=[],
                    new_block_ids=[None] * R,
                    num_computed_tokens=list(nct),
                    num_output_tokens=spec_warmup_num_output_tokens(
                        runner.requests, rids
                    ),
                )
                so = SchedulerOutput.make_empty()
                so.scheduled_new_reqs = extras
                so.scheduled_cached_reqs = creq
                so.num_scheduled_tokens = {rid: 1 + K for rid in rids}
                for e, Pk in zip(extras, plist):
                    so.num_scheduled_tokens[e.req_id] = Pk
                so.total_num_scheduled_tokens = R * (1 + K) + sum(plist)
                so.scheduled_spec_decode_tokens = {rid: [0] * K for rid in rids}
                # The previous variant's prefill requests finish in this
                # step, as a prompt's last chunk does in serving.
                so.finished_req_ids = set(prev_ids)
                assert runner.execute_model(so) is None
                runner.sample_tokens(None)
                runner.take_draft_token_ids()
                nct = [x + 1 for x in nct]
                prev_ids = [e.req_id for e in extras]
    except Exception as exc:
        if model_hooks(runner).warmup_failure_is_fatal(runner, exc):
            raise
        logger.exception("spec-decode warmup R=%d failed; continuing", R)
    finally:
        runner._warmup_spec_decode_cleanup(rids + mix_ids)


def warmup_spec_prompt_steps(
    runner: TPUModelRunner,
    steps: Sequence[Sequence[int]],
    greedy: bool = True,
    top_k: int = 0,
) -> None:
    """Run steps of prompts alone, one step per entry of `steps` (its prompt
    lengths): each prompt prefills whole, then drafts. A step's prompts
    finish in the next step, as in `warmup_spec_batch`; `greedy` and
    `top_k` as there."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    assert runner.speculative_config is not None
    assert runner.kv_cache_config is not None
    K = runner.speculative_config.num_speculative_tokens
    top = int(runner.kv_cache_config.num_blocks)
    sp = SamplingParams(temperature=0.0 if greedy else 1.0, top_k=top_k)
    rids: list[str] = []
    try:
        prev_ids: list[str] = []
        lo = 1
        for si, plist in enumerate(steps):
            reqs = []
            for k_, Pk in enumerate(plist):
                nblks = [
                    group_max_num_blocks_per_req(
                        g, runner.vllm_config, min(Pk + 1 + K, runner.max_model_len)
                    )
                    for g in runner.kv_cache_config.kv_cache_groups
                ]
                reqs.append(
                    NewRequestData(
                        req_id=f"__spec_warmup_p{si}_{k_}__",
                        prompt_token_ids=[0] * Pk,
                        mm_features=[],
                        sampling_params=sp,
                        pooling_params=None,
                        block_ids=spec_warmup_block_ids(nblks, lo),
                        num_computed_tokens=0,
                        lora_request=None,
                        prefill_token_ids=[0] * Pk,
                    )
                )
                lo += sum(nblks)
            if top <= lo + 1:
                logger.warning(
                    "spec-decode warmup: %d of %d prompt steps skipped: not "
                    "enough kv blocks",
                    len(steps) - si,
                    len(steps),
                )
                break
            rids.extend(r.req_id for r in reqs)
            so = SchedulerOutput.make_empty()
            so.scheduled_new_reqs = reqs
            so.num_scheduled_tokens = {r.req_id: Pk for r, Pk in zip(reqs, plist)}
            so.total_num_scheduled_tokens = sum(plist)
            so.finished_req_ids = set(prev_ids)
            assert runner.execute_model(so) is None
            runner.sample_tokens(None)
            runner.take_draft_token_ids()
            prev_ids = [r.req_id for r in reqs]
    except Exception as exc:
        if model_hooks(runner).warmup_failure_is_fatal(runner, exc):
            raise
        logger.exception("spec-decode warmup prompt steps failed; continuing")
    finally:
        runner._warmup_spec_decode_cleanup(rids)


def warmup_one_spec_request(
    runner: TPUModelRunner,
    P: int,
    idx: int,
    quiet: bool = False,
    greedy: bool = True,
    top_k: int = 0,
) -> bool:
    """Run one synthetic spec-decode request (prefill P + decodes), with
    ``top_k`` (0: none) when not ``greedy``.

    Returns True on success, False if the warmup raised (and was caught).
    The caller retries a failed bucket once: the first attempt cold-compiles
    the draft forward, and a SymInt from that cold compile can leak into the
    dynamic=False gather wrapper on the very first bucket; the retry runs with
    the forward already compiled (returning concrete-shaped tensors).
    """
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import (
        CachedRequestData,
        NewRequestData,
        SchedulerOutput,
    )

    rid = f"__spec_warmup_{idx}__"
    assert runner.speculative_config is not None
    assert runner.kv_cache_config is not None
    K = runner.speculative_config.num_speculative_tokens
    # The contexts (num_computed_tokens) to run decode steps at: a short walk
    # near the prefill.
    room = runner.max_model_len - P
    n_dec = min(max(5, K + 2), max(0, room // (1 + K) - 1))
    decode_ncts = [P + t for t in range(n_dec)]
    # Reuse low physical block ids, as in _warmup_spec_batch and vLLM's
    # LIFO reuse of freed blocks, rather than exercising the SC2-sensitive end
    # of the pool. Warmup runs before serving and tears down each request;
    # real requests overwrite their valid KV positions on first prefill.
    # Cover the highest context this request reaches, reserving block 0.
    # Count blocks per kv-cache group the way vLLM sizes that group's
    # block-table row: groups differ on hybrid models (mamba vs
    # attention), an attention block spans block_size x DCP tokens of
    # context, and the runner-level runner.block_size predates the
    # executor's post-load block-size finalization.
    # Groups get disjoint ranges (spec_warmup_block_ids).
    max_pos = min(runner.max_model_len, max([P] + decode_ncts) + (1 + K))
    top = int(runner.kv_cache_config.num_blocks)
    group_nblks = [
        group_max_num_blocks_per_req(group, runner.vllm_config, max_pos)
        for group in runner.kv_cache_config.kv_cache_groups
    ]
    if top <= sum(group_nblks) + 1:
        logger.warning("skip spec-decode warmup P=%d: not enough kv blocks", P)
        return False
    block_ids = spec_warmup_block_ids(group_nblks, 1)
    sp = SamplingParams(temperature=0.0 if greedy else 1.0, top_k=top_k)
    try:
        # ---- prefill ----
        new_req = NewRequestData(
            req_id=rid,
            prompt_token_ids=[0] * P,
            mm_features=[],
            sampling_params=sp,
            pooling_params=None,
            block_ids=block_ids,
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=[0] * P,
        )
        # The drafts each step proposes are verified by the next one, so
        # every step asks for K of them (a dynamic speculative decoding
        # schedule trims host drafts to num_spec_tokens_to_schedule).
        so = SchedulerOutput.make_empty()
        so.scheduled_new_reqs = [new_req]
        so.num_scheduled_tokens = {rid: P}
        so.total_num_scheduled_tokens = P
        so.num_spec_tokens_to_schedule = K
        assert runner.execute_model(so) is None
        runner.sample_tokens(None)
        d = runner.take_draft_token_ids()
        cur = d.draft_token_ids[0] if d and d.draft_token_ids else [0] * K
        # ---- decode steps (real propose + verify + sampling) ----
        for t, nct in enumerate(decode_ncts):
            creq = CachedRequestData(
                req_ids=[rid],
                new_token_ids=[],
                new_block_ids=[None],
                num_computed_tokens=[nct],
                num_output_tokens=spec_warmup_num_output_tokens(runner.requests, [rid]),
            )
            so = SchedulerOutput.make_empty()
            so.scheduled_cached_reqs = creq
            so.num_scheduled_tokens = {rid: 1 + K}
            so.total_num_scheduled_tokens = 1 + K
            so.num_spec_tokens_to_schedule = K
            so.scheduled_spec_decode_tokens = {rid: [int(x) for x in list(cur)[:K]]}
            assert runner.execute_model(so) is None
            runner.sample_tokens(None)
            d = runner.take_draft_token_ids()
            if d and d.draft_token_ids:
                cur = d.draft_token_ids[0]
    except Exception as exc:
        if model_hooks(runner).warmup_failure_is_fatal(runner, exc, will_retry=quiet):
            raise
        if quiet:
            # First attempt: a SymInt from the draft forward's cold compile
            # can leak into the dynamic=False gather wrapper. The caller
            # retries once (forward now compiled -> concrete shapes), so log
            # quietly and let the retry surface a genuine failure.
            # WARNING, not DEBUG: this except catches a *rank-local*
            # exception raised inside a *collective* region. The raising
            # rank unwinds and retries while its peers stay blocked in
            # the collective, so a swallowed failure here surfaces as a
            # cluster-wide hang with no log line to explain it. Keep it
            # visible even on the quiet first attempt.
            logger.warning(
                "spec-decode warmup P=%d first attempt failed; retrying. "
                "Under DP/EP this can desynchronize ranks — if startup "
                "hangs after this line, that is the cause.",
                P,
                exc_info=True,
            )
        else:
            logger.exception("spec-decode warmup P=%d failed; continuing", P)
        return False
    finally:
        runner._warmup_spec_decode_cleanup(rid)
    return True


def warmup_spec_decode_cleanup(runner: TPUModelRunner, rids: Any) -> bool:
    """Tear down the synthetic warmup request(s) so serving starts clean."""
    from vllm.v1.core.sched.output import SchedulerOutput

    cleanup_succeeded = True
    if isinstance(rids, str):
        rids = [rids]
    # Reset the two-phase guard: a half-finished step would otherwise make
    # the first real execute_model raise the "State error".
    runner.execute_model_state = None
    # The last async warmup step parks an AsyncPreResults (in-flight D2H copy
    # + optimistic 1+K placeholders) with no follower step to drain it. This
    # function drops it on every path, so wait on its copy first: dropped
    # unsynchronized, it could free a host buffer the copy is still writing.
    # No-op in sync (always None).
    if runner._pre_async_results is not None:
        try:
            runner._pre_async_results.wait_for_copy()
        except Exception:
            cleanup_succeeded = False
            logger.exception("spec-decode warmup async copy wait failed")
        runner._pre_async_results = None
    try:
        idx_map = runner.input_batch.req_id_to_index
        present = {r for r in rids if r in runner.requests or r in idx_map}
        if present:
            so = SchedulerOutput.make_empty()
            so.finished_req_ids = set(present)
            # total==0 -> _update_states removes + condenses, then early
            # return (no forward / sample_tokens needed).
            runner.execute_model(so)
            runner.execute_model_state = None
    except Exception:
        cleanup_succeeded = False
        logger.exception("spec-decode warmup drain failed")
    # Belt-and-suspenders: drop any synthetic state defensively.
    for r in rids:
        try:
            runner.requests.pop(r, None)
        except Exception:
            cleanup_succeeded = False
            logger.exception("spec-decode warmup request cleanup failed")
    for attr in ("_draft_token_ids",):
        try:
            if hasattr(runner.spec_decode_manager, attr):
                setattr(runner.spec_decode_manager, attr, None)
        except Exception:
            cleanup_succeeded = False
            logger.exception("spec-decode warmup draft cleanup failed")
    try:
        if isinstance(runner.drafter, (DFlashProposer, Eagle3Proposer)):
            runner.drafter.draft_chunks = None
    except Exception:
        cleanup_succeeded = False
        logger.exception("spec-decode warmup chunk cleanup failed")
    runner._pre_async_results = None
    runner.mm_embed_inputs = None
    if runner.input_batch.num_reqs != 0:
        cleanup_succeeded = False
        logger.warning(
            "spec-decode warmup left batch non-empty (%d)",
            runner.input_batch.num_reqs,
        )
    remaining = {
        r
        for r in rids
        if r in runner.requests or r in runner.input_batch.req_id_to_index
    }
    if remaining:
        cleanup_succeeded = False
        logger.warning("spec-decode warmup state still contains %s", sorted(remaining))
    return cleanup_succeeded
