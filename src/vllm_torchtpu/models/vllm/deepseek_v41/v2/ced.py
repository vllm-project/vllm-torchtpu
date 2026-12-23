"""Host planning for decoder SWA bounded replay across scheduled chunks."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
from vllm.distributed import get_dp_group


def prefix_replay_enabled(vllm_config) -> bool:
    """Whether prefix caching runs through SWA bounded replay.

    Upstream's contract: the SWA group leaves prefix caching, and the
    scheduler resumes each hit one window early so replay rebuilds it. This
    holds for CED and full execution alike. Replay requires unsharded token
    rows, so prefill context parallelism stays out.
    """
    cache_config = getattr(vllm_config, "cache_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    return bool(
        getattr(cache_config, "enable_prefix_caching", False)
        and getattr(cache_config, "swa_bounded_replay", False)
        and getattr(parallel_config, "prefill_context_parallel_size", 1) == 1
    )


@dataclass(frozen=True)
class DecoderReplayPlan:
    indices: tuple[int, ...]
    query_start_loc: tuple[int, ...]
    replay_starts: tuple[int, ...]
    padded_num_tokens: int


def empty_decoder_plan(requests: int, rows: int) -> DecoderReplayPlan:
    """A plan keeping no row of ``requests`` requests, padded to ``rows``."""
    return DecoderReplayPlan((), (0,) * (requests + 1), (0,) * requests, rows)


def start_decoder_replay_coordination(
    plan: DecoderReplayPlan | None,
    num_tokens: int,
    local_bucket_max: int = 0,
    agreed_bucket: int | None = None,
) -> Callable[[], DecoderReplayPlan | None]:
    """Start agreeing on one decoder row bucket across EP participants.

    The returned call waits for the DP all-reduce and gives the coordinated
    plan, so the caller can enqueue other work while the replicas meet.

    ``num_tokens`` is the step's token bucket, which DP lockstep already makes
    equal on every rank. When it is at most ``local_bucket_max``, every rank
    uses the whole bucket for the decoder without communicating, so the ranks
    agree without the Gloo all-reduce. Example: with ``local_bucket_max=8``, a
    decode step in bucket 4 enters the decoder with 4 rows on every rank, even
    on a rank whose plan kept 3 rows.

    ``agreed_bucket`` is the bucket every rank's all-reduce would return,
    when the caller already knows it from the DP step's own reduce
    (`step_reduce_decoder_bucket`): the ranks then agree without the Gloo
    all-reduce and the decoder bucket is unchanged.
    """
    if agreed_bucket is not None:
        agreed = replace(plan, padded_num_tokens=agreed_bucket) if plan else None
        return lambda: agreed
    if 0 < num_tokens <= local_bucket_max:
        local = replace(plan, padded_num_tokens=num_tokens) if plan else None
        return lambda: local
    group = get_dp_group()
    if group.world_size == 1:
        return lambda: plan
    count = torch.tensor(
        [num_tokens if plan is None else plan.padded_num_tokens],
        dtype=torch.int64,
        device="cpu",
    )
    work = torch.distributed.all_reduce(
        count, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group, async_op=True
    )

    def finish() -> DecoderReplayPlan | None:
        work.wait()
        return replace(plan, padded_num_tokens=int(count.item())) if plan else None

    return finish


def coordinate_decoder_replay(
    plan: DecoderReplayPlan | None, num_tokens: int, local_bucket_max: int = 0
) -> DecoderReplayPlan | None:
    """Make every EP participant enter the decoder with the same row bucket.

    Blocking form of `start_decoder_replay_coordination`.
    """
    return start_decoder_replay_coordination(plan, num_tokens, local_bucket_max)()


def decoder_buckets(num_tokens: int, compile_sizes) -> list[int]:
    """The decoder row buckets a plan for a ``num_tokens`` step can pick.

    Each stage dispatches by its own token bucket. Never introduce a second,
    independent symbolic token dimension into vLLM's guard-free full graph.
    """
    sizes = {int(n) for n in compile_sizes if 0 < int(n) <= num_tokens}
    return sorted({num_tokens, *sizes})


def decoder_bucket(kept: int, num_tokens: int, compile_sizes) -> int:
    """The smallest decoder row bucket holding ``kept`` rows (0 for none)."""
    if not kept:
        return 0
    return next(n for n in decoder_buckets(num_tokens, compile_sizes) if n >= kept)


def step_reduce_decoder_bucket(
    max_tokens: int,
    max_prompt_remainder: int,
    num_tokens: int,
    window: int,
    compile_sizes,
) -> int | None:
    """The agreed decoder bucket, when the DP step's reduce already fixes it.

    ``max_tokens`` and ``max_prompt_remainder`` are the step's DP-wide maxima
    of a rank's scheduled tokens and of a scheduled request's prompt tokens
    still to compute. A request at most ``window`` prompt tokens short keeps
    all its rows (`plan_decoder_replay`: its replay start is at most its
    computed tokens), so every rank's plan keeps all its rows, the widest
    rank's plan picks ``decoder_bucket(max_tokens)`` and no plan picks more
    than ``num_tokens``. When those two are equal, that is the all-reduce's
    result on every rank, an idle rank's full-bucket vote included. None:
    the all-reduce decides.
    """
    if max_prompt_remainder > window:
        return None
    if decoder_bucket(max_tokens, num_tokens, compile_sizes) != num_tokens:
        return None
    return num_tokens


def plan_decoder_replay(metadata, window, num_tokens, compile_sizes):
    """Keep the same prompt-tail window across every chunk and later decode.

    The encoder publishes global KV for the complete chunk before this plan
    narrows the decoder batch. With prefix caching, the cache holds no SWA
    rows, so the scheduler resumes a hit at its replay start (SWA bounded
    replay): the decoder window starts no earlier than that.
    """
    bounds = metadata.query_start_loc_cpu
    lengths = metadata.seq_lens_cpu
    prompts = metadata.prompt_lens_cpu
    hits = getattr(metadata, "replay_starts_cpu", None) or (0,) * len(lengths or ())
    if bounds is None or lengths is None or prompts is None:
        return None  # Profiling/warmup executes both stages at the full bucket.
    if (
        window < 1
        or len(bounds) != len(lengths) + 1
        or len(prompts) != len(lengths)
        or len(hits) != len(lengths)
    ):
        raise ValueError("Invalid decoder replay scheduling metadata")
    if bounds[0] != 0 or bounds[-1] > num_tokens:
        raise ValueError("Query boundaries exceed the input token bucket")
    indices, replay_starts, output_bounds = [], [], [0]
    for start, end, length, prompt, hit in zip(
        bounds, bounds[1:], lengths, prompts, hits
    ):
        count = end - start
        if count < 0 or length < count or prompt < 0:
            raise ValueError("Invalid scheduled query or prompt length")
        replay_start = max(0, prompt - window, hit)
        skip = min(count, max(0, replay_start - (length - count)))
        indices.extend(range(start + skip, end))
        replay_starts.append(replay_start)
        output_bounds.append(len(indices))
    padded = decoder_bucket(len(indices), num_tokens, compile_sizes)
    return DecoderReplayPlan(
        tuple(indices), tuple(output_bounds), tuple(replay_starts), padded
    )
