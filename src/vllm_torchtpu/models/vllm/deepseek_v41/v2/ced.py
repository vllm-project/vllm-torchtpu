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
    # Set by the coordination: every participant voted to fuse and runs the
    # same token bucket, which is then the decoder bucket.
    fused: bool = False


def start_decoder_replay_coordination(
    plan: DecoderReplayPlan | None,
    num_tokens: int,
    *,
    fuse: bool = False,
    compile_sizes=(),
    fused_sizes=(),
    decode_only_rows: int | None = None,
) -> Callable[[], DecoderReplayPlan | None]:
    """Start agreeing on one decoder row bucket across EP participants.

    ``fuse`` is this participant's vote to run the encoder tail and the
    decoder as one program; the program choice must agree across EP peers,
    so the plan comes back ``fused`` only when every peer voted for it at the
    same token bucket. The returned call waits for the DP all-reduce and gives
    the coordinated plan, so the caller can enqueue other work while the
    replicas meet.

    ``decode_only_rows`` is the step's DP-wide max of scheduled tokens when no
    rank computes prompt tokens and every rank runs one forward at the same
    token bucket. Every rank then keeps all its rows in place, so the agreed
    bucket and every peer's vote follow from it without an all-reduce.
    """
    group = get_dp_group()
    if group.world_size == 1:
        return lambda: (
            replace(plan, fused=fuse and plan.padded_num_tokens == num_tokens)
            if plan
            else None
        )
    if decode_only_rows is not None:
        # Every rank carries a plan here (serving metadata; an idle rank's has
        # zero rows), so none would have forced the full bucket.
        if plan is None:
            raise ValueError("A decode-only DP step needs every rank's replay plan")
        padded = decoder_bucket(decode_only_rows, num_tokens, compile_sizes)
        fused = padded == num_tokens and num_tokens in fused_sizes
        if fused and not fuse:
            # Every peer derives `fused` from the same numbers: a rank that
            # could not fuse here would desynchronize the EP programs.
            raise RuntimeError("A decode-only DP step must replay in place")
        coordinated = replace(plan, padded_num_tokens=padded, fused=fused)
        return lambda: coordinated
    # One MAX all-reduce: the decoder bucket, a veto, and the token bucket's
    # maximum and (negated) minimum.
    count = torch.tensor(
        [
            num_tokens if plan is None else plan.padded_num_tokens,
            int(not fuse),
            num_tokens,
            -num_tokens,
        ],
        dtype=torch.int64,
        device="cpu",
    )
    work = torch.distributed.all_reduce(
        count, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group, async_op=True
    )

    def finish() -> DecoderReplayPlan | None:
        work.wait()
        if plan is None:
            return None
        padded, veto, most, neg_least = (int(v) for v in count.tolist())
        fused = not veto and most == -neg_least == padded
        return replace(plan, padded_num_tokens=padded, fused=fused)

    return finish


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
    # The runner pads the request slots past its live requests with empty
    # entries (no rows, zero lengths), which replay nothing from position 0.
    live = len(lengths)
    while (
        live
        and not (lengths[live - 1] or prompts[live - 1] or hits[live - 1])
        and bounds[live] == bounds[live - 1]
    ):
        live -= 1
    indices, replay_starts, output_bounds = [], [], [0]
    for start, end, length, prompt, hit in zip(
        bounds[:live], bounds[1 : live + 1], lengths, prompts, hits
    ):
        count = end - start
        if count < 0 or length < count or prompt < 0:
            raise ValueError("Invalid scheduled query or prompt length")
        replay_start = max(0, prompt - window, hit)
        skip = min(count, max(0, replay_start - (length - count)))
        indices.extend(range(start + skip, end))
        replay_starts.append(replay_start)
        output_bounds.append(len(indices))
    empty = len(lengths) - live
    replay_starts.extend((0,) * empty)
    output_bounds.extend((len(indices),) * empty)
    padded = decoder_bucket(len(indices), num_tokens, compile_sizes)
    return DecoderReplayPlan(
        tuple(indices), tuple(output_bounds), tuple(replay_starts), padded
    )
