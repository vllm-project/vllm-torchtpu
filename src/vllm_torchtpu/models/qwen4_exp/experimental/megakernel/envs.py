# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
"""Environment knobs the Qwen3.8 megakernel reads.

The served reference tree read these through the shared
``vllm_torchtpu/envs.py``. They moved here with the megakernel, unchanged: same
names, same parsers (copied from the reference ``envs.py``), same defaults.
Reads are lazy (``envs.NAME``).
``enable_envs_cache`` / ``freeze_reads`` mirror the shared module's, for the
same call sites (after service init / after warmup).
"""

import functools
import os
import sys
from collections.abc import Callable
from typing import Any

_TRUE_STRINGS = ("true", "1", "yes", "on")
_FALSE_STRINGS = ("false", "0", "no", "off")


def env_bool(env_name: str, default: bool = False) -> Callable[[], bool]:
    """
    Accepts numeric strings ("0", "1"), boolean strings ("true", "false"),
    and the yes/no and on/off spellings, in any case. Anything else raises:
    a misspelled flag is a launch-script bug, and silently falling back to
    the default hides it until someone wonders why the knob did nothing.
    """

    def _get_bool_env() -> bool:
        value = os.getenv(env_name)  # experimental-env-read: MK knob
        if value is None or value.strip() == "":
            return default

        value_lower = value.strip().lower()
        if value_lower in _TRUE_STRINGS:
            return True
        if value_lower in _FALSE_STRINGS:
            return False
        raise ValueError(
            f"Invalid boolean value '{value}' for {env_name}. "
            f"Valid options: {_TRUE_STRINGS + _FALSE_STRINGS} "
            f"(any case)."
        )

    return _get_bool_env


def env_int(env_name: str, default: int) -> Callable[[], int]:
    """Integer knob with a default. An unparseable value raises rather than
    falling back, for the same reason as ``env_bool``."""

    def _get_int_env() -> int:
        value = os.getenv(env_name)  # experimental-env-read: MK knob
        if value is None or value.strip() == "":
            return default
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}: must be an integer."
            ) from exc

    return _get_int_env


def env_nonnegative_int(env_name: str, default: int) -> Callable[[], int]:
    """Integer knob that must not be negative.

    Pool sizes and slot counts use this. A negative value is rejected rather
    than clamped: it reaches ``ThreadPoolExecutor(max_workers=...)`` and
    similar, where silently substituting the default hides the typo and the
    process runs with a pool size nobody asked for.
    """
    parse_int = env_int(env_name, default)

    def _get_nonnegative_int_env() -> int:
        value = parse_int()
        if value < 0:
            raise ValueError(f"Invalid value '{value}' for {env_name}: must be >= 0.")
        return value

    return _get_nonnegative_int_env


def env_float(env_name: str, default: float) -> Callable[[], float]:
    """Float knob with a default. An unparseable value raises."""

    def _get_float_env() -> float:
        value = os.getenv(env_name)  # experimental-env-read: MK knob
        if value is None or value.strip() == "":
            return default
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}: must be a number."
            ) from exc

    return _get_float_env


def env_str(env_name: str, default: str) -> Callable[[], str]:
    """String knob with a default, surrounding whitespace stripped."""

    def _get_str_env() -> str:
        value = os.getenv(env_name)  # experimental-env-read: MK knob
        if value is None:
            return default
        return value.strip()

    return _get_str_env



environment_variables: dict[str, Callable[[], Any]] = {
    # Qwen4-exp pooled QSA: write compressed keys with the run-based writer
    # (kernels/qwen4_exp/compressed_write.py): one DMA per run of consecutive
    # pair rows, all in flight, instead of per-tile / per-row serial writes.
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": env_bool(
        "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE", default=True
    ),
    # With VLLM_TPU_QSA_COMPRESSED_RUN_WRITE: steps with fewer key rows keep the
    # tiled writer (the run writer is slower on decode-sized steps).
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE_MIN_TOKENS": env_nonnegative_int(
        "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE_MIN_TOKENS", 512
    ),
    # With VLLM_TPU_QSA_MAIN_KV_DCP: the MTP draft layers' main KV split the
    # same way (otherwise the draft keeps whole pages).
    "VLLM_TPU_QSA_MTP_KV_DCP": env_bool("VLLM_TPU_QSA_MTP_KV_DCP"),
    # With VLLM_TPU_QSA_MAIN_KV_DCP and VLLM_TPU_QSA_MTP_KV_DCP: compressed keys
    # split the same way; each rank scores its owned groups and the pair merges
    # the local top-k lists into the exact global selection.
    "VLLM_TPU_QSA_COMPRESSED_DCP": env_bool("VLLM_TPU_QSA_COMPRESSED_DCP"),
    # Whole-step megakernel decode: write all QSA layers' step tokens with
    # layer-stacked ops (one main K/V scatter, one compressed-key writer call)
    # instead of one writer sequence per layer. Steps that are not a multiple of
    # 128 tokens only; same pool bytes.
    "VLLM_TPU_MK_STACKED_QSA_WRITES": env_bool("VLLM_TPU_MK_STACKED_QSA_WRITES"),
    # With the stacked writes: the compressed keys of all layers go out in one
    # kernel step with concurrent DMAs (`write_compressed_pairs_unique`) instead
    # of one ordered grid step per row. Same pool bytes.
    "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE": env_bool("VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE"),
    # Whole-step megakernel: the target model's HC mix weights (layers 3..46, HC of
    # the mixer and the MoE) stream as FP8 E4M3 with per-output-column scales. The
    # draft (MTP) and the layers outside the whole-step kernel keep BF16 HC.
    "VLLM_TPU_MK_HC_FP8": env_bool("VLLM_TPU_MK_HC_FP8"),
    # Megakernel failures (setup, self-check, a failed call, MTP tail / MK draft setup)
    # raise by default; =1 restores the old stock fallback (draft kernels detached).
    "VLLM_TPU_MK_ALLOW_FALLBACK": env_bool("VLLM_TPU_MK_ALLOW_FALLBACK"),
    # Whole-step GDN checkpoint scatter: 16 staging slots / 12 loads in flight from 64
    # checkpoints (the default deep ring starts at 144). Same pool bytes.
    "VLLM_TPU_MK_SCATTER_DEEP": env_bool("VLLM_TPU_MK_SCATTER_DEEP"),
    # Whole-step megakernel with VLLM_TPU_STAGED_WALK_STACKED: the GDN layers' metadata go
    # to the call as the walk's two stacks + a row index + the shared read offsets /
    # query_start_loc / seq_lens (6 operands instead of 5 per GDN layer). Same values.
    "VLLM_TPU_MK_STACKED_MAMBA_OPERANDS": env_bool("VLLM_TPU_MK_STACKED_MAMBA_OPERANDS"),
    # Whole-step megakernel: per-row-bucket tile / tunable overrides (BUCKET_TUNE in
    # qwen38_wholestep_call). Layout-only entries keep the bytes; see its comments.
    "VLLM_TPU_MK_BUCKET_TUNE": env_bool("VLLM_TPU_MK_BUCKET_TUNE"),
    # Whole-step megakernel: routed-row bucketing in the PIPE_EP expert loop (each
    # expert's e13 / e2 on its gathered routed rows; MoETunables.row_bucket).
    "VLLM_TPU_MK_ROW_BUCKET": env_bool("VLLM_TPU_MK_ROW_BUCKET"),
    # Whole-step megakernel: MTP draft step 0 (draft layer, final mixer, lm_head,
    # greedy pick, carry) as one kernel call (megakernel_runtime.qwen38_draft). Draft
    # weights at checkpoint precision (FP8 routed experts, BF16 elsewhere; no HC FP8).
    # Needs the whole-step MK and the fused loop.
    "VLLM_TPU_MK_DRAFT": env_bool("VLLM_TPU_MK_DRAFT"),
    # With VLLM_TPU_MK_DRAFT: the fused loop's steps 1..K-1 through the MK draft call
    # too (else only draft step 0). Off: at T=1 the call is slower than stock
    # (16 request slots per kernel tile; j-1767564a).
    "VLLM_TPU_MK_DRAFT_LOOP": env_bool("VLLM_TPU_MK_DRAFT_LOOP"),
    # With VLLM_TPU_MK_DRAFT and VLLM_TPU_FUSED_DRAFT_LOOP (not MK_DRAFT_LOOP): MK
    # draft step 0 and the stock loop steps 1..K-1 in one compiled program
    # (mtp_fused_loop._MkDraftStep0Loop), one host launch per decode step for the
    # draft instead of two; the loop runs at the request capacity. Same tokens.
    # Needs MOE_FUSED_EP_SORTED_GATHER: one program's Pallas kernels must share a
    # device order, and only that flag puts the draft MoE's EP mesh in the MK
    # draft kernel's (rank) order; without it the program fails to compile.
    "VLLM_TPU_MK_DRAFT_FUSED_LOOP": env_bool("VLLM_TPU_MK_DRAFT_FUSED_LOOP"),
    # With VLLM_TPU_QSA_DRAFT_SHARED_SELECTION and the MTP tail kernel
    # (VLLM_TPU_MEGAKERNEL=...,mtp=1): the draft's fused-loop steps write main K/V
    # only, not the indexer's ring rows, tags and compressed keys. Those steps attend
    # the carried selection, and every position they write is a verify row of the
    # next step, whose draft step 0 rewrites it before any indexer reads it.
    "VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY": env_bool("VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY"),
    # Whole-step QSA selection: the per-row id copies into SMEM and the new group's
    # loads / stores are issued together and waited once instead of in start-wait
    # pairs (distinct destinations; same bytes).
    "VLLM_TPU_MK_QSEL_ASYNC": env_bool("VLLM_TPU_MK_QSEL_ASYNC"),
    # Whole-step QSA cross-request prefetch (exact: same copies and math, only the DMA
    # schedule changes). Bit mask. 1: the union attention's tile stream continues across
    # requests (request q+1's ids staged and its first tiles issued while request q's last
    # tiles compute; exos: +10..+113 us per call, the stream is issue-bound). 2: the request
    # loop's per-request loads (raw ring row, RoPE row, recent tile's pool rows) are issued one
    # request ahead (`wholeloop=1`). 2 is the useful setting; 3 = both. The main whole-step
    # call adds bit 0 to 2 from VLLM_TPU_MK_QSA_XREQ_STREAM_ROWS rows on.
    "VLLM_TPU_MK_QSA_XREQ_PREFETCH": env_int("VLLM_TPU_MK_QSA_XREQ_PREFETCH", 0),
    # Whole-step main call with VLLM_TPU_MK_QSA_XREQ_PREFETCH bit 1: from this many rows on,
    # bit 0 too (the union tile stream across requests). tpu_bench_wholestep_call, served
    # env: scoped kernel -21 / -49 / -105 us at b16 / b32 / b64, +6 us at b8. 0 = never.
    "VLLM_TPU_MK_QSA_XREQ_STREAM_ROWS": env_int("VLLM_TPU_MK_QSA_XREQ_STREAM_ROWS", 16),
    # Whole-step QSA selection: the threshold bisection and the per-row compaction scan
    # only the score rows that hold visible groups (n_vis) instead of all max_groups / 128
    # (exact: the rows past n_vis are invisible and add nothing). 2: also the union
    # compaction of union attention (slot windows past the union skipped).
    "VLLM_TPU_MK_QSA_SELECT_NVIS": env_int("VLLM_TPU_MK_QSA_SELECT_NVIS", 0),
    # Whole-step megakernel: the sublayer all-reduce of buckets up to 8 rows runs hier=1
    # (2 rounds, full-width pair sum) instead of hier=2 (3 rounds). Exact: both round each
    # pair sum to bf16 and add the 4 pair sums in f32 in pair order; the consumer
    # (HCBlock._combine) rounds the total to bf16, which hier=2 already did
    # (tests/megakernel/test_stream_comm.py). exos c16 env ctx 20K: b4 -29, b8 -43 us per
    # call, same output hash; b16 +44, b32 +241 (kept on hier=2).
    "VLLM_TPU_MK_AR_HIER_SMALL": env_bool("VLLM_TPU_MK_AR_HIER_SMALL"),
    # Whole-step megakernel MoE: each rank also holds copies of N experts of the other
    # ranks per layer (owner (r + 1 + k % 7) % 8, `default_eplb_cores`), and every layer
    # moves hit experts that have a copy from loaded to less loaded ranks (R - 1 rounds
    # of pairwise balancing, `MoETunables.copy_rounds`), so the busiest rank streams
    # fewer expert weights. N x 4.9 MB per layer and rank, allocated after the KV pool.
    # Not bit-identical: a moved expert's output joins another rank's partial, which is
    # rounded to BF16 before the all-reduce (tolerance-level change, like any change of
    # the reduction grouping). 0: no copies; at most E / R - 1.
    "VLLM_TPU_MK_EXPERT_COPIES": env_int("VLLM_TPU_MK_EXPERT_COPIES", 0),
    # Whole-step megakernel QSA (sharded selection + union attention, not compressed-key
    # DCP): the selection exchange and the union exchange of each QSA layer go out as one
    # all-gather (`QSAFullIndexedBlock.xmerge`). Exact: same int32 payloads, one transfer.
    "VLLM_TPU_MK_QSA_XMERGE": env_bool("VLLM_TPU_MK_QSA_XMERGE"),
    # Whole-step megakernel (main call, with `wholeloop=1`): the QSA request loops stop
    # after the last live request (`skip_idle`, as the MK draft already does), so the idle
    # request slots of a bucket's tile do no work. Live rows are byte-identical.
    "VLLM_TPU_MK_WHOLE_SKIP_IDLE": env_bool("VLLM_TPU_MK_WHOLE_SKIP_IDLE"),
    # Whole-step megakernel QSA union attention without main-KV DCP: 2 or 4 ranks sharing a
    # KV head split each request's union tiles and combine their partials by LSE
    # (`QSAFullIndexedBlock.union_split`; the main-KV DCP combine's math). 0 = off. Not
    # bit-exact: f32 rounding of the combine.
    "VLLM_TPU_MK_QSA_UNION_SPLIT": env_int("VLLM_TPU_MK_QSA_UNION_SPLIT", 0),
    # Whole-step megakernel (main call): each QSA layer copies its table rows before its HC
    # mix and issues the request loop's first loads before the projection
    # (`QSAFullStepBlock.early_loads`). Exact: scheduling only.
    "VLLM_TPU_MK_QSA_EARLY_LOADS": env_bool("VLLM_TPU_MK_QSA_EARLY_LOADS", default=True),
    # Whole-step megakernel (main call), at most R / 2 request slots: a core pair scores each
    # request, half its key chunks each (`QSAFullStepBlock.pair_score`). Exact with the
    # served replicated indexer state.
    "VLLM_TPU_MK_QSA_PAIR_SCORE": env_bool("VLLM_TPU_MK_QSA_PAIR_SCORE", default=True),
    # Whole-step megakernel: each GDN layer's pool state copies start before its HC mix
    # (`Qwen38PoolGDN.state_prefetch`). Exact: scheduling only.
    "VLLM_TPU_MK_GDN_STATE_PREFETCH": env_bool(
        "VLLM_TPU_MK_GDN_STATE_PREFETCH", default=True
    ),
    # Whole-step megakernel: also run the last QSA layer (model layer 47) in the whole-step
    # call, as a one-layer kernel after layers 3..46, its step tokens written with theirs;
    # the stock L47 attention core and last segment kernel are skipped.
    "VLLM_TPU_MK_WHOLE_L47": env_bool("VLLM_TPU_MK_WHOLE_L47"),
    # Whole-step megakernel: layers 3..47 in ONE kernel (L = 45, a partial last cycle of
    # its QSA layer) instead of VLLM_TPU_MK_WHOLE_L47's second one-layer kernel; implies
    # the L47 plumbing (cache writes, stock L47 skipped).
    "VLLM_TPU_MK_WHOLE_L45": env_bool("VLLM_TPU_MK_WHOLE_L45"),
    # Qwen4-exp pooled QSA decode/verify steps: write main KV, compressed
    # indexer keys and the raw ring/tags of a layer with one Pallas kernel
    # whose row DMAs are all in flight together, and read the ring with every
    # request's DMA outstanding. Prefill-sized steps keep the tiled writers.
    "VLLM_TPU_QSA_FUSED_KV_WRITE": env_bool(
        "VLLM_TPU_QSA_FUSED_KV_WRITE", default=False
    ),
    # Qwen3.8 megakernel with PLE CPU offload: the segment / whole-step programs take the
    # PLE layer's rows from the host lookup instead of refusing to run (the kernels never
    # read the PLE table; only apply_ple before the PLE layer's head group does).
    "VLLM_TPU_MK_HOST_PLE": env_bool("VLLM_TPU_MK_HOST_PLE"),
    # Qwen4Exp PLE decode trim, same bytes: on steps of <= 8 tokens the head
    # groups' n-gram rows ride the token-embedding all-reduce as integer-valued
    # BF16 lanes (one collective instead of two).
    "VLLM_TPU_MK_PLE_TRIM": env_bool("VLLM_TPU_MK_PLE_TRIM"),
    # Qwen3.8 whole-step megakernel: build the QSA layers' page tables and read their rings
    # for all layers at once (one ring-read call) instead of per layer; same values.
    "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS": env_bool("VLLM_TPU_MK_WHOLE_BATCHED_INPUTS"),
    # Run an MTP draft's loop steps 1..K-1 as one compiled program
    # (spec_decode/mtp_fused_loop.py). Off by default: one program per step.
    # TODO: support the two cases that still take the per-step loop:
    #   - GLM-5.2 / Gemma-4 MTP: IndexShare's per-chunk top-k restore, and a
    #     KV-sharing draft's fixed positions and seq_lens.
    #   - EP-DP lockstep: run_dp_dummy_draft only replays the per-step
    #     collective trace.
    "VLLM_TPU_FUSED_DRAFT_LOOP": env_bool("VLLM_TPU_FUSED_DRAFT_LOOP"),
    # Steady-decode forward plumbing per padded bucket: the token-padding mask
    # becomes one owned device buffer per (valid, padded) rows key, swapped in
    # instead of rebuilt and copied synchronously each step, and the whole-step
    # megakernel call's contexts are resolved once (token_padding.py,
    # qwen38_driver.py). Same values, same graph inputs.
    "VLLM_TPU_PREFLAT_FWD_ARGS": env_bool("VLLM_TPU_PREFLAT_FWD_ARGS"),
    # Qwen3.8 megakernel try_forward host bookkeeping per step: the real-traffic
    # gate is read only when a shadow check can use it, the whole-step context
    # check runs once per step instead of twice, and the step-mix total is a
    # running count. Same decisions, counters, logs and outputs
    # (qwen38_driver.py).
    "VLLM_TPU_MK_TRYFWD_LEAN": env_bool("VLLM_TPU_MK_TRYFWD_LEAN"),
    # With VLLM_TPU_STAGED_WALK_CLASS_GATHER: the staged walk returns each
    # block-geometry class's mamba state / checkpoint ids as one [G, n] /
    # [G, n, W] stack (2 outputs per class instead of 2 per mamba group);
    # each group's metadata reads its row in-graph
    # (StackedMambaAttentionMetadata). Same values.
    "VLLM_TPU_STAGED_WALK_STACKED": env_bool("VLLM_TPU_STAGED_WALK_STACKED"),
    # With VLLM_TPU_DRAFT_SHARD_ARGMAX: the draft's greedy token multiplies an
    # FP8 copy of its vocab shard of the lm_head (per-row scales, built once
    # after load) with the hidden state quantized to FP8 per token, instead of
    # the BF16 weight and hidden, halving the bytes each draft step streams.
    # Changes draft tokens near ties only, so acceptance, never the verified
    # output.
    # The MTP greedy tail kernel (VLLM_TPU_MEGAKERNEL=...,mtpgreedy=1) and the MK draft
    # step (VLLM_TPU_MK_DRAFT) follow this flag for their in-kernel heads: FP8 weights
    # with per-column scales, BF16 activations.
    "VLLM_TPU_DRAFT_LM_HEAD_FP8": env_bool("VLLM_TPU_DRAFT_LM_HEAD_FP8", default=False),
    # MTP draft step 0 on a draft declaring `supports_draft_rows` (Qwen4Exp):
    # write the draft layer's caches for every token of the target's step but
    # run attention, MoE and hyper-connections only at each request's last
    # token, the rows that produce a draft. Off by default until validated on
    # TPU. Not used with IndexShare, context parallelism or EP-DP lockstep.
    "VLLM_TPU_MTP_DRAFT_ROWS": env_bool("VLLM_TPU_MTP_DRAFT_ROWS"),
    # Enable and configure the fused Pallas megakernel ("1"/"true" for defaults,
    # "ep"/"tp" for mode, or "mode=tp,buckets=8:16:32,verify_buckets=4:8:16,ab=1").
    "VLLM_TPU_MEGAKERNEL": env_str("VLLM_TPU_MEGAKERNEL", ""),
    # Qwen3.8 megakernel: boundary-friendly kernel operands (flat smalls, fresh
    # tensors, small packed operands round-tripped through the host). torch_tpu
    # re-materializes a buffer with an in-place slice write or a dtype view on
    # every call (~22 as_strided/step, ~1 ms); exact, so on by default.
    "VLLM_TPU_MK_OWN_OPERANDS": env_bool("VLLM_TPU_MK_OWN_OPERANDS", True),
    "VLLM_TPU_MK_OPERAND_DUMP": env_bool("VLLM_TPU_MK_OPERAND_DUMP", False),
    "VLLM_TPU_MK_STEP_MIX_INTERVAL_S": env_float(
        "VLLM_TPU_MK_STEP_MIX_INTERVAL_S", 10.0
    ),
    "CDK_OUTPUT_DIR": env_str("CDK_OUTPUT_DIR", "/tmp/cdk_output"),
}


def __getattr__(name: str) -> Any:
    """Gets environment variables lazily."""
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def enable_envs_cache() -> None:
    """Cache every variable from now on (reference ``envs.enable_envs_cache``)."""
    global __getattr__
    __getattr__ = functools.cache(__getattr__)
    for key in environment_variables:
        __getattr__(key)


def freeze_reads() -> None:
    """Keep each variable as a module attribute on its first read from now on
    (reference ``envs.freeze_reads``)."""
    global __getattr__
    if getattr(__getattr__, "_tpu_frozen", False):
        return
    module = sys.modules[__name__]

    def _getattr_and_keep(name: str) -> Any:
        if name in environment_variables:
            value = environment_variables[name]()
            setattr(module, name, value)
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    _getattr_and_keep._tpu_frozen = True  # type: ignore[attr-defined]
    __getattr__ = _getattr_and_keep


def __dir__() -> list[str]:
    return list(environment_variables.keys())


# Reference `tpu_compiler._TPU_COMPILE_ENV_IGNORED` entries among these knobs:
# diagnostics only, they never change a compiled program.
_COMPILE_KEY_IGNORED = frozenset(
    {"CDK_OUTPUT_DIR", "VLLM_TPU_MK_OPERAND_DUMP", "VLLM_TPU_MK_STEP_MIX_INTERVAL_S"}
)


def compile_key_factors(vllm_config: Any = None) -> dict[str, Any]:
    """These knobs' compile-cache key factors.

    The reference hashed every shared-registry variable (which held these
    knobs) except the ignored ones; same map, for
    `register_compile_cache_key(env_factors=)`.
    """
    factors = {}
    for name, getter in environment_variables.items():
        if name in _COMPILE_KEY_IGNORED:
            continue
        try:
            factors[name] = getter()
        except Exception:  # the reference skipped (and logged) an unparseable value
            continue
    return {"mk_env": factors}
