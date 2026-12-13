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
"""Sampler-side scorer: vLLM with the vllm-torchtpu plugin.

Recipe keys:
  weights.path   HF model id or local dir (bf16; FP8 recipes quantize on load
                 through QUANTIZE_ON_LOAD_PREFIXES in `env`, as RL weight sync
                 hands the sampler bf16 weights).
  engine_args    passed to `vllm.LLM` unchanged.
  env            exported before vLLM is imported.
  scoring        top_k (<= 20), modes, routed_experts, batch_size,
                 decode_batch_size.

Modes (one ScoreFile each):

- prefill: the whole trajectory is the prompt, with `prompt_logprobs`, so
  position j holds log p(token_j | token_<j) from the chunked-prefill path.
- decode: forced decoding. Each assistant turn [a, b) is its own request:
  prompt token_ids[:a], then the turn decoded one token per step with
  `trace_decode_token_ids` forcing the dataset tokens, which returns the raw
  logprob of each forced token from the decode path. Every request has its
  own `cache_salt`, so its prompt is prefilled from scratch.
- replay: the rollout's multi-turn pattern. Turn k of a trajectory is
  requested only after turn k-1 finished, under one `cache_salt` per
  trajectory, so its prompt (the earlier turns, including their decoded
  tokens, plus the environment's reply) hits the prefix cache as in RL.

decode and replay score the assistant-turn tokens only (`turn_spans`, else
the loss-mask runs); other positions are NaN. Trace replay rejects
`prompt_logprobs`, and prompt-logprob requests skip the prefix cache anyway,
so prompt and environment tokens are scored by prefill mode only. With
`routed_experts`, decode and replay keep the routing of the turn tokens fed
back as decode inputs (positions a .. b-2); the rest is absent.
"""

import argparse
import dataclasses
import json
import os
import pathlib
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from tools.rl_parity.schema import (
    Dataset,
    ScoreFile,
    Trajectory,
    load_dataset,
    score_file_name,
)

MAX_TOP_K = 20
MODES = ("prefill", "decode", "replay")
FORCED_MODES = ("decode", "replay")
ROUTER_ABSENT = np.iinfo(np.uint16).max


def build_llm(
    recipe: dict[str, Any], routed_experts: bool, max_logprobs: int, trace: bool
):
    os.environ.update({k: str(v) for k, v in recipe.get("env", {}).items()})
    from vllm import LLM

    engine_args = dict(recipe.get("engine_args", {}))
    engine_args.setdefault("max_logprobs", max_logprobs)
    if routed_experts:
        engine_args["enable_return_routed_experts"] = True
    if trace:
        engine_args["enable_trace_replay"] = True
    return LLM(model=recipe["weights"]["path"], **engine_args)


def _ranked_row(
    entry: Mapping[int, Any], token: int, top_k: int
) -> tuple[float, list[tuple[int, float]]]:
    """The logprob of `token` and the top_k (id, logprob) pairs by rank."""
    ranked = sorted(
        ((lp.rank, tid, lp.logprob) for tid, lp in entry.items()),
        key=lambda r: r[0],
    )[:top_k]
    return entry[token].logprob, [(tid, lp) for _, tid, lp in ranked]


def _fill_rows(
    rows: Sequence[Mapping[int, Any]],
    tokens: Sequence[int],
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(tokens)
    logprob = np.full(n, np.nan, dtype=np.float32)
    topk_ids = np.full((n, top_k), -1, dtype=np.int32)
    topk_lp = np.full((n, top_k), np.nan, dtype=np.float32)
    for j, (entry, token) in enumerate(zip(rows, tokens, strict=True)):
        if entry is None:
            continue
        logprob[j], ranked = _ranked_row(entry, token, top_k)
        for c, (tid, lp) in enumerate(ranked):
            topk_ids[j, c] = tid
            topk_lp[j, c] = lp
    return logprob, topk_ids, topk_lp


def _prompt_scores(output, token_ids: list[int], top_k: int):
    n = len(token_ids)
    rows = output.prompt_logprobs
    if rows is None or len(rows) != n:
        raise RuntimeError(
            f"request {output.request_id}: expected {n} prompt_logprobs rows, got "
            f"{None if rows is None else len(rows)}. Prefill context parallel "
            "and LoRA return none; disable them for scoring."
        )
    return _fill_rows([None, *rows[1:]], token_ids, top_k)


def _routed(output, n: int) -> np.ndarray:
    """[n, layers, topk] uint16; row j is the routing of input token j."""
    routed = output.outputs[0].routed_experts
    if routed is None or routed.shape[0] < n:
        raise RuntimeError(
            f"request {output.request_id}: routed_experts has "
            f"{None if routed is None else routed.shape[0]} rows for {n} "
            "prompt tokens; check that no MoE layer runs a kernel that "
            "rejects routed-experts capture."
        )
    return np.asarray(routed[:n]).astype(np.uint16)


def _new_arrays(total: int, top_k: int):
    return (
        np.full(total, np.nan, dtype=np.float32),
        np.full((total, top_k), -1, dtype=np.int32),
        np.full((total, top_k), np.nan, dtype=np.float32),
    )


def score_prefill(llm, dataset, top_k: int, routed_experts: bool, batch_size: int):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=top_k)
    total = int(dataset.offsets[-1])
    logprob, topk_ids, topk_lp = _new_arrays(total, top_k)
    routed = None
    trajectories = dataset.trajectories
    for start in range(0, len(trajectories), batch_size):
        batch = trajectories[start : start + batch_size]
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=t.token_ids) for t in batch],
            params,
            use_tqdm=False,
        )
        for i, (traj, out) in enumerate(zip(batch, outputs, strict=True)):
            sl = slice(dataset.offsets[start + i], dataset.offsets[start + i + 1])
            logprob[sl], topk_ids[sl], topk_lp[sl] = _prompt_scores(
                out, traj.token_ids, top_k
            )
            if routed_experts:
                r = _routed(out, len(traj.token_ids))
                if routed is None:
                    routed = np.full((total, *r.shape[1:]), ROUTER_ABSENT, np.uint16)
                routed[sl] = r
        print(f"sampler prefill: {start + len(batch)}/{len(trajectories)}", flush=True)
    return ScoreFile(
        backend="vllm_torchtpu",
        mode="prefill",
        dataset_sha256=dataset.sha256,
        offsets=dataset.offsets,
        token_logprob=logprob,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
        routed_experts=routed,
    )


def assistant_turns(traj: Trajectory) -> list[tuple[int, int]]:
    """The [start, end) spans the policy sampled, in order: `turn_spans`, or
    the runs of loss_mask == 1 when the dataset has none."""
    if traj.turn_spans:
        spans = [(int(a), int(b)) for a, b in traj.turn_spans]
    else:
        spans, start = [], None
        for j, m in enumerate([*traj.loss_mask, 0]):
            if m and start is None:
                start = j
            elif not m and start is not None:
                spans.append((start, j))
                start = None
    prev_end = 0
    for a, b in spans:
        if not prev_end <= a < b <= len(traj.token_ids) or a == 0:
            raise ValueError(
                f"trajectory {traj.id}: turn span [{a}, {b}) is empty, overlaps "
                f"the previous one or leaves [1, {len(traj.token_ids)}]."
            )
        prev_end = b
    return spans


@dataclasses.dataclass(frozen=True)
class TurnRequest:
    traj: int  # index into the dataset
    start: int
    end: int
    cache_salt: str


def forced_waves(dataset: Dataset, mode: str) -> list[list[TurnRequest]]:
    """The turn requests of a forced mode, in waves that run one after the
    other. decode: one wave, every request salted apart. replay: wave k holds
    turn k of every trajectory, salted per trajectory, so turn k finds turns
    < k in the prefix cache."""
    if mode not in FORCED_MODES:
        raise ValueError(f"forced mode {mode!r}: choose from {FORCED_MODES}.")
    waves: list[list[TurnRequest]] = []
    for i, traj in enumerate(dataset.trajectories):
        for k, (a, b) in enumerate(assistant_turns(traj)):
            if mode == "decode":
                request = TurnRequest(i, a, b, f"{traj.id}@{a}")
                k = 0
            else:
                request = TurnRequest(i, a, b, traj.id)
            if len(waves) <= k:
                waves.append([])
            waves[k].append(request)
    return waves


def decode_scores(
    completion, trace: Sequence[int], top_k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scores of the forced tokens from one request's sample logprobs."""
    if list(completion.token_ids) != list(trace):
        raise RuntimeError(
            f"the engine emitted {len(completion.token_ids)} tokens that do not "
            f"follow the {len(trace)}-token trace: the model runner ignored "
            "SamplingParams.trace_decode_token_ids (vllm_torchtpu.runner."
            "trace_replay honors it on TPU)."
        )
    if completion.logprobs is None or len(completion.logprobs) != len(trace):
        raise RuntimeError(
            f"expected {len(trace)} sample logprob rows, got "
            f"{None if completion.logprobs is None else len(completion.logprobs)}."
        )
    return _fill_rows(completion.logprobs, trace, top_k)


def decode_routed(completion, start: int, end: int) -> np.ndarray:
    """Routing of the turn tokens fed back as decode inputs, positions
    start .. end-2: [end - 1 - start, layers, topk] uint16. The request sets
    routed_experts_prompt_start = start."""
    routed = completion.routed_experts
    want = end - 1 - start
    if routed is None or routed.shape[0] != want:
        raise RuntimeError(
            f"turn [{start}, {end}): routed_experts has "
            f"{None if routed is None else routed.shape[0]} rows, expected "
            f"{want} (positions {start}..{end - 2}, prompt start {start})."
        )
    return np.asarray(routed).astype(np.uint16)


def score_forced(
    llm,
    dataset: Dataset,
    mode: str,
    top_k: int,
    routed_experts: bool,
    batch_size: int,
) -> tuple[ScoreFile, dict]:
    """decode or replay scores, and per-request prefix-cache statistics."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    total = int(dataset.offsets[-1])
    logprob, topk_ids, topk_lp = _new_arrays(total, top_k)
    routed = None
    requests_log = []
    waves = forced_waves(dataset, mode)
    num_requests = sum(len(w) for w in waves)
    done = 0
    for wave in waves:
        for chunk_start in range(0, len(wave), batch_size):
            chunk = wave[chunk_start : chunk_start + batch_size]
            prompts, params = [], []
            for req in chunk:
                ids = dataset.trajectories[req.traj].token_ids
                prompts.append(
                    TokensPrompt(
                        prompt_token_ids=ids[: req.start], cache_salt=req.cache_salt
                    )
                )
                params.append(
                    SamplingParams(
                        max_tokens=req.end - req.start,
                        temperature=1.0,
                        logprobs=top_k,
                        trace_decode_token_ids=ids[req.start : req.end],
                        detokenize=False,
                        routed_experts_prompt_start=(
                            req.start if routed_experts else 0
                        ),
                    )
                )
            outputs = llm.generate(prompts, params, use_tqdm=False)
            for req, out in zip(chunk, outputs, strict=True):
                ids = dataset.trajectories[req.traj].token_ids
                base = int(dataset.offsets[req.traj])
                sl = slice(base + req.start, base + req.end)
                completion = out.outputs[0]
                logprob[sl], topk_ids[sl], topk_lp[sl] = decode_scores(
                    completion, ids[req.start : req.end], top_k
                )
                if routed_experts:
                    r = decode_routed(completion, req.start, req.end)
                    if routed is None:
                        routed = np.full(
                            (total, *r.shape[1:]), ROUTER_ABSENT, np.uint16
                        )
                    routed[base + req.start : base + req.end - 1] = r
                requests_log.append(
                    {
                        "trajectory": dataset.trajectories[req.traj].id,
                        "start": req.start,
                        "end": req.end,
                        "num_cached_tokens": out.num_cached_tokens,
                    }
                )
            done += len(chunk)
            print(f"sampler {mode}: {done}/{num_requests} turns", flush=True)
    cache = cache_summary(requests_log)
    print(f"sampler {mode}: prefix cache {json.dumps(cache['total'])}", flush=True)
    score = ScoreFile(
        backend="vllm_torchtpu",
        mode=mode,
        dataset_sha256=dataset.sha256,
        offsets=dataset.offsets,
        token_logprob=logprob,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
        routed_experts=routed,
    )
    return score, cache


def cache_summary(requests_log: list[dict]) -> dict:
    """Prompt tokens the prefix cache served, overall and per request."""
    prompt = sum(r["start"] for r in requests_log)
    cached = sum(r["num_cached_tokens"] or 0 for r in requests_log)
    return {
        "total": {
            "num_requests": len(requests_log),
            "prompt_tokens": prompt,
            "cached_tokens": cached,
            "cached_fraction": cached / prompt if prompt else float("nan"),
        },
        "requests": requests_log,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=pathlib.Path, required=True)
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    recipe = json.loads(args.recipe.read_text())
    scoring = recipe.get("scoring", {})
    top_k = int(scoring.get("top_k", MAX_TOP_K))
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(
            f"scoring.top_k={top_k}: vLLM caps prompt logprobs at {MAX_TOP_K}."
        )
    modes = list(scoring.get("modes", ["prefill"]))
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"unknown sampler modes {unknown}; choose from {MODES}.")
    routed_experts = bool(scoring.get("routed_experts", False))
    dataset = load_dataset(args.dataset)
    llm = build_llm(
        recipe, routed_experts, top_k, trace=any(m in FORCED_MODES for m in modes)
    )
    for mode in modes:
        if mode == "prefill":
            score = score_prefill(
                llm, dataset, top_k, routed_experts, int(scoring.get("batch_size", 8))
            )
        else:
            score, cache = score_forced(
                llm,
                dataset,
                mode,
                top_k,
                routed_experts,
                int(scoring.get("decode_batch_size", 256)),
            )
            (args.out_dir / f"sampler_{mode}_cache.json").write_text(
                json.dumps(cache, indent=1)
            )
        score.save(args.out_dir / score_file_name("sampler", mode))
    # The engine's worker teardown can crash the interpreter at exit after the
    # scores are on disk; exit here so the stage reports its real result.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
