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
  scoring        top_k (<= 20), modes, routed_experts, batch_size.

Prefill mode scores each trajectory teacher-forced: the whole trajectory is
the prompt, with `prompt_logprobs`, so position j holds log p(token_j |
token_<j) from the chunked-prefill path the sampler uses for prompts.
"""

import argparse
import json
import os
import pathlib
import sys
from typing import Any

import numpy as np

from tools.rl_parity.schema import ScoreFile, load_dataset, score_file_name

MAX_TOP_K = 20


def build_llm(recipe: dict[str, Any], routed_experts: bool, max_logprobs: int):
    os.environ.update({k: str(v) for k, v in recipe.get("env", {}).items()})
    from vllm import LLM

    engine_args = dict(recipe.get("engine_args", {}))
    engine_args.setdefault("max_logprobs", max_logprobs)
    if routed_experts:
        engine_args["enable_return_routed_experts"] = True
    return LLM(model=recipe["weights"]["path"], **engine_args)


def _prompt_scores(output, token_ids: list[int], top_k: int):
    n = len(token_ids)
    logprob = np.full(n, np.nan, dtype=np.float32)
    topk_ids = np.full((n, top_k), -1, dtype=np.int32)
    topk_lp = np.full((n, top_k), np.nan, dtype=np.float32)
    rows = output.prompt_logprobs
    if rows is None or len(rows) != n:
        raise RuntimeError(
            f"request {output.request_id}: expected {n} prompt_logprobs rows, got "
            f"{None if rows is None else len(rows)}. Prefill context parallel "
            "and LoRA return none; disable them for scoring."
        )
    for j in range(1, n):
        entry = rows[j]
        logprob[j] = entry[token_ids[j]].logprob
        ranked = sorted(
            ((lp.rank, tid, lp.logprob) for tid, lp in entry.items()),
            key=lambda r: r[0],
        )[:top_k]
        for c, (_, tid, lp) in enumerate(ranked):
            topk_ids[j, c] = tid
            topk_lp[j, c] = lp
    return logprob, topk_ids, topk_lp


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


def score_prefill(llm, dataset, top_k: int, routed_experts: bool, batch_size: int):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=top_k)
    total = int(dataset.offsets[-1])
    logprob = np.full(total, np.nan, dtype=np.float32)
    topk_ids = np.full((total, top_k), -1, dtype=np.int32)
    topk_lp = np.full((total, top_k), np.nan, dtype=np.float32)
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
                    routed = np.full(
                        (total, *r.shape[1:]), np.iinfo(np.uint16).max, np.uint16
                    )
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
    modes = scoring.get("modes", ["prefill"])
    for mode in modes:
        if mode == "decode":
            # TODO: forced-token decode through a chunk processor that masks
            # all but the dataset token (logprobs are captured before it).
            raise NotImplementedError(
                "decode-mode scoring is not implemented yet; use modes: [prefill]."
            )
        if mode != "prefill":
            raise ValueError(f"unknown sampler mode {mode!r}; use prefill.")
    routed_experts = bool(scoring.get("routed_experts", False))
    dataset = load_dataset(args.dataset)
    llm = build_llm(recipe, routed_experts, top_k)
    score = score_prefill(
        llm, dataset, top_k, routed_experts, int(scoring.get("batch_size", 8))
    )
    score.save(args.out_dir / score_file_name("sampler", "prefill"))
    # The engine's worker teardown can crash the interpreter at exit after the
    # scores are on disk; exit here so the stage reports its real result.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
