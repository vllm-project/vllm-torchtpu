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
                 hidden_states.

`scoring.hidden_states` ({trajectories, positions, max_tokens, sublayers})
also captures the residual stream at the positions
`schema.select_hidden_positions` picks (see `vllm_hidden_capture`). The
selected trajectories are scored one per `generate`, and their scores come
from that same pass.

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

from tools.rl_parity.backends import vllm_hidden_capture
from tools.rl_parity.schema import (
    HiddenFile,
    ScoreFile,
    hidden_file_name,
    hidden_point_names,
    load_dataset,
    score_file_name,
    select_hidden_positions,
)

MAX_TOP_K = 20


def build_llm(
    recipe: dict[str, Any],
    routed_experts: bool,
    max_logprobs: int,
    hidden: dict | None = None,
):
    os.environ.update({k: str(v) for k, v in recipe.get("env", {}).items()})
    from vllm import LLM

    engine_args = dict(recipe.get("engine_args", {}))
    engine_args.setdefault("max_logprobs", max_logprobs)
    if routed_experts:
        engine_args["enable_return_routed_experts"] = True
    if hidden is not None:
        # Read by the workers, which inherit this environment.
        os.environ[vllm_hidden_capture.SUBLAYERS_ENV] = str(
            int(bool(hidden.get("sublayers", False)))
        )
        engine_args["worker_extension_cls"] = (
            f"{vllm_hidden_capture.__name__}.HiddenCaptureExtension"
        )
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


class _HiddenRows:
    """Collects the workers' captured rows into one `HiddenFile`."""

    def __init__(self, dataset, positions: dict[int, np.ndarray], spec: dict):
        self.dataset = dataset
        self.positions = positions
        self.spec = spec
        self.parts: list[tuple[np.ndarray, np.ndarray]] = []

    def capture(self, llm, index: int, generate, part: pathlib.Path):
        llm.collective_rpc(
            "rl_parity_hidden_begin", args=(self.positions[index].tolist(),)
        )
        outputs = generate()
        counts = llm.collective_rpc("rl_parity_hidden_end", args=(str(part),))
        if counts[0] is None:
            raise RuntimeError("the first worker is not the first TP rank.")
        with np.load(part) as z:
            local, vectors = z["positions"], z["vectors"]
        part.unlink()
        if not np.array_equal(local, self.positions[index]):
            raise RuntimeError(
                f"trajectory {index}: captured positions {local.size} differ "
                f"from the {self.positions[index].size} wanted; was the prompt "
                "read from the prefix cache?"
            )
        self.parts.append((local + self.dataset.offsets[index], vectors))
        return outputs

    def result(self) -> HiddenFile:
        positions = np.concatenate([p for p, _ in self.parts])
        vectors = np.concatenate([v for _, v in self.parts])
        order = np.argsort(positions, kind="stable")
        num_layers = (vectors.shape[1] - 2) // (2 if self.spec.get("sublayers") else 1)
        return HiddenFile(
            backend="vllm_torchtpu",
            dataset_sha256=self.dataset.sha256,
            points=hidden_point_names(num_layers, bool(self.spec.get("sublayers"))),
            positions=positions[order],
            vectors=vectors[order],
            dtype="bfloat16" if vectors.dtype == np.uint16 else "float32",
        )


def score_prefill(
    llm,
    dataset,
    top_k: int,
    routed_experts: bool,
    batch_size: int,
    hidden: _HiddenRows | None = None,
    scratch: pathlib.Path | None = None,
):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=top_k)
    total = int(dataset.offsets[-1])
    logprob = np.full(total, np.nan, dtype=np.float32)
    topk_ids = np.full((total, top_k), -1, dtype=np.int32)
    topk_lp = np.full((total, top_k), np.nan, dtype=np.float32)
    routed = None
    trajectories = dataset.trajectories
    captured = set(hidden.positions) if hidden is not None else set()
    batches = [[i] for i in sorted(captured)]
    rest = [i for i in range(len(trajectories)) if i not in captured]
    batches += [rest[s : s + batch_size] for s in range(0, len(rest), batch_size)]
    done = 0
    for batch in batches:
        prompts = [
            TokensPrompt(prompt_token_ids=trajectories[i].token_ids) for i in batch
        ]

        def generate(prompts=prompts):
            return llm.generate(prompts, params, use_tqdm=False)

        if batch[0] in captured:
            outputs = hidden.capture(
                llm, batch[0], generate, scratch / "hidden_part.npz"
            )
        else:
            outputs = generate()
        for i, out in zip(batch, outputs, strict=True):
            traj = trajectories[i]
            sl = slice(dataset.offsets[i], dataset.offsets[i + 1])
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
        done += len(batch)
        print(f"sampler prefill: {done}/{len(trajectories)}", flush=True)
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
    spec = scoring.get("hidden_states")
    hidden = (
        _HiddenRows(dataset, select_hidden_positions(dataset, spec), spec)
        if spec
        else None
    )
    llm = build_llm(recipe, routed_experts, top_k, spec)
    score = score_prefill(
        llm,
        dataset,
        top_k,
        routed_experts,
        int(scoring.get("batch_size", 8)),
        hidden,
        args.out_dir,
    )
    score.save(args.out_dir / score_file_name("sampler", "prefill"))
    if hidden is not None:
        hidden.result().save(args.out_dir / hidden_file_name("sampler"))
    # The engine's worker teardown can crash the interpreter at exit after the
    # scores are on disk; exit here so the stage reports its real result.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
