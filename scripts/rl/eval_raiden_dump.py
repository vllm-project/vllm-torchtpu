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
"""Score a VTT_RAIDEN_DUMP snapshot of RL rollout weights on a fresh engine.

Starts an engine with the same parallelism as the dump (one rank file per TP
rank), measures GSM8K accuracy and teacher-forced logprobs with the load-time
weights, installs the dumped tensors (`RaidenWorkerSync.load_dump`) and
measures again on the same prompts and reference completions.

Example (fp4 rollout, TP8 + EP8, run on TPU):

  MOE_REQUANTIZE_WEIGHT_DTYPE=fp4 QUANTIZE_ON_LOAD_PREFIXES=experts \\
  VLLM_ALLOW_INSECURE_SERIALIZATION=1 python scripts/rl/eval_raiden_dump.py \\
      --model Qwen/Qwen3.5-35B-A3B --dump /workspace/dumps/round3

The dump must come from an engine with the same model, tensor/expert
parallelism and quantization env as this one.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

_FALLBACK_QA = [
    (
        "Natalia sold clips to 48 of her friends in April, and then she sold half "
        "as many clips in May. How many clips did Natalia sell altogether in April "
        "and May?",
        "72",
    ),
    (
        "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 "
        "minutes of babysitting. How much did she earn?",
        "10",
    ),
    (
        "James writes a 3-page letter to 2 different friends twice a week. How "
        "many pages does he write a year?",
        "624",
    ),
    (
        "Randy has 60 mango trees on his farm. He also has 5 less than half as "
        "many coconut trees as mango trees. How many trees does Randy have in all "
        "on his farm?",
        "85",
    ),
]
_SUFFIX = "\nSolve it step by step, then give the final answer after '####'."


def _log(*a):
    print("[eval_dump]", *a, flush=True)


def _gsm8k(n: int) -> list[tuple[str, str]]:
    try:
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split="test")
        return [(r["question"], r["answer"].split("####")[-1].strip()) for r in ds][:n]
    except Exception as e:  # noqa: BLE001
        _log("GSM8K unavailable, using the built-in questions:", repr(e)[:200])
        return _FALLBACK_QA


def _correct(text: str, gold: str) -> bool:
    if "####" not in text:
        return False
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.split("####")[-1])
    if not nums:
        return False
    try:
        return float(nums[0].replace(",", "").rstrip(".")) == float(
            gold.replace(",", "")
        )
    except ValueError:
        return False


def _load_rank(self, dump_dir: str) -> dict:
    sync = self.weight_transfer_engine._require_sync("load_dump")
    path = os.path.join(dump_dir, f"rank{sync.tp_rank}.pt")
    t0 = time.time()
    n = sync.load_dump(path)
    return {"rank": sync.tp_rank, "tensors": n, "secs": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--dump", default="", help="<VTT_RAIDEN_DUMP>/round<N>")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--num-questions", type=int, default=128)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--executor", default="ray")
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config.weight_transfer import WeightTransferConfig
    from vllm.inputs import TokensPrompt

    path = args.model
    if not os.path.isdir(path):
        path = snapshot_download(
            path,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.txt",
                "tokenizer*",
                "*.jinja",
            ],
        )
    tok = AutoTokenizer.from_pretrained(path)
    qa = _gsm8k(args.num_questions)
    prompts = []
    for q, _ in qa:
        text = tok.apply_chat_template(
            [{"role": "user", "content": q + _SUFFIX}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(tok(text, add_special_tokens=False)["input_ids"])

    llm = LLM(
        model=path,
        tensor_parallel_size=args.tp,
        enable_expert_parallel=True,
        max_model_len=4096,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        language_model_only=True,
        kv_cache_dtype="bfloat16",
        distributed_executor_backend=args.executor,
        weight_transfer_config=WeightTransferConfig(backend="raiden"),
    )

    def teacher_forced(seqs):
        reqs = [TokensPrompt(prompt_token_ids=p + c) for p, c in seqs]
        outs = llm.generate(reqs, SamplingParams(max_tokens=1, prompt_logprobs=0))
        return [
            np.array(
                [o.prompt_logprobs[len(p) + j][c[j]].logprob for j in range(len(c))]
            )
            for (p, c), o in zip(seqs, outs)
        ]

    def evaluate(tag, ref_seqs=None, ref_tf=None):
        sp = SamplingParams(
            n=args.samples,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            logprobs=0,
        )
        outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp)
        seqs, dec, good = [], [], 0
        for (_, gold), p, o in zip(qa, prompts, outs):
            for c in o.outputs:
                ids = list(c.token_ids)
                if not ids:
                    continue
                seqs.append((p, ids))
                dec.append(np.array([lp[t].logprob for t, lp in zip(ids, c.logprobs)]))
                good += int(_correct(c.text, gold))
        tf = teacher_forced(seqs)
        gap = np.concatenate([np.abs(a - b) for a, b in zip(dec, tf)])
        res = {
            "tag": tag,
            "accuracy": good / max(1, len(seqs)),
            "samples": len(seqs),
            "mean_len": float(np.mean([len(s[1]) for s in seqs])),
            "decode_vs_tf_mean": float(gap.mean()),
            "decode_vs_tf_max": float(gap.max()),
        }
        if ref_seqs is not None:
            now = teacher_forced(ref_seqs)
            d = np.concatenate([a - b for a, b in zip(now, ref_tf)])
            res["ref_tf_delta_mean"] = float(d.mean())
            res["ref_tf_absdelta_mean"] = float(np.abs(d).mean())
            res["ref_tf_absdelta_max"] = float(np.abs(d).max())
        _log(json.dumps(res))
        return res, seqs

    base, seqs = evaluate("load_time")
    ref_seqs = seqs[: min(len(seqs), 128)]
    ref_tf = teacher_forced(ref_seqs)
    results = [base]
    if args.dump:
        llm.collective_rpc(
            "init_weight_transfer_engine", args=({"job_name": "eval_dump"},)
        )
        _log("loaded", llm.collective_rpc(_load_rank, args=(args.dump,)))
        dumped, _ = evaluate("dump", ref_seqs, ref_tf)
        results.append(dumped)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(
                {"model": args.model, "dump": args.dump, "results": results},
                f,
                indent=1,
            )
    _log("DONE")
    os._exit(0)


if __name__ == "__main__":
    main()
