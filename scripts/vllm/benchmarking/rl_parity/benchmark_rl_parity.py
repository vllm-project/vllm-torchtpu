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
"""Measure trainer/sampler logprob parity for RL rollouts on vLLM TPU.

Three stages, each a separate process so the TPU engine and the reference
model never share one:

  sample  vLLM rollouts: sampled tokens, their decode-path logprobs, and the
          same tokens re-scored by one teacher-forced vLLM prefill.
  score   Reference logprobs from a Hugging Face transformers forward of the
          same checkpoint (FP32 or BF16 weights, FP32 log_softmax).
  report  Token- and sequence-level parity metrics as JSON and Markdown.

Example:
  python benchmark_rl_parity.py sample --model Qwen/Qwen3-0.6B --out run/
  python benchmark_rl_parity.py score --model Qwen/Qwen3-0.6B --out run/ \
      --reference-dtype float32
  python benchmark_rl_parity.py report --out run/
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

ROLLOUTS = "rollouts.jsonl"
META = "meta.json"
POSITION_BUCKETS = ((0, 64), (64, 256), (256, 1024), (1024, None))
TOKEN_THRESHOLDS = (1e-3, 1e-2, 1e-1, 1.0)
# Bands for the raw sequence ratio exp(sum d), as used by sequence-level
# truncated or masked importance sampling.
SEQ_RATIO_BANDS = ((0.5, 2.0), (0.8, 1.25))
# Band for the length-normalized ratio exp(mean d): GSPO's clip range
# (left 3e-4, right 4e-4; Zheng et al. 2025, arXiv:2507.18071, Section 5.1).
LEN_NORM_RATIO_BANDS = ((0.9997, 1.0004),)
# Tokens whose reference entropy exceeds this (nats) count as high-entropy.
HIGH_ENTROPY_NATS = 1.0
# With raw logprobs, vLLM's sampled-token logprobs match the reference only
# when no temperature scaling or filtering is applied.
SUPPORTED_TEMPERATURES = (0.0, 1.0)


# ---------------------------------------------------------------- prompts --
def load_prompts(args, tokenizer) -> list[list[int]]:
    if args.prompts_file:
        texts = [
            json.loads(line)["prompt"]
            for line in Path(args.prompts_file).read_text().splitlines()
            if line.strip()
        ]
    else:
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split="test")
        texts = [
            q + "\nPlease reason step by step, and put your final answer "
            "within \\boxed{}."
            for q in ds["question"]
        ]
    texts = texts[: args.num_prompts]
    return [chat_token_ids(tokenizer, t) for t in texts]


def chat_token_ids(tokenizer, text: str) -> list[int]:
    """Token ids of `text` as one user turn plus the assistant header."""
    out = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True,
        tokenize=True,
    )
    ids = [int(t) for t in out["input_ids"]]
    if not ids:
        raise ValueError(f"chat template produced no tokens for {text[:40]!r}")
    return ids


# ----------------------------------------------------------------- sample --
def _token_logprob(entry, token_id: int) -> float:
    return float(entry[token_id].logprob)


def engine_kwargs(args) -> dict:
    """Optional LLM(...) arguments, passed only when set on the command line."""
    optional = {
        "quantization": args.quantization,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "hf_overrides": args.hf_overrides,
        "additional_config": args.additional_config,
    }
    return {k: v for k, v in optional.items() if v is not None}


def cmd_sample(args) -> None:
    from vllm import LLM, SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    llm = LLM(
        model=args.model,
        seed=args.seed,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        max_logprobs=1,
        **engine_kwargs(args),
    )
    tokenizer = llm.get_tokenizer()
    prompts = load_prompts(args, tokenizer)
    # The prefill re-score below needs prompt + completion + 1 token.
    too_long = [
        i
        for i, p in enumerate(prompts)
        if len(p) + args.max_tokens >= args.max_model_len
    ]
    if too_long:
        raise SystemExit(
            f"{len(too_long)} prompts (first: #{too_long[0]}) do not leave room for "
            f"{args.max_tokens} tokens and the prefill re-score within "
            f"--max-model-len {args.max_model_len}"
        )

    sp = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=1.0,
        top_k=0,
        max_tokens=args.max_tokens,
        logprobs=0,
    )
    t0 = time.time()
    outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp)
    t_sample = time.time() - t0

    rows = []
    for pid, (prompt, o) in enumerate(zip(prompts, outputs)):
        for sid, c in enumerate(o.outputs):
            toks = list(c.token_ids)
            if not toks:
                continue
            rows.append(
                {
                    "prompt_id": pid,
                    "sample_id": sid,
                    "prompt_token_ids": prompt,
                    "completion_token_ids": toks,
                    "finish_reason": c.finish_reason,
                    "sampler": [_token_logprob(e, t) for e, t in zip(c.logprobs, toks)],
                }
            )

    # Teacher-forced re-score of the same tokens in one prefill.
    sp_prefill = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0)
    t0 = time.time()
    rescored = llm.generate(
        [
            {"prompt_token_ids": r["prompt_token_ids"] + r["completion_token_ids"]}
            for r in rows
        ],
        sp_prefill,
    )
    t_prefill = time.time() - t0
    for r, o in zip(rows, rescored):
        n_prompt = len(r["prompt_token_ids"])
        seq = r["prompt_token_ids"] + r["completion_token_ids"]
        r["prefill"] = [
            _token_logprob(o.prompt_logprobs[i], seq[i])
            for i in range(n_prompt, len(seq))
        ]

    with (out / ROLLOUTS).open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meta = {
        "model": args.model,
        "tp": args.tp,
        "quantization": args.quantization,
        "temperature": args.temperature,
        "n": args.n,
        "num_prompts": len(prompts),
        "num_sequences": len(rows),
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "prompts_file": args.prompts_file,
        "seed": args.seed,
        "hf_overrides": args.hf_overrides,
        "additional_config": args.additional_config,
        "sample_seconds": round(t_sample, 2),
        "prefill_seconds": round(t_prefill, 2),
    }
    (out / META).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


# ------------------------------------------------------------------ score --
def cmd_score(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    out = Path(args.out)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.reference_dtype]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.eval().to(args.reference_device)
    key = f"reference_{args.reference_dtype}"

    rows = [json.loads(line) for line in (out / ROLLOUTS).read_text().splitlines()]
    t0 = time.time()
    with torch.inference_mode():
        for i, r in enumerate(rows):
            seq = r["prompt_token_ids"] + r["completion_token_ids"]
            ids = torch.tensor([seq], device=args.reference_device)
            logits = model(ids, use_cache=False).logits[0].float()
            n_prompt = len(r["prompt_token_ids"])
            # logits[p - 1] predicts token p.
            logp = torch.log_softmax(logits[n_prompt - 1 : len(seq) - 1], dim=-1)
            tgt = torch.tensor(r["completion_token_ids"], device=logp.device)
            r[key] = logp.gather(-1, tgt[:, None])[:, 0].cpu().tolist()
            ent = -(logp.exp() * logp).sum(-1)
            r[f"{key}_entropy"] = ent.cpu().tolist()
            if (i + 1) % 16 == 0:
                print(f"scored {i + 1}/{len(rows)} ({time.time() - t0:.0f}s)")
    with (out / ROLLOUTS).open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {key} for {len(rows)} sequences in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------- report --
def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _frac_outside(xs: list[float], lo: float, hi: float) -> float:
    return sum(not (lo <= x <= hi) for x in xs) / len(xs) if xs else 0.0


def _exp(x: float) -> float:
    """exp(x), saturating to inf where math.exp would overflow."""
    return math.inf if x > 709.0 else math.exp(x)


def _ratio_quantile(log_ratios: list[float], q: float) -> float:
    """Quantile of exp(log_ratios), taken in log space so that a sequence
    with a huge log ratio cannot overflow."""
    return _exp(_quantile(log_ratios, q))


def _frac_ratio_outside(log_ratios: list[float], lo: float, hi: float) -> float:
    """Fraction of exp(log_ratios) outside [lo, hi], compared in log space."""
    return _frac_outside(log_ratios, math.log(lo), math.log(hi))


def _std(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _pearson(xs: list[float], ys: list[float]) -> float:
    """Pearson correlation; NaN when either side has no variance."""
    if len(xs) < 2:
        return float("nan")
    mx, my = _mean(xs), _mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return float("nan")
    return cov / math.sqrt(vx * vy)


def pair_metrics(
    rows: list[dict], a: str, b: str, entropy_key: str | None = None
) -> dict:
    """Parity of logprob source `a` (trainer side) against `b` (sampler side).

    d = lp_a - lp_b per token. The raw sequence log importance ratio is
    sum(d); the length-normalized one (GSPO-style) is mean(d). The
    probability-space metrics (abs(p_a - p_b) and the Pearson correlation of
    p_a with p_b) match what RL frameworks such as verl log for the
    train-inference mismatch, so the numbers can be compared directly.
    """
    diffs, abs_d, k3 = [], [], []
    probs_a, probs_b, abs_dp = [], [], []
    seq_log_ratio, seq_mean_log_ratio = [], []
    by_pos: dict[str, list[float]] = {}
    by_ent: dict[str, list[float]] = {"low_entropy": [], "high_entropy": []}
    nonfinite = 0
    for r in rows:
        if a not in r or b not in r:
            continue
        total, count = 0.0, 0
        for pos, (la, lb) in enumerate(zip(r[a], r[b])):
            if not (math.isfinite(la) and math.isfinite(lb)):
                nonfinite += 1
                continue
            d = la - lb
            diffs.append(d)
            abs_d.append(abs(d))
            k3.append(_exp(d) - 1.0 - d)
            pa, pb = math.exp(la), math.exp(lb)
            probs_a.append(pa)
            probs_b.append(pb)
            abs_dp.append(abs(pa - pb))
            total += d
            count += 1
            for lo, hi in POSITION_BUCKETS:
                if pos >= lo and (hi is None or pos < hi):
                    by_pos.setdefault(f"{lo}-{hi or 'inf'}", []).append(abs(d))
            if entropy_key and entropy_key in r:
                high = r[entropy_key][pos] > HIGH_ENTROPY_NATS
                by_ent["high_entropy" if high else "low_entropy"].append(abs(d))
        if count:
            seq_log_ratio.append(total)
            seq_mean_log_ratio.append(total / count)

    n = len(abs_d)
    return {
        "pair": f"{a} vs {b}",
        "tokens": n,
        "sequences": len(seq_log_ratio),
        "nonfinite_tokens": nonfinite,
        "token": {
            "mean_abs_diff": _mean(abs_d),
            "mean_diff": _mean(diffs),
            "p50_abs_diff": _quantile(abs_d, 0.5),
            "p99_abs_diff": _quantile(abs_d, 0.99),
            "max_abs_diff": max(abs_d) if abs_d else float("nan"),
            "mean_k3_kl": _mean(k3),
            **{
                f"frac_abs_diff_gt_{t:g}": sum(x > t for x in abs_d) / n if n else 0.0
                for t in TOKEN_THRESHOLDS
            },
        },
        "prob": {
            "mean_abs_diff": _mean(abs_dp),
            "max_abs_diff": max(abs_dp) if abs_dp else float("nan"),
            "std_abs_diff": _std(abs_dp),
            "pearson_corr": _pearson(probs_a, probs_b),
        },
        "sequence": {
            "p1_ratio": _ratio_quantile(seq_log_ratio, 0.01),
            "p50_ratio": _ratio_quantile(seq_log_ratio, 0.5),
            "p99_ratio": _ratio_quantile(seq_log_ratio, 0.99),
            **{
                f"frac_ratio_outside_{lo:g}_{hi:g}": _frac_ratio_outside(
                    seq_log_ratio, lo, hi
                )
                for lo, hi in SEQ_RATIO_BANDS
            },
            "p1_len_norm_ratio": _ratio_quantile(seq_mean_log_ratio, 0.01),
            "p50_len_norm_ratio": _ratio_quantile(seq_mean_log_ratio, 0.5),
            "p99_len_norm_ratio": _ratio_quantile(seq_mean_log_ratio, 0.99),
            **{
                f"frac_len_norm_ratio_outside_{lo:g}_{hi:g}": _frac_ratio_outside(
                    seq_mean_log_ratio, lo, hi
                )
                for lo, hi in LEN_NORM_RATIO_BANDS
            },
        },
        "mean_abs_diff_by_position": {k: _mean(v) for k, v in by_pos.items() if v},
        "mean_abs_diff_by_entropy": {k: _mean(v) for k, v in by_ent.items() if v},
    }


def report_pairs(sources: set[str]) -> list[tuple[str, str]]:
    """(trainer side, sampler side) pairs to report, headline first."""
    candidates = [
        # What a BF16 trainer would see against the rollout.
        ("reference_bfloat16", "sampler"),
        # Distance of the rollout from (near) exact math.
        ("reference_float32", "sampler"),
        # Decode path vs prefill path inside the same engine.
        ("prefill", "sampler"),
        # The BF16 floor: error from running in BF16 at all.
        ("reference_float32", "reference_bfloat16"),
        ("reference_float32", "prefill"),
        ("reference_bfloat16", "prefill"),
    ]
    return [(a, b) for a, b in candidates if a in sources and b in sources]


def entropy_key_for(sources: set[str]) -> str | None:
    """Entropy from the most precise reference available."""
    for ref in ("reference_float32", "reference_bfloat16"):
        if f"{ref}_entropy" in sources:
            return f"{ref}_entropy"
    return None


def floor_ratio(results: list[dict]) -> float | None:
    """mean |d| of FP32 reference vs sampler over the BF16 floor (FP32 vs BF16).

    About 1 means the engine adds no error beyond running in BF16 at all.
    """
    by_pair = {m["pair"]: m["token"]["mean_abs_diff"] for m in results}
    engine = by_pair.get("reference_float32 vs sampler")
    floor = by_pair.get("reference_float32 vs reference_bfloat16")
    if engine is None or not floor:
        return None
    return engine / floor


def render_markdown(meta: dict, results: list[dict]) -> str:
    lines = [
        f"# RL parity: {meta['model']} (TP={meta['tp']}, "
        f"quant={meta['quantization'] or 'none'}, T={meta['temperature']})",
        "",
        f"{meta['num_sequences']} sequences, {meta['num_prompts']} prompts, "
        f"max_tokens={meta['max_tokens']}, seed={meta['seed']}. "
        "d = lp_a - lp_b per token, in nats.",
        "",
    ]
    for key in ("hf_overrides", "additional_config"):
        if meta.get(key):
            lines += [f"`{key}`: `{json.dumps(meta[key])}`", ""]
    ratio = floor_ratio(results)
    if ratio is not None:
        lines += [
            f"Engine error over the BF16 floor: {ratio:.2f}x "
            "(mean abs d of FP32 reference vs sampler, divided by FP32 vs "
            "BF16 reference).",
            "",
        ]
    lines += [
        "## Token level",
        "",
        "| pair | tokens | non-finite | mean abs d | p99 abs d | max abs d "
        "| abs d > 0.1 | abs d > 1 | mean k3 | mean abs d low / high entropy |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    k3_note = (
        "k3 = exp(d) - 1 - d estimates KL(b || a) only when the tokens are "
        "samples from b: the pairs against `sampler`, at T=1."
    )
    if meta["temperature"] == 0:
        k3_note += " Greedy decoding does not sample, so here it is not a KL."
    for m in results:
        t, e = m["token"], m["mean_abs_diff_by_entropy"]
        ent = (
            f"{e.get('low_entropy', math.nan):.2e} / "
            f"{e.get('high_entropy', math.nan):.2e}"
        )
        lines.append(
            f"| {m['pair']} | {m['tokens']} | {m['nonfinite_tokens']} "
            f"| {t['mean_abs_diff']:.2e} | {t['p99_abs_diff']:.2e} "
            f"| {t['max_abs_diff']:.2e} | {t['frac_abs_diff_gt_0.1']:.2%} "
            f"| {t['frac_abs_diff_gt_1']:.3%} | {t['mean_k3_kl']:.2e} | {ent} |"
        )
    lines += [
        "",
        k3_note,
        "",
        "## Probability space",
        "",
        "p = exp(logprob) per token; the same statistics RL frameworks such as "
        "verl log for the train-inference mismatch.",
        "",
        "| pair | mean abs dp | max abs dp | std abs dp | Pearson r(p_a, p_b) |",
        "|---|---|---|---|---|",
    ]
    for m in results:
        p = m["prob"]
        lines.append(
            f"| {m['pair']} | {p['mean_abs_diff']:.2e} | {p['max_abs_diff']:.2e} "
            f"| {p['std_abs_diff']:.2e} | {p['pearson_corr']:.6f} |"
        )
    lines += [
        "",
        "## Sequence level",
        "",
        "Raw ratio = exp(sum d); length-normalized ratio = exp(mean d).",
        "",
        "| pair | raw ratio p1 / p50 / p99 | raw outside [0.8, 1.25] "
        "| len-norm ratio p1 / p50 / p99 "
        "| len-norm outside GSPO clip [0.9997, 1.0004] |",
        "|---|---|---|---|---|",
    ]
    for m in results:
        s = m["sequence"]
        lines.append(
            f"| {m['pair']} "
            f"| {s['p1_ratio']:.3f} / {s['p50_ratio']:.3f} / {s['p99_ratio']:.3f} "
            f"| {s['frac_ratio_outside_0.8_1.25']:.1%} "
            f"| {s['p1_len_norm_ratio']:.4f} / {s['p50_len_norm_ratio']:.4f} / "
            f"{s['p99_len_norm_ratio']:.4f} "
            f"| {s['frac_len_norm_ratio_outside_0.9997_1.0004']:.1%} |"
        )
    return "\n".join(lines) + "\n"


def cmd_report(args) -> None:
    out = Path(args.out)
    rows = [json.loads(line) for line in (out / ROLLOUTS).read_text().splitlines()]
    meta = json.loads((out / META).read_text())
    sources = set(rows[0]) if rows else set()
    ent_key = entropy_key_for(sources)
    results = [pair_metrics(rows, a, b, ent_key) for a, b in report_pairs(sources)]
    (out / "report.json").write_text(
        json.dumps(
            {"meta": meta, "floor_ratio": floor_ratio(results), "pairs": results},
            indent=2,
        )
    )
    md = render_markdown(meta, results)
    (out / "report.md").write_text(md)
    print(md)


# ------------------------------------------------------------------- main --
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="vLLM rollouts and prefill re-score")
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--num-prompts", type=int, default=64)
    s.add_argument("--prompts-file", help='JSONL with {"prompt": ...} rows')
    s.add_argument("--n", type=int, default=1)
    s.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="0 or 1 only: other values need processed logprobs from the sampler",
    )
    s.add_argument("--max-tokens", type=int, default=1024)
    s.add_argument("--max-model-len", type=int, default=4096)
    s.add_argument("--tp", type=int, default=1)
    s.add_argument(
        "--max-num-batched-tokens",
        type=int,
        help="Cap the step size; large dense models can exceed TPU VMEM at 1024",
    )
    s.add_argument("--quantization")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument(
        "--hf-overrides",
        type=json.loads,
        help='JSON, e.g. \'{"head_dtype": "float32"}\' for an FP32 lm_head',
    )
    s.add_argument(
        "--additional-config",
        type=json.loads,
        help="JSON passed to LLM(additional_config=...) for platform options",
    )

    c = sub.add_parser("score", help="Hugging Face reference logprobs")
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    c.add_argument(
        "--reference-dtype", default="float32", choices=["float32", "bfloat16"]
    )
    c.add_argument("--reference-device", default="cpu")

    r = sub.add_parser("report", help="parity metrics as JSON and Markdown")
    r.add_argument("--out", required=True)
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "sample" and args.temperature not in SUPPORTED_TEMPERATURES:
        parser.error(
            "--temperature must be 0 or 1: at other values the sampler's raw "
            "logprobs are not comparable with the reference"
        )
    {"sample": cmd_sample, "score": cmd_score, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
