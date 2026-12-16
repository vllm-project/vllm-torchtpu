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
"""Builds a frozen trajectory dataset by sampling with a sampler recipe.

Prompts JSONL, one record per trajectory:
  {"id": str, "source": str,
   "messages": [...] | "text": str | "prompt_token_ids": [int],
   "truncate_to": int (optional; keep the first N prompt tokens),
   "followups": [str] (optional; user turns appended after each EOS),
   "max_tokens": int | [int] (optional; per assistant turn, a list gives
                 one cap per turn)}

Every assistant turn is sampled at `--temperature`; its tokens get
loss_mask = 1, the prompt and follow-up turns loss_mask = 0. A turn that hits
`max_tokens` ends the trajectory. Follow-ups are appended as text rendered by
`--followup-template` right after the generated end-of-turn token, so the
token ids the model produced are kept exactly (no detokenize/retokenize).
"""

import argparse
import json
import pathlib
import sys

import yaml

from tools.rl.parity.core.config import apply_overrides
from tools.rl.parity.core.schema import Trajectory, save_dataset
from tools.rl.parity.datasets.registry import resolve_suite
from tools.rl.parity.sampler.score import build_llm

CHATML_FOLLOWUP = "\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
# Qwen3 / Qwen3.5 thinking models open every assistant turn with "<think>\n".
CHATML_THINKING_FOLLOWUP = CHATML_FOLLOWUP + "<think>\n"
FOLLOWUP_TEMPLATES = {
    "chatml": CHATML_FOLLOWUP,
    "chatml-thinking": CHATML_THINKING_FOLLOWUP,
}


def _prompt_ids(record: dict, tokenizer) -> list[int]:
    if "prompt_token_ids" in record:
        ids = list(record["prompt_token_ids"])
    elif "messages" in record:
        # Render to text and encode: tokenize=True returns a BatchEncoding in
        # recent transformers, not a list of ids.
        text = tokenizer.apply_chat_template(
            record["messages"], tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
    elif "text" in record:
        ids = tokenizer.encode(record["text"], add_special_tokens=False)
    else:
        raise ValueError(
            f"prompt {record.get('id')}: give one of prompt_token_ids, messages "
            "or text."
        )
    if "truncate_to" in record:
        ids = ids[: record["truncate_to"]]
    return ids


def _turn_cap(state: dict, default: int) -> int:
    cap = state["record"].get("max_tokens", default)
    if isinstance(cap, list):
        return cap[min(len(state["turns"]), len(cap) - 1)]
    return cap


def build(llm, records: list[dict], args) -> list[Trajectory]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    tokenizer = llm.get_tokenizer()
    state = []
    for r in records:
        ids = _prompt_ids(r, tokenizer)
        state.append(
            {
                "record": r,
                "ids": ids,
                "mask": [0] * len(ids),
                "turns": [],
                "followups": list(r.get("followups", [])),
                "done": False,
            }
        )
    while active := [s for s in state if not s["done"]]:
        params = [
            SamplingParams(
                temperature=args.temperature,
                max_tokens=_turn_cap(s, args.max_tokens),
            )
            for s in active
        ]
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=s["ids"]) for s in active],
            params,
            use_tqdm=False,
        )
        for s, out in zip(active, outputs, strict=True):
            gen = list(out.outputs[0].token_ids)
            s["turns"].append([len(s["ids"]), len(s["ids"]) + len(gen)])
            s["ids"] += gen
            s["mask"] += [1] * len(gen)
            if (
                out.outputs[0].finish_reason == "length" and not args.followup_on_length
            ) or not s["followups"]:
                s["done"] = True
                continue
            text = FOLLOWUP_TEMPLATES.get(
                args.followup_template, args.followup_template
            )
            text = text.format(text=s["followups"].pop(0))
            if out.outputs[0].finish_reason == "length":
                text = "\n</think>\n" + text
            follow = tokenizer.encode(text, add_special_tokens=False)
            if gen[-1:] != [tokenizer.eos_token_id]:
                # The engine stopped on EOS without emitting it: close the turn
                # as the chat template would.
                follow = [tokenizer.eos_token_id, *follow]
            s["ids"] += follow
            s["mask"] += [0] * len(follow)
        print(f"build: {len(active)} trajectories sampled one more turn", flush=True)
    return [
        Trajectory(
            id=s["record"]["id"],
            token_ids=s["ids"],
            loss_mask=s["mask"],
            source=s["record"].get("source", ""),
            turn_spans=s["turns"],
            meta={"temperature": args.temperature},
        )
        for s in state
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=pathlib.Path, required=True)
    parser.add_argument(
        "--prompts",
        required=True,
        help="Prompt JSONL path or registered suite name (e.g. aime_hmmt_3turn_v1).",
    )
    parser.add_argument(
        "--registry",
        type=pathlib.Path,
        help="Optional extra registry YAML overlay.",
    )
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument(
        "--followup-template",
        default=None,
        help=f"One of {sorted(FOLLOWUP_TEMPLATES)} or a format string with {{text}}.",
    )
    parser.add_argument(
        "--followup-on-length",
        action="store_true",
        default=None,
        help="Continue injecting follow-up turns even when a turn hits max_tokens.",
    )
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args(argv)

    prompts_path, defaults = resolve_suite(args.prompts, registry_path=args.registry)
    if args.temperature is None:
        args.temperature = float(defaults.get("temperature", 1.0))
    if args.followup_template is None:
        args.followup_template = str(defaults.get("followup_template", "chatml"))
    if args.followup_on_length is None:
        args.followup_on_length = bool(defaults.get("followup_on_length", False))

    recipe = yaml.safe_load(args.recipe.read_text())
    recipe = apply_overrides({"sampler": recipe}, args.overrides)["sampler"]
    records = [
        json.loads(line)
        for line in prompts_path.read_text().splitlines()
        if line.strip()
    ]
    llm = build_llm(recipe, routed_experts=False, max_logprobs=1)
    trajectories = build(llm, records, args)
    dataset = save_dataset(args.out, trajectories, recipe["weights"]["path"])
    n_tokens = int(dataset.offsets[-1])
    print(
        f"wrote {args.out}: {len(trajectories)} trajectories, {n_tokens} tokens, "
        f"sha256 {dataset.sha256}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
