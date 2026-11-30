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
"""Does a prefix-cache hit restore the Mamba state, or just the attention KV?

Two long prefixes are interleaved, so the recurrent slot a resumed request
picks up was last written by the *other* prefix. Attention KV comes back from
the cache either way; only a real state restore makes the continuation match
the reference. Comparing token ids rather than an expected answer means a
wrong state shows up even when it does not change the final answer.

`--reference uncached` (the default) compares every interleaved hit with the
uncached first run. That is exact when a resumed request computes its tail in
the same chunks as the cold prefill, e.g. with one prefill chunk per KV block.

`--reference cached` is for engines whose prefill chunk spans several blocks:
there a resumed request computes only the uncached tail, in different chunks
than the cold prefill, and that alone shifts logprobs (by up to ~0.2 on
Qwen3.5), enough to flip a greedy token where the top two are close. Each
prefix is then sent again right after its cold run, before the other prefix's
first request, and that hit, resumed from a slot the same prefix just wrote,
is the reference the interleaved hits must match exactly. A restore that loses
the saved state, or a later cold prefill that overwrites it, makes them
differ. How close cached runs stay to the uncached one is checked with a
tolerance by smoke_prefix_cache_e2e_divergence.py; here it is only reported.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

DEFAULT_CHAT_TEMPLATE_KWARGS: dict = {"enable_thinking": False}


def _parse_json_object(raw: str) -> dict:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return parsed


def build_prefix(tag: str, lines: int) -> str:
    # Distinct content per tag so the two states can never be interchangeable.
    body = "\n".join(
        f"{tag} record {i:04d}: quantity {(i * 7 + len(tag)) % 97}"
        for i in range(lines)
    )
    return f"Inventory ledger {tag}. Read every record before answering.\n{body}\n"


def complete(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: int,
    headers: dict | None = None,
    top_logprobs: int | None = None,
    chat_template_kwargs: dict | None = None,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "return_token_ids": True,
        "chat_template_kwargs": (
            dict(DEFAULT_CHAT_TEMPLATE_KWARGS)
            if chat_template_kwargs is None
            else chat_template_kwargs
        ),
    }
    if top_logprobs is not None:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.load(resp)
    choice = body["choices"][0]
    usage = body.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    lp_content = [
        item
        for item in ((choice.get("logprobs") or {}).get("content") or [])
        if isinstance(item, dict)
    ]
    return {
        "tokens": choice.get("token_ids") or [],
        "text": (choice.get("message") or {}).get("content") or "",
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": details.get("cached_tokens") or 0,
        "token_logprobs": [item.get("logprob") for item in lp_content],
        "logprob_tokens": [item.get("token") for item in lp_content],
        "top_logprobs": [
            {
                entry["token"]: entry["logprob"]
                for entry in (item.get("top_logprobs") or [])
                if isinstance(entry, dict) and "token" in entry and "logprob" in entry
            }
            for item in lp_content
        ],
    }


def _divergence_diag(ref: dict, cur: dict) -> dict:
    ref_ids, cur_ids = ref["tokens"], cur["tokens"]
    first = next(
        (i for i, (a, b) in enumerate(zip(ref_ids, cur_ids)) if a != b),
        None,
    )
    ref_lps, cur_lps = ref["token_logprobs"], cur["token_logprobs"]
    prior_end = len(ref_ids) if first is None else first
    prior_diffs = [
        abs(a - b)
        for a, b in zip(ref_lps[:prior_end], cur_lps[:prior_end])
        if isinstance(a, (int, float)) and isinstance(b, (int, float))
    ]
    diag: dict = {
        "first_idx": first,
        "len_ref": len(ref_ids),
        "len_cur": len(cur_ids),
        "has_logprobs": bool(ref_lps) and bool(cur_lps),
        "max_prior_lp_diff": round(max(prior_diffs), 6) if prior_diffs else None,
        "ref_text": ref["text"],
        "cur_text": cur["text"],
    }
    if first is not None:
        diag["ref_id"] = ref_ids[first]
        diag["cur_id"] = cur_ids[first]
        if first < len(ref["logprob_tokens"]) and first < len(cur["logprob_tokens"]):
            diag["ref_tok"] = ref["logprob_tokens"][first]
            diag["cur_tok"] = cur["logprob_tokens"][first]
        if first < len(ref["top_logprobs"]) and first < len(cur["top_logprobs"]):
            diag["ref_top"] = ref["top_logprobs"][first]
            diag["cur_top"] = cur["top_logprobs"][first]
    return diag


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", default=os.environ.get("PORT", "8000"))
    p.add_argument("--model", required=True)
    p.add_argument("--lines", type=int, default=340)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument(
        "--reference",
        choices=("uncached", "cached"),
        default="uncached",
        help="What interleaved hits must match: the uncached first run, or a "
        "hit resumed right after the same prefix (see the module docstring).",
    )
    p.add_argument(
        "--data-parallel-rank",
        type=int,
        help="Hold every request to this DP rank of the engine, with vLLM's "
        "X-data-parallel-rank header; through a P/D proxy, of both engines. "
        "Replicas differ slightly in greedy output, and this compares tokens.",
    )
    p.add_argument(
        "--chat-template-kwargs",
        type=_parse_json_object,
        default=None,
        help="JSON object sent as chat_template_kwargs with every request "
        '(default: {"enable_thinking": false}).',
    )
    p.add_argument(
        "--no-logprobs",
        action="store_true",
        help="Skip requesting logprobs (for configs that do not support them).",
    )
    a = p.parse_args()
    url = f"http://{a.host}:{a.port}"
    headers = {}
    if a.data_parallel_rank is not None:
        headers["X-data-parallel-rank"] = str(a.data_parallel_rank)
    top_logprobs = None if a.no_logprobs else 5

    tags = ["ALPHA", "BRAVO"]
    prompts = {
        t: build_prefix(t, a.lines)
        + "\nState the ledger name, the first record's ID and quantity, and "
        "the final record's ID and quantity in the exact format "
        "'<NAME> first=<ID>:<QTY> final=<ID>:<QTY>'. Output only that line.\n"
        for t in tags
    }

    def send(tag: str, rnd: int | str) -> dict | None:
        try:
            r = complete(
                url,
                a.model,
                prompts[tag],
                a.max_tokens,
                a.timeout,
                headers,
                top_logprobs=top_logprobs,
                chat_template_kwargs=a.chat_template_kwargs,
            )
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode(errors="replace")[:300]
            print(f"STATE_CONTAMINATION_REQUEST_FAILED {tag} r{rnd}: {exc}: {err_body}")
            return None
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"STATE_CONTAMINATION_REQUEST_FAILED {tag} r{rnd}: {exc}")
            return None
        if not r["tokens"]:
            print(
                f"STATE_CONTAMINATION_EMPTY_TOKENS {tag} r{rnd}: "
                "server returned no token_ids"
            )
            return None
        return r

    def first_diff(x: list[int], y: list[int]) -> int | None:
        n = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
        return n if n is not None or len(x) == len(y) else min(len(x), len(y))

    def show(
        rnd: int | str, tag: str, r: dict, verdict: str, diag: dict | None = None
    ) -> None:
        record: dict = {
            "round": rnd,
            "prefix": tag,
            "prompt_tokens": r["prompt_tokens"],
            "cached_tokens": r["cached_tokens"],
            "verdict": verdict,
            "uncached_first_diff": first_diff(r["tokens"], uncached[tag]["tokens"])
            if tag in uncached
            else None,
            "text": r["text"][:80],
        }
        if diag is not None:
            record["diag"] = diag
        print(json.dumps(record), flush=True)

    uncached: dict[str, dict] = {}
    reference: dict[str, dict] = {}
    failures = 0
    hit_rounds = 0

    # Round 1 is uncached. With --reference cached, each prefix is resumed
    # right after its own cold run, before the other prefix is first sent.
    for tag in tags:
        r = send(tag, 1)
        if r is None:
            return 1
        uncached[tag] = r
        show(1, tag, r, "uncached" if a.reference == "cached" else "reference")
        if a.reference == "uncached":
            reference[tag] = r
            continue
        r = send(tag, "ref")
        if r is None:
            return 1
        if r["cached_tokens"] == 0:
            print(f"STATE_CONTAMINATION_REFERENCE_NOT_CACHED {tag}")
            return 1
        reference[tag] = r
        show("ref", tag, r, "reference")

    for rnd in range(2, a.rounds + 1):
        for tag in tags:  # interleaved: the slot last held the other prefix
            r = send(tag, rnd)
            if r is None:
                return 1
            same = r["tokens"] == reference[tag]["tokens"]
            if r["cached_tokens"] > 0:
                hit_rounds += 1
                if not same:
                    failures += 1
            verdict = "match" if same else "DIVERGED"
            diag = None if same else _divergence_diag(reference[tag], r)
            show(rnd, tag, r, verdict, diag)

    print(f"STATE_CONTAMINATION_CACHED_ROUNDS {hit_rounds}")
    print(f"STATE_CONTAMINATION_DIVERGENCES {failures}")
    if hit_rounds == 0:
        # Nothing was cached, so nothing was tested.
        print("STATE_CONTAMINATION_NO_HITS 1")
        return 1
    print(f"STATE_CONTAMINATION_OK {int(failures == 0)}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
