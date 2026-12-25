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
"""Probe 1M context capacity, prefix reuse and retrieval on DP 0."""

import argparse
import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tokenizers import Tokenizer

if __package__:
    from .smoke import _complete
else:
    from smoke import _complete

_LENGTH = 1_048_544
_SHARED = 1_036_288
_POSITION = 786_432
_KEY = "73582419"


def prompts(tokenizer: "Tokenizer | None") -> tuple[list[int], list[int]]:
    if tokenizer is None:
        cold = np.random.default_rng(1212).integers(32, 32000, _LENGTH).tolist()
    else:

        def ids(text: str) -> list[int]:
            return tokenizer.encode(text, add_special_tokens=False).ids

        passage = ids(
            "".join(
                f"Log entry {i}. The archive contains a report of temperatures "
                "and rainfall at the mountain station.\n"
                for i in range(512)
            )
        )
        cold = (passage * (_LENGTH // len(passage) + 1))[:_LENGTH]
        note = ids(f"\nThe unique recovery code for the archive is {_KEY}.\n")
        question = ids(
            "\nWhat is the unique recovery code for the archive? "
            "Answer only with the eight digits.\nThe recovery code is "
        )
        cold[_POSITION : _POSITION + len(note)] = note
        cold[-len(question) :] = question

    # Change one token *after* the exact shared prefix, leaving the needle
    # and question intact. A fresh salt on the pair prevents cross-run hits.
    hot = cold.copy()
    hot[_SHARED] = next(t for t in cold if t != cold[_SHARED])
    return cold, hot


def run(
    mode: str, model: Path, output: Path, port: int, output_len: int | None = None
) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a fresh output path: {output}")
    if output_len is None:
        output_len = 1 if mode == "prefill" and model == Path("synthetic") else 32
    if not 1 <= output_len <= 32:
        raise ValueError("--output-len must be between 1 and 32")
    tokenizer = None
    if model != Path("synthetic"):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    cold, hot = prompts(tokenizer)
    decoder = tokenizer if output_len >= len(_KEY) else None
    salt = uuid.uuid4().hex
    results = dict(
        mode=mode,
        shared_tokens=_SHARED,
        output_len=output_len,
        retrieval=decoder is not None,
        marker_position=_POSITION if tokenizer else None,
        complete=False,
        checks={},
    )
    requests = [("cold", cold, salt, output_len), ("extend", hot, salt, output_len)]
    if mode == "decode":
        requests.append(("decode", cold[:1_047_552], uuid.uuid4().hex, 1024))
    for name, prompt, key, length in requests:
        print(f"Running {mode} {name} ({len(prompt)} + {length})", flush=True)
        start = time.perf_counter()
        result = _complete(
            port,
            0,
            dict(
                model="glm54",
                prompt=prompt,
                cache_salt=key,
                temperature=0,
                ignore_eos=True,
                return_token_ids=True,
                max_tokens=length,
            ),
            timeout=7200,
        )
        usage = result["usage"]
        tokens = result["choices"][0]["token_ids"]
        # MTP lookahead can invalidate the last 2048-token DCP2 page
        # when the divergence is exactly at the page boundary.
        allowed = {_SHARED} if name == "extend" else {0}
        if name == "extend" and mode == "decode":
            allowed.add(_SHARED - 2048)
        ok = (
            usage["prompt_tokens"] == len(prompt)
            and usage["completion_tokens"] == length
            and usage["prompt_tokens_details"]["cached_tokens"] in allowed
            and len(tokens) == length
            and all(type(t) is int and t >= 0 for t in tokens)
        )
        hit = None
        if decoder is not None and name != "decode":
            text = decoder.decode(tokens)
            hit = bool(re.search(rf"\b{_KEY}\b", text))
        results["checks"][name] = dict(
            usage=usage,
            wall_s=time.perf_counter() - start,
            capacity_ok=ok,
            retrieval_ok=hit,
            retrieval_token_ids=tokens if hit is not None else None,
            token_sha256=hashlib.sha256(np.asarray(tokens, dtype="<u4")).hexdigest(),
        )
        output.write_text(json.dumps(results, indent=2) + "\n")
    results["complete"] = True
    results["passed"] = all(
        s["capacity_ok"] and s["retrieval_ok"] is not False
        for s in results["checks"].values()
    )
    output.write_text(json.dumps(results, indent=2) + "\n")
    if not results["passed"]:
        raise ValueError(f"1M probe failed, see {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prefill", "decode"))
    parser.add_argument("model", type=Path, help="Tokenizer directory or synthetic")
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--output-len",
        type=int,
        help="Cold and extend outputs (1-32). Values below 8 skip retrieval. "
        "Defaults to 1 for synthetic prefill and 32 otherwise.",
    )
    args = parser.parse_args()
    run(args.mode, args.model, args.output, args.port, args.output_len)
