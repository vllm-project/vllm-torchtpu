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
"""Case 4 client that sends token ids, so the API server does no tokenization.

Same request stream as `vllm bench serve --dataset-name custom --custom-output-len 1
--max-concurrency C --ignore-eos --temperature 0` over a prompts .jsonl, but each prompt
goes over as the token ids the model's tokenizer gives it (tokenized here, before the
clock starts). A row carrying "prompt_ids" (a list of ints) is sent as those ids,
untokenized. Streams the one output token and records each request's start
(perf_counter) and time to first token (arrival of the first SSE data event). As in vllm
bench, a request succeeds only if that event carries choices: vLLM streams an exception
raised after the 200 header as data: {"error": ...}, which counts as a failure here.
Writes the fields steady_cell.py reads (max_concurrency, start_times, ttfts, errors,
duration, mean_ttft_ms, date = end stamp UTC) plus completed / failed and
perf_to_epoch_s (epoch seconds = perf_counter value + perf_to_epoch_s, to line requests
up with /metrics samples).

usage: ids_client.py BASE_URL MODEL TOKENIZER PROMPTS.jsonl CONCURRENCY OUT.json [PROCS]
"""

import asyncio
import json
import multiprocessing as mp
import statistics
import sys
import time

import aiohttp

BASE, MODEL, TOK, PROMPTS, CONC, OUT = sys.argv[1:7]
PROCS = int(sys.argv[7]) if len(sys.argv) > 7 else 32
CONC = int(CONC)
_tok = None


def _init():
    global _tok
    from transformers import AutoTokenizer

    _tok = AutoTokenizer.from_pretrained(TOK)


def _encode(text):
    return _tok.encode(text, add_special_tokens=False)


def _event_end(buf, start):
    ends = [
        e for e in (buf.find(b"\n\n", start), buf.find(b"\r\n\r\n", start)) if e >= 0
    ]
    return min(ends) if ends else -1


def _first_event_error(payload):
    """'' if the first SSE data payload is a completion chunk with choices, else the
    reason."""
    if payload is None:
        return "no token"
    p = payload.strip()
    if p == b"[DONE]":
        return "no token"
    try:
        ev = json.loads(p)
    except ValueError:
        return f"bad first event: {p[:120]!r}"
    if isinstance(ev, dict) and "error" in ev:
        return f"stream error: {json.dumps(ev['error'])[:200]}"
    if not (isinstance(ev, dict) and ev.get("choices")):
        return f"no choices in first event: {p[:120]!r}"
    return ""


async def one(session, body, starts, ttfts, errors, i, sem):
    async with sem:
        t0 = time.perf_counter()
        starts[i] = t0
        try:
            async with session.post(
                f"{BASE}/v1/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            ) as r:
                if r.status != 200:
                    errors[i] = f"http {r.status}: {(await r.text())[:200]}"
                    return
                # Chunks, not lines: an SSE line can exceed aiohttp's line limit. TTFT =
                # arrival of the first "data:"; that event (up to its blank line)
                # decides success.
                buf, first = b"", None
                async for chunk in r.content.iter_any():
                    if first is not None:
                        continue
                    buf += chunk
                    j = buf.find(b"data:")
                    if j < 0:
                        buf = buf[-4:]  # keep a "data:" split across chunks findable
                        continue
                    if ttfts[i] is None:
                        ttfts[i] = time.perf_counter() - t0
                    end = _event_end(buf, j)
                    if end >= 0:
                        first, buf = buf[j + 5 : end], b""
                if (
                    first is None and ttfts[i] is not None
                ):  # the stream ended inside the first event
                    first = buf[buf.find(b"data:") + 5 :]
                errors[i] = _first_event_error(first)
        except Exception as e:  # recorded per request, as vllm bench does
            errors[i] = repr(e)[:200]


async def main(bodies):
    n = len(bodies)
    starts, ttfts, errors = [0.0] * n, [None] * n, [""] * n
    sem = asyncio.Semaphore(CONC)
    conn = aiohttp.TCPConnector(limit=CONC + 8)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=3600)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
        t0 = time.perf_counter()
        offset = time.time() - t0
        await asyncio.gather(
            *(one(s, b, starts, ttfts, errors, i, sem) for i, b in enumerate(bodies))
        )
        dur = time.perf_counter() - t0
    return starts, ttfts, errors, dur, offset


if __name__ == "__main__":
    with open(PROMPTS) as fh:
        rows = [json.loads(line) for line in fh]
    ids = [None] * len(rows)
    texts = []  # (row index, prompt text) of the rows tokenized here
    for i, row in enumerate(rows):
        p = row.get("prompt_ids")
        if p is None:
            texts.append((i, row["prompt"]))
        elif isinstance(p, list) and p and all(type(t) is int for t in p):
            ids[i] = p
        else:
            raise ValueError(f"row {i}: prompt_ids must be a non-empty list of ints")
    if texts:
        with mp.get_context("spawn").Pool(
            min(PROCS, len(texts)), initializer=_init
        ) as pool:
            for (i, _), p in zip(
                texts, pool.map(_encode, [t for _, t in texts], chunksize=1)
            ):
                ids[i] = p
    bodies = [
        json.dumps(
            {
                "model": MODEL,
                "prompt": p,
                "max_tokens": 1,
                "temperature": 0,
                "ignore_eos": True,
                "stream": True,
            }
        ).encode()
        for p in ids
    ]
    print(
        f"IDS_CLIENT n={len(bodies)} conc={CONC} prompt_tokens "
        f"min={min(map(len, ids))} max={max(map(len, ids))}"
        f" passthrough={len(rows) - len(texts)}",
        flush=True,
    )
    starts, ttfts, errors, dur, offset = asyncio.run(main(bodies))
    ok = [t for t, e in zip(ttfts, errors) if not e and t is not None]
    res = {
        "date": time.strftime("%Y%m%d-%H%M%S", time.gmtime()),
        "client": "ids",
        "max_concurrency": CONC,
        "num_prompts": len(bodies),
        "completed": len(ok),
        "failed": len(bodies) - len(ok),
        "duration": dur,
        "mean_ttft_ms": 1e3 * statistics.mean(ok) if ok else None,
        "start_times": starts,
        "ttfts": [t if t is not None else 0.0 for t in ttfts],
        "errors": errors,
        "perf_to_epoch_s": offset,
    }
    with open(OUT, "w") as fh:
        json.dump(res, fh)
    print(f"Successful requests: {len(ok)}", flush=True)
    print(
        f"IDS_CLIENT_DONE duration={dur:.1f}s failed={len(bodies) - len(ok)}"
        + (
            f" first_error={next(e for e in errors if e)}"
            if len(ok) < len(bodies)
            else ""
        ),
        flush=True,
    )
