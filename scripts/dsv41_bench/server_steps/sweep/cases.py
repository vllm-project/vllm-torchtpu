# SPDX-License-Identifier: Apache-2.0
"""Serving workloads with rank-local frozen source slots and prompt lengths."""

import os
from dataclasses import replace

K = 1024
DECODE_BUCKETS = (96, 192, 288, 2048)


def extra_buckets():
    """Compile sizes added by DSV41_EXTRA_COMPILE_SIZES (server and summary agree)."""
    extra = os.environ.get("DSV41_EXTRA_COMPILE_SIZES", "")
    return {int(size) for size in extra.split(",") if size.strip()}
DP16_INPUT_SHA256 = "46f347d3d836a580c5e75cd696e3e8bc3ce0b6969eaddc79cde87a5c6bdf8e57"

# (prefix tokens, new tokens, global concurrency)
PREFILL = {
    "p96k-6k": (96 * K, 6 * K, 8),
    "p300k-6k": (300 * K, 6 * K, 8),
    "p800k-6k": (800 * K, 6 * K, 8),
    "p128-c128": (0, 128, 128),
}


def mixed(short_count, long_sources, long_positions, long_k):
    """Keep prompt identities fixed when permuting the same long/short batch."""
    short_sources = iter(range(short_count))
    longs = dict(zip(long_positions, long_sources, strict=True))
    return [
        (longs[i], long_k * K) if i in longs else (next(short_sources), 96 * K)
        for i in range(short_count + len(longs))
    ]


DECODE = {
    f"d{length}-n{n}": [(i, length * K) for i in range(n)]
    for length, counts in [
        (96, (16, 17, 28, 30, 32, 33)),
        (300, (16, 32)),
        (800, (16,)),
        (144, (6, 12, 16, 24, 32, 48)),  # AgentX 147K context, decode-only pool sizes
    ]
    for n in counts
}
DECODE.update(
    {
        "d1m": [(0, 1024 * K - 512)],
        "mix-tail": mixed(29, range(29, 32), (29, 30, 31), 800),
        "mix-front": mixed(29, range(29, 32), (0, 1, 2), 800),
        "mix-spread": mixed(29, range(29, 32), (9, 19, 29), 800),
        "mix-28plus4": mixed(28, range(28, 32), range(28, 32), 800),
        "mix-24plus4": mixed(24, range(28, 32), range(24, 28), 800),
        "mix-47plus1-600k": mixed(47, [47], [47], 600),
        "mix-47plus1-950k": mixed(47, [47], [47], 950),
        "mix-41plus7": mixed(41, range(41, 48), range(41, 48), 400),
    }
)


def case_plan(scenario, suite):
    """Return (artifact directory, case); None uses the original frozen CI client."""
    plan = [("fixed", None)]
    if suite == "anchor":
        return plan
    if scenario == "encoder_extend":
        cases = list(PREFILL) if suite == "full" else ["p300k-6k", "p128-c128"]
    elif scenario == "decode_dp16":
        cases = ["d96-n16", "d96-n30", "mix-47plus1-600k"]
        if suite == "full":
            cases = list(DECODE) + [
                "mix-spread",
                "mix-tail",
                "mix-front",
                "mix-front",
                "mix-spread",
                "mix-tail",
            ]
    else:
        raise ValueError("Sweeps require encoder_extend or decode_dp16")
    # DSV41_SWEEP_CASES picks cases by name for one-launch probes.
    if names := os.environ.get("DSV41_SWEEP_CASES"):
        cases = names.split(",")
    plan.extend((f"{i:02d}-{case}", case) for i, case in enumerate(cases, 1))
    if suite == "full":
        plan.append(("ci-end", None))
    return plan


def case_scenario(base, case):
    if case is None:
        return base
    if base.name == "encoder_extend":
        prefix, extend, concurrency = PREFILL[case]
        return replace(
            base, prefix_tokens=prefix, extend_tokens=extend, concurrency=concurrency
        )
    if base.dp_size != 16 or base.name != "decode":
        raise ValueError("Decode sweep requires DP16")
    rows = DECODE[case]
    return replace(
        base,
        concurrency=len(rows) * base.dp_size,
        prefix_tokens=min(length for _, length in rows),
    )


def extend_prefill_rows(data, scenario):
    """Concatenate deterministic frozen code windows for longer prefill cases."""
    rows = data["prompts"]
    length = scenario.prefix_tokens + scenario.extend_tokens
    prompts, suffixes = [], []
    for index in range(scenario.concurrency):
        prompt = []
        window = index
        while len(prompt) < length:
            prompt.extend(rows[window % len(rows)][: length - len(prompt)])
            window += 17
        split = prompt[scenario.prefix_tokens]
        branch = next((s for s in data["prime_suffix"] if s[0] != split), None)
        if branch is None:
            token = next(t for t in rows[index] if t != split)
            branch = [token, token]
        prompts.append(prompt)
        suffixes.append(branch)
    return prompts, suffixes
