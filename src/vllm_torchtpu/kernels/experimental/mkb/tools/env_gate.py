# SPDX-License-Identifier: Apache-2.0
"""CPU gate of an MKB arm's server env: parse a job desc (`cdk job desc` output, or any text holding the server's
KEY=VALUE env items, e.g. a recipe's comma-separated EXTRA_SERVER_ENV), add the arm's extra items, and check
mkb_backbone.env_refusals, so a missing prerequisite (e.g. TPU_MINIMAX_M3_NORM_WEIGHT_HOIST) fails here instead of
at TPU boot after the weights load.

    python -m vllm_torchtpu.kernels.experimental.mkb.tools.env_gate <desc> [KEY=VALUE ...]

Exit status 1 with one line per refusal; 0 and "env OK" otherwise."""

import re
import sys

_ITEM = re.compile(r"\b([A-Z][A-Z0-9_]+)=")


def parse_env(text: str) -> dict[str, str]:
    """KEY=VALUE items of a desc. A value runs to the next KEY= item, whitespace or quote, so list values inside a
    comma-separated env list (TPU_TOKEN_BUCKET_EXTRA=4,8,24) stay whole; a trailing separator comma is dropped."""
    env = {}
    for line in text.splitlines():
        hits = list(_ITEM.finditer(line))
        for i, m in enumerate(hits):
            end = hits[i + 1].start() if i + 1 < len(hits) else len(line)
            val = re.split(r"[\s\"']", line[m.end():end], maxsplit=1)[0].rstrip(",")
            env[m.group(1)] = val
    return env


def check(text: str, extra: list[str] | tuple[str, ...] = ()) -> list[str]:
    from vllm_torchtpu.models.minimax_m3.mkb_backbone import env_refusals

    env = parse_env(text)
    env.update(parse_env(" ".join(extra)))
    return env_refusals(env, args=text + " " + " ".join(extra))


def main(argv: list[str]) -> int:
    bad = check(open(argv[0]).read(), argv[1:])
    for b in bad:
        print(f"REFUSED: {b}")
    if not bad:
        print("env OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
