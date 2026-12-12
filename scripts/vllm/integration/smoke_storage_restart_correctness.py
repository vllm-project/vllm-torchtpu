#!/usr/bin/env python3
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
"""KV offload storage-tier correctness across a full server restart.

Two subcommands run across two separate vLLM server boots sharing one
``raiden_storage_path`` directory:

  record   Runs cold passes over the prefix ladder against Boot 1, waits for
           storage writes to settle, and writes a versioned JSON snapshot with
           the exact prompts, token counts, and greedy reference outputs.
           Gate: HTTP 200 and zero cache hits on every cold pass.

  verify   Replays the exact snapshot prompts against Boot 2 (where both HBM
           and host DRAM start empty, so any hit must come from storage).
           Gate: HTTP 200, identical tokenization, 0 local HBM hits, whole-
           prefix external hit (and ``source="disk"`` hit when required), and
           exact greedy token equality against Boot 1.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import smoke_basic_offload_correctness as basic  # noqa: E402

SCHEMA_VERSION = 1
_DISK_SOURCE_RE = re.compile(
    r"^vllm:prompt_tokens_cached_by_source(?:_total)?"
    r'\{[^}]*\bsource="disk"[^}]*\}\s+([0-9.eE+-]+)$'
)


@dataclass(frozen=True)
class RungRecord:
    """Recorded cold-pass prompt and reference output for one prefix rung."""

    prefix_blocks: int
    prompt: str
    prompt_tokens: int
    prompt_token_ids: list[int] | None
    expected_hit_tokens: int
    cold_token_ids: list[int]
    cold_text: str | None
    cold_finish_reason: str | None


@dataclass(frozen=True)
class RestartSnapshot:
    """Versioned manifest passed from ``record`` to ``verify`` across boots.

    ``salt`` and ``hit_block_size`` are recorded as provenance from the
    ``record`` pass and logged during ``verify``; ``verify`` replays the
    exact recorded prompts and expected hit counts.
    """

    schema_version: int
    model: str
    salt: str
    hit_block_size: int
    max_tokens: int
    rungs: tuple[RungRecord, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, raw: str) -> RestartSnapshot:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("snapshot root must be a JSON object")
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported snapshot schema_version={version!r} "
                f"(expected {SCHEMA_VERSION})"
            )
        raw_rungs = data.get("rungs")
        if not isinstance(raw_rungs, list) or not raw_rungs:
            raise ValueError("snapshot must contain at least one rung")
        rungs: list[RungRecord] = []
        for item in raw_rungs:
            if not isinstance(item, dict):
                raise ValueError("each snapshot rung must be a JSON object")
            cold_ids = item.get("cold_token_ids")
            if not isinstance(cold_ids, list) or not cold_ids:
                raise ValueError(
                    "each snapshot rung must record non-empty cold_token_ids"
                )
            rungs.append(
                RungRecord(
                    prefix_blocks=int(item["prefix_blocks"]),
                    prompt=str(item["prompt"]),
                    prompt_tokens=int(item["prompt_tokens"]),
                    prompt_token_ids=item.get("prompt_token_ids"),
                    expected_hit_tokens=int(item["expected_hit_tokens"]),
                    cold_token_ids=[int(tok) for tok in cold_ids],
                    cold_text=item.get("cold_text"),
                    cold_finish_reason=item.get("cold_finish_reason"),
                )
            )
        max_tokens = int(data["max_tokens"])
        if max_tokens <= 0:
            raise ValueError(f"snapshot max_tokens must be positive, got {max_tokens}")
        return cls(
            schema_version=SCHEMA_VERSION,
            model=str(data["model"]),
            salt=str(data["salt"]),
            hit_block_size=int(data["hit_block_size"]),
            max_tokens=max_tokens,
            rungs=tuple(rungs),
        )


def _disk_hits_total(base: str) -> int | None:
    """Returns summed disk-tier cached prompt tokens, or None if absent."""
    with urllib.request.urlopen(base + "/metrics", timeout=60) as resp:
        text = resp.read().decode()
    found = False
    total = 0.0
    for line in text.splitlines():
        match = _DISK_SOURCE_RE.match(line)
        if match:
            found = True
            total += float(match.group(1))
    return int(round(total)) if found else None


def record_snapshot(
    client: basic.Client,
    *,
    model: str,
    salt: str,
    hit_block_size: int,
    max_tokens: int,
    settle_s: float,
    snapshot_path: Path,
) -> list[str]:
    """Runs cold passes on Boot 1 and writes ``RestartSnapshot`` on success."""
    ladder = basic.select_prefix_ladder(client, hit_block_size, max_tokens)
    failures: list[str] = []
    rungs: list[RungRecord] = []

    for blocks in ladder:
        namespace = f"{salt}-b{blocks}"
        code = basic.manifest_code(namespace)
        aim = basic.target_prompt_tokens(blocks, hit_block_size)
        prompt, _ = basic.size_prompt(client, namespace, code, aim, hit_block_size)
        cold = client.ask("cold", prompt)
        print("  " + json.dumps({k: cold.get(k) for k in basic.SHOW}), flush=True)
        if cold["status"] != 200:
            failures.append(f"blocks={blocks}: cold pass failed: {cold.get('error')}")
            continue
        if cold["cached_tokens"] is None or not cold["token_ids"]:
            raise SystemExit(
                "server must report usage.prompt_tokens_details and non-empty "
                "choices[0].token_ids for restart verification"
            )
        length = basic.prompt_len(cold)
        if length is None:
            raise SystemExit(
                "server reported neither prompt_token_ids nor usage.prompt_tokens"
            )
        expected_hit = ((length - 1) // hit_block_size) * hit_block_size
        if expected_hit != blocks * hit_block_size:
            failures.append(
                f"blocks={blocks}: cold prompt tokenized to {length} tokens "
                f"(expected_hit={expected_hit}, want {blocks * hit_block_size})"
            )
            continue
        if cold["local_hits"] > 0 or cold["ext_hits"] > 0 or cold["cached_tokens"]:
            failures.append(
                f"blocks={blocks}: cold pass already hit "
                f"(local={cold['local_hits']} ext={cold['ext_hits']} "
                f"cached_tokens={cold['cached_tokens']})"
            )
            continue
        rungs.append(
            RungRecord(
                prefix_blocks=blocks,
                prompt=prompt,
                prompt_tokens=length,
                prompt_token_ids=cold.get("prompt_token_ids"),
                expected_hit_tokens=expected_hit,
                cold_token_ids=cold.get("token_ids"),
                cold_text=cold.get("text"),
                cold_finish_reason=cold.get("finish_reason"),
            )
        )

    if failures:
        return failures

    if settle_s > 0:
        time.sleep(settle_s)

    snapshot = RestartSnapshot(
        schema_version=SCHEMA_VERSION,
        model=model,
        salt=salt,
        hit_block_size=hit_block_size,
        max_tokens=max_tokens,
        rungs=tuple(rungs),
    )
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = snapshot_path.with_suffix(snapshot_path.suffix + ".tmp")
    tmp_path.write_text(snapshot.to_json() + "\n", encoding="utf-8")
    tmp_path.replace(snapshot_path)
    return []


def verify_snapshot(
    client: basic.Client,
    *,
    model: str,
    snapshot: RestartSnapshot,
    require_disk_source: bool,
) -> list[str]:
    """Replays ``RestartSnapshot`` on Boot 2 and validates storage recall."""
    if snapshot.model != model:
        return [f"snapshot model {snapshot.model!r} does not match --model {model!r}"]
    if client.max_tokens != snapshot.max_tokens:
        return [
            f"verify max_tokens={client.max_tokens} does not match "
            f"snapshot max_tokens={snapshot.max_tokens}"
        ]
    print(
        f"=== storage restart verify, model={snapshot.model}, "
        f"salt={snapshot.salt}, hit block={snapshot.hit_block_size}, "
        f"rungs={len(snapshot.rungs)} ===",
        flush=True,
    )

    failures: list[str] = []
    for rung in snapshot.rungs:
        disk_before = _disk_hits_total(client.base)
        recalled = client.ask("storage", rung.prompt)
        disk_after = _disk_hits_total(client.base)
        # Prometheus registers labeled series lazily on first inc(), so a fresh
        # boot can omit source="disk" before rung 1 and emit it immediately after.
        disk_delta = None if disk_after is None else disk_after - (disk_before or 0)
        cold_ref: dict[str, Any] = {
            "prompt_tokens": rung.prompt_tokens,
            "prompt_token_ids": rung.prompt_token_ids,
            "token_ids": rung.cold_token_ids,
            "text": rung.cold_text,
        }
        gate = basic.compare(cold_ref, recalled)
        summary = {
            **{k: recalled.get(k) for k in basic.SHOW},
            "disk_hits": disk_delta,
            **gate,
        }
        print("  " + json.dumps(summary), flush=True)

        tag = f"blocks={rung.prefix_blocks} L={rung.prompt_tokens}"
        if recalled["status"] != 200:
            failures.append(f"{tag}: verify pass failed: {recalled.get('error')}")
            continue
        if not basic.same_prompt(cold_ref, recalled):
            failures.append(
                f"{tag}: restarted server tokenized prompt differently "
                f"(got {basic.prompt_len(recalled)} tokens)"
            )
            continue
        if recalled["local_hits"]:
            failures.append(
                f"{tag}: {recalled['local_hits']} local HBM hits after restart"
            )
        want = rung.expected_hit_tokens
        if recalled["ext_hits"] <= 0:
            failures.append(
                f"{tag}: no external hits after restart (storage recall missed)"
            )
        elif recalled["ext_hits"] != want or recalled["cached_tokens"] != want:
            failures.append(
                f"{tag}: partial storage recall cached_tokens="
                f"{recalled['cached_tokens']} ext_hits={recalled['ext_hits']} "
                f"(want {want})"
            )
        if require_disk_source and disk_delta != want:
            failures.append(f"{tag}: disk source hit delta={disk_delta} (want {want})")
        if not gate["tokens_equal"]:
            failures.append(
                f"{tag}: storage recall diverged from cold output "
                f"(cold={rung.cold_text!r} storage={recalled.get('text')!r})"
            )
    return failures


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("record", "verify"):
        sp = sub.add_parser(name)
        sp.add_argument("--base", default="http://127.0.0.1:8000")
        sp.add_argument("--model", required=True)
        sp.add_argument("--snapshot", type=Path, required=True)
        sp.add_argument("--timeout", type=float, default=600.0)
        sp.add_argument("--dp-rank", type=int, default=-1)
        if name == "record":
            sp.add_argument("--max-tokens", type=int, default=64)
            sp.add_argument(
                "--salt",
                default=None,
                help="prompt namespace; defaults to a fresh per-run salt "
                "(restart-<ns>) so repeated runs against a persistent storage "
                "directory stay cold. Passing a fixed --salt requires wiping "
                "the storage directory first",
            )
            sp.add_argument("--settle-s", type=float, default=15.0)
            sp.add_argument("--hit-block-size", type=int, default=basic.HIT_BLOCK_SIZE)
        else:
            sp.add_argument(
                "--max-tokens",
                type=int,
                default=None,
                help="optional cross-check against snapshot max_tokens; defaults to "
                "the value recorded in --snapshot",
            )
            sp.add_argument(
                "--require-disk-source",
                action="store_true",
                help='require source="disk" hits on '
                "vllm:prompt_tokens_cached_by_source_total",
            )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    dp_rank = args.dp_rank if args.dp_rank >= 0 else None

    if args.command == "record":
        if args.hit_block_size <= 0:
            raise SystemExit("--hit-block-size must be positive")
        if args.max_tokens <= 0:
            raise SystemExit("--max-tokens must be positive")
        salt = f"restart-{time.time_ns()}" if args.salt is None else args.salt
        if not salt:
            raise SystemExit("--salt must be non-empty")
        client = basic.Client(
            args.base, args.model, args.timeout, args.max_tokens, dp_rank
        )
        failures = record_snapshot(
            client,
            model=args.model,
            salt=salt,
            hit_block_size=args.hit_block_size,
            max_tokens=args.max_tokens,
            settle_s=args.settle_s,
            snapshot_path=args.snapshot,
        )
        ok_banner = "STORAGE_RESTART_RECORD_OK"
    else:
        ok_banner = "STORAGE_RESTART_VERIFY_OK"
        try:
            snapshot = RestartSnapshot.from_json(
                args.snapshot.read_text(encoding="utf-8")
            )
        except (OSError, ValueError, KeyError, TypeError) as err:
            failures = [f"invalid snapshot {args.snapshot}: {err}"]
        else:
            max_tokens = (
                snapshot.max_tokens if args.max_tokens is None else args.max_tokens
            )
            client = basic.Client(
                args.base, args.model, args.timeout, max_tokens, dp_rank
            )
            failures = verify_snapshot(
                client,
                model=args.model,
                snapshot=snapshot,
                require_disk_source=args.require_disk_source,
            )

    if failures:
        print("STORAGE_RESTART_CORRECTNESS_FAIL", flush=True)
        for item in failures:
            print("  " + item, flush=True)
        return 1
    print(ok_banner, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
