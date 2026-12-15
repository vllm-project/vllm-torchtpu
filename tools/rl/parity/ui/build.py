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
"""Self-contained HTML report of one or more parity runs on one dataset.

The per-token arrays are packed into one binary blob (a JSON header plus
8-byte-aligned little-endian arrays) and gzipped; the page inflates it with
the browser's DecompressionStream. Up to INLINE_LIMIT the blob is
base64-embedded, so the page opens from disk with no server; larger blobs
are written next to the page as `<out>.bin` and fetched over HTTP.

    python -m tools.rl.parity.report --dataset ds.jsonl \
        --run runs/fp8_shared --run runs/bf16_shared --out report.html
"""

import argparse
import base64
import gzip
import json
import math
import pathlib
import struct
import sys

import numpy as np

from tools.rl.parity.analysis.compare import (
    ROUTER_ABSENT,
    distribution_variants,
    load_scores,
)
from tools.rl.parity.core.schema import Dataset, ScoreFile, load_dataset
from tools.rl.parity.core.store import RunStore
from tools.rl.parity.datasets.registry import resolve_dataset

ASSETS = pathlib.Path(__file__).with_name("assets")
NUM_WORST = 200
WORST_CONTEXT = 32
TOP_SHOWN = 5
INLINE_LIMIT = 8 << 20


def _json_safe(value):
    """NaN/inf become null: the page's JSON.parse rejects Python's NaN."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


class _Blob:
    """Accumulates named arrays into one buffer the page reads as views."""

    def __init__(self):
        self._chunks: list[bytes] = []
        self._size = 0
        self.index: dict[str, dict] = {}

    def add(self, name: str, array: np.ndarray) -> None:
        array = np.ascontiguousarray(array)
        data = array.astype(array.dtype.newbyteorder("<")).tobytes()
        self.index[name] = {
            "offset": self._size,
            "length": int(array.size),
            "dtype": array.dtype.name,
        }
        pad = (-len(data)) % 8
        self._chunks.append(data + b"\0" * pad)
        self._size += len(data) + pad

    def pack(self, header: dict) -> bytes:
        header = {**_json_safe(header), "arrays": self.index}
        header = json.dumps(header, allow_nan=False).encode()
        pad = (-(4 + len(header))) % 8
        head = struct.pack("<I", len(header) + pad) + header + b" " * pad
        raw = gzip.compress(head + b"".join(self._chunks), compresslevel=6)
        return raw


def _router_disagreement(sampler: ScoreFile, trainer: ScoreFile) -> np.ndarray | None:
    """Per position: number of MoE layers whose routed expert sets differ."""
    if sampler.routed_experts is None or trainer.routed_experts is None:
        return None
    a = np.sort(sampler.routed_experts, axis=-1)
    b = np.sort(trainer.routed_experts, axis=-1)
    valid = ~((a == ROUTER_ABSENT).any(-1) | (b == ROUTER_ABSENT).any(-1))
    differ = (~(a == b).all(-1)) & valid
    return np.minimum(differ.sum(-1), 255).astype(np.uint8)


def _worst_tokens(
    dataset: Dataset, sampler: ScoreFile, trainer: ScoreFile, select: np.ndarray
) -> list[dict]:
    """The NUM_WORST largest finite |delta| among the positions in `select`."""
    with np.errstate(invalid="ignore"):  # -inf - -inf outside both top-ks
        delta = sampler.token_logprob - trainer.token_logprob
    score = np.where(np.isfinite(delta) & select, np.abs(delta), -1.0)
    score[dataset.offsets[:-1]] = -1
    order = np.argsort(-score)[:NUM_WORST]
    order = order[score[order] >= 0]
    traj_of = np.searchsorted(dataset.offsets, order, side="right") - 1
    rows = []
    for flat, traj in zip(order.tolist(), traj_of.tolist(), strict=True):
        rows.append(
            {
                "flat": flat,
                "traj": traj,
                "pos": flat - int(dataset.offsets[traj]),
                "lp_s": float(sampler.token_logprob[flat]),
                "lp_t": float(trainer.token_logprob[flat]),
                "top_s": [
                    [int(i), float(lp)]
                    for i, lp in zip(
                        sampler.topk_ids[flat, :TOP_SHOWN],
                        sampler.topk_logprobs[flat, :TOP_SHOWN],
                        strict=True,
                    )
                ],
                "top_t": [
                    [int(i), float(lp)]
                    for i, lp in zip(
                        trainer.topk_ids[flat, :TOP_SHOWN],
                        trainer.topk_logprobs[flat, :TOP_SHOWN],
                        strict=True,
                    )
                ],
            }
        )
    return rows


def _vocab(token_ids: set[int], tokenizer_name: str | None) -> dict[int, str]:
    if tokenizer_name is None:
        return {i: f"<{i}>" for i in token_ids}
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    return {i: tokenizer.decode([i]) for i in sorted(token_ids)}


def build_payload(
    dataset: Dataset, run_dirs: list[pathlib.Path], tokenizer: str | None
) -> bytes:
    blob = _Blob()
    blob.add("token_ids", dataset.token_ids)
    blob.add("loss_mask", dataset.loss_mask.astype(np.uint8))
    blob.add("offsets", dataset.offsets.astype(np.float64))
    used = set(np.unique(dataset.token_ids).tolist())
    every = np.ones(dataset.token_ids.shape, dtype=bool)
    output = dataset.loss_mask.astype(bool)
    runs = []
    for r, run_dir in enumerate(run_dirs):
        samplers, trainer = load_scores(run_dir)
        metrics = json.loads((run_dir / "metrics.json").read_text())
        if metrics["dataset_sha256"] != dataset.sha256:
            raise ValueError(f"{run_dir} was compared on another dataset.")
        manifest_path = run_dir / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        )
        recipes = manifest.get("recipes", {})
        modes = {}
        trainer_keys: dict[int, str] = {}
        variants = distribution_variants(
            dataset, samplers, trainer, metrics.get("top_k")
        )
        for mode, (sampler, ref) in variants.items():
            if id(ref) not in trainer_keys:
                key = f"t{len(trainer_keys)}"
                trainer_keys[id(ref)] = key
                blob.add(f"r{r}.{key}.lp_t", ref.token_logprob)
                if ref.entropy is not None:
                    blob.add(f"r{r}.{key}.ent_t", ref.entropy.astype(np.float32))
            blob.add(f"r{r}.{mode}.lp_s", sampler.token_logprob)
            router = _router_disagreement(sampler, ref)
            if router is not None:
                blob.add(f"r{r}.{mode}.router", router)
            worst = _worst_tokens(dataset, sampler, ref, every)
            worst_output = _worst_tokens(dataset, sampler, ref, output)
            for w in worst + worst_output:
                used.update(i for i, _ in w["top_s"])
                used.update(i for i, _ in w["top_t"])
            modes[mode] = {
                "worst": worst,
                "worst_output": worst_output,
                "has_router": router is not None,
                "trainer_key": trainer_keys[id(ref)],
                "has_entropy": ref.entropy is not None,
            }
        runs.append(
            {
                "name": run_dir.name,
                "sampler": recipes.get("sampler", {}).get("name", "?"),
                "trainer": recipes.get("trainer", {}).get("name", "?"),
                "metrics": metrics,
                "modes": modes,
            }
        )
    header = {
        "dataset": {
            "sha256": dataset.sha256,
            "tokenizer": dataset.tokenizer,
            "ids": [t.id for t in dataset.trajectories],
            "sources": [t.source for t in dataset.trajectories],
            "turn_spans": [t.turn_spans for t in dataset.trajectories],
        },
        "vocab": {str(k): v for k, v in _vocab(used, tokenizer).items()},
        "runs": runs,
        "worst_context": WORST_CONTEXT,
    }
    return blob.pack(header)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset JSONL path, gs:// URI, or registered name.",
    )
    parser.add_argument(
        "--run",
        type=pathlib.Path,
        action="append",
        default=[],
        help="Run dir with metrics.json; repeat to compare runs side by side.",
    )
    parser.add_argument(
        "--store",
        help="Run store directory or gs:// URI (used with --run-ids or --all-runs).",
    )
    parser.add_argument(
        "--run-ids",
        help="Comma-separated run IDs to pull from --store for this dataset.",
    )
    parser.add_argument(
        "--all-runs",
        action="store_true",
        help="Include every run in --store that matches this dataset's sha256.",
    )
    parser.add_argument("--registry", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument(
        "--tokenizer",
        help="HF tokenizer for token strings; defaults to the dataset's.",
    )
    parser.add_argument(
        "--no-tokenizer",
        action="store_true",
        help="Show token ids instead of strings (no transformers needed).",
    )
    args = parser.parse_args(argv)
    dataset_path = resolve_dataset(
        args.dataset, registry_path=args.registry, store=args.store
    )
    dataset = load_dataset(dataset_path)
    run_dirs = list(args.run)
    if args.run_ids or args.all_runs:
        store = RunStore(args.store)
        ids = (
            [r["run_id"] for r in store.list_runs(dataset.sha256)]
            if args.all_runs
            else [x.strip() for x in args.run_ids.split(",") if x.strip()]
        )
        run_dirs.extend(store.get_run(dataset.sha256, rid) for rid in ids)
    if not run_dirs:
        raise SystemExit(
            "pass at least one --run, or --store with --run-ids/--all-runs."
        )
    tokenizer = None if args.no_tokenizer else (args.tokenizer or dataset.tokenizer)
    payload = build_payload(dataset, run_dirs, tokenizer)
    if len(payload) <= INLINE_LIMIT:
        inline, src = base64.b64encode(payload).decode("ascii"), ""
    else:
        # Browsers take minutes to parse a script element of tens of MB, so
        # large payloads go next to the page (open it over HTTP, e.g.
        # `python -m http.server` in its directory).
        sidecar = args.out.with_suffix(".bin")
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_bytes(payload)
        inline, src = "", sidecar.name
    html = (
        (ASSETS / "index.html")
        .read_text()
        .replace("__STYLES__", (ASSETS / "styles.css").read_text())
        .replace("__SCRIPT__", (ASSETS / "app.js").read_text())
        .replace("__PAYLOAD_SRC__", src)
        .replace("__PAYLOAD__", inline)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html)
    print(f"wrote {args.out} ({len(html) / 2**20:.1f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
