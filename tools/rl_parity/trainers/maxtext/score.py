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
"""Trainer-side scorer: MaxText (JAX), teacher-forced, as the Tunix RL trainer
scores its packed rows.

Runs in its own JAX environment (MaxText is not a vllm-torchtpu dependency),
one process per host:

    python -m tools.rl_parity.trainers.maxtext.score \\
        --recipe run/recipes/trainer.json --dataset ds.jsonl --out-dir run

Recipe keys:
  config          MaxText base config: a path, or a file name under MaxText's
                  configs dir. Default base.yml.
  overrides       MaxText `key=value` overrides, applied by MaxText's own
                  pyconfig after the base config (the trainer's flags).
  weights.path    MaxText checkpoint (`load_parameters_path`).
  row_length      tokens per packed row (Tunix's max_seq_token_per_tpu);
                  default: the longest trajectory, rounded up to
                  PAD_MULTIPLE.
  rows_per_step   rows per forward; a multiple of the batch-sharding degree.
  scoring         top_k, logits_chunk (Tunix's compute_logps_chunk_size),
                  routed_experts.

Each trajectory fills one row (segment id 1, positions from 0) padded with
segment 0, as Tunix packs a trajectory that leaves no room for a second one.
The model is MaxText's Transformer behind TunixMaxTextAdapter, called with
`skip_lm_head`; the head then runs in sequence chunks through the adapter's
`compute_final_logits`, upcast to fp32, as `tunix.rl.common` computes the
per-token logprobs and entropy.
"""

import argparse
import dataclasses
import inspect
import json
import math
import os
import pathlib
import re
import sys
import tempfile
import time
from typing import Any

import numpy as np

from tools.rl_parity.core.schema import (
    Dataset,
    ScoreFile,
    load_dataset,
    score_file_name,
)

PAD_MULTIPLE = 4096  # Largest splash attention KV block of the MLPerf recipe.
# Set by this backend from the dataset and the recipe; a recipe override of
# any of them would make the config disagree with the batches it is fed.
DERIVED_KEYS = (
    "load_parameters_path",
    "max_target_length",
    "per_device_batch_size",
    "base_output_directory",
    "run_name",
)
ROUTED_KEY = "rl_parity_routed_experts"


@dataclasses.dataclass(frozen=True)
class Row:
    tokens: np.ndarray  # int32 [L]
    positions: np.ndarray  # int32 [L]
    segment_ids: np.ndarray  # int32 [L]; 1 = trajectory, 0 = padding


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def row_length(lengths: list[int], recipe: dict[str, Any]) -> int:
    longest = max(lengths)
    if "row_length" not in recipe:
        return math.ceil(longest / PAD_MULTIPLE) * PAD_MULTIPLE
    length = int(recipe["row_length"])
    if length < longest:
        raise ValueError(
            f"row_length={length} is shorter than the longest trajectory "
            f"({longest} tokens); raise it or drop it to size rows to the dataset."
        )
    return length


def pack_row(token_ids: list[int], length: int) -> Row:
    n = len(token_ids)
    tokens = np.zeros(length, np.int32)
    tokens[:n] = token_ids
    positions = np.zeros(length, np.int32)
    positions[:n] = np.arange(n)
    segment_ids = np.zeros(length, np.int32)
    segment_ids[:n] = 1
    return Row(tokens, positions, segment_ids)


def steps(lengths: list[int], rows: int) -> list[list[int | None]]:
    """steps[s] = trajectory index per row of forward s (None = filler row).

    Longest first, so the rows of one forward carry similar real work.
    """
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out = []
    for start in range(0, len(order), rows):
        chunk: list[int | None] = list(order[start : start + rows])
        out.append(chunk + [None] * (rows - len(chunk)))
    return out


def pyconfig_argv(
    recipe: dict[str, Any],
    base_config: str,
    seq_len: int,
    rows: int,
    num_devices: int,
    output_dir: str,
) -> list[str]:
    """argv for `pyconfig.initialize`: base config, recipe overrides, then the
    values this backend derives (which the recipe must not set)."""
    overrides = list(recipe.get("overrides", []))
    for item in overrides:
        key, sep, _ = item.partition("=")
        if not sep:
            raise ValueError(f"MaxText override {item!r}: expected key=value.")
        if key in DERIVED_KEYS:
            raise ValueError(
                f"MaxText override {item!r}: {key} is derived from the recipe's "
                "weights.path, row_length and rows_per_step and the dataset; "
                "set those instead."
            )
    return [
        "rl_parity_trainer",
        base_config,
        *overrides,
        f"load_parameters_path={recipe['weights']['path']}",
        f"max_target_length={seq_len}",
        f"per_device_batch_size={rows / num_devices}",
        f"base_output_directory={output_dir}",
        "run_name=rl_parity",
    ]


def merge_results(
    dataset: Dataset,
    results: dict[int, dict[str, np.ndarray]],
    top_k: int,
    num_layers: int,
) -> ScoreFile:
    """Per-trajectory results into one ScoreFile. Row t of trajectory i scores
    token t + 1, so it lands at offsets[i] + t + 1."""
    total = int(dataset.offsets[-1])
    lp = np.full(total, np.nan, np.float32)
    ids = np.full((total, top_k), -1, np.int32)
    tlp = np.full((total, top_k), np.nan, np.float32)
    ent = np.full(total, np.nan, np.float32)
    routed = None
    if num_layers:
        k = next(iter(results.values()))["routed"].shape[-1]
        routed = np.full((total, num_layers, k), np.iinfo(np.uint16).max, np.uint16)
    for i, res in results.items():
        a, b = int(dataset.offsets[i]), int(dataset.offsets[i + 1])
        lp[a + 1 : b] = res["lp"]
        ids[a + 1 : b] = res["ids"]
        tlp[a + 1 : b] = res["tlp"]
        ent[a + 1 : b] = res["ent"]
        if routed is not None:
            routed[a:b] = res["routed"].astype(np.uint16)
    return ScoreFile(
        backend="maxtext",
        mode="teacher_forced",
        dataset_sha256=dataset.sha256,
        offsets=dataset.offsets,
        token_logprob=lp,
        topk_ids=ids,
        topk_logprobs=tlp,
        entropy=ent,
        routed_experts=routed,
    )


def _layer_index(path: tuple) -> int:
    joined = "/".join(str(p) for p in path)
    match = re.search(r"layers_(\d+)", joined)
    if match is None:
        raise ValueError(
            f"routed-expert capture at {joined!r} has no layers_<i> in its path; "
            "scanned layers (scan_layers=true) are not supported, set "
            "scoring.routed_experts=false or scan_layers=false."
        )
    return int(match.group(1))


def _install_routing_capture() -> None:
    """Makes every RoutedMoE sow its top-k expert ids, the way MaxText's
    `return_routed_experts` records them on the vLLM path: top-k of the fp32
    softmax of the gate logits."""
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from maxtext.layers import moe

    original = moe.RoutedMoE.__call__
    signature = inspect.signature(original)

    def call(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        inputs = bound.arguments["inputs"]
        gate_inputs = bound.arguments.get("gate_inputs")
        dtype = jnp.float32 if self.config.float32_gate_logits else self.config.dtype
        source = inputs if gate_inputs is None else gate_inputs
        gate_logits, _ = self.gate(source.astype(dtype))
        _, ids = jax.lax.top_k(
            jax.nn.softmax(gate_logits.astype(jnp.float32), axis=-1),
            self.num_experts_per_tok,
        )
        self.sow(nnx.Intermediate, ROUTED_KEY, ids.astype(jnp.int32))
        return original(self, *args, **kwargs)

    moe.RoutedMoE.__call__ = call


def _base_config(name: str) -> str:
    if os.path.isabs(name):
        return name
    import maxtext.configs

    return os.path.join(os.path.dirname(maxtext.configs.__file__), name)


def _build_scorer(cfg, top_k: int, chunk: int, capture: bool):
    """The model and a jitted forward returning, per row position t < L - 1,
    the logprob of token t + 1, top-k, entropy (and routed experts)."""
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from maxtext.common.common_types import MODEL_MODE_TRAIN
    from maxtext.utils import model_creation_utils

    model, mesh = model_creation_utils.from_pretrained(
        cfg,
        devices=jax.devices(),
        model_mode=MODEL_MODE_TRAIN,
        wrap_with_tunix_adapter=True,
    )
    graphdef, state = nnx.split(model)

    def head_stats(m, hidden, targets):
        # tunix.rl.common.compute_chunked_logps, plus top-k.
        batch, seq, dim = hidden.shape
        hidden = jnp.where(jnp.isfinite(hidden), hidden, 0.0)
        pad = (chunk - seq % chunk) % chunk
        hidden = jnp.pad(hidden, ((0, 0), (0, pad), (0, 0)))
        targets = jnp.pad(targets, ((0, 0), (0, pad)))
        n = (seq + pad) // chunk
        hs = jnp.swapaxes(hidden.reshape(batch, n, chunk, dim), 0, 1)
        ts = jnp.swapaxes(targets.reshape(batch, n, chunk), 0, 1)

        def step(_, xs):
            h, t = xs
            logits = m.compute_final_logits(h).astype(jnp.float32)
            logits = jnp.where(jnp.isfinite(logits), logits, 0.0)
            logp = logits - jax.nn.logsumexp(logits, axis=-1, keepdims=True)
            target_lp = jnp.take_along_axis(logp, t[..., None], axis=-1)[..., 0]
            safe = jnp.where(jnp.isfinite(logp), logp, 0.0)
            probs = jnp.where(jnp.isfinite(logp), jnp.exp(safe), 0.0)
            entropy = -jnp.sum(probs * safe, axis=-1)
            top_lp, top_ids = jax.lax.top_k(logp, top_k)
            return None, (target_lp, top_ids.astype(jnp.int32), top_lp, entropy)

        _, outs = jax.lax.scan(step, None, (hs, ts))

        def unchunk(x):
            x = jnp.swapaxes(x, 0, 1)
            return x.reshape(batch, n * chunk, *x.shape[3:])[:, :seq]

        return tuple(unchunk(x) for x in outs)

    @jax.jit
    def forward(state, tokens, positions, segment_ids):
        m = nnx.merge(graphdef, state)
        hidden, _ = m(
            tokens,
            positions=positions,
            cache=None,
            attention_mask=None,
            segment_ids=segment_ids,
            skip_lm_head=True,
        )
        stats = head_stats(m, hidden[:, :-1], tokens[:, 1:])
        if not capture:
            return stats, None
        sown = nnx.pop(m, nnx.All(nnx.Intermediate, nnx.PathContains(ROUTED_KEY)))
        leaves = jax.tree_util.tree_flatten_with_path(sown.to_pure_dict())[0]
        leaves.sort(key=lambda kv: _layer_index(kv[0]))
        return stats, jnp.stack([v for _, v in leaves], axis=2)

    return mesh, state, forward


def score(cfg, recipe: dict[str, Any], dataset: Dataset, seq_len: int, rows: int):
    import jax
    from flax import linen as nn
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    scoring = recipe.get("scoring", {})
    top_k = int(scoring.get("top_k", 20))
    chunk = int(scoring.get("logits_chunk", 512))
    capture = bool(scoring.get("routed_experts", False))
    if capture:
        _install_routing_capture()
    t0 = time.time()
    mesh, state, forward = _build_scorer(cfg, top_k, chunk, capture)
    _log(f"model loaded in {time.time() - t0:.0f}s; mesh {dict(mesh.shape)}")

    lengths = [len(t.token_ids) for t in dataset.trajectories]
    results: dict[int, dict[str, np.ndarray]] = {}
    num_layers = 0
    with mesh, nn.logical_axis_rules(cfg.logical_axis_rules):
        batch = NamedSharding(mesh, P(("data", "fsdp"), None))
        for s, step in enumerate(steps(lengths, rows)):
            packed = [
                pack_row(
                    dataset.trajectories[i if i is not None else step[0]].token_ids,
                    seq_len,
                )
                for i in step
            ]
            arrays = [
                jax.device_put(np.stack([getattr(r, f) for r in packed]), batch)
                for f in ("tokens", "positions", "segment_ids")
            ]
            t0 = time.time()
            stats, routed = forward(state, *arrays)
            lp, ids, tlp, ent = (np.asarray(x) for x in stats)
            routed = None if routed is None else np.asarray(routed)
            hits, scored = 0, 0
            for r, i in enumerate(step):
                if i is None:
                    continue
                n = lengths[i]
                results[i] = {
                    "lp": lp[r, : n - 1],
                    "ids": ids[r, : n - 1],
                    "tlp": tlp[r, : n - 1],
                    "ent": ent[r, : n - 1],
                    "routed": None if routed is None else routed[r, :n],
                }
                target = np.asarray(dataset.trajectories[i].token_ids[1:])
                hits += int((ids[r, : n - 1, 0] == target).sum())
                scored += n - 1
            if routed is not None:
                num_layers = routed.shape[2]
            real = [i for i in step if i is not None]
            mean_lp = float(np.mean(np.concatenate([results[i]["lp"] for i in real])))
            _log(
                f"step {s + 1}: {len(real)} trajectories in {time.time() - t0:.0f}s; "
                f"mean logp {mean_lp:.4f}, next-token top-1 {hits / scored:.4f}"
            )
    return merge_results(dataset, results, top_k, num_layers)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=pathlib.Path, required=True)
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    recipe = json.loads(args.recipe.read_text())
    os.environ.update({k: str(v) for k, v in recipe.get("env", {}).items()})
    dataset = load_dataset(args.dataset)
    seq_len = row_length([len(t.token_ids) for t in dataset.trajectories], recipe)
    rows = int(recipe.get("rows_per_step", 1))

    import jax
    from maxtext.configs import pyconfig

    # Node-local: MaxText writes run metadata here; the out dir may be a mount.
    output_dir = str(pathlib.Path(tempfile.gettempdir()) / "rl_parity_maxtext")
    cfg_argv = pyconfig_argv(
        recipe,
        _base_config(recipe.get("config", "base.yml")),
        seq_len,
        rows,
        jax.device_count(),
        output_dir,
    )
    _log(f"MaxText config argv: {cfg_argv[1:]}")
    cfg = pyconfig.initialize(cfg_argv)
    _log(
        f"{len(dataset.trajectories)} trajectories, rows of {seq_len}, {rows} per step"
    )
    scores = score(cfg, recipe, dataset, seq_len, rows)
    path = args.out_dir / score_file_name("trainer", "teacher_forced")
    scores.save(path)
    _log(f"saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
