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
"""Trainer-side scorer: TorchTitan on TPU (torch_tpu), teacher-forced.

Launch one process per TPU core, as TorchTitan's TPU trainer does:

    torchrun --nproc_per_node=8 -m tools.rl.parity.trainers.torchtitan.score \
        --recipe run/recipes/trainer.json --dataset ds.jsonl --out-dir run

Recipe keys:
  module, config  TorchTitan config registry entry, e.g.
                  torchtitan.experiments.tpu.qwen3_5 / qwen35_moe_35b.
  overrides       TorchTitan CLI overrides (tyro dotted flags), applied by
                  TorchTitan's own ConfigManager.
  config_fns      names of config transforms in the module's config_registry
                  (e.g. _use_tokamax_gated_delta), applied after parsing.
  weights.path    local HF checkpoint dir (loaded through the model's
                  state-dict adapter).
  scoring         top_k, logits_chunk (rows per lm_head call),
                  routed_experts, hidden_states ({trajectories, positions,
                  max_tokens, sublayers}: residual-stream capture at the
                  positions `schema.select_hidden_positions` picks).

The model is built by the regular TPU trainer (same parallelization, kernels
and patches as training), the HF weights are loaded, and each data-parallel
rank scores its own trajectories in one packed row of a fixed length, padded
past the trajectory as its own segment.
"""

import argparse
import dataclasses
import faulthandler
import importlib
import json
import math
import os
import pathlib
import sys
import tempfile
import time
from typing import Any

import numpy as np

from tools.rl.parity.core.schema import (
    HiddenFile,
    ScoreFile,
    hidden_file_name,
    hidden_point_names,
    load_dataset,
    score_file_name,
    select_hidden_positions,
)

PAD_MULTIPLE = 1024  # Splash attention block size of the TPU recipes.
FUSED_LOSS_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.fused_loss.fused_loss_lm_head"
)
IGNORE_INDEX = -100


def _torchtitan_args(
    recipe: dict[str, Any], seq_len: int, dump: pathlib.Path
) -> list[str]:
    hf = recipe["weights"]["path"]
    return [
        f"--module={recipe['module']}",
        f"--config={recipe['config']}",
        *recipe.get("overrides", []),
        f"--hf_assets_path={hf}",
        "--checkpoint.enable",
        f"--checkpoint.initial_load_path={hf}",
        "--checkpoint.initial_load_in_hf",
        f"--dump_folder={dump}",
        f"--training.max_context_length={seq_len}",
        f"--training.num_tokens_per_microbatch_per_dp_rank={seq_len}",
        # The trainer builds a dataloader it never reads; point it at the
        # small test set that ships with the TorchTitan repo.
        "--dataloader.dataset=c4_test",
        f"--dataloader.dataset_path={_c4_test_path()}",
    ]


def _c4_test_path() -> pathlib.Path:
    import torchtitan

    return (
        pathlib.Path(torchtitan.__file__).resolve().parents[1] / "tests/assets/c4_test"
    )


def _plain_lm_head(cfg) -> None:
    """Scoring needs the final hidden states, not the fused linear+CE loss."""
    from torchtitan.components.loss import CrossEntropyLoss

    imports = cfg.override.imports
    if isinstance(imports, str):
        imports = [imports]
    cfg.override.imports = [
        i for i in imports if (i if isinstance(i, str) else i[0]) != FUSED_LOSS_OVERRIDE
    ]
    cfg.loss = CrossEntropyLoss.Config()


def _hf_prefix_adapter(model_spec, hf_dir: str):
    """Reads multimodal HF checkpoints (`model.language_model.*`) into a
    text-only model spec, whose adapter expects `model.*`."""
    index = json.loads(
        (pathlib.Path(hf_dir) / "model.safetensors.index.json").read_text()
    )
    if not any(k.startswith("model.language_model.") for k in index["weight_map"]):
        return model_spec
    base_factory = model_spec.state_dict_adapter

    def factory(model_config, hf_assets_path):
        adapter = base_factory(model_config, hf_assets_path)
        adapter.hf_language_model_prefix = "model.language_model"
        adapter.from_hf_map = {
            (
                "model.language_model." + k.removeprefix("model.")
                if k.startswith("model.") and not k.startswith("model.language_model.")
                else k
            ): v
            for k, v in adapter.from_hf_map.items()
        }
        to_hf = adapter.to_hf

        def logged_to_hf(state_dict):
            hf = to_hf(state_dict)
            _log(
                f"to_hf: {len(state_dict)} model tensors -> {len(hf)} HF tensors; "
                f"e.g. {sorted(state_dict)[:3]} -> {sorted(hf)[:3]}"
            )
            if not hf:
                raise RuntimeError(
                    "the state-dict adapter mapped no model tensor to HF."
                )
            return hf

        adapter.to_hf = logged_to_hf
        return adapter

    return dataclasses.replace(model_spec, state_dict_adapter=factory)


def _init_process_group_with_cpu_backend(cfg) -> None:
    """The default process group with a gloo backend for CPU tensors.

    DCP's load planning exchanges pickled plans through object collectives;
    over the TPU backend alone they stall for the 35B HF checkpoint. With
    `cpu:gloo` they run on the host. Mirrors TorchTitan's init_distributed,
    which then sees an initialized group and skips its own.
    """
    from datetime import timedelta

    import torch
    import torch.distributed as dist
    from torchtitan.distributed import utils as dist_utils

    if dist.is_initialized():
        return
    dist_utils.enable_fp32_matmul_emulation_with_bf16x9()
    torch.autograd.set_multithreading_enabled(False)
    tpu_backend = dist.Backend.default_device_backend_map.get("tpu", "tpu_dist")
    dist.init_process_group(
        backend=f"tpu:{tpu_backend},cpu:gloo",
        timeout=timedelta(seconds=cfg.comm.init_timeout_seconds),
    )


def _build_trainer(cfg):
    """`experiments/tpu/train.py:start_trainer` up to the trainer, no training."""
    import torch.distributed as dist
    from torchtitan.experiments.tpu import train as tpu_train
    from torchtitan.experiments.tpu import workarounds

    _init_process_group_with_cpu_backend(cfg)
    model_spec = cfg.model_spec
    workarounds.raise_dynamo_recompile_limits(model_spec.model)
    tpu_train._fit_rope_to_context(model_spec.model, cfg.training.max_context_length)
    if dist.is_initialized():
        dist.barrier()
    if cfg.debug.seed is None:
        cfg.debug.seed = 42
    orig_parallelize = model_spec.parallelize_fn

    def patched_parallelize(model, *args, **kwargs):
        workarounds.apply_patches(model, cfg)
        kwargs["tpu_compile_mode"] = cfg.compile.mode
        return orig_parallelize(model, *args, **kwargs)

    model_spec.parallelize_fn = patched_parallelize
    return tpu_train.TPUTrainer(cfg)


def _assignments(lengths: list[int], dp_size: int) -> list[list[int | None]]:
    """steps[s][r] = trajectory scored by dp rank r at step s (None = idle).

    Longest first so ranks in one step carry similar real work.
    """
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    steps = []
    for start in range(0, len(order), dp_size):
        chunk = order[start : start + dp_size]
        steps.append(chunk + [None] * (dp_size - len(chunk)))
    return steps


def _log(message: str) -> None:
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class _RouterCapture:
    def __init__(self, model):
        import torch

        self._ids: list[Any] = []
        routers = [
            (name, mod)
            for name, mod in model.named_modules()
            if name.endswith("moe.router")
        ]
        routers.sort(key=lambda nm: int(nm[0].split("layers.")[1].split(".")[0]))
        self.num_layers = len(routers)
        self._torch = torch
        for _, mod in routers:
            mod.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self._ids.append(output[1].to(self._torch.int32))

    def pop(self) -> np.ndarray:
        """[T, layers, top_k] for the forward that just ran."""
        ids = self._torch.stack(self._ids, dim=1).cpu().numpy()
        self._ids.clear()
        return ids


class _HiddenCapture:
    """Residual stream at fixed rows of every forward, via module hooks.

    Each forward gathers the same number of rows (`rows`, padded with row 0),
    so the hooks' work does not depend on the trajectory. Points: the
    embedding output, the input of each block's `ffn_norm` (the stream after
    the attention residual add) with `sublayers`, and each block's output.
    """

    def __init__(self, model, num_rows: int, sublayers: bool, device):
        import re

        import torch

        self._torch = torch
        self.rows = torch.zeros(num_rows, dtype=torch.int64, device=device)
        self._out: dict[str, Any] = {}
        modules = dict(model.named_modules())
        blocks = {}
        for name, mod in modules.items():
            m = re.search(r"(?:^|\.)layers\.(\d+)$", name)
            if m and int(m.group(1)) not in blocks:
                blocks[int(m.group(1))] = mod
        if sorted(blocks) != list(range(len(blocks))) or not blocks:
            raise NotImplementedError(
                f"hidden-state capture found decoder blocks {sorted(blocks)}; "
                "it needs model.layers.<i> modules (no layer stacking/scan)."
            )
        self.num_layers = len(blocks)
        self.sublayers = sublayers
        self.points = hidden_point_names(self.num_layers, sublayers)
        if "tok_embeddings" not in modules:
            raise NotImplementedError(
                "hidden-state capture needs model.tok_embeddings."
            )
        modules["tok_embeddings"].register_forward_hook(self._keep_output("embed"))
        for i, block in blocks.items():
            if sublayers:
                block.ffn_norm.register_forward_pre_hook(
                    self._keep_input(f"layer{i}.attn")
                )
            block.register_forward_hook(self._keep_output(f"layer{i}"))

    def _gather(self, name: str, x) -> None:
        self._out[name] = x.reshape(-1, x.shape[-1]).index_select(0, self.rows)

    def _keep_output(self, name: str):
        return lambda module, inputs, output: self._gather(name, output)

    def _keep_input(self, name: str):
        return lambda module, inputs: self._gather(name, inputs[0])

    def pop(self, final_hidden) -> np.ndarray:
        """[rows, points, D] of the forward that just ran (bf16 as uint16)."""
        torch = self._torch
        self._gather("final_norm", final_hidden)
        missing = [p for p in self.points if p not in self._out]
        if missing:
            raise RuntimeError(f"hidden-state hooks did not run for {missing[:4]}.")
        stacked = torch.stack([self._out[p] for p in self.points], dim=1).cpu()
        self._out.clear()
        if stacked.dtype == torch.bfloat16:
            return stacked.view(torch.int16).numpy().view(np.uint16)
        return stacked.float().numpy()


def _logprob_stats(hidden, lm_head, labels, top_k: int, chunk: int):
    """Target logprob, top-k and entropy per row of `hidden` [T, D].

    Logits come from the model's own lm_head module (the trainer's sharded
    weights and matmul), upcast to fp32 for the softmax as the RL loss does.
    Every rank runs the same number of chunks: the lm_head may gather its
    sharded weight with a collective on each call.
    """
    import torch

    out_lp, out_ids, out_tlp, out_h = [], [], [], []
    for start in range(0, hidden.shape[0], chunk):
        logits = lm_head(hidden[start : start + chunk]).float()
        logp = torch.log_softmax(logits, dim=-1)
        lab = labels[start : start + chunk]
        out_lp.append(logp.gather(-1, lab.clamp(min=0)[:, None])[:, 0])
        tlp, tids = torch.topk(logp, top_k, dim=-1)
        out_ids.append(tids)
        out_tlp.append(tlp)
        out_h.append(-(logp.exp() * logp).sum(-1))

    def cat(xs):
        return torch.cat(xs).cpu().numpy()

    return cat(out_lp), cat(out_ids), cat(out_tlp), cat(out_h)


def score(cfg, recipe, dataset, out_dir: pathlib.Path) -> None:
    import torch
    import torch.distributed as dist
    from torchtitan.experiments.tpu.components.unflatten_shim import (
        set_unflatten_seq_len,
    )

    scoring = recipe.get("scoring", {})
    top_k = int(scoring.get("top_k", 20))
    chunk = int(scoring.get("logits_chunk", 4096))
    capture = bool(scoring.get("routed_experts", False))

    trainer = _build_trainer(cfg)
    _log("trainer built; loading checkpoint")
    if not trainer.checkpointer.load(step=-1):
        raise RuntimeError("no checkpoint was loaded; check weights.path.")
    _log("checkpoint loaded")
    model = trainer.model_parts[0]
    model.eval()
    model._skip_lm_head = True
    routers = _RouterCapture(model) if capture else None
    hidden_spec = scoring.get("hidden_states")
    wanted = select_hidden_positions(dataset, hidden_spec) if hidden_spec else {}
    hidden = (
        _HiddenCapture(
            model,
            max(len(v) for v in wanted.values()),
            bool(hidden_spec.get("sublayers", False)),
            trainer.device,
        )
        if hidden_spec
        else None
    )

    seq_len = cfg.training.max_context_length
    pd = trainer.parallel_dims
    if (pd.tp, pd.cp, pd.pp, pd.dp_replicate) != (1, 1, 1, 1):
        raise NotImplementedError(
            f"trainer scoring shards trajectories over FSDP ranks only; got tp={pd.tp} "
            f"cp={pd.cp} pp={pd.pp} dp_replicate={pd.dp_replicate}; drop those "
            "overrides."
        )
    dp_rank, dp_size = dist.get_rank(), dist.get_world_size()
    lengths = [len(t.token_ids) for t in dataset.trajectories]
    results: dict[int, dict[str, np.ndarray]] = {}
    for s, step in enumerate(_assignments(lengths, dp_size)):
        idx = step[dp_rank]
        tokens = dataset.trajectories[idx if idx is not None else step[0]].token_ids
        n = len(tokens)
        input_ids = torch.zeros(seq_len, dtype=torch.int64)
        input_ids[:n] = torch.tensor(tokens)
        labels = torch.full((seq_len,), IGNORE_INDEX, dtype=torch.int64)
        labels[: n - 1] = torch.tensor(tokens[1:])
        positions = torch.cat([torch.arange(n), torch.arange(seq_len - n) % seq_len])
        padding = torch.ones(seq_len, dtype=torch.bool)
        padding[:n] = False
        if hidden is not None:
            rows = torch.zeros(hidden.rows.shape[0], dtype=torch.int64)
            if idx in wanted:
                rows[: len(wanted[idx])] = torch.from_numpy(wanted[idx])
            hidden.rows.copy_(rows.to(trainer.device))
        batch = {
            "input": input_ids.to(trainer.device),
            "labels": labels.to(trainer.device),
            "positions": positions.to(trainer.device),
            "padding_mask": padding.to(trainer.device),
        }
        with torch.no_grad(), set_unflatten_seq_len(seq_len):
            inputs, labs, extra = model.preprocess_inputs(
                batch,
                parallel_dims=trainer.parallel_dims,
                parallelism=cfg.parallelism,
                max_num_documents=trainer.dataloader.max_num_documents,
                max_context_length=seq_len,
            )
            with trainer.train_context():
                hidden_out = model(inputs, **extra)
            _log(f"step {s + 1}: forward issued (n={n}, seq_len={seq_len})")
            hidden_out = hidden_out.reshape(-1, hidden_out.shape[-1])
            stats = _logprob_stats(
                hidden_out, model.lm_head, batch["labels"], top_k, chunk
            )
            lp, tids, tlp, ent = (x[: n - 1] for x in stats)
            vectors = hidden.pop(hidden_out) if hidden is not None else None
        routed = routers.pop()[:n] if routers else None
        if idx is not None:
            results[idx] = {
                "lp": lp,
                "ids": tids,
                "tlp": tlp,
                "ent": ent,
                "routed": routed,
                "hidden": vectors[: len(wanted[idx])] if idx in wanted else None,
            }
        top1 = float((tids[:, 0] == np.asarray(tokens[1:n])).mean())
        _log(
            f"trainer: step {s + 1} scored; rank 0 mean logp {float(lp.mean()):.3f}, "
            f"next-token top-1 accuracy {top1:.3f}"
        )
    parts = pathlib.Path(tempfile.gettempdir()) / "rl_parity_trainer_parts"
    parts.mkdir(exist_ok=True)
    np.savez(parts / f"part_{dp_rank}.npz", payload=np.array(results, dtype=object))
    dist.barrier()
    if dist.get_rank() == 0:
        _merge(
            dataset,
            parts,
            out_dir,
            dp_size,
            top_k,
            capture,
            routers.num_layers if routers else 0,
            hidden.points if hidden is not None else None,
            wanted,
        )
    dist.barrier()
    trainer.close()


def _merge(
    dataset,
    parts,
    out_dir,
    dp_size,
    top_k,
    capture,
    num_layers,
    hidden_points,
    wanted,
) -> None:
    total = int(dataset.offsets[-1])
    lp = np.full(total, np.nan, np.float32)
    ids = np.full((total, top_k), -1, np.int32)
    tlp = np.full((total, top_k), np.nan, np.float32)
    ent = np.full(total, np.nan, np.float32)
    routed = None
    hidden_parts = []
    for r in range(dp_size):
        part = parts / f"part_{r}.npz"
        results = np.load(part, allow_pickle=True)["payload"].item()
        for i, res in results.items():
            a, b = int(dataset.offsets[i]), int(dataset.offsets[i + 1])
            # Row t of the forward predicts token t + 1.
            lp[a + 1 : b], ids[a + 1 : b], tlp[a + 1 : b], ent[a + 1 : b] = (
                res["lp"],
                res["ids"],
                res["tlp"],
                res["ent"],
            )
            if capture:
                if routed is None:
                    routed = np.full(
                        (total, num_layers, res["routed"].shape[-1]),
                        np.iinfo(np.uint16).max,
                        np.uint16,
                    )
                routed[a:b] = res["routed"].astype(np.uint16)
            if res["hidden"] is not None:
                hidden_parts.append((i, res["hidden"]))
        part.unlink()
    ScoreFile(
        backend="torchtitan",
        mode="teacher_forced",
        dataset_sha256=dataset.sha256,
        offsets=dataset.offsets,
        token_logprob=lp,
        topk_ids=ids,
        topk_logprobs=tlp,
        entropy=ent,
        routed_experts=routed,
    ).save(out_dir / score_file_name("trainer", "teacher_forced"))
    if hidden_points is not None:
        hidden_parts.sort(key=lambda part: part[0])
        vectors = np.concatenate([v for _, v in hidden_parts])
        HiddenFile(
            backend="torchtitan",
            dataset_sha256=dataset.sha256,
            points=hidden_points,
            positions=np.concatenate(
                [wanted[i] + dataset.offsets[i] for i, _ in hidden_parts]
            ),
            vectors=vectors,
            dtype="bfloat16" if vectors.dtype == np.uint16 else "float32",
        ).save(out_dir / hidden_file_name("trainer"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=pathlib.Path, required=True)
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    # Long silent phases (checkpoint load, first compile) print every rank's
    # stack periodically, so a hang shows where it is.
    faulthandler.dump_traceback_later(600, repeat=True)
    recipe = json.loads(args.recipe.read_text())
    os.environ.update({k: str(v) for k, v in recipe.get("env", {}).items()})
    dataset = load_dataset(args.dataset)
    longest = max(len(t.token_ids) for t in dataset.trajectories)
    seq_len = math.ceil(longest / PAD_MULTIPLE) * PAD_MULTIPLE

    import torchtitan.experiments.tpu.train  # noqa: F401  (registers TPU models)
    from torch_tpu._internal import execution_mode
    from torchtitan.config.manager import ConfigManager
    from torchtitan.experiments.tpu import tpu_flags
    from torchtitan.experiments.tpu.distributed import distributed_utils

    # Node-local: the output dir may be a network mount.
    dump = pathlib.Path(tempfile.gettempdir()) / "rl_parity_torchtitan"
    cfg = ConfigManager().parse_args(_torchtitan_args(recipe, seq_len, dump))
    registry = importlib.import_module(f"{recipe['module']}.config_registry")
    for name in recipe.get("config_fns", []):
        getattr(registry, name)(cfg)
    _plain_lm_head(cfg)
    cfg.model_spec = _hf_prefix_adapter(cfg.model_spec, recipe["weights"]["path"])
    tpu_flags.apply_init_flags(cfg)
    distributed_utils.maybe_init_distributed()
    mode = getattr(execution_mode.EagerMode, cfg.tpu_config.eager_mode)
    with execution_mode.set_eager_mode(mode):
        score(cfg, recipe, dataset, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
