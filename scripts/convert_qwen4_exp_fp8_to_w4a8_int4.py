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
"""Converts a Qwen4Exp FP8 checkpoint to compressed-tensors W4A8 INT4, offline.

The routed MoE experts of the language model go from block-128 FP8 to symmetric
INT4, rounded to nearest, in the compressed-tensors `pack-quantized` format:

  - gate_proj / up_proj: one scale per `--w13-group-size` inputs (default 512)
  - down_proj: one scale per output channel
  - `weight_packed` int32, `weight_scale` float32, `weight_shape` int64

Everything else is copied as is: the FP8 n-gram embedding table, the FP8 MoE
experts of the MTP layer (their `weight_scale_inv` is renamed `weight_scale`,
the name compressed-tensors uses), and all BF16 weights. `config.json` gets the
matching `quantization_config`.

Usage:
  python scripts/convert_qwen4_exp_fp8_to_w4a8_int4.py --src FP8_DIR --dst INT4_DIR
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_PROJ = r"(gate_proj|up_proj|down_proj)"
_LM_EXPERT = rf"model\.language_model\.layers\.\d+\.mlp\.experts\.\d+\.{_PROJ}"
_MTP_EXPERT = rf"mtp\.layers\.\d+\.mlp\.experts\.\d+\.{_PROJ}"
_LM_EXPERT_WEIGHT_RE = re.compile(rf"^({_LM_EXPERT})\.weight$")
_LM_EXPERT_SCALE_RE = re.compile(rf"^({_LM_EXPERT})\.weight_scale_inv$")
_MTP_EXPERT_SCALE_RE = re.compile(rf"^({_MTP_EXPERT})\.weight_scale_inv$")

_FP8_BLOCK = 128
# Bytes per element of the safetensors dtypes a converted shard can hold.
_DTYPE_BYTES = {
    "F32": 4,
    "BF16": 2,
    "F16": 2,
    "F8_E4M3": 1,
    "I32": 4,
    "I64": 8,
    "U8": 1,
    "I8": 1,
}

_FP8_ACTIVATIONS = {
    "type": "float",
    "num_bits": 8,
    "symmetric": True,
    "strategy": "token",
    "dynamic": True,
    "observer": None,
}


def _int4_weights(strategy: str, group_size: int | None) -> dict:
    return {
        "type": "int",
        "num_bits": 4,
        "symmetric": True,
        "strategy": strategy,
        "group_size": group_size,
        "dynamic": False,
        "actorder": None,
        "observer": "minmax",
    }


def build_quantization_config(w13_group_size: int = 512) -> dict:
    """The compressed-tensors `quantization_config` of a converted checkpoint."""
    lm_experts = r"re:^model\.(language_model\.)?layers\.\d+\.mlp\.experts\.\d+\."
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "global_compression_ratio": None,
        "kv_cache_scheme": None,
        "sparsity_config": {},
        "ignore": [
            "lm_head",
            r"re:^model\.visual\..*",
            "re:.*embed_tokens.*",
            "re:.*shared_expert.*",
            r"re:.*\.mlp\.gate$",
            "re:.*self_attn.*",
            "re:.*linear_attn.*",
            "re:.*hyper_connection.*",
            r"re:.*\.ple\..*",
            r"re:^mtp\.fc_.*",
            r"re:^mtp\.hyper_connection.*",
        ],
        "config_groups": {
            "group_0": {
                "targets": [lm_experts + "(gate_proj|up_proj)$"],
                "format": "pack-quantized",
                "weights": _int4_weights("group", w13_group_size),
                "input_activations": dict(_FP8_ACTIVATIONS),
            },
            "group_1": {
                "targets": [lm_experts + "down_proj$"],
                "format": "pack-quantized",
                "weights": _int4_weights("channel", None),
                "input_activations": dict(_FP8_ACTIVATIONS),
            },
            "group_2": {
                "targets": [
                    r"re:^mtp\.layers\.\d+\.mlp\.experts\.\d+\."
                    "(gate_proj|up_proj|down_proj)$"
                ],
                "format": "float-quantized",
                "weights": {
                    "type": "float",
                    "num_bits": 8,
                    "symmetric": True,
                    "strategy": "block",
                    "block_structure": [_FP8_BLOCK, _FP8_BLOCK],
                    "dynamic": False,
                    "observer": "minmax",
                },
                "input_activations": dict(_FP8_ACTIVATIONS),
            },
        },
    }


def dequantize_fp8_block128(
    w_fp8: torch.Tensor, scale_inv: torch.Tensor, block_size: int = _FP8_BLOCK
) -> torch.Tensor:
    """Float32 [N, K] weight from an FP8 one with a scale per block of both dims."""
    out_dim, in_dim = w_fp8.shape
    if out_dim % block_size or in_dim % block_size:
        raise ValueError(
            f"FP8 weight shape {tuple(w_fp8.shape)} is not a multiple of {block_size}."
        )
    bn, bk = out_dim // block_size, in_dim // block_size
    if tuple(scale_inv.shape) != (bn, bk):
        raise ValueError(f"Scale shape {tuple(scale_inv.shape)} is not ({bn}, {bk}).")
    w_f32 = w_fp8.to(torch.float32).reshape(bn, block_size, bk, block_size)
    s_f32 = scale_inv.to(torch.float32).unsqueeze(1).unsqueeze(3)
    return (w_f32 * s_f32).reshape(out_dim, in_dim)


def quantize_and_pack_int4_rtn(
    w_f32: torch.Tensor, group_size: int | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric INT4, rounded to nearest, of a float32 [N, K] weight.

    One scale per `group_size` inputs of an output channel, or per output
    channel when `group_size` is None. Returns the compressed-tensors
    `pack-quantized` triple: int32 [N, K / 8] words of eight offset-8 nibbles,
    lowest nibble first; float32 [N, K / group] scales; and the int64 shape.
    """
    out_dim, in_dim = w_f32.shape
    eff_group = in_dim if group_size is None else group_size
    if in_dim % eff_group or in_dim % 8:
        raise ValueError(f"in_dim={in_dim} does not fit groups of {eff_group}.")
    num_groups = in_dim // eff_group
    blocked = w_f32.reshape(out_dim, num_groups, eff_group)
    abs_max = blocked.abs().amax(dim=-1, keepdim=True)
    scale = (abs_max / 7.0).to(torch.float32)
    scale_inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    q_s4 = torch.clamp(torch.round(blocked * scale_inv), -8.0, 7.0).to(torch.int32)
    q_u4 = ((q_s4 + 8) & 0xF).reshape(out_dim, in_dim // 8, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    packed = (q_u4 << shifts).sum(dim=-1, dtype=torch.int32).contiguous()
    weight_scale = scale.squeeze(-1).contiguous()
    weight_shape = torch.tensor([out_dim, in_dim], dtype=torch.int64)
    return packed, weight_scale, weight_shape


def _written_shard_summary(
    dst_path: str, shard_name: str
) -> tuple[dict[str, str], int]:
    """The index entries and byte size of a shard an earlier run wrote."""
    local_map: dict[str, str] = {}
    total_bytes = 0
    with safe_open(dst_path, framework="pt", device="cpu") as sf:
        for key in sf.keys():  # noqa: SIM118 - safe_open is not a dict
            local_map[key] = shard_name
            sl = sf.get_slice(key)
            numel = 1
            for dim in sl.get_shape():
                numel *= dim
            total_bytes += numel * _DTYPE_BYTES[str(sl.get_dtype())]
    return local_map, total_bytes


def convert_shard(
    shard_name: str,
    src_dir: str,
    dst_dir: str,
    weight_map: dict[str, str],
    w13_group_size: int,
) -> tuple[str, dict[str, str], int, int]:
    """Converts one safetensors shard.

    Returns the shard name, its index entries, its byte size, and the number of
    expert projections converted (-1 when the shard was already written).
    """
    src_path = os.path.join(src_dir, shard_name)
    dst_path = os.path.join(dst_dir, shard_name)
    if os.path.exists(dst_path):
        local_map, total_bytes = _written_shard_summary(dst_path, shard_name)
        return shard_name, local_map, total_bytes, -1

    out_tensors: dict[str, torch.Tensor] = {}
    converted = 0
    with safe_open(src_path, framework="pt", device="cpu") as sf:
        for key in sf.keys():  # noqa: SIM118 - safe_open is not a dict
            # The FP8 scale of a language-model expert goes with its weight.
            if _LM_EXPERT_SCALE_RE.match(key):
                continue

            m = _LM_EXPERT_WEIGHT_RE.match(key)
            if m:
                prefix, proj = m.group(1), m.group(2)
                scale_key = f"{prefix}.weight_scale_inv"
                scale_shard = weight_map[scale_key]
                if scale_shard == shard_name:
                    scale_inv = sf.get_tensor(scale_key)
                else:
                    with safe_open(
                        os.path.join(src_dir, scale_shard), framework="pt", device="cpu"
                    ) as other:
                        scale_inv = other.get_tensor(scale_key)
                w_fp8 = sf.get_tensor(key)
                if w_fp8.dtype != torch.float8_e4m3fn:
                    raise ValueError(
                        f"{key} in {shard_name} is {w_fp8.dtype}, not FP8."
                    )
                w_f32 = dequantize_fp8_block128(w_fp8, scale_inv)
                group_size = w13_group_size if proj != "down_proj" else None
                packed, scale, shape = quantize_and_pack_int4_rtn(w_f32, group_size)
                out_tensors[f"{prefix}.weight_packed"] = packed
                out_tensors[f"{prefix}.weight_scale"] = scale
                out_tensors[f"{prefix}.weight_shape"] = shape
                converted += 1
                continue

            m_mtp = _MTP_EXPERT_SCALE_RE.match(key)
            if m_mtp:
                out_tensors[f"{m_mtp.group(1)}.weight_scale"] = sf.get_tensor(key)
                continue

            out_tensors[key] = sf.get_tensor(key)

    total_bytes = sum(t.numel() * t.element_size() for t in out_tensors.values())
    local_map = dict.fromkeys(out_tensors, shard_name)
    # Write to a temporary name so an interrupted run leaves no partial shard.
    tmp_path = dst_path + ".tmp"
    save_file(out_tensors, tmp_path, metadata={"format": "pt"})
    os.replace(tmp_path, dst_path)
    return shard_name, local_map, total_bytes, converted


def _convert_shard_in_worker(
    args: tuple[str, str, str, dict[str, str], int, int],
) -> tuple[str, dict[str, str], int, int]:
    *shard_args, threads = args
    torch.set_num_threads(threads)
    return convert_shard(*shard_args)


def convert_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    w13_group_size: int = 512,
    workers: int = 16,
    threads_per_worker: int = 2,
    max_shards: int = 0,
) -> dict:
    """Converts the checkpoint in `src_dir` into `dst_dir`; returns the new index.

    Shards already in `dst_dir` are kept, so an interrupted run can be resumed
    with the same options. With `workers` of 1 the shards are converted in this
    process, with torch's own thread count.
    """
    index_path = src_dir / "model.safetensors.index.json"
    src_cfg_path = src_dir / "config.json"
    for path in (index_path, src_cfg_path):
        if not path.is_file():
            raise FileNotFoundError(f"The source checkpoint has no {path}.")
    weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
    if not any(_LM_EXPERT_WEIGHT_RE.match(key) for key in weight_map):
        raise ValueError(
            f"{index_path} lists no language-model MoE expert weight "
            "(model.language_model.layers.N.mlp.experts.M.*_proj.weight)."
        )
    cfg = json.loads(src_cfg_path.read_text())
    if "text_config" not in cfg:
        raise ValueError(f"{src_cfg_path} has no text_config.")
    # The n-gram embedding table stays FP8, but the INT4 quantization config
    # lists it under `ignore`, so the loader takes its dtype from this field.
    cfg["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
    cfg["quantization_config"] = build_quantization_config(w13_group_size)
    dst_cfg_path = dst_dir / "config.json"
    if dst_cfg_path.is_file() and json.loads(dst_cfg_path.read_text()) != cfg:
        raise ValueError(
            f"{dst_cfg_path} is from a conversion with other options or another "
            "source; its shards cannot be reused. Use an empty directory."
        )

    dst_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(set(weight_map.values()))
    if max_shards > 0:
        shards = shards[:max_shards]
    print(
        f"[convert] src={src_dir} dst={dst_dir} shards={len(shards)} "
        f"w13_group={w13_group_size} w2=channel workers={workers}",
        flush=True,
    )

    # The tokenizer and the other metadata files are copied as they are.
    rewritten = ("config.json", "model.safetensors.index.json")
    for entry in sorted(src_dir.iterdir()):
        is_weights = entry.name.endswith(".safetensors")
        if entry.is_file() and entry.name not in rewritten and not is_weights:
            shutil.copy2(entry, dst_dir / entry.name)

    dst_cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    start = time.time()
    new_weight_map: dict[str, str] = {}
    total_bytes = 0
    total_converted = 0
    work = [
        (sh, str(src_dir), str(dst_dir), weight_map, w13_group_size, threads_per_worker)
        for sh in shards
    ]
    with contextlib.ExitStack() as stack:
        if workers > 1:
            pool = stack.enter_context(
                concurrent.futures.ProcessPoolExecutor(max_workers=workers)
            )
            results = pool.map(_convert_shard_in_worker, work)
        else:
            results = (convert_shard(*args[:-1]) for args in work)
        for done, (shard_name, local_map, shard_bytes, n_conv) in enumerate(results, 1):
            new_weight_map.update(local_map)
            total_bytes += shard_bytes
            total_converted += max(n_conv, 0)
            if done % 10 == 0 or done == len(shards):
                status = "kept" if n_conv < 0 else f"conv={n_conv}"
                print(
                    f"[convert] {done:3d}/{len(shards)} {shard_name} ({status}) "
                    f"size={total_bytes / 1e9:.2f}GB "
                    f"elapsed={time.time() - start:.1f}s",
                    flush=True,
                )

    index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": dict(sorted(new_weight_map.items())),
    }
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n"
    )
    print(
        f"[convert] done in {time.time() - start:.1f}s: tensors={len(new_weight_map)} "
        f"converted_projections={total_converted} size={total_bytes / 1e9:.3f}GB",
        flush=True,
    )
    return index


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--src", required=True, help="FP8 checkpoint directory")
    parser.add_argument("--dst", required=True, help="output directory")
    parser.add_argument(
        "--w13-group-size",
        type=int,
        default=512,
        help="inputs per scale for gate_proj and up_proj",
    )
    parser.add_argument("--workers", type=int, default=16, help="shards in parallel")
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=2,
        help="torch threads of each worker process; not used with --workers 1",
    )
    parser.add_argument(
        "--max-shards",
        type=int,
        default=0,
        help="convert only the first shards, for a dry run (0 = all)",
    )
    args = parser.parse_args()
    convert_checkpoint(
        Path(args.src),
        Path(args.dst),
        w13_group_size=args.w13_group_size,
        workers=args.workers,
        threads_per_worker=args.threads_per_worker,
        max_shards=args.max_shards,
    )


if __name__ == "__main__":
    main()
