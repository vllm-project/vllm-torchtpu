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
"""Loading the per-output-channel FP4 Qwen3.8 checkpoint (tools/fp4ckpt).

The checkpoint keeps the FP8 one's names and structure; every linear weight it
converted is a pair `<base>.weight` (uint8 `[N, K/2]`, e2m1 codes, low nibble =
even k) + `<base>.weight_scale` (f32 `[N]`), and `config.json`'s
`quantization_config.fp4_per_channel` describes it. `rewrite` turns each pair
back into what the model's loaders take, so module construction, sharding and
every BF16 check stay as they are for the FP8 checkpoint:

- dense linears: the BF16 weight `dequant_nk(q, s)` (FP4-grid values); decode
  consumers re-quantize it with `fp4pc.quant_kn` under QWEN4_EXP_FP4_DENSE, which
  reproduces the checkpoint codes (see fp4pc).
- routed experts: the codes as exact e4m3 values with unit 128x128 block scales,
  and the per-channel scale stashed on the expert module (`FP4CK_SCALE_ATTR`).
  The FP8 MoE method's usual block -> per-channel e4m3 requantization then gets
  scale 6/448 per channel, and `apply_stashed_scale` multiplies the stashed `s`
  in, giving a per-channel FP8 model of the FP4 weights; FP4D arming
  (VLLM_TPU_FP4_DECODE_EXPERTS=1) requantizes it back to exactly the checkpoint
  codes (each row holds a +-6 code; e4m3 rounding of `code * 448 / 6` stays
  within 4% of the code, far inside the e2m1 rounding boundaries) with scale `s`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch

from vllm_torchtpu.logger import init_logger

from .fp4pc import dequant_nk, unpack

logger = init_logger(__name__)

FP4CK_SCALE_ATTR = "_fp4ck_channel_scale"
_EXPERT_RE = re.compile(r"\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$")
# The converted linears (tools/fp4ckpt defaultRe). Other checkpoint tensors may carry their
# own `.weight_scale` (the FP8 PLE n-gram embedding does) and pass through untouched.
_FP4_BASE_RE = re.compile(
    r"^(model\.language_model|mtp)\.(layers\.\d+\.)?("
    r"mlp\.experts\.\d+\.(gate|up|down)_proj|"
    r"mlp\.shared_expert\.(gate|up|down)_proj|"
    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"self_attn\.indexer\.index_qk_proj|"
    r"(attn|mlp)_hyper_connection\.input_mix_weight_(down|up)|"
    r"hyper_connection_mixer\.input_mix_weight_(down|up)|"
    r"fc_embedding|fc_hidden|"
    r"ple\.(key|value)_proj"
    r")$"
)
# e4m3 bytes of the e2m1 values 0, 0.5, 1, 1.5, 2, 3, 4, 6; code bit 3 = sign.
_E4M3_OF_E2M1 = (0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C)


def fp4_per_channel_config(hf_config: Any) -> dict | None:
    """`quantization_config.fp4_per_channel` of the checkpoint, if it is the FP4 one."""
    for cfg in (hf_config, getattr(hf_config, "text_config", None)):
        qc = getattr(cfg, "quantization_config", None) if cfg is not None else None
        if isinstance(qc, dict) and qc.get("fp4_per_channel"):
            return qc["fp4_per_channel"]
    return None


def is_remote_expert_channel_scale(name: str, local_ids: set[int] | None) -> bool:
    """`...experts.<id>.<proj>.weight_scale` of an expert this rank does not own."""
    if local_ids is None or not name.endswith(".weight_scale"):
        return False
    m = _EXPERT_RE.search(name.removesuffix(".weight_scale"))
    return m is not None and int(m.group(1)) not in local_ids


def _e4m3_codes(q_nk: torch.Tensor) -> torch.Tensor:
    c = unpack(q_nk)
    lut = torch.tensor(
        _E4M3_OF_E2M1 + tuple(b | 0x80 for b in _E4M3_OF_E2M1), dtype=torch.uint8
    )
    return lut[c.long().cpu()].view(torch.float8_e4m3fn)


ExpertResolver = Callable[[str], "tuple[torch.nn.Module, int] | None"]


def rewrite(
    weights: Iterable[tuple[str, torch.Tensor]], resolve_expert: ExpertResolver
) -> Iterator[tuple[str, torch.Tensor]]:
    """FP4 checkpoint stream -> the FP8 checkpoint's tensors (see the module doc).

    `resolve_expert(base)` returns `(routed_experts module, local expert index)`
    for a routed expert this rank loads, or None to drop it (another EP rank's)."""
    pending: dict[tuple[str, str], torch.Tensor] = {}
    dense = experts = 0
    for name, tensor in weights:
        if name.endswith(".weight") and tensor.dtype == torch.uint8:
            base, kind, other = name.removesuffix(".weight"), "q", "s"
        elif name.endswith(".weight_scale"):
            base, kind, other = name.removesuffix(".weight_scale"), "s", "q"
        else:
            yield name, tensor
            continue
        if not _FP4_BASE_RE.match(base):
            yield name, tensor
            continue
        mate = pending.pop((base, other), None)
        if mate is None:
            pending[(base, kind)] = tensor
            continue
        q, s = (tensor, mate) if kind == "q" else (mate, tensor)
        n, k2 = (int(d) for d in q.shape)
        if tuple(s.shape) != (n,):
            raise ValueError(f"FP4 checkpoint {base}: scale {tuple(s.shape)} for {(n, k2)}")
        m = _EXPERT_RE.search(base)
        if m is None:
            dense += 1
            yield base + ".weight", dequant_nk(q, s, torch.bfloat16)
            continue
        target = resolve_expert(base)
        if target is None:
            continue
        module, local = target
        _stash(module, local, m.group(2), s.float().cpu())
        experts += 1
        yield base + ".weight", _e4m3_codes(q)
        yield base + ".weight_scale_inv", torch.ones(
            ((n + 127) // 128, (2 * k2 + 127) // 128), dtype=torch.float32
        )
    if pending:
        raise ValueError(
            f"FP4 checkpoint: {len(pending)} unpaired tensors, e.g. {sorted(pending)[:4]}"
        )
    logger.info(
        "FP4 checkpoint: %d dense linears dequantized to BF16, %d routed-expert "
        "projections as e4m3 codes + stashed per-channel scales",
        dense,
        experts,
    )


def _stash(module: torch.nn.Module, local: int, proj: str, s: torch.Tensor) -> None:
    st = getattr(module, FP4CK_SCALE_ATTR, None)
    if st is None:
        e = int(module.local_num_experts)
        inter = int(module.w13_weight.shape[1]) // 2
        hidden = int(module.w2_weight.shape[1])
        st = {
            "w13": torch.full((e, 2 * inter), float("nan")),
            "w2": torch.full((e, hidden), float("nan")),
        }
        setattr(module, FP4CK_SCALE_ATTR, st)
    inter = st["w13"].shape[1] // 2
    want = {"gate_proj": inter, "up_proj": inter, "down_proj": st["w2"].shape[1]}[proj]
    if s.numel() != want:
        raise ValueError(
            f"FP4 checkpoint: {proj} scale has {s.numel()} channels, the expert "
            f"parameter {want} (TP-sliced experts are not supported)"
        )
    if proj == "gate_proj":
        st["w13"][local, :inter] = s
    elif proj == "up_proj":
        st["w13"][local, inter:] = s
    else:
        st["w2"][local] = s


def apply_stashed_scale(
    layer: torch.nn.Module,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    requant_dtype_name: str,
    requant_block_size: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold the FP4 checkpoint's per-channel scales into the requantized
    per-channel FP8 scales (no-op for layers without a stash)."""
    st = getattr(layer, FP4CK_SCALE_ATTR, None)
    if st is None:
        return w13_scale, w2_scale
    if requant_block_size is not None or "e4m3" not in str(requant_dtype_name):
        raise ValueError(
            "FP4 checkpoint experts need the per-channel e4m3 requantization, got "
            f"{requant_dtype_name} block {requant_block_size} (QWEN4_EXP_MOE_FP4 / "
            "MOE_REQUANTIZE_BLOCK_SIZE must be off)"
        )
    out = []
    for name, scale in (("w13", w13_scale), ("w2", w2_scale)):
        s = st[name]
        if bool(torch.isnan(s).any()):
            raise ValueError(f"FP4 checkpoint: {name} scales missing for some local experts")
        if s.numel() != scale.numel():
            raise ValueError(
                f"FP4 checkpoint: {name} scale {tuple(scale.shape)} vs stash {tuple(s.shape)}"
            )
        out.append(scale * s.to(device=scale.device, dtype=scale.dtype).reshape(scale.shape))
    delattr(layer, FP4CK_SCALE_ATTR)
    return out[0], out[1]
