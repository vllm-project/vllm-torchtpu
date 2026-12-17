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
"""Fake (quantize-dequantize) per-tensor FP4 KV cache, for accuracy studies.

``TPU_KV_FP4_FAKE_QUANT`` rounds every attention layer's new K and V to FP4
(e2m1) with one static scale per layer for K and one for V (per-tensor, like
vLLM's fp8 ``k_scale`` / ``v_scale``), right before they reach the attention
kernel and the KV cache. The cache keeps its own dtype (run with
``--kv-cache-dtype auto``), so this measures the accuracy of a per-tensor FP4
KV cache, not its memory savings:

- ``per_tensor``: ``x -> s * e2m1(x / s)``.
- ``hadamard``: rotate each head vector by the normalized Hadamard matrix
  ``H`` (orthogonal and symmetric, ``H @ H = I``), quantize in the rotated
  basis and rotate back: ``x -> H @ (s * e2m1(H @ x / s))``. Because ``H`` is
  orthogonal, ``q . k_fq = (H q) . (s * e2m1(H k / s))``: attention sees
  exactly what a real cache storing the rotated, quantized K (and V, with the
  output rotated back) would give.

Scales. The FP4 scale is the fp8 per-tensor scale re-calibrated to the FP4
range: ``s_fp4 = s_fp8 * 448 / 6`` with ``s_fp8 = amax / 448``, i.e.
``s_fp4 = amax / 6``, so the largest calibrated magnitude lands on e2m1's
largest value. ``amax`` is per layer (rotated amax for ``hadamard``) and comes
from a calibration run with ``TPU_KV_FP4_CALIBRATE=<prefix>``: each attention
layer accumulates its K/V amax (raw and rotated) on device and
`KvFp4CalibrationWorkerExtension` dumps them to ``<prefix>.<pid>.json`` per
process. Merge the per-process files with::

    python -m vllm_torchtpu.layers.core.kv_fp4_fake_quant merge OUT.json PREFIX.*.json

and point ``TPU_KV_FP4_SCALES`` at ``OUT.json``. ``TPU_KV_FP4_SCALES=weights`` needs no
calibration: the scales come from the checkpoint's norm and v_proj weights
(see `weight_sigmas`). Without ``TPU_KV_FP4_SCALES``
the layer's own fp8 scale (``layer._k_scale_float``, 1.0 unless the
checkpoint ships one) is used as ``s_fp8``.

The quantizer is a plain elementwise round-to-nearest-even onto the e2m1 grid;
it is not meant to be fast.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import re
import sys
from typing import Any

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0

MODE_PER_TENSOR = "per_tensor"
MODE_HADAMARD = "hadamard"
# Reference only: per-token-head amax scales after the rotation (what a
# per-token FP4 cache does), to separate scale granularity from FP4 itself.
MODE_HADAMARD_TOKEN = "hadamard_token"
MODE_CALIBRATE = "calibrate"
FAKE_QUANT_MODES = (MODE_PER_TENSOR, MODE_HADAMARD, MODE_HADAMARD_TOKEN)

# Calibration statistics per layer, in this order. The amax entries merge by
# max, the rest by sum. The rotation preserves each vector's norm, so the
# rotated sums of squares equal the raw ones and are not recorded.
STAT_NAMES = ("k_amax", "v_amax", "hk_amax", "hv_amax", "k_sumsq", "v_sumsq", "count")
_NUM_MAX_STATS = 4


def resolve_mode() -> str | None:
    """The fake-quant mode from the environment, or None when off."""
    mode = (envs.TPU_KV_FP4_FAKE_QUANT or "").strip().lower()
    calibrate = bool(envs.TPU_KV_FP4_CALIBRATE)
    if mode and calibrate:
        raise ValueError(
            "TPU_KV_FP4_CALIBRATE records unquantized K/V amax; unset "
            "TPU_KV_FP4_FAKE_QUANT for the calibration run."
        )
    if calibrate:
        return MODE_CALIBRATE
    if not mode or mode in ("0", "off", "none"):
        return None
    if mode not in FAKE_QUANT_MODES:
        raise ValueError(
            f"TPU_KV_FP4_FAKE_QUANT={mode!r}: expected one of {FAKE_QUANT_MODES}."
        )
    return mode


# ---------------------------------------------------------------------------
# Quantizer and rotation (torch, traced into the model graph)
# ---------------------------------------------------------------------------


def fake_quantize_fp4_e2m1(
    x: torch.Tensor, scale: float | torch.Tensor
) -> torch.Tensor:
    """``scale * e2m1(x / scale)``: round to the nearest FP4 e2m1 value.

    e2m1 magnitudes are 0, 0.5, 1, 1.5 (step 0.5), 2, 3 (step 1) and 4, 6
    (step 2). Values saturate at +-6; ties round to the even significand, as
    the hardware ``float4_e2m1fn`` cast does. Returns ``x.dtype``.
    """
    y = (x.to(torch.float32) / scale).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX)
    mag = y.abs()
    inv_step = torch.where(
        mag < 2.0,
        torch.full_like(mag, 2.0),
        torch.where(mag < 4.0, torch.ones_like(mag), torch.full_like(mag, 0.5)),
    )
    q = torch.round(mag * inv_step) / inv_step
    return (torch.where(y < 0, -q, q) * scale).to(x.dtype)


def _hadamard_np(n: int) -> np.ndarray:
    """Unnormalized (+-1) Sylvester Hadamard matrix, float32 [n, n]."""
    if n <= 0 or n & (n - 1):
        raise ValueError(f"Hadamard rotation needs a power-of-two head_dim, got {n}")
    h = np.ones((1, 1), np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def _hadamard_torch(n: int, like: torch.Tensor) -> torch.Tensor:
    """Same matrix as `_hadamard_np`, built from ops so it traces as a constant."""
    if n <= 0 or n & (n - 1):
        raise ValueError(f"Hadamard rotation needs a power-of-two head_dim, got {n}")
    h = like.new_ones((1, 1), dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h


def hadamard_rotate(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """``x @ (h / sqrt(n))`` in float32. Applying it twice is the identity."""
    n = x.shape[-1]
    return torch.matmul(x.to(torch.float32), h) * (1.0 / math.sqrt(n))


def fake_quantize_kv(
    mode: str,
    key: torch.Tensor,
    value: torch.Tensor,
    k_scale: float,
    v_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake-quantizes ``[T, num_kv_heads, head_dim]`` K and V to per-tensor FP4."""
    if mode == MODE_PER_TENSOR:
        return (
            fake_quantize_fp4_e2m1(key, k_scale),
            fake_quantize_fp4_e2m1(value, v_scale),
        )
    if mode == MODE_HADAMARD:
        h = _hadamard_torch(key.shape[-1], key)
        k = hadamard_rotate(fake_quantize_fp4_e2m1(hadamard_rotate(key, h), k_scale), h)
        v = hadamard_rotate(
            fake_quantize_fp4_e2m1(hadamard_rotate(value, h), v_scale), h
        )
        return k.to(key.dtype), v.to(value.dtype)
    if mode == MODE_HADAMARD_TOKEN:
        h = _hadamard_torch(key.shape[-1], key)

        def per_token(x: torch.Tensor) -> torch.Tensor:
            r = hadamard_rotate(x, h)
            s = r.abs().amax(-1, keepdim=True).clamp_min(1e-30) / FP4_E2M1_MAX
            return hadamard_rotate(fake_quantize_fp4_e2m1(r, s), h).to(x.dtype)

        return per_token(key), per_token(value)
    raise ValueError(f"unknown FP4 fake-quant mode {mode!r}")


def keep_sink_tokens(
    quantized: torch.Tensor,
    original: torch.Tensor,
    positions: torch.Tensor | None,
    num_sink_tokens: int,
) -> torch.Tensor:
    """Restores the tokens at positions < ``num_sink_tokens`` (attention sinks).

    Without QK-norm the sink token's K/V can sit far below the layer's typical
    magnitude, so a per-tensor scale rounds it to the bottom FP4 steps while
    every query attends to it. A real cache would keep each sequence's first
    slot in bf16 (or give it its own scale); here it simply skips quantization.
    """
    if num_sink_tokens <= 0 or positions is None:
        return quantized
    keep = (positions[: quantized.shape[0]] < num_sink_tokens).view(-1, 1, 1)
    return torch.where(keep, original, quantized)


# ---------------------------------------------------------------------------
# Scales
# ---------------------------------------------------------------------------


@functools.cache
def _load_scales(path: str) -> dict[str, dict[str, float]]:
    with open(path) as f:
        data = json.load(f)
    return data.get("layers", data)


def fp4_scale_from_fp8_scale(fp8_scale: float) -> float:
    """Re-calibrates an fp8 per-tensor scale (amax / 448) to FP4 (amax / 6)."""
    return fp8_scale * (FP8_E4M3_MAX / FP4_E2M1_MAX)


# ---------------------------------------------------------------------------
# Calibration-free scales from weights ("norm-anchored 4-sigma rule")
# ---------------------------------------------------------------------------
#
# Pre-norm transformers pin the norm of every K/V projection input: the
# pre-attention RMSNorm output is ``g_in * h / rms(h)`` with ``||h / rms(h)|| =
# sqrt(D)``, and QK-norm pins K itself to ``g_k * k / rms(k)``. The normalized
# Hadamard rotation spreads each head vector evenly, so every rotated
# coordinate is close to Gaussian with std ``||x|| / sqrt(d)``. That std is
# therefore predictable from weights alone:
#
#   sigma_K = rms(g_k)                                         (QK-norm weight)
#   sigma^2 = (||W diag(g_in)||_F^2 + ||b||^2) / d_out          (K or V projection)
#
# The second line covers K without QK-norm, V, biases (Qwen2, gpt-oss) and fused
# qkv projections (Phi-3). Models without a pre-attention norm (OLMo2 applies
# RMSNorm to each block's output instead) project the raw residual stream; its
# mean square follows from the embeddings plus the normalized block outputs
# added before the layer, ``E||h_l||^2 = mean_vocab ||e||^2 + D * sum_j
# mean(g_post_j^2)``, and replaces ``g_in^2`` above. The scale maps FP4's
# largest value (6) to 4 sigma, inside the flat minimum of e2m1's error vs.
# clipping for Gaussian to heavy-tailed data (about 3 to 4.5 sigma):
#
#   s = (4 / 6) * sigma
#
# Known limit: a residual stream with a persistent massive channel that the
# input norm suppresses (Gemma2/3 sandwich norms) makes the input anisotropic
# and the V (and linear K) formula overestimate sigma several-fold; derive
# those scales from a data-free random-token probe instead (calibration flow
# with random token ids, merged with ``--clip-sigmas 4``).

SCALES_FROM_WEIGHTS = "weights"
WEIGHT_RULE_CLIP_SIGMAS = 4.0


def _uses_gemma_norm(model_type: str) -> bool:
    """RMSNorm weights stored as ``w`` with the norm scaling by ``1 + w``."""
    return model_type.startswith(("qwen3_next", "qwen3_5", "gemma"))


def _read_linear(get: Any, prefix: str) -> np.ndarray:
    """A dequantized ``[out, in]`` float32 weight (block / per-tensor fp8 too)."""
    w = get(prefix + ".weight")
    block_scale = get(prefix + ".weight_scale_inv", missing_ok=True)
    if block_scale is not None:
        if block_scale.ndim == 2:
            bo = -(-w.shape[0] // block_scale.shape[0])
            bi = -(-w.shape[1] // block_scale.shape[1])
            block_scale = np.repeat(np.repeat(block_scale, bo, 0), bi, 1)
            block_scale = block_scale[: w.shape[0], : w.shape[1]]
        w = w * block_scale
    scale = get(prefix + ".weight_scale", missing_ok=True)
    if scale is not None:
        w = w * (scale if scale.ndim < 2 else scale.reshape(-1, 1))
    return w


def _kv_projection(
    get: Any, prefix: str, cfg: dict[str, Any], kind: str
) -> tuple[np.ndarray, np.ndarray | None]:
    """``(W, b)`` of a layer's K (``kind="k"``) or V projection, separate or fused."""
    attn = f"{prefix}.self_attn"
    if get(f"{attn}.{kind}_proj.weight", missing_ok=True) is not None:
        return _read_linear(get, f"{attn}.{kind}_proj"), get(
            f"{attn}.{kind}_proj.bias", missing_ok=True
        )
    w = _read_linear(get, f"{attn}.qkv_proj")  # [q | k | v] rows (Phi-3)
    b = get(f"{attn}.qkv_proj.bias", missing_ok=True)
    heads = cfg["num_attention_heads"]
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
    kv = cfg.get("num_key_value_heads", heads) * head_dim
    start = heads * head_dim + (kv if kind == "v" else 0)
    return w[start : start + kv], None if b is None else b[start : start + kv]


def _proj_sigma(w: np.ndarray, b: np.ndarray | None, m2: np.ndarray) -> float:
    """std of ``W x + b`` for an input with per-channel mean square ``m2``."""
    num = float((np.square(w) * m2[None, :]).sum())
    if b is not None:
        num += float(np.square(b).sum())
    return float(np.sqrt(num / w.shape[0]))


def weight_sigmas(
    get: Any,
    layer_prefixes: dict[int, str],
    gemma_norm: bool,
    cfg: dict[str, Any] | None = None,
) -> dict[int, tuple[float, float]]:
    """``{layer index: (sigma_K, sigma_V)}`` from checkpoint tensors.

    ``get(name, missing_ok=False)`` returns a float32 numpy array (or None
    for a missing optional tensor); ``layer_prefixes`` maps a layer index to
    its checkpoint prefix (``model.layers.3``); ``cfg`` is the text config
    (head counts for fused qkv projections).
    """
    cfg = cfg or {}

    def gamma(name: str) -> np.ndarray | None:
        """An RMSNorm's effective scale (``1 + w`` for Gemma-style norms)."""
        g = get(name, missing_ok=True)
        return None if g is None else (1.0 + g if gemma_norm else g)

    res_ms = None  # residual stream mean square per channel, for models without g_in
    out = {}
    for idx in sorted(layer_prefixes):
        prefix = layer_prefixes[idx]
        w_v, b_v = _kv_projection(get, prefix, cfg, "v")
        g_in = gamma(prefix + ".input_layernorm.weight")
        if g_in is not None:
            m2 = np.square(g_in)
        else:
            if res_ms is None:
                emb = get(prefix.rsplit("layers.", 1)[0] + "embed_tokens.weight")
                res_ms = float(np.square(emb).sum(1).mean()) / emb.shape[1]
            m2 = np.full(w_v.shape[1], res_ms)
        g_k = gamma(prefix + ".self_attn.k_norm.weight")
        sigma_k = (
            float(np.sqrt(np.mean(np.square(g_k))))
            if g_k is not None
            else _proj_sigma(*_kv_projection(get, prefix, cfg, "k"), m2)
        )
        out[idx] = (sigma_k, _proj_sigma(w_v, b_v, m2))
        if g_in is None:  # residual accounting: the normalized block outputs
            for name in ("post_attention_layernorm", "post_feedforward_layernorm"):
                g = gamma(f"{prefix}.{name}.weight")
                if g is not None:
                    res_ms += float(np.mean(np.square(g)))
    return out


@functools.cache
def _checkpoint_weight_sigmas(model: str) -> dict[int, tuple[float, float]]:
    """`weight_sigmas` for every attention layer of a local or HF checkpoint."""
    from safetensors import safe_open

    model_dir = model
    if not os.path.isdir(model_dir):
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(model, local_files_only=True)
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    text_cfg = cfg.get("text_config", cfg)
    model_type = text_cfg.get("model_type", "") or cfg.get("model_type", "")
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        with safe_open(os.path.join(model_dir, "model.safetensors"), "np") as f:
            weight_map = dict.fromkeys(f.keys(), "model.safetensors")

    def get(name: str, missing_ok: bool = False) -> np.ndarray | None:
        if name not in weight_map:
            if missing_ok:
                return None
            raise KeyError(f"{model}: checkpoint has no tensor {name!r}")
        with safe_open(os.path.join(model_dir, weight_map[name]), "pt") as f:
            return f.get_tensor(name).float().numpy()

    prefixes = {}
    pattern = re.compile(r"^(.*?layers\.(\d+))\.self_attn\.(v|qkv)_proj\.weight$")
    for name in weight_map:
        m = pattern.match(name)
        # Language-model layers only: no MTP, vision tower or audio encoder.
        skip = ("vision", "visual", "audio", "siglip")
        if m and not name.startswith("mtp") and not any(t in name for t in skip):
            prefixes.setdefault(int(m.group(2)), m.group(1))
    sigmas = weight_sigmas(get, prefixes, _uses_gemma_norm(model_type), text_cfg)
    logger.info(
        "FP4 KV scales from weights (%s, gemma_norm=%s): %d attention layers",
        model,
        _uses_gemma_norm(model_type),
        len(sigmas),
    )
    return sigmas


def _weight_rule_scales(layer_name: str | None) -> tuple[float, float]:
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        get_vllm_model_wrapper_context,
    )

    vllm_config = get_vllm_model_wrapper_context().vllm_config
    if vllm_config is None:
        raise RuntimeError("TPU_KV_FP4_SCALES=weights needs the model config")
    m = re.search(r"layers\.(\d+)\.", layer_name or "")
    sigmas = _checkpoint_weight_sigmas(vllm_config.model_config.model)
    if m is None or int(m.group(1)) not in sigmas:
        raise KeyError(
            f"TPU_KV_FP4_SCALES=weights: no checkpoint layer for {layer_name!r}"
        )
    sigma_k, sigma_v = sigmas[int(m.group(1))]
    kappa = WEIGHT_RULE_CLIP_SIGMAS / FP4_E2M1_MAX
    return kappa * sigma_k, kappa * sigma_v


def layer_fp4_scales(mode: str, layer: Any) -> tuple[float, float]:
    """The (k, v) FP4 scales of an attention layer for `mode`."""
    path = envs.TPU_KV_FP4_SCALES
    layer_name = getattr(layer, "layer_name", None)
    if path == SCALES_FROM_WEIGHTS:
        k_scale, v_scale = _weight_rule_scales(layer_name)
        logger.info_once(
            "FP4 fake-quant (%s) %s: k_scale=%.6g v_scale=%.6g (from weights)",
            mode,
            layer_name,
            k_scale,
            v_scale,
        )
        return k_scale, v_scale
    if not path:
        k_fp8 = float(layer._k_scale_float)
        v_fp8 = float(layer._v_scale_float)
        if mode == MODE_HADAMARD:
            logger.warning_once(
                "TPU_KV_FP4_FAKE_QUANT=hadamard without TPU_KV_FP4_SCALES: "
                "using the unrotated fp8 scales; calibrate the rotated amax."
            )
    else:
        layers = _load_scales(path)
        if layer_name not in layers:
            raise KeyError(
                f"TPU_KV_FP4_SCALES={path} has no entry for attention layer "
                f"{layer_name!r} (has {len(layers)} layers)."
            )
        stats = layers[layer_name]
        if "k_scale" in stats and "v_scale" in stats:  # e.g. merge --clip-sigmas
            k_scale, v_scale = float(stats["k_scale"]), float(stats["v_scale"])
            if not (k_scale > 0.0 and v_scale > 0.0):
                raise ValueError(
                    f"non-positive KV scale for {layer_name} in {path}: "
                    f"{k_scale}, {v_scale} (no K/V recorded?)"
                )
            logger.info_once(
                "FP4 fake-quant (%s) %s: k_scale=%.6g v_scale=%.6g (from %s)",
                mode,
                layer_name,
                k_scale,
                v_scale,
                path,
            )
            return k_scale, v_scale
        prefix = "h" if mode == MODE_HADAMARD else ""
        k_fp8 = float(stats[f"{prefix}k_amax"]) / FP8_E4M3_MAX
        v_fp8 = float(stats[f"{prefix}v_amax"]) / FP8_E4M3_MAX
    if k_fp8 <= 0.0 or v_fp8 <= 0.0:
        raise ValueError(f"non-positive KV scale for {layer_name}: {k_fp8}, {v_fp8}")
    k_scale = fp4_scale_from_fp8_scale(k_fp8)
    v_scale = fp4_scale_from_fp8_scale(v_fp8)
    logger.info_once(
        "FP4 fake-quant (%s) %s: k_scale=%.6g v_scale=%.6g (fp8 %.6g / %.6g)",
        mode,
        layer_name,
        k_scale,
        v_scale,
        k_fp8,
        v_fp8,
    )
    return k_scale, v_scale


# ---------------------------------------------------------------------------
# Calibration (per-layer statistics accumulated on device, dumped over RPC)
# ---------------------------------------------------------------------------
#
# torch_tpu serializes every jax_op and cannot serialize host callbacks, so the
# traced forward cannot hand values to the host. Instead every attention layer
# owns a small float32 tensor on its device, and each forward folds the step's
# K/V statistics into it with ``copy_`` (the same in-place writeback the KV
# cache update uses, so it survives torch.compile). The worker methods in
# `KvFp4CalibrationWorkerExtension` zero and dump these tensors between steps.

_calib_buffers: dict[str, torch.Tensor] = {}


def _layer_device(layer: Any) -> torch.device:
    scale = getattr(layer, "_k_scale", None)
    if isinstance(scale, torch.Tensor) and scale.device.type != "cpu":
        return scale.device
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        get_vllm_model_wrapper_context,
    )

    vllm_config = get_vllm_model_wrapper_context().vllm_config
    if vllm_config is None:
        raise RuntimeError("KV FP4 calibration: cannot find the layer's device")
    return torch.device(vllm_config.device_config.device)


def _calibration_buffer(layer_name: str, layer: Any) -> torch.Tensor:
    buf = _calib_buffers.get(layer_name)
    if buf is None:
        buf = torch.zeros(
            len(STAT_NAMES), dtype=torch.float32, device=_layer_device(layer)
        )
        _calib_buffers[layer_name] = buf
    return buf


def kv_calibration_stats(key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """`STAT_NAMES` of one step's ``[..., head_dim]`` K and V, float32."""
    n = key.shape[-1]
    k = key.reshape(-1, n).to(torch.float32)
    v = value.reshape(-1, n).to(torch.float32)
    h = _hadamard_torch(n, k)
    return torch.stack(
        [
            k.abs().amax(),
            v.abs().amax(),
            hadamard_rotate(k, h).abs().amax(),
            hadamard_rotate(v, h).abs().amax(),
            (k * k).sum(),
            (v * v).sum(),
            torch.ones_like(k).sum(),
        ]
    )


def merge_calibration_stats(old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """amax entries merge by max, sums by sum."""
    return torch.cat(
        [
            torch.maximum(old[:_NUM_MAX_STATS], new[:_NUM_MAX_STATS]),
            old[_NUM_MAX_STATS:] + new[_NUM_MAX_STATS:],
        ]
    )


def reset_calibration() -> int:
    """Zeroes every layer's statistics (e.g. after warm-up's dummy batches)."""
    for buf in _calib_buffers.values():
        buf.zero_()
    return len(_calib_buffers)


def dump_calibration(prefix: str) -> str:
    """Writes this process's statistics to ``<prefix>.<pid>.json``."""
    payload = {
        "stat_names": list(STAT_NAMES),
        "layers": {
            name: dict(zip(STAT_NAMES, (float(x) for x in buf.cpu().tolist())))
            for name, buf in sorted(_calib_buffers.items())
        },
    }
    path = f"{prefix}.{os.getpid()}.json"
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)
    return path


class KvFp4CalibrationWorkerExtension:
    """Worker methods for the calibration run.

    Serve with ``--worker-extension-cls
    vllm_torchtpu.layers.core.kv_fp4_fake_quant.KvFp4CalibrationWorkerExtension``
    and ``VLLM_SERVER_DEV_MODE=1``, then ``POST /collective_rpc`` with
    ``{"method": "kv_fp4_calibration_reset"}`` before the calibration traffic
    and ``{"method": "kv_fp4_calibration_dump"}`` after it (every engine's
    workers run it, also under data parallelism).
    """

    def kv_fp4_calibration_reset(self) -> int:
        return reset_calibration()

    def kv_fp4_calibration_dump(self, prefix: str = "") -> str:
        prefix = prefix or envs.TPU_KV_FP4_CALIBRATE
        if not prefix:
            raise ValueError("set TPU_KV_FP4_CALIBRATE or pass a prefix")
        return dump_calibration(prefix)


# ---------------------------------------------------------------------------
# Attention hooks
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class KvFp4State:
    """Per-layer state, resolved before torch.compile traces the model."""

    mode: str
    k_scale: float = 0.0
    v_scale: float = 0.0
    calib_stats: torch.Tensor | None = None
    sink_tokens: int = 0


def prepare(mode: str, layer: Any) -> KvFp4State:
    """Resolves the layer's FP4 scales or allocates its calibration tensor.

    Called from ``PallasAttentionBackendImpl.initialize_kernel`` so that the
    traced forward only reads floats and an existing tensor (file reads and
    allocations inside the trace would break or re-create them per graph).
    """
    if mode == MODE_CALIBRATE:
        layer_name = getattr(layer, "layer_name", None) or f"layer@{id(layer):x}"
        return KvFp4State(mode, calib_stats=_calibration_buffer(layer_name, layer))
    sink = envs.TPU_KV_FP4_SINK_TOKENS
    if mode == MODE_HADAMARD_TOKEN:  # per-token scales: no per-tensor scale needed
        return KvFp4State(mode, sink_tokens=sink)
    k_scale, v_scale = layer_fp4_scales(mode, layer)
    return KvFp4State(mode, k_scale, v_scale, sink_tokens=sink)


def apply(
    state: KvFp4State,
    key: torch.Tensor,
    value: torch.Tensor,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calibrates or fake-quantizes ``[T, num_kv_heads, head_dim]`` K and V.

    ``positions`` (per-token sequence positions) is only needed for
    ``TPU_KV_FP4_SINK_TOKENS``.
    """
    if state.mode == MODE_CALIBRATE:
        stats = state.calib_stats
        assert stats is not None
        stats.copy_(merge_calibration_stats(stats, kv_calibration_stats(key, value)))
        return key, value
    k, v = fake_quantize_kv(state.mode, key, value, state.k_scale, state.v_scale)
    if state.sink_tokens > 0:
        k = keep_sink_tokens(k, key, positions, state.sink_tokens)
        v = keep_sink_tokens(v, value, positions, state.sink_tokens)
    return k, v


# ---------------------------------------------------------------------------
# CLI: merge per-process calibration files
# ---------------------------------------------------------------------------


def merge_calibration_files(
    paths: list[str], clip_sigmas: float | None = None
) -> dict[str, Any]:
    """Merges per-process calibration JSONs (amax by max, sums by sum).

    With ``clip_sigmas``, every layer also gets ``k_scale``/``v_scale`` that map
    FP4's largest value to ``clip_sigmas`` times the measured rms (rms is
    rotation invariant, so the same scales serve the Hadamard mode); a loaded
    scales file then uses them instead of the amax.
    """
    merged: dict[str, np.ndarray] = {}
    for path in paths:
        with open(path) as f:
            layers = json.load(f)["layers"]
        for name, stats in layers.items():
            arr = np.array([stats[s] for s in STAT_NAMES], np.float64)
            old = merged.get(name)
            if old is not None:
                arr[:_NUM_MAX_STATS] = np.maximum(
                    old[:_NUM_MAX_STATS], arr[:_NUM_MAX_STATS]
                )
                arr[_NUM_MAX_STATS:] += old[_NUM_MAX_STATS:]
            merged[name] = arr
    out: dict[str, Any] = {"stat_names": list(STAT_NAMES), "layers": {}}
    for name, arr in sorted(merged.items()):
        entry = dict(zip(STAT_NAMES, (float(x) for x in arr)))
        count = max(entry["count"], 1.0)
        k_rms = math.sqrt(entry["k_sumsq"] / count)
        v_rms = math.sqrt(entry["v_sumsq"] / count)
        # amax / rms: how far the largest value sits above the typical one.
        # The FP4 grid spans amax, so a high ratio leaves most values in the
        # lowest few e2m1 steps.
        entry.update(
            k_rms=k_rms,
            v_rms=v_rms,
            k_amax_over_rms=entry["k_amax"] / max(k_rms, 1e-30),
            v_amax_over_rms=entry["v_amax"] / max(v_rms, 1e-30),
            hk_amax_over_rms=entry["hk_amax"] / max(k_rms, 1e-30),
            hv_amax_over_rms=entry["hv_amax"] / max(v_rms, 1e-30),
        )
        if clip_sigmas is not None:
            entry.update(
                k_scale=clip_sigmas / FP4_E2M1_MAX * k_rms,
                v_scale=clip_sigmas / FP4_E2M1_MAX * v_rms,
            )
        out["layers"][name] = entry
    return out


def _main(argv: list[str]) -> int:
    clip_sigmas = None
    if "--clip-sigmas" in argv:
        i = argv.index("--clip-sigmas")
        clip_sigmas = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    if len(argv) < 3 or argv[0] != "merge":
        sys.stderr.write(
            f"{__doc__}\nusage: python -m {__name__} merge OUT.json IN.json ... "
            "[--clip-sigmas C]\n"
        )
        return 2
    out = merge_calibration_files(argv[2:], clip_sigmas)
    with open(argv[1], "w") as f:
        json.dump(out, f, indent=1)
    for name, e in out["layers"].items():
        sys.stdout.write(
            f"{name}: k_amax={e['k_amax']:.4g} (x{e['k_amax_over_rms']:.1f} rms) "
            f"hk_amax={e['hk_amax']:.4g} (x{e['hk_amax_over_rms']:.1f}) "
            f"v_amax={e['v_amax']:.4g} (x{e['v_amax_over_rms']:.1f}) "
            f"hv_amax={e['hv_amax']:.4g} (x{e['hv_amax_over_rms']:.1f})\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
