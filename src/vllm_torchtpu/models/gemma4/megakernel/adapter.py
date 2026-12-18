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
"""`MonoProgram` adapter wiring the Gemma 4 FP8 decode megakernel into vLLM."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel.adapter.backbone import find_backbone
from vllm_torchtpu.megakernel.adapter.jax_bridge import build_jax_step_op
from vllm_torchtpu.megakernel.adapter.plugin import ForwardView, RunnerView
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.megakernel.core.runtime.contract import (
    CACHE_LAYOUT_INCOMPATIBLE,
    POOL_LAYOUT_MISMATCH,
    Bucket,
    Decline,
    EligibilityResult,
    LayoutDecline,
    RunnerShape,
    StepDecision,
    StepFn,
    WarmupCase,
)
from vllm_torchtpu.megakernel.core.runtime.stats import check_query_start_loc_uniform
from vllm_torchtpu.utils import synchronize_tensors

from . import (
    DECLINE_UNSUPPORTED_ARCH,
    DECLINE_UNSUPPORTED_CONFIG,
    DECLINE_UNSUPPORTED_QUANT,
)
from .config import (
    FP8_PACKING,
    LANE,
    ActMode,
    ARMode,
    Gemma4MKGeometry,
    KVLayout,
    KVPoolSpec,
    KVWriteMode,
    default_tile_config,
    estimate_smem_bytes,
    estimate_vmem_bytes,
    max_reqs_for_bucket,
)
from .kernel import make_flat_step

logger = init_logger(__name__)

DEFAULT_BUCKETS: tuple[int, ...] = (8, 16, 32, 64, 128, 256)
MAX_TOKENS_PER_REQ = 8
_SUPPORTED_MODEL_TYPES = frozenset({"gemma4_text"})
_SMEM_HARD_CAP_BYTES = 768 * 1024  # leave >= 256 KiB of 1 MiB SMEM for compiler


def _unwrap_kv_cache(obj: Any) -> Any:
    while isinstance(obj, list | tuple) and len(obj) == 1:
        obj = obj[0]
    return obj


def _layout_decline(code: str, msg: str) -> LayoutDecline:
    return LayoutDecline(EligibilityResult(False, code, msg))


def _parse_opt_bool(raw: Any) -> bool | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        return raw
    return str(raw).lower() in ("1", "true", "yes")


def _parse_buckets(raw: Any) -> tuple[int, ...] | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        parts = [p.strip() for p in re.split(r"[,:]", raw) if p.strip()]
        vals = tuple(int(p) for p in parts)
    elif isinstance(raw, list | tuple):
        vals = tuple(int(x) for x in raw)
    elif isinstance(raw, int) and not isinstance(raw, bool):
        vals = (int(raw),)
    else:
        raise MegakernelConfigError(f"gemma4 megakernel: invalid buckets={raw!r}")
    if not vals or any(v <= 0 or v % 8 != 0 for v in vals):
        raise MegakernelConfigError(
            f"gemma4 megakernel: buckets must be positive multiples of 8, got {vals}"
        )
    return tuple(sorted(set(vals)))


def _check_fp8_kn_weight(
    proj: Any, k: int, n: int, label: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and return a zero-copy `(weight [K, N] fp8, scale [N] f32)`."""
    if getattr(proj, "bias", None) is not None:
        raise ValueError(f"{label}: bias is not supported")
    if getattr(proj, WEIGHT_FLIPPED_ATTR, False) is not True:
        raise ValueError(
            f"{label}: expected canonical K-major FP8 weight "
            f"({WEIGHT_FLIPPED_ATTR}=True)"
        )
    w = proj.weight.data
    if not isinstance(w, torch.Tensor) or w.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"{label}: expected float8_e4m3fn weight, got "
            f"{getattr(w, 'dtype', type(w))}"
        )
    if tuple(w.shape) != (k, n):
        raise ValueError(
            f"{label}: expected weight shape {(k, n)}, got {tuple(w.shape)}"
        )
    if not w.is_contiguous() or w.storage_offset() != 0 or w._is_view():
        raise ValueError(
            f"{label}: expected contiguous non-view base buffer for zero-copy "
            f"HBM binding (contiguous={w.is_contiguous()}, "
            f"offset={w.storage_offset()}, is_view={w._is_view()})"
        )
    s = getattr(proj, "weight_scale", None)
    if s is None:
        raise ValueError(f"{label}: missing weight_scale")
    sd = s.data
    if sd.dtype != torch.float32 or tuple(sd.shape) != (n,):
        raise ValueError(
            f"{label}: expected float32 per-channel weight_scale ({n},), "
            f"got {sd.dtype} {tuple(sd.shape)}"
        )
    return w, sd


def _verify_k_eq_v(
    w: torch.Tensor, s: torch.Tensor, q_dim: int, kv_dim: int, label: str
) -> None:
    """Verify global `qkv_proj` K and V slices match bit-for-bit before dropping V."""
    # Compare on CPU via raw D2H copy to avoid eager TPU XLA compilation.
    w_cpu = w[:, q_dim : q_dim + 2 * kv_dim].detach().cpu().view(torch.uint8)
    wk = w_cpu[:, :kv_dim]
    wv = w_cpu[:, kv_dim:]
    if not torch.equal(wk, wv):
        raise ValueError(
            f"{label}: attention_k_eq_v=True but K and V weight slices differ; "
            "refusing to drop V projection columns"
        )
    s_cpu = s[q_dim : q_dim + 2 * kv_dim].detach().cpu()
    if not torch.equal(s_cpu[:kv_dim], s_cpu[kv_dim:]):
        raise ValueError(
            f"{label}: attention_k_eq_v=True but K and V weight_scale slices differ"
        )


def _check_model_eligible(
    view: RunnerView,
) -> tuple[Gemma4MKGeometry, Any] | Decline:
    hf_cfg = view.hf_config
    tc = getattr(hf_cfg, "text_config", hf_cfg)
    model_type = getattr(tc, "model_type", None)
    if model_type not in _SUPPORTED_MODEL_TYPES:
        return Decline(
            DECLINE_UNSUPPORTED_ARCH,
            f"Gemma 4 megakernel requires model_type in "
            f"{sorted(_SUPPORTED_MODEL_TYPES)}, got {model_type!r}",
        )
    if getattr(tc, "enable_moe_block", False) or getattr(tc, "num_experts", None):
        return Decline(
            DECLINE_UNSUPPORTED_CONFIG,
            "Gemma 4 megakernel supports dense Gemma 4 only (MoE disabled).",
        )
    if int(getattr(tc, "hidden_size_per_layer_input", 0) or 0) != 0:
        return Decline(
            DECLINE_UNSUPPORTED_CONFIG,
            "Gemma 4 megakernel does not support per-layer embeddings (PLE).",
        )
    if int(getattr(tc, "num_kv_shared_layers", 0) or 0) != 0:
        return Decline(
            DECLINE_UNSUPPORTED_CONFIG,
            "Gemma 4 megakernel does not support num_kv_shared_layers > 0.",
        )
    if bool(getattr(tc, "attention_bias", False)):
        return Decline(
            DECLINE_UNSUPPORTED_CONFIG,
            "Gemma 4 megakernel requires attention_bias=False.",
        )
    if getattr(tc, "attn_logit_softcapping", None) is not None:
        return Decline(
            DECLINE_UNSUPPORTED_CONFIG,
            "Gemma 4 megakernel does not support attn_logit_softcapping.",
        )
    if getattr(tc, "hidden_activation", None) != "gelu_pytorch_tanh":
        return Decline(
            DECLINE_UNSUPPORTED_CONFIG,
            f"Unsupported hidden_activation="
            f"{getattr(tc, 'hidden_activation', None)!r}.",
        )
    v_cfg = getattr(view, "vllm_config", None)
    spec_cfg = getattr(v_cfg, "speculative_config", None)
    if spec_cfg is not None:
        n_spec = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
        if n_spec + 1 > MAX_TOKENS_PER_REQ:
            return Decline(
                DECLINE_UNSUPPORTED_CONFIG,
                f"Gemma 4 megakernel supports num_speculative_tokens <= "
                f"{MAX_TOKENS_PER_REQ - 1}, got {n_spec}.",
            )
    try:
        geom = Gemma4MKGeometry.from_hf_config(hf_cfg, view.tp_size)
    except ValueError as exc:
        return Decline(DECLINE_UNSUPPORTED_CONFIG, str(exc))
    try:
        backbone = find_backbone(view.model)
    except ValueError as exc:
        return Decline(DECLINE_UNSUPPORTED_ARCH, str(exc))
    if len(backbone.layers) != geom.num_layers:
        return Decline(
            DECLINE_UNSUPPORTED_CONFIG,
            f"Expected {geom.num_layers} layers, found {len(backbone.layers)}.",
        )
    # Check layer 0 & first global layer quant format before agreeing to load.
    sample_ids = [0]
    if geom.has_global and geom.swa_per_cycle < geom.num_layers:
        sample_ids.append(geom.swa_per_cycle)
    for li in sample_ids:
        lyr = backbone.layers[li]
        for proj_name, proj in (
            ("qkv_proj", lyr.self_attn.qkv_proj),
            ("o_proj", lyr.self_attn.o_proj),
            ("gate_up_proj", lyr.mlp.gate_up_proj),
            ("down_proj", lyr.mlp.down_proj),
        ):
            w = getattr(proj, "weight", None)
            if (
                w is None
                or w.dtype != torch.float8_e4m3fn
                or getattr(proj, WEIGHT_FLIPPED_ATTR, False) is not True
            ):
                return Decline(
                    DECLINE_UNSUPPORTED_QUANT,
                    f"layer {li}.{proj_name} is not a K-major per-channel FP8 "
                    "linear weight (VllmFp8LinearMethodTPU required).",
                )
    return geom, backbone


class Gemma4MegakernelProgram:
    """`MonoProgram` serving pure-decode (`T=1`) steps for dense Gemma 4 FP8."""

    display_name = "Gemma4-FP8"

    def __init__(
        self,
        view: RunnerView,
        geom: Gemma4MKGeometry,
        backbone: Any,
        options: Mapping[str, Any],
    ) -> None:
        self.view = view
        self.geom = geom
        self.backbone = backbone
        self.options = dict(options)
        self._opt_buckets = _parse_buckets(options.get("buckets"))
        raw_act = options.get("act_mode")
        self._act_mode = ActMode(str(raw_act).lower()) if raw_act else None
        raw_aq_bf16 = options.get("act_quant_bf16", False)
        self._act_quant_bf16 = (
            raw_aq_bf16
            if isinstance(raw_aq_bf16, bool)
            else str(raw_aq_bf16).lower() in ("1", "true", "yes")
        )
        raw_kvw = options.get("kv_write_mode", KVWriteMode.FUSED_INPLACE.value)
        self._kv_write_mode = KVWriteMode(str(raw_kvw).lower())
        self._mask_invalid_kv = _parse_opt_bool(options.get("mask_invalid_kv"))
        raw_ar = options.get("ar_mode")
        self._ar_mode = ARMode(str(raw_ar).lower()) if raw_ar else None
        self._fast_glb_attn = _parse_opt_bool(options.get("fast_glb_attn"))
        self._coalesce_sp2_dma = _parse_opt_bool(options.get("coalesce_sp2_dma"))
        self._split_kv_g = _parse_opt_bool(options.get("split_kv_g"))
        raw_bts = options.get("attn_btile_s")
        self._attn_btile_s = None if raw_bts is None or raw_bts == "" else int(raw_bts)
        raw_btg = options.get("attn_btile_g")
        self._attn_btile_g = None if raw_btg is None or raw_btg == "" else int(raw_btg)
        raw_nbg = options.get("kv_nbuf_g")
        self._kv_nbuf_g = None if raw_nbg is None or raw_nbg == "" else int(raw_nbg)
        raw_xors = options.get("ar_ici_xors")
        self._opt_ar_ici_xors: tuple[int, int] | None = None
        if raw_xors is not None and raw_xors != "":
            xp = (
                [int(x.strip()) for x in re.split(r"[,:]", raw_xors) if x.strip()]
                if isinstance(raw_xors, str)
                else [int(x) for x in raw_xors]
            )
            if len(xp) != 2 or set(xp) - {2, 4, 6} or xp[0] == xp[1]:
                raise MegakernelConfigError(f"invalid ar_ici_xors={raw_xors!r}")
            self._opt_ar_ici_xors = (xp[0], xp[1])
        self._scopes = int(options.get("scopes", 0) or 0)
        self._profile = str(options.get("profile", "default"))

        self._ar_ici_xors: tuple[int, int] = (2, 4)
        self.mesh: Any = None
        self.smalls: torch.Tensor | None = None
        self.final_norm: torch.Tensor | None = None
        self.w_flat: list[torch.Tensor] = []
        self.pools: list[torch.Tensor] = []
        self._pool_ptrs: list[int] = []
        self.pool_spec: KVPoolSpec | None = None
        self._group_rep_layers: list[str] = []
        self._group_widths: list[int] = []
        self._k_scales: tuple[float, ...] = ()
        self._v_scales: tuple[float, ...] = ()
        self._bucket_list: list[Bucket] = []
        self._bucket_by_b: dict[int, Bucket] = {}
        self._supported_t: set[int] = {1}
        self._logged_mt_first: bool = False
        self.forwards: int = 0
        self.bucket_counts: dict[tuple[int, int], int] = {}

    def hbm_reserve_bytes(self, view: RunnerView) -> int:
        """Reserve HBM for `smalls` (already loaded) and optional SPLIT KV buffers."""
        del view
        if self._kv_write_mode == KVWriteMode.SPLIT:
            max_b = max(max(self._opt_buckets or DEFAULT_BUCKETS), LANE)
            g = self.geom
            return int(
                (
                    g.num_sliding_layers * max_b * FP8_PACKING * g.s_words_per_tok
                    + g.num_global_layers * max_b * FP8_PACKING * g.g_words_per_tok
                )
                * 2
                + (128 << 20)
            )
        # Weights and KV pools are zero-copy; reserve workspace margin for
        # compiled step intermediates (rope tables, 256K block-table gathers).
        return 128 << 20

    def load(self, mesh: Any) -> None:
        """Collect zero-copy `[K, N]` FP8 weights and pack 1D `smalls`."""
        self.mesh = mesh
        g = self.geom
        lay = g.smalls_layout
        h, i_tp = g.hidden_size, g.inter_tp
        dev = self.view.device

        qkv_s: list[torch.Tensor] = []
        o_s: list[torch.Tensor] = []
        qkv_g: list[torch.Tensor] = []
        o_g: list[torch.Tensor] = []
        gu: list[torch.Tensor] = []
        dn: list[torch.Tensor] = []
        sm_cpu = torch.zeros((g.num_layers, 1, lay.width), dtype=torch.float32)

        for li, layer in enumerate(self.backbone.layers):
            is_g = g.layer_is_global[li]
            sa = layer.self_attn
            mlp = layer.mlp
            if float(sa.scaling) != g.sm_scale:
                raise ValueError(
                    f"layer {li}: expected attn scaling={g.sm_scale}, got {sa.scaling}"
                )
            row = sm_cpu[li, 0]
            row[lay.in_norm : lay.in_norm + h] = (
                layer.input_layernorm.weight.data.detach().cpu().float()
            )
            row[lay.post_attn_norm : lay.post_attn_norm + h] = (
                layer.post_attention_layernorm.weight.data.detach().cpu().float()
            )
            row[lay.pre_ff_norm : lay.pre_ff_norm + h] = (
                layer.pre_feedforward_layernorm.weight.data.detach().cpu().float()
            )
            row[lay.post_ff_norm : lay.post_ff_norm + h] = (
                layer.post_feedforward_layernorm.weight.data.detach().cpu().float()
            )
            ls_val = float(layer.layer_scalar.detach().cpu().float().item())
            row[lay.scalars : lay.scalars + LANE] = ls_val

            if not is_g:
                wq, sq = _check_fp8_kn_weight(
                    sa.qkv_proj, h, g.qkv_s_n, f"layers.{li}.qkv_proj"
                )
                wo, so = _check_fp8_kn_weight(
                    sa.o_proj, g.q_s, h, f"layers.{li}.o_proj"
                )
                qkv_s.append(wq)
                o_s.append(wo)
                row[lay.qkv_s : lay.qkv_s + g.qkv_s_n] = sq.detach().cpu()
                hd = g.head_dim_sliding
            else:
                wq, sq = _check_fp8_kn_weight(
                    sa.qkv_proj, h, g.qkv_g_stored_n, f"layers.{li}.qkv_proj"
                )
                if g.attention_k_eq_v:
                    _verify_k_eq_v(wq, sq, g.q_g, g.kv_g, f"layers.{li}.qkv_proj")
                wo, so = _check_fp8_kn_weight(
                    sa.o_proj, g.q_g, h, f"layers.{li}.o_proj"
                )
                qkv_g.append(wq)
                o_g.append(wo)
                row[lay.qkv_s : lay.qkv_s + g.qkv_g_active_n] = (
                    sq[: g.qkv_g_active_n].detach().cpu()
                )
                hd = g.head_dim_global

            row[lay.o_s : lay.o_s + h] = so.detach().cpu()
            row[lay.q_norm : lay.q_norm + hd] = (
                sa.q_norm.weight.data.detach().cpu().float()
            )
            row[lay.k_norm : lay.k_norm + hd] = (
                sa.k_norm.weight.data.detach().cpu().float()
            )
            if getattr(sa.v_norm, "has_weight", False):
                raise ValueError(f"layer {li}: expected weightless v_norm")

            wgu, sgu = _check_fp8_kn_weight(
                mlp.gate_up_proj, h, 2 * i_tp, f"layers.{li}.gate_up_proj"
            )
            wdn, sdn = _check_fp8_kn_weight(
                mlp.down_proj, i_tp, h, f"layers.{li}.down_proj"
            )
            gu.append(wgu)
            dn.append(wdn)
            row[lay.gu_s : lay.gu_s + 2 * i_tp] = sgu.detach().cpu()
            row[lay.dn_s : lay.dn_s + h] = sdn.detach().cpu()

        self.smalls = sm_cpu.to(dev).contiguous()
        fn_cpu = self.backbone.norm.weight.data.detach().cpu().float().reshape(1, h)
        self.final_norm = fn_cpu.to(dev).contiguous()
        self.w_flat = [*qkv_s, *o_s, *qkv_g, *o_g, *gu, *dn]
        if dev.type == "tpu":
            synchronize_tensors([self.smalls, self.final_norm])
        raw_devs = getattr(mesh, "devices", None)
        dev_list = list(raw_devs.flat) if raw_devs is not None else []
        dev_desc = [
            (
                getattr(d, "id", None),
                list(getattr(d, "coords", ()) or ()),
                getattr(d, "core_on_chip", None),
            )
            for d in dev_list
        ]
        if self._opt_ar_ici_xors is not None:
            self._ar_ici_xors = self._opt_ar_ici_xors
        elif g.tp_size == 8 and len(dev_desc) == 8:
            # Pick the two 1-hop XOR masks on a 2x2 chip mesh (row-major (2, 4)
            # vs Gray-code ring (2, 6) or (4, 6)). Both preserve bit-identity.
            coords = [c for _, c, _ in dev_desc]
            if not all(len(c) >= 2 for c in coords):
                # get_pallas_mesh may return abstract devices; resolve by id
                # against jax.devices() when available.
                try:
                    import jax

                    by_id = {
                        d.id: list(getattr(d, "coords", ()) or ())
                        for d in jax.devices()
                    }
                    coords = [by_id.get(did, []) for did, _, _ in dev_desc]
                except Exception:
                    coords = []
            if len(coords) == 8 and all(len(c) >= 2 for c in coords):
                c0 = coords[0]
                one_hop = [
                    m
                    for m in (2, 4, 6)
                    if sum(abs(a - b) for a, b in zip(c0, coords[m], strict=False)) == 1
                ]
                if len(one_hop) == 2:
                    self._ar_ici_xors = (one_hop[0], one_hop[1])
        logger.info(
            "Gemma4-FP8 megakernel loaded (rank=%d/%d): %d zero-copy FP8 weight "
            "refs, smalls=%s (%.2f MiB), k_eq_v_verified=%s, kv_write_mode=%s, "
            "ar_ici_xors=%s, mesh_devs=%s",
            self.view.tp_rank,
            g.tp_size,
            len(self.w_flat),
            tuple(self.smalls.shape),
            self.smalls.nbytes / (1 << 20),
            g.attention_k_eq_v,
            self._kv_write_mode.value,
            self._ar_ici_xors,
            dev_desc,
        )

    def bind(self, view: RunnerView) -> KVPoolSpec:
        """Bind the deduplicated 4D shared FP8 KV pools and group block tables."""
        self.view = view
        g = self.geom
        if view.unified_kv_layout:
            raise _layout_decline(
                CACHE_LAYOUT_INCOMPATIBLE,
                "Gemma 4 megakernel expects non-unified HMA 4D shared KV pools.",
            )
        from vllm.v1.kv_cache_layout import KVCacheLayout

        resolved = view.vllm_config.cache_config.get_resolved_kv_cache_layout()
        if resolved is KVCacheLayout.LBNHC:
            kv_layout = KVLayout.NHD
        elif resolved is KVCacheLayout.LBHNC:
            kv_layout = KVLayout.HND
        else:
            raise _layout_decline(
                POOL_LAYOUT_MISMATCH,
                f"expected LBNHC (NHD) or LBHNC (HND) KV layout, got {resolved}",
            )
        is_hnd = kv_layout == KVLayout.HND

        pools: list[torch.Tensor] = []
        ptr_to_idx: dict[int, int] = {}
        layer_to_pool: list[int] = []
        k_scales: list[float] = []
        v_scales: list[float] = []
        swa_scales: set[int] = set()
        glb_scales: set[int] = set()
        expected_shape: tuple[int, ...] | None = None

        for li, layer in enumerate(self.backbone.layers):
            attn = layer.self_attn.attn
            raw = _unwrap_kv_cache(attn.kv_cache)
            if not isinstance(raw, torch.Tensor) or raw.dtype != torch.float8_e4m3fn:
                raise _layout_decline(
                    POOL_LAYOUT_MISMATCH,
                    f"layer {li} kv_cache must be float8_e4m3fn tensor, "
                    f"got {type(raw).__name__} {getattr(raw, 'dtype', None)}",
                )
            if raw.ndim != 4 or raw.shape[2] != FP8_PACKING:
                raise _layout_decline(
                    POOL_LAYOUT_MISMATCH,
                    f"layer {li} kv_cache shape {tuple(raw.shape)} is not a 4D "
                    "shared packed pool (num_blocks, page_size, 4, words_per_row)",
                )
            if not raw.is_contiguous() or raw.storage_offset() != 0 or raw._is_view():
                raise _layout_decline(
                    POOL_LAYOUT_MISMATCH,
                    f"layer {li} kv_cache must be a contiguous base buffer "
                    f"(offset={raw.storage_offset()}, is_view={raw._is_view()})",
                )
            if expected_shape is None:
                expected_shape = tuple(int(d) for d in raw.shape)
            elif tuple(int(d) for d in raw.shape) != expected_shape:
                raise _layout_decline(
                    POOL_LAYOUT_MISMATCH,
                    f"layer {li} kv_cache shape {tuple(raw.shape)} != {expected_shape}",
                )
            ptr = int(raw.data_ptr())
            if ptr not in ptr_to_idx:
                ptr_to_idx[ptr] = len(pools)
                pools.append(raw)
            layer_to_pool.append(ptr_to_idx[ptr])

            wpr = expected_shape[1] if is_hnd else expected_shape[3]
            is_g = g.layer_is_global[li]
            wpt = g.words_per_tok(is_g, kv_layout)
            if wpr % wpt != 0:
                raise _layout_decline(
                    POOL_LAYOUT_MISMATCH,
                    f"layer {li}: words_per_tok={wpt} does not divide pool wpr={wpr}",
                )
            pages_per_pool_page = wpr // wpt
            subpage_split = int(getattr(attn.impl, "_subpage_split", 1))
            if pages_per_pool_page % subpage_split != 0:
                raise _layout_decline(
                    POOL_LAYOUT_MISMATCH,
                    f"layer {li}: pages_per_pool_page={pages_per_pool_page} not "
                    f"divisible by subpage_split={subpage_split}",
                )
            ts = pages_per_pool_page // subpage_split
            (glb_scales if is_g else swa_scales).add(ts)
            if not hasattr(attn, "_k_scale_float") or not hasattr(
                attn, "_v_scale_float"
            ):
                raise ValueError(
                    f"layer {li}: attention module missing _k_scale_float/"
                    "_v_scale_float"
                )
            ks = float(attn._k_scale_float)
            vs = float(attn._v_scale_float)
            if ks == 0.0 or vs == 0.0:
                raise ValueError(f"layer {li}: zero KV scale ({ks}, {vs})")
            k_scales.append(ks)
            v_scales.append(vs)

        assert expected_shape is not None
        if len(swa_scales) > 1 or len(glb_scales) > 1:
            raise _layout_decline(
                POOL_LAYOUT_MISMATCH,
                f"inconsistent table_scale: swa={swa_scales}, global={glb_scales}",
            )

        # Map each layer to its KV cache group via the runner's kv_cache_config.
        runner = view._runner
        kv_cfg = runner.kv_cache_config
        name_to_gid: dict[str, int] = {}
        for gid, grp in enumerate(kv_cfg.kv_cache_groups):
            for lname in grp.layer_names:
                name_to_gid[lname] = gid
        gid_to_local: dict[int, int] = {}
        group_rep_layers: list[str] = []
        group_widths: list[int] = []
        layer_to_group: list[int] = []
        for li, layer in enumerate(self.backbone.layers):
            lname = layer.self_attn.attn.layer_name
            if lname not in name_to_gid:
                raise _layout_decline(
                    CACHE_LAYOUT_INCOMPATIBLE,
                    f"layer {lname!r} missing from kv_cache_config.kv_cache_groups",
                )
            gid = name_to_gid[lname]
            if gid not in gid_to_local:
                gid_to_local[gid] = len(group_rep_layers)
                group_rep_layers.append(lname)
                bt_obj = runner.input_batch.block_table[gid]
                group_widths.append(int(bt_obj.max_num_blocks_per_req))
            layer_to_group.append(gid_to_local[gid])

        if is_hnd:
            num_blocks, wpr, _, page_size = expected_shape
        else:
            num_blocks, page_size, _, wpr = expected_shape
        max_pages = max(group_widths)
        has_kv_sc = any(s != 1.0 for s in (*k_scales, *v_scales))
        spec = KVPoolSpec(
            num_pools=len(pools),
            num_blocks=num_blocks,
            page_size=page_size,
            words_per_row=wpr,
            num_groups=len(group_rep_layers),
            max_pages_per_seq=max_pages,
            layer_to_pool=tuple(layer_to_pool),
            layer_to_group=tuple(layer_to_group),
            swa_table_scale=next(iter(swa_scales), 1),
            global_table_scale=next(iter(glb_scales), 1),
            has_kv_scales=has_kv_sc,
            layout=kv_layout,
        )
        try:
            spec.validate(g)
        except ValueError as exc:
            raise _layout_decline(POOL_LAYOUT_MISMATCH, str(exc)) from exc

        self.pools = pools
        self._pool_ptrs = [int(p.data_ptr()) for p in pools]
        self.pool_spec = spec
        self._group_rep_layers = group_rep_layers
        self._group_widths = group_widths
        self._k_scales = tuple(k_scales)
        self._v_scales = tuple(v_scales)
        logger.info(
            "Gemma4-FP8 megakernel bound (rank=%d): layout=%s %d pools %s "
            "(%.2f GiB), %d groups widths=%s, table_scale=(swa=%d, global=%d), "
            "has_kv_scales=%s",
            view.tp_rank,
            spec.layout.value,
            spec.num_pools,
            spec.pool_shape,
            spec.num_pools * math.prod(spec.pool_shape) / (1 << 30),
            spec.num_groups,
            group_widths,
            spec.swa_table_scale,
            spec.global_table_scale,
            has_kv_sc,
        )
        return spec

    def buckets(self, token_paddings: tuple[int, ...]) -> Sequence[Bucket]:
        assert self.pool_spec is not None
        max_seqs = int(self.view.vllm_config.scheduler_config.max_num_seqs)
        if self._opt_buckets is not None:
            raw = self._opt_buckets
        else:
            # Include any 32-aligned runner token_paddings (e.g. from
            # TPU_TOKEN_BUCKET_EXTRA=96,192,224) so decide() matches out_rows.
            extra = (
                p
                for p in token_paddings
                if 32 <= p <= DEFAULT_BUCKETS[-1] and p % 32 == 0
            )
            raw = tuple(sorted(set(DEFAULT_BUCKETS).union(extra)))
        spec_cfg = getattr(self.view.vllm_config, "speculative_config", None)
        n_spec = (
            int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
            if spec_cfg is not None
            else 0
        )
        t_vals = [1]
        if 0 < n_spec < MAX_TOKENS_PER_REQ:
            t_vals.append(n_spec + 1)
        ps = self.pool_spec
        chosen: list[Bucket] = []
        for t_val in t_vals:
            max_toks = max_seqs * t_val
            chosen_t: list[Bucket] = []
            for b in raw:
                if b < t_val:
                    continue
                if b > max_toks and chosen_t and max_toks <= chosen_t[-1].B:
                    continue
                # Ensure SMEM budget holds compact SWA/tail tables, global table
                # (inline or HBM-streamed window), and SWA/global-ring worklists.
                t_probe = self._make_tiles(b, ps, tokens_per_req=t_val)
                smem_bytes = estimate_smem_bytes(self.geom, ps, b, t_probe)
                if smem_bytes > _SMEM_HARD_CAP_BYTES:
                    logger.warning(
                        "Gemma4-FP8 megakernel skipping bucket T=%d B=%d: SMEM "
                        "metadata %d B exceeds cap %d B (max_pages=%d)",
                        t_val,
                        b,
                        smem_bytes,
                        _SMEM_HARD_CAP_BYTES,
                        ps.max_pages_per_seq,
                    )
                    continue
                vmem_bytes = estimate_vmem_bytes(self.geom, ps, b, t_probe)
                vmem_cap = (t_probe.vmem_mib - 2) * 1024 * 1024
                if vmem_bytes > vmem_cap:
                    logger.warning(
                        "Gemma4-FP8 megakernel skipping bucket T=%d B=%d: estimated "
                        "VMEM %.2f MiB exceeds cap %.2f MiB (tp=%d, ar=%s)",
                        t_val,
                        b,
                        vmem_bytes / (1 << 20),
                        vmem_cap / (1 << 20),
                        self.geom.tp_size,
                        t_probe.ar_mode.value,
                    )
                    continue
                out_rows = next((p for p in token_paddings if p >= b), None)
                if out_rows is None and token_paddings:
                    continue
                chosen_t.append(Bucket(T=t_val, B=b, out_rows=out_rows or b))
            chosen.extend(chosen_t)
        self._bucket_list = chosen
        self._bucket_by_b = {bk.B: bk for bk in chosen if bk.T == 1}
        self._supported_t = {bk.T for bk in chosen} or {1}
        logger.info(
            "Gemma4-FP8 megakernel buckets: %s (token_paddings=%s)",
            [(bk.T, bk.B, bk.out_rows) for bk in chosen],
            token_paddings,
        )
        return chosen

    def _make_tiles(self, b_sz: int, ps: KVPoolSpec, *, tokens_per_req: int = 1) -> Any:
        import dataclasses

        tc = default_tile_config(
            self.geom,
            b_sz,
            act_mode=self._act_mode,
            act_quant_bf16=self._act_quant_bf16,
            kv_write_mode=self._kv_write_mode,
            mask_invalid_kv=self._mask_invalid_kv,
            page_size=ps.page_size,
            kv_layout=ps.layout,
            ar_mode=self._ar_mode,
            ar_ici_xors=self._ar_ici_xors,
            fast_glb_attn=self._fast_glb_attn,
            split_kv_g=self._split_kv_g,
            attn_btile_g=self._attn_btile_g,
            kv_nbuf_g=self._kv_nbuf_g,
            tokens_per_req=tokens_per_req,
            scopes=self._scopes,
        )
        if self._attn_btile_s is not None:
            tc = dataclasses.replace(tc, attn_btile_s=self._attn_btile_s)
        if self._coalesce_sp2_dma is not None:
            tc = dataclasses.replace(tc, coalesce_sp2_dma=self._coalesce_sp2_dma)
        return tc

    def build(self, bucket: Bucket) -> StepFn:
        assert self.pool_spec is not None and self.mesh is not None
        assert self.smalls is not None and self.final_norm is not None
        q_len = bucket.T
        b_sz = bucket.B
        max_r = max_reqs_for_bucket(b_sz, q_len)
        out_rows = bucket.out_rows if bucket.out_rows is not None else b_sz
        ps = self.pool_spec
        tiles = self._make_tiles(b_sz, ps, tokens_per_req=q_len)
        if tiles.skip:
            raise ValueError(
                f"Gemma4-FP8 megakernel refuses non-empty skip={tiles.skip}"
            )
        jax_fn, in_specs, out_specs, donate, info = make_flat_step(
            self.mesh,
            self.geom,
            ps,
            b_sz,
            tiles,
            k_scales=self._k_scales,
            v_scales=self._v_scales,
        )
        logger.info(
            "Gemma4-FP8 megakernel build T=%d B=%d (max_r=%d, out_rows=%d): "
            "act=%s layout=%s vmem_est=%.2f MiB smem_est=%.1f KiB bank=%.2f MiB "
            "kv_nbuf=%d/%s bt_g=%d w_nbuf=%d kv_mode=%s ar=%s fast_g=%s "
            "split_kv_g=%s stream_bt_g=%s",
            q_len,
            b_sz,
            max_r,
            out_rows,
            tiles.act_mode.value,
            ps.layout.value,
            info["vmem_est_bytes"] / (1 << 20),
            info["smem_est_bytes"] / 1024.0,
            info["bank_bytes"] / (1 << 20),
            tiles.kv_nbuf,
            tiles.kv_nbuf_g,
            tiles.attn_btile_g,
            tiles.w_nbuf,
            info["kv_mode"],
            tiles.ar_mode.value,
            tiles.fast_glb_attn,
            tiles.split_kv_g,
            info["stream_bt_g"],
        )
        op_name = (
            f"gemma4_mk::decode_b{b_sz}"
            if q_len == 1
            else f"gemma4_mk::decode_t{q_len}_b{b_sz}"
        )
        step_op = build_jax_step_op(
            jax_fn,
            mesh=self.mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            donate=donate,
            name=op_name,
            interpret_on_cpu=False,
        )
        embed_tokens = self.backbone.embed_tokens
        normalizer = self.backbone.normalizer
        smalls = self.smalls
        final_norm = self.final_norm
        w_flat = tuple(self.w_flat)
        pools = tuple(self.pools)
        max_pages = ps.max_pages_per_seq
        n_groups = ps.num_groups

        def step(
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            seq_lens: torch.Tensor,
            req_dist: torch.Tensor,
            *bt_flats: torch.Tensor,
        ) -> torch.Tensor:
            ids_b = input_ids[:b_sz]
            hidden = embed_tokens(ids_b) * normalizer
            pos_b = positions[:b_sz].to(torch.int32)
            req_pad = seq_lens.shape[0]
            if req_pad >= max_r:
                sl_b = seq_lens[:max_r].to(torch.int32)
            else:
                sl_b = F.pad(seq_lens.to(torch.int32), (0, max_r - req_pad))
            # For T>1 MTP verify, req_dist[0] is 0 when reorder_batch_threshold=1;
            # req_dist[2] always holds total active num_reqs in the uniform batch.
            n_reqs_t = (req_dist[:1] if q_len == 1 else req_dist[2:3]).to(torch.int32)
            bt_rows = []
            for gi in range(n_groups):
                bf = bt_flats[gi]
                wg = bf.shape[0] // req_pad
                t2 = bf.view(req_pad, wg)
                if req_pad >= max_r:
                    t2 = t2[:max_r, :]
                else:
                    t2 = F.pad(t2, (0, 0, 0, max_r - req_pad))
                if wg < max_pages:
                    t2 = F.pad(t2, (0, max_pages - wg))
                elif wg > max_pages:
                    raise ValueError(
                        f"group {gi} block_table width {wg} exceeds "
                        f"max_pages_per_seq={max_pages}"
                    )
                bt_rows.append(t2)
            bt = torch.stack(bt_rows, dim=0)
            outs = step_op(
                hidden,
                pos_b,
                sl_b,
                n_reqs_t,
                bt,
                smalls,
                final_norm,
                *w_flat,
                *pools,
            )
            hid_out = outs[0]
            if out_rows > b_sz:
                hid_out = F.pad(hid_out, (0, 0, 0, out_rows - b_sz))
            return hid_out

        return step

    def warmup_inputs(self, bucket: Bucket, shape: RunnerShape) -> WarmupCase | None:
        dev = self.view.device
        # Use num_reqs=0 during warmup so no KV pool block is mutated!
        input_ids = torch.zeros((shape.tok_pad,), dtype=torch.int32, device=dev)
        # Always warm up positions as int32 (matching positions_cpu and async
        # spec-decode compiled_subtract_rejected_packed); forward() normalizes.
        positions = torch.zeros((shape.tok_pad,), dtype=torch.int32, device=dev)
        seq_lens = torch.zeros((shape.req_pad,), dtype=torch.int32, device=dev)
        req_dist = torch.zeros((3,), dtype=torch.int32, device=dev)
        bts = tuple(
            torch.zeros((shape.req_pad * wg,), dtype=torch.int32, device=dev)
            for wg in self._group_widths
        )
        # Match runner's actual input_ids dtype when available.
        runner = self.view._runner
        for attr in ("input_ids_cpu", "input_ids"):
            r_ids = getattr(runner, attr, None)
            if isinstance(r_ids, torch.Tensor):
                input_ids = input_ids.to(r_ids.dtype)
                break

        def _check(out: Any) -> None:
            del out
            cur_ptrs = [int(p.data_ptr()) for p in self.pools]
            if cur_ptrs != self._pool_ptrs:
                raise RuntimeError(
                    f"Gemma4-FP8 megakernel warmup B={bucket.B} changed KV pool "
                    f"data_ptr()! before={self._pool_ptrs} after={cur_ptrs}"
                )

        return WarmupCase((input_ids, positions, seq_lens, req_dist, *bts), _check)

    def check_compiled_ir(self, debug: Any, bucket: Bucket) -> None:
        """Verify `torch_tpu` StableHLO keeps the custom call and donates all pools."""
        assert self.pool_spec is not None
        fwd_texts = getattr(debug, "stablehlo_forward_text", None) or ()
        ir_text = "\n".join(str(t) for t in fwd_texts if t)
        if not ir_text.strip():
            raise RuntimeError(
                f"Gemma4-FP8 megakernel B={bucket.B}: empty "
                "stablehlo_forward_text in debug_callback; cannot verify KV "
                "pool buffer donation"
            )
        ps = self.pool_spec
        has_cc = (
            "stablehlo.custom_call" in ir_text
            or "mhlo.custom_call" in ir_text
            or "custom-call(" in ir_text
        )
        if not has_cc:
            raise RuntimeError(
                f"Gemma4-FP8 megakernel B={bucket.B}: missing custom_call in IR"
            )
        d1, d2, d3 = ps.pool_shape[1], ps.pool_shape[2], ps.pool_shape[3]
        pool_ty_local = f"{ps.num_blocks}x{d1}x{d2}x{d3}xf8E4M3FN"
        pool_ty_global = f"{ps.num_blocks * self.geom.tp_size}x{d1}x{d2}x{d3}xf8E4M3FN"
        main_m = re.search(
            r"func\.func\b[^{]*@main\s*\((.*?)\)\s*->", ir_text, re.DOTALL
        )
        n_donated = 0
        n_pool_args = 0
        matched_ty = pool_ty_local
        if main_m is not None:
            for cand_ty in (pool_ty_local, pool_ty_global):
                pat = re.compile(
                    rf"%arg\d+\s*:\s*tensor<{cand_ty}>(?:\s*(\{{[^}}]*\}}))?"
                )
                hits = list(pat.finditer(main_m.group(1)))
                if hits:
                    matched_ty = cand_ty
                    for m in hits:
                        n_pool_args += 1
                        attr = m.group(1) or ""
                        if "jax.buffer_donor = true" in attr or re.search(
                            r"tf\.aliasing_output\s*=\s*\d+", attr
                        ):
                            n_donated += 1
                    break
        logger.info(
            "Gemma4-FP8 megakernel IR check T=%d B=%d (rank=%d): has_custom_call=%s "
            "pool_args=%d donated=%d/%d (type=%s)",
            bucket.T,
            bucket.B,
            self.view.tp_rank,
            has_cc,
            n_pool_args,
            n_donated,
            ps.num_pools,
            matched_ty,
        )
        if main_m is not None and n_pool_args == 0:
            logger.warning(
                "Gemma4-FP8 megakernel IR check B=%d: 0 pool args matched; "
                "@main tail=%s",
                bucket.B,
                main_m.group(1)[-400:],
            )
        if main_m is None or n_pool_args < ps.num_pools or n_donated < ps.num_pools:
            raise RuntimeError(
                f"Gemma4-FP8 megakernel B={bucket.B} "
                f"(kv_write_mode={self._kv_write_mode.value}): requires "
                f"{ps.num_pools} donated KV pool args on @main, found "
                f"pool_args={n_pool_args} donated={n_donated} (type={matched_ty})"
            )

    def on_warmup_done(self) -> None:
        self.forwards = 0
        self._logged_mt_first = False
        self.bucket_counts.clear()
        cur_ptrs = [int(p.data_ptr()) for p in self.pools]
        logger.info(
            "Gemma4-FP8 megakernel ready (rank=%d): buckets=%s, pool_ptrs_preserved=%s",
            self.view.tp_rank,
            [(bk.T, bk.B) for bk in self._bucket_list],
            cur_ptrs == self._pool_ptrs,
        )

    def _inspect_uniform_mt(self, md0: Any, fallback_nr: int) -> Any:
        """Check host `query_start_loc` directly for uniform `T > 1` verify steps.

        `stats.inspect_batch_shape` treats `T != 1` as `stock_prefill` whenever
        `has_slot_read_offsets=False` (non-Mamba models like Gemma 4).
        """
        runner = getattr(self.view, "_runner", None)
        nr: int | None = None
        qsl: Any = None
        if runner is not None:
            bctx = getattr(runner, "_attn_metadata_builder_ctx", None)
            if bctx is not None and getattr(bctx, "num_reqs", None) is not None:
                nr = int(bctx.num_reqs)
            qsl = getattr(runner, "query_start_loc_np", None)
            if qsl is None:
                qsl = getattr(runner, "query_start_loc_cpu", None)
        if qsl is None:
            qsl = getattr(md0, "query_start_loc_cpu", None)
            if qsl is None:
                qd = getattr(md0, "query_start_loc", None)
                if isinstance(qd, torch.Tensor) and qd.device.type == "cpu":
                    qsl = qd
        if nr is None and fallback_nr > 0:
            nr = fallback_nr
        if qsl is None or nr is None:
            return None
        return check_query_start_loc_uniform(qsl, nr)

    def decide(self, ctx: Any, fwd: ForwardView) -> StepDecision | None:
        md = fwd.attn_metadata
        if not md or not self._group_rep_layers:
            return None
        md0 = md.get(self._group_rep_layers[0])
        if md0 is None:
            return None
        bs = fwd.batch_shape(md0)
        if (
            not bs.eligible
            and bs.reason == "stock_prefill"
            and len(self._supported_t) > 1
        ):
            bs_mt = self._inspect_uniform_mt(md0, bs.num_reqs)
            if bs_mt is not None:
                bs = bs_mt
        if not bs.eligible:
            return StepDecision(False, bs.reason, bs.num_reqs, bs.tokens_per_req)
        t_val = bs.tokens_per_req
        if t_val not in self._supported_t:
            return StepDecision(False, "stock_prefill", bs.num_reqs, t_val)
        n_tok = bs.num_reqs * t_val
        tok_pad = int(ctx.input_ids.shape[0])
        # Pick the smallest compiled bucket holding `num_reqs * T` whose
        # `out_rows` matches the runner's padded token count.
        for bk in self._bucket_list:
            if t_val == bk.T and n_tok <= bk.B and bk.out_rows == tok_pad:
                return StepDecision(
                    True, f"mk_t{t_val}_b{bk.B}", bs.num_reqs, t_val, bk.B
                )
        reason = (
            f"stock_no_bucket_n{bs.num_reqs}_p{tok_pad}"
            if t_val == 1
            else f"stock_no_bucket_t{t_val}_n{bs.num_reqs}_p{tok_pad}"
        )
        return StepDecision(False, reason, bs.num_reqs, t_val)

    def forward(
        self, decision: StepDecision | None, ctx: Any, fwd: ForwardView
    ) -> torch.Tensor:
        if decision is None:
            decision = self.decide(ctx, fwd)
            assert decision is not None and decision.eligible
        md = fwd.attn_metadata
        assert md is not None
        md0 = md[self._group_rep_layers[0]]
        bts = tuple(md[name].block_tables for name in self._group_rep_layers)
        t_key = decision.tokens_per_seq
        b_key = decision.bucket_t
        step_fn = fwd.steps[(t_key, b_key)]
        self.forwards += 1
        key = (t_key, b_key)
        self.bucket_counts[key] = self.bucket_counts.get(key, 0) + 1
        pos = ctx.positions
        if pos.dtype != torch.int32:
            pos = pos.to(torch.int32)
        out = step_fn(
            ctx.input_ids,
            pos,
            md0.seq_lens,
            md0.request_distribution,
            *bts,
        )
        log_mt = t_key > 1 and not self._logged_mt_first
        if self.forwards == 1 or log_mt or (self.forwards % 500 == 0):
            cur_ptrs = [int(p.data_ptr()) for p in self.pools]
            if cur_ptrs != self._pool_ptrs:
                raise RuntimeError(
                    f"Gemma4-FP8 megakernel step {self.forwards} changed KV "
                    f"pool data_ptr()! before={self._pool_ptrs} after={cur_ptrs}"
                )
            if self.forwards == 1 or log_mt:
                if t_key > 1:
                    self._logged_mt_first = True
                logger.info(
                    "Gemma4-FP8 megakernel first live step (rank=%d, T=%d, B=%d, "
                    "num_reqs=%d): pool_ptrs_preserved=True",
                    self.view.tp_rank,
                    t_key,
                    b_key,
                    decision.num_reqs,
                )
        return out


def create(
    view: RunnerView, options: Mapping[str, Any]
) -> Gemma4MegakernelProgram | Decline:
    """Plugin factory referenced by `SPEC.create`."""
    checked = _check_model_eligible(view)
    if isinstance(checked, Decline):
        return checked
    geom, backbone = checked
    return Gemma4MegakernelProgram(view, geom, backbone, options)
