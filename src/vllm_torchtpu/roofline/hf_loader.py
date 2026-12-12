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
"""HuggingFace config.json resolution and quantization dtype extraction."""

from __future__ import annotations

import contextlib
import http.client
import importlib
import json
import math
import re
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Literal

from .chips import CHIPS, ChipSpec
from .constants import (
    BASE_DTYPE_BYTES,
    BENIGN_HF_METADATA_KEYS,
    BF16_BYTES,
    DEFAULT_HTTP_PORT,
    DEFAULT_HTTPS_PORT,
    DEFAULT_SSM_STATE_BYTES,
    EIGHT_BITS,
    FOUR_BITS,
    FP4_BYTES,
    FP8_BLOCK_SCALE_BYTES,
    FP8_BYTES,
    FP8_UE8M0_32X32_BYTES,
    FP32_BYTES,
    HTTP_OK,
    HTTP_TIMEOUT_S,
    INT4_PER_TOKEN_HEAD_KV_DTYPE,
    INT8_BYTES,
    LAYER_TYPE_MAP,
    MULTIMODAL_KEYS,
    MXFP4_BYTES,
    MXFP8_BYTES,
    NVFP4_BYTES,
    SIXTEEN_BITS,
    SUPPORTED_MODEL_TYPES,
    WEIGHT_BLOCK_DIM_LEN,
    WEIGHT_ONLY_QUANT_METHODS,
)
from .geometry import (
    KeyTracker,
    LayerCounts,
    ModelGeometry,
    ModelIdentity,
    UnsupportedArchitectureError,
    _draft_kv_lookup_scopes,
    _first_non_none,
    _from_hf_config_dry_run,
    _resolve_architectures,
    _validate_structural_support,
    config_has_routed_experts,
    count_layer_types,
    from_hf_config,
    resolve_draft_kv_dtype,
    resolve_model_identity,
)
from .memory import ParamBreakdown, param_counts
from .modules import Dtypes, HfConfigDiff

_MIN_PRINTABLE_ASCII = 32
_DEL_ASCII = 127
_HUB_REPO_SEGMENTS = 2
_EXPERT_TARGET_TOKENS = ("moe", "expert")
_DENSE_TARGET_TOKENS = ("linear", "attn", "q_proj", "k_proj", "v_proj", "o_proj")
_STRUCTURAL_QUANT_KEYS = (
    "quant_method",
    "format",
    "quant_algo",
    "algo",
    "scheme",
    "activation_scheme",
    "dense_dtype",
    "expert_dtype",
)
_KNOWN_QUANT_CFG_KEYS: frozenset[str] = frozenset(
    {
        "quant_method",
        "format",
        "fmt",
        "scale_fmt",
        "quant_algo",
        "algo",
        "scheme",
        "activation_scheme",
        "dense_dtype",
        "expert_dtype",
        "moe_quant_algo",
        "moe_quant_format",
        "bits",
        "group_size",
        "scale_bytes",
        "scale_dtype",
        "weight_block_size",
        "config_groups",
        "ignore",
        "ignored_layers",
        "modules_to_convert",
        "modules_to_not_convert",
        "kv_cache_scheme",
        "kv_cache_dtype",
        "kv_cache_quant_algo",
        "quantization",
        "weight_only",
        "quantize_attn",
        "quantize_aux",
        "quantize_conv",
        "quantize_lm_head",
        "quantize_router",
        "producer",
        "act_per_tensor",
        "weight_per_tensor",
        "desc_act",
        "sym",
        "damp_percent",
        "true_sequential",
        "static_groups",
        "checkpoint_format",
        "version",
        "quantization_version",
    }
)
_KNOWN_CONFIG_GROUP_KEYS: frozenset[str] = frozenset(
    {
        "targets",
        "format",
        "quant_algo",
        "weights",
        "input_activations",
        "output_activations",
    }
)
_GROUP_WEIGHT_QUANT_KEYS: tuple[str, ...] = ("format", "quant_algo", "weights")
_KNOWN_GROUP_SCHEME_KEYS: frozenset[str] = frozenset(
    {
        "num_bits",
        "type",
        "group_size",
        "dynamic",
        "strategy",
        "scale_bytes",
        "scale_dtype",
        "format",
        "quant_algo",
        "symmetric",
        "actorder",
        "observer",
        "block_structure",
    }
)
_GROUP_SCHEME_SUBKEYS: tuple[str, ...] = (
    "weights",
    "input_activations",
    "output_activations",
)
_KNOWN_MTP_KEYS: frozenset[str] = frozenset(
    {
        "num_hidden_layers",
        "mtp_num_hidden_layers",
        "num_nextn_predict_layers",
        "intermediate_size",
        "use_dedicated_embeddings",
        "hybrid",
        "layer_types",
        "mtp_use_hidden_state_from_layer",
        "rope_theta",
    }
)
_KNOWN_SPARSE_ATTN_KEYS: frozenset[str] = frozenset(
    {
        "index_n_heads",
        "index_head_dim",
        "index_topk",
        "dsa_layers",
        "indexer_layers",
        "indexer_types",
        "index_topk_freq",
        "index_topk_pattern",
        "index_skip_topk_offset",
        "use_sparse_attention",
        "sparse_attention_freq",
        "sparse_block_size",
        "sparse_topk_blocks",
        "sparse_num_index_heads",
        "sparse_index_dim",
        "sparse_disable_index_value",
        "sparse_score_type",
        "sparse_init_block",
        "sparse_local_block",
    }
)
_KNOWN_DSPARK_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "markov_rank",
        "markov_head_type",
        "mask_token_id",
        "hybrid_context_fusion",
        "aux_gemm_precision",
        "use_dense_ffn",
        "ffn_hidden_size",
        "n_routed_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "shared_intermediate_size",
        "n_shared_experts",
        "num_shared_experts",
        "draft_kv_dtype",
        "skip_draft_kv_on_offload",
        "single_row_lm_head_verify",
    }
)
_KNOWN_DFLASH_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "num_hidden_layers",
        "num_target_layers",
        "context_source",
        "block_size",
        "mask_token_id",
        "target_layer_ids",
        "layer_types",
        "sliding_window",
        "draft_kv_dtype",
    }
)
_AUDIT_SUPPORTED_QUANT_METHODS: frozenset[str] = (
    frozenset(
        {
            "fp8",
            "fp8_block",
            "mxfp8",
            "mxfp4",
            "nvfp4",
            "compressed-tensors",
            "modelopt",
            "modelopt_fp8",
            "modelopt_nvfp4",
            "fbgemm_fp8",
            "w8a8",
            "w8a16",
        }
    )
    | WEIGHT_ONLY_QUANT_METHODS
)
_HIGH_PREC_ALGO_BYTES: dict[str, tuple[float, str]] = {
    "bf16": (BF16_BYTES, "bfloat16"),
    "bfloat16": (BF16_BYTES, "bfloat16"),
    "fp16": (BF16_BYTES, "float16"),
    "float16": (BF16_BYTES, "float16"),
    "fp32": (FP32_BYTES, "float32"),
    "float32": (FP32_BYTES, "float32"),
}
_AUDIT_SUPPORTED_MOE_QUANT_ALGOS: frozenset[str] = frozenset(
    {
        "fp8",
        "fp8_e4m3",
        "fp8_e4m3fn",
        "fp8_e5m2",
        "float8",
        "float8_e4m3fn",
        "float8_e5m2",
        "fp8_per_block",
        "fp8_block_wise",
        "fp8_dynamic_per_token",
        "mxfp8",
        "nvfp4",
        "mxfp4",
        *_HIGH_PREC_ALGO_BYTES,
    }
)
_AUDIT_SUPPORTED_QUANT_ALGOS: frozenset[str] = (
    _AUDIT_SUPPORTED_QUANT_METHODS
    | frozenset(
        {
            "fp8_e4m3",
            "fp8_e4m3fn",
            "fp8_e5m2",
            "float8",
            "float8_e4m3fn",
            "float8_e5m2",
            "fp8_per_block",
            "fp8_block_wise",
            "fp8_dynamic_per_token",
            "int8",
        }
    )
)
_AUDIT_SUPPORTED_QUANT_FORMATS: frozenset[str] = (
    _AUDIT_SUPPORTED_QUANT_ALGOS
    | frozenset(
        {
            "float-quantized",
            "fp8-quantized",
            "pack-quantized",
            "nvfp4-pack-quantized",
            "mxfp4-pack-quantized",
            "int-quantized",
        }
    )
)
_SUPPORTED_QUANT_FMTS: frozenset[str] = _AUDIT_SUPPORTED_QUANT_FORMATS | frozenset(
    {"e4m3", "e5m2"}
)
_SUPPORTED_SCALE_FMTS: frozenset[str] = frozenset({"ue8m0"})
_COMPOUND_QUANT_TOKENS: frozenset[str] = frozenset({"fp8", "float8", "nvfp4", "mxfp4"})
_REJECTED_COMPOUND_PARTS: frozenset[str] = frozenset(
    {"mixed", "unknown", "unsupported", "exotic", "invalid", "bogus"}
)
_WEIGHT_QUANT_INDICATOR_KEYS: tuple[str, ...] = (
    "quant_method",
    "quant_algo",
    "algo",
    "format",
    "fmt",
    "scheme",
    "bits",
    "config_groups",
    "dense_dtype",
    "expert_dtype",
)
_QUANT_SCHEME_INDICATOR_KEYS: tuple[str, ...] = (
    *_WEIGHT_QUANT_INDICATOR_KEYS,
    "kv_cache_scheme",
    "kv_cache_dtype",
    "kv_cache_quant_algo",
)


def _as_mapping(value: object) -> Mapping[str, object]:
    """Return value as a mapping when compatible with HF config JSON, else empty."""
    return value if isinstance(value, Mapping) else {}


def _load_hf_hub_module(module_name: str) -> ModuleType | None:
    """Import a huggingface_hub submodule when available, else return None."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _hf_hub_cache_roots() -> list[Path]:
    """Return HuggingFace Hub cache directories from huggingface_hub or default."""
    roots: list[Path] = []
    hf_constants = _load_hf_hub_module("huggingface_hub.constants")
    hub_cache = (
        str(getattr(hf_constants, "HF_HUB_CACHE", "") or "")
        if hf_constants is not None
        else ""
    )
    if hub_cache:
        roots.append(Path(hub_cache))
    hf_home_raw = (
        str(getattr(hf_constants, "HF_HOME", "") or "")
        if hf_constants is not None
        else ""
    )
    hf_home = (
        Path(hf_home_raw) if hf_home_raw else (Path.home() / ".cache" / "huggingface")
    )
    for candidate in (hf_home / "hub", hf_home):
        if candidate not in roots:
            roots.append(candidate)
    return roots


def _is_hf_hub_offline() -> bool:
    """Return whether HuggingFace Hub offline mode is enabled."""
    hf_constants = _load_hf_hub_module("huggingface_hub.constants")
    if hf_constants is None:
        return False
    return bool(getattr(hf_constants, "HF_HUB_OFFLINE", False))


def _get_hf_hub_token() -> str:
    """Return the active HuggingFace Hub token if huggingface_hub provides one."""
    hf_utils = _load_hf_hub_module("huggingface_hub.utils")
    if hf_utils is None:
        return ""
    get_token = getattr(hf_utils, "get_token", None)
    if callable(get_token):
        return str(get_token() or "")
    return ""


def _read_cached_hub_repo(repo_dir: Path) -> dict[str, object] | None:
    """Read cached config.json from one HuggingFace Hub repo cache directory."""
    snap_dir = repo_dir / "snapshots"
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text().strip()
        ref_cfg = snap_dir / rev / "config.json"
        if ref_cfg.is_file():
            return dict(json.loads(ref_cfg.read_text()))
    if snap_dir.is_dir():
        snaps = list(snap_dir.glob("*/config.json"))
        if snaps:
            latest = max(snaps, key=lambda item: item.stat().st_mtime)
            return dict(json.loads(latest.read_text()))
    return None


def _resolve_local_or_hub_url(raw_str: str) -> tuple[dict[str, object] | None, str]:
    """Resolve local JSON or cached Hub snapshot, else return remote config.json URL."""
    config_path = Path(raw_str)
    if config_path.is_file():
        return dict(json.loads(config_path.read_text())), ""
    if config_path.is_dir() and (config_path / "config.json").is_file():
        return dict(json.loads((config_path / "config.json").read_text())), ""

    if raw_str.startswith(("http://", "https://")):
        return None, raw_str

    if (
        config_path.is_absolute()
        or raw_str.endswith(".json")
        or raw_str.startswith((".", "/", "~"))
        or "://" in raw_str
        or any(
            char.isspace()
            or ord(char) < _MIN_PRINTABLE_ASCII
            or ord(char) == _DEL_ASCII
            for char in raw_str
        )
    ):
        msg = f"Could not resolve HF config path: {raw_str}"
        raise FileNotFoundError(msg)

    segments = raw_str.strip("/").split("/")
    if len(segments) == _HUB_REPO_SEGMENTS and segments[0] and segments[1]:
        org_repo = f"{segments[0]}--{segments[1]}"
        for root in _hf_hub_cache_roots():
            cached = _read_cached_hub_repo(root / f"models--{org_repo}")
            if cached is not None:
                return cached, ""
        return (
            None,
            f"https://huggingface.co/{segments[0]}/{segments[1]}/resolve/main/config.json",
        )

    msg = f"Could not resolve HF config path: {raw_str}"
    raise FileNotFoundError(msg)


def _fetch_remote_hf_config(url: str, token: str) -> dict[str, object]:
    """Fetch remote HF config via http.client to avoid urllib scheme auditing flags."""
    parsed_url = urllib.parse.urlparse(url)
    if parsed_url.scheme not in ("https", "http") or not parsed_url.hostname:
        msg = f"Unsupported URL scheme for HF config: {url!r}"
        raise ValueError(msg)

    headers = {"Accept": "application/json"}
    if (
        token
        and parsed_url.scheme == "https"
        and parsed_url.hostname == "huggingface.co"
    ):
        headers["Authorization"] = f"Bearer {token}"

    is_https = parsed_url.scheme == "https"
    port = parsed_url.port or (DEFAULT_HTTPS_PORT if is_https else DEFAULT_HTTP_PORT)
    conn_cls = http.client.HTTPSConnection if is_https else http.client.HTTPConnection
    path = parsed_url.path or "/"
    if parsed_url.query:
        path = f"{path}?{parsed_url.query}"
    try:
        with contextlib.closing(
            conn_cls(parsed_url.hostname, port=port, timeout=HTTP_TIMEOUT_S)
        ) as conn:
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            if resp.status != HTTP_OK:
                msg = f"HTTP {resp.status} fetching HF config from {url}"
                raise FileNotFoundError(msg)
            data = resp.read()
    except (TimeoutError, OSError) as exc:
        msg = f"Network timeout or error fetching HF config from {url}: {exc}"
        raise RuntimeError(msg) from exc
    return dict(json.loads(data.decode("utf-8")))


def load_hf_config(
    model_or_path: str | Path | Mapping[str, object],
    *,
    offline: bool = False,
) -> dict[str, object]:
    """Load HF config.json from mapping, local path, HF cache, or Hub URL."""
    if isinstance(model_or_path, Mapping):
        return dict(model_or_path)
    raw_str = str(model_or_path)
    cached_cfg, remote_url = _resolve_local_or_hub_url(raw_str)
    if cached_cfg is not None:
        return cached_cfg

    if offline or _is_hf_hub_offline():
        msg = f"Offline mode is enabled and {raw_str!r} was not found in local cache"
        raise FileNotFoundError(msg)

    return _fetch_remote_hf_config(remote_url, _get_hf_hub_token())


def load_draft_hf_config(
    draft_config_path: str | Path | Mapping[str, object] | None,
    *,
    offline: bool = False,
) -> dict[str, object] | None:
    """Load an optional companion draft model config.json when provided."""
    if draft_config_path is None:
        return None
    return load_hf_config(draft_config_path, offline=offline)


def apply_hf_overrides(
    config: Mapping[str, object],
    overrides: Mapping[str, object],
) -> dict[str, object]:
    """Recursively merge --hf-overrides keys into a copied HF config dict."""
    merged: dict[str, object] = dict(config)
    for key, val in overrides.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(val, Mapping):
            merged[key] = apply_hf_overrides(existing, val)
        else:
            merged[key] = val
    return merged


def load_hf_config_with_identity(
    model_or_path: str | Path | Mapping[str, object],
    *,
    offline: bool = False,
    hf_overrides: Mapping[str, object] | None = None,
) -> tuple[dict[str, object], ModelIdentity]:
    """Load HF config, apply optional overrides, and resolve canonical identity."""
    config = load_hf_config(model_or_path, offline=offline)
    if hf_overrides:
        config = apply_hf_overrides(config, hf_overrides)
    model_ref: str | None = None
    if isinstance(model_or_path, str):
        local_candidate = Path(model_or_path).expanduser()
        if not local_candidate.exists():
            model_ref = model_or_path
    identity = resolve_model_identity(config, model_ref=model_ref)
    return config, identity


def _extract_ssm_state_dtype(
    scopes: tuple[Mapping[str, object], ...],
) -> tuple[float, str, Literal["config", "default"]]:
    """Extract raw recurrent SSM state byte width, canonical label, and source."""
    ssm_dtype_raw = _first_non_none(scopes, "mamba_ssm_dtype", "ssm_dtype")
    if ssm_dtype_raw:
        ssm_name = str(ssm_dtype_raw).lower().removeprefix("torch.")
        if ssm_name not in BASE_DTYPE_BYTES:
            msg = f"Unknown mamba_ssm_dtype: {ssm_dtype_raw!r}"
            raise ValueError(msg)
        canon_name = "float32" if ssm_name == "fp32" else ssm_name
        return BASE_DTYPE_BYTES[ssm_name], canon_name, "config"
    return DEFAULT_SSM_STATE_BYTES, "float32", "default"


def _extract_base_and_ssm_dtypes(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
    *,
    has_qcfg: bool = False,
) -> tuple[float, float, str]:
    """Extract standard base model and SSM state byte sizes from config."""
    scopes = (text_config, config) if text_config is not config else (text_config,)
    raw_dtype = _first_non_none(scopes, "dtype", "torch_dtype") or (
        "bfloat16" if has_qcfg else None
    )
    if not raw_dtype:
        msg = "HF config missing required field: 'dtype' or 'torch_dtype'"
        raise ValueError(msg)
    base_name = str(raw_dtype).lower().removeprefix("torch.")
    if base_name not in BASE_DTYPE_BYTES:
        supp = sorted(BASE_DTYPE_BYTES)
        msg = f"Unknown base dtype: {base_name!r}; supported: {supp}"
        raise ValueError(msg)
    base_b = BASE_DTYPE_BYTES[base_name]
    state_b, _, _ = _extract_ssm_state_dtype(scopes)
    return base_b, state_b, base_name


def _to_int(value: object, default: int = 0) -> int:
    """Convert JSON scalar number or numeric string to int cleanly."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float, str)):
        return int(value)
    return default


def _to_float(value: object, default: float = 0.0) -> float:
    """Convert JSON scalar number or numeric string to float cleanly."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float, str)):
        return float(value)
    return default


def _to_seq(value: object) -> Sequence[object] | None:
    """Return value as a non-string sequence when valid, else None."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value
    return None


@dataclass(frozen=True, slots=True)
class _QuantParams:
    """Extracted quantization parameters for one module role."""

    q_method: str
    q_algo: str
    q_fmt: str
    bits: int
    group_size: int | None
    scale_bytes: float | None
    act_bits: int | None
    weight_type: str = ""


def _classify_group_role(
    targets: tuple[str, ...],
) -> Literal["dense", "expert", "both"]:
    """Classify a config_groups entry into dense, expert, or shared scope."""
    if not targets:
        return "both"
    has_expert = any(tok in t for t in targets for tok in _EXPERT_TARGET_TOKENS)
    has_dense = any(tok in t for t in targets for tok in _DENSE_TARGET_TOKENS)
    if has_expert and not has_dense:
        return "expert"
    if has_dense and not has_expert:
        return "dense"
    return "both"


def _extract_single_group_params(
    group: Mapping[str, object],
    qcfg: Mapping[str, object],
) -> _QuantParams:
    """Extract quantization parameters from one config_groups entry."""
    weights_cfg = _as_mapping(group.get("weights"))
    bits = _to_int(weights_cfg.get("num_bits", 0))
    raw_group_size = weights_cfg.get("group_size")
    group_size = _to_int(raw_group_size) if raw_group_size is not None else None
    raw_scale_bytes = weights_cfg.get("scale_bytes")
    scale_bytes = _to_float(raw_scale_bytes) if raw_scale_bytes is not None else None
    raw_scale_dtype = weights_cfg.get("scale_dtype")
    if raw_scale_dtype is not None and scale_bytes is None:
        scale_dtype_name = str(raw_scale_dtype).lower().removeprefix("torch.")
        if scale_dtype_name in BASE_DTYPE_BYTES:
            scale_bytes = BASE_DTYPE_BYTES[scale_dtype_name]
    input_act_cfg = _as_mapping(group.get("input_activations"))
    input_act_bits = _to_int(input_act_cfg.get("num_bits", 0)) if input_act_cfg else 0
    act_bits = input_act_bits if input_act_bits > 0 else None
    grp_fmt = str(
        group.get("format") or weights_cfg.get("format") or qcfg.get("format") or ""
    ).lower()
    grp_algo = str(
        group.get("quant_algo")
        or weights_cfg.get("quant_algo")
        or qcfg.get("quant_algo")
        or qcfg.get("algo")
        or ""
    ).lower()
    grp_method = str(qcfg.get("quant_method") or grp_fmt or "").lower()
    weight_type = str(weights_cfg.get("type") or "").lower()
    return _QuantParams(
        q_method=grp_method,
        q_algo=grp_algo,
        q_fmt=grp_fmt,
        bits=bits,
        group_size=group_size,
        scale_bytes=scale_bytes,
        act_bits=act_bits,
        weight_type=weight_type,
    )


def _extract_scale_bytes(
    qcfg: Mapping[str, object],
    fallback_sb: float | None,
) -> float | None:
    """Extract scale_bytes from scale_bytes or scale_dtype."""
    if qcfg.get("scale_bytes") is not None:
        return _to_float(qcfg["scale_bytes"])
    if qcfg.get("scale_dtype") is not None:
        scale_dtype_name = str(qcfg["scale_dtype"]).lower().removeprefix("torch.")
        if scale_dtype_name not in BASE_DTYPE_BYTES:
            msg = f"Unknown 4-bit scale_dtype: {scale_dtype_name!r}"
            raise ValueError(msg)
        return BASE_DTYPE_BYTES[scale_dtype_name]
    return fallback_sb


def _merge_top_quant_params(
    qcfg: Mapping[str, object],
    grp_qp: _QuantParams | None,
) -> _QuantParams:
    """Merge top-level quantization_config fields with an optional group entry."""
    q_fmt = str(qcfg.get("format") or "").lower()
    q_method = str(qcfg.get("quant_method") or q_fmt or "").lower()
    q_algo = str(qcfg.get("quant_algo") or qcfg.get("algo") or "").lower()
    top_bits = _to_int(qcfg.get("bits", 0))
    raw_gs = qcfg.get("group_size")
    top_gs = _to_int(raw_gs) if raw_gs is not None else None
    if grp_qp is None:
        return _QuantParams(
            q_method=q_method,
            q_algo=q_algo,
            q_fmt=q_fmt,
            bits=top_bits,
            group_size=top_gs,
            scale_bytes=_extract_scale_bytes(qcfg, None),
            act_bits=None,
        )
    bits = top_bits if top_bits > 0 else grp_qp.bits
    group_size = top_gs if top_gs is not None else grp_qp.group_size
    scale_bytes = _extract_scale_bytes(qcfg, grp_qp.scale_bytes)
    return _QuantParams(
        q_method=grp_qp.q_method or q_method,
        q_algo=grp_qp.q_algo or q_algo,
        q_fmt=grp_qp.q_fmt or q_fmt,
        bits=bits,
        group_size=group_size,
        scale_bytes=scale_bytes,
        act_bits=grp_qp.act_bits,
        weight_type=grp_qp.weight_type,
    )


_ConfigGroupEntry = tuple[
    str, Mapping[str, object], Literal["dense", "expert", "both"], _QuantParams
]


def _iter_config_groups(qcfg: Mapping[str, object]) -> list[_ConfigGroupEntry]:
    """Parse each non-empty config_groups entry with its name and role."""
    entries: list[_ConfigGroupEntry] = []
    cfg_groups = _as_mapping(qcfg.get("config_groups"))
    for grp_name, grp_raw in cfg_groups.items():
        group = _as_mapping(grp_raw)
        if not group:
            continue
        parsed = _extract_single_group_params(group, qcfg)
        raw_targets = _to_seq(group.get("targets"))
        targets = tuple(str(item).lower() for item in (raw_targets or ()))
        entries.append((str(grp_name), group, _classify_group_role(targets), parsed))
    return entries


def _extract_role_quant_params(
    qcfg: Mapping[str, object],
) -> tuple[_QuantParams, _QuantParams]:
    """Extract (dense_qp, expert_qp), separating heterogeneous Linear vs MoE groups."""
    dense_groups: list[_QuantParams] = []
    expert_groups: list[_QuantParams] = []
    both_groups: list[_QuantParams] = []
    for _grp_name, _group, role, parsed in _iter_config_groups(qcfg):
        if role == "dense":
            dense_groups.append(parsed)
        elif role == "expert":
            expert_groups.append(parsed)
        else:
            both_groups.append(parsed)

    dense_grp: _QuantParams | None = None
    expert_grp: _QuantParams | None = None
    if dense_groups and expert_groups:
        dense_grp = dense_groups[0]
        expert_grp = expert_groups[0]
    elif expert_groups:
        expert_grp = expert_groups[0]
        dense_grp = both_groups[0] if both_groups else None
    elif dense_groups:
        dense_grp = dense_groups[0]
        expert_grp = both_groups[0] if both_groups else dense_groups[0]
    elif both_groups:
        dense_grp = both_groups[0]
        expert_grp = both_groups[0]
    dense_qp = _merge_top_quant_params(qcfg, dense_grp)
    expert_qp = _merge_top_quant_params(qcfg, expert_grp)
    moe_algo = str(qcfg.get("moe_quant_algo") or "").lower()
    moe_fmt = str(qcfg.get("moe_quant_format") or "").lower()
    if moe_algo or moe_fmt:
        expert_qp = _QuantParams(
            q_method="",
            q_algo=moe_algo,
            q_fmt=moe_fmt,
            bits=0,
            group_size=None,
            scale_bytes=None,
            act_bits=None,
            weight_type="",
        )
    return dense_qp, expert_qp


_MTP_WHOLE_RE = re.compile(r"(?:.*\.)?mtp(?:\.layers(?:\.\d+)?)?\.?\*?$")
_LAYER_WHOLE_RE = re.compile(r"(?:.*\.)?layers\.(\d+)(?:\.\*|\*)?$")
_MTP_MLP_WHOLE_RE = re.compile(r"(?:.*\.)?mtp(?:\.layers(?:\.\d+)?)?\.mlp\.?\*?$")
_LAYER_MLP_WHOLE_RE = re.compile(r"(?:.*\.)?layers\.(\d+)\.mlp(?:\.\*|\*)?$")
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|\*|$)")
_MTP_PATH_RE = re.compile(r"(?:^|\.)mtp(?:\.|$|\*)")
_ROUTER_GATE_RE = re.compile(r"(?:^|\.)(?:shared_expert_)?gate(?:\.|$|\*)")


def _mtp_ignore_scope(
    entry: str,
    num_layers: int,
) -> Literal["whole", "mlp", "experts", "none"]:
    """Classify whether an ignore pattern skips whole MTP, its MLP, or its experts.

    Args:
        entry: One ignore or modules-to-not-convert pattern.
        num_layers: Main-model layer count; layer indices at or above it are MTP.

    Returns:
        ``whole`` for the full MTP block, ``mlp`` for the MTP MLP including its
        shared expert, ``experts`` for the routed MTP experts only, else ``none``.
    """
    norm = entry.strip().lower()
    if norm in ("mtp", "mtp*", "mtp.*", "mtp.layers*") or _MTP_WHOLE_RE.fullmatch(norm):
        return "whole"
    if num_layers > 0:
        whole_match = _LAYER_WHOLE_RE.fullmatch(norm)
        if whole_match is not None and int(whole_match.group(1)) >= num_layers:
            return "whole"
    if _MTP_MLP_WHOLE_RE.fullmatch(norm):
        return "mlp"
    if num_layers > 0:
        mlp_match = _LAYER_MLP_WHOLE_RE.fullmatch(norm)
        if mlp_match is not None and int(mlp_match.group(1)) >= num_layers:
            return "mlp"
    in_mtp_scope = _is_mtp_path(norm, num_layers)
    is_experts_only = (
        in_mtp_scope
        and "experts" in norm
        and "shared_expert" not in norm
        and _ROUTER_GATE_RE.search(norm) is None
        and "norm" not in norm
    )
    return "experts" if is_experts_only else "none"


def _is_mtp_ignored_entry(entry: str, num_layers: int) -> bool:
    """Return whether one ignore pattern skips whole MTP, its MLP, or its experts."""
    return _mtp_ignore_scope(entry, num_layers) != "none"


def _is_mtp_path(entry: str, num_layers: int) -> bool:
    """Return whether an ignore pattern targets any MTP module or layer index."""
    norm = entry.strip().lower()
    if _MTP_PATH_RE.search(norm) is not None:
        return True
    if num_layers > 0:
        idx_match = _LAYER_INDEX_RE.search(norm)
        if idx_match is not None and int(idx_match.group(1)) >= num_layers:
            return True
    return False


def _extract_ignored_modules(
    qcfg: Mapping[str, object],
    *,
    num_layers: int = 0,
) -> tuple[bool, bool, bool, Literal["whole", "mlp", "experts", "none"]]:
    """Detect whether attention, lm_head, aux, and MTP layers skip quantization."""
    ign_raw = (
        qcfg.get("modules_to_not_convert")
        or qcfg.get("ignore")
        or qcfg.get("ignored_layers")
    )
    ign_seq = _to_seq(ign_raw)
    has_ign_list = ign_seq is not None and len(ign_seq) > 0
    raw_ignored = tuple(str(x).lower() for x in (ign_seq or ()))
    ignored = tuple(
        s for s in raw_ignored if not any(v in s for v in ("visual", "vision", "audio"))
    )
    attn_ignored = any(
        not _is_mtp_path(x, num_layers)
        and "indexer" not in x
        and "layernorm" not in x
        and "norm" not in x
        and (
            x.endswith(("linear_attn*", ".linear_attn"))
            or (
                "linear_attn" not in x
                and any(
                    tok in x
                    for tok in (
                        "self_attn",
                        ".attn.",
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                    )
                )
            )
        )
        for x in ignored
    )
    lm_ignored = any("lm_head" in x for x in ignored) or not bool(
        qcfg.get("quantize_lm_head", False)
    )
    aux_tokens = (
        "mtp",
        "dspark",
        "markov_head",
        "confidence_head",
        "gate",
        "ba",
        "router",
        "conv1d",
        "in_proj_a",
        "in_proj_b",
        "shared_expert",
        "linear_attn*",
    )
    aux_ignored = (
        any(k in x for x in ignored for k in aux_tokens)
        if has_ign_list
        else not bool(qcfg.get("quantize_aux", False))
    )
    mtp_scopes = {_mtp_ignore_scope(x, num_layers) for x in ignored}
    # The widest ignored scope wins: whole covers mlp, and mlp covers experts.
    mtp_scope: Literal["whole", "mlp", "experts", "none"] = next(
        (scope for scope in ("whole", "mlp", "experts") if scope in mtp_scopes),
        "none",
    )
    return attn_ignored, lm_ignored, aux_ignored, mtp_scope


def _derive_nvfp4_dense(
    qcfg: Mapping[str, object],
    fp8_b: float,
    base_b: float,
    *,
    attn_ignored: bool,
) -> float:
    """Derive dense weight bytes for NVFP4."""
    dense_override = str(qcfg.get("dense_dtype", "")).lower()
    if dense_override == "fp8":
        return fp8_b
    if attn_ignored:
        return base_b
    return NVFP4_BYTES


_GROUPED_INT4_BASE_SCALE_METHODS = frozenset(
    {"gptq", "awq", "gptq_marlin", "awq_marlin"}
)


def _derive_four_bit_bytes(
    group_size: int,
    scale_bytes: float | None,
    *,
    default_scale_bytes: float | None = None,
) -> float:
    """Derive weight bytes for 4-bit grouped quantization."""
    eff_scale_bytes = scale_bytes if scale_bytes is not None else default_scale_bytes
    if eff_scale_bytes is None or eff_scale_bytes <= 0.0:
        msg = (
            "4-bit quantization config missing required field: "
            "'scale_bytes' or 'scale_dtype'"
        )
        raise ValueError(msg)
    return 0.5 + eff_scale_bytes / float(group_size)


def _is_fp4_format(
    quant_config: _QuantParams,
    role_dtype: str,
    qcfg: Mapping[str, object],
    spec: tuple[str, tuple[str, ...], bool],
) -> bool:
    """Return True when role quantization config specifies an FP4 format."""
    if quant_config.bits > 0 and quant_config.bits != FOUR_BITS:
        return False
    format_name, role_dtypes, check_qcfg_algo = spec
    has_role_override = bool(quant_config.q_algo or quant_config.q_fmt)
    q_fmt = "" if has_role_override else str(qcfg.get("format") or "").lower()
    if (
        role_dtype in role_dtypes
        or format_name in quant_config.q_method
        or format_name in quant_config.q_algo
        or format_name in quant_config.q_fmt
        or format_name in q_fmt
    ):
        return True
    if check_qcfg_algo and not has_role_override:
        q_algo = str(qcfg.get("quant_algo") or qcfg.get("algo") or "").lower()
        return format_name in q_algo
    return False


def _is_mxfp4(
    quant_config: _QuantParams,
    role_dtype: str,
    qcfg: Mapping[str, object],
) -> bool:
    """Return True when role quantization config specifies MXFP4."""
    return _is_fp4_format(
        quant_config,
        role_dtype,
        qcfg,
        ("mxfp4", ("fp4", "mxfp4"), False),
    )


def _is_nvfp4(
    quant_config: _QuantParams,
    role_dtype: str,
    qcfg: Mapping[str, object],
) -> bool:
    """Return True when role quantization config specifies NVFP4."""
    return _is_fp4_format(
        quant_config,
        role_dtype,
        qcfg,
        ("nvfp4", ("nvfp4",), True),
    )


def _is_mxfp8_weight_quant(quant_config: _QuantParams) -> bool:
    """Return True when quant config specifies an MXFP8 weight scheme."""
    return "mxfp8" in (
        quant_config.q_method,
        quant_config.q_algo,
        quant_config.q_fmt,
    )


def _effective_expert_dtype(qcfg: Mapping[str, object]) -> str:
    """Return lowercase expert_dtype unless overridden by moe_quant_algo or format."""
    if str(qcfg.get("moe_quant_algo") or "").strip() or (
        str(qcfg.get("moe_quant_format") or "").strip()
    ):
        return ""
    return str(qcfg.get("expert_dtype") or "").lower()


def _is_fp8_weight_quant(quant_config: _QuantParams) -> bool:
    """Return True when quant config specifies an FP8 or float8 weight scheme."""
    tokens = (quant_config.q_method, quant_config.q_algo, quant_config.q_fmt)
    return any("fp8" in tok or "float8" in tok for tok in tokens)


def _is_int8_weight_quant(quant_config: _QuantParams) -> bool:
    """Return True when quant config specifies an INT8, W8A8, or W8A16 scheme."""
    tokens = (quant_config.q_method, quant_config.q_algo, quant_config.q_fmt)
    return any("int8" in tok or "w8a8" in tok or "w8a16" in tok for tok in tokens) or (
        quant_config.weight_type == "int" and quant_config.bits == EIGHT_BITS
    )


def _role_has_explicit_pricing(
    quant_config: _QuantParams,
    qcfg: Mapping[str, object],
    role_dtype: str,
) -> bool:
    """Return True when a role carries a concrete weight quantization width."""
    return (
        _is_mxfp4(quant_config, role_dtype, qcfg)
        or _is_nvfp4(quant_config, role_dtype, qcfg)
        or _is_fp8_weight_quant(quant_config)
        or _is_int8_weight_quant(quant_config)
        or quant_config.bits in (FOUR_BITS, EIGHT_BITS, SIXTEEN_BITS)
    )


def _find_unpriced_weight_group(
    qcfg: Mapping[str, object],
    dense_dt_str: str,
    expert_dt_str: str,
) -> str | None:
    """Return the first config_groups name declaring weight quant without pricing."""
    entries = _iter_config_groups(qcfg)
    dense_covers_expert = not any(
        role in ("expert", "both") for _, _, role, _ in entries
    )
    for grp_name, group, role, parsed in entries:
        if not any(
            group.get(key) not in (None, "") for key in _GROUP_WEIGHT_QUANT_KEYS
        ):
            continue
        merged = _merge_top_quant_params(qcfg, parsed)
        if role == "dense" and not dense_covers_expert:
            role_dtypes: tuple[str, ...] = (dense_dt_str,)
        elif role == "expert":
            role_dtypes = (expert_dt_str,)
        else:
            role_dtypes = (dense_dt_str, expert_dt_str)
        if not all(_role_has_explicit_pricing(merged, qcfg, dt) for dt in role_dtypes):
            return grp_name
    return None


def _derive_quantized_expert_bytes(
    quant_config: _QuantParams,
    fp8_b: float,
    base_b: float,
    qcfg: Mapping[str, object],
    expert_dtype: str,
) -> float:
    """Derive routed MoE expert weight byte footprint."""
    if quant_config.q_algo in _HIGH_PREC_ALGO_BYTES:
        return _HIGH_PREC_ALGO_BYTES[quant_config.q_algo][0]
    if _is_mxfp4(quant_config, expert_dtype, qcfg):
        return MXFP4_BYTES
    if _is_nvfp4(quant_config, expert_dtype, qcfg):
        return NVFP4_BYTES
    if quant_config.bits == FOUR_BITS and quant_config.group_size is not None:
        default_scale = (
            base_b
            if quant_config.q_method in _GROUPED_INT4_BASE_SCALE_METHODS
            else None
        )
        return _derive_four_bit_bytes(
            quant_config.group_size,
            quant_config.scale_bytes,
            default_scale_bytes=default_scale,
        )
    if _is_fp8_weight_quant(quant_config) or (
        quant_config.bits == EIGHT_BITS and not _is_int8_weight_quant(quant_config)
    ):
        return fp8_b
    if _is_int8_weight_quant(quant_config):
        return INT8_BYTES
    return base_b


def _derive_quantized_dense_bytes(
    quant_config: _QuantParams,
    qcfg: Mapping[str, object],
    weights: tuple[float, float, float],
    *,
    attn_ignored: bool,
) -> float:
    """Derive dense linear projection weight byte footprint."""
    base_b, fp8_b, _w_expert = weights
    dense_dtype = str(qcfg.get("dense_dtype") or "").lower()
    result = base_b
    if _is_mxfp4(quant_config, dense_dtype, qcfg):
        if not attn_ignored and (
            qcfg.get("quantize_attn", False)
            or dense_dtype in ("fp4", "mxfp4")
            or quant_config.bits == FOUR_BITS
        ):
            result = MXFP4_BYTES
    elif _is_nvfp4(quant_config, dense_dtype, qcfg):
        result = _derive_nvfp4_dense(qcfg, fp8_b, base_b, attn_ignored=attn_ignored)
    elif quant_config.bits == FOUR_BITS and quant_config.group_size is not None:
        if not attn_ignored:
            default_scale = (
                base_b
                if quant_config.q_method in _GROUPED_INT4_BASE_SCALE_METHODS
                else None
            )
            result = _derive_four_bit_bytes(
                quant_config.group_size,
                quant_config.scale_bytes,
                default_scale_bytes=default_scale,
            )
    elif _is_fp8_weight_quant(quant_config) or (
        quant_config.bits == EIGHT_BITS and not _is_int8_weight_quant(quant_config)
    ):
        result = base_b if attn_ignored else fp8_b
    elif _is_int8_weight_quant(quant_config):
        result = base_b if attn_ignored else INT8_BYTES
    return result


def _validate_grouped_four_bit(
    quant_config: _QuantParams,
    *,
    is_fp4: bool,
) -> None:
    """Validate required group_size for non-FP4 4-bit weight quantization."""
    if quant_config.bits != FOUR_BITS or is_fp4:
        return
    if quant_config.group_size is None:
        msg = "4-bit quantization config missing required field: 'group_size'"
        raise ValueError(msg)
    if quant_config.group_size <= 0:
        msg = f"Invalid 4-bit group_size: {quant_config.group_size}"
        raise ValueError(msg)


def _derive_quantized_weight_bytes(
    role_qps: tuple[_QuantParams, _QuantParams],
    fp8_bytes_pair: tuple[float, float],
    base_b: float,
    qcfg: Mapping[str, object],
    *,
    attn_ignored: bool,
) -> tuple[float, float]:
    """Derive (w_dense, w_expert) byte footprints across quantization schemes."""
    dense_qp, expert_qp = role_qps
    fp8_b_dense, fp8_b_expert = fp8_bytes_pair
    dense_dtype = str(qcfg.get("dense_dtype") or "").lower()
    expert_dtype = _effective_expert_dtype(qcfg)
    is_fp4_expert = _is_mxfp4(expert_qp, expert_dtype, qcfg) or _is_nvfp4(
        expert_qp, expert_dtype, qcfg
    )
    is_fp4_dense = _is_mxfp4(dense_qp, dense_dtype, qcfg) or _is_nvfp4(
        dense_qp, dense_dtype, qcfg
    )
    _validate_grouped_four_bit(expert_qp, is_fp4=is_fp4_expert)
    if not attn_ignored:
        _validate_grouped_four_bit(dense_qp, is_fp4=is_fp4_dense)

    w_expert = _derive_quantized_expert_bytes(
        expert_qp, fp8_b_expert, base_b, qcfg, expert_dtype
    )
    w_dense = _derive_quantized_dense_bytes(
        dense_qp, qcfg, (base_b, fp8_b_dense, w_expert), attn_ignored=attn_ignored
    )
    return w_dense, w_expert


def _collect_structured_quant_tokens(
    dense_qp: _QuantParams,
    expert_qp: _QuantParams,
    qcfg: Mapping[str, object],
) -> tuple[str, ...]:
    """Collect normalized quantization tokens from explicit structured fields only."""
    raw_values: list[object] = [qcfg.get(k) for k in _STRUCTURAL_QUANT_KEYS]
    raw_values.extend(
        [
            dense_qp.q_method,
            dense_qp.q_algo,
            dense_qp.q_fmt,
            expert_qp.q_method,
            expert_qp.q_algo,
            expert_qp.q_fmt,
        ]
    )
    return tuple(str(v).lower() for v in raw_values if isinstance(v, str) and v)


def _derive_activation_mode(
    dense_qp: _QuantParams,
    expert_qp: _QuantParams,
    qcfg: Mapping[str, object],
) -> Literal["a4", "a8", "a16"]:
    """Derive compute activation mode (a4, a8, or a16) from quantization_config."""
    mode: Literal["a4", "a8", "a16"] = "a16"
    if FOUR_BITS in (expert_qp.act_bits, dense_qp.act_bits):
        mode = "a4"
    elif EIGHT_BITS in (expert_qp.act_bits, dense_qp.act_bits):
        mode = "a8"
    elif (
        (
            expert_qp.act_bits == SIXTEEN_BITS
            and dense_qp.act_bits not in (FOUR_BITS, EIGHT_BITS)
        )
        or dense_qp.q_method in WEIGHT_ONLY_QUANT_METHODS
        or expert_qp.q_method in WEIGHT_ONLY_QUANT_METHODS
        or qcfg.get("weight_only")
        or (
            "config_groups" in qcfg
            and dense_qp.act_bits is None
            and expert_qp.act_bits is None
        )
    ):
        mode = "a16"
    else:
        tokens = _collect_structured_quant_tokens(dense_qp, expert_qp, qcfg)
        if any(tok in t for t in tokens for tok in ("w4a16", "w8a16")):
            mode = "a16"
        elif any(tok in t for t in tokens for tok in ("w4a4",)) or any(
            t == "a4" or t.endswith("_a4") for t in tokens
        ):
            mode = "a4"
        elif any(
            tok in t
            for t in tokens
            for tok in (
                "fp8",
                "float8",
                "int8",
                "nvfp4",
                "mxfp4",
                "w4a8",
                "w8a8",
            )
        ) or any(t == "a8" or t.endswith("_a8") for t in tokens):
            mode = "a8"
    return mode


def _resolve_role_dtype_label(
    quant_config: _QuantParams,
    qcfg: Mapping[str, object],
    role_dtype: str,
    weight_pair: tuple[float, float],
    base_name: str,
) -> str:
    """Resolve descriptive dtype label for one weight role."""
    w_bytes, fp8_b = weight_pair
    if quant_config.q_algo in _HIGH_PREC_ALGO_BYTES:
        return _HIGH_PREC_ALGO_BYTES[quant_config.q_algo][1]
    label = base_name
    if _is_mxfp4(quant_config, role_dtype, qcfg):
        label = "mxfp4"
    elif _is_nvfp4(quant_config, role_dtype, qcfg):
        label = "nvfp4"
    elif _is_mxfp8_weight_quant(quant_config) and w_bytes == fp8_b:
        label = "mxfp8"
    elif w_bytes == fp8_b and fp8_b > FP8_BYTES:
        label = "fp8_block"
    elif (
        "compressed-tensors" in quant_config.q_method and quant_config.bits == FOUR_BITS
    ):
        label = "compressed-tensors_int4_packed"
    elif _is_fp8_weight_quant(quant_config) or (
        quant_config.bits == EIGHT_BITS and not _is_int8_weight_quant(quant_config)
    ):
        label = "fp8"
    elif _is_int8_weight_quant(quant_config):
        label = "int8"
    elif quant_config.q_method:
        label = quant_config.q_method
    return label


def _derive_dense_dtype_name(
    quant_config: _QuantParams,
    qcfg: Mapping[str, object],
    weight_pair: tuple[float, float],
    base_name: str,
    *,
    attn_ignored: bool,
) -> str:
    """Derive descriptive name for dense weight dtype."""
    if attn_ignored:
        return base_name
    w_bytes, _fp8_b = weight_pair
    if base_name in BASE_DTYPE_BYTES and w_bytes == BASE_DTYPE_BYTES[base_name]:
        return base_name
    dense_dt_str = str(qcfg.get("dense_dtype") or "").lower()
    return _resolve_role_dtype_label(
        quant_config, qcfg, dense_dt_str, weight_pair, base_name
    )


def _derive_expert_dtype_name(
    quant_config: _QuantParams,
    qcfg: Mapping[str, object],
    w_expert: float,
    fp8_b: float,
    base_name: str,
) -> str:
    """Derive descriptive name for expert weight dtype."""
    expert_dt_str = _effective_expert_dtype(qcfg)
    return _resolve_role_dtype_label(
        quant_config, qcfg, expert_dt_str, (w_expert, fp8_b), base_name
    )


def _fp8_block_bytes(qcfg: Mapping[str, object], quant_config: _QuantParams) -> float:
    """Derive FP8 weight bytes per element including block-scale overhead."""
    block_sz = qcfg.get("weight_block_size")
    if (
        isinstance(block_sz, Sequence)
        and not isinstance(block_sz, (str, bytes))
        and len(block_sz) == WEIGHT_BLOCK_DIM_LEN
    ):
        block_rows, block_cols = _to_int(block_sz[0]), _to_int(block_sz[1])
        if block_rows > 0 and block_cols > 0:
            scale_fmt = str(qcfg.get("scale_fmt") or "").lower()
            if _is_mxfp8_weight_quant(quant_config) or scale_fmt == "ue8m0":
                if (block_rows, block_cols) == (32, 32):
                    return FP8_UE8M0_32X32_BYTES
                return FP8_BYTES + FP8_BYTES / float(block_rows * block_cols)
            scale_b = (
                quant_config.scale_bytes
                if quant_config.scale_bytes is not None
                else FP8_BLOCK_SCALE_BYTES
            )
            return FP8_BYTES + scale_b / float(block_rows * block_cols)
    if _is_mxfp8_weight_quant(quant_config):
        return MXFP8_BYTES
    return FP8_BYTES


_FP8_KV_SCHEME_TOKENS: tuple[str, ...] = ("fp8", "float8", "e4m3", "e5m2")


def _parse_mapping_kv_scheme(
    raw_kv: Mapping[str, object],
    base_b: float,
    base_name: str,
) -> tuple[float, str, bool]:
    """Parse a Mapping kv_cache_scheme entry into physical element byte width."""
    raw_type: object = None
    for key in ("type", "dtype", "quant_algo"):
        if raw_kv.get(key) is not None:
            raw_type = raw_kv[key]
            break
    raw_bits = raw_kv.get("num_bits")
    kv_bits = (
        _require_strict_int(raw_bits, "kv_cache_scheme.num_bits", min_value=1)
        if raw_bits is not None
        else 0
    )
    if raw_type is None:
        if kv_bits == FOUR_BITS:
            return (FP4_BYTES, "fp4", True)
        if kv_bits == EIGHT_BITS:
            return (FP8_BYTES, "fp8", True)
        if kv_bits == SIXTEEN_BITS:
            return (base_b, base_name, True)
        msg = f"Unsupported Mapping kv_cache_scheme: {dict(raw_kv)!r}"
        raise ValueError(msg)
    if not isinstance(raw_type, str) or not raw_type.strip():
        msg = f"Unsupported Mapping kv_cache_scheme: {dict(raw_kv)!r}"
        raise ValueError(msg)
    kv_type = raw_type.strip().lower()
    resolved: tuple[float, str, int] | None = None
    if kv_type == INT4_PER_TOKEN_HEAD_KV_DTYPE:
        resolved = (FP4_BYTES, INT4_PER_TOKEN_HEAD_KV_DTYPE, FOUR_BITS)
    elif "int4" in kv_type:
        resolved = (FP4_BYTES, "int4", FOUR_BITS)
    elif any(tok in kv_type for tok in ("fp4", "nvfp4", "mxfp4")):
        resolved = (FP4_BYTES, "fp4", FOUR_BITS)
    elif "int8" in kv_type:
        resolved = (INT8_BYTES, "int8", EIGHT_BITS)
    elif any(tok in kv_type for tok in _FP8_KV_SCHEME_TOKENS):
        resolved = (FP8_BYTES, "fp8", EIGHT_BITS)
    elif kv_type in ("bfloat16", "float16", "fp16", "bf16"):
        dt_name = kv_type if kv_type in BASE_DTYPE_BYTES else base_name
        resolved = (BASE_DTYPE_BYTES.get(dt_name, base_b), dt_name, SIXTEEN_BITS)
    elif kv_type == "int":
        if kv_bits == FOUR_BITS:
            resolved = (FP4_BYTES, "int4", FOUR_BITS)
        elif kv_bits == EIGHT_BITS:
            resolved = (INT8_BYTES, "int8", EIGHT_BITS)
    elif kv_type == "float":
        if kv_bits == FOUR_BITS:
            resolved = (FP4_BYTES, "fp4", FOUR_BITS)
        elif kv_bits == EIGHT_BITS:
            resolved = (FP8_BYTES, "fp8", EIGHT_BITS)
        elif kv_bits == SIXTEEN_BITS:
            resolved = (base_b, base_name, SIXTEEN_BITS)
    if resolved is None:
        msg = f"Unsupported Mapping kv_cache_scheme: {dict(raw_kv)!r}"
        raise ValueError(msg)
    elem_bytes, label, expected_bits = resolved
    if kv_bits > 0 and kv_bits != expected_bits:
        msg = (
            f"Unsupported Mapping kv_cache_scheme: conflicting type={raw_type!r} "
            f"and num_bits={kv_bits}"
        )
        raise ValueError(msg)
    return (elem_bytes, label, True)


def _parse_kv_cache_scheme(
    qcfg: Mapping[str, object],
    base_b: float,
    base_name: str,
) -> tuple[float, str, bool]:
    """Parse kv_cache_scheme / kv_cache_dtype into physical element byte width."""
    raw_kv: object = None
    for kv_key in ("kv_cache_scheme", "kv_cache_dtype", "kv_cache_quant_algo"):
        if qcfg.get(kv_key) is not None:
            raw_kv = qcfg[kv_key]
            break
    if raw_kv is None:
        return (base_b, base_name, False)
    if isinstance(raw_kv, Mapping):
        return _parse_mapping_kv_scheme(raw_kv, base_b, base_name)
    if not isinstance(raw_kv, str):
        msg = f"Unsupported kv_cache_scheme value: {raw_kv!r}"
        raise TypeError(msg)
    kv_scheme = raw_kv.strip().lower()
    if not kv_scheme:
        msg = f"Unsupported kv_cache_scheme string: {raw_kv!r}"
        raise ValueError(msg)
    if kv_scheme == INT4_PER_TOKEN_HEAD_KV_DTYPE:
        return (FP4_BYTES, INT4_PER_TOKEN_HEAD_KV_DTYPE, True)
    if "int4" in kv_scheme:
        return (FP4_BYTES, "int4", True)
    if any(tok in kv_scheme for tok in ("fp4", "nvfp4", "mxfp4")):
        return (FP4_BYTES, "fp4", True)
    if "int8" in kv_scheme:
        return (INT8_BYTES, "int8", True)
    if any(tok in kv_scheme for tok in _FP8_KV_SCHEME_TOKENS):
        # Same label as the Mapping form, so every FP8 spelling compares equal.
        return (FP8_BYTES, "fp8", True)
    if kv_scheme in BASE_DTYPE_BYTES:
        return (BASE_DTYPE_BYTES[kv_scheme], kv_scheme, True)
    msg = f"Unsupported kv_cache_scheme string: {raw_kv!r}"
    raise ValueError(msg)


def _classify_recurrent_family(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
) -> Literal["kda", "gdn", "none"]:
    """Classify recurrent state family from HF config without geometry validation."""
    scopes = (text_config, config) if text_config is not config else (text_config,)
    raw_layers = _first_non_none(scopes, "layer_types")
    mapped_families: set[str] = set()
    if isinstance(raw_layers, Sequence) and not isinstance(raw_layers, (str, bytes)):
        for tok in raw_layers:
            norm = str(tok).strip().lower()
            mapped = LAYER_TYPE_MAP.get(norm)
            if mapped is not None:
                mapped_families.add(mapped)
    model_type = str(_first_non_none(scopes, "model_type") or "").strip().lower()
    if (
        "kda" in mapped_families
        or any(tok in model_type for tok in ("kda", "kimi_linear", "kimi_k3"))
        or isinstance(_first_non_none(scopes, "linear_attn_config"), Mapping)
        or _first_non_none(scopes, "kda_num_heads") is not None
    ):
        return "kda"
    hybrid_pattern = str(_first_non_none(scopes, "hybrid_override_pattern") or "")
    if (
        "gdn" in mapped_families
        or "M" in hybrid_pattern
        or _first_non_none(scopes, "linear_num_value_heads") is not None
        or _first_non_none(scopes, "linear_num_key_heads") is not None
    ):
        return "gdn"
    return "none"


_StateSrc = Literal["quantization_config", "config", "default"]
_ResolvedStateSrc = Literal[
    "quantization_config", "config", "tpu_serving_bound", "flag", "default"
]


@dataclass(frozen=True, slots=True)
class _RawRoleDtypes:
    """Raw HuggingFace role precisions prior to TPU serving-bound overrides."""

    w_dense: float
    w_expert: float
    w_aux: float
    kv_b: float
    kv_dt: str
    kv_explicit: bool
    conv_b: float
    router_b: float
    lm_head: float
    act_mode: Literal["a4", "a8", "a16"]
    w_dense_src: Literal["quantization_config", "flag", "default"]
    w_expert_src: Literal["quantization_config", "flag", "default"]
    w_dense_dt: str
    w_expert_dt: str
    w_aux_dt: str = "bfloat16"
    w_mtp: float | None = None
    w_mtp_dtype: str | None = None
    w_mtp_scope: Literal["whole", "mlp", "experts"] | None = None
    tied_to_dense: tuple[Literal["lm_head", "router", "conv"], ...] = ()


def _extract_raw_role_dtypes(
    qcfg: Mapping[str, object],
    base_b: float,
    base_name: str,
    *,
    num_layers: int = 0,
) -> _RawRoleDtypes:
    """Extract raw HuggingFace per-role byte widths and dtype labels."""
    if not qcfg:
        act_mode: Literal["a4", "a8", "a16"] = "a8" if base_b <= FP8_BYTES else "a16"
        return _RawRoleDtypes(
            w_dense=base_b,
            w_expert=base_b,
            w_aux=base_b,
            kv_b=base_b,
            kv_dt=base_name,
            kv_explicit=False,
            conv_b=base_b,
            router_b=base_b,
            lm_head=base_b,
            act_mode=act_mode,
            w_dense_src="default",
            w_expert_src="default",
            w_dense_dt=base_name,
            w_expert_dt=base_name,
            w_aux_dt=base_name,
            w_mtp=None,
            w_mtp_dtype=None,
        )
    dense_qp, expert_qp = _extract_role_quant_params(qcfg)
    attn_ignored, lm_ignored, aux_ignored, mtp_scope = _extract_ignored_modules(
        qcfg, num_layers=num_layers
    )
    fp8_b_dense = _fp8_block_bytes(qcfg, dense_qp)
    fp8_b_expert = _fp8_block_bytes(qcfg, expert_qp)
    w_dense, w_expert = _derive_quantized_weight_bytes(
        (dense_qp, expert_qp),
        (fp8_b_dense, fp8_b_expert),
        base_b,
        qcfg,
        attn_ignored=attn_ignored,
    )
    kv_b, kv_dt, kv_explicit = _parse_kv_cache_scheme(qcfg, base_b, base_name)
    dense_dt_str = str(qcfg.get("dense_dtype") or "").lower()
    expert_dt_str = _effective_expert_dtype(qcfg)
    has_weight_quant_decl = any(
        qcfg.get(key) not in (None, "") for key in _WEIGHT_QUANT_INDICATOR_KEYS
    ) or bool(qcfg.get("weight_only"))
    if (
        (not kv_explicit or has_weight_quant_decl)
        and not _role_has_explicit_pricing(dense_qp, qcfg, dense_dt_str)
        and not _role_has_explicit_pricing(expert_qp, qcfg, expert_dt_str)
    ):
        msg = (
            "Unsupported quantization_config without priced weight or KV scheme; "
            "fails closed"
        )
        raise ValueError(msg)
    unpriced_group = _find_unpriced_weight_group(qcfg, dense_dt_str, expert_dt_str)
    if unpriced_group is not None:
        msg = (
            f"Unsupported quantization_config: config_groups.{unpriced_group} "
            "declares weight quantization without a priced width; fails closed"
        )
        raise ValueError(msg)
    quant_conv = bool(qcfg.get("quantize_conv", False))
    quant_router = bool(qcfg.get("quantize_router", False)) or (
        bool(qcfg.get("quantize_aux", False)) and not aux_ignored
    )
    w_dense_dt = _derive_dense_dtype_name(
        dense_qp, qcfg, (w_dense, fp8_b_dense), base_name, attn_ignored=attn_ignored
    )
    return _RawRoleDtypes(
        w_dense=w_dense,
        w_expert=w_expert,
        w_aux=base_b if aux_ignored else w_dense,
        kv_b=kv_b,
        kv_dt=kv_dt,
        kv_explicit=kv_explicit,
        conv_b=w_dense if quant_conv else base_b,
        router_b=w_dense if quant_router else base_b,
        lm_head=base_b if lm_ignored else w_dense,
        act_mode=_derive_activation_mode(dense_qp, expert_qp, qcfg),
        w_dense_src="quantization_config",
        w_expert_src="quantization_config",
        w_dense_dt=w_dense_dt,
        w_expert_dt=_derive_expert_dtype_name(
            expert_qp, qcfg, w_expert, fp8_b_expert, base_name
        ),
        w_aux_dt=base_name if aux_ignored else w_dense_dt,
        w_mtp=base_b if mtp_scope != "none" else None,
        w_mtp_dtype=base_name if mtp_scope != "none" else None,
        w_mtp_scope=None if mtp_scope == "none" else mtp_scope,
        tied_to_dense=tuple(
            role
            for role, tied in (
                ("lm_head", not lm_ignored),
                ("router", quant_router),
                ("conv", quant_conv),
            )
            if tied
        ),
    )


def _apply_tpu_serving_bound_policy(
    recurrent_family: str,
    raw_kv: tuple[float, str, bool],
    raw_state: tuple[float, str, _StateSrc],
    chip: ChipSpec | None,
) -> tuple[
    tuple[
        float,
        str,
        Literal["quantization_config", "tpu_serving_bound", "flag", "default"],
    ],
    tuple[float, str, _ResolvedStateSrc],
    tuple[HfConfigDiff, ...],
]:
    """Apply TPU theoretical serving-bound KV/GDN precisions and record diffs."""
    kv_b, kv_dt, kv_explicit = raw_kv
    kv_src: Literal["quantization_config", "tpu_serving_bound", "flag", "default"] = (
        "quantization_config" if kv_explicit else "default"
    )
    state_b, state_dt, state_src = raw_state
    resolved_state_src: _ResolvedStateSrc = state_src
    diffs: list[HfConfigDiff] = []

    eff_chip = chip or CHIPS["tpu7x"]
    if (
        kv_b > FP8_BYTES
        and eff_chip.fp8_flops > 0.0
        and eff_chip.supports_fp8_matmul is not False
    ):
        hf_kv_desc = kv_dt if kv_explicit else f"{kv_dt} (unset)"
        diffs.append(
            HfConfigDiff(
                field="kv_dtype",
                hf_config=hf_kv_desc,
                effective="fp8",
                source="tpu_serving_bound",
                reason=(
                    f"Chip {eff_chip.name} supports FP8 matmul; TPU theoretical "
                    "serving bound assumes FP8 KV cache unless HF config "
                    "specifies a narrower scheme or --kv-dtype overrides."
                ),
            )
        )
        kv_b = FP8_BYTES
        kv_dt = "fp8"
        kv_src = "tpu_serving_bound"

    if recurrent_family == "gdn" and state_b > BF16_BYTES:
        hf_state_desc = (
            f"{state_dt} (mamba_ssm_dtype)"
            if state_src == "config"
            else f"{state_dt} (unset)"
        )
        diffs.append(
            HfConfigDiff(
                field="state_dtype",
                hf_config=hf_state_desc,
                effective="bf16",
                source="tpu_serving_bound",
                reason=(
                    "GDN recurrent state runs at BF16 under the TPU theoretical "
                    "serving bound unless overridden via --state-dtype."
                ),
            )
        )
        state_b = BF16_BYTES
        state_dt = "bf16"
        resolved_state_src = "tpu_serving_bound"

    return (
        (kv_b, kv_dt, kv_src),
        (state_b, state_dt, resolved_state_src),
        tuple(diffs),
    )


def _merge_nested_quant_config(
    qcfg: Mapping[str, object],
) -> Mapping[str, object]:
    """Merge nested ``quantization`` sub-mapping when top-level scheme is unset."""
    nested_q = qcfg.get("quantization")
    if nested_q is not None and not isinstance(nested_q, Mapping):
        msg = (
            "Invalid quantization_config.quantization: expected a mapping object, "
            f"got {type(nested_q).__name__}"
        )
        raise TypeError(msg)
    if (
        isinstance(nested_q, Mapping)
        and nested_q
        and not qcfg.get("quant_method")
        and not qcfg.get("quant_algo")
    ):
        return {**qcfg, **nested_q}
    return qcfg


def _extract_qcfg_for_scopes(
    scopes: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Extract, validate, and normalize quantization_config across config scopes."""
    qcfg_raw = _first_non_none(scopes, "quantization_config")
    if qcfg_raw is not None and not isinstance(qcfg_raw, Mapping):
        msg = (
            "Invalid quantization_config: expected a mapping object, "
            f"got {type(qcfg_raw).__name__}"
        )
        raise TypeError(msg)
    qcfg = _as_mapping(qcfg_raw)
    if qcfg:
        qcfg = _merge_nested_quant_config(qcfg)
        _validate_quant_config_mapping(qcfg)
    raw_expert_dt = _first_non_none(scopes, "expert_dtype")
    if raw_expert_dt and len(qcfg) > 0 and "expert_dtype" not in qcfg:
        qcfg = {**qcfg, "expert_dtype": raw_expert_dt}
    return qcfg


_DSPARK_AUX_DTYPE_BYTES: dict[str, tuple[float, str]] = {
    "bf16": (BF16_BYTES, "bf16"),
    "bfloat16": (BF16_BYTES, "bfloat16"),
    "fp16": (BF16_BYTES, "fp16"),
    "float16": (BF16_BYTES, "fp16"),
    "fp32": (FP32_BYTES, "float32"),
    "float32": (FP32_BYTES, "float32"),
    "fp8": (FP8_BYTES, "fp8"),
    "float8_e4m3fn": (FP8_BYTES, "fp8"),
    "float8_e5m2": (FP8_BYTES, "fp8"),
    "mxfp8": (MXFP8_BYTES, "mxfp8"),
    "int8": (INT8_BYTES, "int8"),
}


def _lookup_dspark_aux_precision(raw: object) -> tuple[float, str] | None:
    """Validate one DSpark aux precision scalar into (byte_width, dtype_label)."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        msg = f"Companion DSpark aux precision must be a string, got {raw!r}"
        raise TypeError(msg)
    norm = raw.strip().lower()
    if not norm:
        msg = f"Unsupported empty companion DSpark aux precision: {raw!r}"
        raise ValueError(msg)
    resolved = _DSPARK_AUX_DTYPE_BYTES.get(norm)
    if resolved is None:
        msg = f"Unsupported companion DSpark aux precision: {raw!r}"
        raise ValueError(msg)
    return resolved


def _canon_dspark_aux_label(label: str) -> str:
    """Normalize equivalent bfloat16 spellings for cross-alias comparisons."""
    return "bf16" if label == "bfloat16" else label


def _resolve_dspark_aux_precision(
    draft_scopes: Sequence[Mapping[str, object]],
) -> tuple[float, str] | None:
    """Resolve optional companion DSpark aux GEMM precision declaration."""
    top = _lookup_dspark_aux_precision(
        _first_non_none(draft_scopes, "dspark_aux_gemm_precision")
    )
    raw_dspark_cfg = _first_non_none(draft_scopes, "dspark_config")
    if raw_dspark_cfg is not None and not isinstance(raw_dspark_cfg, Mapping):
        msg = f"Invalid dspark_config: expected mapping, got {raw_dspark_cfg!r}"
        raise ValueError(msg)
    dspark_cfg = raw_dspark_cfg if isinstance(raw_dspark_cfg, Mapping) else {}
    nested = _lookup_dspark_aux_precision(dspark_cfg.get("aux_gemm_precision"))
    if (
        top is not None
        and nested is not None
        and _canon_dspark_aux_label(top[1]) != _canon_dspark_aux_label(nested[1])
    ):
        msg = (
            "Conflicting companion DSpark aux precision: "
            f"dspark_aux_gemm_precision={top[1]!r} vs "
            f"dspark_config.aux_gemm_precision={nested[1]!r}"
        )
        raise ValueError(msg)
    return top if top is not None else nested


def _resolve_companion_draft_kv(
    target_scopes: Sequence[Mapping[str, object]],
    draft_config: Mapping[str, object] | None,
) -> tuple[str | None, Literal["draft_config", "arch_default", "default"]]:
    """Resolve config-level draft KV cache dtype and provenance."""
    kv_scopes = _draft_kv_lookup_scopes(draft_config, target_scopes)
    draft_archs: tuple[str, ...] = ()
    if draft_config is not None:
        draft_text = _as_mapping(draft_config.get("text_config")) or draft_config
        draft_archs = _resolve_architectures(draft_config, draft_text)
    return resolve_draft_kv_dtype(kv_scopes, draft_archs)


def _apply_companion_draft_dtypes(
    dtypes: Dtypes,
    *,
    draft_config: Mapping[str, object] | None,
    target_scopes: Sequence[Mapping[str, object]] = (),
) -> Dtypes:
    """Apply companion draft quant config, aux precision, and draft KV dtype."""
    draft_kv_dtype, draft_kv_source = _resolve_companion_draft_kv(
        target_scopes, draft_config
    )
    if draft_config is None:
        if draft_kv_dtype is None:
            return dtypes
        return replace(
            dtypes,
            draft_kv_dtype=draft_kv_dtype,
            draft_kv_source=draft_kv_source,
        )
    draft_text = _as_mapping(draft_config.get("text_config")) or draft_config
    draft_scopes = (
        (draft_text, draft_config) if draft_text is not draft_config else (draft_text,)
    )
    draft_qcfg = _extract_qcfg_for_scopes(draft_scopes)
    raw_dspark_aux = _resolve_dspark_aux_precision(draft_scopes)
    has_explicit_base = (
        _first_non_none(draft_scopes, "dtype", "torch_dtype") is not None
    )
    draft_base_b, _, draft_base_name = _extract_base_and_ssm_dtypes(
        draft_text,
        draft_config,
        has_qcfg=bool(draft_qcfg) or not has_explicit_base,
    )

    eff_mtp_dense = dtypes.w_mtp_dense
    eff_mtp_dense_dt = dtypes.w_mtp_dense_dtype
    eff_mtp_expert = dtypes.w_mtp_expert
    eff_mtp_expert_dt = dtypes.w_mtp_expert_dtype
    eff_mtp_aux = dtypes.w_mtp_aux
    eff_mtp_aux_dt = dtypes.w_mtp_aux_dtype
    if draft_qcfg:
        draft_num_layers = _to_int(
            _first_non_none(draft_scopes, "num_hidden_layers", "num_layers")
        )
        draft_raw = _extract_raw_role_dtypes(
            draft_qcfg, draft_base_b, draft_base_name, num_layers=draft_num_layers
        )
        eff_mtp_dense = draft_raw.w_dense
        eff_mtp_dense_dt = draft_raw.w_dense_dt
        if config_has_routed_experts(draft_config, is_draft=True):
            eff_mtp_expert = draft_raw.w_expert
            eff_mtp_expert_dt = draft_raw.w_expert_dt
        else:
            # Dense-only companion drafts must not inherit main expert widths
            # into resolve_mtp_dtypes activation selection.
            eff_mtp_expert = draft_raw.w_dense
            eff_mtp_expert_dt = draft_raw.w_dense_dt
        eff_mtp_aux = draft_raw.w_aux
        eff_mtp_aux_dt = draft_raw.w_aux_dt
    elif not draft_qcfg:
        eff_mtp_dense = draft_base_b
        eff_mtp_dense_dt = draft_base_name
        eff_mtp_expert = draft_base_b
        eff_mtp_expert_dt = draft_base_name
        eff_mtp_aux = draft_base_b
        eff_mtp_aux_dt = draft_base_name
    if raw_dspark_aux is not None:
        eff_mtp_aux, eff_mtp_aux_dt = raw_dspark_aux
    return replace(
        dtypes,
        w_mtp=None,
        w_mtp_dtype=None,
        w_mtp_scope=None,
        w_mtp_ffn_dense=None,
        w_mtp_ffn_dense_dtype=None,
        w_mtp_dense=eff_mtp_dense,
        w_mtp_dense_dtype=eff_mtp_dense_dt,
        w_mtp_expert=eff_mtp_expert,
        w_mtp_expert_dtype=eff_mtp_expert_dt,
        w_mtp_aux=eff_mtp_aux,
        w_mtp_aux_dtype=eff_mtp_aux_dt,
        draft_kv_dtype=draft_kv_dtype,
        draft_kv_source=draft_kv_source,
    )


def dtypes_from_hf_config(
    config: Mapping[str, object],
    *,
    tracker: KeyTracker | None = None,
    chip: ChipSpec | None = None,
    serving_bound: bool = True,
    draft_config: Mapping[str, object] | None = None,
) -> Dtypes:
    """Derive Dtypes from HF quantization config and TPU theoretical serving bounds."""
    tracked_cfg: Mapping[str, object] = tracker if tracker is not None else config
    text_config = _as_mapping(tracked_cfg.get("text_config")) or tracked_cfg
    scopes = (
        (text_config, tracked_cfg) if text_config is not tracked_cfg else (text_config,)
    )
    qcfg = _extract_qcfg_for_scopes(scopes)

    num_layers = _to_int(_first_non_none(scopes, "num_hidden_layers", "num_layers"))
    base_b, _, base_name = _extract_base_and_ssm_dtypes(
        text_config, tracked_cfg, has_qcfg=len(qcfg) > 0
    )
    raw_state = _extract_ssm_state_dtype(scopes)
    raw_roles = _extract_raw_role_dtypes(qcfg, base_b, base_name, num_layers=num_layers)
    if serving_bound:
        (kv_b, kv_dt, kv_src), (state_b, state_dt, state_src), diffs = (
            _apply_tpu_serving_bound_policy(
                _classify_recurrent_family(text_config, tracked_cfg),
                (raw_roles.kv_b, raw_roles.kv_dt, raw_roles.kv_explicit),
                raw_state,
                chip,
            )
        )
    else:
        kv_b = raw_roles.kv_b
        kv_dt = raw_roles.kv_dt
        kv_src = "quantization_config" if raw_roles.kv_explicit else "default"
        state_b, state_dt, state_src = raw_state
        diffs = ()

    resolved = Dtypes(
        w_dense=raw_roles.w_dense,
        w_expert=raw_roles.w_expert,
        w_aux=raw_roles.w_aux,
        kv=kv_b,
        state=state_b,
        conv=raw_roles.conv_b,
        router=raw_roles.router_b,
        lm_head=raw_roles.lm_head,
        act=raw_roles.act_mode,
        w_dense_source=raw_roles.w_dense_src,
        w_expert_source=raw_roles.w_expert_src,
        kv_source=kv_src,
        w_dense_dtype=raw_roles.w_dense_dt,
        w_expert_dtype=raw_roles.w_expert_dt,
        w_aux_dtype=raw_roles.w_aux_dt,
        kv_dtype=kv_dt,
        state_source=state_src,
        state_dtype=state_dt,
        hf_config_diffs=diffs,
        w_mtp=raw_roles.w_mtp,
        w_mtp_dtype=raw_roles.w_mtp_dtype,
        w_mtp_scope=raw_roles.w_mtp_scope,
        tied_to_dense=raw_roles.tied_to_dense,
    )
    return _apply_companion_draft_dtypes(
        resolved, draft_config=draft_config, target_scopes=scopes
    )


@dataclass(frozen=True, slots=True)
class ConfigAudit:
    """Onboarding readiness and zero-drift key audit for an HF config mapping."""

    onboarding_tier: Literal[
        "tier0_ready", "tier1_config_needed", "tier2_primitive_needed"
    ]
    model_type: str
    model_type_status: Literal["listed", "unlisted_blocked", "omitted"]
    unmapped_structural_keys: tuple[str, ...]
    ignored_non_text_keys: tuple[str, ...]
    blocking_reasons: tuple[str, ...]
    geometry: ModelGeometry | None
    dtypes: Dtypes | None
    layer_counts: LayerCounts | None
    param_counts: ParamBreakdown | None


def _collect_config_group_unmapped_keys(
    cfg_groups: Mapping[str, object],
) -> list[str]:
    """Return unmapped keys inside quantization_config.config_groups entries."""
    found: list[str] = []
    for group_name, raw_group in cfg_groups.items():
        if not isinstance(raw_group, Mapping):
            continue
        group_prefix = f"quantization_config.config_groups.{group_name}"
        found.extend(
            f"{group_prefix}.{key}"
            for key in raw_group
            if key not in _KNOWN_CONFIG_GROUP_KEYS
        )
        for scheme_key in _GROUP_SCHEME_SUBKEYS:
            scheme = raw_group.get(scheme_key)
            if not isinstance(scheme, Mapping):
                continue
            found.extend(
                f"{group_prefix}.{scheme_key}.{key}"
                for key in scheme
                if key not in _KNOWN_GROUP_SCHEME_KEYS
            )
    return found


def _collect_nested_unmapped_keys(scope: Mapping[str, object]) -> list[str]:
    """Audit keys inside quantization_config, mtp, and sparse_attention dicts."""
    qcfg = _as_mapping(scope.get("quantization_config"))
    found = [
        f"quantization_config.{key}" for key in qcfg if key not in _KNOWN_QUANT_CFG_KEYS
    ]
    found.extend(
        _collect_config_group_unmapped_keys(_as_mapping(qcfg.get("config_groups")))
    )
    nested_q = _as_mapping(qcfg.get("quantization"))
    found.extend(
        f"quantization_config.quantization.{key}"
        for key in nested_q
        if key not in _KNOWN_QUANT_CFG_KEYS
    )
    for section, known in (
        ("mtp", _KNOWN_MTP_KEYS),
        ("sparse_attention", _KNOWN_SPARSE_ATTN_KEYS),
        ("sparse_attention_config", _KNOWN_SPARSE_ATTN_KEYS),
    ):
        sub = _as_mapping(scope.get(section))
        found.extend(f"{section}.{key}" for key in sub if key not in known)
    return found


def _collect_unmapped_structural_keys(
    raw_cfg: Mapping[str, object],
    consumed: frozenset[str],
) -> tuple[str, ...]:
    """Return sorted text-config keys omitted from both value reads and benign sets."""
    raw_sub = _as_mapping(raw_cfg.get("text_config"))
    unmapped: list[str] = []
    if raw_sub:
        unmapped.extend(
            key
            for key in raw_sub
            if f"text_config.{key}" not in consumed
            and key not in BENIGN_HF_METADATA_KEYS
        )
        overlap_ignored = BENIGN_HF_METADATA_KEYS | {"model_type", "architectures"}
        for key in raw_cfg:
            if key == "text_config" or key in MULTIMODAL_KEYS:
                continue
            if key in raw_sub and raw_sub[key] is not None:
                if key not in overlap_ignored and raw_cfg[key] != raw_sub[key]:
                    unmapped.append(key)
                continue
            if key not in consumed and key not in BENIGN_HF_METADATA_KEYS:
                unmapped.append(key)
        unmapped.extend(_collect_nested_unmapped_keys(raw_sub))
        for nested_name in (
            "quantization_config",
            "mtp",
            "sparse_attention",
            "sparse_attention_config",
        ):
            if not isinstance(raw_sub.get(nested_name), Mapping):
                sub_val = raw_cfg.get(nested_name)
                if isinstance(sub_val, Mapping):
                    unmapped.extend(
                        _collect_nested_unmapped_keys({nested_name: sub_val})
                    )
    else:
        unmapped.extend(
            key
            for key in raw_cfg
            if key not in consumed
            and key not in BENIGN_HF_METADATA_KEYS
            and key not in MULTIMODAL_KEYS
        )
        unmapped.extend(_collect_nested_unmapped_keys(raw_cfg))
    return tuple(sorted(set(unmapped)))


def _resolve_model_type_status(
    model_type: str,
) -> Literal["listed", "unlisted_blocked", "omitted"]:
    """Classify config model_type registry and allowlist status."""
    if not model_type:
        return "omitted"
    if model_type in SUPPORTED_MODEL_TYPES:
        return "listed"
    return "unlisted_blocked"


@dataclass(frozen=True, slots=True)
class _TrackedExtractionOptions:
    """Optional configuration overrides for tracked HF config extraction."""

    dry_run: bool = False
    model_ref: str | None = None
    chip: ChipSpec | None = None
    serving_bound: bool = True
    draft_config: Mapping[str, object] | None = None


def _collect_one_draft_subconfig_unmapped(
    sub_name: str,
    known_keys: frozenset[str],
    text_sub: Mapping[str, object],
    root_sub: Mapping[str, object],
) -> list[str]:
    """Return unmapped or conflicting keys for one draft subconfig section."""
    unmapped = [
        f"{sub_name}.{key}"
        for key in text_sub
        if key not in known_keys and key not in BENIGN_HF_METADATA_KEYS
    ]
    for key, root_val in root_sub.items():
        if key in text_sub:
            if key not in BENIGN_HF_METADATA_KEYS and root_val != text_sub[key]:
                unmapped.append(f"{sub_name}.{key}")
            continue
        if key not in known_keys and key not in BENIGN_HF_METADATA_KEYS:
            unmapped.append(f"{sub_name}.{key}")
    return unmapped


def _collect_draft_subconfig_unmapped_keys(
    raw_draft: Mapping[str, object],
) -> tuple[str, ...]:
    """Return unmapped or conflicting keys inside dspark_config / dflash_config."""
    unmapped: list[str] = []
    raw_sub = _as_mapping(raw_draft.get("text_config"))
    for sub_name, known_keys in (
        ("dspark_config", _KNOWN_DSPARK_CONFIG_KEYS),
        ("dflash_config", _KNOWN_DFLASH_CONFIG_KEYS),
    ):
        text_sub = _as_mapping(raw_sub.get(sub_name)) if raw_sub else {}
        root_sub = _as_mapping(raw_draft.get(sub_name))
        unmapped.extend(
            _collect_one_draft_subconfig_unmapped(
                sub_name, known_keys, text_sub, root_sub
            )
        )
    return tuple(sorted(set(unmapped)))


def _run_tracked_extraction(
    raw_cfg: Mapping[str, object],
    options: _TrackedExtractionOptions | None = None,
) -> tuple[
    ModelGeometry,
    Dtypes,
    LayerCounts,
    ParamBreakdown,
    tuple[str, ...],
]:
    """Extract geometry, dtypes, counts, params, and unmapped keys under KeyTracker."""
    opts = options if options is not None else _TrackedExtractionOptions()
    tracker = KeyTracker(raw_cfg)
    raw_draft: Mapping[str, object] | None = (
        opts.draft_config.raw_data
        if isinstance(opts.draft_config, KeyTracker)
        else opts.draft_config
    )
    draft_tracker = KeyTracker(raw_draft) if raw_draft is not None else None
    geometry = (
        _from_hf_config_dry_run(tracker, draft_config=draft_tracker)
        if opts.dry_run
        else from_hf_config(
            tracker, model_ref=opts.model_ref, draft_config=draft_tracker
        )
    )
    dtypes = dtypes_from_hf_config(
        raw_cfg,
        tracker=tracker,
        chip=opts.chip,
        serving_bound=opts.serving_bound,
        draft_config=draft_tracker,
    )
    counts = count_layer_types(geometry)
    params = param_counts(geometry)
    unmapped = list(_collect_unmapped_structural_keys(raw_cfg, tracker.consumed_keys))
    if raw_draft is not None and draft_tracker is not None:
        draft_unmapped = set(
            _collect_unmapped_structural_keys(raw_draft, draft_tracker.consumed_keys)
        )
        draft_unmapped.update(_collect_draft_subconfig_unmapped_keys(raw_draft))
        unmapped.extend(f"draft_config.{item}" for item in sorted(draft_unmapped))
    return geometry, dtypes, counts, params, tuple(sorted(set(unmapped)))


def _blocked_audit(
    tier: Literal["tier1_config_needed", "tier2_primitive_needed"],
    model_type: str,
    status: Literal["listed", "unlisted_blocked", "omitted"],
    meta: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
) -> ConfigAudit:
    """Build a failed ConfigAudit with null geometry, dtypes, and param counts."""
    unmapped, ignored_non_text, reasons = meta
    return ConfigAudit(
        onboarding_tier=tier,
        model_type=model_type,
        model_type_status=status,
        unmapped_structural_keys=unmapped,
        ignored_non_text_keys=ignored_non_text,
        blocking_reasons=reasons,
        geometry=None,
        dtypes=None,
        layer_counts=None,
        param_counts=None,
    )


def _extract_audit_scope(
    config: Mapping[str, object],
) -> tuple[Mapping[str, object], str, tuple[str, ...]]:
    """Unwrap KeyTracker and return (raw_cfg, model_type, ignored_non_text)."""
    raw_cfg: Mapping[str, object] = (
        config.raw_data if isinstance(config, KeyTracker) else config
    )
    raw_sub = _as_mapping(raw_cfg.get("text_config"))
    raw_text_cfg = raw_sub if raw_sub else raw_cfg
    scopes = (raw_text_cfg, raw_cfg) if raw_text_cfg is not raw_cfg else (raw_text_cfg,)
    model_type = str(_first_non_none(scopes, "model_type") or "").strip().lower()
    ignored_non_text = tuple(sorted(k for k in raw_cfg if k in MULTIMODAL_KEYS))
    return raw_cfg, model_type, ignored_non_text


def _dry_run_blocked_audit(
    audit_scope: tuple[Mapping[str, object], str, tuple[str, ...]],
    gate_reason: str,
    *,
    chip: ChipSpec | None = None,
    serving_bound: bool = True,
    draft_config: Mapping[str, object] | None = None,
) -> ConfigAudit:
    """Run private dry-run key audit on a blocked config without unlocking tier0."""
    raw_cfg, model_type, ignored_non_text = audit_scope
    reasons = [gate_reason]
    unmapped: tuple[str, ...] = ()
    tier: Literal["tier1_config_needed", "tier2_primitive_needed"] = (
        "tier1_config_needed"
    )
    try:
        _, _, _, _, unmapped = _run_tracked_extraction(
            raw_cfg,
            _TrackedExtractionOptions(
                dry_run=True,
                chip=chip,
                serving_bound=serving_bound,
                draft_config=draft_config,
            ),
        )
    except UnsupportedArchitectureError as dry_exc:
        reasons.append(str(dry_exc))
        tier = "tier2_primitive_needed"
    except (ValueError, TypeError, KeyError) as dry_exc:
        reasons.append(str(dry_exc))
    status = _resolve_model_type_status(model_type)
    return _blocked_audit(
        tier, model_type, status, (unmapped, ignored_non_text, tuple(reasons))
    )


def _finalize_tracked_audit(
    audit_scope: tuple[Mapping[str, object], str, tuple[str, ...]],
    model_ref: str | None,
    *,
    chip: ChipSpec | None = None,
    serving_bound: bool = True,
    draft_config: Mapping[str, object] | None = None,
) -> ConfigAudit:
    """Run tracked extraction and require zero unmapped keys for tier0_ready."""
    raw_cfg, model_type, ignored_non_text = audit_scope
    model_type_status = _resolve_model_type_status(model_type)
    try:
        geometry, dtypes, counts, params, unmapped = _run_tracked_extraction(
            raw_cfg,
            _TrackedExtractionOptions(
                model_ref=model_ref,
                chip=chip,
                serving_bound=serving_bound,
                draft_config=draft_config,
            ),
        )
    except UnsupportedArchitectureError as exc:
        return _blocked_audit(
            "tier2_primitive_needed",
            model_type,
            model_type_status,
            ((), ignored_non_text, (str(exc),)),
        )
    except KeyError as exc:
        return _blocked_audit(
            "tier1_config_needed",
            model_type,
            model_type_status,
            ((), ignored_non_text, (f"Missing required config field: {exc}",)),
        )
    except (ValueError, TypeError) as exc:
        return _blocked_audit(
            "tier1_config_needed",
            model_type,
            model_type_status,
            ((), ignored_non_text, (str(exc),)),
        )
    if unmapped:
        return _blocked_audit(
            "tier1_config_needed",
            model_type,
            model_type_status,
            (
                unmapped,
                ignored_non_text,
                (f"Unmapped structural keys require review: {list(unmapped)!r}",),
            ),
        )
    return ConfigAudit(
        onboarding_tier="tier0_ready",
        model_type=model_type,
        model_type_status=model_type_status,
        unmapped_structural_keys=(),
        ignored_non_text_keys=ignored_non_text,
        blocking_reasons=(),
        geometry=geometry,
        dtypes=dtypes,
        layer_counts=counts,
        param_counts=params,
    )


def _require_strict_int(
    value: object,
    field_name: str,
    *,
    min_value: int = 1,
) -> int:
    """Validate that a JSON field is a strict non-bool int >= min_value."""
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        msg = f"Invalid {field_name}: expected int >= {min_value}, got {value!r}"
        raise ValueError(msg)
    return value


def _require_positive_scale_bytes(value: object, field_name: str) -> None:
    """Validate an optional scale_bytes value as a finite positive number."""
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        msg = f"Invalid {field_name}: expected finite positive number, got {value!r}"
        raise ValueError(msg)


def _require_str_sequence(value: object, field_name: str) -> tuple[str, ...]:
    """Validate that a JSON field is a non-string sequence of strings."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        msg = f"Invalid {field_name}: expected sequence of strings, got {value!r}"
        raise TypeError(msg)
    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            msg = f"Invalid {field_name} entry: expected str, got {item!r}"
            raise TypeError(msg)
        items.append(item)
    return tuple(items)


def _validate_quant_identifier(
    value: object,
    field_name: str,
    allowed: frozenset[str],
    *,
    allow_compound: bool = False,
) -> None:
    """Validate a string quantization identifier against a supported allowlist."""
    if not isinstance(value, str) or not value.strip():
        msg = f"Invalid quantization_config {field_name} {value!r}; fails closed"
        raise ValueError(msg)
    norm = value.strip().lower()
    if norm in allowed:
        return
    if allow_compound:
        parts = [tok for tok in re.split(r"[_-]+", norm) if tok]
        has_priced_boundary = bool(parts) and (
            parts[0] in _COMPOUND_QUANT_TOKENS or parts[-1] in _COMPOUND_QUANT_TOKENS
        )
        if has_priced_boundary and not any(
            part in _REJECTED_COMPOUND_PARTS for part in parts
        ):
            return
    msg = f"Unsupported quantization_config {field_name} {value!r}; fails closed"
    raise ValueError(msg)


def _validate_group_size_field(
    value: object,
    field_name: str,
    *,
    bits_val: int | None,
) -> int:
    """Validate group_size >= 1, or -1 for per-channel 8-bit quantization."""
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"Invalid {field_name}: expected int >= 1, got {value!r}"
        raise TypeError(msg)
    if value == -1 and bits_val == EIGHT_BITS:
        return value
    return _require_strict_int(value, field_name)


def _validate_group_scheme_mapping(
    scheme_raw: object,
    prefix: str,
    *,
    require_supported_bits: bool = False,
) -> None:
    """Validate types and scheme identifiers inside one config_groups sub-mapping."""
    if not isinstance(scheme_raw, Mapping):
        msg = (
            f"Invalid {prefix}: expected a mapping object, "
            f"got {type(scheme_raw).__name__}"
        )
        raise TypeError(msg)
    raw_bits = scheme_raw.get("num_bits")
    num_bits = (
        _require_strict_int(raw_bits, f"{prefix}.num_bits")
        if raw_bits is not None
        else None
    )
    if (
        require_supported_bits
        and num_bits is not None
        and num_bits not in (FOUR_BITS, EIGHT_BITS, SIXTEEN_BITS)
    ):
        msg = f"Unsupported {prefix}.num_bits {num_bits!r}; fails closed"
        raise ValueError(msg)
    if scheme_raw.get("group_size") is not None:
        _validate_group_size_field(
            scheme_raw["group_size"], f"{prefix}.group_size", bits_val=num_bits
        )
    _require_positive_scale_bytes(
        scheme_raw.get("scale_bytes"), f"{prefix}.scale_bytes"
    )
    if scheme_raw.get("format") is not None:
        _validate_quant_identifier(
            scheme_raw["format"],
            f"{prefix}.format",
            _AUDIT_SUPPORTED_QUANT_FORMATS,
            allow_compound=True,
        )
    if scheme_raw.get("quant_algo") is not None:
        _validate_quant_identifier(
            scheme_raw["quant_algo"],
            f"{prefix}.quant_algo",
            _AUDIT_SUPPORTED_QUANT_ALGOS,
            allow_compound=True,
        )


def _validate_config_groups_mapping(cfg_groups: object) -> None:
    """Validate quantization_config.config_groups structure and nested fields."""
    if not isinstance(cfg_groups, Mapping):
        msg = (
            "Invalid quantization_config.config_groups: expected a mapping object, "
            f"got {type(cfg_groups).__name__}"
        )
        raise TypeError(msg)
    for group_name, raw_group in cfg_groups.items():
        grp_prefix = f"config_groups.{group_name}"
        if not isinstance(raw_group, Mapping):
            msg = (
                f"Invalid {grp_prefix}: expected a mapping object, "
                f"got {type(raw_group).__name__}"
            )
            raise TypeError(msg)
        if raw_group.get("targets") is not None:
            _require_str_sequence(raw_group["targets"], f"{grp_prefix}.targets")
        if raw_group.get("format") is not None:
            _validate_quant_identifier(
                raw_group["format"],
                f"{grp_prefix}.format",
                _AUDIT_SUPPORTED_QUANT_FORMATS,
                allow_compound=True,
            )
        if raw_group.get("quant_algo") is not None:
            _validate_quant_identifier(
                raw_group["quant_algo"],
                f"{grp_prefix}.quant_algo",
                _AUDIT_SUPPORTED_QUANT_ALGOS,
                allow_compound=True,
            )
        for scheme_key in _GROUP_SCHEME_SUBKEYS:
            if raw_group.get(scheme_key) is not None:
                _validate_group_scheme_mapping(
                    raw_group[scheme_key],
                    f"{grp_prefix}.{scheme_key}",
                    require_supported_bits=scheme_key
                    in ("weights", "input_activations"),
                )


def _validate_quant_block_and_bits(qcfg: Mapping[str, object]) -> None:
    """Validate weight_block_size, bits, group_size, and scale_bytes types."""
    raw_wbs = qcfg.get("weight_block_size")
    if raw_wbs is not None:
        if (
            isinstance(raw_wbs, (str, bytes))
            or not isinstance(raw_wbs, Sequence)
            or len(raw_wbs) != WEIGHT_BLOCK_DIM_LEN
        ):
            msg = (
                "Invalid quantization_config.weight_block_size: "
                f"expected 2-element int sequence, got {raw_wbs!r}"
            )
            raise ValueError(msg)
        for idx, dim_val in enumerate(raw_wbs):
            _require_strict_int(
                dim_val, f"quantization_config.weight_block_size[{idx}]"
            )
    bits_val: int | None = None
    if qcfg.get("bits") is not None:
        bits_val = _require_strict_int(qcfg["bits"], "quantization_config.bits")
        if bits_val not in (FOUR_BITS, EIGHT_BITS, SIXTEEN_BITS):
            msg = f"Unsupported quantization_config bits {bits_val!r}; fails closed"
            raise ValueError(msg)
    if qcfg.get("group_size") is not None:
        _validate_group_size_field(
            qcfg["group_size"], "quantization_config.group_size", bits_val=bits_val
        )
    _require_positive_scale_bytes(
        qcfg.get("scale_bytes"), "quantization_config.scale_bytes"
    )


_HOST_TABLE_CONVERT_TOKENS: frozenset[str] = frozenset(
    {"ple", "ple_embedding", "ngram_embedding", "engram"}
)
_DISALLOWED_CONVERT_TOKENS: frozenset[str] = frozenset(
    {"self_attn", "linear_attn", "attn", "mlp", "experts", "lm_head", "embed_tokens"}
)


def _is_host_table_convert_entry(pattern: str) -> bool:
    """Return True if a modules_to_convert entry targets a host-table component."""
    parts = [part.strip().lower() for part in pattern.split(".") if part.strip()]
    if not parts or any(part in _DISALLOWED_CONVERT_TOKENS for part in parts):
        return False
    return any(part in _HOST_TABLE_CONVERT_TOKENS for part in parts)


def _validate_modules_to_convert(entries: tuple[str, ...]) -> None:
    """Accept host-table modules_to_convert entries; fail closed otherwise."""
    bad_entries = [
        entry for entry in entries if not _is_host_table_convert_entry(entry)
    ]
    if bad_entries:
        msg = (
            "quantization_config.modules_to_convert is only supported for "
            f"host-table components, got {bad_entries!r}"
        )
        raise ValueError(msg)


def _validate_quant_scalar_fields(qcfg: Mapping[str, object]) -> None:
    """Validate structural types of quantization_config scalar and list fields."""
    for list_key in (
        "modules_to_not_convert",
        "modules_to_convert",
        "ignore",
        "ignored_layers",
    ):
        if qcfg.get(list_key) is None:
            continue
        entries = _require_str_sequence(
            qcfg[list_key], f"quantization_config.{list_key}"
        )
        if list_key == "modules_to_convert":
            _validate_modules_to_convert(entries)
    _validate_quant_block_and_bits(qcfg)
    for kv_key in ("kv_cache_scheme", "kv_cache_dtype", "kv_cache_quant_algo"):
        kv_val = qcfg.get(kv_key)
        if kv_val is not None and not isinstance(kv_val, (str, Mapping)):
            msg = (
                f"Invalid quantization_config.{kv_key}: expected str or mapping, "
                f"got {type(kv_val).__name__}"
            )
            raise TypeError(msg)


_QUANT_FAMILY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nvfp4", ("nvfp4",)),
    ("mxfp4", ("mxfp4",)),
    ("mxfp8", ("mxfp8",)),
    ("fp8", ("fp8", "float8", "float-quantized")),
    ("4bit", ("int4", "w4", "fp4", "pack-quantized", "awq", "gptq")),
    ("8bit", ("int8", "w8")),
    ("int", ("int-quantized",)),
)


def _quant_format_family(token: str) -> str | None:
    """Classify a quant algo or format token into its precision family."""
    norm = token.strip().lower()
    if not norm:
        return None
    if norm in _HIGH_PREC_ALGO_BYTES:
        return "high_prec"
    for family, substrings in _QUANT_FAMILY_PATTERNS:
        if any(part in norm for part in substrings):
            return family
    return None


def _validate_moe_quant_pair_consistency(
    moe_algo: str,
    moe_fmt: str,
) -> None:
    """Fail closed when moe_quant_algo and moe_quant_format conflict."""
    algo_fam = _quant_format_family(moe_algo)
    fmt_fam = _quant_format_family(moe_fmt)
    if algo_fam is not None and fmt_fam is not None and algo_fam != fmt_fam:
        msg = (
            "Contradictory quantization_config moe_quant_algo="
            f"{moe_algo!r} and moe_quant_format={moe_fmt!r}"
        )
        raise ValueError(msg)


def _validate_scale_fmt(qcfg: Mapping[str, object]) -> None:
    """Validate optional scale_fmt token and UE8M0 block/scale constraints."""
    raw_scale_fmt = qcfg.get("scale_fmt")
    if raw_scale_fmt is None:
        return
    _validate_quant_identifier(
        raw_scale_fmt, "scale_fmt", _SUPPORTED_SCALE_FMTS, allow_compound=False
    )
    if isinstance(raw_scale_fmt, str) and raw_scale_fmt.strip().lower() == "ue8m0":
        if qcfg.get("weight_block_size") is None:
            msg = "quantization_config scale_fmt='ue8m0' requires weight_block_size"
            raise ValueError(msg)
        raw_scale_bytes = qcfg.get("scale_bytes")
        if (
            isinstance(raw_scale_bytes, (int, float))
            and not isinstance(raw_scale_bytes, bool)
            and float(raw_scale_bytes) != FP8_BYTES
        ):
            msg = (
                "Conflicting quantization_config scale_fmt='ue8m0' and "
                f"scale_bytes={raw_scale_bytes!r}"
            )
            raise ValueError(msg)


def _validate_quant_config_mapping(
    qcfg: Mapping[str, object],
    *,
    allow_empty_indicators: bool = False,
) -> bool:
    """Validate quantization_config types, scheme fields, and return indicator_seen."""
    _validate_quant_scalar_fields(qcfg)
    _validate_scale_fmt(qcfg)
    if qcfg.get("config_groups") is not None:
        _validate_config_groups_mapping(qcfg["config_groups"])
    for key, allowed, allow_compound in (
        ("quant_method", _AUDIT_SUPPORTED_QUANT_METHODS, True),
        ("quant_algo", _AUDIT_SUPPORTED_QUANT_ALGOS, True),
        ("algo", _AUDIT_SUPPORTED_QUANT_ALGOS, True),
        ("scheme", _AUDIT_SUPPORTED_QUANT_ALGOS, True),
        ("moe_quant_algo", _AUDIT_SUPPORTED_MOE_QUANT_ALGOS, True),
        ("moe_quant_format", _AUDIT_SUPPORTED_QUANT_FORMATS, True),
        ("format", _AUDIT_SUPPORTED_QUANT_FORMATS, True),
        ("fmt", _SUPPORTED_QUANT_FMTS, False),
    ):
        if qcfg.get(key) is not None:
            _validate_quant_identifier(
                qcfg[key], key, allowed, allow_compound=allow_compound
            )
    if (
        qcfg.get("moe_quant_algo") is not None
        and qcfg.get("moe_quant_format") is not None
    ):
        _validate_moe_quant_pair_consistency(
            str(qcfg["moe_quant_algo"]),
            str(qcfg["moe_quant_format"]),
        )
    nested_indicator_seen = False
    nested_q = qcfg.get("quantization")
    if nested_q is not None:
        if not isinstance(nested_q, Mapping):
            msg = (
                "Invalid quantization_config.quantization: expected a mapping object, "
                f"got {type(nested_q).__name__}"
            )
            raise TypeError(msg)
        nested_indicator_seen = _validate_quant_config_mapping(
            nested_q, allow_empty_indicators=True
        )
    indicator_seen = (
        any(qcfg.get(key) is not None for key in _QUANT_SCHEME_INDICATOR_KEYS)
        or nested_indicator_seen
    )
    if not allow_empty_indicators and qcfg and not indicator_seen:
        msg = (
            "Non-empty quantization_config must declare quant_method, "
            "quant_algo, format, scheme, bits, config_groups, or kv_cache_scheme"
        )
        raise ValueError(msg)
    return indicator_seen


def _validate_mtp_mapping(mtp_cfg: Mapping[str, object]) -> None:
    """Validate field types inside an HF config ``mtp`` sub-mapping."""
    for int_key in (
        "num_hidden_layers",
        "mtp_num_hidden_layers",
        "num_nextn_predict_layers",
        "intermediate_size",
    ):
        if mtp_cfg.get(int_key) is not None:
            _require_strict_int(mtp_cfg[int_key], f"mtp.{int_key}", min_value=0)
    dedicated = mtp_cfg.get("use_dedicated_embeddings")
    if dedicated is not None and not isinstance(dedicated, bool):
        msg = (
            "Invalid mtp.use_dedicated_embeddings: expected bool, "
            f"got {type(dedicated).__name__}"
        )
        raise TypeError(msg)
    if mtp_cfg.get("layer_types") is not None:
        _require_str_sequence(mtp_cfg["layer_types"], "mtp.layer_types")


def _validate_scope_structural_types(scope: Mapping[str, object]) -> None:
    """Validate model_type, architectures, rope_scaling, sparse_attention, and mtp."""
    if scope.get("model_type") is not None and not isinstance(scope["model_type"], str):
        msg = (
            "Invalid model_type: expected str, "
            f"got {type(scope['model_type']).__name__}"
        )
        raise TypeError(msg)
    if scope.get("architectures") is not None:
        _require_str_sequence(scope["architectures"], "architectures")
    for map_key in (
        "rope_scaling",
        "sparse_attention",
        "sparse_attention_config",
        "mtp",
    ):
        val = scope.get(map_key)
        if val is not None and not isinstance(val, Mapping):
            msg = (
                f"Invalid {map_key}: expected a mapping object, "
                f"got {type(val).__name__}"
            )
            raise TypeError(msg)
    mtp_cfg = scope.get("mtp")
    if isinstance(mtp_cfg, Mapping):
        _validate_mtp_mapping(mtp_cfg)


def _audit_validate_structural_types(raw_cfg: Mapping[str, object]) -> str | None:
    """Validate strict JSON container types on optional structural config fields."""
    raw_sub = _as_mapping(raw_cfg.get("text_config"))
    scopes = (raw_sub, raw_cfg) if raw_sub else (raw_cfg,)
    try:
        for scope in scopes:
            _validate_scope_structural_types(scope)
    except (ValueError, TypeError) as exc:
        return str(exc)
    return None


def _audit_validate_quant_config(raw_cfg: Mapping[str, object]) -> str | None:
    """Validate quantization_config mapping, types, and scheme fields for audits."""
    raw_sub = _as_mapping(raw_cfg.get("text_config"))
    raw_qcfg: object = raw_sub.get("quantization_config") if raw_sub else None
    if raw_qcfg is None:
        raw_qcfg = raw_cfg.get("quantization_config")
    if raw_qcfg is None:
        return None
    if not isinstance(raw_qcfg, Mapping):
        return (
            "Invalid quantization_config: expected a mapping object, "
            f"got {type(raw_qcfg).__name__}"
        )
    try:
        _validate_quant_config_mapping(_merge_nested_quant_config(raw_qcfg))
    except (ValueError, TypeError) as exc:
        return str(exc)
    return None


def audit_hf_config(
    config: Mapping[str, object],
    *,
    model_ref: str | None = None,
    chip: ChipSpec | None = None,
    serving_bound: bool = True,
    draft_config: Mapping[str, object] | None = None,
) -> ConfigAudit:
    """Audit HF config onboarding readiness, key coverage, and parameter counts."""
    audit_scope = _extract_audit_scope(config)
    raw_cfg, model_type, ignored_non_text = audit_scope
    struct_reason = _audit_validate_structural_types(raw_cfg)
    if struct_reason is not None:
        return _blocked_audit(
            "tier1_config_needed",
            model_type,
            _resolve_model_type_status(model_type),
            ((), ignored_non_text, (struct_reason,)),
        )
    try:
        _validate_structural_support(raw_cfg)
    except UnsupportedArchitectureError as exc:
        reasons = [str(exc)]
        if model_type and model_type not in SUPPORTED_MODEL_TYPES:
            reasons.insert(
                0,
                f"Unrecognized or unsupported model_type {model_type!r}; fails closed",
            )
        return _blocked_audit(
            "tier2_primitive_needed",
            model_type,
            _resolve_model_type_status(model_type),
            ((), ignored_non_text, tuple(reasons)),
        )
    except (ValueError, TypeError) as exc:
        return _blocked_audit(
            "tier1_config_needed",
            model_type,
            _resolve_model_type_status(model_type),
            ((), ignored_non_text, (str(exc),)),
        )
    try:
        resolve_model_identity(raw_cfg, model_ref=model_ref)
    except UnsupportedArchitectureError as gate_exc:
        return _dry_run_blocked_audit(
            audit_scope,
            str(gate_exc),
            chip=chip,
            serving_bound=serving_bound,
            draft_config=draft_config,
        )
    quant_reason = _audit_validate_quant_config(raw_cfg)
    if quant_reason is not None:
        return _blocked_audit(
            "tier1_config_needed",
            model_type,
            _resolve_model_type_status(model_type),
            ((), ignored_non_text, (quant_reason,)),
        )
    return _finalize_tracked_audit(
        audit_scope,
        model_ref,
        chip=chip,
        serving_bound=serving_bound,
        draft_config=draft_config,
    )
