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
"""Generate baselines/perf/v7x/roofline_targets.json from vllm_torchtpu.roofline."""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import json
import math
import re
import shlex
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vllm_torchtpu.roofline import (  # noqa: E402
    CHIPS,
    ChipSpec,
    Dtypes,
    FloorOptions,
    ModelGeometry,
    Parallel,
    ServingRequest,
    SliceTopology,
    StepShape,
    count_layer_types,
    dtypes_from_hf_config,
    from_hf_config,
    pass_costs,
    plan,
    step_floor,
    topologies_for_chip,
)
from vllm_torchtpu.roofline.constants import (  # noqa: E402
    KV_DTYPE_BYTES,
    UNIT_GIBI,
    UNIT_MILLIS_PER_SECOND,
)

_BENCHMARKING_DIR = Path(__file__).resolve().parent
_CONFIGS_DIR = _BENCHMARKING_DIR / "configs"
_FIXTURES_DIR = _REPO_ROOT / "tests" / "roofline" / "fixtures"
_DEFAULT_OUTPUT = (
    _BENCHMARKING_DIR / "baselines" / "perf" / "v7x" / ("roofline_targets.json")
)

# Configs modeled in v7x roofline_targets.json, in display order.
_MODELED_CONFIG_NAMES: tuple[str, ...] = (
    "qwen3.5-397b-fp8-tp1-dp8-ep",
    "qwen3.5-397b-fp8-tp2-dp4-ep",
    "qwen3.5-397b-fp8-tp8-dp1-ep",
    "glm-5.2-fp8-dp16-ep",
)

# Checked-in configs explicitly excluded from vllm_torchtpu.roofline targets.
_NOT_MODELED_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "qwen3.5-397b-fp8-mtp",
        "speculative_decoding_not_modeled",
        "Checked-in repo config scripts/vllm/benchmarking/configs/"
        "qwen3.5-397b-fp8-mtp.sh enables MTP speculative decoding.",
    ),
    (
        "gemma-4-31b-it-mtp",
        "speculative_decoding_not_modeled",
        "Checked-in repo config scripts/vllm/benchmarking/configs/"
        "gemma-4-31b-it-mtp.sh enables MTP speculative decoding.",
    ),
    (
        "llama-3.3-70b-eagle3",
        "speculative_decoding_not_modeled",
        "Checked-in repo config scripts/vllm/benchmarking/configs/"
        "llama-3.3-70b-eagle3.sh enables EAGLE-3 speculative decoding.",
    ),
    (
        "llama-3-8b-ngram",
        "speculative_decoding_not_modeled",
        "Checked-in repo config scripts/vllm/benchmarking/configs/"
        "llama-3-8b-ngram.sh enables ngram speculative decoding.",
    ),
    (
        "qwen3-0.6b-ngram",
        "speculative_decoding_not_modeled",
        "Checked-in repo config scripts/vllm/benchmarking/configs/"
        "qwen3-0.6b-ngram.sh enables ngram speculative decoding.",
    ),
    (
        "qwen3-4b-dflash",
        "speculative_decoding_not_modeled",
        "Checked-in repo config scripts/vllm/benchmarking/configs/"
        "qwen3-4b-dflash.sh enables DFlash speculative decoding.",
    ),
    (
        "qwen3-4b-dspark",
        "speculative_decoding_not_modeled",
        "Checked-in repo config scripts/vllm/benchmarking/configs/"
        "qwen3-4b-dspark.sh enables DSpark speculative decoding.",
    ),
    (
        "qwen3.5-35b-fp8-dflash",
        "speculative_decoding_not_modeled",
        "Checked-in repo config scripts/vllm/benchmarking/configs/"
        "qwen3.5-35b-fp8-dflash.sh enables DFlash speculative decoding.",
    ),
    (
        "kimi-k3-tp32-ep",
        "model_not_modeled",
        "Checked-in repo config scripts/vllm/benchmarking/configs/"
        "kimi-k3-tp32-ep.sh serves moonshotai/Kimi-K3, which is not yet in "
        "vllm_torchtpu.roofline.SUPPORTED_MODELS.",
    ),
    (
        "kimi-k3-tp8-dp4-ep-1p1d",
        "disaggregated_pd_kv_transfer_not_modeled",
        "Checked-in repo config scripts/vllm/benchmarking/configs/"
        "kimi-k3-tp8-dp4-ep-1p1d.sh runs 1P1D disaggregated serving.",
    ),
    (
        "kimi-k3-tp8-dp4-ep-agentx",
        "disaggregated_pd_kv_transfer_not_modeled",
        "Checked-in repo config scripts/vllm/benchmarking/configs/"
        "kimi-k3-tp8-dp4-ep-agentx.sh runs 1P1D disaggregated AgentX serving.",
    ),
)

_DEFAULT_GQA_BLOCK_SIZE = 256
_DEFAULT_MLA_BLOCK_SIZE = 1024
_SATURATING_MOE_BATCH = 100_000
_VAR_ASSIGN_RE = re.compile(r"^(?:export\s+)?([A-Z][A-Z0-9_]*)=(.*)$")
_SHELL_DEFAULT_RE = re.compile(r"^\$\{[A-Z][A-Z0-9_]*:-([^}]*)\}$")
_EXTRA_SERVE_PREFIX_RE = re.compile(r"^\$\{EXTRA_SERVE_ARGS:\+\$EXTRA_SERVE_ARGS \}")


@dataclasses.dataclass(frozen=True)
class BenchmarkConfig:
    """Parsed benchmark grid and parallelism settings from a config shell script."""

    name: str
    model: str
    tp: int
    dp: int
    enable_ep: bool
    isl_osl_configs: tuple[tuple[int, int], ...]
    concurrency_options: tuple[int, ...]
    kv_cache_dtype: str
    random_range_ratio: float
    range_ratio_style: str
    block_size: int | None

    @property
    def num_devices(self) -> int:
        return self.tp * self.dp

    @property
    def ep(self) -> int:
        return self.num_devices if self.enable_ep else 1

    @property
    def expected_cell_keys(self) -> tuple[str, ...]:
        return tuple(
            f"isl{isl}_osl{osl}_c{concurrency}"
            for isl, osl in self.isl_osl_configs
            for concurrency in self.concurrency_options
        )


def _unquote_shell_value(raw: str) -> str:
    """Unquote a simple single-line shell assignment value."""
    text = raw.strip()
    if not text:
        return ""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        inner = text[1:-1]
    else:
        inner = text.split("#", 1)[0].strip()
    match = _SHELL_DEFAULT_RE.match(inner)
    if match:
        return match.group(1)
    return inner


def _parse_block_size(extra_serve_args: str) -> int | None:
    """Extract `--block-size <N>` from `EXTRA_SERVE_ARGS` if present."""
    cleaned = _EXTRA_SERVE_PREFIX_RE.sub("", extra_serve_args).strip()
    if not cleaned:
        return None
    tokens = shlex.split(cleaned)
    for idx, token in enumerate(tokens):
        if token == "--block-size" and idx + 1 < len(tokens):
            return int(tokens[idx + 1])
        if token.startswith("--block-size="):
            return int(token.split("=", 1)[1])
    return None


def parse_benchmark_config(path: Path) -> BenchmarkConfig:
    """Parse parallelism, workload grid, and KV settings from a config `.sh` file."""
    env: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _VAR_ASSIGN_RE.match(stripped)
        if not match:
            continue
        key, raw_val = match.groups()
        env[key] = _unquote_shell_value(raw_val)

    isl_osl_pairs: list[tuple[int, int]] = []
    for item in env.get("ISL_OSL_CONFIGS", "").split():
        isl_str, osl_str = item.split(":", 1)
        isl_osl_pairs.append((int(isl_str), int(osl_str)))

    concurrencies = tuple(
        int(tok) for tok in env.get("CONCURRENCY_OPTIONS", "").split()
    )
    if not isl_osl_pairs:
        raise ValueError(f"{path}: missing ISL_OSL_CONFIGS")
    if not concurrencies:
        raise ValueError(f"{path}: missing CONCURRENCY_OPTIONS")

    ratio_raw = env.get("RANDOM_RANGE_RATIO", "0.0")
    return BenchmarkConfig(
        name=path.stem,
        model=env["MODEL"],
        tp=int(env.get("TENSOR_PARALLELISM", "1")),
        dp=int(env.get("DATA_PARALLELISM", "1")),
        enable_ep=env.get("ENABLE_EP", "false").lower() == "true",
        isl_osl_configs=tuple(isl_osl_pairs),
        concurrency_options=concurrencies,
        kv_cache_dtype=(env.get("KV_CACHE_DTYPE") or "fp8").lower(),
        random_range_ratio=float(ratio_raw) if ratio_raw else 0.0,
        range_ratio_style=env.get("RANGE_RATIO_STYLE", "").lower(),
        block_size=_parse_block_size(env.get("EXTRA_SERVE_ARGS", "")),
    )


def _normalize_kv_dtype_name(raw_dtype: str) -> str:
    """Map vLLM KV_CACHE_DTYPE flag values to roofline KV_DTYPE_BYTES keys."""
    norm = raw_dtype.strip().lower()
    if norm in ("", "auto", "bfloat16", "bf16"):
        return "bf16"
    if norm in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        return "fp8"
    if norm in KV_DTYPE_BYTES:
        return norm
    raise ValueError(f"Unsupported KV cache dtype: {raw_dtype!r}")


def _jax_kv_dtype(kv_dtype: str) -> Any:
    """Return the JAX scalar dtype corresponding to a KV cache dtype string."""
    import jax.numpy as jnp

    mapping: dict[str, Any] = {
        "bf16": jnp.bfloat16,
        "bfloat16": jnp.bfloat16,
        "fp8": jnp.float8_e4m3fn,
        "fp8_e4m3": jnp.float8_e4m3fn,
        "fp8_e5m2": jnp.float8_e5m2,
        "int8": jnp.int8,
    }
    norm = kv_dtype.strip().lower()
    if norm not in mapping:
        raise ValueError(f"Unsupported KV cache dtype for page sizing: {kv_dtype!r}")
    return mapping[norm]


def _normalize_backend_kv_dtype(raw_dtype: str) -> str:
    """Normalize KV cache dtype strings for PallasAttentionBackend lookup."""
    norm = raw_dtype.strip().lower()
    if norm in ("", "auto", "bf16", "bfloat16"):
        return "bfloat16"
    return norm


def _pallas_kv_page_size_bytes(
    kind: str,
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    cache_dtype_str: str,
) -> int:
    """Return one Pallas KV-cache page size in bytes including layout padding.

    Delegates directly to `PallasAttentionBackend.get_kv_cache_page_size_bytes`,
    `PallasMLAttentionBackend.get_kv_cache_page_size_bytes`,
    `PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes`, or
    `VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes` when the
    runtime modules (`torch`, `torch_tpu`, and `vllm`) are importable, and
    otherwise invokes the exact kernel layout sizing those backends wrap.
    """
    backend_dtype = _normalize_backend_kv_dtype(cache_dtype_str)
    try:
        from vllm_torchtpu.layers.adapter.attention import (
            PallasAttentionBackend,
            PallasMLAttentionBackend,
            VllmTPUDeepseekV32IndexerBackend,
        )
    except ModuleNotFoundError as exc:
        top_pkg = exc.name.split(".", 1)[0] if exc.name else ""
        if top_pkg not in ("torch", "torch_tpu", "vllm"):
            raise
        return _kernel_kv_page_size_bytes(
            kind,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            cache_dtype_str=backend_dtype,
        )

    if kind == "gqa":
        return int(
            PallasAttentionBackend.get_kv_cache_page_size_bytes(
                block_size, num_kv_heads, head_size, backend_dtype
            )
        )
    if kind == "mla":
        return int(
            PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
                block_size, num_kv_heads, head_size, backend_dtype
            )
        )
    if kind == "sparse_mla":
        return int(
            PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes(
                block_size, head_size, backend_dtype
            )
        )
    if kind == "indexer":
        return int(
            VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes(
                block_size, num_kv_heads, head_size, "auto"
            )
        )
    raise ValueError(f"Unknown KV cache kind: {kind!r}")


def _align_to(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _xla_unpadded_word_rows(rows: int) -> bool:
    return rows > 0 and (rows % 8 == 0 or (rows < 8 and (rows & (rows - 1)) == 0))


def _sparse_mla_kv_page_size_bytes_cpu(
    block_size: int,
    head_size: int,
    jax_dtype: Any,
) -> int:
    """CPU-safe equivalent of `get_sparse_kv_cache_page_size_bytes`."""
    import jax

    from vllm_torchtpu import envs

    word_bytes = 4
    tile_lane_bytes = 128
    sc_rope_align_bytes = 16 * word_bytes
    rope_dim = 64
    itemsize_bits = jax.dtypes.itemsize_bits(jax_dtype)
    expected_bits = 8
    if itemsize_bits != expected_bits:
        msg = (
            "Sparse MLA KV cache page sizing supports 8-bit dtypes only, "
            f"got {jax_dtype!r} ({itemsize_bits} bits)"
        )
        raise ValueError(msg)
    kv_packing = 32 // itemsize_bits
    packed_page_size = _align_to(block_size, kv_packing) // kv_packing
    page_size = packed_page_size * kv_packing

    specs = (
        ("nope", envs.TPU_SPARSE_MLA_NOPE_LAYOUT, head_size - rope_dim),
        ("rope", envs.TPU_SPARSE_MLA_ROPE_LAYOUT, rope_dim),
    )
    total_bytes = 0
    for cache_type, layout, unpadded_head_dim in specs:
        aligned_head_dim = _align_to(unpadded_head_dim, tile_lane_bytes)
        if cache_type == "rope" and layout == "sparsecore":
            row_bytes = word_bytes * tile_lane_bytes
            sc_head_dim = _align_to(unpadded_head_dim, sc_rope_align_bytes)
            if (
                0 < sc_head_dim <= tile_lane_bytes
                and row_bytes % sc_head_dim == 0
                and page_size % (row_bytes // sc_head_dim) == 0
                and _xla_unpadded_word_rows(page_size // (row_bytes // sc_head_dim))
            ):
                aligned_head_dim = sc_head_dim
        if cache_type == "nope":
            if layout == "tensorcore":
                shape = (
                    1,
                    page_size,
                    aligned_head_dim // tile_lane_bytes,
                    tile_lane_bytes,
                )
                elem_bytes = 1
            else:
                shape = (1, page_size, aligned_head_dim // word_bytes)
                elem_bytes = 4
        else:
            if layout == "tensorcore":
                shape = (1, page_size // kv_packing, kv_packing, aligned_head_dim)
                elem_bytes = 1
            else:
                tokens_per_row = (word_bytes * tile_lane_bytes) // aligned_head_dim
                shape = (1, page_size // tokens_per_row, tile_lane_bytes)
                elem_bytes = 4
        total_bytes += math.prod(shape) * elem_bytes
    return total_bytes


def _kernel_kv_page_size_bytes(
    kind: str,
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    cache_dtype_str: str,
) -> int:
    """CPU-safe equivalent using the exact kernel `get_kv_cache_shape()` helpers."""
    import jax.numpy as jnp

    if kind == "indexer":
        from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
            get_kv_cache_shape as get_indexer_kv_cache_shape,
        )
        from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
            indexer_kv_layout,
        )

        shape = get_indexer_kv_cache_shape(
            1, block_size, head_size, indexer_kv_layout(block_size)
        )
        return math.prod(shape) * jnp.dtype(jnp.uint8).itemsize

    jax_dtype = _jax_kv_dtype(cache_dtype_str)
    itemsize = jnp.dtype(jax_dtype).itemsize
    if kind == "gqa":
        if head_size == 64:
            from vllm_torchtpu.kernels.ragged_paged_attention.v3 import (
                kernel_hd64 as rpa_kernel,
            )
        else:
            from vllm_torchtpu.kernels.ragged_paged_attention.v3 import (
                kernel as rpa_kernel,
            )
        shape = rpa_kernel.get_kv_cache_shape(
            1, block_size, num_kv_heads, head_size, jax_dtype
        )
        return math.prod(shape) * itemsize
    if kind == "mla":
        from vllm_torchtpu.kernels.mla.v2 import kernel as mla_v2_kernel

        shape = mla_v2_kernel.get_kv_cache_shape(1, block_size, head_size, jax_dtype)
        return math.prod(shape) * itemsize
    if kind == "sparse_mla":
        return _sparse_mla_kv_page_size_bytes_cpu(block_size, head_size, jax_dtype)
    raise ValueError(f"Unknown KV cache kind: {kind!r}")


def _resolve_topology(
    num_devices: int,
    chip: ChipSpec,
) -> SliceTopology:
    """Return the smallest slice topology for `chip` covering `num_devices`."""
    needed_chips = math.ceil(num_devices / chip.cores_per_chip)
    for topology in sorted(
        topologies_for_chip(chip).values(),
        key=lambda t: (t.num_chips, t.num_cores, t.name),
    ):
        if topology.num_chips >= needed_chips and topology.num_cores >= num_devices:
            return topology
    raise ValueError(
        f"No topology on {chip.name} fits {num_devices} devices ({needed_chips} chips)"
    )


def _load_fixture_index(fixtures_dir: Path) -> dict[str, Path]:
    """Load `hf_repo -> fixture Path` from tests/roofline/fixtures/manifest.json."""
    manifest = json.loads((fixtures_dir / "manifest.json").read_text(encoding="utf-8"))
    return {
        entry["hf_repo"]: fixtures_dir / entry["fixture"]
        for entry in manifest["checkpoints"]
    }


def _resident_weights_and_state_per_seq_bytes(
    geometry: ModelGeometry,
    parallel: Parallel,
    dtypes: Dtypes,
    chip: ChipSpec,
) -> tuple[float, float]:
    """Return (resident_weights_bytes, recurrent_state_bytes_per_seq) per rank."""
    mods_zero = {
        module.name: module.hbm_bytes
        for module in pass_costs(
            geometry,
            parallel,
            StepShape(batch=0, rows_per_seq=0, context=0, state_writes=0),
            dtypes,
            chip=chip,
        )
    }
    mods_saturated = {
        module.name: module.hbm_bytes
        for module in pass_costs(
            geometry,
            parallel,
            StepShape(
                batch=_SATURATING_MOE_BATCH,
                rows_per_seq=1,
                context=0,
                state_writes=0,
            ),
            dtypes,
            chip=chip,
        )
    }
    embed_bytes = (
        0.0
        if geometry.tie_word_embeddings
        else (geometry.vocab * geometry.hidden / parallel.tp) * dtypes.lm_head
    )
    weights_bytes = (
        sum(val for name, val in mods_zero.items() if name != "moe")
        + mods_saturated.get("moe", 0.0)
        + embed_bytes
    )

    counts = count_layer_types(geometry)
    state_per_seq_bytes = 0.0
    if counts.gdn > 0 or counts.kda > 0:
        mods_one = {
            module.name: module.hbm_bytes
            for module in pass_costs(
                geometry,
                parallel,
                StepShape(batch=1, rows_per_seq=1, context=0, state_writes=0),
                dtypes,
                chip=chip,
            )
        }
        for recurrent_name in ("gdn", "kda"):
            if recurrent_name in mods_one:
                state_per_seq_bytes += mods_one[recurrent_name] - mods_zero.get(
                    recurrent_name, 0.0
                )
    return weights_bytes, state_per_seq_bytes


def _kv_cache_bytes_at_full_length(
    geometry: ModelGeometry,
    parallel: Parallel,
    *,
    isl: int,
    osl: int,
    seqs_per_rank: int,
    block_size: int,
    kv_cache_dtype: str,
) -> float:
    """Size per-rank KV cache at ISL + OSL using Pallas page sizes."""
    counts = count_layer_types(geometry)
    pages_per_seq = math.ceil((isl + osl) / block_size)
    total_kv_bytes = 0.0
    if counts.gqa > 0:
        kv_heads_rank = max(1, geometry.num_kv_heads // parallel.tp)
        head_dim = geometry.global_head_dim or geometry.head_dim
        page_bytes = _pallas_kv_page_size_bytes(
            "gqa",
            block_size=block_size,
            num_kv_heads=kv_heads_rank,
            head_size=head_dim,
            cache_dtype_str=kv_cache_dtype,
        )
        total_kv_bytes += counts.gqa * seqs_per_rank * pages_per_seq * page_bytes
    if counts.mla > 0:
        mla_head_dim = geometry.kv_lora_rank + geometry.qk_rope_head_dim
        sparse_mla_layers = min(counts.mla, counts.dsa)
        dense_mla_layers = counts.mla - sparse_mla_layers
        if sparse_mla_layers > 0:
            sparse_page_bytes = _pallas_kv_page_size_bytes(
                "sparse_mla",
                block_size=block_size,
                num_kv_heads=1,
                head_size=mla_head_dim,
                cache_dtype_str=kv_cache_dtype,
            )
            total_kv_bytes += (
                sparse_mla_layers * seqs_per_rank * pages_per_seq * sparse_page_bytes
            )
        if dense_mla_layers > 0:
            dense_page_bytes = _pallas_kv_page_size_bytes(
                "mla",
                block_size=block_size,
                num_kv_heads=1,
                head_size=mla_head_dim,
                cache_dtype_str=kv_cache_dtype,
            )
            total_kv_bytes += (
                dense_mla_layers * seqs_per_rank * pages_per_seq * dense_page_bytes
            )
    if counts.dsa > 0 and geometry.index_head_dim > 0:
        full_indexer_layers = (
            geometry.indexer_types.count("full")
            if geometry.indexer_types
            else counts.dsa
        )
        page_bytes = _pallas_kv_page_size_bytes(
            "indexer",
            block_size=block_size,
            num_kv_heads=1,
            head_size=geometry.index_head_dim,
            cache_dtype_str="auto",
        )
        total_kv_bytes += (
            full_indexer_layers * seqs_per_rank * pages_per_seq * page_bytes
        )
    return total_kv_bytes


def _exact_prefix_hit_rate(prior_cached: int, chunk_tokens: int) -> float:
    """Return `prefix_hit_rate` recovering exact chunk and cached-prefix counts."""
    if prior_cached <= 0:
        return 0.0
    total = prior_cached + chunk_tokens
    hit_rate = prior_cached / total
    # Guard against IEEE-754 rounding where total * (1.0 - hit_rate) > chunk_tokens
    # makes pass_costs()'s math.ceil() round eff_prefill up by one token.
    while total * (1.0 - hit_rate) > chunk_tokens:
        hit_rate = math.nextafter(hit_rate, 1.0)
    return hit_rate


def _mixed_pass_step_floor(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    dtypes: Dtypes,
    topology: SliceTopology,
    *,
    isl: int,
    osl: int,
    seqs_per_rank: int,
    prefill_tokens: int,
) -> tuple[float, str]:
    """Average mixed-pass `step_floor()` across chunked-prefill positions over `isl`."""
    context = isl + osl // 2
    options = FloorOptions(dtypes=dtypes, topology=topology)
    if prefill_tokens <= 0 or prefill_tokens >= isl:
        mixed_floor = step_floor(
            geometry,
            chip,
            parallel,
            StepShape(
                batch=seqs_per_rank,
                rows_per_seq=1,
                context=context,
                prefill_tokens=prefill_tokens,
            ),
            options,
        )
        return mixed_floor.hard_floor_s, mixed_floor.binding

    weighted_floor_s = 0.0
    binding_weights: dict[str, float] = {}
    pos = 0
    while pos < isl:
        chunk_weight_tokens = min(prefill_tokens, isl - pos)
        prior_cached = min(pos, isl - prefill_tokens)
        hit_rate = _exact_prefix_hit_rate(prior_cached, prefill_tokens)
        chunk_floor = step_floor(
            geometry,
            chip,
            parallel,
            StepShape(
                batch=seqs_per_rank,
                rows_per_seq=1,
                context=context,
                prefill_tokens=prior_cached + prefill_tokens,
                prefix_hit_rate=hit_rate,
            ),
            options,
        )
        weight = chunk_weight_tokens / isl
        weighted_floor_s += weight * chunk_floor.hard_floor_s
        binding_weights[chunk_floor.binding] = (
            binding_weights.get(chunk_floor.binding, 0.0)
            + weight * chunk_floor.hard_floor_s
        )
        pos += chunk_weight_tokens
    binding = max(binding_weights.items(), key=lambda item: item[1])[0]
    return weighted_floor_s, binding


def _build_assumptions(cfg: BenchmarkConfig) -> list[dict[str, Any]]:
    """Record explicit modeling assumptions derived from the config script."""
    assumptions: list[dict[str, Any]] = []
    if cfg.random_range_ratio > 0.0 and cfg.range_ratio_style == "min":
        mean_factor = (cfg.random_range_ratio + 1.0) / 2.0
        assumptions.append(
            {
                "parameter": "request_length_distribution",
                "assumed": "nominal ISL and OSL (1.0x)",
                "reason": (
                    f'Config sets RANDOM_RANGE_RATIO="{cfg.random_range_ratio:g}" '
                    'with RANGE_RATIO_STYLE="min", sampling request lengths in '
                    f"[{cfg.random_range_ratio:g}x, 1.0x] (mean {mean_factor:g}x "
                    "of nominal ISL/OSL). Modeling at nominal lengths lowers the "
                    "roofline denominator and biases % of roofline upward."
                ),
                "source": f"scripts/vllm/benchmarking/configs/{cfg.name}.sh",
            }
        )
    return assumptions


def _build_config_target(
    cfg: BenchmarkConfig,
    fixture_index: dict[str, Path],
    chip: ChipSpec,
) -> dict[str, Any]:
    """Generate one config's entry for `roofline_targets.json`."""
    if cfg.model not in fixture_index:
        raise ValueError(
            f"Config {cfg.name!r} uses model {cfg.model!r}, which has no locked "
            "fixture in tests/roofline/fixtures/manifest.json"
        )
    if cfg.num_devices % chip.cores_per_chip != 0:
        raise ValueError(
            f"Config {cfg.name!r} uses {cfg.num_devices} devices, not divisible by "
            f"{chip.cores_per_chip} cores per {chip.name} chip"
        )

    hf_config = json.loads(fixture_index[cfg.model].read_text(encoding="utf-8"))
    geometry = from_hf_config(hf_config, model_ref=cfg.model)
    kv_key = _normalize_kv_dtype_name(cfg.kv_cache_dtype)
    # Model each checked-in config's own dtypes (e.g. FP32 GDN state for Qwen3.5),
    # not the TPU serving bound's BF16 state, so targets match what the runs use.
    base_dtypes = dtypes_from_hf_config(hf_config, serving_bound=False)
    dtypes = dataclasses.replace(
        base_dtypes,
        kv=KV_DTYPE_BYTES[kv_key],
        kv_source="flag",
        kv_dtype=kv_key,
    )

    num_chips = cfg.num_devices // chip.cores_per_chip
    topology = _resolve_topology(cfg.num_devices, chip)
    parallel = Parallel(
        tp=cfg.tp,
        dp=cfg.dp,
        ep=cfg.ep,
        moe="ep" if cfg.enable_ep else "tp_slice",
    )

    counts = count_layer_types(geometry)
    block_size = (
        cfg.block_size
        if cfg.block_size is not None
        else (_DEFAULT_MLA_BLOCK_SIZE if counts.mla > 0 else _DEFAULT_GQA_BLOCK_SIZE)
    )
    weights_bytes, state_per_seq_bytes = _resident_weights_and_state_per_seq_bytes(
        geometry, parallel, dtypes, chip
    )
    weights_gib = weights_bytes / UNIT_GIBI

    cells: dict[str, dict[str, Any]] = {}
    for isl, osl in cfg.isl_osl_configs:
        for concurrency in cfg.concurrency_options:
            if concurrency % cfg.dp != 0:
                raise ValueError(
                    f"Config {cfg.name!r}: concurrency {concurrency} is not "
                    f"divisible by DATA_PARALLELISM={cfg.dp}"
                )
        per_dp_concs = [
            concurrency // cfg.dp for concurrency in cfg.concurrency_options
        ]
        decode_rows = plan(
            geometry,
            chip,
            parallel,
            dtypes,
            ServingRequest(context=isl + osl // 2, concurrencies=per_dp_concs),
            topologies={topology.name: topology},
        )
        prefill_floor = step_floor(
            geometry,
            chip,
            parallel,
            StepShape(
                batch=0,
                rows_per_seq=0,
                context=0,
                state_writes=0,
                prefill_tokens=isl,
            ),
            FloorOptions(dtypes=dtypes, topology=topology),
        )
        for concurrency, seqs_per_rank, decode_row in zip(
            cfg.concurrency_options, per_dp_concs, decode_rows
        ):
            cell_key = f"isl{isl}_osl{osl}_c{concurrency}"
            kv_bytes = _kv_cache_bytes_at_full_length(
                geometry,
                parallel,
                isl=isl,
                osl=osl,
                seqs_per_rank=seqs_per_rank,
                block_size=block_size,
                kv_cache_dtype=cfg.kv_cache_dtype,
            )
            state_bytes = seqs_per_rank * state_per_seq_bytes
            total_bytes = weights_bytes + kv_bytes + state_bytes
            is_oom = total_bytes > chip.hbm_bytes

            cell: dict[str, Any] = {
                "input_len": isl,
                "output_len": osl,
                "concurrency": concurrency,
            }
            if not is_oom:
                if (seqs_per_rank * isl) % osl != 0:
                    raise ValueError(
                        f"Config {cfg.name!r} cell {cell_key}: steady-state "
                        f"mixed-pass prefill tokens ({seqs_per_rank} * {isl} / {osl}) "
                        "must be an exact integer"
                    )
                prefill_tokens = (seqs_per_rank * isl) // osl
                mixed_floor_s, mixed_binding = _mixed_pass_step_floor(
                    geometry,
                    chip,
                    parallel,
                    dtypes,
                    topology,
                    isl=isl,
                    osl=osl,
                    seqs_per_rank=seqs_per_rank,
                    prefill_tokens=prefill_tokens,
                )
                mixed_output_tput = concurrency / mixed_floor_s / num_chips
                prefill_time_s = seqs_per_rank * prefill_floor.hard_floor_s
                decode_step_s = decode_row.tpot_floor_ms / UNIT_MILLIS_PER_SECOND
                serialized_cycle_s = prefill_time_s + osl * decode_step_s
                serialized_output_tput = (
                    (concurrency * osl) / serialized_cycle_s / num_chips
                )
                if mixed_output_tput >= serialized_output_tput:
                    schedule = "mixed_pass"
                    output_tput = mixed_output_tput
                    binding = mixed_binding
                else:
                    schedule = "serialized"
                    output_tput = serialized_output_tput
                    binding = decode_row.binding
                total_tput = output_tput * (isl + osl) / osl
                cell.update(
                    {
                        "output_token_throughput_per_chip": round(output_tput, 2),
                        "total_token_throughput_per_chip": round(total_tput, 2),
                        "steady_state_decode_throughput_per_chip": round(
                            decode_row.output_tput_ceil_per_chip, 2
                        ),
                        "schedule": schedule,
                        "binding": binding,
                    }
                )
            cell["weights_gib"] = round(weights_gib, 4)
            cell["kv_cache_gib"] = round(kv_bytes / UNIT_GIBI, 4)
            if state_per_seq_bytes > 0.0:
                cell["recurrent_state_gib"] = round(state_bytes / UNIT_GIBI, 4)
            cell["total_gib"] = round(total_bytes / UNIT_GIBI, 4)
            cell["status"] = "oom" if is_oom else "ok"
            cells[cell_key] = cell

    return {
        "hf_model": cfg.model,
        "hardware": f"v7x-{topology.name}",
        "num_chips": num_chips,
        "num_devices": cfg.num_devices,
        "sharding": {
            "tp": cfg.tp,
            "dp": cfg.dp,
            "ep": cfg.ep,
            "pp": 1,
            "cp": 1,
        },
        "dtypes": {
            "weight": dtypes.w_dense_dtype,
            "activation": dtypes.act,
            "kv_cache": kv_key,
        },
        "assumptions": _build_assumptions(cfg),
        "cells": cells,
    }


def build_roofline_targets(
    *,
    configs_dir: Path = _CONFIGS_DIR,
    fixtures_dir: Path = _FIXTURES_DIR,
) -> dict[str, Any]:
    """Generate the full v7x roofline_targets.json payload from repo sources."""
    chip = CHIPS["tpu7x"]
    fixture_index = _load_fixture_index(fixtures_dir)
    targets: dict[str, dict[str, Any]] = {}
    for name in _MODELED_CONFIG_NAMES:
        cfg = parse_benchmark_config(configs_dir / f"{name}.sh")
        targets[name] = _build_config_target(cfg, fixture_index, chip)

    not_modeled = {
        name: {"reason": reason, "detail": detail}
        for name, reason, detail in _NOT_MODELED_SPECS
    }
    return {
        "schema_version": 1,
        "source": (
            "scripts/vllm/benchmarking/generate_roofline_targets.py "
            "(vllm_torchtpu.roofline)"
        ),
        "sol_mode": "hard_floor",
        "chip_denominator": "physical_chips",
        "notes": [
            (
                "Generated deterministically by "
                "scripts/vllm/benchmarking/generate_roofline_targets.py from "
                "vllm_torchtpu.roofline (serving.plan() for steady-state decode "
                "and step.step_floor() for mixed-pass and isolated prefill) "
                "against locked HF fixtures in tests/roofline/fixtures/."
            ),
            (
                "Targets use vllm_torchtpu.roofline hard_floor_s without "
                "speculative decoding; speculative-decoding, disaggregated "
                "1P1D, and unsupported architectures are listed in `not_modeled`."
            ),
            (
                "For each non-OOM cell, `output_token_throughput_per_chip` is "
                "the per-cell true hard_floor ceiling max(mixed_pass, "
                "serialized): `mixed_pass` co-schedules steady-state chunked "
                "prefill (seqs_per_rank * ISL / OSL prefill tokens per step) "
                "with seqs_per_rank decode tokens at context ISL + OSL // 2, "
                "averaging step_floor() across chunk positions over ISL with "
                "each chunk's prior cached prefix, while `serialized` uses "
                "C * OSL / (seqs_per_rank * prefill_floor_s + OSL * TPOT) / "
                "num_chips. `schedule` records which bound wins, `binding` "
                "records its bottleneck resource, "
                "`total_token_throughput_per_chip` scales by (ISL + OSL) / OSL, "
                "and `steady_state_decode_throughput_per_chip` is directly "
                "vllm_torchtpu.roofline.plan().output_tput_ceil_per_chip."
            ),
            (
                "Per-rank KV cache memory (`kv_cache_gib`) is sized at modeled "
                "peak simultaneous ISL + OSL tokens using Pallas KV cache page "
                "sizes (get_kv_cache_page_size_bytes() for GQA, dense MLA, and "
                "indexer layers, and get_sparse_kv_cache_page_size_bytes() for "
                "sparse MLA layers, including head/lane packing padding). Cells "
                "whose weights + KV cache + recurrent state exceed the "
                "95.93 GiB (103 GB) TPU7x TensorCore HBM capacity are marked "
                '`status: "oom"`; continuous batching with RANDOM_RANGE_RATIO '
                "can still complete such cells without holding all sequences at "
                "simultaneous peak length."
            ),
        ],
        "targets": targets,
        "not_modeled": not_modeled,
    }


def render_roofline_targets_json(payload: dict[str, Any]) -> str:
    """Serialize `payload` with canonical formatting and trailing newline."""
    return json.dumps(payload, indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT,
        help="Path to write or check roofline_targets.json.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if --output differs from the freshly generated targets.",
    )
    args = parser.parse_args(argv)
    rendered = render_roofline_targets_json(build_roofline_targets())
    if args.check:
        if not args.output.is_file():
            print(f"ERROR: {args.output} does not exist", file=sys.stderr)
            return 1
        existing = args.output.read_text(encoding="utf-8")
        if existing != rendered:
            diff = difflib.unified_diff(
                existing.splitlines(keepends=True),
                rendered.splitlines(keepends=True),
                fromfile=str(args.output),
                tofile="generated",
            )
            sys.stderr.writelines(diff)
            print(
                f"ERROR: {args.output} is out of date; regenerate with "
                "python3 scripts/vllm/benchmarking/generate_roofline_targets.py",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {args.output} matches generated roofline targets.")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
