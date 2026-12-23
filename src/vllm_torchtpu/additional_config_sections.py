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
"""The top-level ``--additional-config`` sections this package reads.

vLLM hands ``additional_config`` to the platform untouched, so a section whose
reader is not in the tree is silently ignored, and a deployment that sets one
runs without it. For the keys this package owns, every ``tpu_*`` key and the
name of every model package under ``models/`` (such as ``qwen4_exp``), ``check``
fails instead: each change that adds a section defines its key here, lists it
in ``KNOWN_SECTIONS``, and imports the key where it reads the section. Other
keys (``abort_on_preemption``, ``raiden_pd_send_completion``, ``megakernel``,
the ``phased_profiler_*`` keys, or another plugin's) are not checked. This
module imports only the standard library, so any module can import it.

``TpuPlatform.check_and_update_config`` calls ``check`` for every engine,
whatever its model, so a key missing from the list fails on every model.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any

# The key of each section, defined once here and imported by the modules that
# read it. The comment on each names the module that parses the section.
# keep-sorted start
# Opt-in tokamax Batched RPA for dense Qwen4Exp attention layers, off by
# default: read with additional_config_flags.additional_config_bool by
# platforms/tpu_platform.py, models/qwen4_exp/config.py and
# models/qwen4_exp/model.py.
ATTN_BATCHED_RPA_KEY = "tpu_attn_batched_rpa"
# Defer KV connector cache registration (register_kv_caches,
# set_host_xfer_buffer_ops, register_runner) until after capture_model() and
# post-compile heap release so connector host staging buffers do not overlap
# with the XLA compilation host DRAM peak. On by default; setting False
# restores eager registration in initialize_from_config(), and
# VLLM_ELASTIC_EP_SCALE_UP_LAUNCH forces eager registration. Host-side startup
# sequencing only, so listed in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
# Read with additional_config_flags.defer_kv_connector_init_enabled by
# platforms/tpu_platform.py and worker/tpu_worker.py.
DEFER_KV_CONNECTOR_INIT_KEY = "tpu_defer_kv_connector_init"
# Sequence parallelism for dense tensor-parallel decoder layers (wired for dense
# per-channel/per-tensor FP8 or unquantized bf16 Gemma 4; unquantized linears
# gather bf16 rows without FP8 quantization or the single-shot decode kernel),
# off by default: read with
# additional_config_flags.additional_config_bool by platforms/tpu_platform.py and
# models/vllm/gemma4_patch.py.
DENSE_SEQUENCE_PARALLEL_KEY = "tpu_dense_sequence_parallel"
# Hierarchical reduce-scatter + residual epilogue mode ("off"|"bf16"|"fp8")
# when `tpu_dense_sequence_parallel` is enabled, off by default: read with
# additional_config_flags.dense_sp_hier_rs_mode by platforms/tpu_platform.py and
# models/vllm/gemma4_patch.py.
DENSE_SP_HIER_RS_KEY = "tpu_dense_sp_hier_rs"
# Opt-in startup log line with the engine's parallel configuration, off by
# default. It changes no compiled graph, so it is listed in
# HASH_IGNORED_ADDITIONAL_CONFIG_KEYS. Read with
# additional_config_flags.additional_config_bool by platforms/tpu_platform.py
# and telemetry/placement_hook.py.
EMIT_PLACEMENT_KEY = "tpu_emit_placement"
# Opt-in fused Pallas gated-MLP activation + dynamic FP8 quantization ahead of
# per-channel or per-tensor FP8 down_proj on TPU v7x (Gemma 4). Off by default:
# the fused kernel is not bit-identical to the unfused path.
# TODO(#5221): flip the default on TPU v7x once throughput, HBM, and eval
# parity are validated across supported Gemma 4 TP configs and nightly CI is
# clean, or remove this key once FP8 MLP fusion paths are consolidated.
# Read with additional_config_flags.additional_config_bool by
# platforms/tpu_platform.py, models/gemma4/patch.py and runner/tpu_runner.py.
FUSED_GATED_MLP_FP8_KEY = "tpu_fused_gated_mlp_fp8"
# Opt-in pre-MLP fused RMSNorm + dynamic FP8 quantization ahead of gate_up_proj
# (wired for dense per-channel or per-tensor FP8 Gemma 4 on TPU v7x). Off by
# default: the fused kernel is not bit-identical to the unfused path.
# TODO(#4714): flip the default on TPU v7x once measured across additional
# dense FP8 models, or remove this key once norm-to-FP8-linear fusion paths
# are consolidated.
# Read with additional_config_flags.additional_config_bool by
# platforms/tpu_platform.py, models/gemma4/patch.py and runner/tpu_runner.py.
FUSED_RMSNORM_FP8_KEY = "tpu_fused_rmsnorm_fp8"
# Run due young-generation (gen-0 / gen-1) host GC passes on the main thread
# while waiting on inter-process queues or async D2H token copies. Off by
# default. Host-only, so listed in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS. Read
# with additional_config_flags.gc_at_waits_enabled by platforms/tpu_platform.py
# and runner/gc_at_waits.py.
GC_AT_WAITS_KEY = "tpu_gc_at_waits"
# Opt-in packed MoE dispatch: gather hidden states and router logits in one
# all-gather when both are 2-D with the same dtype, off by default: read with
# additional_config_flags.additional_config_bool by platforms/tpu_platform.py
# and distributed/tpu_communicator.py.
# TODO: Drop this switch once HLO and a prefill/decode A/B justify packing by
# default.
MOE_PACKED_DISPATCH_KEY = "tpu_moe_packed_dispatch"
# Opt-in remote token-owner scatter in tokamax routing MoE: Qwen4Exp (pure EP
# with --enable-hc-sp) and `TPU_USE_ROUTING_MOE=1` with per-device tokens, off
# by default: read with additional_config_flags.additional_config_bool by
# platforms/tpu_platform.py, layers/adapter/routing_moe.py and
# models/qwen4_exp/layers/moe.py.
# TODO: Which choice is faster depends on the TPU generation. Once each
# generation has numbers, pick the default per generation and keep this key as
# an override.
MOE_REMOTE_SCATTER_KEY = "tpu_moe_remote_scatter"
# The local directory MoE routing counts are written to (moe_routing_counts.py);
# unset, nothing is counted. compute_tpu_compilation_hash hashes whether routes
# are counted, so the key is in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS. Read with
# additional_config_flags.moe_routing_counts_dir.
MOE_ROUTING_COUNTS_DIR_KEY = "tpu_moe_routing_counts_dir"
# Opt-in packed int32 buffer serialization for NewRequestData.block_ids
# (core/newreq_blkarr.py), off by default. Host-only, so listed in
# HASH_IGNORED_ADDITIONAL_CONFIG_KEYS. Read with
# additional_config_flags.additional_config_bool by platforms/tpu_platform.py
# and core/newreq_blkarr.py.
NEWREQ_BLKARR_KEY = "tpu_newreq_blkarr"
# Qwen4Exp's model section, a mapping of the experimental model's options
# (HC prefill tiles, the QSA prefill bound, engram CPU offload): read by
# models/qwen4_exp/experimental/attention.py, model.py, mtp.py and plan.py.
QWEN4_EXP_KEY = "qwen4_exp"
# weight_sync/raiden_worker_sync.py: an RL Raiden weight-sync default
RAIDEN_RL_AUTO_H2D_KEY = "tpu_raiden_rl_auto_h2d"
# weight_sync/raiden_worker_sync.py: an RL Raiden weight-sync default
RAIDEN_RL_BIND_IP_KEY = "tpu_raiden_rl_bind_ip"
# weight_sync/raiden_worker_sync.py: an RL Raiden weight-sync default
RAIDEN_RL_PARALLELISM_KEY = "tpu_raiden_rl_parallelism"
# weight_sync/raiden_worker_sync.py: an RL Raiden weight-sync default
RAIDEN_RL_VERIFY_WEIGHTS_KEY = "tpu_raiden_rl_verify_weights"
# Fraction of the VMEM limit, in (0, 1], that the routing_gmm tile plan of
# `TPU_USE_ROUTING_MOE=1` layers may use (tokamax
# `RoutingGmmPlan.vmem_usage_fraction`). Unset keeps tokamax's default (0.9).
# Lower it (0.8, say) when routing_gmm fails to compile with a VMEM
# out-of-memory error. Qwen4Exp's routing MoE layers don't read it. Read with
# additional_config_flags.routing_moe_gmm_vmem_fraction by
# platforms/tpu_platform.py and layers/adapter/routing_moe.py.
ROUTING_MOE_GMM_VMEM_FRACTION_KEY = "tpu_routing_moe_gmm_vmem_fraction"
# Sequence-parallel prefill with replicated dense weights for the Qwen3-VL
# dense text backbone (models/qwen3_vl/sequence_parallel_prefill.py), on the
# architectures in additional_config_flags.SEQUENCE_PARALLEL_PREFILL_ARCHITECTURES.
# Off by default: it costs (TP - 1) times each rank's dense weight shard of KV
# cache.
# Read with additional_config_flags.additional_config_bool by
# platforms/tpu_platform.py and models/qwen3_vl/ (config.py, hooks.py,
# sequence_parallel_prefill.py).
SEQUENCE_PARALLEL_PREFILL_KEY = "tpu_sequence_parallel_prefill"
# The Qwen3-VL vision tower run on each TP rank's rows with every rank's
# linear shards (models/qwen3_vl/sequence_parallel_vision.py). Off by default:
# it costs (TP - 1) times each rank's shard of the tower's linears.
# Read with additional_config_flags.additional_config_bool by
# platforms/tpu_platform.py and models/qwen3_vl/ (config.py, hooks.py,
# sequence_parallel_vision.py).
SEQUENCE_PARALLEL_VISION_KEY = "tpu_sequence_parallel_vision"
# moe_reference_parity.py
SILU_BF16_KEY = "tpu_moe_silu_bf16"
# layers/adapter/attention.py
SPARSE_MLA_SC_GATHER_RING_KEY = "tpu_sparse_mla_sc_gather_ring"
# Opt-in event-gated Stage-3 send registration on pipeline KV producers
# (distributed/kv_transfer/tpu_connector.py), off by default. Host-side only,
# so listed in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS. Read with
# additional_config_flags.additional_config_bool by platforms/tpu_platform.py
# and distributed/kv_transfer/tpu_connector.py.
STAGE3_PARK_SEND_REGISTRATION_KEY = "tpu_stage3_park_send_registration"
# moe_reference_parity.py
TOPK_WEIGHTS_FLOAT32_KEY = "tpu_moe_topk_weights_float32"
# compilation/tpu_compiler.py
TPU_ARTIFACT_STORE_KEY = "tpu_artifact_store"
# model_loader_patches.py: the automatic per-rank Run:AI streamer cap, which
# check_and_update_config sets for the load-time FileStreamer patch, so a second
# check_and_update_config pass finds it in the config.
TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY = "tpu_auto_runai_memory_limit"
# compilation/compile_options.py
TPU_COMPILE_KEY = "tpu_compile"
# worker/cpu_pinning.py
TPU_CPU_PINNING_KEY = "tpu_cpu_pinning"
# models/qwen3_5/experimental/decode_switches.py: the decode fast paths (its
# `enabled` switch and `off` list).
TPU_DECODE_FAST_PATHS_KEY = "tpu_decode_fast_paths"
# models/qwen3_5/experimental/decode_switches.py: the ragged all-to-all MoE
# exchange (`MoeExchange`), the parent switch of its decode paths.
TPU_MOE_EXCHANGE_KEY = "tpu_moe_exchange"
# distributed/tpu_multiport_dp.py: single-host multi-port DP. Launch topology
# only, so listed in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
TPU_MULTIPORT_DP_KEY = "tpu_multiport_dp"
# tpu_info.py: the host-local TPU chip-count override (a positive int). It
# changes no compiled graph, so it is listed in
# HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
TPU_NUM_CHIPS_KEY = "tpu_num_chips"
# layers/adapter/quantization/online_fp8.py
TPU_ONLINE_FP8_KEY = "tpu_online_fp8"
# executors/ray_rendezvous.py: the Ray TorchTPU rendezvous endpoint overrides.
# Launch-time endpoints only, so listed in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
TPU_RAY_RENDEZVOUS_KEY = "tpu_ray_rendezvous"
# rope_in_graph_flag.py
TPU_ROPE_IN_GRAPH_KEY = "tpu_rope_in_graph"
# runner/distributed_sampling.py
VOCAB_PARALLEL_SAMPLING_KEY = "tpu_vocab_parallel_sampling"
# keep-sorted end

KNOWN_SECTIONS: frozenset[str] = frozenset(
    {
        # keep-sorted start
        ATTN_BATCHED_RPA_KEY,
        DEFER_KV_CONNECTOR_INIT_KEY,
        DENSE_SEQUENCE_PARALLEL_KEY,
        DENSE_SP_HIER_RS_KEY,
        EMIT_PLACEMENT_KEY,
        FUSED_GATED_MLP_FP8_KEY,
        FUSED_RMSNORM_FP8_KEY,
        GC_AT_WAITS_KEY,
        MOE_PACKED_DISPATCH_KEY,
        MOE_REMOTE_SCATTER_KEY,
        MOE_ROUTING_COUNTS_DIR_KEY,
        NEWREQ_BLKARR_KEY,
        QWEN4_EXP_KEY,
        RAIDEN_RL_AUTO_H2D_KEY,
        RAIDEN_RL_BIND_IP_KEY,
        RAIDEN_RL_PARALLELISM_KEY,
        RAIDEN_RL_VERIFY_WEIGHTS_KEY,
        ROUTING_MOE_GMM_VMEM_FRACTION_KEY,
        SEQUENCE_PARALLEL_PREFILL_KEY,
        SEQUENCE_PARALLEL_VISION_KEY,
        SILU_BF16_KEY,
        SPARSE_MLA_SC_GATHER_RING_KEY,
        STAGE3_PARK_SEND_REGISTRATION_KEY,
        TOPK_WEIGHTS_FLOAT32_KEY,
        TPU_ARTIFACT_STORE_KEY,
        TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY,
        TPU_COMPILE_KEY,
        TPU_CPU_PINNING_KEY,
        TPU_DECODE_FAST_PATHS_KEY,
        TPU_MOE_EXCHANGE_KEY,
        TPU_MULTIPORT_DP_KEY,
        TPU_NUM_CHIPS_KEY,
        TPU_ONLINE_FP8_KEY,
        TPU_RAY_RENDEZVOUS_KEY,
        TPU_ROPE_IN_GRAPH_KEY,
        VOCAB_PARALLEL_SAMPLING_KEY,
        # keep-sorted end
    }
)

OWNED_PREFIX = "tpu_"

# models/vllm is the legacy package that registers vLLM's models centrally, not
# a model directory (docs/developers_guide/model_directories.md).
_NOT_MODEL_DIRECTORIES = frozenset({"vllm"})


def model_directory_names(models_dir: pathlib.Path) -> frozenset[str]:
    """The names of the model directories in `models_dir`: the packages in it
    (directories with an `__init__.py`), but not the legacy `models/vllm` or
    private ones. A directory that holds only a README is not counted, so a
    source tree and a wheel built without the repository's metadata, which
    does not ship such a directory, give the same names."""
    return frozenset(
        entry.name
        for entry in models_dir.iterdir()
        if (entry / "__init__.py").is_file()
        and entry.name.isidentifier()
        and not entry.name.startswith("_")
        and entry.name not in _NOT_MODEL_DIRECTORIES
    )


# Each model directory owns the section named after it, whether or not it reads
# one yet, so a model section is refused until the change that reads it lists it.
OWNED_KEYS: frozenset[str] = model_directory_names(
    pathlib.Path(__file__).parent / "models"
)


def is_owned(key: str) -> bool:
    """Whether the key is in a namespace this package owns."""
    return key in OWNED_KEYS or key.startswith(OWNED_PREFIX)


def unknown_sections(additional_config: Any) -> list[str]:
    """The owned top-level keys that no section reader in the tree claims."""
    if not isinstance(additional_config, Mapping):
        return []
    return sorted(
        key
        for key in additional_config
        if isinstance(key, str) and is_owned(key) and key not in KNOWN_SECTIONS
    )


def check(additional_config: Any) -> None:
    """Raise ValueError naming every owned key this tree does not read."""
    unknown = unknown_sections(additional_config)
    if unknown:
        raise ValueError(
            f"Unknown --additional-config section(s) {unknown}: this build reads "
            f"{sorted(KNOWN_SECTIONS)} of the keys it owns ({OWNED_PREFIX}* and "
            f"the model directory names {sorted(OWNED_KEYS)}). The change that "
            "adds a section may not be in this build."
        )
