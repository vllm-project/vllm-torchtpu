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
"""MiniMax M3 model directory (see README.md).

Import-free (the model directory contract): `register()` names the model
and the DSpark draft by their "module:Class" paths, registers the runner hooks
(`experimental.runner.MiniMaxM3Hooks`, imported when the runner selects them),
and its config hook imports the experimental tier only when vLLM calls it. The
registrations that need model code (quant config) run from that hook and as
the runner's setup (`experimental.hooks.register_runtime`); DCP across KV
heads is also registered here, framework-free, so the EngineCore sees it.
`shared_features` turns on the default-off shared runner features the
reference's env flags select.
"""

ARCHITECTURES = (
    "MiniMaxM3SparseForCausalLM",
    # The released checkpoint declares the vision-language arch; serve it
    # with the text-only model.
    "MiniMaxM3SparseForConditionalGeneration",
)

_EXPERIMENTAL = "vllm_torchtpu.models.minimax_m3.experimental"
# Keep in sync with experimental.variants.VARIANTS["model"] / ["draft"].
_MODEL = f"{_EXPERIMENTAL}.model:MiniMaxM3SparseForCausalLM"
# The checkpoint's dspark/ draft; keep in sync with dspark.ARCHITECTURE.
_DSPARK_ARCHITECTURE = "DSparkMiniMaxDraftModel"
_DSPARK_MODEL = f"{_EXPERIMENTAL}.dspark:MiniMaxM3DSparkForCausalLM"


def register() -> None:
    """Register the MiniMax M3 architectures, their config hook, the DSpark
    draft architecture and the runner hooks."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        VerifyAndUpdateConfig,
    )

    from vllm_torchtpu.distributed import dcp_architectures
    from vllm_torchtpu.kv_cache_dtypes import register_model_kv_cache_dtype
    from vllm_torchtpu.runner.model_adapters import register_model_adapter

    class TPUMiniMaxM3ConfigHook(VerifyAndUpdateConfig):
        """Runs the experimental tier's config hooks, imported on first use."""

        @staticmethod
        def verify_and_update_model_config(model_config) -> None:
            from vllm_torchtpu.models.minimax_m3.experimental.hooks import (
                TPUMiniMaxM3Config,
            )

            TPUMiniMaxM3Config.verify_and_update_model_config(model_config)

        @staticmethod
        def verify_and_update_config(vllm_config) -> None:
            from vllm_torchtpu.models.minimax_m3.experimental.hooks import (
                TPUMiniMaxM3Config,
            )

            TPUMiniMaxM3Config.verify_and_update_config(vllm_config)

    for arch in ARCHITECTURES:
        ModelRegistry.register_model(arch, _MODEL)
        MODELS_CONFIG_MAP[arch] = TPUMiniMaxM3ConfigHook
    ModelRegistry.register_model(_DSPARK_ARCHITECTURE, _DSPARK_MODEL)
    register_model_adapter(ARCHITECTURES, _make_hooks, setup=_setup_runner)
    # DCP up to the TP size (a wide group stores several KV heads per rank).
    # At plugin load, not only from the config hook: the EngineCore rebuilds
    # VllmConfig, and so reruns vLLM's DCP check, without running the hook.
    dcp_architectures.register(*ARCHITECTURES)
    # 4-bit MSA caches (experimental kernels/msa_fp4); the DSpark draft's plain
    # attention caches store fp8.
    register_model_kv_cache_dtype(
        "int4_per_token_head",
        "float8_e4m3fn",
        *ARCHITECTURES,
        _DSPARK_ARCHITECTURE,
    )


def _setup_runner(vllm_config) -> None:
    """Start of the runner's ``__init__`` in every worker process: the
    registrations that import model code, after the profile's settings are
    selected."""
    from vllm_torchtpu.models.minimax_m3.experimental import hooks

    hooks.configure(vllm_config)
    hooks.register_runtime()


def _make_hooks(runner):
    from vllm_torchtpu.models.minimax_m3.experimental.runner import MiniMaxM3Hooks

    return MiniMaxM3Hooks(runner)


def shared_features(vllm_config) -> dict:
    """The default-off shared features (`vllm_torchtpu.model_features`) the
    reference's env flags turn on, for the MiniMax M3 architectures only."""
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None or model_config.architecture not in ARCHITECTURES:
        return {}
    from vllm_torchtpu.models.minimax_m3.experimental import envs, plan, settings

    # Called while the worker starts, before the runner setup selects the
    # profile's settings: select them here, or a profile's changes (agentx-c4)
    # would be missed.
    settings.configure(plan.profile_name(vllm_config))
    subst = bool(envs.TPU_SPEC_SUBST_EXTRACT_FUSION)
    return {
        "sampling_copies_whole": bool(envs.TPU_SAMPLING_METADATA_FIXED_SHAPE_COPIES),
        "skip_device_sampling_metadata": bool(envs.TPU_SKIP_DEVICE_SAMPLING_METADATA),
        "sampling_params_reuse": bool(envs.TPU_HOST_SAMPLING_PARAMS_REUSE),
        "stage_timing_host_only": bool(envs.TPU_HOST_STAGE_TIMING_HOST_ONLY),
        "block_table_upload_reuse": bool(envs.TPU_REUSE_UNCHANGED_BLOCK_TABLES),
        "spec_tail_compiled": bool(envs.TPU_SPEC_GLUE_FUSION),
        "subst_fresh_ids": subst,
        "subst_extract_fused": subst,
        "compact_new_req_tokens": bool(envs.TPU_COMPACT_NEW_REQ_TOKENS),
        "compact_new_req_tokens_min": int(envs.TPU_COMPACT_NEW_REQ_TOKENS_MIN),
        "release_jax_caches": bool(envs.TPU_RELEASE_JAX_CACHES),
        "detok_prime_suffix": bool(envs.VLLM_TPU_DETOK_PRIME_SUFFIX),
        "segment_tokenize": bool(envs.VLLM_TPU_SEGMENT_TOKENIZE),
        "token_padding_reuse": bool(envs.TPU_HOST_TOKEN_PADDING_REUSE),
        # The served reference sampled top-p only (no top-k bisection) when no
        # request sets top-k; it had no flag for it.
        "sampler_top_p_only": True,
    }
