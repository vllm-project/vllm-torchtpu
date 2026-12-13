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
"""Shared-core interface implementations for experimental Qwen3.8-Flash.

`models/qwen4_exp.register()` registers the architectures, the MTP draft and
the runner subclass by path without importing this package (the model
directory contract). The runner subclass calls `register_runtime()` before the
shared runner builds anything, in every process that serves the model.
"""

from . import plan

QWEN4_EXP_ARCHITECTURES = (
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
)


def _make_adapter(runner):
    # Deferred: inputs imports the model cache, which only a runner needs.
    from .inputs import Qwen4ExpAdapter

    return Qwen4ExpAdapter(runner)


def _make_draft_proposer(runner, vllm_config):
    # Deferred: the proposer copy imports the shared spec decode stack, which
    # only a runner on the last pipeline stage needs.
    from .spec_decode.eagle3 import Eagle3Proposer

    return Eagle3Proposer(runner, vllm_config)


def _freeze_mk_envs() -> None:
    from .megakernel import envs as mk_envs

    mk_envs.freeze_reads()


def _megakernel_compile_key_factors(vllm_config) -> dict:
    from .megakernel import envs as mk_envs

    return mk_envs.compile_key_factors(vllm_config)


_EXP_COMPILE_KEY_OMIT_WHEN_FALSE = frozenset(
    {
        "VLLM_TPU_DIRECT_DISPATCH",
        "VLLM_TPU_MK_L47_SINK_OFF",
    }
)


def _qwen4_exp_compile_key_factors(vllm_config) -> dict:
    from . import envs
    from .ops import tp_ar_decode

    factors = dict(plan.compile_key_factors(vllm_config))
    exp_env = {}
    for name, getter in envs.environment_variables.items():
        if name == "VLLM_TPU_HOST_LEAN":
            continue
        try:
            val = getter()
            if name in _EXP_COMPILE_KEY_OMIT_WHEN_FALSE and not val:
                continue
            exp_env[name] = val
        except Exception:
            continue
    factors["experimental_env"] = exp_env
    ar_factors = tp_ar_decode.compile_factors()
    if ar_factors:
        factors["tp_ar_decode"] = ar_factors
    return factors


def register_runtime() -> None:
    """Register the runner-side extensions of the experimental model.

    Called by `Qwen38Runner.__init__` before `TPUModelRunner.__init__`, which
    selects the adapter and draft proposer and later computes the compile
    hash. Idempotent.
    """
    from vllm_torchtpu.compilation.tpu_compiler import register_compile_cache_key

    # The runner hands this model its inputs and cache through the adapter.
    from vllm_torchtpu.runner.model_adapters import register_model_adapter

    register_model_adapter(QWEN4_EXP_ARCHITECTURES, _make_adapter)
    # The adapter's metadata walk re-packs block tables by BlockTable version.
    from .runner.metadata import _install_block_table_version

    _install_block_table_version()

    # The MTP draft runs on this directory's copy of the EAGLE/MTP proposer.
    from vllm_torchtpu.spec_decode.proposer_registry import register_draft_proposer

    register_draft_proposer(("Qwen4ExpMTP",), _make_draft_proposer)

    # kernels/ and ops/ are hashed by the shared rule; the pooled cache layout
    # changes graph argument extents, and the model plan changes graphs.
    # VLLM_TPU_ENVS_FREEZE: the served reference read these flags through the
    # shared envs module, which the worker freezes after warmup.
    from vllm_torchtpu import envs as shared_envs  # experimental-env-read: freeze

    from . import envs

    shared_envs.register_freeze_hook(envs.freeze_reads)  # experimental-env-read: freeze
    shared_envs.register_freeze_hook(plan.freeze_reads)  # experimental-env-read: freeze

    register_compile_cache_key(
        "qwen4_exp",
        paths=(
            "vllm_torchtpu/models/qwen4_exp/experimental/pool_layout.py",
            "vllm_torchtpu/models/qwen4_exp/experimental/pd_staging.py",
            "vllm_torchtpu/models/qwen4_exp/experimental/pd_paired.py",
        ),
        env_factors=_qwen4_exp_compile_key_factors,
    )
    # VLLM_TPU_MEGAKERNEL: the megakernel knobs, which the served reference
    # hashed and froze with the shared envs module.
    shared_envs.register_freeze_hook(_freeze_mk_envs)  # experimental-env-read: freeze
    register_compile_cache_key(
        "qwen4_exp_megakernel", env_factors=_megakernel_compile_key_factors
    )
