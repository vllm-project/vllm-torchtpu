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
# pyrefly: ignore-errors
"""Shared-core interface implementations for experimental Qwen3.8-Flash.

This package's `register()` (`experimental/__init__.py`) registers the
architectures and the MTP draft by path, and the runner hooks
(`make_adapter`, `setup_runner`) through functions that import this package
on first use (the model directory contract). `setup_runner` calls
`register_runtime()` before the stock runner builds anything, in every
process that serves the model.
"""

from . import plan

QWEN4_EXP_ARCHITECTURES = (
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
)


def make_adapter(runner):
    """The model adapter: inputs, cache and runner steps (`ModelHooks`)."""
    # Deferred: inputs imports the model cache, which only a runner needs.
    from .inputs import Qwen4ExpAdapter

    return Qwen4ExpAdapter(runner)


def setup_runner(vllm_config) -> None:
    """The runner hooks' setup, at the start of `TPUModelRunner.__init__`:
    bind the worker's plan (every feature the runner steps, the drafter and
    the model read; the config hook bound it in the engine process only) and
    register the runtime extensions."""
    if vllm_config is not None:
        plan.bind(vllm_config)
    register_runtime()


def register_runtime() -> None:
    """Register the runner-side extensions of the experimental model.

    Called from `setup_runner` at the start of `TPUModelRunner.__init__`,
    which selects the draft proposer and later the adapter, and computes the
    compile hash. Idempotent.
    """
    from vllm_torchtpu.compilation.tpu_compiler import register_compile_cache_key

    # The adapter (`make_adapter`) and this setup are registered by the model
    # directory's `register()`.
    # The adapter's metadata walk re-packs block tables by BlockTable version.
    from .runner.metadata import _install_block_table_version

    _install_block_table_version()

    # No draft proposer is registered here: registering this directory's
    # copy needs the draft proposer hook (#3380), and #3218 adds that
    # registration on top of it. Until then the config hook rejects
    # speculative decoding for a model plan (the shared Eagle3Proposer does
    # not feed the tier's MTP draft its hc_count * H wide hidden state).

    # kernels/ and ops/ are hashed by the shared rule; the pooled cache layout
    # changes graph argument extents, and the model plan (every feature,
    # megakernel options included) changes graphs.
    register_compile_cache_key(
        "qwen4_exp",
        paths=(
            "vllm_torchtpu/models/qwen4_exp/experimental/pool_layout.py",
            # The bodies of the custom ops these two build (ops/jax_ops.py).
            "vllm_torchtpu/models/qwen4_exp/experimental/moe_decode.py",
            "vllm_torchtpu/models/qwen4_exp/experimental/sample/candidate_sampling.py",
        ),
        env_factors=plan.compile_key_factors,
    )
