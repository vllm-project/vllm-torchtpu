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
"""Config checks for the TPU Inkling2 text model (Inkling-2-Small).

Imported by ``register()``, so it imports neither torch nor transformers at
module level.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_torchtpu.models.inkling2_mini.config import TPUInkling2LoopConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# The quant config's registered name (quant.TPUInkling2QuantConfig, which
# imports JAX).
INKLING2_QUANT_METHOD = "inkling2"


class TPUInkling2Config(TPUInkling2LoopConfig):
    """The Inkling-2-Mini hook's checks, for the plain (non-loop) stack.

    The MXFP8 checkpoint's config.json declares an fp8 stub that
    ``TPUInkling2QuantConfig.override_quantization_method`` already claims
    by architecture, so no stub is mapped here.
    """

    quant_method = INKLING2_QUANT_METHOD
    stub_quant_methods = ()

    @classmethod
    def verify_and_update_config(cls, vllm_config: VllmConfig) -> None:
        super().verify_and_update_config(vllm_config)
        _use_linear_token_buckets(vllm_config)
        _use_vocab_parallel_sampling(vllm_config)
        _use_fast_compiled_call(vllm_config)


def _use_linear_token_buckets(vllm_config: VllmConfig) -> None:
    """Compiles the linear token buckets (TPU_TOKEN_BUCKET_LINEAR) unless
    compile sizes are given.

    A mixed step costs its bucket, not its rows. At the served 8192-token
    budget a step with one prompt of 4097-8191 tokens beside the decodes
    otherwise pads to 8192; the linear buckets (every 1024 above 2048) pad it
    by at most 1023.
    """
    compilation_config = vllm_config.compilation_config
    if compilation_config.compile_sizes is not None:
        return
    # Imports torch.
    from vllm_torchtpu.platforms.tpu_platform import default_token_paddings

    compilation_config.compile_sizes = list(
        default_token_paddings(vllm_config, linear=True)
    )


def _use_vocab_parallel_sampling(vllm_config: VllmConfig) -> None:
    """Samples from the LM head's vocabulary shards
    (``tpu_vocab_parallel_sampling="all"``) unless the key is given.

    The full-logits sampler all-gathers fp32 ``[rows, 201024]`` logits to every
    TP rank and draws noise over the whole vocabulary for one token per row;
    each rank samples its own 12564-token shard instead and only a few values
    per row cross TP. Greedy rows keep the exact argmax; sampled rows keep the
    distribution, from other draws of the noise.
    """
    # Imports torch.
    from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY

    additional_config = vllm_config.additional_config
    assert isinstance(additional_config, dict), type(additional_config)
    # runner.distributed_sampling.VocabParallelSamplingConfig.ALL
    additional_config.setdefault(VOCAB_PARALLEL_SAMPLING_KEY, "all")


def _use_fast_compiled_call(vllm_config: VllmConfig) -> None:
    """Dispatches the runner's compiled helpers (attention metadata, token
    substitution, sampling) straight to their guarded code
    (``tpu_compile.fast_compiled_call``) unless the section is given.

    They run on every decode step, each through Dynamo's frame evaluation
    otherwise, on the host chain that feeds the decode step.
    """
    # Imports no torch.
    from vllm_torchtpu.compilation import compile_options

    additional_config = vllm_config.additional_config
    assert isinstance(additional_config, dict), type(additional_config)
    additional_config.setdefault(compile_options.SECTION, {"fast_compiled_call": True})
