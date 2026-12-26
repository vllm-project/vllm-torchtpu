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
"""Config hook of NemotronH on TPU.

It runs upstream's hook, then turns on this model's default
``--additional-config`` settings with ``setdefault``, so a value the user
passes still wins. Upstream's hook is imported when the hook runs:
``register()`` imports this module at plugin load, before vLLM's model configs
may be imported.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu.compilation import compile_options
from vllm_torchtpu.worker import cpu_pinning

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# The host-side dispatch options of `compile_options.CompileOptions` that this
# model turns on: they change how the same compiled programs are called, not
# what they compute. At 32 concurrent decodes the worker's host loop is as long
# as the device step, so host time it saves shortens the decode period.
_TPU_COMPILE_DEFAULTS = {
    "fast_compiled_call": True,
    "lean_aot_forward": True,
    "direct_split_call": True,
}


def apply_defaults(vllm_config: VllmConfig) -> None:
    # The runner package imports torch_tpu and vLLM's scheduler: kept off
    # plugin load.
    from vllm_torchtpu.runner import decode_only_buckets
    from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY

    additional = cast("dict[str, Any]", vllm_config.additional_config)
    section = additional.setdefault(compile_options.SECTION, {})
    # Any other type is the user's, and compile_options.get rejects it.
    if isinstance(section, dict):
        for key, value in _TPU_COMPILE_DEFAULTS.items():
            section.setdefault(key, value)
    # Every TP worker's host loop sits on the decode step's dispatch chain, and
    # an unpinned worker can drive its chip from the far NUMA node.
    additional.setdefault(cpu_pinning.KEY, True)
    # Each of the 8 TP workers' serving threads takes a whole core of its own:
    # floating over the node, one shared its core with another busy thread for
    # seconds at a time and ran its step ~10% slower, and every step waits for
    # the slowest worker.
    additional.setdefault(cpu_pinning.SERVING_CORE_KEY, True)
    # Each TP rank samples its own vocabulary shard and only per-row
    # candidates cross TP, instead of every rank gathering and sampling the
    # full [rows, vocab] logits (runner/distributed_sampling.py).
    additional.setdefault(VOCAB_PARALLEL_SAMPLING_KEY, "all")
    # Decode-sized programs run without the prefill branch of the 23 Mamba
    # mixers' per-layer lax.cond; a mixed step that small pays the next bucket.
    additional.setdefault(decode_only_buckets.KEY, True)


class TPUNemotronHForCausalLMConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        from vllm.model_executor.models.config import NemotronHForCausalLMConfig

        NemotronHForCausalLMConfig.verify_and_update_config(vllm_config)
        apply_defaults(vllm_config)
