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
"""Renderer pool size from the environment (VLLM_TPU_RENDERER_NUM_WORKERS).

The API server renders chat templates and tokenizes prompts on
``BaseRenderer._executor``, sized by ``model_config.renderer_num_workers``
(vLLM default 1). With one worker, a request's template waits behind another
request's tokenization. More workers run them side by side: the segment
tokenizer (segment_tokenize.py) holds its lock only for cache lookups and
inserts, and runs ``encode_batch_fast`` on a private backend copy outside it.

``ModelConfig.compute_hash()`` hashes ``renderer_num_workers`` (the pinned vLLM
does not list it in ``ignored_factors``), and that hash is part of the compile
cache key, so ``--renderer-num-workers`` recompiles. The override records the
value it replaced, and a wrapper hashes the config with that value. Workers
receive the config pickled and never rerun the platform hook, so the patch
registry installs the wrapper in the API server and in every worker while the
switch is on.
"""

import copy
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The renderer_num_workers value the override replaced, kept on the config.
ORIG_ATTR = "_tpu_orig_renderer_num_workers"


def patch_model_config_hash() -> bool:
    """Make ``ModelConfig.compute_hash()`` hash the recorded pre-override
    ``renderer_num_workers``. Returns False, patching nothing, while the
    switch is 0, so the patch registry retries it at the next stage."""
    if envs.VLLM_TPU_RENDERER_NUM_WORKERS == 0:
        return False
    from vllm.config import ModelConfig

    if getattr(ModelConfig, "_tpu_renderer_workers_hash_patch", False):
        return True
    original = ModelConfig.compute_hash

    def compute_hash(self) -> str:
        orig = getattr(self, ORIG_ATTR, None)
        if orig is None:
            return original(self)
        # Hash a shallow copy, as _patch_vllm_config_hash_ignore_diagnostics
        # does, so the live config keeps the value the renderer reads.
        proxy = copy.copy(self)
        proxy.renderer_num_workers = orig
        return original(proxy)

    ModelConfig.compute_hash = compute_hash
    ModelConfig._tpu_renderer_workers_hash_patch = True
    return True


def apply_renderer_num_workers(model_config: Any) -> None:
    """Set ``model_config.renderer_num_workers`` from the switch when it is
    above 0, without changing ``ModelConfig.compute_hash()``.

    Runs in every process that builds a VllmConfig; only the API server's
    renderer reads the value, so engine cores are unaffected.
    """
    workers = envs.VLLM_TPU_RENDERER_NUM_WORKERS
    if workers == 0 or model_config is None:
        return
    # vLLM's own check (vllm/config/model.py) ran on the pre-override value.
    multimodal_config = getattr(model_config, "multimodal_config", None)
    if (
        workers > 1
        and getattr(model_config, "runner_type", None) == "pooling"
        and getattr(multimodal_config, "mm_processor_cache_gb", 0) > 0
    ):
        raise ValueError(
            "VLLM_TPU_RENDERER_NUM_WORKERS > 1 cannot be used with the "
            "multimodal processor cache enabled for pooling models: the cache "
            "is not thread-safe. Unset it, or pass --mm-processor-cache-gb 0."
        )
    if model_config.renderer_num_workers == workers:
        return
    patch_model_config_hash()
    if getattr(model_config, ORIG_ATTR, None) is None:
        setattr(model_config, ORIG_ATTR, model_config.renderer_num_workers)
    logger.info(
        "VLLM_TPU_RENDERER_NUM_WORKERS: renderer pool %d -> %d workers.",
        model_config.renderer_num_workers,
        workers,
    )
    model_config.renderer_num_workers = workers
