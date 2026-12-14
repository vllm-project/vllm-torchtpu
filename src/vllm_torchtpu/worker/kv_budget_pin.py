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
"""Reuse the KV-cache byte budget of an earlier start with the same config, so
HBM measurement noise does not move the KV block count and the compile hash.
See `kv_budget_pin` in docs/user_guide/compilation_cache.md."""

import json
import math
import os

from vllm.config import VllmConfig

from vllm_torchtpu import model_features
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def record_path(vllm_config: VllmConfig) -> str:
    """This rank's record: under vLLM's config factors plus the TPU compile
    hash without the KV size (`tpu_compilation_cache_subdir`) and the
    `gpu_memory_utilization`, which neither hash covers, one file per rank and
    data-parallel index."""
    from vllm_torchtpu.compilation.tpu_compiler import tpu_compilation_cache_subdir

    subdir = tpu_compilation_cache_subdir(
        vllm_config, "kv_budget_pin", include_kv=False
    )
    gmu = vllm_config.cache_config.resolved_gpu_memory_utilization
    pc = vllm_config.parallel_config
    return os.path.join(
        subdir,
        f"gpu_memory_utilization_{gmu!r}",
        f"rank_{pc.rank}_{pc.data_parallel_index}.json",
    )


def choose_budget(measured: int, recorded: int | None, tolerance: float) -> int:
    """The budget to use: `recorded` if it fits and is within `tolerance` of
    `measured`, else `measured`."""
    if recorded is None or recorded <= 0 or tolerance <= 0:
        return measured
    if recorded <= measured and recorded >= measured * (1.0 - tolerance):
        return recorded
    return measured


def pin_kv_budget(vllm_config: VllmConfig, measured: int) -> int:
    """Return this rank's KV byte budget for this start and record it.

    Every rank reads and writes its own record before the cross-rank minimum,
    so each rank's input to that minimum stays fixed across starts. Off unless
    ``SharedFeatures.kv_budget_pin_tolerance`` is positive.
    """
    tol = model_features.current().kv_budget_pin_tolerance
    if not (math.isfinite(tol) and 0.0 <= tol < 1.0):
        raise ValueError(
            f"kv_budget_pin_tolerance must be finite and in [0, 1), got {tol!r}"
        )
    if tol == 0.0 or measured <= 0:
        return measured
    path = record_path(vllm_config)
    recorded = None
    try:
        if os.path.isfile(path):
            with open(path) as f:
                recorded = int(json.load(f)["bytes"]) or None
    except (OSError, ValueError, TypeError, KeyError) as e:
        # A record this start cannot read (corrupt, not a JSON object, or no
        # byte count) is treated as missing and replaced below.
        logger.warning("KV budget pin %s: ignoring unreadable record: %s", path, e)

    chosen = choose_budget(measured, recorded, tol)
    logger.info(
        "KV budget pin %s: measured=%d recorded=%s -> using %d (%s)",
        path,
        measured,
        recorded,
        chosen,
        "pinned" if recorded is not None and chosen == recorded else "new",
    )
    if chosen != recorded:
        # A unique temp file per attempt, replaced atomically and removed on
        # failure: hosts sharing a cache root may write the same record.
        from vllm.model_executor.model_loader.weight_utils import atomic_writer

        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with atomic_writer(path) as f:
                f.write(json.dumps({"bytes": chosen}))
        except OSError as e:
            logger.warning("Could not record KV budget pin %s: %s", path, e)
    return chosen
