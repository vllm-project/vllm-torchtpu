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
"""Run full speculative verify windows in the hd64 attention kernel's
fixed-length PREFILL stage.

Without it, a 1 + K token verify window runs in the kernel's MIXED stage,
whose 32-row query tile is sized for prefill chunks, so most of each tile is
padding. The runner already routes full verify windows to the middle
`request_distribution` segment when `_static_verify_q_len` is set (DeepSeek-V4
sets it from its own ops); this module sets it for head_dim 64 models whose
every attention kernel is built with a PREFILL stage of 1 + K queries.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.utils import verify_window_len

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)

# (is_draft, attention layer, impl) per built Pallas attention layer.
BuiltLayer = tuple[bool, Any, PallasAttentionBackendImpl]


def stage_len(runner: "TPUModelRunner", layers: Mapping[str, Any]) -> int | None:
    """1 + K if the target's attention kernels should be built with a PREFILL
    stage of that many queries, else None.

    Only head_dim 64 models whose every attention layer runs a Pallas RPA impl
    qualify, on TPU v7x, where it is measured. The runner routes rows by stage
    for all layers at once, and a kernel without the stage skips those rows.
    The hd64 kernel selects its stage with `pl.when` inside one kernel, so the
    stage launches no extra kernel; RPA v3 (other head sizes) launches one
    more `pallas_call` per layer for it, which is not measured. DeepSeek-V4
    sets the length from its own ops, and PCP, pipeline parallelism and the
    megakernel build their request distributions elsewhere, so they keep
    MIXED.
    """
    spec = runner.speculative_config
    if (
        spec is None
        or not envs.TPU_SPEC_STATIC_VERIFY
        or (
            runner._static_verify_q_len is not None
            and not runner._static_verify_from_stage
        )
        or runner._verify_prefill_stage_refused
        or runner.pcp_manager is not None
        or runner.parallel_config.pipeline_parallel_size > 1
        or runner._megakernel is not None
    ):
        return None
    impls = [getattr(layer, "impl", None) for layer in layers.values()]
    if not impls or not all(
        isinstance(impl, PallasAttentionBackendImpl) and impl.head_size == 64
        for impl in impls
    ):
        return None
    # The worker owns the TPU here, so read the chip from it: the host-side
    # tpu_info.get_chip_version() falls back to v7x when it cannot tell.
    if pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X:
        return None
    return verify_window_len(spec)


def route(
    runner: "TPUModelRunner", verify_len: int | None, built: list[BuiltLayer]
) -> None:
    """Route full verify windows to the PREFILL stage, or keep them in MIXED.

    `verify_len` is what `stage_len` returned for this build; the target
    kernels in `built` were built with that `chunk_prefill_size`. With None
    the build dropped a stage an earlier build enabled (the megakernel is
    created after the first build). Otherwise the windows go to PREFILL only
    if every kernel that reads the target's request distribution has the
    stage: the DFlash/DSpark context-KV update and an EAGLE draft's first
    pass attend with it too. If one lacks it, the target kernels are rebuilt
    without the stage; the registry keeps the unused PREFILL variant, which
    costs no compile time since nothing calls it.
    """
    if verify_len is None:
        runner._static_verify_q_len = None
        runner._static_verify_from_stage = False
        logger.info(
            "Speculative verify windows move back to the MIXED stage: the "
            "kernels were rebuilt after a gate turned false (megakernel "
            "created: %s).",
            runner._megakernel is not None,
        )
        return
    stages: dict[str, set[str | None]] = {}
    for is_draft, _, impl in built:
        role = "draft" if is_draft else "target"
        stages.setdefault(role, set()).add(impl.fixed_length_stage(verify_len))
    if runner.reorder_batch_threshold == 1 and all(
        found == {"prefill"} for found in stages.values()
    ):
        runner._static_verify_q_len = verify_len
        runner._static_verify_from_stage = True
        logger.info(
            "Speculative verify windows of %d tokens run in the attention "
            "kernels' PREFILL stage.",
            verify_len,
        )
        return
    runner._static_verify_q_len = None
    runner._static_verify_from_stage = False
    runner._verify_prefill_stage_refused = True
    for is_draft, attn_layer, impl in built:
        if not is_draft and impl.chunk_prefill_size is not None:
            impl.chunk_prefill_size = None
            impl.initialize_kernel(attn_layer)
    logger.info(
        "Speculative verify windows stay in the MIXED stage: the fixed-length "
        "stage each role's kernels have for %d queries is %s, and "
        "reorder_batch_threshold is %d (PREFILL needs 1).",
        verify_len,
        stages,
        runner.reorder_batch_threshold,
    )
