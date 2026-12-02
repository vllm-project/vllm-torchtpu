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
"""The Qwen3.5 config hook: TPU serving defaults for Qwen3.5 engines.

``TPUQwen35MoeConfig`` is registered in vLLM's ``MODELS_CONFIG_MAP`` for the
architectures in ``settings.ARCHITECTURES``, so vLLM calls it from
``VllmConfig.__post_init__`` (before the platform's
``check_and_update_config``) for those models only. It keeps vLLM's own
Qwen3.5 checks, validates ``additional_config["qwen3_5"]`` and applies the
TPU defaults below. Engines of other architectures get none of this.

Each default fills a value only when the user left it unset, so an explicit
command-line value always wins, and only on the engines it was measured on:
Qwen3.5-397B-A17B on TPU7x, in the roles and layouts of the validation
entries (``validation/``). Every other engine keeps main's behaviour.

- ``prefix_match_unit``: 128 tokens on a prefill (``kv_producer``) leg
  without prefill or decode context parallelism whose KV cache block size is
  a multiple of 128 tokens: ``--attention-backend CUSTOM`` at any TP (the
  entries' PP8 prefill legs), or the default backend at TP 1 and 2 with no
  ``--block-size`` or a multiple of 128. Every other engine keeps the unit
  unset, so a PCP prefill leg resolves its hash block size from its KV cache
  groups. The unit is finer
  than these legs' logical Mamba block, so it turns off main's GDN internal
  prefill checkpoints on them (``gdn_pool_layout.prefill_checkpoint_enabled``,
  ``TPU_GDN_PREFILL_CHECKPOINT``), and with them the checkpoint operands of
  the compiled GDN programs, so their compile-cache key differs from an
  engine with the unit unset. The unit was measured on a tree that had no
  such checkpoints. Pass ``--prefix-match-unit`` to choose another unit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from jax.experimental.pallas import tpu as pltpu
from vllm.model_executor.models.config import Qwen3_5ForConditionalGenerationConfig

from vllm_torchtpu import tpu_info
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen3_5 import settings

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


# The defaults were measured for this checkpoint shape (Qwen3.5-397B-A17B's
# text config) on TPU7x devices.
_CALIBRATED_SHAPE = {"num_experts": 512, "hidden_size": 4096, "num_hidden_layers": 60}
_CALIBRATED_CHIP = pltpu.ChipVersion.TPU_7X.value


def _chip_family() -> str | None:
    """This host's TPU chip (the ``pltpu.ChipVersion`` value, "7x" for
    TPU7x), or None when its accelerator type is unset or unrecognized.
    Never claims the chips."""
    chip_version = tpu_info.find_chip_version()
    return None if chip_version is None else chip_version.value


def _is_calibrated(model_config) -> bool:
    """Whether the defaults were measured for this checkpoint and device:
    the calibrated checkpoint shape on a TPU7x device. Any other shape, a
    smaller device or an unknown device keeps main's behaviour.

    The text config's fields are read directly: every Qwen3.5 MoE text
    config has them, so a renamed field fails at engine start instead of
    silently dropping the defaults."""
    text = model_config.hf_text_config
    shape = {
        "num_experts": text.num_experts,
        "hidden_size": text.hidden_size,
        "num_hidden_layers": text.num_hidden_layers,
    }
    return shape == _CALIBRATED_SHAPE and _chip_family() == _CALIBRATED_CHIP


def _block_size_may_not_fit_the_unit(vllm_config: VllmConfig) -> str | None:
    """Why this leg's KV cache block size may not be a multiple of 128
    tokens, or None when it is one.

    vLLM refuses a prefix_match_unit that does not divide the block size, at
    engine start. The TPU platform resolves the block after this hook, once
    the KV cache layout is known (``tpu_block_size_utils``): the leg's GDN
    state fit, or a larger ``--block-size``, rounded up to the attention
    backend's kernel block sizes. Whether that is a multiple of 128 is known
    here from the backend and TP:

    - CUSTOM runs 128- and 256-token kernel blocks, so the block is a multiple
      of 128 at any TP, dtype and ``--block-size``.
    - The default backend runs blocks of any size, so the block is the GDN
      state fit or the larger ``--block-size``, unrounded. For this
      checkpoint the fit is a multiple of 128 tokens at TP 1 and 2 (4352 and
      2176 with its float32 SSM state, 2304 and 1152 with a bfloat16 one) but
      not at TP 4 and 8 (1088 and 544, or 576 and 288).
    """
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    backend = vllm_config.attention_config.backend
    if backend == AttentionBackendEnum.CUSTOM:
        return None
    if backend not in (None, AttentionBackendEnum.FLASH_ATTN):
        return f"the {backend.name} backend's kernel block sizes are not known here"
    tp = vllm_config.parallel_config.tensor_parallel_size
    if tp > 2:
        return (
            "with the default attention backend the block is the GDN state "
            f"fit, which is not a multiple of 128 tokens at TP {tp}"
        )
    cache_config = vllm_config.cache_config
    if cache_config.user_specified_block_size and cache_config.block_size % 128:
        return (
            f"--block-size {cache_config.block_size} is not a multiple of 128, "
            "and the default attention backend uses it as it is when it "
            "exceeds the GDN state fit"
        )
    return None


def _describe_leg(vllm_config: VllmConfig) -> tuple[str, int, str]:
    """The attention backend, TP and --block-size the unit depends on, as logged."""
    backend = vllm_config.attention_config.backend
    cache_config = vllm_config.cache_config
    block_size = cache_config.block_size
    return (
        "default" if backend is None else backend.name,
        vllm_config.parallel_config.tensor_parallel_size,
        str(block_size) if cache_config.user_specified_block_size else "unset",
    )


def _apply_prefix_match_unit(vllm_config: VllmConfig, calibrated: bool) -> None:
    # Only a prefill (kv_producer) leg: its prefix hits can then land on any
    # 128-token boundary inside its large blocks (2176 tokens on the
    # validation entries' prefill legs). A decode leg and a mixed engine keep
    # vLLM's default.
    kv_cfg = vllm_config.kv_transfer_config
    if kv_cfg is None or kv_cfg.kv_role != "kv_producer":
        return
    cache_config = vllm_config.cache_config
    if cache_config.prefix_match_unit is not None:
        return
    # The measured prefill legs ran PP8 without context parallelism. With the
    # unit unset, a PCP or DCP leg resolves its hash block size from its KV
    # cache groups (the platform's PCP and DCP block-size patches).
    parallel_config = vllm_config.parallel_config
    pcp = parallel_config.prefill_context_parallel_size
    dcp = parallel_config.decode_context_parallel_size
    if pcp != 1 or dcp != 1 or not calibrated:
        logger.info(
            "Qwen3.5 prefix_match_unit left unset on this prefill leg: the "
            "128-token unit was measured for Qwen3.5-397B-A17B on TPU7x "
            "without context parallelism (this leg: calibrated checkpoint and "
            "device=%s, pcp=%d, dcp=%d).",
            calibrated,
            pcp,
            dcp,
        )
        return
    reason = _block_size_may_not_fit_the_unit(vllm_config)
    if reason is not None:
        logger.info(
            "Qwen3.5 prefix_match_unit left unset on this prefill leg: its KV "
            "cache block size may not be a multiple of 128 tokens (attention "
            "backend %s, tp=%d, --block-size %s): %s.",
            *_describe_leg(vllm_config),
            reason,
        )
        return
    cache_config.prefix_match_unit = 128
    logger.info(
        "Qwen3.5 prefix_match_unit set to 128 on this prefill leg (calibrated "
        "checkpoint and device, pcp=1, dcp=1, attention backend %s, tp=%d, "
        "--block-size %s). It is finer than the leg's logical Mamba block, so "
        "GDN internal prefill checkpoints are off on this leg; pass "
        "--prefix-match-unit to choose another unit.",
        *_describe_leg(vllm_config),
    )


def apply_serving_defaults(vllm_config: VllmConfig) -> None:
    """Fill the Qwen3.5 TPU serving defaults the user did not set."""
    calibrated = _is_calibrated(vllm_config.model_config)
    _apply_prefix_match_unit(vllm_config, calibrated)


class TPUQwen35MoeConfig(Qwen3_5ForConditionalGenerationConfig):
    """vLLM's Qwen3.5 checks, the Qwen3.5 settings, and the TPU defaults."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        # Fails at engine start on an unknown setting or a wrongly typed value.
        settings.get(vllm_config)
        apply_serving_defaults(vllm_config)
