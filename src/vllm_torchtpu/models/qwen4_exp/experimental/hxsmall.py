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
"""HXSMALL switches: five small bitwise-equal Qwen3.8 decode levers.

Each lever is behind its own registered, hashed, strict env key ("0" default,
"1" on, anything else raises):

  VLLM_TPU_HXS_GLUE_TRIM     whole-step forward glue outside the kernel (one
                             padded ring read; ring ids padded to whole DMA
                             batches).
  VLLM_TPU_HXS_LEAN_DRAFT    lean MTP draft: all-zero (pad) rows route to no
                             routed expert in the draft's fused MoE.
  VLLM_TPU_HXS_VERIFY_FUSE   vocabulary-parallel verify glue in fewer gathers.
  VLLM_TPU_HXS_AR0ST         in-kernel: the last routed expert's twin half
                             starts the hier=2 all-reduce round 0.
  VLLM_TPU_HXS_RUNNER_HOIST  runner input programs (device part).

A key is read when the program that uses it is traced. When a key engages,
`engage` logs one line per process and key: 'q38 HXSMALL <KEY> engaged: ...'.
"""

from __future__ import annotations

import logging
import math
from typing import Any

KEYS = (
    "VLLM_TPU_HXS_GLUE_TRIM",
    "VLLM_TPU_HXS_LEAN_DRAFT",
    "VLLM_TPU_HXS_VERIFY_FUSE",
    "VLLM_TPU_HXS_AR0ST",
    "VLLM_TPU_HXS_RUNNER_HOIST",
)
ENGAGE_PREFIX = "q38 HXSMALL "
ARMED_PREFIX = "q38 HXSMALL armed "

logger = logging.getLogger("vllm.vllm_torchtpu.hxsmall")

_ENGAGED: set[str] = set()


def on(key: str) -> bool:
    """True iff the registered strict key `key` is "1".

    The registry getter is called directly, so the value is read at trace time
    and not through the registry's optional attribute cache.
    """
    assert key in KEYS, key
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs

    return envs.environment_variables[key]() == "1"


def engage(key: str, detail: str) -> None:
    """Log the engagement line of `key`, once per process (at trace time)."""
    assert key in KEYS, key
    if key in _ENGAGED:
        return
    _ENGAGED.add(key)
    logger.info("%s%s engaged: %s", ENGAGE_PREFIX, key, detail)


def armed_line(tag: str) -> str:
    """Log and return the armed state of every HXSMALL key (keys on or off).

    A key whose value does not parse prints `error(<type>)` instead of raising,
    so a bad value never stops an engine start at bind.
    """
    vals = []
    for key in KEYS:
        try:
            vals.append(f"{key}={'1' if on(key) else '0'}")
        except Exception as e:  # noqa: BLE001
            vals.append(f"{key}=error({type(e).__name__})")
    msg = f"{ARMED_PREFIX}(whole step {tag}): {' '.join(vals)}"
    logger.info(msg)
    return msg


def ring_tag_batch_pad(count: int) -> int:
    """Pad a ring-tag id vector length to a whole DMA batch when
    ``VLLM_TPU_QSA_RING_DMA_BATCH`` is set; unchanged otherwise."""
    from vllm_torchtpu.models.qwen4_exp.experimental import envs

    override = envs.VLLM_TPU_QSA_RING_DMA_BATCH
    if not override:
        return count
    b = 1 << (int(override).bit_length() - 1)
    return int(math.ceil(count / b) * b)


def read_ring_and_tags_padded(
    pool: Any, ids: Any, ring_elements: int, tag_elements: int
) -> tuple[Any, Any]:
    """``qsa_state.read_ring_and_tags`` with ``ids`` zero-padded to whole DMA
    batches and the padding rows cropped off (bit-identical)."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.qsa_state import (
        read_ring_and_tags,
    )

    n = int(ids.shape[0])
    m = ring_tag_batch_pad(n)
    if m != n:
        ids = jnp.pad(ids, (0, m - n))
    ring, tags = read_ring_and_tags(pool, ids, ring_elements, tag_elements)
    return ring[:n], tags[:n]


def write_ring_and_tags_padded(pool: Any, ring: Any, tags: Any, ids: Any) -> Any:
    """``qsa_state.write_ring_and_tags`` with rows zero-padded to whole DMA
    batches (padding id 0 writes nothing, so pool bytes are identical)."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.qsa_state import (
        write_ring_and_tags,
    )

    n = int(ids.shape[0])
    m = ring_tag_batch_pad(n)
    if m != n:
        ids = jnp.pad(ids, (0, m - n))
        ring = jnp.pad(ring, ((0, m - n), (0, 0)))
        tags = jnp.pad(tags, ((0, m - n), (0, 0)))
    return write_ring_and_tags(pool, ring, tags, ids)
