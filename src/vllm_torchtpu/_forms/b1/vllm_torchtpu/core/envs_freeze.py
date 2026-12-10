# SPDX-License-Identifier: Apache-2.0
"""Knob values kept as module attributes once a process is warm (VLLM_TPU_ENVS_FREEZE).

``vllm_torchtpu.envs`` reads os.environ and parses the value on every
attribute read (measured about 2.4 us a read against 0.04 us for a module
attribute). The serving loop reads knobs a few hundred times a step on every
rank. ``freeze`` stores every knob's value once; the worker calls it at the
end of its warm-up and the engine core when ``EngineCore.__init__`` returns
(its workers are warm by then). A value read afterwards equals the one read
at that point; os.environ changes made later are not seen.
"""

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def freeze(where: str) -> None:
    """Freezes the knobs of this process (no-op without the knob)."""
    if not envs.VLLM_TPU_ENVS_FREEZE:
        return
    frozen, lazy = envs.freeze_envs()
    logger.info("q38 ENVS_FREEZE %s: %d knobs kept as module attributes, %d left lazy", where, frozen, lazy)


def patch_engine_core() -> bool:
    """Freezes the engine core's knobs when ``EngineCore.__init__`` returns.

    Called from the engine-core process entry point; idempotent; a no-op unless
    VLLM_TPU_ENVS_FREEZE is set."""
    if not envs.VLLM_TPU_ENVS_FREEZE:
        return False
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_q38_envs_freeze_patch", False):
        return True
    orig_init = EngineCore.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        freeze("engine core")

    EngineCore.__init__ = __init__
    EngineCore._q38_envs_freeze_patch = True
    return True
