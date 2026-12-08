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
"""PyTorch/vLLM runtime driver for the Qwen3.8 megakernel."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_DRIVER_EXPORTS = frozenset(
    {
        "MegakernelDriver",
        "MegakernelSetupError",
        "register_megakernel_driver",
    }
)


def is_megakernel_requested(
    raw_env: Any = None, additional_config: Any = None
) -> bool:
    """Return True when megakernel is enabled via env var or additional_config."""
    norm_env = str(raw_env or "").strip().lower()
    if norm_env and norm_env not in ("0", "false", "no", "off", "none"):
        return True
    if isinstance(additional_config, dict):
        mk_cfg = additional_config.get("megakernel")
        if isinstance(mk_cfg, dict):
            en = mk_cfg.get("enabled", True)
            if isinstance(en, str):
                return en.strip().lower() not in (
                    "",
                    "0",
                    "false",
                    "no",
                    "off",
                    "none",
                )
            return bool(en)
        if isinstance(mk_cfg, str):
            return mk_cfg.strip().lower() not in (
                "",
                "0",
                "false",
                "no",
                "off",
                "none",
            )
        if mk_cfg:
            return True
    return False


def _is_megakernel_requested(runner: Any = None) -> bool:
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs

    add_cfg = None
    if runner is not None:
        vllm_cfg = getattr(runner, "vllm_config", None)
        add_cfg = getattr(vllm_cfg, "additional_config", None)
    return is_megakernel_requested(envs.VLLM_TPU_MEGAKERNEL, add_cfg)


def maybe_create(runner: Any) -> Any:
    """Create a megakernel driver for `runner` if enabled, importing lazily."""
    if not _is_megakernel_requested(runner):
        return None
    try:
        from . import qwen38_driver  # noqa: F401  (registers Qwen4ExpForCausalLM)
    except Exception:  # fail closed: a broken optional driver must not stop serving
        from vllm_torchtpu.logger import init_logger

        init_logger(__name__).exception(
            "Qwen3.8 megakernel driver unavailable; stock path"
        )
    from .driver import maybe_create as _driver_maybe_create

    return _driver_maybe_create(runner)


def make_typed_step_wrapper(
    fn_name: str,
    step_fn: Callable[..., Any],
    num_inputs: int,
    num_outputs: int,
) -> Callable[..., Any]:
    """Synthesize a fixed-arity `jax.Array`-annotated wrapper for `JaxCallable`."""
    import jax

    args = [f"x{i}" for i in range(num_inputs)]
    ret = "tuple[" + ", ".join(["jax.Array"] * num_outputs) + "]"
    src = (
        f"def {fn_name}({', '.join(a + ': jax.Array' for a in args)}) -> {ret}:\n"
        f"    return _step_fn({', '.join(args)})\n"
    )
    ns: dict[str, Any] = {"jax": jax, "_step_fn": step_fn}
    exec(compile(src, f"<{fn_name}>", "exec"), ns)  # noqa: S102
    return ns[fn_name]


def __getattr__(name: str) -> Any:
    if name in _DRIVER_EXPORTS:
        from . import driver

        return getattr(driver, name)
    if name == "sharded_jax_callable":
        from vllm_torchtpu.megakernel.adapter.jax_bridge import sharded_jax_callable

        return sharded_jax_callable
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MegakernelDriver",
    "MegakernelSetupError",
    "make_typed_step_wrapper",
    "maybe_create",
    "register_megakernel_driver",
    "sharded_jax_callable",
]
