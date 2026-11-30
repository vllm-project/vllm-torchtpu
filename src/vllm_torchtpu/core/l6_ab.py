# SPDX-License-Identifier: Apache-2.0
"""Plain L6 host-lever registry and step-state shim (Wave 20 pure-host stack).

Supports all pure-host L6 levers (``seedspec``, ``envcache``, ``mkctx``,
``ptrims``, ``steady``, ``setupfree``, ``adcarry``, ``fctx``, ``mtpfast``)
with the same plain semantics established by BLSTACK-SEED:

* each lever's env value is read once (``_resolve``, on first use) and is the
  lever's state for the process life: unset / "0" = off, "1" = on;
* "ab:<classes>" (in-run A/B windows) is REFUSED with a ValueError at the first
  read, never silently treated as on or off;
* ``ACTIVE`` is True iff at least one lever is configured on (zero-overhead
  fast-exit check on hot paths when all levers are off);
* ``step_seq()`` advances monotonically at each worker ``begin_step()``;
* ``check_allowed()`` honors ``VLLM_TPU_L6_CHECK_STEPS`` (0 = unlimited when a
  lever's ``*_CHECK`` is set; > 0 = bounded to the first N worker steps);
* ``note`` keeps host-only integer counters (no device work, no compiled
  program, not part of the compile key).
"""

from __future__ import annotations

import os

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LEVERS: dict[str, str] = {
    # HCDEC-HOSTADM SEED-SPEC (runner/l6_seedspec.py): speculative GDN block-edge seed.
    "seedspec": "VLLM_TPU_L6_SEED_SPEC",
    # Wave 20 pure-host L6 decode host-diet stack (all default-OFF, compile-ignored):
    # core/l6_envcache.py: memoize vllm_torchtpu.envs.__getattr__ in workers.
    "envcache": "VLLM_TPU_L6_ENVS_CACHE",
    # runner/l6_mk.py: memoized MK whole-step contexts + _whole_eligible + single wsc import.
    "mkctx": "VLLM_TPU_L6_MK_CTX",
    # runner/l6_ptrims.py: cached _prepare_inputs token indices + vectorized mamba_slots/comb.
    "ptrims": "VLLM_TPU_L6_PREP_TRIMS",
    # runner/l6_steady.py: steady-step AttentionMetadata/block-table/mamba reuse + reorder/count.
    "steady": "VLLM_TPU_L6_STEADY_STEP",
    # runner/l6_setupfree.py: ping-pong refcount-checked AttentionMetadata object sets.
    "setupfree": "VLLM_TPU_L6_SETUP_FREE",
    # runner/adapt_carry.py: pure-host Qwen4ExpAdapter identity scalars + steady n-gram window reuse.
    "adcarry": "VLLM_TPU_L6_ADAPT_CARRY",
    # runner/fast_forward_context.py: cached vLLM ForwardContext shallow-copy reuse.
    "fctx": "VLLM_TPU_L6_FAST_FWD_CTX",
    # spec_decode/eagle3.py + megakernel_runtime/qwen38_mtp_persistent.py: pure-host fast path
    # for VLLM_TPU_MK_MTP_PERSISTENT_ALL_STEPS=1 (direct callable, cached weights, skip redundant casts/ctxs).
    "mtpfast": "VLLM_TPU_L6_MTP_ALL_STEPS_FAST",
    # runner/l6_steady_prep.py: steady-step schedule/QSL, rejected-idx H2D, and mamba slot H2D reuse.
    "steadyprep": "VLLM_TPU_L6_STEADY_PREP",
    # runner/l6_steady_prep.py + tpu_runner.py: vectorized numpy commit for all batch sizes.
    "fastcommit": "VLLM_TPU_L6_FAST_COMMIT",
    # spec_decode/eagle3.py: skip dead host numpy math on async draft prepare_inputs.
    "draftprep": "VLLM_TPU_L6_DRAFT_PREP_FAST",
}

_SUMMARY_EVERY = 1000  # speculative seeds ("<lever>.spec" notes) between count summaries
ACTIVE: bool = False
_state: dict = {
    "resolved": False,
    "on": {},
    "counts": {},
    "engaged": set(),
    "seq": 0,
    "check_steps": 0,
}


def _parse(lever: str, raw: str) -> bool:
    v = raw.strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    if v.startswith("ab:"):
        raise ValueError(
            f"{LEVERS[lever]}={raw!r}: in-run A/B windows (ab:) are not supported on this tree "
            "(q38 BLSTACK-SEED l6_ab shim); use 1 (on) or 0 / unset (off)"
        )
    raise ValueError(f"{LEVERS[lever]}={raw!r}: expected 1 (on) or 0 / unset (off)")


def _parse_check_steps() -> int:
    raw = os.environ.get("VLLM_TPU_L6_CHECK_STEPS", "").strip()
    if not raw:
        return 0
    v = int(raw)
    if v < 0:
        raise ValueError(f"VLLM_TPU_L6_CHECK_STEPS must be >= 0, got {v}")
    return v


def _resolve() -> None:
    """Read every lever's env value (again): the state for the process life."""
    global ACTIVE
    on_map = {lever: _parse(lever, os.environ.get(env, "")) for lever, env in LEVERS.items()}
    _state["on"] = on_map
    _state["counts"] = {}
    _state["engaged"] = set()
    _state["seq"] = 0
    _state["check_steps"] = _parse_check_steps()
    _state["resolved"] = True
    ACTIVE = any(on_map.values())


def configured(lever: str) -> bool:
    """The lever's env value is set to on (the only configured state here)."""
    if not _state["resolved"]:
        _resolve()
    return bool(_state["on"].get(lever, False))


def on(lever: str) -> bool:
    """The lever's state (= configured: no A/B windows on this tree). Logs the engagement line once."""
    st = configured(lever)
    if st and lever not in _state["engaged"]:
        _state["engaged"].add(lever)
        logger.info("q38 BLSTACK %s ENGAGED (%s=1, plain; ab: refused)", lever, LEVERS[lever])
    return st


def begin_step(role: str = "worker") -> None:
    """Advance the worker step counter (resolved lazily on first call)."""
    if not _state["resolved"]:
        _resolve()
    _state["seq"] += 1


def step_seq() -> int:
    """Current worker step sequence number (1-based after the first begin_step)."""
    return int(_state["seq"])


def check_allowed() -> bool:
    """Whether L6 CHECK mode is allowed on this step (bounded by VLLM_TPU_L6_CHECK_STEPS if > 0)."""
    if not _state["resolved"]:
        _resolve()
    limit = _state["check_steps"]
    return limit == 0 or _state["seq"] <= limit


def note(lever: str, key: str, n: int = 1) -> None:
    """Host-only counter ``<lever>.<key> += n``; a count summary every _SUMMARY_EVERY speculative seeds."""
    counts = _state["counts"]
    name = f"{lever}.{key}"
    counts[name] = counts.get(name, 0) + int(n)
    if key == "spec" and counts[name] % _SUMMARY_EVERY == 0:
        pre = lever + "."
        logger.info(
            "q38 BLSTACK %s counts %s",
            lever,
            " ".join(f"{k[len(pre):]}={v}" for k, v in sorted(counts.items()) if k.startswith(pre)),
        )


def counts() -> dict[str, int]:
    return dict(_state["counts"])
