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
"""Lists, at engine start, the switches set in the environment that this tree
does not read.

A recipe written for another tree keeps exporting switches this tree has
dropped, and nothing fails: the run silently goes without the behaviour. The
engine core logs every set variable under the switch prefixes (TPU_,
VLLM_TPU_, XCLIMB_) that no source file of this package names and vLLM does
not register, with what dropped it when known.
"""

import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)

SWITCH_PREFIXES = ("TPU_", "VLLM_TPU_", "XCLIMB_")

# Set by the TPU VM, GKE or the launcher for libtpu and the TPU runtime; no
# switch of ours.
RUNTIME_OWNED = frozenset(
    {
        "TPU_ACCELERATOR_TYPE",
        "TPU_CHIPS_PER_HOST_BOUNDS",
        "TPU_CHIPS_PER_PROCESS_BOUNDS",
        "TPU_HOST_BOUNDS",
        "TPU_LIBRARY_PATH",
        "TPU_MIN_LOG_LEVEL",
        "TPU_ML_PLATFORM",
        "TPU_NAME",
        "TPU_PROCESS_ADDRESSES",
        "TPU_PROCESS_BOUNDS",
        "TPU_PROCESS_PORT",
        "TPU_RUNTIME_METRICS_PORTS",
        "TPU_SKIP_MDS_QUERY",
        "TPU_STDERR_LOG_LEVEL",
        "TPU_TOPOLOGY",
        "TPU_TOPOLOGY_WRAP",
        "TPU_TYPE",
        "TPU_VISIBLE_CHIPS",
        "TPU_VMODULE",
        "TPU_WORKER_HOSTNAMES",
        "TPU_WORKER_ID",
    }
)

_RULING_462 = "dropped with the vLLM 0.34 scheduler port (Ruling 462, b0bab1bf25)"

# Switches this tree once read, and what took their place.
DROPPED = {
    "TPU_PREFIX_AWARE_STEP_FILL": (
        f"same-step tail fill of the long-prefill cap; {_RULING_462}"
    ),
    "TPU_PREFIX_AWARE_TIER_WARMTH": (
        f"offload-tier warmth in warmest-first ranking; {_RULING_462}; the "
        "long-prefill cap counts the tier"
    ),
    "TPU_PREFIX_AWARE_TIER_PROBE_MAX_CHUNKS": (
        f"tier-warmth probe length; {_RULING_462}"
    ),
    "VLLM_TPU_FOLLOW_SHARED_PREFIX": (
        f"follow a shared prefix; {_RULING_462}; the shared-prefix hold also "
        "holds a prompt behind one admitted in the same pass"
    ),
    "TPU_PREFIX_AWARE_MAX_WAIT_S": f"warmest-first aging; {_RULING_462}",
    "TPU_SCHED_KV_PREFETCH_WAITING": (
        f"decode KV prefetch scheduler; {_RULING_462}; vLLM's "
        "--max-num-inflight-kv-loads"
    ),
    "TPU_SCHED_KV_PREFETCH_RESERVE_BLOCKS": (
        f"decode KV prefetch scheduler; {_RULING_462}"
    ),
    "XCLIMB_SCHED_MAX_RUNNING_REQS": (
        f"decode running cap; {_RULING_462}; vLLM's --max-num-active-seqs"
    ),
    "XCLIMB_SCHED_KV_PREFETCH_WAITING": f"decode KV prefetch; {_RULING_462}",
    "XCLIMB_SCHED_KV_PREFETCH_RESERVE_BLOCKS": f"decode KV prefetch; {_RULING_462}",
    "XCLIMB_PREFIX_AWARE_MAX_LONG_RUNNING": (
        f"host-only long-prefill cap override; {_RULING_462}"
    ),
}

_NAME = re.compile(rb"""["']((?:TPU_|VLLM_TPU_|XCLIMB_)[A-Z0-9_]+)["']""")


def names_read_by_package(root: Path, skip: Iterable[Path] = ()) -> set[str]:
    """Switch names any source file under ``root`` quotes, except ``skip``."""
    skipped = {p.resolve() for p in skip}
    names: set[str] = set()
    for path in root.rglob("*.py"):
        if path.resolve() in skipped:
            continue
        try:
            names.update(name.decode() for name in _NAME.findall(path.read_bytes()))
        except OSError:
            continue
    return names


def unread_switches(
    environ: Mapping[str, str], read: set[str]
) -> list[tuple[str, str, str | None]]:
    """``(name, value, what dropped it)`` for each set switch nobody reads,
    known drops first, then by name."""
    out = [
        (name, value, DROPPED.get(name))
        for name, value in environ.items()
        if name.startswith(SWITCH_PREFIXES)
        and name not in read
        and name not in RUNTIME_OWNED
    ]
    out.sort(key=lambda item: (item[2] is None, item[0]))
    return out


def log_unread_switches(environ: Mapping[str, str] | None = None) -> None:
    """Logs the set switches this tree and vLLM do not read."""
    import vllm.envs as vllm_envs

    package = Path(__file__).resolve().parent
    read = names_read_by_package(package, skip=[Path(__file__)])
    read.update(vllm_envs.environment_variables)
    found = unread_switches(os.environ if environ is None else environ, read)
    if not found:
        logger.info("Switches set but not read by this tree: none.")
        return
    logger.warning(
        "Switches set but not read by this tree: %s",
        "; ".join(
            f"{name}={value} ({why})" if why else f"{name}={value}"
            for name, value, why in found
        ),
    )
