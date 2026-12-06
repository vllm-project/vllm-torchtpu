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
"""Switches of the GLM DCP fold (distributed/kv_transfer/raiden/glm_dcp_fold.py).

A GLM DCP producer at DCP size S feeds a decode at DCP size S / N: the
producer ships whole pages and the decode re-deals every group of N landed
pages into its own interleave in HBM. The Raiden connector, its scheduler
mixin and the worker read the fold's switches here; every other name reads
through to `vllm_torchtpu.envs`.

These are declared apart from envs.py because traced layer code calls
functions of envs.py, so envs.py is among the files Dynamo traces and vLLM
hashes the text of every traced file into each program's compile key, and
because every name envs.py registers enters the TPU compile hash. The compile
key takes the fold's sources and switches only on a start that arms the fold
(`armed()`, compilation/tpu_compiler.compute_tpu_compilation_hash), so a
start with the fold off keeps the key of the tree without it.

On this tree the fold rides on TPU_RAIDEN_GLM_DCP_IDENTITY, which both peers
keep on: that switch is the whole-page contract the indexer K cache layout
(kernels/deepseek_v4/streamindex_topk/streamindex_topk.py, indexer_kv_layout)
and the interleave guard (vllm_torchtpu/__init__.py) read, and both files are
in the compile key. TPU_RAIDEN_GLM_DCP_FOLD = N > 1 then replaces the identity
transfer's same-index shipping with the fold.
"""

import functools
import os
from typing import TYPE_CHECKING, Any

from vllm_torchtpu import envs as _envs
from vllm_torchtpu.envs import env_bool, env_nonnegative_int

if TYPE_CHECKING:
    TPU_RAIDEN_GLM_DCP_FOLD: int = 0
    TPU_RAIDEN_GLM_DCP_FOLD_CHECK: int = 0
    TPU_RAIDEN_GLM_DCP_FOLD_CHECK_MAX: int = 200
    TPU_RAIDEN_GLM_DCP_FOLD_FLUSH_WAIT: bool = False
    TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES: str = ""
    TPU_RAIDEN_GLM_DCP_FOLD_WIRE: str = ""

environment_variables: dict[str, Any] = {
    # A GLM DCP producer at DCP size S feeds a decode at DCP size S / N (N =
    # this value; 0 or 1 = off), at the same page and interleave: each
    # producer rank ships its pages whole to the decode ranks holding its
    # shard, and the decode folds every group of N landed pages into its own
    # interleave in HBM before the request runs (raiden/glm_dcp_fold.py).
    # Both peers set the same value and keep TPU_RAIDEN_GLM_DCP_IDENTITY on.
    "TPU_RAIDEN_GLM_DCP_FOLD": env_nonnegative_int("TPU_RAIDEN_GLM_DCP_FOLD", 0),
    # Transfer check of the fold: one load in N (0 = off) logs per-chunk byte
    # digests of the producer's source pages and of the decode's folded
    # pages, over every pool and per pool role (latent, rotary, index), for
    # an offline comparison under the fold's mapping
    # (scripts/glm_dcp_fold_check_digests.py). At most
    # TPU_RAIDEN_GLM_DCP_FOLD_CHECK_MAX loads a rank are checked.
    "TPU_RAIDEN_GLM_DCP_FOLD_CHECK": env_nonnegative_int(
        "TPU_RAIDEN_GLM_DCP_FOLD_CHECK", 0
    ),
    "TPU_RAIDEN_GLM_DCP_FOLD_CHECK_MAX": env_nonnegative_int(
        "TPU_RAIDEN_GLM_DCP_FOLD_CHECK_MAX", 200
    ),
    # Before a fold is dispatched, wait for the pools' pending writes to
    # execute, not only to be enqueued.
    "TPU_RAIDEN_GLM_DCP_FOLD_FLUSH_WAIT": env_bool(
        "TPU_RAIDEN_GLM_DCP_FOLD_FLUSH_WAIT", default=False
    ),
    # Timing probe of the fold's landing, outputs not valid: a comma list of
    # one decode TP rank a DCP shard, in shard order (rank % DCP == position).
    # Only those ranks receive and fold; the other lanes skip their receive
    # and report the load done with stale pages. Both peers must set it.
    "TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES": lambda: os.getenv(
        "TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES", ""
    ).strip(),
    # The fold's wire form. Unset: each producer rank ships its page to every
    # decode lane of its shard (g copies). "lane": producer rank r ships its
    # page to decode TP rank r alone, which needs the producer's DCP size equal
    # to the decode's TP size, and the fold program exchanges the g lanes'
    # slots of each group over the lane axis of the decode's DCP mesh by
    # remote DMA (raiden/glm_dcp_fold_push.py). Both peers must set the same
    # value.
    "TPU_RAIDEN_GLM_DCP_FOLD_WIRE": lambda: os.getenv(
        "TPU_RAIDEN_GLM_DCP_FOLD_WIRE", ""
    )
    .strip()
    .lower(),
}


@functools.cache
def _cached(name: str) -> Any:
    return environment_variables[name]()


def __getattr__(name: str) -> Any:
    """A switch declared here, read like envs.py reads its own (cached once
    `envs.enable_envs_cache()` has run); any other name from envs.py."""
    if name in environment_variables:
        if hasattr(_envs.__getattr__, "cache_info"):
            return _cached(name)
        return environment_variables[name]()
    return getattr(_envs, name)


def __dir__() -> list[str]:
    return list(environment_variables.keys())


def _read(name: str) -> Any:
    return __getattr__(name)


def armed() -> bool:
    """Whether this start sets the fold (TPU_RAIDEN_GLM_DCP_FOLD above 1), on
    either peer."""
    return int(environment_variables["TPU_RAIDEN_GLM_DCP_FOLD"]() or 0) > 1


def raiden_glm_dcp_fold() -> int:
    """The GLM DCP fold ratio (TPU_RAIDEN_GLM_DCP_FOLD) under GLM admission, else 0."""
    fold = int(_read("TPU_RAIDEN_GLM_DCP_FOLD") or 0)
    return fold if fold > 1 and _envs.use_raiden_glm_admission() else 0


# Values of TPU_RAIDEN_GLM_DCP_FOLD_WIRE.
GLM_DCP_FOLD_WIRES = ("", "lane")


def raiden_glm_dcp_fold_lane_wire() -> bool:
    """True when the GLM DCP fold ships one copy of a page, to the decode rank
    of the producer rank's own index (TPU_RAIDEN_GLM_DCP_FOLD_WIRE=lane)."""
    return raiden_glm_dcp_fold() > 0 and _read("TPU_RAIDEN_GLM_DCP_FOLD_WIRE") == "lane"


def raiden_glm_dcp_whole_pages() -> bool:
    """True under a GLM DCP transfer that ships whole pages: the identity
    transfer (TPU_RAIDEN_GLM_DCP_IDENTITY) or the fold. Both keep the
    configured interleave and the SEQ_ALONG_LANE indexer cache; on this tree
    the two files that decide those read TPU_RAIDEN_GLM_DCP_IDENTITY alone,
    so the connector refuses a fold without it."""
    return _envs.use_raiden_glm_admission() and (
        bool(_envs.TPU_RAIDEN_GLM_DCP_IDENTITY) or raiden_glm_dcp_fold() > 0
    )
