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
"""TPU_SAMPLE_HOST_FAST: exact host-side cuts on the spec-decode
sample_tokens path. Each lever leaves token ids and RNG streams unchanged.
"""

import functools
import os
import re

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# "1" / "all" turn these on.
BASE_LEVERS = ("padmask", "draftbt", "params", "prev", "static")
# Program folds: named explicitly only ("1+gluefold"). "kvfold" is accepted
# and ignored (dropped: its fold could not replace the programs it merged).
FOLD_LEVERS = ("gluefold", "kvfold")
LEVERS = BASE_LEVERS + FOLD_LEVERS


@functools.lru_cache(maxsize=8)
def _parse(raw: str) -> frozenset[str]:
    raw = raw.strip().lower()
    if raw in ("", "0", "false", "off", "no"):
        return frozenset()
    levers: set[str] = set()
    # "+" also separates, so the value can ride in a comma-joined env list
    # such as the recipe's EXTRA_SERVER_ENV ("1+gluefold+kvfold").
    for x in re.split(r"[,+]", raw):
        x = x.strip()
        if x in ("1", "true", "on", "yes", "all"):
            levers.update(BASE_LEVERS)
        elif x:
            levers.add(x)
    unknown = levers - set(LEVERS)
    if unknown:
        raise ValueError(
            f"TPU_SAMPLE_HOST_FAST: unknown levers {sorted(unknown)}; "
            f"expected 0, 1/all or a comma list of {LEVERS}"
        )
    levers = frozenset(levers)
    if levers:
        logger.info("TPU_SAMPLE_HOST_FAST=%r: levers on %s", raw, sorted(levers))
    return levers


# Levers already reported as reached, so each one logs once per process.
_HIT: set[str] = set()


def enabled(lever: str) -> bool:
    """Whether TPU_SAMPLE_HOST_FAST turns ``lever`` on.

    Reads os.environ directly (one dict lookup) rather than through envs'
    per-call parsing; the parse is cached per raw value."""
    on = lever in _parse(os.environ.get("TPU_SAMPLE_HOST_FAST", ""))
    if on and lever not in _HIT:
        _HIT.add(lever)
        logger.info("TPU_SAMPLE_HOST_FAST: lever %s reached (first use)", lever)
    return on
