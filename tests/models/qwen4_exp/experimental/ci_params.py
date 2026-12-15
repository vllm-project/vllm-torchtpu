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
"""Which parametrizations of an interpret-mode test run in the PR CPU step.

The PR step runs `-m 'not tpu_test and not multichip and not nightly'` in one
pytest process per shard, so every large Pallas-interpret case adds its time
and XLA:CPU memory to whatever else lands on the shard. `ci_cases` keeps a
small representative case of each parametrized test there and marks the rest
`nightly` (the nightly CPU step runs them all).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pytest

ParameterSet = type(pytest.param(None))


def ci_cases(values: Iterable[Any], *keep: Any) -> list[Any]:
    """`values` for `pytest.mark.parametrize`, all but the PR-step cases marked
    `nightly`. `keep` names the PR-step values (default: the first); a tuple
    value is one row of a multi-name parametrize."""
    values = list(values)
    kept = keep or (_value(values[0]),)
    out: list[Any] = []
    for value in values:
        if _value(value) in kept:
            out.append(value)
        elif isinstance(value, ParameterSet):
            out.append(
                pytest.param(
                    *value.values,
                    marks=[*value.marks, pytest.mark.nightly],
                    id=value.id,
                )
            )
        elif isinstance(value, tuple):
            out.append(pytest.param(*value, marks=pytest.mark.nightly))
        else:
            out.append(pytest.param(value, marks=pytest.mark.nightly))
    return out


def _value(value: Any) -> Any:
    if isinstance(value, ParameterSet):
        return value.values if len(value.values) > 1 else value.values[0]
    return value
