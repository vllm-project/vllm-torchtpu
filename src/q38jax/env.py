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
"""q38jax env knobs, read at call (trace) time; an invalid value raises instead of
reading as off."""

from __future__ import annotations

import os

_TRUE, _FALSE = ("1", "true"), ("0", "false")


def env_opt_bool(name: str) -> bool | None:
    """1 / true, 0 / false (any case), None when unset or empty."""
    raw = os.environ.get(name, "")
    if raw == "":
        return None
    if raw.lower() in _TRUE:
        return True
    if raw.lower() in _FALSE:
        return False
    raise ValueError(f"{name}={raw!r}: expected 1 / 0 or true / false")


def env_bool(name: str, default: bool) -> bool:
    v = env_opt_bool(name)
    return default if v is None else v


def env_choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    raw = os.environ.get(name, "") or default
    if raw not in allowed:
        raise ValueError(f"{name}={raw!r}: one of {allowed}")
    return raw
