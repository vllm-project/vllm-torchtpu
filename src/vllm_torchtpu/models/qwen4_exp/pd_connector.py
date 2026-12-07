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
"""Lazy outer-package bridge for ``Qwen4ExpRaidenConnector``."""

from typing import Any


def get_experimental_pd_connector() -> Any:
    """Import and return the experimental ``pd_connector`` module on demand."""
    from vllm_torchtpu.models.qwen4_exp.experimental import (  # noqa: PLC0415, TID251
        pd_connector as _exp_pd_connector,
    )

    return _exp_pd_connector


def __getattr__(name: str) -> Any:
    return getattr(get_experimental_pd_connector(), name)


def __dir__() -> list[str]:
    return ["Qwen4ExpRaidenConnector", "get_experimental_pd_connector"]
