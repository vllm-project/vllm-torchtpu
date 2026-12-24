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
"""The fused Conv1D-GDN kernel package that a test class here checks.

The test classes in this directory, copies of main's GDN v3 tests, read the
kernel's modules through their class attribute `kernel` (a `GdnKernel`), `COPY`
by default, and their module-level helpers take it as a `kernel` argument; none
imports a kernel module at module level
(tests/models/qwen3_5/test_qwen3_5_gdn_main_suite.py checks that).
"""

import importlib
from types import ModuleType
from typing import Any

QWEN3_5_GDN = "vllm_torchtpu.models.qwen3_5.kernels.gdn"


class GdnKernel:
    """The modules of one GDN kernel package, imported on first use:
    `COPY.wrapper` is `vllm_torchtpu.models.qwen3_5.kernels.gdn.wrapper`."""

    def __init__(self, package: str, *, has_kda: bool = True) -> None:
        self.package = package
        # Whether the package runs AttentionMode.KDA (has compute_kda).
        self.has_kda = has_kda

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return importlib.import_module(f"{self.package}.{name}")

    @property
    def wrapper_module(self) -> str:
        """The wrapper's module name, as `gdn_attention.gdn_kernel_wrapper` and
        the pooled callers' `kernel_module` argument take it."""
        module: ModuleType = self.wrapper
        return module.__name__

    def __repr__(self) -> str:
        return f"GdnKernel({self.package!r})"


# The Qwen3.5 copy of kernels/gdn/v3; it has no compute_kda.
COPY = GdnKernel(QWEN3_5_GDN, has_kda=False)
