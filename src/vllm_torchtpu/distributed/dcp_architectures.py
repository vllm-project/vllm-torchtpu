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
"""Architectures whose attention runs DCP groups wider than a KV head's TP
replicas (`dcp.register_kv_head_spanning_dcp_architectures`).

Framework-free, so a model directory's import-free `register()` can fill it at
plugin load in every process, including the EngineCore, which rebuilds
`VllmConfig` (and so reruns the DCP check) without running the model's config
hook. `dcp` reads the same set.
"""

KV_HEAD_SPANNING_DCP_ARCHITECTURES: set[str] = set()


def register(*architectures: str) -> None:
    """Declare that these architectures support DCP up to the TP size (see
    `dcp.register_kv_head_spanning_dcp_architectures`)."""
    KV_HEAD_SPANNING_DCP_ARCHITECTURES.update(architectures)
