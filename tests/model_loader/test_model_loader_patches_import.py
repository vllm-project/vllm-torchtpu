# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""model_loader_patches must import on its own, before vLLM's platform is
resolved: the TPU platform module imports it at module level, so a module-level
import in model_loader_patches that resolves the platform (such as
``vllm.config.load``) closes an import cycle."""

import subprocess
import sys


def test_model_loader_patches_imports_first_in_a_fresh_process():
    proc = subprocess.run(
        [sys.executable, "-c", "import vllm_torchtpu.model_loader_patches"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
