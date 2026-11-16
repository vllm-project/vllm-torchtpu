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
"""The kernel forms these tests' fixed scratch and expectations are written for:
the select and scorer without the serving defaults, which the tests that need them
ask for by parameter or in a process of their own."""

from vllm_torchtpu.megakernel.kimi_k3 import config

config.install(
    config.KernelConfig(
        dcp_host_combine_shapes=(),
        kda_branch_first_batches=(),
        dp_rows_sent_as_ready_batches=(),
        dsa_select_sort=False,
        dsa_select_pack16=False,
        dsa_select_stop=False,
        dsa_select_count_unroll=1,
        dsa_select_packed_unroll=0,
        dsa_score_block_major=False,
        dsa_fields_own_gather_batches=(),
        dsa_score_four_rows_batches=(),
        # these tests' expert fixtures are Kimi's native layout, read by Kimi's
        # expert loop (the fallback of routed_expert_fp8_activations); the
        # repacked layout and the new routed expert stream (the default) are
        # tested in test_routed_expert_layout.py
        routed_expert_fp8_activations=False,
    )
)
