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
"""DSpark drafting slots outside the scheduler's token budget.

vLLM's scheduler charges every scheduled request
SpeculativeConfig.max_num_new_slots_for_drafting input slots (DSpark: K - 1)
against max_num_batched_tokens, because on GPU the drafter's query rows share
the target model's input buffer. On TPU the DSpark drafter runs its query
blocks in buffers of their own, sized by the request buckets
(DFlashProposer, spec_decode/dflash.py), so the charge only takes target rows
away from prefill: 4 rows per request, 34 of a 256-row step at 8.6 decodes
per rank.

With VLLM_TPU_DSPARK_SLOTS_OUTSIDE_BUDGET=1 the property is 0 for DSpark, so
the target's rows (prompt chunks plus 1 + K per decode) fill
max_num_batched_tokens and the target forward still never exceeds it.
"""

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def install_if_enabled() -> None:
    from vllm_torchtpu import envs

    if not envs.VLLM_TPU_DSPARK_SLOTS_OUTSIDE_BUDGET:
        return
    from vllm.config.speculative import SpeculativeConfig

    stock = SpeculativeConfig.max_num_new_slots_for_drafting
    if getattr(stock.fget, "dspark_outside_budget", False):
        return

    def max_num_new_slots_for_drafting(self) -> int:
        return 0 if self.method == "dspark" else stock.fget(self)

    max_num_new_slots_for_drafting.dspark_outside_budget = True
    SpeculativeConfig.max_num_new_slots_for_drafting = property(
        max_num_new_slots_for_drafting
    )
    logger.info("DSpark drafting slots are not charged to the token budget")
