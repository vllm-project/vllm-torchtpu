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
"""Named GLM-Loop execution profiles: profile -> {slot: variants by preference}.

Every profile pins every slot of ``variants.VARIANTS``. Pick a profile with
``--additional-config '{"model_plan": {"profile": "<name>"}}'``; omitting
``model_plan`` auto-selects ``prefill-pp4-dp4`` for PP4, ``decode-dcp2-dp16-mtp5``
for PP1 DCP/MTP5, and ``baseline`` otherwise.
"""

DEFAULT_PROFILE = "baseline"

PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    "baseline": {
        "backbone": ("generic",),
        "gkv_sharing": ("off",),
        "moe_exchange": ("off",),
        "pp4_handoff": ("depth1",),
    },
    "prefill-pp4-dp4": {
        "backbone": ("prefill_pp4", "generic"),
        "gkv_sharing": ("slot_pingpong",),
        "moe_exchange": ("paired_ep4",),
        "pp4_handoff": ("depth2",),
    },
    "decode-dcp2-dp16-mtp5": {
        "backbone": ("decode_legacy", "generic"),
        "gkv_sharing": ("ephemeral",),
        "moe_exchange": ("off",),
        "pp4_handoff": ("depth1",),
    },
}
