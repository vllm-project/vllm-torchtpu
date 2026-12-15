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
"""Upstream DFlash2/candidate-head draft architecture sets."""

DFLASH2_DRAFT_ARCHITECTURES = frozenset({"DFlash2DraftModel", "DFlash2BeamDraftModel"})

# Candidate-head architectures that share the DFlash method name but are not
# supported by DFlash2Proposer (Ricursive needs a NoPE context-KV override;
# LiLiCorr uses a different speculator). Never fall back to DFlashProposer.
UNSUPPORTED_DFLASH2_ARCHITECTURES = frozenset(
    {"DFlash2RicursiveDraftModel", "LiLiCorrDraftModel"}
)

CANDIDATE_HEAD_DRAFT_ARCHITECTURES = (
    DFLASH2_DRAFT_ARCHITECTURES | UNSUPPORTED_DFLASH2_ARCHITECTURES
)

# Candidate-head drafts with a TPU model registered (models/<dir>/ registers them),
# mapped to the only target architecture they serve.
SERVED_DFLASH2_DRAFT_TARGET_ARCHITECTURES: dict[str, str] = {
    "DFlash2BeamDraftModel": "BeamForCausalLM",
}
SERVED_DFLASH2_DRAFT_ARCHITECTURES = frozenset(
    SERVED_DFLASH2_DRAFT_TARGET_ARCHITECTURES
)
