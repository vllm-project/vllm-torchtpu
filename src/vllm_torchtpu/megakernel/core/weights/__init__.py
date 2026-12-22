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
"""Weight ops, EPLB packing, and ModelSpec input packing (`megakernel.core.weights`)."""

from __future__ import annotations

from .eplb import default_eplb_cores, encode_eplb_ecopy, resolve_mapping_ecopy
from .loader import MappingWeightSource, load_module_layer, load_weights
from .logical import (
    load_hf,
    load_logical_weights,
    pack_logical_weights,
    resolve_spec_and_norms,
)
from .ops import (
    ArrayOps,
    JaxArrayOps,
    WeightSource,
    apply_decl_pad,
    slice_alias_targets,
    target_axis_widths,
)
from .spec_inputs import (
    coerce_canonical_hf_entry,
    pack_spec_inputs,
    random_spec_inputs,
    random_spec_logical_weights,
)
from .spec_pack import pack_spec_logical_weights, switch_branch_for_layer

__all__ = [
    "ArrayOps",
    "JaxArrayOps",
    "MappingWeightSource",
    "WeightSource",
    "apply_decl_pad",
    "coerce_canonical_hf_entry",
    "default_eplb_cores",
    "encode_eplb_ecopy",
    "load_hf",
    "load_logical_weights",
    "load_module_layer",
    "load_weights",
    "pack_logical_weights",
    "pack_spec_inputs",
    "pack_spec_logical_weights",
    "random_spec_inputs",
    "random_spec_logical_weights",
    "resolve_mapping_ecopy",
    "resolve_spec_and_norms",
    "slice_alias_targets",
    "switch_branch_for_layer",
    "target_axis_widths",
]
