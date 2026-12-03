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
# Provenance: copied from src/vllm_torchtpu/kernels/gdn/v3/input_layout.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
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

import dataclasses

import jax
import jax.numpy as jnp


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Conv1DInput:
    """Prepared FP32 [tokens, 1, features] input and projection output dtype.

    The dtype is static pytree metadata, so preparing a BF16 projection does
    not change the output dtype of the shared convolution/recurrence kernel.
    """

    values: jax.Array
    output_dtype: jnp.dtype = dataclasses.field(metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class QKVColumns:
    """The bf16 [tokens, width] projection whose first ``cols`` columns are the
    conv input (q | k | v of a fused qkvz projection;
    VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ). With 2D bf16 rows the raw kernel DMAs
    those columns straight from it, avoiding a [tokens, cols] copy; otherwise
    the wrapper slices.
    """

    values: jax.Array
    cols: int = dataclasses.field(metadata={"static": True})
