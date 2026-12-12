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

"""The Qwen3.5 GDN kernel copy runs GDN only: it has no compute_kda.py, and
fused_conv1d_gdn refuses AttentionMode.KDA before any work (Kimi's KDA layers
run kernels/gdn/v3)."""

import importlib.util

import jax.numpy as jnp
import pytest

from vllm_torchtpu.models.qwen3_5.kernels.gdn import config, wrapper


def test_the_copy_has_no_kda_module():
    name = "vllm_torchtpu.models.qwen3_5.kernels.gdn.compute_kda"
    assert importlib.util.find_spec(name) is None


def test_the_copy_refuses_kda_before_any_work():
    # Placeholder operands: the refusal comes before any of them is read.
    x = jnp.zeros((1, 1), jnp.float32)
    idx = jnp.zeros((1,), jnp.int32)
    with pytest.raises(NotImplementedError, match="runs GDN only"):
        wrapper.fused_conv1d_gdn(
            x,
            x,
            x,
            (x, x),
            x,
            None,
            x,
            x,
            idx,
            idx,
            jnp.zeros((3,), jnp.int32),
            idx,
            n_kq=1,
            n_v=1,
            d_k=1,
            d_v=1,
            kernel_size=1,
            attention_mode=config.AttentionMode.KDA,
        )
