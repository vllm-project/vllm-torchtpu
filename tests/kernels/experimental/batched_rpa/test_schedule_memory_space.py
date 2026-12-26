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
"""The schedule kernel's outputs reach XLA in HBM, where the RPA kernel reads them."""

import functools
import json
import math

import jax
import jax.numpy as jnp
import pytest
from jax._src.lib.mlir import ir
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

_HBM_COLOR = 0


def _inputs(kv_layout: configs.KVLayout):
    max_tokens, num_q_heads, num_kv_heads, head_dim = 16, 8, 1, 256
    num_pages, page_size, max_seqs, pages_per_seq = 16, 128, 8, 2
    q = jnp.zeros((max_tokens, num_q_heads, head_dim), jnp.bfloat16)
    k = jnp.zeros((max_tokens, num_kv_heads, head_dim), jnp.bfloat16)
    kv_shape = wrapper.get_kv_cache_shape(
        num_pages,
        page_size,
        num_kv_heads,
        head_dim,
        jnp.bfloat16,
        kv_layout=kv_layout,
        chip_version=pltpu.ChipVersion.TPU_7X,
    )
    return (
        q,
        k,
        k,
        jnp.zeros(kv_shape, jnp.bfloat16),
        jnp.ones((max_seqs,), jnp.int32),
        jnp.zeros((max_seqs * pages_per_seq,), jnp.int32),
        jnp.arange(max_seqs + 1, dtype=jnp.int32),
        jnp.array([max_seqs, max_seqs, max_seqs], jnp.int32),
    )


def _tpu_custom_call_configs(lowered) -> dict[str, list[tuple[dict, list]]]:
    """kernel name -> (custom-call config, output shapes) per tpu_custom_call."""
    found: dict[str, list[tuple[dict, list]]] = {}

    def visit(op):
        if (
            op.name == "stablehlo.custom_call"
            and ir.StringAttr(op.attributes["call_target_name"]).value
            == "tpu_custom_call"
        ):
            backend_config = ir.StringAttr(op.attributes["backend_config"]).value
            cfg = json.loads(backend_config)["custom_call_config"]
            name = ir.StringAttr(op.attributes["kernel_name"]).value
            shapes = [ir.RankedTensorType(r.type).shape for r in op.results]
            found.setdefault(name, []).append((cfg, shapes))
        for region in op.regions:
            for block in region.blocks:
                for inner in block.operations:
                    visit(inner)

    visit(lowered.compiler_ir("stablehlo").operation)
    return found


@pytest.mark.parametrize("cp_group_size", [None, 8])
@pytest.mark.parametrize("kv_layout", list(configs.KVLayout))
def test_schedule_outputs_are_pinned_to_hbm(kv_layout, cp_group_size):
    if jax.default_backend() == "tpu":
        pytest.skip("lowers for an abstract TPU7x on a host without one")
    kwargs = dict(kv_layout=kv_layout, cp_group_size=cp_group_size, return_lse=True)
    if cp_group_size is not None:
        kwargs["cp_rank"] = jnp.array([3], jnp.int32)
        kwargs["attention_scope"] = configs.AttentionScope.CACHE_ONLY
    mesh = AbstractMesh((), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        lowered = (
            jax.jit(functools.partial(wrapper.ragged_paged_attention, **kwargs))
            .trace(*_inputs(kv_layout))
            .lower(lowering_platforms=("tpu",))
        )
    calls = _tpu_custom_call_configs(lowered)

    schedules = calls["rpa_metadata_schedule"]
    assert len(schedules) == 2  # the decode and the mixed phase
    for cfg, shapes in schedules:
        colors = {
            c["shape_index"][0]: c["color"] for c in cfg["output_memory_space_colors"]
        }
        arrays = [i for i, shape in enumerate(shapes) if math.prod(shape) > 1]
        assert len(arrays) > 1
        # The one-element `actual_steps` is read through SMEM and left to XLA.
        assert colors == dict.fromkeys(arrays, _HBM_COLOR)
