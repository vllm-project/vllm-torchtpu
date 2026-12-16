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
"""Pure-CPU tests verifying fused_moe.py forwards ep_size whenever use_ep=True."""

from __future__ import annotations

import ast
import inspect
import pathlib

import jax
import jax.numpy as jnp
from jax._src.mesh import AbstractDevice
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.megablox import gmm_v2

_FUSED_MOE_PY = (
    pathlib.Path(__file__).resolve().parents[2]
    / "src"
    / "vllm_torchtpu"
    / "layers"
    / "adapter"
    / "fused_moe.py"
)


def test_get_fused_moe_custom_op_forwards_ep_size_for_use_ep():
    """_get_fused_moe_custom_op must pass ep_size when use_ep=True even for R=1."""
    tree = ast.parse(_FUSED_MOE_PY.read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_get_fused_moe_custom_op"
    )
    src = ast.unparse(fn)
    assert "ep_num_replicas > 1" not in src
    assert src.count("int(ep_size) if use_ep else 1") == 2


def test_tpu7x_gmm_v2_tiling_with_ep_size_16():
    """With ep_size=16 forwarded under R=1, expected_m keeps gmm_v2 out of the
    high-VMEM tm=512/bb=128 regime across T=1024..9216."""
    tile_fn = inspect.signature(gmm_v2.gmm_v2).parameters["tile_info"].default
    mesh = AbstractMesh((16,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    with use_abstract_mesh(mesh):
        vmem = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
        for t_tok, exp_tm, exp_bb in (
            (1024, 128, 32),
            (2048, 256, 64),
            (4096, 256, 64),
            (8192, 256, 64),
            (9216, 256, 64),
        ):
            m_total = t_tok * 8
            exp_m = (m_total + 15) // 16
            lhs = jax.ShapeDtypeStruct((m_total, 8192), jnp.bfloat16)
            rhs = jax.ShapeDtypeStruct((16, 8192, 4096), jnp.float4_e2m1fn)
            rhs_scale = jax.ShapeDtypeStruct(
                (16, 8192 // 32, 1, 4096), jnp.float8_e8m0fnu
            )
            gs = jax.ShapeDtypeStruct((16,), jnp.int32)
            go = jax.ShapeDtypeStruct((1,), jnp.int32)
            cfg = gmm_v2.make_gmm_configs(
                lhs,
                rhs,
                rhs_scale,
                None,
                gs,
                go,
                tile_info=tile_fn,
                vmem_limit_bytes=vmem,
                out_dtype=jnp.bfloat16,
                acc_dtype=None,
                maybe_quantize_lhs=False,
                zero_initialize=True,
                fuse_act="relu2_no_mul",
                rhs_quant_dtype=jnp.float4_e2m1fn,
                expected_m=exp_m,
            )
            assert cfg.tiles.tile_m == exp_tm
            assert cfg.tiles.bucket_base == exp_bb
            assert cfg.dims.eff_m == exp_m
