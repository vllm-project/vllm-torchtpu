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
"""kernels/tight_vmem.py on CPU: the probe cache tells apart variants of one
kernel function that take the same arguments, and the env lists split on
',' or ';'."""

import functools

import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402

from vllm_torchtpu.kernels import tight_vmem  # noqa: E402


def _kernel(x_ref, o_ref, *scratch, res=False):
    o_ref[...] = x_ref[...]


def _kw(scratch_rows=8, out_rows=16):
    return dict(
        grid=(2,),
        in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((out_rows, 128), jnp.float32),
        scratch_shapes=[pltpu.VMEM((scratch_rows, 128), jnp.float32)],
    )


def test_variant_tells_apart_scratch_outputs_and_bound_args():
    base = tight_vmem._variant(functools.partial(_kernel), _kw())
    assert base == tight_vmem._variant(functools.partial(_kernel), _kw())
    assert base != tight_vmem._variant(functools.partial(_kernel), _kw(scratch_rows=16))
    assert base != tight_vmem._variant(functools.partial(_kernel), _kw(out_rows=32))
    assert base != tight_vmem._variant(functools.partial(_kernel, res=True), _kw())


def test_variant_reads_grid_spec():
    gs = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(2,),
        in_specs=[pl.BlockSpec((8, 128), lambda i, s: (i, 0))],
        out_specs=pl.BlockSpec((8, 128), lambda i, s: (i, 0)),
        scratch_shapes=[pltpu.SMEM((8,), jnp.int32)],
    )
    a = tight_vmem._variant(_kernel, dict(grid_spec=gs))
    gs2 = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(2,),
        in_specs=[pl.BlockSpec((16, 128), lambda i, s: (i, 0))],
        out_specs=pl.BlockSpec((8, 128), lambda i, s: (i, 0)),
        scratch_shapes=[pltpu.SMEM((8,), jnp.int32)],
    )
    assert a != tight_vmem._variant(_kernel, dict(grid_spec=gs2))


def test_env_lists_split_on_comma_or_semicolon(monkeypatch):
    monkeypatch.setenv("TPU_TIGHT_VMEM_CANDIDATES_MIB", "16;24,32;")
    assert tight_vmem._env_list("TPU_TIGHT_VMEM_CANDIDATES_MIB") == ["16", "24", "32"]
    assert tight_vmem._env_list("TPU_TIGHT_VMEM_UNSET_FOR_TEST", "32,40") == [
        "32",
        "40",
    ]
