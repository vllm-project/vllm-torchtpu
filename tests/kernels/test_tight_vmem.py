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
kernel function that take the same arguments, the env lists split on ',' or
';', and semaphore outputs are dropped from scoped-VMEM probes."""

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


def test_merged_skip_variant_and_probe_mesh(monkeypatch):
    """Merged Prefill R11 (_SKIP, _variant) + Decode R8 (probe_mesh, _compile)."""
    monkeypatch.setenv("TPU_TIGHT_VMEM", "1")
    monkeypatch.setattr(tight_vmem, "_CANDIDATES", (32 << 20, 40 << 20))
    monkeypatch.setattr(tight_vmem, "_SKIP", frozenset({"skip_me"}))
    monkeypatch.setattr(tight_vmem, "_picked", {})

    # _SKIP bypasses _pick even when probe_mesh is supplied.
    captured_calls = []

    def fake_pallas_call(kernel, *, compiler_params=None, **kw):
        captured_calls.append((compiler_params.vmem_limit_bytes, kw.get("name")))
        return lambda *a: a

    monkeypatch.setattr(tight_vmem.pl, "pallas_call", fake_pallas_call)
    cp = pltpu.CompilerParams(vmem_limit_bytes=48 << 20)
    tight_vmem.pallas_call(
        _kernel,
        compiler_params=cp,
        probe_mesh=("tp", 2),
        name="skip_me",
        **_kw(),
    )
    assert captured_calls == [(48 << 20, "skip_me")]

    # _pick routes through _probe/_compile and distinguishes both _variant and
    # probe_mesh in _picked.
    compile_calls = []

    def fake_mesh(kw, pm):
        return None if pm is None else f"mesh:{pm[0]}:{pm[1]}"

    def fake_probe(kernel, kw, cparams, mesh):
        return (cparams.vmem_limit_bytes, mesh)

    def fake_compile(fn, avals, own_thread):
        vmem, mesh = fn
        compile_calls.append((vmem, mesh, own_thread))
        if mesh is not None and vmem == (32 << 20):
            raise RuntimeError("oom at 32 MiB")

    monkeypatch.setattr(tight_vmem, "_mesh", fake_mesh)
    monkeypatch.setattr(tight_vmem, "_probe", fake_probe)
    monkeypatch.setattr(tight_vmem, "_compile", fake_compile)

    x = jax.ShapeDtypeStruct((16, 128), jnp.float32)
    lim_local = tight_vmem._pick(_kernel, _kw(scratch_rows=8), cp, (x,), None)
    lim_mesh = tight_vmem._pick(_kernel, _kw(scratch_rows=8), cp, (x,), ("tp", 2))
    lim_variant = tight_vmem._pick(_kernel, _kw(scratch_rows=16), cp, (x,), None)
    # Cached hit does not re-probe.
    lim_mesh_cached = tight_vmem._pick(
        _kernel, _kw(scratch_rows=8), cp, (x,), ("tp", 2)
    )

    assert lim_local == 32 << 20
    assert lim_mesh == 40 << 20
    assert lim_mesh_cached == 40 << 20
    assert lim_variant == 32 << 20
    assert compile_calls == [
        (32 << 20, None, False),
        (32 << 20, "mesh:tp:2", True),
        (40 << 20, "mesh:tp:2", True),
        (32 << 20, None, False),
    ]


def test_probe_drops_semaphore_outputs():
    # A call that hands its DMA semaphores to the next one returns them; a
    # probe's program cannot output them.
    for sem in (pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.REGULAR((2,))):
        assert tight_vmem._is_semaphore(sem.get_array_aval())
    for dtype in (jnp.float32, jnp.int32, jnp.bfloat16):
        assert not tight_vmem._is_semaphore(jax.ShapeDtypeStruct((2,), dtype))
