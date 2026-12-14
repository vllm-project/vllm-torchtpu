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
"""CPU interpret checks of the fused PCP QKVZ projection at wide Z shards.

A PCP rank's Z shard is ``local_num_v_heads * 128`` columns, written per token
as whole (8, 128) tiles: one tile up to 1024 columns, two at 2048 (16 local
value heads, as Qwen3.8 2.4T at TP x PCP = 8). Each case runs the multichip
numerics check (``check_fused_projection_matches_non_pcp_baseline``) on two
CPU devices in TPU interpret mode, against the pure-JAX GDN reference. It
checks the projection, the PCP remote copies and the GDN arithmetic, not
Mosaic lowering or VMEM limits.

The cases run this file as a script in a subprocess, because the host device
count (XLA_FLAGS) must be set before JAX starts.
"""

import contextlib
import math
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

PCP_SIZE = 2
_TESTS_DIR = Path(__file__).resolve().parents[2]

# name: (n_kq, n_v, hidden_size, projection dtype, weight scheme, block_k).
# PCP 2 halves the heads: n_v = 16 gives a 1024-column Z shard, n_v = 32 a
# 2048-column one. block_k = 512 is the served per-block FP8 scale.
CASES = {
    "z1024-bf16": (4, 16, 256, "bf16", "none", 128),
    "z2048-bf16": (4, 32, 256, "bf16", "none", 128),
    "z1024-fp8-block-k512": (4, 16, 1024, "fp8", "block_k", 512),
    "z2048-fp8-block-k512": (4, 32, 1024, "fp8", "block_k", 512),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_fused_projection_z_shard_width_cpu_interpret(case):
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={PCP_SIZE}",
    )
    proc = subprocess.run(
        [sys.executable, __file__, case],
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert proc.returncode == 0 and f"PASS {case}" in proc.stdout, (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )


class _ViewRange(tuple):
    """An empty buffer range that carries a viewed ref's transforms."""

    transforms: tuple = ()


def _view_byte_index(shape, dtype, transforms):
    """Byte offsets of a viewed ref's elements in its buffer, and their dtype.

    Returns an int array shaped ``(*view_shape, itemsize)``. Bitcasts that
    change the item size pack or unpack along the second-minor axis, as TPU
    ref bitcasts do (``jax._src.state.utils.bitcast``).
    """
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax._src.state import indexing
    from jax._src.state import types as state_types

    interpret_utils = interpret_pallas_call.interpret_utils
    dtype = np.dtype(dtype)
    index = np.arange(math.prod(shape) * dtype.itemsize, dtype=np.int64).reshape(
        *shape, dtype.itemsize
    )
    for t in transforms:
        if isinstance(t, indexing.NDIndexer):
            index = index[
                tuple(interpret_utils._transform_slice_or_index(i) for i in t.indices)
            ]
        elif isinstance(t, state_types.BitcastTransform):
            new_size = np.dtype(t.dtype).itemsize
            *lead, rows, lanes, size = index.shape
            if new_size > size:
                ratio = new_size // size
                index = (
                    index.reshape(*lead, rows // ratio, ratio, lanes, size)
                    .swapaxes(-3, -2)
                    .reshape(*lead, rows // ratio, lanes, new_size)
                )
            elif new_size < size:
                ratio = size // new_size
                index = (
                    index.reshape(*lead, rows, lanes, ratio, new_size)
                    .swapaxes(-3, -2)
                    .reshape(*lead, rows * ratio, lanes, new_size)
                )
            dtype = np.dtype(t.dtype)
        elif isinstance(t, state_types.ReshapeTransform):
            index = index.reshape(*t.shape, index.shape[-1])
        else:
            raise NotImplementedError(f"unsupported ref transform: {t}")
    return index, dtype


@contextlib.contextmanager
def _cpu_interpret_mode_with_views():
    """TPU interpret mode on CPU that reads and writes bitcast/reshaped refs.

    Accesses through a bitcast or reshaped ref (the kernels' granule views of
    the state pool) are resolved byte by byte on the whole buffer; plain
    accesses go through interpret mode unchanged.
    """
    import jax
    from jax._src import tpu_info
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call, shared_memory
    from jax._src.state import types as state_types
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    interpret_utils = interpret_pallas_call.interpret_utils
    orig_to_range = interpret_utils.to_range
    orig_get = shared_memory.SharedMemory.get_buffer_content
    orig_store = shared_memory.SharedMemory.store_buffer_content
    view_types = (state_types.BitcastTransform, state_types.ReshapeTransform)

    def to_range(transforms):
        if not any(isinstance(t, view_types) for t in transforms):
            return orig_to_range(transforms)
        rnge = _ViewRange()
        rnge.transforms = tuple(transforms)
        return rnge

    def get_buffer_content(self, key, rnge, thread, *args, **kwargs):
        if not isinstance(rnge, _ViewRange):
            return orig_get(self, key, rnge, thread, *args, **kwargs)
        full, _, clock = orig_get(self, key, (), thread, *args, **kwargs)
        index, dtype = _view_byte_index(full.shape, full.dtype, rnge.transforms)
        raw = np.ascontiguousarray(full).view(np.uint8).reshape(-1)[index]
        value = (
            np.ascontiguousarray(raw).view(dtype).reshape(index.shape[:-1])
            if raw.size
            else np.zeros(index.shape[:-1], dtype)
        )
        return value, shared_memory.ShapeAndDtype(value.shape, value.dtype), clock

    def store_buffer_content(self, key, rnge, value, thread, *args, **kwargs):
        if not isinstance(rnge, _ViewRange):
            return orig_store(self, key, rnge, value, thread, *args, **kwargs)
        full, _, _ = orig_get(self, key, (), thread, increment_clock=False)
        index, dtype = _view_byte_index(full.shape, full.dtype, rnge.transforms)
        raw = np.ascontiguousarray(full).view(np.uint8).reshape(-1).copy()
        if index.size:
            value = np.ascontiguousarray(np.asarray(value).astype(dtype))
            raw[index] = value.view(np.uint8).reshape(index.shape)
        updated = raw.view(full.dtype).reshape(full.shape)
        return orig_store(self, key, (), updated, thread, *args, **kwargs)

    # The kernels size VMEM and lanes from the TPU they compile for; CPU
    # devices carry no TPU kind.
    info = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_8I, 1)
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU8i", 1, "tpu"))
    pltpu.reset_tpu_interpret_mode_state()
    try:
        with (
            use_abstract_mesh(mesh),
            mock.patch.object(pltpu, "get_tpu_info", lambda: info),
            mock.patch.object(interpret_utils, "to_range", to_range),
            mock.patch.object(
                shared_memory.SharedMemory, "get_buffer_content", get_buffer_content
            ),
            mock.patch.object(
                shared_memory.SharedMemory, "store_buffer_content", store_buffer_content
            ),
            pltpu.force_tpu_interpret_mode(
                pltpu.InterpretParams(
                    dma_execution_mode="eager", skip_floating_point_ops=False
                )
            ),
        ):
            yield jax
    finally:
        pltpu.reset_tpu_interpret_mode_state()


def _run(case):
    import jax
    import jax.numpy as jnp
    from kernels.test_gdn_attention_v3 import gdn_attention_ref
    from layers.core.test_gdn_attention_pcp import (
        check_fused_projection_matches_non_pcp_baseline,
    )

    n_kq, n_v, hidden_size, dtype, weight_scheme, block_k = CASES[case]
    projection_dtype = jnp.bfloat16 if dtype == "bf16" else jnp.float8_e4m3fn
    with _cpu_interpret_mode_with_views():
        check_fused_projection_matches_non_pcp_baseline(
            PCP_SIZE,
            n_kq,
            n_v,
            hidden_size,
            (40, 24),
            (0, 40),
            None,
            jnp.float32,
            # 512 rows of the production pool row hold the 2108 state
            # granules of 16 local value heads.
            512,
            "NHD",
            projection_dtype,
            weight_scheme,
            None,
            devices=jax.devices()[:PCP_SIZE],
            reference_gdn=gdn_attention_ref,
            block_k=block_k,
            # A PCP chunk of at least one GDN tile (min(64, 2 * chunk)) keeps
            # every tile's output rows inside its stage buffer.
            interleave_size=64,
        )
    print(f"PASS {case}", flush=True)


if __name__ == "__main__":
    sys.path[:0] = [str(_TESTS_DIR), str(_TESTS_DIR.parent)]
    _run(sys.argv[1])
