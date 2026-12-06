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
"""CPU & TPU7x-lowering unit tests for VLLM_TPU_GDN_PACK_KB3_DMA."""

import dataclasses
import re

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu import envs as root_envs
from vllm_torchtpu.models.qwen4_exp.experimental import envs as exp_envs
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    config,
    memory_ref,
    pool_state_source,
    vmem_ldst,
    wrapper,
)

N_KQ, N_V, D, KS, DIM = 2, 6, 128, 4, 1280
F32 = jnp.dtype(jnp.float32)
BF16 = jnp.dtype(jnp.bfloat16)


class _SliceMemRef:
    """Minimal Pallas Ref stand-in supporting chained .at/reshape/bitcast."""

    def __init__(self, arr: np.ndarray, jax_dtype=None):
        self._arr = arr
        self._jax_dtype = jnp.dtype(jax_dtype if jax_dtype is not None else arr.dtype)

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._jax_dtype

    @property
    def at(self):
        ref = self

        class _At:
            def __getitem__(self, idx):
                if not isinstance(idx, tuple):
                    idx = (idx,)
                py_idx = tuple(
                    slice(i.start, i.start + i.size) if isinstance(i, pl.Slice) else i
                    for i in idx
                )
                return _SliceMemRef(ref._arr[py_idx], ref._jax_dtype)

        return _At()

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _SliceMemRef(self._arr.reshape(shape), self._jax_dtype)

    def bitcast(self, dtype):
        dt = np.dtype(jnp.dtype(dtype))
        s = self._arr.shape
        new_rows = s[-2] * self._arr.dtype.itemsize // dt.itemsize
        return _SliceMemRef(self._arr.view(dt).reshape(*s[:-2], new_rows, s[-1]), dt)

    def __getitem__(self, idx):
        if idx is Ellipsis:
            return jnp.asarray(self._arr.copy(), dtype=self._jax_dtype)
        if not isinstance(idx, tuple):
            idx = (idx,)
        py_idx = tuple(
            slice(i.start, i.start + i.size) if isinstance(i, pl.Slice) else i
            for i in idx
        )
        return jnp.asarray(self._arr[py_idx].copy(), dtype=self._jax_dtype)

    def __setitem__(self, idx, val):
        v = np.asarray(val).view(self._arr.dtype)
        if idx is Ellipsis:
            self._arr[...] = v
        else:
            if not isinstance(idx, tuple):
                idx = (idx,)
            py_idx = tuple(
                slice(i.start, i.start + i.size) if isinstance(i, pl.Slice) else i
                for i in idx
            )
            self._arr[py_idx] = v


def _q38_fp8_plan(log_positions: int = 3) -> config.StateSourcePlan:
    pool = jax.ShapeDtypeStruct((16, 128, 8, 128), jnp.float8_e4m3fn)
    return pool_state_source.v3_state_source(
        pool,
        split=4,
        ssm_ntok=384,
        conv_tok0=384,
        conv_ntok=16,
        conv_dim=DIM,
        n_v=N_V,
        d_k=D,
        d_v=D,
        kernel_size=KS,
        recurrent_state_dtype=F32,
        conv_state_dtype=F32,
        log_positions=log_positions,
        n_kq=N_KQ,
    )


def test_env_flag_default_off_in_both_envs():
    assert root_envs.VLLM_TPU_GDN_PACK_KB3_DMA is False
    assert exp_envs.VLLM_TPU_GDN_PACK_KB3_DMA is False


def test_can_pack_kb3_q38_layout():
    plan = _q38_fp8_plan(log_positions=3)
    assert memory_ref.can_pack_kb3(plan)
    packed = memory_ref.packed_kb3_region(plan)
    assert packed.kb0 == 3
    assert packed.nblocks == 1
    assert packed.row0 == 0
    assert packed.nrows == plan.conv.nrows + plan.log.nrows + plan.log_conv.nrows
    assert packed.nrows == 45

    disjoint = dataclasses.replace(
        plan, log=dataclasses.replace(plan.log, row0=plan.log.row0 + 1)
    )
    assert not memory_ref.can_pack_kb3(disjoint)


def test_packed_kb3_slice_ldst_parity():
    plan = _q38_fp8_plan(log_positions=3)
    assert plan.log is not None and plan.log_conv is not None
    packed = memory_ref.packed_kb3_region(plan)
    rng = np.random.default_rng(123)

    # Separate region buffers (2, 1, 1, nrows, 8, 128) uint8 matching pool [8, 128] FP8
    conv_sep = _SliceMemRef(
        np.zeros((2, 1, 1, plan.conv.nrows, 8, 128), np.uint8), jnp.float8_e4m3fn
    )
    log_sep = _SliceMemRef(
        np.zeros((2, 1, 1, plan.log.nrows, 8, 128), np.uint8), jnp.float8_e4m3fn
    )
    lconv_sep = _SliceMemRef(
        np.zeros((2, 1, 1, plan.log_conv.nrows, 8, 128), np.uint8), jnp.float8_e4m3fn
    )

    packed_arr = np.zeros((2, 1, 1, packed.nrows, 8, 128), np.uint8)
    packed_ref = _SliceMemRef(packed_arr, jnp.float8_e4m3fn)
    c_n, l_n, lc_n = plan.conv.nrows, plan.log.nrows, plan.log_conv.nrows
    conv_pk = packed_ref.at[:, :, :, pl.ds(0, c_n)]
    log_pk = packed_ref.at[:, :, :, pl.ds(c_n, l_n)]
    lconv_pk = packed_ref.at[:, :, :, pl.ds(c_n + l_n, lc_n)]

    c_val = jnp.asarray(rng.normal(0, 0.3, (KS - 1, 1, DIM)), F32)
    g_val = jnp.asarray(rng.uniform(0.5, 0.99, (3, 1, D)), F32)
    k_val = jnp.asarray(rng.normal(0, 0.2, (3, N_KQ, D)), F32)
    u_val = jnp.asarray(rng.normal(0, 0.2, (3, N_V, D)), F32)
    lc_val = jnp.asarray(rng.normal(0, 0.3, (3, 1, DIM)), F32)

    for slot in range(2):
        vmem_ldst.store_state_region(conv_sep.at[slot, 0], plan.conv, c_val)
        vmem_ldst.store_window_log(
            log_sep.at[slot, 0], lconv_sep.at[slot, 0], g_val, k_val, u_val, lc_val,
            config.GDNConfig(
                mode=config.GDNMode.BATCHED,
                dtypes=config.Dtypes(BF16, BF16, F32, F32, F32),
                batch_size=8, dim_size=DIM, kernel_size=KS, tile_size=2,
                num_kq_heads=N_KQ, num_v_heads=N_V, kq_head_dim=D, v_head_dim=D,
                window_size=4,
                state_plan=plan,
                checkpoint_mode=config.CheckpointMode.LOG,
                log_positions=3,
            ),
        )
        vmem_ldst.store_state_region(conv_pk.at[slot, 0], plan.conv, c_val)
        vmem_ldst.store_window_log(
            log_pk.at[slot, 0], lconv_pk.at[slot, 0], g_val, k_val, u_val, lc_val,
            config.GDNConfig(
                mode=config.GDNMode.BATCHED,
                dtypes=config.Dtypes(BF16, BF16, F32, F32, F32),
                batch_size=8, dim_size=DIM, kernel_size=KS, tile_size=2,
                num_kq_heads=N_KQ, num_v_heads=N_V, kq_head_dim=D, v_head_dim=D,
                window_size=4,
                state_plan=plan,
                checkpoint_mode=config.CheckpointMode.LOG,
                log_positions=3,
            ),
        )

    assert np.array_equal(conv_pk._arr, conv_sep._arr)
    assert np.array_equal(log_pk._arr, log_sep._arr)
    assert np.array_equal(lconv_pk._arr, lconv_sep._arr)


def test_pack_kb3_dma_tpu7x_lowering_and_gate(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_GDN_PACK_KB3_DMA", "0")
    jax.clear_caches()
    plan = _q38_fp8_plan(log_positions=3)
    w, nseq, rows = 4, 128, 512
    xs = [
        jax.ShapeDtypeStruct((rows, DIM), BF16),
        jax.ShapeDtypeStruct((rows, N_V), BF16),
        jax.ShapeDtypeStruct((rows, N_V), BF16),
        jax.ShapeDtypeStruct((200, 128, 8, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((KS, 1, DIM), F32),
        jax.ShapeDtypeStruct((N_V,), F32),
        jax.ShapeDtypeStruct((N_V,), F32),
        jax.ShapeDtypeStruct((nseq + 1,), jnp.int32),
        jax.ShapeDtypeStruct((nseq,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
        jax.ShapeDtypeStruct((nseq,), jnp.int32),
        jax.ShapeDtypeStruct((nseq,), jnp.int32),
        jax.ShapeDtypeStruct((nseq, w), jnp.int32),
    ]
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))

    def lower(pack_kb3):
        jax.clear_caches()
        with use_abstract_mesh(mesh):
            return jax.jit(lambda *a: wrapper.fused_conv1d_gdn(
                a[0], a[1], a[2], None, None, a[4], None, a[5], a[6],
                a[7], a[8], a[9], a[10], a[11], a[12],
                n_kq=N_KQ, n_v=N_V, d_k=D, d_v=D, kernel_size=KS,
                state_source=a[3], state_plan=plan, num_spec_tokens=3,
                conv_weight_kmajor=True, batched_only=True, decode_tile_size=8,
                factored_window=True, lean_glue=True, pack_kb3_dma=pack_kb3,
            )).trace(*xs).lower(lowering_platforms=("tpu",)).as_text()

    off_txt = lower(False)
    on_txt = lower(True)
    assert off_txt != on_txt
    off_bc = len(re.search(r'backend_config = "(.*?)"', off_txt, re.S).group(1))
    on_bc = len(re.search(r'backend_config = "(.*?)"', on_txt, re.S).group(1))
    assert on_bc < off_bc
