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
"""Direct unit tests for `vllm_torchtpu.megakernel.core.cache_hlo`."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from vllm_torchtpu.megakernel.core.cache_hlo import (
    _hlo_dtype,
    check_fused_pooled_step_hlo,
    check_pooled_step_hlo,
)
from vllm_torchtpu.megakernel.core.pool import POOL_KERNEL_NAMES, PoolLayout

# Minimal XLA HLO fragments standing in for compiled pooled-step modules
# (split vs fused pool I/O on TPU custom calls and CPU interpret callbacks).
_SPLIT_TPU_OK = (
    "HloModule jit_pooled_step, input_output_alias={ {1}: (3, {}, may-alias) }\n"
    "ENTRY %main {\n"
    "  %pool = f8e4m3fn[64,2,64,4,128]{4,3,2,1,0} parameter(3)\n"
    "  %mk = (bf16[8,256]{1,0}) custom-call(%pool),"
    ' custom_call_target="tpu_custom_call", backend_config="decode_megakernel"\n'
    "  %staging = f8e4m3fn[5,2,64,4,128]{4,3,2,1,0} copy(%pool)\n"
    "  %sc = (f8e4m3fn[64,2,64,4,128]{4,3,2,1,0}) custom-call(%pool),"
    ' custom_call_target="tpu_custom_call", backend_config="scatter_pool_states"\n'
    "  ROOT %out = tuple(%mk, %sc)\n"
    "}\n"
)

_SPLIT_CPU_OK = (
    "HloModule jit_pooled_step_cpu\n"
    "ENTRY %main {\n"
    "  %pool = f8e4m3fn[64,2,64,4,128]{4,3,2,1,0} parameter(3)\n"
    "  %mk = (bf16[8,256]{1,0}) custom-call(%pool),"
    ' custom_call_target="xla_ffi_python_cpu_callback",'
    ' metadata={op_name="pallas_call/decode_body"}\n'
    "  %sc = (f8e4m3fn[64,2,64,4,128]{4,3,2,1,0}) custom-call(%pool),"
    ' custom_call_target="xla_ffi_python_cpu_callback",'
    ' metadata={op_name="pallas_call/scatter_pool_states"}\n'
    "  ROOT %out = tuple(%mk, %sc)\n"
    "}\n"
)

_FUSED_TPU_OK = (
    "HloModule jit_fused_pooled_step, input_output_alias={ {1}: (3, {}, may-alias) }\n"
    "ENTRY %main {\n"
    "  %pool = f8e4m3fn[64,2,64,4,128]{4,3,2,1,0} parameter(3)\n"
    "  %mk = (bf16[8,256]{1,0}, f8e4m3fn[64,2,64,4,128]{4,3,2,1,0})"
    ' custom-call(%pool), custom_call_target="tpu_custom_call",'
    ' backend_config="decode_megakernel"\n'
    "  ROOT %out = tuple(%mk)\n"
    "}\n"
)

_FUSED_CPU_OK = (
    "HloModule jit_fused_pooled_step_cpu\n"
    "ENTRY %main {\n"
    "  %pool = f8e4m3fn[64,2,64,4,128]{4,3,2,1,0} parameter(3)\n"
    "  %mk = (bf16[8,256]{1,0}, f8e4m3fn[64,2,64,4,128]{4,3,2,1,0})"
    ' custom-call(%pool), custom_call_target="xla_ffi_python_cpu_callback",'
    ' metadata={op_name="pallas_call/fused_body"}\n'
    "  ROOT %out = tuple(%mk)\n"
    "}\n"
)


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (jnp.float8_e4m3fn, "f8e4m3fn"),
        (jnp.float8_e5m2, "f8e5m2"),
        (jnp.bfloat16, "bf16"),
        (jnp.float16, "f16"),
        (jnp.float32, "f32"),
        (jnp.int32, "int32"),
    ],
)
def test_hlo_dtype_mapping(dtype, expected: str):
    """`_hlo_dtype` maps page float dtypes to HLO names and falls back to `.name`."""
    assert _hlo_dtype(dtype) == expected


def test_check_fused_pooled_step_hlo_passes_and_rejects_gather_or_scatter():
    """`check_fused_pooled_step_hlo` rejects separate gather or scatter kernels."""
    assert check_fused_pooled_step_hlo(_FUSED_TPU_OK) == (True, "ok")

    gather_name, scatter_name = POOL_KERNEL_NAMES
    for forbidden in (gather_name, scatter_name):
        ok, msg = check_fused_pooled_step_hlo(_FUSED_TPU_OK + f"\n// {forbidden}\n")
        assert not ok
        assert "unexpected separate gather/scatter kernel in fused_pool_io HLO" in msg

    # Custom kernel names override defaults; empty names are ignored.
    ok_def, _ = check_fused_pooled_step_hlo(
        _FUSED_TPU_OK + f"\n// {scatter_name}\n",
        kernel_names=("custom_gather", "custom_scatter"),
    )
    assert ok_def
    ok_cust, msg_cust = check_fused_pooled_step_hlo(
        _FUSED_TPU_OK + "\n// custom_gather\n",
        kernel_names=("custom_gather", "custom_scatter"),
    )
    assert not ok_cust
    assert "unexpected separate gather/scatter kernel" in msg_cust
    assert check_fused_pooled_step_hlo(_FUSED_TPU_OK, kernel_names=("", "")) == (
        True,
        "ok",
    )


def test_check_pooled_step_hlo_passing_modules():
    """Valid split/fused TPU and CPU-interpret HLO modules pass with `'ok'`."""
    assert check_pooled_step_hlo(_SPLIT_TPU_OK) == (True, "ok")
    assert check_pooled_step_hlo(_SPLIT_CPU_OK) == (True, "ok")
    assert check_pooled_step_hlo(_FUSED_TPU_OK, fused_pool_io=True) == (True, "ok")
    assert check_pooled_step_hlo(_FUSED_CPU_OK, fused_pool_io=True) == (True, "ok")

    # `require_scatter=False` passes with a single TPU custom call and no scatter.
    assert check_pooled_step_hlo(_FUSED_TPU_OK, require_scatter=False) == (True, "ok")

    # Copies of non-pool shapes or different dtypes are ignored.
    other_copy = (
        _SPLIT_TPU_OK
        + "%c_dt = bf16[64,2,64,4,128]{4,3,2,1,0} copy(%x)\n"
        + "%c_sh = f8e4m3fn[64,4,32,4,128]{4,3,2,1,0} copy(%y)\n"
    )
    assert check_pooled_step_hlo(other_copy) == (True, "ok")


def test_check_pooled_step_hlo_rejects_non_hlo_mlir_text():
    """HloModule header check rejects StableHLO MLIR text."""
    mlir = (
        "module @jit_pooled_step attributes {mhlo.num_partitions = 1 : i32} {\n"
        "  func.func public @main(%arg0: tensor<64x2x64x4x128xf8E4M3FN>)"
        " -> tensor<64x2x64x4x128xf8E4M3FN> {\n"
        "    return %arg0 : tensor<64x2x64x4x128xf8E4M3FN>\n"
        "  }\n"
        "}\n"
    )
    ok, msg = check_pooled_step_hlo(mlir)
    assert not ok
    assert "not XLA HLO text (no 'HloModule')" in msg
    assert "compile().as_text()" in msg


def test_check_pooled_step_hlo_fused_rejects_separate_gather_or_scatter():
    """Fused pool-I/O check rejects HLO containing separate gather or scatter."""
    for extra in POOL_KERNEL_NAMES:
        hlo = _FUSED_TPU_OK + f'%bad = custom-call(), backend_config="{extra}"\n'
        ok, msg = check_pooled_step_hlo(hlo, fused_pool_io=True)
        assert not ok
        assert "unexpected separate gather/scatter kernel in fused_pool_io HLO" in msg


def test_check_pooled_step_hlo_split_requires_scatter():
    """Split scatter check (`require_scatter=True`) rejects missing scatter."""
    # Single TPU custom call without scatter name fails.
    no_scatter_tpu = (
        "HloModule m\n"
        '%mk = custom-call(), custom_call_target="tpu_custom_call", '
        'backend_config="decode_megakernel"\n'
    )
    ok, msg = check_pooled_step_hlo(no_scatter_tpu)
    assert not ok
    assert "missing scatter_pool_states in HLO" in msg

    # Custom scatter name (and empty fallback) appear in the error message.
    ok_c, msg_c = check_pooled_step_hlo(
        no_scatter_tpu, kernel_names=("g", "my_scatter")
    )
    assert not ok_c and "missing my_scatter in HLO" in msg_c

    ok_e, msg_e = check_pooled_step_hlo(no_scatter_tpu, kernel_names=("g", ""))
    assert not ok_e and "missing scatter in HLO" in msg_e

    # Single CPU interpret callback without scatter name also fails.
    no_scatter_cpu = (
        "HloModule m\n"
        '%mk = custom-call(), custom_call_target="xla_ffi_python_cpu_callback", '
        'metadata={op_name="pallas_call/_body"}\n'
    )
    ok_cpu, msg_cpu = check_pooled_step_hlo(no_scatter_cpu)
    assert not ok_cpu and "missing scatter_pool_states in HLO" in msg_cpu

    # Two TPU custom calls satisfy `has_scatter` even if backend_config omits name.
    two_tpu = "HloModule m\ntpu_custom_call\ntpu_custom_call\n"
    assert check_pooled_step_hlo(two_tpu) == (True, "ok")

    # Two CPU interpret callbacks with no scatter name or TPU custom calls satisfy
    # `has_scatter` via the `n_cpu_cc >= 2` fallback alone.
    two_cpu = "HloModule m\nxla_ffi_python_cpu_callback\nxla_ffi_python_cpu_callback\n"
    assert check_pooled_step_hlo(two_cpu) == (True, "ok")


def test_check_pooled_step_hlo_requires_megakernel_call():
    """Megakernel call check enforces `min_cc` calls, `decode_megakernel`, or
    `pallas_call` + `_body`."""
    # Split (`min_cc=2`): scatter present with only 1 tpu_custom_call fails.
    single_cc = "HloModule m\ntpu_custom_call scatter_pool_states\n"
    ok_split, msg_split = check_pooled_step_hlo(single_cc)
    assert not ok_split
    assert (
        "missing megakernel call in HLO (found 1 tpu_custom_call, need >=2)"
        in msg_split
    )

    # CPU-interpret split (`min_cc=2`): 1 CPU callback reports CPU callback count.
    single_cpu_cc = "HloModule m\nxla_ffi_python_cpu_callback scatter_pool_states\n"
    ok_cpu_s, msg_cpu_s = check_pooled_step_hlo(single_cpu_cc)
    assert not ok_cpu_s
    assert (
        "missing megakernel call in HLO (found 1 xla_ffi_python_cpu_callback, need >=2)"
        in msg_cpu_s
    )

    # Fused (`min_cc=1`): 0 custom calls and no decode_megakernel / pallas_call+_body.
    no_calls = "HloModule m\nENTRY %main { ROOT %p = f32[4] parameter(0) }\n"
    ok_fused, msg_fused = check_pooled_step_hlo(no_calls, fused_pool_io=True)
    assert not ok_fused
    assert (
        "missing megakernel call in HLO (found 0 tpu_custom_call, need >=1)"
        in msg_fused
    )

    # Split with `require_scatter=False` also enforces `min_cc=1`.
    ok_ns, msg_ns = check_pooled_step_hlo(no_calls, require_scatter=False)
    assert not ok_ns
    assert "need >=1" in msg_ns

    # Each `has_mk` fallback passes alone: `decode_megakernel`, `n_cpu_cc >= min_cc`,
    # and `pallas_call` + `_body` (`pallas_call` without `_body` fails).
    decode_only = "HloModule m\ndecode_megakernel\n"
    assert check_pooled_step_hlo(decode_only, fused_pool_io=True) == (True, "ok")

    cpu_fused_only = "HloModule m\nxla_ffi_python_cpu_callback\n"
    assert check_pooled_step_hlo(cpu_fused_only, fused_pool_io=True) == (True, "ok")

    pallas_no_body = (
        'HloModule m\n%x = custom-call(), metadata={op_name="pallas_call"}\n'
    )
    ok_nb, msg_nb = check_pooled_step_hlo(pallas_no_body, fused_pool_io=True)
    assert not ok_nb and "missing megakernel call" in msg_nb

    pallas_with_body = (
        'HloModule m\n%x = custom-call(), metadata={op_name="pallas_call/step_body"}\n'
    )
    assert check_pooled_step_hlo(pallas_with_body, fused_pool_io=True) == (True, "ok")


def test_check_pooled_step_hlo_catches_full_pool_hbm_copies_and_respects_layout():
    """Full-pool HBM copy check catches `copy(` / `copy-start(` and respects layout."""
    head = "HloModule m\ntpu_custom_call tpu_custom_call scatter_pool_states\n"

    # Full-pool synchronous `copy(` (e.g. non-donated pool missing in-place alias).
    copy_line = "%c = f8e4m3fn[64,2,64,4,128]{4,3,2,1,0} copy(%pool)"
    ok_c, msg_c = check_pooled_step_hlo(head + copy_line + "\n")
    assert not ok_c
    assert "unexpected full-pool HBM copy in HLO:" in msg_c
    assert copy_line in msg_c

    # Full-pool async `copy-start(`.
    cs_line = "%cs = (f8e4m3fn[64,2,64,4,128]{4,3,2,1,0}, u32[]) copy-start(%pool)"
    ok_cs, msg_cs = check_pooled_step_hlo(head + cs_line + "\n")
    assert not ok_cs
    assert "unexpected full-pool HBM copy in HLO:" in msg_cs
    assert cs_line in msg_cs

    # 6D rank-prefixed pool `[2,64,2,64,4,128]` has 64 pages >= 16 -> rejected.
    copy_6d = "%c6 = f8e4m3fn[2,64,2,64,4,128]{5,4,3,2,1,0} copy(%pool)"
    ok_6d, msg_6d = check_pooled_step_hlo(head + copy_6d + "\n")
    assert not ok_6d and "unexpected full-pool HBM copy in HLO:" in msg_6d

    # `min_pool_pages` boundary: 15 passes, 16 fails at default=16 (32 flips 16).
    copy_15 = head + "%s15 = f8e4m3fn[15,2,64,4,128]{4,3,2,1,0} copy(%p)\n"
    copy_16 = head + "%s16 = f8e4m3fn[16,2,64,4,128]{4,3,2,1,0} copy(%p)\n"
    copy_32 = head + "%s32 = f8e4m3fn[32,2,64,4,128]{4,3,2,1,0} copy(%p)\n"
    assert check_pooled_step_hlo(copy_15) == (True, "ok")
    assert not check_pooled_step_hlo(copy_16)[0]
    assert check_pooled_step_hlo(copy_16, min_pool_pages=32) == (True, "ok")
    assert not check_pooled_step_hlo(copy_32, min_pool_pages=32)[0]

    # Custom `PoolLayout` page geometry (`kv_page_shape=(4, 32, 4, 128)`).
    lay = PoolLayout(hd=128, kvh=2)
    copy_lay = head + "%cl = f8e4m3fn[64,4,32,4,128] copy(%p)\n"
    copy_def = head + "%cd = f8e4m3fn[64,2,64,4,128] copy(%p)\n"
    staging_lay = head + "%sl = f8e4m3fn[5,4,32,4,128] copy(%p)\n"
    assert not check_pooled_step_hlo(copy_lay, layout=lay)[0]
    assert check_pooled_step_hlo(copy_def, layout=lay) == (True, "ok")
    assert check_pooled_step_hlo(staging_lay, layout=lay) == (True, "ok")

    # Explicit `page_size`/`kvh`/`hd` kwargs override `layout`.
    copy_ovr = head + "%co = f8e4m3fn[64,4,32,4,64] copy(%p)\n"
    ok_ovr, msg_ovr = check_pooled_step_hlo(
        copy_ovr, page_size=64, kvh=2, hd=128, layout=PoolLayout()
    )
    assert not ok_ovr and "unexpected full-pool HBM copy" in msg_ovr

    # Custom `page_dtype` matches HLO dtype name (`bf16`) and its page shape
    # (`bf16` packs 2 values per 32-bit word: `(2, 128, 2, 128)`).
    lay_bf16 = PoolLayout(page_dtype=jnp.bfloat16)
    copy_bf16 = head + "%cb = bf16[64,2,128,2,128] copy(%p)\n"
    ok_b, msg_b = check_pooled_step_hlo(copy_bf16, layout=lay_bf16)
    assert not ok_b and "unexpected full-pool HBM copy" in msg_b
    assert check_pooled_step_hlo(copy_def, layout=lay_bf16) == (True, "ok")


def test_check_pooled_step_hlo_catches_vmem_s1_pool_copy():
    """VMEM `S(1)` copy check catches full-pool copies into VMEM."""
    head = "HloModule m\ntpu_custom_call tpu_custom_call scatter_pool_states\n"
    vmem_copy = "%v = f8e4m3fn[64,2,64,4,128]{4,3,2,1,0:T(8,128)(4,1)S(1)} copy(%pool)"
    ok_v, msg_v = check_pooled_step_hlo(head + vmem_copy + "\n")
    assert not ok_v
    assert "pool operand copied to VMEM S(1):" in msg_v
    assert vmem_copy in msg_v

    vmem_cs = (
        "%vs = (f8e4m3fn[64,2,64,4,128]{4,3,2,1,0:T(8,128)(4,1)S(1)}, u32[]) "
        "copy-start(%pool)"
    )
    ok_vs, msg_vs = check_pooled_step_hlo(head + vmem_cs + "\n")
    assert not ok_vs
    assert "pool operand copied to VMEM S(1):" in msg_vs

    # Small staging slice into VMEM (`< min_pool_pages`) is allowed.
    vmem_small = (
        head + "%vs = f8e4m3fn[4,2,64,4,128]{4,3,2,1,0:T(8,128)(4,1)S(1)} copy(%p)\n"
    )
    assert check_pooled_step_hlo(vmem_small) == (True, "ok")
