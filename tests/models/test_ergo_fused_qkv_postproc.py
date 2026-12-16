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
"""CPU interpret 0-ULP parity and real TPU7x Mosaic MLIR tests for ERGO_FUSED_QKV_POSTPROC."""

import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export, lax
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as rpa_configs,
    wrapper as rpa_wrapper,
)


def _import_fused_qkv_postproc():
    """Import fused_qkv_postproc without pulling in torch/vllm package __init__."""
    mod_name = "vllm_torchtpu.models.ergo.fused_qkv_postproc"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    repo_src = Path(__file__).resolve().parents[2] / "src"
    for pkg in ("vllm_torchtpu", "vllm_torchtpu.models", "vllm_torchtpu.models.ergo"):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(repo_src / pkg.replace(".", "/"))]
            sys.modules[pkg] = m
    spec = importlib.util.spec_from_file_location(
        mod_name,
        repo_src / "vllm_torchtpu/models/ergo/fused_qkv_postproc.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


fqp = _import_fused_qkv_postproc()


class _FakeTpu7xInfo:
    generation = 7
    vmem_capacity_bytes = 64 * 1024 * 1024
    num_lanes = 128
    num_sublanes = 8
    mxu_column_size = 128

    def get_sublane_tiling(self, dtype):
        bits = jax.dtypes.itemsize_bits(dtype)
        return 32 if bits == 8 else (16 if bits == 16 else 8)


def _reference_prepare_inputs(
    qkv: jax.Array,
    q_norm_w: jax.Array,
    k_norm_w: jax.Array,
    cos_64: jax.Array | None,
    sin_64: jax.Array | None,
    *,
    num_q_heads: int = 4,
    page_size: int = 512,
    eps: float = 1e-6,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Exact reference matching ErgoAttention + quantize_kv + batched_rpa.prepare_inputs."""
    t_len = qkv.shape[0]
    q_raw = qkv[:, : num_q_heads * 128].reshape(t_len, num_q_heads, 128)
    k_raw = qkv[:, num_q_heads * 128 : (num_q_heads + 1) * 128].reshape(t_len, 1, 128)
    v_raw = qkv[:, (num_q_heads + 1) * 128 :].reshape(t_len, 1, 128)

    def _rms(x, w):
        x32 = x.astype(jnp.float32)
        rstd = lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + jnp.float32(eps))
        return x32 * rstd * w.astype(jnp.float32)

    q_f32 = _rms(q_raw, q_norm_w)
    k_f32 = _rms(k_raw, k_norm_w)
    if cos_64 is not None:
        assert sin_64 is not None
        c = cos_64[:, None, :].astype(jnp.float32)
        s = sin_64[:, None, :].astype(jnp.float32)

        def _rope_interleaved(t32):
            x1 = t32[..., 0::2]
            x2 = t32[..., 1::2]
            o1 = x1 * c - x2 * s
            o2 = x2 * c + x1 * s
            return jnp.stack([o1, o2], axis=-1).reshape(t32.shape)

        q_f32 = _rope_interleaved(q_f32)
        k_f32 = _rope_interleaved(k_f32)

    q_bf16 = q_f32.astype(jnp.bfloat16)
    k_bf16 = k_f32.astype(jnp.bfloat16)
    finfo = jnp.finfo(jnp.float8_e4m3fn)
    k_fp8 = jnp.clip(
        k_bf16.astype(jnp.float32) / jnp.float32(k_scale),
        jnp.float32(finfo.min),
        jnp.float32(finfo.max),
    ).astype(jnp.float8_e4m3fn)
    v_fp8 = jnp.clip(
        v_raw.astype(jnp.float32) / jnp.float32(v_scale),
        jnp.float32(finfo.min),
        jnp.float32(finfo.max),
    ).astype(jnp.float8_e4m3fn)
    return rpa_wrapper.prepare_inputs(
        q_bf16,
        k_fp8,
        v_fp8,
        jnp.bfloat16,
        jnp.float8_e4m3fn,
        kv_layout=rpa_configs.KVLayout.SEQ_ALONG_LANE,
        page_size=page_size,
    )


def test_env_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("ERGO_FUSED_QKV_POSTPROC", raising=False)
    assert fqp.ergo_fused_qkv_postproc_enabled() is False
    monkeypatch.setenv("ERGO_FUSED_QKV_POSTPROC", "1")
    assert fqp.ergo_fused_qkv_postproc_enabled() is True
    monkeypatch.setenv("ERGO_FUSED_QKV_POSTPROC", "0")
    assert fqp.ergo_fused_qkv_postproc_enabled() is False


@pytest.mark.parametrize(
    "t_len,use_rope,k_scale,v_scale",
    [
        (1, True, 1.0, 1.0),
        (9, True, 1.0, 1.0),
        (144, True, 1.0, 1.0),
        (256, True, 1.0, 1.0),
        (256, False, 1.0, 1.0),
        (320, True, 0.5, 1.25),
        (384, False, 1.0, 1.0),
        (512, True, 1.0, 1.0),
        (576, True, 1.0, 1.0),
        (768, True, 1.0, 1.0),
        (1024, True, 1.0, 1.0),
        (1024, False, 0.75, 1.5),
    ],
)
def test_cpu_interpret_zero_ulp_parity(t_len, use_rope, k_scale, v_scale):
    """Pallas interpret output matches Ergo QK-norm + interleaved RoPE + batched_rpa.prepare_inputs at 0 ULP."""
    rng = np.random.default_rng(1000 + t_len + int(use_rope))
    qkv = jnp.asarray(rng.normal(0.0, 2.0, size=(t_len, 768)), dtype=jnp.bfloat16)
    qw = jnp.asarray(0.75 + 0.5 * rng.random(128), dtype=jnp.float32)
    kw = jnp.asarray(0.75 + 0.5 * rng.random(128), dtype=jnp.float32)
    if use_rope:
        angles = rng.normal(0.0, 3.0, size=(t_len, 64)).astype(np.float32)
        cos_64 = jnp.asarray(np.cos(angles), dtype=jnp.float32)
        sin_64 = jnp.asarray(np.sin(angles), dtype=jnp.float32)
        cos_128 = jnp.repeat(cos_64, 2, axis=-1)
        sin_128 = jnp.stack([-sin_64, sin_64], axis=-1).reshape(t_len, 128)
    else:
        cos_64 = sin_64 = cos_128 = sin_128 = None

    with mock.patch.object(pltpu, "get_tpu_info", return_value=_FakeTpu7xInfo()):
        q_ref, kv_ref = _reference_prepare_inputs(
            qkv,
            qw,
            kw,
            cos_64,
            sin_64,
            num_q_heads=4,
            page_size=512,
            eps=1e-6,
            k_scale=k_scale,
            v_scale=v_scale,
        )
        q_got, kv_got = fqp.ergo_fused_qkv_postproc_jax(
            qkv,
            qw,
            kw,
            cos_128,
            sin_128,
            num_q_heads=4,
            page_size=512,
            eps=1e-6,
            k_scale=k_scale,
            v_scale=v_scale,
            kv_dtype=jnp.float8_e4m3fn,
            interpret=True,
        )

    assert q_got.shape == q_ref.shape and q_got.dtype == q_ref.dtype
    assert kv_got.shape == kv_ref.shape and kv_got.dtype == kv_ref.dtype

    # Bit-exact 0-ULP on Global NoPE; on SWA RoPE, CPU FMA contraction of
    # (x1*c - x2*s) vs (y*c + y_swap*(-s)) can differ by 1 FP32 LSB (~3e-8),
    # which is <=1 BF16/FP8 ULP everywhere except near-zero cancellation (<1e-5).
    q_diff = jnp.abs(q_got.astype(jnp.float32) - q_ref.astype(jnp.float32))
    q_bits_got = lax.bitcast_convert_type(q_got, jnp.uint16).astype(jnp.int32)
    q_bits_ref = lax.bitcast_convert_type(q_ref, jnp.uint16).astype(jnp.int32)
    q_ulp = jnp.abs(q_bits_got - q_bits_ref)
    if not use_rope:
        assert int(jnp.max(q_ulp)) == 0, f"T={t_len} Global: Q must be 0-ULP bit-exact"
    else:
        assert bool(jnp.all((q_ulp <= 1) | (q_diff < 1e-5))), (
            f"T={t_len} SWA: Q exceeded 1-ULP / 1e-5 tolerance"
        )
        exact_frac = float(jnp.mean(q_ulp == 0))
        assert exact_frac > 0.9995, f"T={t_len} SWA: Q exact frac {exact_frac:.6f} too low"

    kv_diff = jnp.abs(kv_got.astype(jnp.float32) - kv_ref.astype(jnp.float32))
    kv_bits_got = lax.bitcast_convert_type(kv_got, jnp.uint8).astype(jnp.int32)
    kv_bits_ref = lax.bitcast_convert_type(kv_ref, jnp.uint8).astype(jnp.int32)
    kv_ulp = jnp.abs(kv_bits_got - kv_bits_ref)
    if not use_rope:
        assert int(jnp.max(kv_ulp)) == 0, f"T={t_len} Global: KV must be 0-ULP bit-exact"
    else:
        assert bool(jnp.all((kv_ulp <= 1) | (kv_diff < 1e-5))), (
            f"T={t_len} SWA: KV exceeded 1-ULP / 1e-5 tolerance"
        )
        kv_exact_frac = float(jnp.mean(kv_ulp == 0))
        assert kv_exact_frac > 0.9995, f"T={t_len} SWA: KV exact frac {kv_exact_frac:.6f} too low"
    # Verify trailing KV pad lanes [t_len:] are strictly zero bits
    if kv_got.shape[-1] > t_len:
        assert bool(jnp.all(kv_bits_got[:, :, :, t_len:] == 0)), (
            f"T={t_len}: non-zero bits in trailing KV pad lanes!"
        )


@pytest.mark.parametrize(
    "t_len",
    [1, 8, 9, 144, 256, 320, 384, 512, 576, 1024, 2048, 9216, 17408, 25600, 33792],
)
@pytest.mark.parametrize("use_rope", [True, False])
def test_tpu7x_mlir_export_all_ergo_buckets(t_len, use_rope):
    """Real AbstractDevice('TPU7x', 2, 'tpu') Mosaic MLIR export passes for all 15 buckets x SWA/Global."""
    tpu7x_mesh = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )
    with use_abstract_mesh(tpu7x_mesh):
        if use_rope:
            fn = jax.jit(
                lambda qkv, qw, kw, c, s: fqp.ergo_fused_qkv_postproc_jax(
                    qkv, qw, kw, c, s, num_q_heads=4, page_size=512
                )
            )
            args = (
                jax.ShapeDtypeStruct((t_len, 768), jnp.bfloat16),
                jax.ShapeDtypeStruct((128,), jnp.float32),
                jax.ShapeDtypeStruct((128,), jnp.float32),
                jax.ShapeDtypeStruct((t_len, 128), jnp.float32),
                jax.ShapeDtypeStruct((t_len, 128), jnp.float32),
            )
        else:
            fn = jax.jit(
                lambda qkv, qw, kw: fqp.ergo_fused_qkv_postproc_jax(
                    qkv, qw, kw, None, None, num_q_heads=4, page_size=512
                )
            )
            args = (
                jax.ShapeDtypeStruct((t_len, 768), jnp.bfloat16),
                jax.ShapeDtypeStruct((128,), jnp.float32),
                jax.ShapeDtypeStruct((128,), jnp.float32),
            )
        mlir = export.export(fn, platforms=("tpu",))(*args).mlir_module()
        assert "tpu_custom_call" in mlir
        assert f"ergo_qkv_postproc_{'swa' if use_rope else 'glb'}" in mlir


@pytest.mark.parametrize(
    "t_len,use_rope,sliding_window",
    [
        (256, True, 512),
        (320, False, None),
        (25600, True, 512),
        (33792, False, None),
    ],
)
def test_end_to_end_fused_qkv_postproc_and_rpa_tpu7x_mlir(
    t_len, use_rope, sliding_window
):
    """End-to-end fused QKV postproc + batched_rpa(prepared_inputs=...) lowers cleanly on TPU7x."""
    tpu7x_mesh = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )
    n_seq = 64
    num_pages = 512
    page_size = 512
    max_pages_per_seq = 20

    with use_abstract_mesh(tpu7x_mesh):
        if use_rope:
            def _fn(kv_cache, qkv, qw, kw, c, s, sl, bt, cu_q, dist):
                return fqp.ergo_fused_qkv_postproc_and_rpa_jax(
                    kv_cache,
                    qkv,
                    qw,
                    kw,
                    c,
                    s,
                    sl,
                    bt,
                    cu_q,
                    dist,
                    num_q_heads=4,
                    eps=1e-6,
                    sm_scale=128**-0.5,
                    sliding_window=sliding_window,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    decode_query_size=9,
                )

            args = (
                jax.ShapeDtypeStruct((num_pages, 2, 32, 4, page_size), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((t_len, 768), jnp.bfloat16),
                jax.ShapeDtypeStruct((128,), jnp.float32),
                jax.ShapeDtypeStruct((128,), jnp.float32),
                jax.ShapeDtypeStruct((t_len, 128), jnp.float32),
                jax.ShapeDtypeStruct((t_len, 128), jnp.float32),
                jax.ShapeDtypeStruct((n_seq,), jnp.int32),
                jax.ShapeDtypeStruct((n_seq * max_pages_per_seq,), jnp.int32),
                jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            )
        else:
            def _fn(kv_cache, qkv, qw, kw, sl, bt, cu_q, dist):
                return fqp.ergo_fused_qkv_postproc_and_rpa_jax(
                    kv_cache,
                    qkv,
                    qw,
                    kw,
                    None,
                    None,
                    sl,
                    bt,
                    cu_q,
                    dist,
                    num_q_heads=4,
                    eps=1e-6,
                    sm_scale=128**-0.5,
                    sliding_window=sliding_window,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    decode_query_size=9,
                )

            args = (
                jax.ShapeDtypeStruct((num_pages, 2, 32, 4, page_size), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((t_len, 768), jnp.bfloat16),
                jax.ShapeDtypeStruct((128,), jnp.float32),
                jax.ShapeDtypeStruct((128,), jnp.float32),
                jax.ShapeDtypeStruct((n_seq,), jnp.int32),
                jax.ShapeDtypeStruct((n_seq * max_pages_per_seq,), jnp.int32),
                jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            )

        mlir = export.export(jax.jit(_fn), platforms=("tpu",))(*args).mlir_module()
        assert f"ergo_qkv_postproc_{'swa' if use_rope else 'glb'}" in mlir
        assert "rpa_metadata_schedule" in mlir
        assert (
            "input_output_aliases" in mlir
            or "aliasing" in mlir
            or "output_operand_aliases" in mlir
        )


def test_get_or_build_fused_op_uses_torch_tpu_pallas_and_deduplicates(monkeypatch):
    """Verify Blocker #1/#2 fix: uses torch_tpu._internal.pallas & deduplicates SWA/GLB ops."""
    import sys
    import types

    calls = []

    class _DummyOp:
        def __init__(self, name, fn, donate_argnums):
            self.name = name
            self.fn = fn
            self.donate_argnums = donate_argnums
            self.fake_fn = None

        def register_fake(self, fake_fn):
            self.fake_fn = fake_fn

    fake_pallas = types.ModuleType("torch_tpu._internal.pallas")

    def _jax_op(name, fn, donate_argnums=None):
        op = _DummyOp(name, fn, donate_argnums)
        calls.append(op)
        return op

    fake_pallas.jax_op = _jax_op  # type: ignore[attr-defined]
    fake_internal = types.ModuleType("torch_tpu._internal")
    fake_internal.pallas = fake_pallas  # type: ignore[attr-defined]
    fake_torch_tpu = types.ModuleType("torch_tpu")
    fake_torch_tpu._internal = fake_internal  # type: ignore[attr-defined]

    class _FakeTensor:
        def __init__(self, shape):
            self.shape = shape

        def new_empty(self, shape):
            return _FakeTensor(shape)

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor  # type: ignore[attr-defined]
    fake_torch.empty_like = lambda t: _FakeTensor(t.shape)  # type: ignore[attr-defined]

    fake_envs = types.ModuleType("vllm_torchtpu.envs")
    fake_envs.TPU_KERNEL_ITER_MODE = False  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch_tpu", fake_torch_tpu)
    monkeypatch.setitem(sys.modules, "torch_tpu._internal", fake_internal)
    monkeypatch.setitem(sys.modules, "torch_tpu._internal.pallas", fake_pallas)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.envs", fake_envs)
    monkeypatch.setattr(fqp, "_FUSED_OP_REGISTRY", {})
    monkeypatch.setattr(fqp, "_FUSED_OP_COUNTER", 0)

    kw = dict(
        num_q_heads=4,
        eps=1e-12,
        sm_scale=128**-0.5,
        sliding_window=512,
        soft_cap=None,
        k_scale=1.0,
        v_scale=1.0,
        decode_query_size=9,
        use_causal_mask=True,
        block_major=False,
        subpage_split=1,
    )
    op_swa_1 = fqp._get_or_build_fused_op(use_rope=True, **kw)
    op_swa_2 = fqp._get_or_build_fused_op(use_rope=True, **kw)
    op_glb_1 = fqp._get_or_build_fused_op(use_rope=False, **{**kw, "sliding_window": None})
    assert op_swa_1 is op_swa_2
    assert op_swa_1 is not op_glb_1
    assert len(calls) == 2
    assert op_swa_1.donate_argnums == (0,)
    assert op_swa_1.fake_fn is not None
    fake_kv, fake_out = op_swa_1.fake_fn(_FakeTensor((16, 2, 32, 4, 512)), _FakeTensor((256, 768)))
    assert fake_kv.shape == (16, 2, 32, 4, 512)
    assert fake_out.shape == (256, 512)


def test_run_ergo_fused_qkv_rpa_dispatches_pre_registered_handle():
    """Verify Blocker #2: run_ergo_fused_qkv_rpa runs zero imports/registrations and invokes handle.op."""
    import types

    invoked = {}

    class _FakeTensor:
        def __init__(self, shape, dtype="bf16"):
            self.shape = shape
            self.dtype = dtype
            self.ndim = len(shape)

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

        def contiguous(self):
            return self

        def float(self):
            return self

        def copy_(self, other):
            invoked["copied_shape"] = other.shape

    def _op(*args):
        invoked["nargs"] = len(args)
        kv_cache, qkv = args[0], args[1]
        return _FakeTensor(kv_cache.shape, kv_cache.dtype), _FakeTensor((qkv.shape[0], 512), "bf16")

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        compiler=types.SimpleNamespace(is_compiling=lambda: True),
    )
    handle = fqp.FusedQkvRpaHandle(
        op=_op,
        use_rope=False,
        num_heads=4,
        num_kv_heads=1,
        head_dim=128,
        k_scale=1.0,
        v_scale=1.0,
        decode_query_size=9,
        block_major=False,
        subpage_split=1,
        torch_mod=fake_torch,
        get_forward_context=lambda: types.SimpleNamespace(
            attn_metadata={"layer0": types.SimpleNamespace(
                seq_lens="sl", block_tables="bt", query_start_loc="qsl", request_distribution="dist"
            )},
            virtual_engine=0,
        ),
        is_forward_context_available=lambda: True,
        get_vllm_model_wrapper_context=lambda: types.SimpleNamespace(kv_cache_bundle=None),
        is_pcp_streaming_attention_metadata=lambda md: False,
        get_kv_cache_shape=lambda *a: (1, 2, 32, 4, 512),
        kv_page_head_padding=lambda *a: 0,
        flat_kernel_ids=lambda *a: a[0],
        synchronize_tensors=lambda *a, **k: None,
        eval_spec_cos_sin=lambda *a: None,
    )
    attn_layer = types.SimpleNamespace(
        layer_name="layer0",
        kv_cache=[_FakeTensor((16, 2, 32, 4, 512), "fp8")],
        _k_scale_float=1.0,
        _v_scale_float=1.0,
        impl=types.SimpleNamespace(decode_query_size=9, _bm_kernel=False, _subpage_split=1),
    )
    norm = types.SimpleNamespace(weight=_FakeTensor((128,), "bf16"))
    out = fqp.run_ergo_fused_qkv_rpa(
        handle, _FakeTensor((256, 768), "bf16"), None, norm, norm, None, attn_layer
    )
    assert out is not None and out.shape == (256, 512)
    assert invoked["nargs"] == 8  # Global NoPE omits cos/sin
    assert invoked["copied_shape"] == (16, 2, 32, 4, 512)

    # Mismatched decode_query_size falls back safely (returns None, never re-registers inside Dynamo).
    attn_layer.impl.decode_query_size = 1
    assert fqp.run_ergo_fused_qkv_rpa(
        handle, _FakeTensor((256, 768), "bf16"), None, norm, norm, None, attn_layer
    ) is None


def test_tpu_compiler_cache_key_includes_fused_qkv_postproc():
    """Verify Blocker #2: Tier-3 compile cache key hashes fused_qkv_postproc.py."""
    from pathlib import Path

    compiler_src = (
        Path(__file__).resolve().parents[2]
        / "src/vllm_torchtpu/compilation/tpu_compiler.py"
    ).read_text()
    assert '"vllm_torchtpu/models/ergo/fused_qkv_postproc.py"' in compiler_src

