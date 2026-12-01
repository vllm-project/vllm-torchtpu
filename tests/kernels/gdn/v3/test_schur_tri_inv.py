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
"""Unit and adversarial stability tests for masked recursive Schur inversion."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.gdn.v3 import compute_gdn, config, wrapper


def _fp64_inv_unit_lower(a_np: np.ndarray) -> np.ndarray:
    h, c, _ = a_np.shape
    eye = np.broadcast_to(np.eye(c, dtype=np.float64), (h, c, c)).copy()
    return np.linalg.solve(a_np.astype(np.float64), eye)


def _from_g_beta_k(
    g_log: np.ndarray, beta: np.ndarray, k: np.ndarray
) -> np.ndarray:
    c = g_log.shape[1]
    tril = np.tril(np.ones((c, c), dtype=np.float64), k=-1)
    gc = np.cumsum(g_log, axis=1)
    diff = gc[:, :, None] - gc[:, None, :]
    gmap = np.where(tril[None] > 0, np.exp(np.where(tril[None] > 0, diff, 0.0)), 0.0)
    kkt = np.einsum("hcd,hed->hce", k, k)
    return (np.eye(c, dtype=np.float64)[None] + gmap * beta[:, :, None] * kkt).astype(
        np.float32
    )


def _fp64_gdn_per_seq(q, k, v, g_log, beta, s0):
    q_r = np.repeat(q.astype(np.float64), 3, axis=0)
    k_r = np.repeat(k.astype(np.float64), 3, axis=0)
    v64 = v.astype(np.float64)
    g64 = g_log[0].T.astype(np.float64)
    b64 = beta[0].T.astype(np.float64)
    s = s0.astype(np.float64).copy()
    outs = np.zeros_like(v64)
    for t in range(v64.shape[1]):
        s = s * np.exp(g64[:, t])[:, None, None]
        kt, qt, vt = k_r[:, t, :], q_r[:, t, :], v64[:, t, :]
        kv = np.einsum("hd,hdv->hv", kt, s)
        s = s + kt[:, :, None] * (b64[:, t : t + 1] * (vt - kv))[:, None, :]
        outs[:, t, :] = np.einsum("hd,hdv->hv", qt, s)
    return outs, s


@pytest.mark.parametrize("chunk", [1, 2, 4, 6, 8, 16, 32, 64, 128])
def test_schur_inversion_chunk_sizes(chunk: int):
    rng = np.random.default_rng(chunk)
    h = 4
    tril = np.tril(np.ones((chunk, chunk), dtype=np.float64), k=-1)
    a_np = (
        np.eye(chunk, dtype=np.float64)[None]
        + (0.5 / np.sqrt(chunk)) * rng.standard_normal((h, chunk, chunk)) * tril[None]
    ).astype(np.float32)
    x64 = _fp64_inv_unit_lower(a_np)
    x_schur = np.asarray(
        jax.jit(compute_gdn.invert_triangular_matrix_schur)(jnp.asarray(a_np)),
        dtype=np.float64,
    )
    assert np.all(np.isfinite(x_schur))
    scale = max(1.0, float(np.max(np.abs(x64))))
    assert np.max(np.abs(x_schur - x64)) / scale < 1e-2


@pytest.mark.parametrize("chunk", [64, 128])
def test_schur_inversion_adversarial_regimes(chunk: int):
    rng = np.random.default_rng(42 + chunk)
    h = 24
    tril = np.tril(np.ones((chunk, chunk), dtype=np.float64), k=-1)
    eye = np.eye(chunk, dtype=np.float64)
    u = rng.standard_normal((h, 1, 128))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    eps = rng.standard_normal((h, chunk, 128))
    eps /= np.linalg.norm(eps, axis=-1, keepdims=True)
    k_al = u + 0.33 * eps
    k_al /= np.linalg.norm(k_al, axis=-1, keepdims=True)
    k_cos05 = u + 1.0 * eps
    k_cos05 /= np.linalg.norm(k_cos05, axis=-1, keepdims=True)
    k_eq = np.broadcast_to(u, (h, chunk, 128)).copy()
    scales = np.geomspace(1e-4, 5.0, h)[:, None]

    cases = {
        "qwen_mixed": _from_g_beta_k(
            -scales * rng.uniform(0.5, 1.5, (h, chunk)),
            rng.uniform(0.05, 0.99, (h, chunk)),
            k_cos05,
        ),
        "aligned_g0_b050": (eye[None] + tril[None] * 0.50).astype(np.float32),
        "cos05_g005_b080": _from_g_beta_k(
            np.full((h, chunk), -0.05), np.full((h, chunk), 0.80), k_cos05
        ),
        "aligned_g005_b090": _from_g_beta_k(
            np.full((h, chunk), -0.05), np.full((h, chunk), 0.90), k_eq
        ),
        "aligned_g0_b0999_kk09": _from_g_beta_k(
            np.full((h, chunk), -1e-5), np.full((h, chunk), 0.999), k_al
        ),
        "const_L0999": (eye[None] + tril[None] * 0.999).astype(np.float32),
        "sharp_g45": _from_g_beta_k(
            np.full((h, chunk), -45.0), np.full((h, chunk), 0.99), k_al
        ),
    }
    inv_fn = jax.jit(compute_gdn.invert_triangular_matrix_schur)
    ref_fn = jax.jit(lambda x: compute_gdn.invert_triangular_matrix(x, block_size=4))
    for name, a_np in cases.items():
        x64 = _fp64_inv_unit_lower(a_np)
        a_dev = jnp.asarray(a_np)
        x_schur = np.asarray(inv_fn(a_dev), dtype=np.float64)
        x_stock = np.asarray(ref_fn(a_dev), dtype=np.float64)
        assert np.all(np.isfinite(x_schur)), f"non-finite in {name}"
        err_schur = float(np.max(np.abs(x_schur - x64)))
        err_stock = float(np.max(np.abs(x_stock - x64)))
        assert err_schur < 2e-2, f"{name}: err_schur={err_schur}"
        assert err_schur <= max(err_stock * 2.0, 1e-3), (
            f"{name}: schur={err_schur} vs stock={err_stock}"
        )


@pytest.mark.parametrize("chunk", [64, 128])
def test_chunked_gdn_per_seq_schur_vs_fp64(chunk: int):
    rng = np.random.default_rng(123 + chunk)

    def _norm(x):
        return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-6)

    u = _norm(rng.standard_normal((8, 1, 128)))
    eps = _norm(rng.standard_normal((8, chunk, 128)))
    q = _norm(rng.standard_normal((8, chunk, 128))) * (128**-0.5)
    k = _norm(rng.standard_normal((8, chunk, 128)))
    k_al = _norm(u + 0.33 * eps)
    v = rng.standard_normal((24, chunk, 128))
    s0 = rng.standard_normal((24, 128, 128)) * 0.1
    g_step = np.full((1, chunk, 24), -1e-4)
    g_step[:, chunk // 2, :] = -45.0

    q_p, k_p, v_p = q.copy(), k_al.copy(), v.copy()
    g_p, b_p = np.full((1, chunk, 24), -45.0), np.full((1, chunk, 24), 0.99)
    q_p[:, 17:] = k_p[:, 17:] = v_p[:, 17:] = g_p[:, 17:] = b_p[:, 17:] = 0.0

    cases = {
        "rand": (
            q,
            k,
            v,
            -np.exp(-1.0) * np.log1p(np.exp(rng.standard_normal((1, chunk, 24)))),
            1.0 / (1.0 + np.exp(-rng.standard_normal((1, chunk, 24)))),
            s0,
        ),
        "sharp_g45": (
            q,
            k,
            v,
            np.full((1, chunk, 24), -45.0),
            np.full((1, chunk, 24), 0.9),
            s0,
        ),
        "aligned_g0_b0999": (
            q,
            k_al,
            v,
            np.full((1, chunk, 24), -1e-5),
            np.full((1, chunk, 24), 0.999),
            s0,
        ),
        "step_g45": (q, k_al, v * 5.0, g_step, np.full((1, chunk, 24), 0.95), s0),
        "partial17_g45": (q_p, k_p, v_p, g_p, b_p, s0),
    }

    cfg_schur = config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(
            jnp.bfloat16, jnp.bfloat16, jnp.float32, jnp.float32, jnp.bfloat16
        ),
        batch_size=chunk,
        dim_size=5120,
        kernel_size=4,
        tile_size=chunk,
        num_kq_heads=8,
        num_v_heads=24,
        kq_head_dim=128,
        v_head_dim=128,
        use_schur_tri_inv=True,
    )
    assert cfg_schur.get_kernel_name().endswith("_schur")
    fn = jax.jit(
        lambda q_, k_, v_, g_, b_, s_: compute_gdn.chunked_gdn_per_seq(
            q_, k_, v_, g_, b_, s_, cfg_schur
        )
    )
    for name, tensors in cases.items():
        o64, s64 = _fp64_gdn_per_seq(*tensors)
        oj, sj = fn(*(jnp.asarray(x, dtype=jnp.float32) for x in tensors))
        on, sn = np.asarray(oj, dtype=np.float64), np.asarray(sj, dtype=np.float64)
        assert np.all(np.isfinite(on)) and np.all(np.isfinite(sn)), name
        assert np.max(np.abs(on - o64)) < 0.1, f"{name}: out err"
        assert np.max(np.abs(sn - s64)) < 0.25, f"{name}: state err"


def test_fused_conv1d_gdn_schur_wrapper_and_ragged(monkeypatch):
    """Verify opt-in wrapper flags on TPU, ragged multi-seq tail, and C=64/128."""
    n_kq, n_v, d_k, d_v, ksz, dim = 8, 24, 128, 128, 4, 5120
    m = 512
    qkvz = jax.random.normal(jax.random.PRNGKey(0), (m, 8192), jnp.bfloat16) * 0.2
    b = jax.random.normal(jax.random.PRNGKey(1), (m, n_v), jnp.bfloat16) * 0.5
    a = jax.random.normal(jax.random.PRNGKey(2), (m, n_v), jnp.bfloat16) * 0.5
    cw = jax.random.normal(jax.random.PRNGKey(3), (dim, 1, ksz), jnp.bfloat16) * 0.2
    al = jnp.full((n_v,), -1.0, jnp.float32)
    db = jnp.zeros((n_v,), jnp.float32)
    cs = jnp.zeros((4, ksz - 1, dim), jnp.float32)
    rs = jnp.zeros((4, n_v, d_k, d_v), jnp.float32)
    # Two ragged prefill sequences (145 and 197 tokens) plus padded tail to 512.
    qsl = jnp.array([0, 145, 342], dtype=jnp.int32)
    sidx = jnp.array([0, 1], dtype=jnp.int32)
    dist = jnp.array([0, 2, 2], dtype=jnp.int32)
    slens = jnp.array([145, 197], dtype=jnp.int32)

    def _run(schur: str, chunk: str | None):
        monkeypatch.setenv("TPU_GDN_SCHUR_TRI_INV", schur)
        if chunk is None:
            monkeypatch.delenv("TPU_GDN_PREFILL_CHUNK_SIZE", raising=False)
        else:
            monkeypatch.setenv("TPU_GDN_PREFILL_CHUNK_SIZE", chunk)
        wrapper.fused_conv1d_gdn.clear_cache()
        (_, out_rs), out = wrapper.fused_conv1d_gdn(
            qkvz,
            b,
            a,
            (jnp.zeros_like(cs), jnp.zeros_like(rs)),
            cw,
            None,
            al,
            db,
            qsl,
            sidx,
            dist,
            slens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=ksz,
            compute_precision=jnp.float32,
            prefill_only=True,
        )
        return np.asarray(out, dtype=np.float32), np.asarray(out_rs, dtype=np.float32)

    ref_o, ref_s = _run("0", None)
    off_o, off_s = _run("0", None)
    np.testing.assert_array_equal(ref_o, off_o)
    np.testing.assert_array_equal(ref_s, off_s)

    for chunk in (None, "64", "128"):
        so, ss = _run("1", chunk)
        assert np.all(np.isfinite(so)) and np.all(np.isfinite(ss))
        assert np.max(np.abs(so[:342] - ref_o[:342])) < 1e-3
        assert np.max(np.abs(ss[:2] - ref_s[:2])) < 1e-3
        # Padded tail stays zero when zero_initialize_out=True.
        np.testing.assert_array_equal(so[342:], 0.0)
    wrapper.fused_conv1d_gdn.clear_cache()


def test_schur_non_pow2_fallback_block_size(monkeypatch):
    """Non-power-of-two fallback forwards fallback_block_size when divisible."""
    seen: list[int] = []
    orig_inv = compute_gdn.invert_triangular_matrix

    def _spy_inv(t, block_size=16):
        seen.append(block_size)
        return orig_inv(t, block_size=block_size)

    monkeypatch.setattr(compute_gdn, "invert_triangular_matrix", _spy_inv)
    compute_gdn.invert_triangular_matrix_schur(
        jnp.broadcast_to(jnp.eye(12, dtype=jnp.float32), (2, 12, 12)),
        fallback_block_size=4,
    )
    compute_gdn.invert_triangular_matrix_schur(
        jnp.broadcast_to(jnp.eye(6, dtype=jnp.float32), (2, 6, 6)),
        fallback_block_size=4,
    )
    assert seen == [4, 6]

    forwarded: list[int] = []
    orig_schur = compute_gdn.invert_triangular_matrix_schur

    def _spy_schur(t, fallback_block_size=16):
        forwarded.append(fallback_block_size)
        return orig_schur(t, fallback_block_size=fallback_block_size)

    monkeypatch.setattr(compute_gdn, "invert_triangular_matrix_schur", _spy_schur)
    cfg = config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(
            jnp.bfloat16, jnp.bfloat16, jnp.float32, jnp.float32, jnp.bfloat16
        ),
        batch_size=8,
        dim_size=5120,
        kernel_size=4,
        tile_size=8,
        num_kq_heads=8,
        num_v_heads=24,
        kq_head_dim=16,
        v_head_dim=16,
        use_schur_tri_inv=True,
    )
    compute_gdn.chunked_gdn_per_seq(
        jnp.zeros((8, 8, 16), jnp.float32),
        jnp.zeros((8, 8, 16), jnp.float32),
        jnp.zeros((24, 8, 16), jnp.float32),
        jnp.zeros((1, 8, 24), jnp.float32),
        jnp.zeros((1, 8, 24), jnp.float32),
        jnp.zeros((24, 16, 16), jnp.float32),
        cfg,
    )
    assert forwarded == [cfg.triangular_block_size]


def test_chunked_gdn_per_seq_kda_excludes_schur(monkeypatch):
    """KDA configs never dispatch to Schur doubling or tag _schur."""
    cfg_kda = config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(
            jnp.bfloat16, jnp.bfloat16, jnp.float32, jnp.float32, jnp.bfloat16
        ),
        batch_size=8,
        dim_size=5120,
        kernel_size=4,
        tile_size=8,
        num_kq_heads=8,
        num_v_heads=24,
        kq_head_dim=16,
        v_head_dim=16,
        attention_mode=config.AttentionMode.KDA,
        use_schur_tri_inv=True,
    )
    assert not cfg_kda.get_kernel_name().endswith("_schur")

    def _fail_schur(*_args, **_kwargs):
        raise AssertionError("Schur inversion must not run for AttentionMode.KDA")

    seen: list[int] = []
    orig_inv = compute_gdn.invert_triangular_matrix

    def _spy_inv(t, block_size=16):
        seen.append(block_size)
        return orig_inv(t, block_size=block_size)

    monkeypatch.setattr(compute_gdn, "invert_triangular_matrix_schur", _fail_schur)
    monkeypatch.setattr(compute_gdn, "invert_triangular_matrix", _spy_inv)
    compute_gdn.chunked_gdn_per_seq(
        jnp.zeros((8, 8, 16), jnp.float32),
        jnp.zeros((8, 8, 16), jnp.float32),
        jnp.zeros((24, 8, 16), jnp.float32),
        jnp.zeros((1, 8, 24), jnp.float32),
        jnp.zeros((1, 8, 24), jnp.float32),
        jnp.zeros((24, 16, 16), jnp.float32),
        cfg_kda,
    )
    assert seen == [cfg_kda.triangular_block_size]


def test_wrapper_kda_ignores_schur_and_chunk_override(monkeypatch):
    """Wrapper restricts Schur and TPU_GDN_PREFILL_CHUNK_SIZE to GDN only."""

    class _CapturedCfg(Exception):
        def __init__(self, cfg: config.GDNConfig):
            self.cfg = cfg

    monkeypatch.setenv("TPU_ENABLE_GDN_DYNAMIC_TILING", "0")
    monkeypatch.setenv("TPU_GDN_SCHUR_TRI_INV", "1")
    monkeypatch.setenv("TPU_GDN_PREFILL_CHUNK_SIZE", "32")
    monkeypatch.setattr(
        wrapper.pltpu,
        "get_tpu_info",
        lambda: types.SimpleNamespace(num_lanes=128, num_sublanes=8),
    )
    monkeypatch.setattr(
        config.GDNConfig,
        "get_vmem_limit_bytes",
        staticmethod(lambda _window_size=1: 64 * 1024 * 1024),
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        wrapper.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args if args else msg),
    )

    def _capture(*, cfg, **_kwargs):
        raise _CapturedCfg(cfg)

    monkeypatch.setattr(wrapper.metadata, "compute_per_seq_metadata", _capture)

    def _probe(attention_mode: config.AttentionMode) -> config.GDNConfig:
        n_kq, n_v, d_k, d_v, ksz, m = 2, 2, 16, 16, 4, 256
        dim = 2 * n_kq * d_k + n_v * d_v
        gate_dim = n_v * d_k if attention_mode == config.AttentionMode.KDA else n_v
        wrapper.fused_conv1d_gdn.clear_cache()
        with pytest.raises(_CapturedCfg) as exc_info:
            wrapper.fused_conv1d_gdn(
                jnp.zeros((m, dim), jnp.bfloat16),
                jnp.zeros((m, n_v), jnp.bfloat16),
                jnp.zeros((m, gate_dim), jnp.bfloat16),
                (
                    jnp.zeros((2, ksz - 1, dim), jnp.float32),
                    jnp.zeros((2, n_v, d_k, d_v), jnp.float32),
                ),
                jnp.zeros((dim, 1, ksz), jnp.bfloat16),
                None,
                jnp.full((n_v,), -1.0, jnp.float32),
                jnp.zeros((n_v,), jnp.float32),
                jnp.array([0, 128], jnp.int32),
                jnp.array([0], jnp.int32),
                jnp.array([0, 1, 1], jnp.int32),
                jnp.array([128], jnp.int32),
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=ksz,
                attention_mode=attention_mode,
                prefill_only=True,
            )
        return exc_info.value.cfg

    try:
        cfg_gdn = _probe(config.AttentionMode.GDN)
        assert cfg_gdn.use_schur_tri_inv is True
        assert cfg_gdn.chunk_size == 32
        assert not warnings

        cfg_kda = _probe(config.AttentionMode.KDA)
        assert cfg_kda.use_schur_tri_inv is False
        assert cfg_kda.chunk_size != 32
        assert any("AttentionMode.KDA" in w for w in warnings)
    finally:
        wrapper.fused_conv1d_gdn.clear_cache()
