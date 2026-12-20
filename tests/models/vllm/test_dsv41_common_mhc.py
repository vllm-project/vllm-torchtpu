"""Checks for the DeepSeek V4.1 delayed mHC shared by the v1 and v2 paths.

The oracle is vLLM's ``mhc_pre_delayed_torch``. ``delayed_pre_flat_jax``
takes the XLA path below 64 tokens (or off a multiple of 64) and the Pallas
pass otherwise; the Pallas cases need TPU hardware.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_delayed_torch

from vllm_torchtpu.models.vllm.deepseek_v41.common import mhc

MULT = 4
MIXES = MULT * (MULT + 2)
CONSTANTS = (1e-6, 1e-6, 1e-6, 2.0, 20)  # rms, pre, sinkhorn eps; post mult; repeats
GATE_RTOL, GATE_ATOL = 5e-3, 1e-5
BF16_RTOL, BF16_ATOL = 2e-2, 2e-2


def _inputs(tokens, dim, seed=0):
    rng = np.random.default_rng(seed)
    residual = torch.from_numpy(rng.standard_normal((tokens, MULT, dim))).bfloat16()
    fn = torch.from_numpy(0.02 * rng.standard_normal((MIXES, MULT * dim))).float()
    scale = torch.from_numpy(1.0 + 0.1 * rng.standard_normal(3)).float()
    base = torch.from_numpy(0.5 * rng.standard_normal(MIXES)).float()
    previous_pre = torch.from_numpy(rng.uniform(0.0, 1.0, (tokens, MULT))).float()
    return residual, fn, scale, base, previous_pre


def _post_inputs(tokens, dim, seed=1):
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(rng.standard_normal((tokens, dim))).bfloat16()
    post_mix = torch.from_numpy(rng.uniform(0.0, 2.0, (tokens, MULT, 1))).float()
    comb_mix = torch.from_numpy(rng.uniform(0.0, 1.0, (tokens, MULT, MULT))).float()
    comb_mix = comb_mix / comb_mix.sum(dim=-1, keepdim=True)
    return x, post_mix, comb_mix


def _jax(t: torch.Tensor) -> jax.Array:
    if t.dtype == torch.bfloat16:
        return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)
    return jnp.asarray(t.numpy())


def _np(a) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        return a.float().numpy()
    return np.asarray(jnp.asarray(a).astype(jnp.float32))


def _bits(a: jax.Array) -> np.ndarray:
    return np.asarray(a).view(np.uint16 if a.dtype == jnp.bfloat16 else np.uint32)


def _check(tokens, dim, packed):
    residual, fn, scale, base, previous_pre = _inputs(tokens, dim)
    weight = mhc.pack_mix_weight(fn) if packed else fn
    got = mhc.delayed_pre_flat_jax(
        _jax(residual.flatten(1)),
        _jax(weight),
        _jax(scale),
        _jax(base),
        _jax(previous_pre),
        *CONSTANTS,
    )
    want = mhc_pre_delayed_torch(
        residual, fn, scale, base, *CONSTANTS, pre_mix=previous_pre
    )
    post, comb, value, new_pre = got
    assert post.shape == tuple(want[0].shape)
    assert value.dtype == jnp.bfloat16
    for g, w in ((post, want[0]), (comb, want[1]), (new_pre, want[3])):
        np.testing.assert_allclose(_np(g), _np(w), rtol=GATE_RTOL, atol=GATE_ATOL)
    np.testing.assert_allclose(_np(value), _np(want[2]), rtol=BF16_RTOL, atol=BF16_ATOL)


def _check_post_pre(tokens, dim, packed):
    residual, fn, scale, base, previous_pre = _inputs(tokens, dim)
    x, post_mix, comb_mix = _post_inputs(tokens, dim)
    weight = mhc.pack_mix_weight(fn) if packed else fn
    got = mhc.delayed_post_pre_flat_jax(
        _jax(x),
        _jax(residual.flatten(1)),
        _jax(post_mix),
        _jax(comb_mix),
        _jax(weight),
        _jax(scale),
        _jax(base),
        _jax(previous_pre),
        *CONSTANTS,
    )
    # 1. Exact bitwise parity against two-step (_post_jax -> delayed_pre_flat_jax)
    step_flat = mhc._post_jax(
        _jax(x), _jax(residual.flatten(1)), _jax(post_mix), _jax(comb_mix)
    )
    step_pre = mhc.delayed_pre_flat_jax(
        step_flat,
        _jax(weight),
        _jax(scale),
        _jax(base),
        _jax(previous_pre),
        *CONSTANTS,
    )
    flat_new, post, comb, value, new_pre = got
    np.testing.assert_array_equal(_np(flat_new), _np(step_flat))
    for g, s in zip((post, comb, value, new_pre), step_pre):
        np.testing.assert_array_equal(_np(g), _np(s))

    # 2. Close agreement with vLLM PyTorch reference
    want_res = mhc_post_torch(x, residual, post_mix, comb_mix)
    want = mhc_pre_delayed_torch(
        want_res, fn, scale, base, *CONSTANTS, pre_mix=previous_pre
    )
    np.testing.assert_allclose(
        _np(flat_new.reshape(tokens, MULT, dim)),
        _np(want_res),
        rtol=BF16_RTOL,
        atol=BF16_ATOL,
    )
    for g, w in ((post, want[0]), (comb, want[1]), (new_pre, want[3])):
        np.testing.assert_allclose(_np(g), _np(w), rtol=GATE_RTOL, atol=GATE_ATOL)
    np.testing.assert_allclose(_np(value), _np(want[2]), rtol=BF16_RTOL, atol=BF16_ATOL)


@pytest.mark.cpu_test
def test_packed_weight_is_exact_split():
    _, fn, *_ = _inputs(1, 256)
    packed = mhc.pack_mix_weight(fn).float()  # [K, 128]: hi | mid | lo | 0
    parts = packed[:, : 3 * MIXES].T.reshape(3, MIXES, -1)
    torch.testing.assert_close(parts.sum(0), fn, rtol=0, atol=0)
    assert torch.count_nonzero(packed[:, 3 * MIXES :]) == 0


@pytest.mark.cpu_test
def test_torch_and_jax_packing_agree():
    _, fn, *_ = _inputs(1, 256)
    want = mhc._pack_mix_weight(_jax(fn))
    np.testing.assert_array_equal(_np(mhc.pack_mix_weight(fn)), _np(want))


@pytest.mark.cpu_test
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "tokens", [1, 8, 16, 24, 32, 48, 63, 100, 144, 192, 288, 384, 512]
)
def test_xla_path_matches_torch_reference(tokens, packed):
    """Token counts the Pallas pass does not take."""
    _check(tokens, 256, packed)
    _check_post_pre(tokens, 256, packed)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "tokens,dim",
    [
        (64, 256),
        (96, 256),
        (256, 256),
        (1024, 256),
        (128, 5120),
        (288, 5120),  # balanced decode path (decode_preparation MHC_TOKENS)
    ],
)
def test_pallas_path_matches_torch_reference(tokens, dim, packed):
    if jax.default_backend() != "tpu":
        pytest.skip("Pallas TPU kernel needs TPU hardware")
    _check(tokens, dim, packed)
    _check_post_pre(tokens, dim, packed)


@pytest.mark.parametrize("packed", [False, True])
def test_balanced_pre_matches_native_path(monkeypatch, packed):
    """T288 balanced Pallas pre vs the XLA path taken under fusion ``off``.

    The balanced collapse sums ``(t0 + t2) + (t1 + t3)`` and the gates come
    from ``_pre_gates``, so agreement is within tolerance, not bitwise.
    """
    if jax.default_backend() != "tpu":
        pytest.skip("Pallas TPU kernel needs TPU hardware")
    from vllm_torchtpu.kernels.experimental import decode_preparation as prep

    tokens, dim = 288, 5120
    residual, fn, scale, base, previous_pre = _inputs(tokens, dim, seed=3)
    weight = mhc.pack_mix_weight(fn) if packed else fn
    args = (
        _jax(residual.flatten(1)),
        _jax(weight),
        _jax(scale),
        _jax(base),
        _jax(previous_pre),
        *CONSTANTS,
    )
    monkeypatch.setattr(prep, "_mode_used", False)
    monkeypatch.setattr(prep, "_mode", prep.FusionMode.AUTO)
    assert mhc._admit_balanced_pre(tokens, MULT, dim, jnp.bfloat16)
    fused = mhc.delayed_pre_flat_jax(*args)
    monkeypatch.setattr(prep, "_mode", prep.FusionMode.OFF)
    assert not mhc._admit_balanced_pre(tokens, MULT, dim, jnp.bfloat16)
    native = mhc.delayed_pre_flat_jax(*args)
    post, comb, value, new_pre = fused
    for g, w in ((post, native[0]), (comb, native[1]), (new_pre, native[3])):
        np.testing.assert_allclose(_np(g), _np(w), rtol=GATE_RTOL, atol=GATE_ATOL)
    np.testing.assert_allclose(
        _np(value), _np(native[2]), rtol=BF16_RTOL, atol=BF16_ATOL
    )


@pytest.mark.parametrize("tokens", [512, 1024])
def test_flat_pre_sums_tile_keeps_bits(tokens):
    """The prefill pre pass gives the same bits in 128-token tiles as in 64:
    the tile only sets how often the mix weight is pushed through the MXU."""
    if jax.default_backend() != "tpu":
        pytest.skip("Pallas TPU kernel needs TPU hardware")
    residual, fn, _, _, previous_pre = _inputs(tokens, 5120, seed=5)
    args = (
        _jax(residual.flatten(1)),
        _jax(mhc.pack_mix_weight(fn)),
        _jax(previous_pre),
        MIXES,
    )
    narrow = mhc._flat_pre_sums(*args, 64)
    wide = mhc._flat_pre_sums(*args, 128)
    for n, w in zip(narrow, wide, strict=True):
        np.testing.assert_array_equal(_bits(n), _bits(w))


@pytest.mark.cpu_test
@pytest.mark.parametrize("mult", [2, 4])
def test_collapse_flat_matches_view_sum(mult):
    """Slice collapse equals the ``[T, M, D]`` view sum.

    Bitwise on TPU, where ``(s0 + s2) + (s1 + s3)`` is XLA's reduce order for
    the view; CPU XLA may sum in another order, so it only checks closeness.
    """
    rng = np.random.default_rng(2)
    tokens, dim = 16, 256
    flat = jnp.asarray(rng.standard_normal((tokens, mult * dim)) * 4, jnp.bfloat16)
    pre = jnp.asarray(rng.uniform(0.01, 1.5, (tokens, mult)), jnp.float32)

    def view_sum(f, p):
        view = f.reshape(tokens, mult, dim).astype(jnp.float32)
        return (p[..., None] * view).sum(1)

    want = jax.jit(view_sum)(flat, pre)
    got = jax.jit(mhc._collapse_flat)(flat, pre)
    if jax.default_backend() == "tpu":
        np.testing.assert_array_equal(_np(got), _np(want))
    else:
        np.testing.assert_allclose(_np(got), _np(want), rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("tokens", [17, 240, 288, 2048])
def test_aux_mean_preserves_tpu_reduction_order(tokens):
    if jax.default_backend() != "tpu":
        pytest.skip("The reference reduction tree is specific to TPU")
    generator = torch.Generator().manual_seed(2702)
    shape = (tokens, MULT, 5120)
    residual = (
        torch.randn(shape, generator=generator)
        * torch.pow(2.0, torch.randint(-30, 30, shape, generator=generator))
    ).bfloat16()
    # Sequential or adjacent-pair accumulation loses these cancellation cases.
    patterns = torch.tensor(
        [[1e10, 1, -1e10, 1], [1e10, -1e10, 1, 1], [1, 1, 1e10, -1e10]]
    ).bfloat16()
    residual[0, :, : len(patterns)] = patterns.T
    flat = residual.flatten(1).to("tpu")

    def baseline(value):
        return value.view(tokens, MULT, 5120).mean(1)

    def candidate(value):
        return mhc._residual_mean(value.view(tokens, MULT, 5120))

    original = torch.compile(baseline, backend="tpu", fullgraph=True, dynamic=False)
    optimized = torch.compile(candidate, backend="tpu", fullgraph=True, dynamic=False)
    torch.testing.assert_close(
        optimized(flat).cpu(), original(flat).cpu(), rtol=0, atol=0
    )
    torch._dynamo.reset()


@pytest.mark.parametrize("tokens", [16, 32, 40, 1100])
def test_kernel_gates_match_xla_gates(tokens):
    """TPU `_pre_gates` takes the gate kernel; its Sinkhorn sums associate as
    Mosaic lowers them, so it agrees with the XLA loop within tolerance."""
    if jax.default_backend() != "tpu":
        pytest.skip("Pallas TPU kernel needs TPU hardware")
    rng = np.random.default_rng(tokens)
    mixes = jnp.asarray(20.0 * rng.standard_normal((tokens, MIXES)), jnp.float32)
    sqrsum = jnp.asarray(4 * 5120 * rng.uniform(0.5, 2.0, (tokens, 1)), jnp.float32)
    scale = jnp.asarray(1.0 + 0.1 * rng.standard_normal(3), jnp.float32)
    base = jnp.asarray(0.5 * rng.standard_normal(MIXES), jnp.float32)
    args = (mixes, sqrsum, scale, base)
    kw = dict(
        hidden_size=5120,
        rms_eps=CONSTANTS[0],
        hc_pre_eps=CONSTANTS[1],
        hc_sinkhorn_eps=CONSTANTS[2],
        hc_post_mult_value=CONSTANTS[3],
        sinkhorn_repeat=CONSTANTS[4],
    )
    got = jax.jit(
        lambda m, q, s, b: mhc._kernel_gates(m, q, hc_scale=s, hc_base=b, **kw)
    )(*args)
    want = jax.jit(
        lambda m, q, s, b: mhc._xla_gates(
            m, q, hc_scale=s, hc_base=b, hc_mult=MULT, **kw
        )
    )(*args)
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape
        np.testing.assert_allclose(_np(g), _np(w), rtol=1e-5, atol=1e-6)
