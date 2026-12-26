"""Checks for the DeepSeek V4.1 delayed mHC shared by the v1 and v2 paths.

The oracle is vLLM's ``mhc_pre_delayed_torch``. ``delayed_pre_flat_jax``
takes the XLA path below 64 tokens (or off a multiple of 64) and the Pallas
pass otherwise; the Pallas cases need TPU hardware.
"""

from types import SimpleNamespace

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


@pytest.mark.cpu_test
def test_split_proj_mhc_eligibility_and_state_lifecycle():
    """Split proj+mHC+all_gather activates for large prefill, never decode."""
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import split_proj_mhc

    assert not split_proj_mhc.is_eligible_tokens(128)
    assert not split_proj_mhc.is_eligible_tokens(288)
    assert not split_proj_mhc.is_eligible_tokens(1024)
    assert split_proj_mhc.is_eligible_tokens(1536)
    assert split_proj_mhc._split_halves(2048) == (1024, 1024)
    assert split_proj_mhc.is_eligible_tokens(2048)

    split_proj_mhc.begin_layer()
    try:
        dummy = torch.empty((4, 8))
        ph = split_proj_mhc.maybe_defer_project_out(dummy, 1, 2, 3, 4)
        assert ph is not None
        assert split_proj_mhc.pop_deferred_project_out(ph) == (dummy, 1, 2, 3, 4)
        split_proj_mhc.set_routed(("g0", "g1", "rs0", "rs1"))
        assert split_proj_mhc.pop_routed() == ("g0", "g1", "rs0", "rs1")
        split_proj_mhc.end_layer(check_empty=True)
    finally:
        split_proj_mhc.end_layer(check_empty=False)


@pytest.mark.cpu_test
def test_try_arm_layer_rejects_out_of_envelope_configs(monkeypatch):
    """Unsupported head/hidden shapes or chip versions fall back instead of arming."""
    from vllm_torchtpu.kernels.deepseek_v41 import output_projection as fo
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import split_proj_mhc

    monkeypatch.setattr(fo, "get_tpu_version", lambda: 7)

    def _make_layer(*, heads=64, hidden=5120, hc_mult=4, csa2=True, fused_wo_b=True):
        return SimpleNamespace(
            use_sequence_parallel=False,
            fuse_mhc_all_reduce=False,
            hc_mult=hc_mult,
            hidden_size=hidden,
            attn=SimpleNamespace(
                _csa2=csa2,
                _fused_wo_b=fused_wo_b,
                n_local_heads=heads,
                head_dim=512,
                wo_a=SimpleNamespace(
                    weight=torch.empty((4096, 8192), dtype=torch.float8_e4m3fn),
                    weight_scale=torch.empty((8192,), dtype=torch.float32),
                ),
                wo_b=SimpleNamespace(
                    weight=torch.empty((8192, hidden), dtype=torch.float8_e4m3fn),
                    weight_scale=torch.empty((hidden,), dtype=torch.float32),
                ),
            ),
            ffn=SimpleNamespace(
                experts=SimpleNamespace(
                    routed_experts=SimpleNamespace(quant_method=object())
                )
            ),
        )

    armed, built = [], []
    mesh = object()
    monkeypatch.setattr(
        split_proj_mhc.fused_moe_ep,
        "arm_split_routed_op",
        lambda owner, *, pop_routed: armed.append((owner, pop_routed)) or mesh,
    )
    monkeypatch.setattr(split_proj_mhc, "get_or_build_split_proj_mhc_op", built.append)

    # Outside the envelope: a reason, and the MoE op is left alone.
    for change in ({"heads": 32}, {"hidden": 4096}, {"csa2": False}):
        assert split_proj_mhc.try_arm_layer(_make_layer(**change))
    no_moe = _make_layer()
    no_moe.ffn = SimpleNamespace()
    assert "routed experts" in split_proj_mhc.try_arm_layer(no_moe)
    assert armed == [] and built == []

    layer = _make_layer()
    owner = layer.ffn.experts.routed_experts.quant_method
    assert split_proj_mhc.try_arm_layer(layer) is None
    assert armed == [(owner, split_proj_mhc.pop_routed)] and built == [mesh]

    # The MoE op has no split form, for example under dynamic EPLB.
    mesh = None
    assert "no split form" in split_proj_mhc.try_arm_layer(_make_layer())
    assert len(built) == 1

    monkeypatch.setattr(fo, "get_tpu_version", lambda: 6)
    assert split_proj_mhc.try_arm_layer(_make_layer())
    assert len(armed) == 2


@pytest.mark.cpu_test
def test_model_arms_split_proj_mhc_per_layer_and_logs_the_reason(monkeypatch):
    """A reason from try_arm_layer leaves that layer unsplit and is logged."""
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import model as v2_model
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import split_proj_mhc

    layers = []
    for _ in range(4):
        layer = v2_model.DeepseekV41DecoderLayer.__new__(
            v2_model.DeepseekV41DecoderLayer
        )
        torch.nn.Module.__init__(layer)
        layer._split_proj_mhc = False
        layers.append(layer)
    reasons = {id(layers[1]): None, id(layers[2]): "dynamic EPLB"}
    monkeypatch.setattr(
        split_proj_mhc, "try_arm_layer", lambda layer: reasons[id(layer)]
    )
    logged = []
    monkeypatch.setattr(
        v2_model,
        "logger",
        SimpleNamespace(
            info=lambda *args: logged.append(args),
            info_once=lambda *args: logged.append(args),
        ),
    )
    # Layers outside [start_layer, end_layer) belong to other stages.
    owner = SimpleNamespace(layers=layers, start_layer=1, end_layer=3)
    v2_model.DeepseekV41Model._arm_split_proj_mhc(owner)

    assert [layer._split_proj_mhc for layer in layers] == [False, True, False, False]
    assert owner._split_proj_mhc_armed_checked
    assert [args[1] for args in logged] == ["dynamic EPLB", 1]


@pytest.mark.cpu_test
@pytest.mark.parametrize("rows,split", [(2048, True), (1024, False)])
def test_decoder_layer_defers_the_projection_only_on_split_buckets(
    monkeypatch, rows, split
):
    """The layer arms deferral per bucket and refuses a routed tuple left over."""
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import model as v2_model
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import split_proj_mhc

    layer = v2_model.DeepseekV41DecoderLayer.__new__(v2_model.DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer._split_proj_mhc = True
    x = torch.empty((rows, 1))
    deferred = []

    def base(self, x):
        out = split_proj_mhc.maybe_defer_project_out(x, 1, 2, 3, 4)
        deferred.append(out is not None)
        if out is not None:
            split_proj_mhc.pop_deferred_project_out(out)
        return x

    monkeypatch.setattr(v2_model.DeepseekV41DecoderLayer, "_base_forward", base)
    assert layer.forward(x) is x
    assert deferred == [split]
    if not split:
        return

    def leaves_routed(self, x):
        split_proj_mhc.set_routed(("g0", "g1", "rs0", "rs1"))
        return x

    monkeypatch.setattr(
        v2_model.DeepseekV41DecoderLayer, "_base_forward", leaves_routed
    )
    with pytest.raises(RuntimeError, match="unconsumed state"):
        layer.forward(x)
    assert split_proj_mhc.pop_routed() is None


@pytest.mark.cpu_test
@pytest.mark.parametrize("early_prep", [False, True])
def test_split_proj_mhc_op_and_its_fake_agree(monkeypatch, early_prep):
    """The op passes its scalars to the kernels, and its fake has its shapes."""
    from jax.sharding import Mesh

    from vllm_torchtpu.layers.adapter.fused_moe_ep import EP_AXIS_NAME
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import split_proj_mhc

    rows, mult, dim = 2048, 4, 5120
    captured = {}

    class Op:
        def register_fake(self, fake):
            captured["fake"] = fake

    def fake_jax_op(name, fn, **kwargs):
        captured.update(fn=fn, specs=kwargs)
        return Op()

    def local(out, wa, sa, wb, sb, flat, post, comb, w, sc, b, pre, nw, **kw):
        # Same shapes as the kernels return, without running them on CPU.
        captured["kw"] = kw
        half = pre.shape[0] // 2
        f32, u8 = jnp.float32, jnp.uint8
        return (
            flat,
            post,
            comb,
            jnp.zeros((rows, dim), flat.dtype),
            pre,
            jnp.zeros((half, dim // 128, 128), u8),
            jnp.zeros((half, dim // 128, 128), u8),
            jnp.zeros((half, 1), f32),
            jnp.zeros((half, 1), f32),
        )

    monkeypatch.setattr(split_proj_mhc, "_SPLIT_PROJ_MHC_OP", None)
    monkeypatch.setattr(split_proj_mhc, "jax_op", fake_jax_op)
    monkeypatch.setattr(split_proj_mhc, "_split_proj_mhc_local", local)
    monkeypatch.setattr(
        split_proj_mhc.envs,
        "TPU_DEEPSEEK_V41_MHC_EARLY_PREP",
        early_prep,
        raising=False,
    )
    mesh = Mesh(np.array(jax.devices()[:1]), (EP_AXIS_NAME,))
    op = split_proj_mhc.get_or_build_split_proj_mhc_op(mesh)
    assert split_proj_mhc.get_split_proj_mhc_op() is op

    mix = mult * (mult + 2)
    bf16, f32, fp8 = (
        (jnp.bfloat16, torch.bfloat16),
        (jnp.float32, torch.float32),
        (jnp.float8_e4m3fn, torch.float8_e4m3fn),
    )
    operands = [
        ((rows, 64, 512), bf16),
        ((4096, 8192), fp8),
        ((1, 8192), f32),
        ((8192, dim), fp8),
        ((dim,), f32),
        ((rows, mult * dim), bf16),
        ((rows, mult, 1), f32),
        ((rows, mult, mult), f32),
        ((mix, mult * dim), bf16),
        ((3,), f32),
        ((mix,), f32),
        ((rows, mult), f32),
        ((dim,), bf16),
    ]
    scalars = (1e-20, 1e-6, 2e-6, 2.0, 20, 3e-6)
    specs = [jax.ShapeDtypeStruct(shape, dt[0]) for shape, dt in operands]
    got = jax.eval_shape(lambda *a: captured["fn"](*a, *scalars), *specs)
    metas = [torch.empty(shape, dtype=dt[1], device="meta") for shape, dt in operands]
    fake = captured["fake"](*metas, *scalars)
    assert [(tuple(x.shape), str(x.dtype)) for x in got] == [
        (tuple(x.shape), str(x.dtype).removeprefix("torch.")) for x in fake
    ]
    assert len(captured["specs"]["input_partition_specs"]) == 13 + len(scalars)
    assert captured["kw"] == dict(
        rms_eps=1e-20,
        pre_eps=1e-6,
        sinkhorn_eps=2e-6,
        post_multiplier=2.0,
        repeats=20,
        norm_eps=3e-6,
        early_prep=early_prep,
    )

    # One device hides the gather, so check its factor on a two-rank mesh. The
    # split-routed MoE op relies on it.
    monkeypatch.setattr(split_proj_mhc, "_SPLIT_PROJ_MHC_OP", None)
    split_proj_mhc.get_or_build_split_proj_mhc_op(
        SimpleNamespace(shape={EP_AXIS_NAME: 2})
    )
    g0, g1, rs0, rs1 = captured["fake"](*metas, *scalars)[5:]
    half = rows // 2
    assert tuple(g0.shape) == tuple(g1.shape) == (2 * half, dim // 128, 128)
    assert tuple(rs0.shape) == tuple(rs1.shape) == (half, 1)


@pytest.mark.cpu_test
def test_split_proj_mhc_runs_the_deferred_projection_in_shifted_post_pre(monkeypatch):
    """A deferred projection goes to the split op, and its FP8 parts to the MoE."""
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import split_proj_mhc

    rows, mult, dim = 4, 4, 8

    class TpuResidual(torch.Tensor):
        # The branch is chosen by the device type, and this test runs on CPU.
        @property
        def device(self):
            return torch.device("cpu") if self.ndim != 3 else FakeTpu

    class FakeTpu:
        type = "tpu"

    residual = torch.randn(rows, mult, dim).as_subclass(TpuResidual)
    calls = []

    def split_op(*args):
        calls.append(args)
        return ("flat", "post", "comb", "value", "next_pre", "g0", "g1", "rs0", "rs1")

    class Flat:
        def view_as(self, other):
            assert other is residual
            return "new_residual"

    def split_op_with_flat(*args):
        return (Flat(), *split_op(*args)[1:])

    monkeypatch.setattr(mhc, "_post_pre_flat_op", object())
    monkeypatch.setattr(
        split_proj_mhc, "get_split_proj_mhc_op", lambda: split_op_with_flat
    )
    monkeypatch.setattr(
        mhc,
        "get_shifted_post_pre_rms_op",
        lambda: pytest.fail("the unsplit op ran on a deferred projection"),
    )
    split_proj_mhc.begin_layer()
    try:
        x = split_proj_mhc.maybe_defer_project_out(
            torch.empty((rows, 2, 4)), "wa", "sa", "wb", "sb"
        )
        out = mhc.shifted_post_pre(
            x,
            residual,
            "post_mix",
            "comb_mix",
            "fn",
            "scale",
            "base",
            1e-20,
            1e-6,
            2e-6,
            2.0,
            20,
            pre_mix="pre_mix",
            norm_weight="norm",
            norm_eps=3e-6,
            fuse_rms=True,
        )
        assert out[:5] == ("new_residual", "post", "comb", "value", "next_pre")
        assert split_proj_mhc.pop_routed() == ("g0", "g1", "rs0", "rs1")
        split_proj_mhc.end_layer(check_empty=True)
    finally:
        split_proj_mhc.end_layer(check_empty=False)
    (args,) = calls
    assert args[1:5] == ("wa", "sa", "wb", "sb")
    assert tuple(args[5].shape) == (rows, mult * dim)
    assert args[6:] == (
        *("post_mix", "comb_mix", "fn", "scale", "base", "pre_mix", "norm"),
        *(1e-20, 1e-6, 2e-6, 2.0, 20, 3e-6),
    )


@pytest.mark.multichip
@pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="TPU7x split overlap")
@pytest.mark.parametrize("early_prep", [False, True])
def test_split_proj_mhc_local_matches_unsplit_bitwise_on_tpu7x(early_prep):
    """Two-half split projection + mHC + FP8 gather matches unsplit bitwise on v7."""
    from jax.sharding import Mesh, PartitionSpec

    from vllm_torchtpu.kernels.deepseek_v41.mhc import (
        shifted_post_pre_rms as mhc_mod,
    )
    from vllm_torchtpu.kernels.fused_moe.v2.kernel import rowquant_fp8
    from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
        get_tpu_version,
    )
    from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41 import (
        deepseek_v41_mhc_op,
    )
    from vllm_torchtpu.layers.adapter.fused_moe_ep import EP_AXIS_NAME
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import (
        csa2_adapter,
        split_proj_mhc,
    )

    if get_tpu_version() != 7:
        pytest.skip("Split output-projection + mHC overlap requires TPU v7")

    devs = jax.devices()
    mesh = Mesh(np.array(devs), (EP_AXIS_NAME,))
    ep = len(devs)
    t_loc, mult, dim = 2048, 4, 5120
    ks = jax.random.split(jax.random.PRNGKey(23), 12)
    out_g = (jax.random.normal(ks[0], (ep * t_loc, 64, 512)) * 0.2).astype(jnp.bfloat16)
    wa = (jax.random.normal(ks[1], (4096, 8192)) * 0.1).astype(jnp.float8_e4m3fn)
    sa = jax.random.uniform(ks[2], (8192,), minval=0.005, maxval=0.03)
    wb = (jax.random.normal(ks[3], (8192, dim)) * 0.1).astype(jnp.float8_e4m3fn)
    sb = jax.random.uniform(ks[4], (dim,), minval=0.005, maxval=0.03)
    flat_g = (jax.random.normal(ks[5], (ep * t_loc, mult * dim)) * 0.5).astype(
        jnp.bfloat16
    )
    post_g = jax.nn.sigmoid(jax.random.normal(ks[6], (ep * t_loc, mult, 1))) * 2.0
    comb_g = jax.nn.softmax(jax.random.normal(ks[7], (ep * t_loc, mult, mult)), axis=-1)
    pre_g = jax.nn.sigmoid(jax.random.normal(ks[8], (ep * t_loc, mult))) + 1e-6
    w_mhc = mhc_mod.pack_mix_weight(
        jax.random.normal(ks[9], (mult * (mult + 2), mult * dim)) * 0.01
    )
    sc_mhc = jnp.array([0.1, 0.2, 0.3], jnp.float32)
    b_mhc = jax.random.normal(ks[10], (mult * (mult + 2),)) * 0.1
    nw = (1.0 + 0.1 * jax.random.normal(ks[11], (dim,))).astype(jnp.bfloat16)

    p, r = PartitionSpec(EP_AXIS_NAME), PartitionSpec()
    in_sp = (p, r, r, r, r, p, p, p, r, r, r, p, r)
    kw = dict(
        rms_eps=1e-20,
        pre_eps=1e-6,
        sinkhorn_eps=1e-6,
        post_multiplier=2.0,
        repeats=20,
        norm_eps=1e-6,
    )

    def _run_split(*args):
        return split_proj_mhc._split_proj_mhc_local(*args, early_prep=early_prep, **kw)

    def _run_ref(
        out_l,
        wa_r,
        sa_r,
        wb_r,
        sb_r,
        flat_l,
        post_l,
        comb_l,
        w_r,
        sc_r,
        b_r,
        pre_l,
        nw_r,
    ):
        po = csa2_adapter._project_out(out_l, wa_r, sa_r, wb_r, sb_r)
        out5 = deepseek_v41_mhc_op._post_pre_rms_jax(
            po,
            flat_l,
            post_l,
            comb_l,
            w_r,
            sc_r,
            b_r,
            pre_l,
            nw_r,
            kw["rms_eps"],
            kw["pre_eps"],
            kw["sinkhorn_eps"],
            kw["post_multiplier"],
            kw["repeats"],
            kw["norm_eps"],
        )
        q, rs = rowquant_fp8(out5[3])
        s0 = t_loc // 2
        g0 = jax.lax.all_gather(
            q[:s0].reshape(s0, dim // 128, 128), EP_AXIS_NAME, axis=0, tiled=True
        )
        g1 = jax.lax.all_gather(
            q[s0:].reshape(s0, dim // 128, 128), EP_AXIS_NAME, axis=0, tiled=True
        )
        return (
            *out5,
            jax.lax.bitcast_convert_type(g0, jnp.uint8),
            jax.lax.bitcast_convert_type(g1, jnp.uint8),
            rs[:s0],
            rs[s0:],
        )

    args = (
        out_g,
        wa,
        sa,
        wb,
        sb,
        flat_g,
        post_g,
        comb_g,
        w_mhc,
        sc_mhc,
        b_mhc,
        pre_g,
        nw,
    )
    got = jax.jit(
        jax.shard_map(
            _run_split, mesh=mesh, in_specs=in_sp, out_specs=(p,) * 9, check_vma=False
        )
    )(*args)
    ref = jax.jit(
        jax.shard_map(
            _run_ref, mesh=mesh, in_specs=in_sp, out_specs=(p,) * 9, check_vma=False
        )
    )(*args)
    for g, rf in zip(got, ref, strict=True):
        np.testing.assert_array_equal(
            np.ascontiguousarray(g).view(np.uint8),
            np.ascontiguousarray(rf).view(np.uint8),
        )
