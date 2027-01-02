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
"""The batched RPA options of an attention layer: the tuned tiles (with the
tuned decode lanes, which `wrapper.calculate_block_sizes` resolves) and the
skip of an empty MIXED call. A layer reads both from --additional-config, and
the batched RPA and DCP entries hand them to the kernel."""

import functools
import sys
import types
from types import SimpleNamespace

import jax.numpy as jnp
import pytest
from model_features_test_utils import turn_on
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu import additional_config_flags, model_features
from vllm_torchtpu.kernels.experimental.batched_rpa import configs
from vllm_torchtpu.layers.adapter import attention, cp_attention, native_fp8_scope
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)

TUNED = additional_config_flags.BATCHED_RPA_TUNED_TILES_KEY
SKIP = additional_config_flags.BATCHED_RPA_SKIP_EMPTY_MIXED_KEY


def _layer_under(
    additional_config,
    *,
    layout="LBHNC",
    kv_cache_dtype="fp8",
    head_size=256,
    cls=attention.PallasBatchedRPAAttentionBackendImpl,
    dcp=1,
    pcp=1,
):
    """A layer (batched RPA unless ``cls``) built under a config with this
    --additional-config, KV cache layout and dtype, and DCP and PCP sizes;
    by default an fp8 HND (SEQ_ALONG_LANE) cache, the one the tuned tiles
    take."""
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"), additional_config=additional_config
    )
    config.cache_config.kv_cache_layout = layout
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    config.parallel_config.decode_context_parallel_size = dcp
    config.parallel_config.prefill_context_parallel_size = pcp
    with set_current_vllm_config(config):
        return cls(
            num_heads=16,
            head_size=head_size,
            scale=1.0,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=kv_cache_dtype,
        )


@pytest.mark.parametrize(
    "additional_config, tuned_tiles, skip_empty_mixed",
    [
        ({}, False, False),
        ({TUNED: True}, True, False),
        ({SKIP: True}, False, True),
        ({TUNED: True, SKIP: True}, True, True),
        ({TUNED: False, SKIP: False}, False, False),
    ],
)
def test_a_layer_reads_its_batched_rpa_options_from_additional_config(
    additional_config, tuned_tiles, skip_empty_mixed
):
    """The layer reads its options from the served config when it is built,
    where a model's config hook may set the tuned tiles with setdefault and
    only an explicit value sets the skip."""
    impl = _layer_under(additional_config)
    assert (impl.tuned_tiles, impl.skip_empty_mixed) == (tuned_tiles, skip_empty_mixed)


@pytest.mark.parametrize("key", [TUNED, SKIP])
def test_a_layer_refuses_a_batched_rpa_option_that_is_not_a_bool(key):
    with pytest.raises(ValueError, match=key):
        _layer_under({key: "true"})


@pytest.mark.parametrize(
    "layout, kv_cache_dtype, cls, dcp",
    [
        # A batched RPA layer (--attention-backend CUSTOM): an NHD cache, a
        # bf16 one, and both.
        ("LBNHC", "fp8", attention.PallasBatchedRPAAttentionBackendImpl, 1),
        ("LBHNC", "bfloat16", attention.PallasBatchedRPAAttentionBackendImpl, 1),
        ("LBNHC", "auto", attention.PallasBatchedRPAAttentionBackendImpl, 1),
        # A layer of the default backend runs the two DCP passes on the
        # batched RPA kernel when DCP is on.
        ("LBNHC", "fp8", attention.PallasAttentionBackendImpl, 2),
    ],
    ids=["batched-nhd-fp8", "batched-hnd-bf16", "batched-nhd-auto", "dcp-nhd-fp8"],
)
def test_a_layer_refuses_the_tuned_tiles_on_a_cache_they_do_not_take(
    layout, kv_cache_dtype, cls, dcp
):
    """The tuned tiles take only an fp8 HND (SEQ_ALONG_LANE) cache
    (calculate_block_sizes). A layer whose batched RPA or DCP kernels would
    run them on another cache refuses the key, set by a model's config hook
    or a user, when it is built, before the weights load. The skip takes any
    cache."""
    with pytest.raises(ValueError, match=f"{TUNED}=true needs an fp8 KV cache"):
        _layer_under(
            {TUNED: True},
            layout=layout,
            kv_cache_dtype=kv_cache_dtype,
            cls=cls,
            dcp=dcp,
        )
    impl = _layer_under(
        {SKIP: True}, layout=layout, kv_cache_dtype=kv_cache_dtype, cls=cls, dcp=dcp
    )
    assert (impl.tuned_tiles, impl.skip_empty_mixed) == (False, True)


@pytest.mark.parametrize(
    "cls, head_size, dcp, pcp",
    [
        # The default backend's kernel takes no tile options.
        (attention.PallasAttentionBackendImpl, 256, 1, 1),
        # Head size 64 runs the hd64 kernel.
        (attention.PallasBatchedRPAAttentionBackendImpl, 64, 1, 1),
        # Prefill context parallelism runs the streaming kernel, also with DCP.
        (attention.PallasBatchedRPAAttentionBackendImpl, 256, 1, 2),
        (attention.PallasAttentionBackendImpl, 256, 2, 2),
    ],
    ids=["default-backend", "head-size-64", "pcp", "pcp-and-dcp"],
)
def test_a_layer_that_runs_neither_kernel_ignores_the_tuned_tiles(
    cls, head_size, dcp, pcp
):
    """Layers whose kernels take no tile options keep the key on any cache:
    it changes nothing they run."""
    impl = _layer_under(
        {TUNED: True},
        layout="LBNHC",
        kv_cache_dtype="bfloat16",
        head_size=head_size,
        cls=cls,
        dcp=dcp,
        pcp=pcp,
    )
    assert impl.tuned_tiles


class _ReadThrough:
    """Reads every attribute through to ``real``, except ``hidden`` (gone,
    as if upstream had renamed it) and the ``replaced`` ones."""

    def __init__(self, real, hidden=None, **replaced):
        self._real, self._hidden, self._replaced = real, hidden, replaced

    def __getattr__(self, name):
        if name == self._hidden:
            raise AttributeError(f"no attribute {name!r}")
        if name in self._replaced:
            return self._replaced[name]
        return getattr(self._real, name)


@pytest.mark.parametrize(
    "hidden, cls, kv_cache_dtype, dcp, pcp, refused",
    [
        # A default-backend layer under DCP refuses the key on an NHD cache;
        # a size of 1 would skip the refusal.
        (
            "decode_context_parallel_size",
            attention.PallasAttentionBackendImpl,
            "fp8",
            2,
            1,
            True,
        ),
        # A batched RPA layer under PCP ignores the key on a bf16 NHD cache;
        # a size of 1 would refuse it.
        (
            "prefill_context_parallel_size",
            attention.PallasBatchedRPAAttentionBackendImpl,
            "bfloat16",
            1,
            2,
            False,
        ),
    ],
    ids=["dcp", "pcp"],
)
def test_the_tuned_tiles_check_reads_the_context_parallel_sizes(
    monkeypatch, hidden, cls, kv_cache_dtype, dcp, pcp, refused
):
    """The check reads both context-parallel sizes from the parallel config
    directly, as get_tpu_min_page_size does. If upstream renamed one, the
    layer fails when it is built, naming the attribute, instead of deciding
    with a size of 1."""
    real = attention.get_current_vllm_config

    def build(missing):
        monkeypatch.setattr(
            attention,
            "get_current_vllm_config",
            lambda: _ReadThrough(
                real(), parallel_config=_ReadThrough(real().parallel_config, missing)
            ),
        )
        return _layer_under(
            {TUNED: True},
            layout="LBNHC",
            kv_cache_dtype=kv_cache_dtype,
            cls=cls,
            dcp=dcp,
            pcp=pcp,
        )

    # With every attribute read through, the layer decides as on the real
    # config.
    if refused:
        with pytest.raises(ValueError, match=f"{TUNED}=true needs an fp8 KV cache"):
            build(None)
    else:
        assert build(None).tuned_tiles
    with pytest.raises(AttributeError, match=hidden):
        build(hidden)


def _entry_rpa_func(
    monkeypatch,
    *,
    decode_query_size,
    tuned_tiles=False,
    skip_empty_mixed=False,
    **entry,
):
    seen = {}

    def impl(*args, rpa_func, **kwargs):
        seen["rpa_func"] = rpa_func

    monkeypatch.setattr(attention, "_pallas_rpa_kernel_impl", impl)
    attention._pallas_rpa_kernel_batched(
        None,
        SimpleNamespace(shape=(64, 16, 256)),
        *([None] * 10),
        mesh=None,
        sliding_window=None,
        skip_kv_update=False,
        kv_layout=None,
        decode_query_size=decode_query_size,
        tuned_tiles=tuned_tiles,
        skip_empty_mixed=skip_empty_mixed,
        **entry,
    )
    return seen["rpa_func"]


def test_no_options_keep_the_kernel_default(monkeypatch):
    rpa_func = _entry_rpa_func(monkeypatch, decode_query_size=1)
    assert rpa_func is attention.ragged_paged_attention_batched
    rpa_func = _entry_rpa_func(monkeypatch, decode_query_size=4)
    assert isinstance(rpa_func, functools.partial)
    assert rpa_func.func is attention.ragged_paged_attention_batched
    assert rpa_func.keywords == {"decode_query_size": 4}


def test_tuned_tiles_reach_the_kernel(monkeypatch):
    """The entry hands the kernel the tuned tiles at the default lanes; the
    kernel's calculate_block_sizes resolves the tuned decode lanes."""
    rpa_func = _entry_rpa_func(monkeypatch, decode_query_size=4, tuned_tiles=True)
    assert rpa_func.keywords == {
        "tile_options": configs.TileOptions(tuned_tiles=True),
        "decode_query_size": 4,
    }


def test_skip_empty_mixed_reaches_the_kernel_on_its_own(monkeypatch):
    rpa_func = _entry_rpa_func(monkeypatch, decode_query_size=4, skip_empty_mixed=True)
    assert rpa_func.keywords == {"decode_query_size": 4, "skip_empty_mixed": True}


def test_a_model_kernel_module_refuses_the_options_it_would_drop(monkeypatch):
    """A model directory's batched RPA kernel module (shared feature
    batched_rpa_kernel_module) builds the kernel call from the decode query
    size and its own flags only, so the entry refuses these options with it
    instead of dropping them."""
    module = types.ModuleType("_batched_rpa_kernel_module_stub")
    built = []

    def build_rpa_func(decode_query_size, **kwargs):
        built.append((decode_query_size, kwargs))
        return "stub kernel call"

    module.build_rpa_func = build_rpa_func
    monkeypatch.setitem(sys.modules, module.__name__, module)
    run = functools.partial(
        _entry_rpa_func,
        monkeypatch,
        decode_query_size=4,
        rpa_kernel_module=module.__name__,
    )
    for option, argument in (
        ("tuned_tiles", "tile_options"),
        ("skip_empty_mixed", "skip_empty_mixed"),
    ):
        with pytest.raises(NotImplementedError, match=argument):
            run(**{option: True})
    # A target layer's reduced-precision modes, which the call would drop too.
    pv_static = configs.NativeFp8(pv=configs.Fp8Operand.STATIC)
    for modes, argument in (
        (native_fp8_scope.AttentionModes(native_fp8=pv_static), "native_fp8"),
        (
            native_fp8_scope.AttentionModes(native_fp8_prefill=pv_static),
            "native_fp8_prefill",
        ),
        (native_fp8_scope.AttentionModes(decode_exp2=True), "decode_exp2"),
    ):
        with pytest.raises(NotImplementedError, match=argument):
            run(attention_modes=modes)
    assert built == []
    assert run() == "stub kernel call"
    assert built == [(4, {"kv_run_pages": None})]


def _stub_kernel_module(monkeypatch):
    """Turn on a model directory's batched RPA kernel module (a stub) for
    the layers built after this; returns the kernel calls it builds."""
    module = types.ModuleType("_batched_rpa_kernel_module_stub")
    built = []

    def build_rpa_func(decode_query_size, **kwargs):
        built.append((decode_query_size, kwargs))
        return "stub kernel call"

    module.kernel_options = lambda vllm_config: ()
    module.build_rpa_func = build_rpa_func
    monkeypatch.setitem(sys.modules, module.__name__, module)
    turn_on(monkeypatch, batched_rpa_kernel_module=module.__name__)
    return built


@pytest.mark.parametrize(
    "additional_config",
    [{TUNED: True}, {SKIP: True}, {TUNED: True, SKIP: True}],
    ids=["tuned", "skip", "both"],
)
def test_a_layer_on_a_model_kernel_module_refuses_the_options_when_built(
    monkeypatch, additional_config
):
    """A layer that runs the batched kernel from a model directory's module
    refuses the options that module would drop when it is built, before the
    weights load, naming each key that is on."""
    _stub_kernel_module(monkeypatch)
    stub = "_batched_rpa_kernel_module_stub"
    with pytest.raises(NotImplementedError, match=stub) as e:
        _layer_under(additional_config)
    for key in (TUNED, SKIP):
        assert (f"{key}=true" in str(e.value)) == (key in additional_config)
    # Without the options, the layer builds with the module.
    impl = _layer_under({})
    assert impl._batched_rpa_module == stub


@pytest.mark.parametrize(
    "cls, head_size, dcp, pcp",
    [
        (attention.PallasAttentionBackendImpl, 256, 1, 1),
        (attention.PallasBatchedRPAAttentionBackendImpl, 64, 1, 1),
        (attention.PallasBatchedRPAAttentionBackendImpl, 256, 1, 2),
        (attention.PallasBatchedRPAAttentionBackendImpl, 256, 2, 1),
    ],
    ids=["default-backend", "head-size-64", "pcp", "dcp"],
)
def test_a_layer_on_a_model_kernel_module_that_runs_no_batched_kernel_keeps_them(
    monkeypatch, cls, head_size, dcp, pcp
):
    """A layer that does not run the batched kernel (another entry, the hd64
    kernel, the PCP streaming kernel or the DCP kernels) keeps the options
    with a model directory's module, as with the shared package."""
    _stub_kernel_module(monkeypatch)
    impl = _layer_under(
        {TUNED: True, SKIP: True}, head_size=head_size, cls=cls, dcp=dcp, pcp=pcp
    )
    assert (impl.tuned_tiles, impl.skip_empty_mixed) == (True, True)


def _bound_entry_keywords(monkeypatch, impl):
    """The keyword arguments `_build_rpa_kernel` binds into the layer's
    kernel entry."""
    captured = []

    class FakeOp:
        def register_fake(self, _fake_impl):
            pass

    def fake_jax_op(_name, wrapped_fn, **_kwargs):
        captured.append(wrapped_fn)
        return FakeOp()

    monkeypatch.setattr(attention.PallasAttentionBackendImpl, "_kernel_registry", {})
    monkeypatch.setattr(
        attention.PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(lambda _mesh, _pcp: (object(), object(), None)),
    )
    monkeypatch.setattr(attention.pallas, "jax_op", fake_jax_op)
    mesh = SimpleNamespace(shape={"attn_dp": 1, "expert": 1, "model": 1})
    with set_vllm_model_wrapper_context(mesh=mesh, vllm_config=None):
        impl._build_rpa_kernel(None, None, None)
    return captured[-1].keywords


def test_a_head_size_64_layer_binds_neither_option(monkeypatch):
    """A head-size-64 layer runs the hd64 kernel, which takes neither
    option, so its batched entry gets neither, and the entry's backstop
    refusal for a model directory's module does not fire for it. A layer
    of another head size gets both."""
    _stub_kernel_module(monkeypatch)
    options = {TUNED: True, SKIP: True}
    hd64 = _layer_under(
        options, layout="LBNHC", kv_cache_dtype="bfloat16", head_size=64
    )
    keywords = _bound_entry_keywords(monkeypatch, hd64)
    assert "tuned_tiles" not in keywords and "skip_empty_mixed" not in keywords
    assert keywords["rpa_kernel_module"] == "_batched_rpa_kernel_module_stub"
    model_features.reset()
    impl = _layer_under(options)
    keywords = _bound_entry_keywords(monkeypatch, impl)
    assert (keywords["tuned_tiles"], keywords["skip_empty_mixed"]) == (True, True)


@pytest.mark.parametrize(
    "additional_config, layout, kv_cache_dtype",
    [
        ({SKIP: True}, "LBNHC", "bfloat16"),
        ({TUNED: True}, "LBHNC", "fp8"),
        ({TUNED: True, SKIP: True}, "LBHNC", "fp8"),
    ],
    ids=["skip-nhd-bf16", "tuned-hnd-fp8", "both-hnd-fp8"],
)
@pytest.mark.parametrize("hd64_first", [True, False], ids=["hd64-first", "hd64-last"])
def test_layers_of_both_head_sizes_get_their_own_options_from_one_registry(
    monkeypatch, additional_config, layout, kv_cache_dtype, hd64_first
):
    """Layers of every head size share the kernel registry. A head-size-64
    layer binds neither option and a layer of another head size binds the
    ones it requests, so with an otherwise equal key they get two ops,
    whichever is built first; two layers of one head size still share one
    op. Each option is also requested on its own, so that the other one
    cannot tell the two keys apart: a key that held either option as the
    layer requested it would give both layers one op."""
    captured = []

    class FakeOp:
        def register_fake(self, _fake_impl):
            pass

    def fake_jax_op(_name, wrapped_fn, **_kwargs):
        captured.append(wrapped_fn.keywords)
        return FakeOp()

    # One kernel mesh for every layer, as in one worker.
    selection = (object(), object(), None)
    monkeypatch.setattr(attention.PallasAttentionBackendImpl, "_kernel_registry", {})
    monkeypatch.setattr(
        attention.PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(lambda _mesh, _pcp: selection),
    )
    monkeypatch.setattr(attention.pallas, "jax_op", fake_jax_op)
    layers = {
        head_size: _layer_under(
            additional_config,
            layout=layout,
            kv_cache_dtype=kv_cache_dtype,
            head_size=head_size,
        )
        for head_size in ((64, 256) if hd64_first else (256, 64))
    }
    mesh = SimpleNamespace(shape={"attn_dp": 1, "expert": 1, "model": 1})
    with set_vllm_model_wrapper_context(mesh=mesh, vllm_config=None):
        ops = {
            head_size: impl._build_rpa_kernel(None, None, None)
            for head_size, impl in layers.items()
        }
        twin = _layer_under(
            additional_config, layout=layout, kv_cache_dtype=kv_cache_dtype
        )._build_rpa_kernel(None, None, None)
    assert ops[64] is not ops[256]
    assert twin is ops[256]
    assert len(captured) == 2
    bound = dict(zip(layers, captured, strict=True))
    assert "tuned_tiles" not in bound[64] and "skip_empty_mixed" not in bound[64]
    assert bound[256]["tuned_tiles"] is (TUNED in additional_config)
    assert bound[256]["skip_empty_mixed"] is (SKIP in additional_config)


def test_dcp_kernels_take_the_tuned_tiles(monkeypatch):
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", lambda name, fn: fn)
    kw = dict(
        sliding_window=None,
        sm_scale=1.0,
        logits_soft_cap=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        cp_group_size=4,
        cp_rank=0,
        decode_query_size=4,
    )
    default = cp_attention.build_dcp_kernels(**kw)
    tuned = cp_attention.build_dcp_kernels(tuned_tiles=True, **kw)
    for off, on in zip(default, tuned, strict=True):
        assert off is not on
        assert off.keywords["tuned_tiles"] is False
        assert on.keywords["tuned_tiles"] is True

    seen = []

    def fake_wrapper(**kwargs):
        seen.append(kwargs)
        return None, None, None

    monkeypatch.setattr(
        cp_attention._batched_rpa_wrapper, "ragged_paged_attention", fake_wrapper
    )
    for kernel in tuned:
        kernel(*([None] * 11))
    # Both passes, the cache pass and the new-token pass, hand the tuned tiles
    # (at the default 8 lanes, and not the skip) to the wrapper.
    scope = cp_attention._batched_rpa_configs.AttentionScope
    tuned_options = configs.TileOptions(tuned_tiles=True)
    assert [
        (c["attention_scope"], c["tile_options"], c["skip_empty_mixed"]) for c in seen
    ] == [
        (scope.CACHE_ONLY, tuned_options, False),
        (scope.NEW_TOKENS_ONLY, tuned_options, False),
    ]


def test_dcp_kernels_take_the_skip_on_its_own(monkeypatch):
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", lambda name, fn: fn)
    kw = dict(
        sliding_window=None,
        sm_scale=1.0,
        logits_soft_cap=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        cp_group_size=4,
        cp_rank=0,
        decode_query_size=4,
    )
    default = cp_attention.build_dcp_kernels(**kw)
    skip = cp_attention.build_dcp_kernels(skip_empty_mixed=True, **kw)
    for off, on in zip(default, skip, strict=True):
        assert off is not on
        assert off.keywords["skip_empty_mixed"] is False
        assert on.keywords["skip_empty_mixed"] is True
        assert on.keywords["tuned_tiles"] is False

    seen = []

    def fake_wrapper(**kwargs):
        seen.append(kwargs)
        return None, None, None

    monkeypatch.setattr(
        cp_attention._batched_rpa_wrapper, "ragged_paged_attention", fake_wrapper
    )
    for kernel in skip:
        kernel(*([None] * 11))
    # Both passes hand the skip, and not the tuned tiles, to the wrapper.
    assert [(c["skip_empty_mixed"], c["tile_options"]) for c in seen] == [
        (True, configs.DEFAULT_TILE_OPTIONS),
        (True, configs.DEFAULT_TILE_OPTIONS),
    ]


# --- the batched RPA kernel builder --------------------------------------------

_MESH = object()


@pytest.fixture
def cpu_vllm_config_context():
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield


class _FakeOp:
    def register_fake(self, _fake_impl):
        pass


@pytest.fixture
def registered(monkeypatch):
    """A fresh kernel registry; records every (op_name, wrapped_fn) that
    attention registers through its jax_op."""
    monkeypatch.setattr(attention.PallasAttentionBackendImpl, "_kernel_registry", {})
    monkeypatch.setattr(
        attention.PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(lambda _mesh, _pcp: (_MESH, _MESH, None)),
    )
    out = []

    def fake_jax_op(name, wrapped_fn, **_kwargs):
        out.append((name, wrapped_fn))
        return _FakeOp()

    monkeypatch.setattr(attention, "pallas", SimpleNamespace(jax_op=fake_jax_op))
    return out


def _build(**layer):
    impl = attention.PallasBatchedRPAAttentionBackendImpl(
        num_heads=2,
        head_size=128,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="bfloat16",
    )
    for name, value in layer.items():
        setattr(impl, name, value)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, cp_kv_cache_interleave_size=1
        ),
    )
    with set_vllm_model_wrapper_context(
        mesh=SimpleNamespace(shape={"attn_dp": 1, "expert": 1, "model": 1}),
        vllm_config=vllm_config,
    ):
        return impl._build_rpa_kernel(None, None, None)


def _wrapper_kwargs(monkeypatch, entry_fn):
    """The keyword arguments a built entry's rpa_func gives the batched RPA
    wrapper (with `_pallas_rpa_kernel_impl` stubbed). The builder binds the
    q/k/v scales as keywords, so the entry takes 9 positional arguments."""
    seen = {}

    def fake_impl(*_args, rpa_func, **_kwargs):
        seen["rpa_func"] = rpa_func
        return None, None

    monkeypatch.setattr(attention, "_pallas_rpa_kernel_impl", fake_impl)
    args = [None] * 9
    args[1] = jnp.zeros((4, 2, 128))
    entry_fn(*args)
    fn = seen["rpa_func"]
    if fn is attention.ragged_paged_attention_batched:
        return {}
    assert fn.func is attention.ragged_paged_attention_batched
    return dict(fn.keywords)


@pytest.mark.parametrize(
    "setting, value, wrapper_kwarg",
    [
        ("tuned_tiles", True, ("tile_options", configs.TileOptions(tuned_tiles=True))),
        ("skip_empty_mixed", True, ("skip_empty_mixed", True)),
    ],
)
def test_the_builder_carries_the_layer_setting_to_the_kernel(
    monkeypatch, registered, cpu_vllm_config_context, setting, value, wrapper_kwarg
):
    """_build_rpa_kernel binds the layer's tuned_tiles and skip_empty_mixed
    into the batched entry it registers, keys the registry on each (a layer
    with the setting gets its own op), and the entry hands it to the batched
    RPA wrapper."""
    default_op = _build()
    setting_op = _build(**{setting: value})
    assert setting_op is not default_op
    rpa = [fn for name, fn in registered if name.startswith("pallas::rpa_kernel")]
    assert len(rpa) == 2
    default_fn, setting_fn = rpa
    assert setting_fn.keywords[setting] == value
    assert default_fn.keywords[setting] != value
    name, kernel_value = wrapper_kwarg
    assert name not in _wrapper_kwargs(monkeypatch, default_fn)
    assert _wrapper_kwargs(monkeypatch, setting_fn)[name] == kernel_value


def test_a_local_entry_takes_none_of_the_batched_settings(
    registered, cpu_vllm_config_context
):
    """A tp=1 draft's local entry has neither argument, so the builder binds
    neither, whatever the layer carries."""
    _build(
        tuned_tiles=True,
        skip_empty_mixed=True,
        _kernel_entry=attention._pallas_rpa_kernel_local,
        _kernel_op_prefix="pallas::rpa_kernel_local",
    )
    ((_, fn),) = registered
    assert not {"tuned_tiles", "skip_empty_mixed"} & set(fn.keywords)
