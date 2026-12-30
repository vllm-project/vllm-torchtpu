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

"""The GDN kernel dispatch: the dense and pooled GDN ops run the kernel module
named by the process's shared feature `gdn_kernel_module` (the shared kernel in
kernels/gdn/v3 by default, a model directory's copy when it turns one on), and
nothing in the GDN layer calls a kernel except through `gdn_kernel_wrapper` (or
`_get_gdn_wrapper`, which routes every call path including PCP prefill to
Tokamax when `VLLM_TPU_USE_TOKAMAX_GDN=1`). Which configurations turn the
Qwen3.5 copy on is tested in
tests/models/qwen3_5/test_qwen3_5_shared_features.py."""

import ast
import inspect
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from model_features_test_utils import turn_on

from vllm_torchtpu import model_features
from vllm_torchtpu.kernels.gdn.v3 import wrapper as main_gdn_wrapper
from vllm_torchtpu.layers.adapter.custom_ops import gdn_attention_op
from vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op import (
    VllmGatedDeltaNetAttention,
)
from vllm_torchtpu.layers.core import gdn_attention
from vllm_torchtpu.models.qwen3_5 import GDN_KERNEL_COPY
from vllm_torchtpu.models.qwen3_5.kernels.gdn import wrapper as qwen3_5_gdn_wrapper
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)

SHARED = main_gdn_wrapper.__name__

N_KQ, N_V, D_K, D_V, KERNEL_SIZE = 2, 4, 8, 8, 4
DIM = 2 * N_KQ * D_K + N_V * D_V
NUM_TOKENS, NUM_SEQS = 6, 2


def test_the_default_feature_names_the_shared_kernel():
    assert model_features.SharedFeatures().gdn_kernel_module == SHARED
    assert SHARED == "vllm_torchtpu.kernels.gdn.v3.wrapper"


@pytest.mark.parametrize(
    ("kernel_module", "expected"),
    [(None, main_gdn_wrapper), (SHARED, main_gdn_wrapper), (GDN_KERNEL_COPY, None)],
    ids=["none", "shared", "qwen3_5-copy"],
)
def test_the_named_module_runs(kernel_module, expected):
    expected = expected or qwen3_5_gdn_wrapper
    assert gdn_attention.gdn_kernel_wrapper(kernel_module) is expected


# A wrapper module whose kernel takes options of its own (shared features
# `gdn_kernel_options` and `gdn_pooled_kernel_options`), the ones it lists.
_OPTIONS_MODULE = "_gdn_kernel_dispatch_options_wrapper"


@pytest.fixture
def options_module(monkeypatch):
    module = types.ModuleType(_OPTIONS_MODULE)
    module.spy = _Spy()
    module.fused_conv1d_gdn = module.spy
    module.FUSED_CONV1D_GDN_OPTIONS = ("a_option", "b_option", "c_option")
    monkeypatch.setitem(sys.modules, _OPTIONS_MODULE, module)
    return module


@pytest.mark.parametrize("pooled", [False, True])
def test_ops_pass_no_options_by_default(pooled):
    assert gdn_attention_op.gdn_kernel_options(pooled=pooled) == ()


def test_each_op_gets_its_options_from_the_features_sorted(options_module, monkeypatch):
    turn_on(
        monkeypatch,
        gdn_kernel_module=_OPTIONS_MODULE,
        gdn_kernel_options=(("b_option", True),),
        gdn_pooled_kernel_options=(("c_option", False), ("a_option", True)),
    )
    assert gdn_attention_op.gdn_kernel_options(pooled=False) == (("b_option", True),)
    assert gdn_attention_op.gdn_kernel_options(pooled=True) == (
        ("a_option", True),
        ("b_option", True),
        ("c_option", False),
    )


@pytest.mark.parametrize(
    "kernel_module", [SHARED, GDN_KERNEL_COPY], ids=["shared", "qwen3_5-copy"]
)
def test_each_kernel_module_lists_its_options(kernel_module):
    """Every module `gdn_kernel_wrapper` returns declares the options it takes;
    the shared kernel and the Qwen3.5 copy take none."""
    wrapper = gdn_attention.gdn_kernel_wrapper(kernel_module)
    assert wrapper.FUSED_CONV1D_GDN_OPTIONS == ()


@pytest.mark.parametrize(
    "kernel_module", [_OPTIONS_MODULE, GDN_KERNEL_COPY], ids=["unlisted", "lists-empty"]
)
def test_an_option_the_module_does_not_list_is_refused(
    options_module, monkeypatch, kernel_module
):
    """A name outside the module's FUSED_CONV1D_GDN_OPTIONS (empty for the
    Qwen3.5 copy) is refused when the op that passes it is built."""
    turn_on(
        monkeypatch,
        gdn_kernel_module=kernel_module,
        gdn_pooled_kernel_options=(("d_option", True),),
    )
    assert gdn_attention_op.gdn_kernel_options(pooled=False) == ()
    with pytest.raises(ValueError, match=r"takes no option \['d_option'\]"):
        gdn_attention_op.gdn_kernel_options(pooled=True)


def test_the_options_are_part_of_the_compile_cache_key(options_module, monkeypatch):
    features = dict(
        gdn_kernel_module=_OPTIONS_MODULE,
        gdn_kernel_options=(("b_option", True),),
        gdn_pooled_kernel_options=(("a_option", True),),
    )
    turn_on(monkeypatch, **features)
    assert model_features.compile_key_features() == features


# The PCP prefill keeps the shared kernel whatever the feature says: none of the
# Qwen3.5-397B serving configurations the copy was validated with ran prefill
# context parallelism. `_get_gdn_wrapper` references `gdn_v3_wrapper.__name__`
# only to skip the Tokamax override warning on the default shared kernel.
_SHARED_KERNEL_CALLERS = (
    "_get_gdn_wrapper",
    "gdn_kernel_wrapper",
    "run_jax_gdn_attention_pcp_tp_prefill",
)


def test_the_layer_calls_a_kernel_only_through_the_dispatch():
    """`gdn_v3_wrapper` is named only inside `gdn_kernel_wrapper` and the PCP
    prefill, so no other call site can bypass the feature's choice."""
    tree = ast.parse(inspect.getsource(gdn_attention))
    allowed = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in _SHARED_KERNEL_CALLERS:
            allowed |= {id(n) for n in ast.walk(node)}
    assert allowed
    uses = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and n.id == "gdn_v3_wrapper" and id(n) not in allowed
    ]
    assert uses == []


def test_the_pooled_pcp_prefill_runs_the_shared_kernel():
    """`run_jax_gdn_attention_pooled_pcp_prefill` takes no kernel module and calls
    `run_jax_gdn_attention_pooled_local` without one, so it runs kernels/gdn/v3
    whatever the process's shared feature names."""
    fn = gdn_attention.run_jax_gdn_attention_pooled_pcp_prefill
    assert "kernel_module" not in inspect.signature(fn).parameters
    tree = ast.parse(inspect.getsource(fn))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_jax_gdn_attention_pooled_local"
    ]
    assert len(calls) == 1
    assert [kw.arg for kw in calls[0].keywords if kw.arg == "kernel_module"] == []
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert names.isdisjoint({"model_features", "gdn_kernel_wrapper"})


# The keyword arguments every caller passes to fused_conv1d_gdn; any other one
# came from `kernel_options`.
_SHARED_KEYWORDS = {
    "conv_bias",
    "n_kq",
    "d_k",
    "kernel_size",
    "num_spec_tokens",
    "read_offsets",
    "ckpt_indices",
    "prefill_ckpt_offsets",
    "prefill_ckpt_indices",
    "recurrent_dtype",
    "conv_dtype",
}


class _Spy:
    """Stands in for one module's fused_conv1d_gdn and records its calls and
    the keyword arguments beyond the shared ones (`options`)."""

    def __init__(self):
        self.calls = 0
        self.options = {}

    def __call__(self, qkv, b, a, states, *args, n_v, d_v, **kwargs):
        self.calls += 1
        self.options = {k: v for k, v in kwargs.items() if k not in _SHARED_KEYWORDS}
        return states, jnp.zeros((qkv.shape[0], n_v * d_v), qkv.dtype)


@pytest.fixture
def spies(monkeypatch):
    main_spy, copy_spy = _Spy(), _Spy()
    monkeypatch.setattr(main_gdn_wrapper, "fused_conv1d_gdn", main_spy)
    monkeypatch.setattr(qwen3_5_gdn_wrapper, "fused_conv1d_gdn", copy_spy)
    return SimpleNamespace(main=main_spy, copy=copy_spy)


def _operands():
    return dict(
        b=jnp.zeros((NUM_TOKENS, N_V), jnp.float32),
        a=jnp.zeros((NUM_TOKENS, N_V), jnp.float32),
        conv_weight=jnp.zeros((DIM, 1, KERNEL_SIZE), jnp.float32),
        A_log=jnp.zeros((N_V,), jnp.float32),
        dt_bias=jnp.zeros((N_V,), jnp.float32),
        query_start_loc=jnp.array([0, 3, 6], jnp.int32),
        state_indices=jnp.array([1, 2], jnp.int32),
        distribution=jnp.array([0, 2, 2], jnp.int32),
        seq_lens=jnp.array([3, 3], jnp.int32),
    )


def _run_pooled_local(kernel_module, **kwargs):
    o = _operands()
    pool = jnp.zeros((4, 16, 2, 128), jnp.float32)
    return gdn_attention.run_jax_gdn_attention_pooled_local(
        jnp.zeros((NUM_TOKENS, DIM), jnp.float32),
        o["b"],
        o["a"],
        pool,
        o["conv_weight"],
        None,
        o["A_log"],
        o["dt_bias"],
        o["query_start_loc"],
        o["state_indices"],
        o["distribution"],
        o["seq_lens"],
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D_K,
        d_v=D_V,
        kernel_size=KERNEL_SIZE,
        pool_block_tokens=16,
        kernel_module=kernel_module,
        **kwargs,
    )


def _run_dense(kernel_module, **kwargs):
    o = _operands()
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("model",))
    return gdn_attention.run_jax_gdn_attention(
        jnp.zeros((NUM_TOKENS, DIM), jnp.float32),
        o["b"],
        o["a"],
        jnp.zeros((4, KERNEL_SIZE - 1, DIM), jnp.float32),
        jnp.zeros((4, N_V, D_K, D_V), jnp.float32),
        o["conv_weight"],
        None,
        o["A_log"],
        o["dt_bias"],
        o["state_indices"],
        o["query_start_loc"],
        o["distribution"],
        o["seq_lens"],
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D_K,
        d_v=D_V,
        kernel_size=KERNEL_SIZE,
        mesh=mesh,
        kernel_module=kernel_module,
        **kwargs,
    )


def _run_pooled_sharded(kernel_module, **kwargs):
    o = _operands()
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("model",))
    return gdn_attention.run_jax_gdn_attention_pooled(
        jnp.zeros((NUM_TOKENS, DIM), jnp.float32),
        o["b"],
        o["a"],
        jnp.zeros((4, 16, 2, 128), jnp.float32),
        o["conv_weight"],
        None,
        o["A_log"],
        o["dt_bias"],
        o["state_indices"],
        o["query_start_loc"],
        o["distribution"],
        o["seq_lens"],
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D_K,
        d_v=D_V,
        kernel_size=KERNEL_SIZE,
        pool_block_tokens=16,
        mesh=mesh,
        kernel_module=kernel_module,
        **kwargs,
    )


def _run_dense_core_tpu(kernel_module, **kwargs):
    """The function the GDN layer's dense op wraps (`_build_gdn_op`), which
    must hand its kernel module on to `run_jax_gdn_attention`."""
    o = _operands()
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("model",))
    new_conv_state, _, out = gdn_attention_op.gdn_attention_core_tpu(
        jnp.zeros((NUM_TOKENS, DIM), jnp.float32),
        o["b"],
        o["a"],
        jnp.zeros((4, KERNEL_SIZE - 1, DIM), jnp.float32),
        jnp.zeros((4, N_V, D_K, D_V), jnp.float32),
        o["conv_weight"],
        None,
        o["A_log"],
        o["dt_bias"],
        o["state_indices"],
        o["query_start_loc"],
        o["distribution"],
        o["seq_lens"],
        mesh=mesh,
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D_K,
        d_v=D_V,
        kernel_size=KERNEL_SIZE,
        kernel_module=kernel_module,
        **kwargs,
    )
    return new_conv_state, out


def _run_pooled_core_tpu(kernel_module, **kwargs):
    """The function the GDN layer's pooled op calls (`_build_pooled_gdn_op`),
    which must hand its kernel module on to `run_jax_gdn_attention_pooled`."""
    o = _operands()
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("model",))
    return gdn_attention_op.gdn_attention_pooled_core_tpu(
        jnp.zeros((NUM_TOKENS, DIM), jnp.float32),
        o["b"],
        o["a"],
        jnp.zeros((4, 16, 2, 128), jnp.float32),
        o["conv_weight"],
        None,
        o["A_log"],
        o["dt_bias"],
        o["state_indices"],
        o["query_start_loc"],
        o["distribution"],
        o["seq_lens"],
        mesh=mesh,
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D_K,
        d_v=D_V,
        kernel_size=KERNEL_SIZE,
        pool_block_tokens=16,
        recurrent_state_dtype=jnp.dtype(jnp.float32),
        kernel_module=kernel_module,
        **kwargs,
    )


@pytest.mark.parametrize(
    "run",
    [
        _run_pooled_local,
        _run_dense,
        _run_pooled_sharded,
        _run_dense_core_tpu,
        _run_pooled_core_tpu,
    ],
    ids=lambda f: f.__name__,
)
@pytest.mark.parametrize(
    ("kernel_module", "expect_copy"),
    [(GDN_KERNEL_COPY, True), (SHARED, False), (None, False)],
    ids=["qwen3_5-copy", "shared", "none"],
)
def test_each_call_path_runs_the_named_kernel(spies, run, kernel_module, expect_copy):
    _, out = run(kernel_module)
    assert np.asarray(out).shape == (NUM_TOKENS, N_V * D_V)
    assert (spies.copy.calls, spies.main.calls) == ((1, 0) if expect_copy else (0, 1))
    assert spies.main.options == {}
    assert spies.copy.options == {}


@pytest.mark.parametrize(
    "run",
    [
        _run_pooled_local,
        _run_dense,
        _run_pooled_sharded,
        _run_dense_core_tpu,
        _run_pooled_core_tpu,
    ],
    ids=lambda f: f.__name__,
)
def test_each_call_path_hands_the_kernel_its_options(options_module, run):
    options = (("a_option", True), ("b_option", False))
    _, out = run(_OPTIONS_MODULE, kernel_options=options)
    assert np.asarray(out).shape == (NUM_TOKENS, N_V * D_V)
    assert options_module.spy.calls == 1
    assert options_module.spy.options == dict(options)


def _attn():
    attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
    attn.prefix = "model.layers.0.linear_attn"
    attn.num_k_heads = N_KQ
    attn.gqa_interleaved_layout = False
    attn.num_v_heads = N_V
    attn.tp_size = 1
    attn.head_k_dim = D_K
    attn.head_v_dim = D_V
    attn.conv_kernel_size = KERNEL_SIZE
    attn.num_spec = 0
    attn.conv1d = SimpleNamespace(bias=None)
    attn.model_config = SimpleNamespace(dtype=None)
    attn.cache_config = SimpleNamespace(
        mamba_cache_dtype="bfloat16", mamba_ssm_cache_dtype="float32"
    )
    return attn


def _vllm_config():
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            tensor_parallel_size=1,
            cp_kv_cache_interleave_size=16,
            data_parallel_size=1,
        ),
        cache_config=SimpleNamespace(block_size=16, mamba_cache_mode=None),
    )


@pytest.mark.parametrize("copy_on", [False, True], ids=["default", "qwen3_5-copy"])
def test_the_layer_hands_the_process_kernel_module_to_both_ops(monkeypatch, copy_on):
    """The dense op and the pooled op of a GDN layer pass the kernel module
    this process's model directories turned on down to the dispatch."""
    expected = SHARED
    if copy_on:
        turn_on(monkeypatch, gdn_kernel_module=GDN_KERNEL_COPY)
        expected = GDN_KERNEL_COPY
    attn = _attn()
    built = {}

    def fake_jax_op(name, wrapped_fn, **_kwargs):
        built[name] = wrapped_fn
        return MagicMock()

    with (
        set_vllm_model_wrapper_context(mesh=None, vllm_config=_vllm_config()),
        patch.object(gdn_attention_op.pallas, "jax_op", side_effect=fake_jax_op),
        patch.object(gdn_attention_op, "gdn_attention_pooled_core_tpu") as core,
    ):
        attn._build_gdn_op()
        attn._build_pooled_gdn_op()
        (pooled_fn,) = [
            fn
            for name, fn in built.items()
            if name.startswith("pallas::gdn_attention_pooled_")
        ]
        pooled_fn(*([None] * 12))

    (dense_fn,) = [
        fn
        for name, fn in built.items()
        if not name.startswith("pallas::gdn_attention_pooled_")
    ]
    assert dense_fn.keywords["kernel_module"] == expected
    assert core.call_args.kwargs["kernel_module"] == expected
    # Neither kernel takes options of its own.
    assert dense_fn.keywords["kernel_options"] == ()
    assert core.call_args.kwargs["kernel_options"] == ()


@pytest.mark.parametrize(
    "run",
    [
        _run_pooled_local,
        _run_dense,
        _run_pooled_sharded,
        _run_dense_core_tpu,
        _run_pooled_core_tpu,
    ],
    ids=lambda f: f.__name__,
)
def test_tokamax_override_drops_model_kernel_options(monkeypatch, run):
    """When VLLM_TPU_USE_TOKAMAX_GDN=1 is enabled, model-directory
    kernel_options are not forwarded to Tokamax fused_conv1d_gdn."""
    import sys

    seen_kwargs: list[dict] = []

    def fake_tokamax_fused(qkv, b, a, states, *args, n_v, d_v, **kwargs):
        if "custom_opt" in kwargs:
            raise TypeError(f"unexpected custom_opt kwarg: {kwargs}")
        seen_kwargs.append(kwargs)
        return states, jnp.zeros((qkv.shape[0], n_v * d_v), qkv.dtype)

    fake_tokamax_mod = SimpleNamespace(fused_conv1d_gdn=fake_tokamax_fused)
    tokamax_name = "tokamax._src.ops.causal_conv1d_gated_delta_rule.wrapper"
    for pkg in (
        "tokamax",
        "tokamax._src",
        "tokamax._src.ops",
        "tokamax._src.ops.causal_conv1d_gated_delta_rule",
    ):
        if pkg not in sys.modules:
            monkeypatch.setitem(sys.modules, pkg, SimpleNamespace())
    monkeypatch.setitem(sys.modules, tokamax_name, fake_tokamax_mod)

    _, out = run(
        None,
        kernel_options=(("custom_opt", True),),
        use_tokamax=True,
        tokamax_decode_tile=4,
    )
    assert np.asarray(out).shape == (NUM_TOKENS, N_V * D_V)
    assert len(seen_kwargs) == 1
    assert "custom_opt" not in seen_kwargs[0]
    assert seen_kwargs[0]["decode_tile_size"] == 4


def test_tokamax_override_warns_only_for_non_default_kernel_module(monkeypatch):
    tokamax_name = "tokamax._src.ops.causal_conv1d_gated_delta_rule.wrapper"
    for pkg in (
        "tokamax",
        "tokamax._src",
        "tokamax._src.ops",
        "tokamax._src.ops.causal_conv1d_gated_delta_rule",
    ):
        if pkg not in sys.modules:
            monkeypatch.setitem(sys.modules, pkg, SimpleNamespace())
    monkeypatch.setitem(sys.modules, tokamax_name, SimpleNamespace())

    with patch.object(gdn_attention.logger, "warning_once") as mock_warn:
        gdn_attention._get_gdn_wrapper(None, use_tokamax=True)
        gdn_attention._get_gdn_wrapper(SHARED, use_tokamax=True)
        assert mock_warn.call_count == 0
        gdn_attention._get_gdn_wrapper(GDN_KERNEL_COPY, use_tokamax=True)
        assert mock_warn.call_count == 1
        assert GDN_KERNEL_COPY in str(mock_warn.call_args.args)


def test_tokamax_override_rejects_two_slot_ckpts(monkeypatch):
    """VLLM_TPU_USE_TOKAMAX_GDN=1 must raise instead of dropping two_slot_ckpts."""
    seen_calls = []

    def fake_tokamax_fused(*args, **kwargs):
        seen_calls.append((args, kwargs))
        raise AssertionError("Tokamax must not be called for two_slot_ckpts=True")

    tokamax_name = "tokamax._src.ops.causal_conv1d_gated_delta_rule.wrapper"
    for pkg in (
        "tokamax",
        "tokamax._src",
        "tokamax._src.ops",
        "tokamax._src.ops.causal_conv1d_gated_delta_rule",
    ):
        if pkg not in sys.modules:
            monkeypatch.setitem(sys.modules, pkg, SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, tokamax_name, SimpleNamespace(fused_conv1d_gdn=fake_tokamax_fused)
    )

    with pytest.raises(NotImplementedError, match="two-slot GDN checkpoints"):
        _run_pooled_local(
            None,
            kernel_options=(("two_slot_ckpts", True),),
            use_tokamax=True,
        )
    assert seen_calls == []


def test_tokamax_override_allows_two_slot_ckpts_false(monkeypatch):
    """two_slot_ckpts=False is not rejected under VLLM_TPU_USE_TOKAMAX_GDN=1."""
    seen_kwargs: list[dict] = []

    def fake_tokamax_fused(qkv, b, a, states, *args, n_v, d_v, **kwargs):
        seen_kwargs.append(kwargs)
        return states, jnp.zeros((qkv.shape[0], n_v * d_v), qkv.dtype)

    tokamax_name = "tokamax._src.ops.causal_conv1d_gated_delta_rule.wrapper"
    for pkg in (
        "tokamax",
        "tokamax._src",
        "tokamax._src.ops",
        "tokamax._src.ops.causal_conv1d_gated_delta_rule",
    ):
        if pkg not in sys.modules:
            monkeypatch.setitem(sys.modules, pkg, SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, tokamax_name, SimpleNamespace(fused_conv1d_gdn=fake_tokamax_fused)
    )

    _, out = _run_pooled_local(
        None,
        kernel_options=(("two_slot_ckpts", False),),
        use_tokamax=True,
    )
    assert np.asarray(out).shape == (NUM_TOKENS, N_V * D_V)
    assert len(seen_kwargs) == 1
    assert "two_slot_ckpts" not in seen_kwargs[0]
