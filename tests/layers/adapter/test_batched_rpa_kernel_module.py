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
"""The batched RPA attention layers' hook for a model directory's batched RPA
kernel module (shared feature `batched_rpa_kernel_module`).

By default the batched RPA entry runs kernels/experimental/batched_rpa as
before, its layers carry no flags and no module is imported. A named module (a
stub here) gives each layer its flags when the layer is built
(`kernel_options`) and builds the entry's kernel call (`build_rpa_func`); only
the batched entry binds the flags. The copy that models/qwen3_5 names is tested
in that folder's tests.
"""

import functools
import sys
import types
from types import SimpleNamespace

import pytest
from model_features_test_utils import turn_on

from vllm_torchtpu import model_features
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.layers.adapter import attention as adapter

_LANE = batched_rpa_configs.KVLayout.SEQ_ALONG_LANE


def _stub_module(
    monkeypatch, options=("flag_a",), name="_batched_rpa_kernel_module_stub"
):
    """Turn on a batched RPA kernel module that records its calls."""
    calls = []
    module = types.ModuleType(name)

    def kernel_options(vllm_config):
        calls.append(("kernel_options", vllm_config))
        return options

    def build_rpa_func(decode_query_size, **kwargs):
        calls.append(("build_rpa_func", decode_query_size, kwargs))
        return "stub kernel call"

    module.kernel_options = kernel_options
    module.build_rpa_func = build_rpa_func
    monkeypatch.setitem(sys.modules, module.__name__, module)
    turn_on(monkeypatch, batched_rpa_kernel_module=module.__name__)
    return module, calls


def _entry(monkeypatch):
    """The batched RPA entry, and the kernel calls it hands the shared impl."""
    import jax
    import jax.numpy as jnp

    seen = []
    seen_subspace_dims = []

    def impl(*args, rpa_func, subspace_k_rot_dim=None, **kwargs):
        seen.append(rpa_func)
        seen_subspace_dims.append(subspace_k_rot_dim)

    monkeypatch.setattr(adapter, "_pallas_rpa_kernel_impl", impl)
    kv_stub = jax.ShapeDtypeStruct((4, 2, 128), jnp.bfloat16)
    pos_args = [None, None, kv_stub, kv_stub, *([None] * 8)]
    run = functools.partial(
        adapter._pallas_rpa_kernel_batched,
        *pos_args,
        mesh=None,
        sliding_window=None,
        skip_kv_update=False,
        kv_layout=_LANE,
    )
    run._seen_subspace_dims = seen_subspace_dims
    return run, seen


def test_the_default_names_the_shared_kernel():
    default = model_features.SharedFeatures().batched_rpa_kernel_module
    assert default == "vllm_torchtpu.kernels.experimental.batched_rpa"
    assert default == adapter.rpa_batched_wrapper.__package__
    assert default == adapter.SHARED_BATCHED_RPA_PACKAGE
    assert adapter.batched_rpa_kernel_module() is None


def test_the_named_module_is_imported(monkeypatch):
    module, calls = _stub_module(monkeypatch)
    assert adapter.batched_rpa_kernel_module() is module
    assert calls == []


def test_the_default_entry_runs_the_shared_kernel(monkeypatch):
    run, seen = _entry(monkeypatch)
    run()
    run(decode_query_size=4)
    assert seen[0] is adapter.ragged_paged_attention_batched
    assert seen[1].func is adapter.ragged_paged_attention_batched
    assert seen[1].keywords == {"decode_query_size": 4}
    # Flags and page runs need a module that builds the call.
    for kwargs in ({"kernel_options": ("flag_a",)}, {"kv_run_pages": 17}):
        with pytest.raises(NotImplementedError, match="batched_rpa_kernel_module"):
            run(**kwargs)


def test_the_module_builds_the_entry_call(monkeypatch):
    module, calls = _stub_module(monkeypatch)
    run, seen = _entry(monkeypatch)
    seen_subspace_dims = run._seen_subspace_dims
    # The entry runs the module it is bound to, not the feature at trace time.
    run = functools.partial(run, rpa_kernel_module=module.__name__)
    model_features.reset()
    run(decode_query_size=4, kernel_options=("flag_a",))
    run(kv_run_pages=17)
    assert seen == ["stub kernel call"] * 2
    assert seen_subspace_dims == [None, None]
    assert calls == [
        ("build_rpa_func", 4, {"kv_run_pages": None, "flag_a": True}),
        ("build_rpa_func", 1, {"kv_run_pages": 17}),
    ]


def test_the_module_rejects_subspace_rpa_kv_shapes(monkeypatch):
    import jax
    import jax.numpy as jnp

    module, _ = _stub_module(monkeypatch)
    k_stub = jax.ShapeDtypeStruct((4, 2, 128), jnp.bfloat16)
    v_stub = jax.ShapeDtypeStruct((4, 2, 512), jnp.bfloat16)
    pos_args = [None, None, k_stub, v_stub, *([None] * 8)]
    with pytest.raises(NotImplementedError, match="custom batched_rpa_kernel_module"):
        adapter._pallas_rpa_kernel_batched(
            *pos_args,
            mesh=None,
            sliding_window=None,
            skip_kv_update=False,
            kv_layout=_LANE,
            rpa_kernel_module=module.__name__,
        )


def test_layers_bind_the_module_flags(monkeypatch):
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.config.attention import AttentionConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    captured = []

    class FakeOp:
        def register_fake(self, _fake_impl):
            pass

    def fake_jax_op(_name, wrapped_fn, **_kwargs):
        captured.append(wrapped_fn)
        return FakeOp()

    monkeypatch.setattr(adapter.PallasAttentionBackendImpl, "_kernel_registry", {})
    # One mesh for every layer, as in serving: only the key tells kernels apart.
    kernel_mesh = (object(), object(), None)
    monkeypatch.setattr(
        adapter.PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(lambda _mesh, _pcp: kernel_mesh),
    )
    monkeypatch.setattr(adapter.pallas, "jax_op", fake_jax_op)
    mesh = SimpleNamespace(shape={"attn_dp": 1, "expert": 1, "model": 1})
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        attention_config=AttentionConfig(backend=AttentionBackendEnum.CUSTOM),
    )
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])

    def bound(
        impl_cls=adapter.PallasBatchedRPAAttentionBackendImpl,
        entry=None,
    ):
        with set_current_vllm_config(config):
            impl = impl_cls(
                num_heads=2,
                head_size=128,
                scale=1.0,
                num_kv_heads=1,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="bfloat16",
            )
        if entry is not None:
            # The runner rebinds replicated tp=1 drafts to the local kernel.
            impl._kernel_entry = entry
            impl._kernel_op_prefix = "pallas::rpa_kernel_local"
        impl.decode_query_size = 4
        with set_vllm_model_wrapper_context(mesh=mesh, vllm_config=None):
            impl._build_rpa_kernel(None, None, None)
        return impl, captured[-1].keywords

    default = adapter.SHARED_BATCHED_RPA_PACKAGE
    impl, keywords = bound()
    assert impl._batched_rpa_options == ()
    # Bound even when empty, so the custom op never sees the tuple parameter.
    assert keywords["kernel_options"] == ()
    assert keywords["rpa_kernel_module"] == default
    module, calls = _stub_module(monkeypatch)
    impl, keywords = bound()
    # The module and its flags resolve when the layer is built, from its config.
    assert calls == [("kernel_options", config)]
    assert impl._batched_rpa_options == ("flag_a",)
    assert keywords["kernel_options"] == ("flag_a",)
    assert keywords["rpa_kernel_module"] == module.__name__
    # Another module with the same flags gets a kernel of its own: the module
    # is part of the kernel key.
    other, _ = _stub_module(monkeypatch, name="_batched_rpa_kernel_module_other")
    _, keywords = bound()
    assert keywords["rpa_kernel_module"] == other.__name__
    assert len(captured) == 3
    # Entries without flags (RPA v3, and the local kernel of replicated
    # drafts) get none.
    for impl_cls, entry in (
        (adapter.PallasAttentionBackendImpl, None),
        (
            adapter.PallasBatchedRPAAttentionBackendImpl,
            adapter._pallas_rpa_kernel_local,
        ),
    ):
        _, keywords = bound(impl_cls, entry)
        assert "kernel_options" not in keywords
        assert "rpa_kernel_module" not in keywords
