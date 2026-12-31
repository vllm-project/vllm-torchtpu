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
"""Wiring of the batched RPA copy's options (`vllm_adapter`) with the copy
turned on (shared feature `batched_rpa_kernel_module`): the kernel call the
batched RPA entry runs for them, the one-query draft path (draft_one_query)
onto the draft layers (`mark_draft_layers`, `add_batched_rpa_options`), and
the flags the config sets.

The real-kernel equivalence is in test_batched_rpa_draft_one_query.py (TPU).
"""

import functools
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from model_features_test_utils import turn_on

from vllm_torchtpu.layers.adapter import attention as adapter
from vllm_torchtpu.models.qwen3_5.experimental import decode_switches
from vllm_torchtpu.models.qwen3_5.experimental.kernels import batched_rpa
from vllm_torchtpu.models.qwen3_5.experimental.kernels.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.models.qwen3_5.experimental.kernels.batched_rpa import (
    vllm_adapter,
)

KVLayout = batched_rpa_configs.KVLayout
_LANE = KVLayout.SEQ_ALONG_LANE


@pytest.mark.cpu_test
def test_one_query_steps_wrap_only_verify_window_kernels(monkeypatch):
    entries, calls = [], []

    def impl(*args, rpa_func, **kwargs):
        entries.append(rpa_func)

    def rpa(q, k, v, cache, *args, **kwargs):
        calls.append(kwargs)
        return jnp.zeros(q.shape, q.dtype), cache

    def switch_calls(fn):
        """The keyword arguments of the kernel calls that `fn` traces for two
        sequences of one query each, ordered by their names."""
        calls.clear()
        q = jnp.zeros((2, 1, 128), jnp.bfloat16)
        fn(
            q, q, q, jnp.zeros(4, jnp.uint8), jnp.ones(2, jnp.int32),
            jnp.zeros(2, jnp.int32), jnp.arange(3, dtype=jnp.int32),
            jnp.full(3, 2, jnp.int32),
        )  # fmt: skip
        return sorted(calls, key=sorted)

    monkeypatch.setattr(adapter, "_pallas_rpa_kernel_impl", impl)
    monkeypatch.setattr(vllm_adapter, "ragged_paged_attention_batched", rpa)
    run = functools.partial(
        adapter._pallas_rpa_kernel_batched,
        *([None] * 12),
        mesh=None,
        sliding_window=None,
        skip_kv_update=False,
        kv_layout=_LANE,
        rpa_kernel_module=batched_rpa.__name__,
    )
    run(decode_query_size=4)
    assert entries[-1].func is vllm_adapter.ragged_paged_attention_batched
    assert entries[-1].keywords == {"decode_query_size": 4}
    run(decode_query_size=4, kernel_options=("verify_window",))
    assert entries[-1].func is vllm_adapter.ragged_paged_attention_batched
    assert entries[-1].keywords == {"decode_query_size": 4, "decode_window": 4}
    run(decode_query_size=4, kernel_options=("verify_window", "one_query_steps"))
    assert entries[-1].__qualname__.startswith("_with_one_query_steps")
    # The switch traces the one-query kernel at the window's KV block and the
    # verify-window kernel.
    assert switch_calls(entries[-1]) == [
        {"decode_query_size": 4, "decode_window": 4},
        {"decode_window": 4},
    ]
    # Layers without verify windows keep the one-query decode path.
    run(kernel_options=("verify_window", "one_query_steps"))
    assert entries[-1] is vllm_adapter.ragged_paged_attention_batched
    # Kernel flags reach both kernels of the switch.
    flags = {"unmasked_interior_blocks": True, "static_full_block_copies": True}
    run(
        decode_query_size=4,
        kernel_options=("verify_window", "one_query_steps", *flags),
    )
    assert entries[-1].func.__qualname__.startswith("_with_one_query_steps")
    assert entries[-1].keywords == flags
    assert switch_calls(entries[-1]) == [
        {"decode_query_size": 4, "decode_window": 4, **flags},
        {"decode_window": 4, **flags},
    ]
    # KV page runs reach both kernels of the switch, and the verify-window
    # kernel of layers without one_query_steps.
    runs = {"kv_run_pages": 17}
    run(
        decode_query_size=4,
        kernel_options=("verify_window", "one_query_steps"),
        **runs,
    )
    assert entries[-1].func.__qualname__.startswith("_with_one_query_steps")
    assert switch_calls(entries[-1]) == [
        {"decode_query_size": 4, "decode_window": 4, **runs},
        {"decode_window": 4, **runs},
    ]
    run(decode_query_size=4, kernel_options=("verify_window",), **runs)
    assert entries[-1].func is vllm_adapter.ragged_paged_attention_batched
    assert switch_calls(entries[-1]) == [
        {"decode_query_size": 4, "decode_window": 4, **runs}
    ]


@pytest.mark.cpu_test
def test_one_query_steps_switch_on_the_query_counts(monkeypatch):
    seen = {}

    def verify(q, k, v, cache, kv_lens, table, cu, dist, **kwargs):
        seen["verify"] = kwargs
        return jnp.zeros(q.shape, q.dtype), cache

    def one_query(q, k, v, cache, kv_lens, table, cu, dist, **kwargs):
        seen["one_query"] = kwargs
        seen["one_query_table"] = table.shape
        return jnp.ones(q.shape, q.dtype), cache

    monkeypatch.setattr(vllm_adapter, "ragged_paged_attention_batched", one_query)
    fn = vllm_adapter._with_one_query_steps(verify, 4)
    num_seqs = 12
    cache = jnp.zeros((10, 2, 64, 4, 128), jnp.uint8)
    table = jnp.zeros(num_seqs * 8192, jnp.int32)

    def ran_one_query(
        q_lens, decode=None, prefill=None, tokens=num_seqs, kv_len=131072
    ):
        """True if the call ran the one-query kernel. `decode` and `prefill`
        end the decode and prefill sequences of the distribution (default: the
        live sequence count)."""
        live = len(q_lens)
        lens = np.zeros(num_seqs, np.int32)
        lens[:live] = q_lens
        kv_lens = jnp.asarray(np.where(np.arange(num_seqs) < live, kv_len, 0))
        cu = jnp.asarray(np.concatenate(([0], np.cumsum(lens))), jnp.int32)
        decode = live if decode is None else decode
        prefill = live if prefill is None else prefill
        dist = jnp.asarray([decode, prefill, live], jnp.int32)
        q = jnp.zeros((tokens, 16, 256), jnp.bfloat16)
        k = jnp.zeros((tokens, 1, 256), jnp.bfloat16)
        out, _ = fn(
            q, k, k, cache, kv_lens, table, cu, dist,
            kv_layout=_LANE, vmem_limit_bytes=1 << 26,
        )  # fmt: skip
        return bool(out[0, 0, 0] == 1)

    assert ran_one_query([1] * 12)
    assert ran_one_query([1] * 5)  # padded slots carry no query
    # The one-query kernel takes the KV block of the 4-query window's block.
    assert seen["one_query"] == {
        "decode_window": 4,
        "kv_layout": _LANE,
        "vmem_limit_bytes": 1 << 26,
    }
    assert seen["verify"] == {"kv_layout": _LANE, "vmem_limit_bytes": 1 << 26}
    # The one-query call gets the table it was given.
    assert seen["one_query_table"] == (num_seqs * 8192,)
    assert ran_one_query([1] * 12, kv_len=1 << 20)
    assert not ran_one_query([4] * 3)  # verify windows
    assert not ran_one_query([1, 1, 2, 1, 1, 1])
    assert not ran_one_query([1, 0, 1])  # a live sequence without a query
    assert not ran_one_query([1] * 5, decode=4)  # a prefill sequence
    assert not ran_one_query([1] * 5, decode=4, prefill=4)  # a mixed sequence
    # A program with room for full verify windows never traces the switch.
    seen.clear()
    assert not ran_one_query([1] * 12, tokens=4 * num_seqs)
    assert "one_query" not in seen


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "section,options",
    [
        (None, ()),
        (
            {"enabled": True},
            ("verify_window", "unmasked_interior_blocks", "static_full_block_copies"),
        ),
        (
            {"enabled": True, "off": ["verify_window", "draft_one_query"]},
            ("unmasked_interior_blocks", "static_full_block_copies"),
        ),
        (
            {"enabled": True, "off": ["interior_blocks"]},
            ("verify_window", "static_full_block_copies"),
        ),
        (
            {"enabled": True, "off": ["full_block_copies"]},
            ("verify_window", "unmasked_interior_blocks"),
        ),
    ],
)
def test_kernel_options_follow_the_config(section, options):
    additional = {} if section is None else {decode_switches.SECTION: section}
    config = SimpleNamespace(additional_config=additional)
    assert vllm_adapter.kernel_options(config) == options


@pytest.mark.cpu_test
def test_build_rpa_kernel_binds_one_query_steps(monkeypatch):
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.config.attention import AttentionConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

    from vllm_torchtpu.layers.adapter.attention import (
        PallasAttentionBackendImpl,
        PallasBatchedRPAAttentionBackendImpl,
    )
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    captured = []

    class FakeOp:
        def register_fake(self, _fake_impl):
            pass

    def fake_jax_op(name, wrapped_fn, **_kwargs):
        # Other modules may register their own ops while the test imports them.
        if name.startswith("pallas::rpa_kernel"):
            captured.append(wrapped_fn)
        return FakeOp()

    monkeypatch.setattr(PallasAttentionBackendImpl, "_kernel_registry", {})
    # One mesh for every layer, as in serving: only the key tells kernels apart.
    kernel_mesh = (object(), object(), None)
    monkeypatch.setattr(
        PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(lambda _mesh, _pcp: kernel_mesh),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.attention.pallas.jax_op", fake_jax_op
    )
    mesh = SimpleNamespace(shape={"attn_dp": 1, "expert": 1, "model": 1})
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        attention_config=AttentionConfig(backend=AttentionBackendEnum.CUSTOM),
    )
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    turn_on(monkeypatch, batched_rpa_kernel_module=batched_rpa.__name__)

    def bound(
        one_query_steps, impl_cls=PallasBatchedRPAAttentionBackendImpl, entry=None
    ):
        # The flags of the config resolve when the layer is built.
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
        if one_query_steps:
            impl.add_batched_rpa_options("one_query_steps")
        with set_vllm_model_wrapper_context(mesh=mesh, vllm_config=None):
            impl._build_rpa_kernel(None, None, None)
        return captured[-1].keywords

    assert bound(False)["kernel_options"] == ()
    assert bound(True)["kernel_options"] == ("one_query_steps",)
    # Draft and target layers of one geometry get separate kernels.
    assert len(captured) == 2
    # The flags the config turns on are bound, and keyed: a layer built with
    # them gets its own kernel.
    config.additional_config[decode_switches.SECTION] = {"enabled": True}
    keywords = bound(False)
    options = vllm_adapter.kernel_options(config)
    assert set(options) == {
        "verify_window",
        "unmasked_interior_blocks",
        "static_full_block_copies",
    }
    assert keywords["kernel_options"] == options
    assert len(captured) == 3
    # A draft layer gets the config's flags and one_query_steps after them.
    assert bound(True)["kernel_options"] == (*options, "one_query_steps")
    assert len(captured) == 4
    # Entries without these options (RPA v3, and the local kernel of
    # replicated drafts) get neither.
    for impl_cls, entry in (
        (PallasAttentionBackendImpl, None),
        (PallasBatchedRPAAttentionBackendImpl, adapter._pallas_rpa_kernel_local),
    ):
        keywords = bound(True, impl_cls, entry)
        assert "kernel_options" not in keywords


@pytest.mark.cpu_test
def test_marks_only_verify_window_draft_layers():
    from vllm_torchtpu.layers.adapter.attention import (
        PallasAttentionBackendImpl,
        PallasBatchedRPAAttentionBackendImpl,
    )

    def batched(decode_query_size):
        impl = object.__new__(PallasBatchedRPAAttentionBackendImpl)
        impl.decode_query_size = decode_query_size
        # Built with the copy, before its kernel is built.
        impl._batched_rpa_module = batched_rpa.__name__
        impl.rpa_kernel = None
        impl._kernel_config_cache = {}
        return impl

    draft, one_query, target = batched(4), batched(1), batched(4)
    plain = object.__new__(PallasAttentionBackendImpl)
    layers = {
        "mtp.layers.0.self_attn.attn": SimpleNamespace(impl=draft),
        "mtp.layers.1.self_attn.attn": SimpleNamespace(impl=one_query),
        "mtp.layers.2.self_attn.attn": SimpleNamespace(impl=plain),
        "model.layers.3.self_attn.attn": SimpleNamespace(impl=target),
    }
    names = {name for name in layers if name.startswith("mtp.")}
    vllm_adapter._mark_one_query_draft_layers(layers, names)
    assert draft._batched_rpa_options == ("one_query_steps",)
    for impl in (one_query, plain, target):
        assert impl._batched_rpa_options == ()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "section,marked",
    [
        (None, False),
        ({"enabled": True}, True),
        ({"enabled": True, "off": ["draft_one_query"]}, False),
    ],
)
def test_mark_draft_layers_follows_the_draft_one_query_path(section, marked):
    from vllm_torchtpu.layers.adapter.attention import (
        PallasBatchedRPAAttentionBackendImpl,
    )

    additional = {} if section is None else {decode_switches.SECTION: section}
    config = SimpleNamespace(additional_config=additional)

    def verify_window_layer():
        impl = object.__new__(PallasBatchedRPAAttentionBackendImpl)
        impl.decode_query_size = 4
        impl._batched_rpa_module = batched_rpa.__name__
        impl.rpa_kernel = None
        impl._kernel_config_cache = {}
        return SimpleNamespace(impl=impl)

    target, draft = verify_window_layer(), verify_window_layer()
    layers = {
        "model.layers.0.self_attn.attn": target,
        "mtp.layers.0.self_attn.attn": draft,
    }
    # The package's entry point, the one the Eagle3 proposer calls.
    batched_rpa.mark_draft_layers(config, layers, {"mtp.layers.0.self_attn.attn"})
    assert ("one_query_steps" in draft.impl._batched_rpa_options) is marked
    assert target.impl._batched_rpa_options == ()
