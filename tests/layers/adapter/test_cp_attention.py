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
"""CPU tests for DCP layout propagation and kernel registry isolation.

Real TPU pass correctness is covered by test_attention_dcp_hnd.py. Here the
kernel builder and collectives are replaced so both adapter entry points and
the registry can be checked together, including reuse across layers/layouts.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.config import (
    DeviceConfig,
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.batched_rpa.configs import (
    AttentionScope,
    KVLayout,
)
from vllm_torchtpu.layers.adapter import attention, cp_attention
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)


@pytest.fixture
def cpu_vllm_config_context():
    # CPU CI does not register torch's TPU device type. These tests only
    # exercise layout propagation with CPU tensors and mocked kernels.
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield


def _impl(cls=attention.PallasBatchedRPAAttentionBackendImpl, head_size=256):
    return cls(
        num_heads=8,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8",
    )


def _config():
    return SimpleNamespace(
        model_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=2,
        ),
    )


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("compiled", [False, True])
def test_dcp_layout_survives_prebuild_forward_and_registry_reuse(
    monkeypatch, rank, compiled, cpu_vllm_config_context
):
    built, calls = [], []

    def build_op(_name, fn, raw_lse=False):
        built.append(fn)

        def kernel(_cache, query, *args):
            scope = fn.keywords["attention_scope"]
            calls.append((fn.keywords["kv_layout"], scope, query.shape))
            value = 1 if scope == AttentionScope.CACHE_ONLY else 3
            out, *lse = _pass_outputs(query, raw_lse)
            return (torch.full_like(query, value), *lse)

        return kernel

    group = SimpleNamespace(
        world_size=2,
        rank_in_group=rank,
        all_gather=lambda tensor, dim: torch.cat([tensor, tensor], dim=dim),
        reduce_scatter=lambda tensor, dim: (2 * tensor).chunk(2, dim)[rank],
    )
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", build_op)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    implementations = []
    # The third layer must reuse NHD's ops after HND has populated the registry.
    for layout in ("LBNHC", "LBHNC", "LBNHC"):
        get_current_vllm_config().cache_config.kv_cache_layout = layout
        impl = _impl()
        with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()):
            impl.initialize_kernel(layer)
        implementations.append(impl)

    # Two layouts, two scopes; shared by matching layers. With the remote-DMA
    # ops, each layout also prebuilds its cache pass returning the LSE rows,
    # and HND the one that also writes the new tokens.
    num_built = 4 + 3 * (envs.TPU_DCP_GQA_REMOTE_DMA_MAX_TOKENS > 0)
    assert len(built) == num_built
    assert (
        implementations[0].rpa_dcp_cache_kernel
        is implementations[2].rpa_dcp_cache_kernel
    )
    assert (
        implementations[0].rpa_dcp_new_kernel is implementations[2].rpa_dcp_new_kernel
    )
    assert (
        implementations[0].rpa_dcp_cache_kernel
        is not implementations[1].rpa_dcp_cache_kernel
    )
    assert (
        implementations[0].rpa_dcp_new_kernel
        is not implementations[1].rpa_dcp_new_kernel
    )

    metadata = SimpleNamespace(
        seq_lens=torch.tensor([2, 3, 4], dtype=torch.int32),
        block_tables=torch.zeros(3, 2, dtype=torch.int32),
        query_start_loc=torch.arange(4, dtype=torch.int32),
        request_distribution=torch.tensor([3, 3, 3], dtype=torch.int32),
    )
    query = torch.ones(3, 8, 256)
    key = torch.ones(3, 1, 256)
    for impl, expected_layout in zip(
        implementations,
        (
            KVLayout.HEAD_ALONG_SUBLANE,
            KVLayout.SEQ_ALONG_LANE,
            KVLayout.HEAD_ALONG_SUBLANE,
        ),
    ):
        # The per-layer layout must survive even if the current config changes.
        get_current_vllm_config().cache_config.kv_cache_layout = "LBHNC"
        forward = impl._run_dcp_forward
        if compiled:
            forward = torch.compile(forward, backend="eager", fullgraph=True)
        output = forward(layer, query, key, key, torch.empty(1), metadata)
        assert calls[-2:] == [
            (expected_layout, AttentionScope.CACHE_ONLY, (3, 16, 256)),
            (expected_layout, AttentionScope.NEW_TOKENS_ONLY, (3, 8, 256)),
        ]
        # Two cached partials (value=1, weight=1 each) and one new partial
        # (value=3, weight=1), including both production LSE merges.
        torch.testing.assert_close(output, torch.full_like(query, 5 / 3))
    assert len(built) == num_built  # Forward must reuse the prebuilt ops.
    assert all(type(fn.keywords["kv_layout"]) is KVLayout for fn in built)


def test_dcp_kernel_default_layout_reuses_explicit_nhd(monkeypatch):
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", lambda name, fn, **k: fn)
    kwargs = dict(
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        cp_group_size=2,
        cp_rank=0,
    )
    implicit = cp_attention.build_dcp_kernels(**kwargs)
    explicit = cp_attention.build_dcp_kernels(
        **kwargs, kv_layout=KVLayout.HEAD_ALONG_SUBLANE
    )
    assert all(a is b for a, b in zip(implicit, explicit))


@pytest.mark.parametrize(
    "cls,head_size",
    [
        (attention.PallasAttentionBackendImpl, 256),
        (attention.PallasBatchedRPAAttentionBackendImpl, 64),
    ],
)
def test_dcp_hnd_rejects_backends_that_allocate_nhd(
    cls, head_size, cpu_vllm_config_context
):
    get_current_vllm_config().cache_config.kv_cache_layout = "LBHNC"
    impl = _impl(cls, head_size)
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    with (
        set_vllm_model_wrapper_context(mesh=None, vllm_config=_config()),
        pytest.raises(NotImplementedError, match="DCP with HND requires"),
    ):
        impl.initialize_kernel(layer)


def test_remote_dma_ops_are_rank_dependent(monkeypatch):
    """The remote-DMA ops and the new-token KV write bake the rank's DCP index
    into their program under a name every rank shares: building them marks
    them rank-dependent, so no rank replays a peer's compiled artifact of a
    graph that calls them."""
    from vllm_torchtpu.compilation import graph_fingerprint

    names = []

    def jax_op(name, fn, **kwargs):
        names.append(name)
        return SimpleNamespace(register_fake=lambda fake: None)

    monkeypatch.setattr(graph_fingerprint, "_RANK_DEPENDENT_SCHEMA_PREFIXES", set())
    monkeypatch.setattr(cp_attention, "get_or_create_dcp_mesh", lambda: object())
    monkeypatch.setattr(cp_attention.pallas, "jax_op", jax_op)
    monkeypatch.setattr(cp_attention, "sharded_gather_heads", lambda *a: None)
    monkeypatch.setattr(cp_attention, "sharded_exchange_merge", lambda *a: None)
    cp_attention.build_dcp_remote_dma_ops.cache_clear()
    try:
        cp_attention.build_dcp_remote_dma_ops(
            3,
            8,
            cp_attention.NewTokenAttention(sm_scale=0.0625),
            KVLayout.SEQ_ALONG_LANE,
        )
    finally:
        cp_attention.build_dcp_remote_dma_ops.cache_clear()

    prefixes = ["pallas::dcp_gather_heads", "pallas::dcp_exchange_merge"]
    prefixes.append("pallas::dcp_kv_write")
    assert [n.rsplit("_", 1)[0] for n in names] == prefixes
    assert all(graph_fingerprint._schema_is_rank_dependent(n) for n in names)


def test_rpa_dcp_ops_are_rank_dependent(monkeypatch):
    """The DCP RPA passes hold the rank as a constant under per-process
    instance names: building them marks them rank-dependent too."""
    from vllm_torchtpu.compilation import graph_fingerprint

    monkeypatch.setattr(graph_fingerprint, "_RANK_DEPENDENT_SCHEMA_PREFIXES", set())
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(
        cp_attention, "_build_dcp_kernel_op", lambda name, fn, **k: name
    )
    names = cp_attention.build_dcp_kernels(
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        cp_group_size=2,
        cp_rank=1,
    )

    assert [n.rsplit("_", 1)[0] for n in names] == [
        "pallas::rpa_dcp_cache",
        "pallas::rpa_dcp_new",
    ]
    assert all(graph_fingerprint._schema_is_rank_dependent(n) for n in names)


@pytest.mark.parametrize(
    "layout,writes_in_cache_pass",
    [(KVLayout.SEQ_ALONG_LANE, True), (KVLayout.HEAD_ALONG_SUBLANE, False)],
)
def test_remote_dma_forward_writes_new_kv_once(
    monkeypatch, layout, writes_in_cache_pass
):
    """On the remote-DMA path the cache pass writes SEQ_ALONG_LANE pages
    itself (its op built with writes_new_kv) and the separate write op does not
    run; HEAD_ALONG_SUBLANE pages keep the write op and a plain cache pass."""
    cache_writes, kv_writes = [], []

    def build_op(_name, fn, raw_lse=False):
        def kernel(_cache, query, *args):
            if fn.keywords["attention_scope"] == AttentionScope.CACHE_ONLY:
                cache_writes.append(fn.keywords["writes_new_kv"])
            return _pass_outputs(query, raw_lse)

        return kernel

    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", build_op)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: object())
    monkeypatch.setattr(cp_attention, "_use_remote_dma_dcp", lambda *a: True)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)
    ops = cp_attention.DcpRemoteDmaOps(
        gather_heads=lambda q, n: torch.cat([q, q], dim=1),
        exchange_merge=lambda out, lse, reached, query, *a: torch.zeros_like(query),
        write_kv=lambda *a: kv_writes.append(a),
        attn=cp_attention.NewTokenAttention(sm_scale=0.0625),
    )
    metadata = SimpleNamespace(
        seq_lens=torch.tensor([5, 6], dtype=torch.int32),
        block_tables=torch.zeros(2, 2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
    )
    query, key = torch.ones(8, 8, 256), torch.ones(8, 1, 256)
    cp_attention.forward_with_dcp(
        layer=SimpleNamespace(),
        query=query,
        key=key,
        value=key,
        kv_cache=torch.empty(1),
        attn_metadata=metadata,
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        kv_cache_quantized_dtype=None,
        dcp_world_size=2,
        dcp_rank=0,
        kv_layout=layout,
        decode_query_size=4,
        remote_dma_ops=ops,
    )

    assert cache_writes == [writes_in_cache_pass]
    assert len(kv_writes) == (0 if writes_in_cache_pass else 1)


def _xla_forward(monkeypatch, model_tag, events):
    """forward_with_dcp on XLA's collectives, its passes, gather and merge
    recorded in `events` (the merge as the dtype its reduce-scatter takes)."""

    def build_op(_name, fn, raw_lse=False):
        def kernel(_cache, query, *args):
            scope = fn.keywords["attention_scope"]
            events.append("cache" if scope == AttentionScope.CACHE_ONLY else "new")
            return _pass_outputs(query, raw_lse)

        return kernel

    def all_gather(x, dim):
        events.append("gather")
        return torch.cat([x, x], dim=dim)

    def merge(out, lse, group, return_lse=False, rs_dtype=None, **kwargs):
        events.append(("merge", rs_dtype))
        return out[:, :8], lse[:, :8]

    monkeypatch.setattr(cp_attention.vllm_compilation_backends, "model_tag", model_tag)
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", build_op)
    monkeypatch.setattr(
        cp_attention, "get_dcp_group", lambda: SimpleNamespace(all_gather=all_gather)
    )
    monkeypatch.setattr(cp_attention, "cp_lse_ag_out_rs", merge)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)
    metadata = SimpleNamespace(
        seq_lens=torch.tensor([5, 6], dtype=torch.int32),
        block_tables=torch.zeros(2, 2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 2], dtype=torch.int32),
    )
    query = torch.ones(8, 8, 256, dtype=torch.bfloat16)
    key = torch.ones(8, 1, 256, dtype=torch.bfloat16)
    return cp_attention.forward_with_dcp(
        layer=SimpleNamespace(),
        query=query,
        key=key,
        value=key,
        kv_cache=torch.empty(1),
        attn_metadata=metadata,
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        kv_cache_quantized_dtype=None,
        dcp_world_size=2,
        dcp_rank=0,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        decode_query_size=4,
    )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("model_tag", ["backbone", "eagle_head"])
def test_xla_merge_reduce_scatters_the_backbone_in_its_output_dtype(
    monkeypatch, model_tag, enabled
):
    """TPU_DCP_RS_OUT_PRECISION rounds the backbone's weighted partials to the
    output dtype before the reduce-scatter; a draft and the flag off keep f32."""
    monkeypatch.setattr(envs, "TPU_DCP_RS_OUT_PRECISION", enabled, raising=False)
    events = []
    output = _xla_forward(monkeypatch, model_tag, events)

    bf16 = enabled and model_tag == "backbone"
    merges = [e for e in events if isinstance(e, tuple)]
    assert merges == [("merge", torch.bfloat16 if bf16 else None)]
    assert output.dtype == torch.bfloat16


@pytest.mark.parametrize("model_tag", ["backbone", "eagle_head", "backbone_rp"])
@pytest.mark.parametrize("can_branch", [True, False])
def test_remote_dma_dcp_follows_whether_the_trace_can_branch(
    monkeypatch, can_branch, model_tag
):
    """A decode-sized step takes the remote-DMA ops in the backbone and in a
    draft trace that can branch on the token count (an MTP draft's in its
    warmup), never in a draft trace that serves every bucket or in another
    module."""
    monkeypatch.setattr(cp_attention.vllm_compilation_backends, "model_tag", model_tag)
    monkeypatch.setattr(cp_attention.envs, "TPU_DCP_GQA_REMOTE_DMA_MAX_TOKENS", 128)
    monkeypatch.setattr(cp_attention, "merge_supports", lambda *a: True)
    monkeypatch.setattr(cp_attention._cp_kv_write, "supports", lambda *a: True)
    monkeypatch.setattr(cp_attention._cp_kv_write, "page_size", lambda *a: 128)
    monkeypatch.setattr(
        cp_attention.shape_variants, "can_branch_on_token_count", lambda: can_branch
    )

    def use(num_tokens):
        return cp_attention._use_remote_dma_dcp(
            num_tokens, 16, (1, 1, 1, 1), KVLayout.SEQ_ALONG_LANE, 8
        )

    draft = model_tag == "eagle_head"
    assert use(64) is (model_tag == "backbone" or (draft and can_branch))
    assert use(256) is False


@pytest.mark.parametrize("draft_knob", [True, False])
def test_remote_dma_dcp_draft_knob_leaves_the_backbone_alone(monkeypatch, draft_knob):
    """TPU_DCP_GQA_REMOTE_DMA_DRAFT=0 keeps a per-bucket draft trace on XLA's
    collectives while the backbone keeps the remote-DMA ops."""
    monkeypatch.setattr(cp_attention.envs, "TPU_DCP_GQA_REMOTE_DMA_MAX_TOKENS", 128)
    monkeypatch.setattr(cp_attention.envs, "TPU_DCP_GQA_REMOTE_DMA_DRAFT", draft_knob)
    monkeypatch.setattr(cp_attention, "merge_supports", lambda *a: True)
    monkeypatch.setattr(cp_attention._cp_kv_write, "supports", lambda *a: True)
    monkeypatch.setattr(cp_attention._cp_kv_write, "page_size", lambda *a: 128)
    monkeypatch.setattr(
        cp_attention.shape_variants, "can_branch_on_token_count", lambda: True
    )

    def use(model_tag):
        monkeypatch.setattr(
            cp_attention.vllm_compilation_backends, "model_tag", model_tag
        )
        return cp_attention._use_remote_dma_dcp(
            64, 16, (1, 1, 1, 1), KVLayout.SEQ_ALONG_LANE, 8
        )

    assert use("backbone") is True
    assert use("eagle_head") is draft_knob
    # The merge reads 16-bit LSE rows: an f32 attention keeps XLA's collectives.
    monkeypatch.setattr(cp_attention.vllm_compilation_backends, "model_tag", "backbone")
    assert not cp_attention._use_remote_dma_dcp(
        64, 16, (1, 1, 1, 1), KVLayout.SEQ_ALONG_LANE, 8, query_itemsize=4
    )


def _pass_outputs(query, raw_lse, used=0):
    """A DCP RPA pass's outputs: (output, lse [T, H]), or with raw_lse
    (output, LSE rows [T, H, 128], reached [T]) as the merge takes them."""
    if not raw_lse:
        return query + used, torch.zeros(query.shape[:2]) + used
    lse_rows = torch.zeros(*query.shape[:2], 128) + used
    return query + used, lse_rows, torch.ones(query.shape[0], dtype=torch.int32)


def _remote_dma_forward(monkeypatch, layout, events):
    """forward_with_dcp on the remote-DMA path with its ops recorded in
    `events`: a step of 3 valid tokens padded to 8."""

    def build_op(_name, fn, raw_lse=False):
        def kernel(_cache, query, *args):
            events.append(("cache", fn.keywords["writes_new_kv"]))
            return _pass_outputs(query, raw_lse)

        return kernel

    def gather_heads(q, rows):
        events.append(("gather", int(rows.item())))
        return torch.cat([q, q], dim=1)

    def exchange_merge(out, lse, reached, query, key, value, num_valid, *a):
        assert lse.shape == (*out.shape[:2], 128) and reached.shape == out.shape[:1]
        events.append(("merge", int(num_valid.item())))
        return torch.zeros_like(query)

    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", build_op)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: object())
    monkeypatch.setattr(cp_attention, "_use_remote_dma_dcp", lambda *a: True)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)
    ops = cp_attention.DcpRemoteDmaOps(
        gather_heads=gather_heads,
        exchange_merge=exchange_merge,
        write_kv=lambda *a: events.append("write"),
        attn=cp_attention.NewTokenAttention(sm_scale=0.0625),
    )
    metadata = SimpleNamespace(
        seq_lens=torch.tensor([5, 6, 1], dtype=torch.int32),
        block_tables=torch.zeros(3, 2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 3, 3], dtype=torch.int32),
        request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
    )
    query, key = torch.ones(8, 8, 256), torch.ones(8, 1, 256)
    cp_attention.forward_with_dcp(
        layer=SimpleNamespace(),
        query=query,
        key=key,
        value=key,
        kv_cache=torch.empty(1),
        attn_metadata=metadata,
        sliding_window=None,
        sm_scale=0.0625,
        logits_soft_cap=None,
        kv_cache_quantized_dtype=None,
        dcp_world_size=2,
        dcp_rank=0,
        kv_layout=layout,
        decode_query_size=4,
        remote_dma_ops=ops,
    )


@pytest.mark.parametrize(
    "layout", [KVLayout.SEQ_ALONG_LANE, KVLayout.HEAD_ALONG_SUBLANE]
)
@pytest.mark.parametrize("model_tag", ["backbone", "eagle_head"])
def test_remote_dma_forward_takes_the_step_token_count(monkeypatch, model_tag, layout):
    """Every module gathers and merges the step's token count, a step input
    (a constant bucket size would let XLA fold the gather's operands per
    rank). A draft writes the new tokens first, which keeps the first uses of
    the step's metadata in the XLA path's order; the backbone keeps its order
    and SEQ_ALONG_LANE write in the cache pass."""
    monkeypatch.setattr(cp_attention.vllm_compilation_backends, "model_tag", model_tag)
    events = []
    _remote_dma_forward(monkeypatch, layout, events)

    if model_tag == "eagle_head":
        expected = ["write", ("gather", 3), ("cache", False), ("merge", 3)]
    elif layout == KVLayout.SEQ_ALONG_LANE:
        expected = [("gather", 3), ("cache", True), ("merge", 3)]
    else:
        expected = [("gather", 3), ("cache", False), "write", ("merge", 3)]
    assert events == expected


@torch.library.custom_op("cp_attention_test::uses", mutates_args=())
def _uses(tensors: list[torch.Tensor]) -> torch.Tensor:
    """One graph node reading `tensors` in order, as a kernel op's call does."""
    return torch.zeros(())


@_uses.register_fake
def _(tensors):
    return tensors[0].new_empty(())


_LAYER = SimpleNamespace()


def _first_uses(model_tag, remote_dma, monkeypatch):
    """The compiled DCP forward's inputs in the order their first live use
    reaches them: the order vLLM's graph split gives a subgraph's inputs,
    which the bucket hand-over compares across traces."""
    monkeypatch.setattr(cp_attention.vllm_compilation_backends, "model_tag", model_tag)
    monkeypatch.setattr(cp_attention, "_use_remote_dma_dcp", lambda *a: remote_dma)

    def build_op(_name, fn, raw_lse=False):
        def kernel(*args):
            used = _uses([a for a in args if isinstance(a, torch.Tensor)])
            return _pass_outputs(args[1], raw_lse, used)

        return kernel

    group = SimpleNamespace(all_gather=lambda x, dim: torch.cat([x, x], dim=dim))
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", build_op)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        cp_attention,
        "cp_lse_ag_out_rs",
        lambda out, lse, *a, **k: (out[:, :8], lse[:, :8]),
    )
    ops = cp_attention.DcpRemoteDmaOps(
        gather_heads=lambda q, rows: torch.cat([q, q], dim=1) + _uses([q, rows]),
        exchange_merge=lambda out, lse, reached, query, *a: (
            query + _uses([out, query, *a])
        ),
        write_kv=lambda kv_cache, *a: kv_cache.add_(_uses([kv_cache, *a])),
        attn=cp_attention.NewTokenAttention(sm_scale=0.0625),
    )
    graphs = []

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    def forward(kv_cache, query, key, metadata):
        return cp_attention.forward_with_dcp(
            layer=_LAYER,
            query=2 * query,
            key=2 * key,
            value=3 * key,
            kv_cache=kv_cache,
            attn_metadata=metadata,
            sliding_window=None,
            sm_scale=0.0625,
            logits_soft_cap=None,
            kv_cache_quantized_dtype=None,
            dcp_world_size=2,
            dcp_rank=0,
            kv_layout=KVLayout.SEQ_ALONG_LANE,
            decode_query_size=4,
            remote_dma_ops=ops,
        )

    metadata = SimpleNamespace(
        seq_lens=torch.tensor([5, 6, 1], dtype=torch.int32),
        block_tables=torch.zeros(6, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 3, 3], dtype=torch.int32),
        request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
    )
    torch._dynamo.reset()
    compiled = torch.compile(forward, backend=backend, fullgraph=True)
    compiled(torch.zeros(4), torch.ones(8, 8, 256), torch.ones(8, 1, 256), metadata)
    order = []
    for node in graphs[0].graph.nodes:
        for arg in node.all_input_nodes:
            if arg.op == "placeholder" and arg.name not in order:
                order.append(arg.name)
    return order


def test_remote_dma_forward_keeps_the_xla_input_order_in_a_draft(monkeypatch):
    """An MTP draft's remote-DMA trace first uses the step's metadata in the
    order its XLA-path trace does, so their buckets can be handed over; the
    backbone's remote path, whose metadata are earlier layers' inputs anyway,
    reads the token count first."""
    xla = _first_uses("eagle_head", False, monkeypatch)

    assert _first_uses("eagle_head", True, monkeypatch) == xla
    assert _first_uses("backbone", True, monkeypatch) != xla


@pytest.mark.parametrize("weight_in_rs_dtype", [False, True])
def test_merge_weights_in_the_reduce_scatter_dtype(weight_in_rs_dtype):
    """With weight_in_rs_dtype the partials are weighted in rs_dtype (no f32
    copy of them) and reach the reduce-scatter in it; a zero-weight NaN row
    still contributes zeros."""
    from vllm_torchtpu.distributed.dcp_comm import cp_lse_ag_out_rs

    out = torch.tensor([[[1.5, -3.0], [2.0, 0.25]], [[float("nan")] * 2] * 2])
    out = out.to(torch.bfloat16)  # [T=2, H*group=2, D=2]
    lse = torch.tensor([[0.0, 1.0], [float("-inf")] * 2])
    peer_lse = torch.tensor([[0.5, 1.0], [0.0, 0.0]])
    seen = []

    def reduce_scatter(tensor, dim):
        seen.append(tensor)
        return tensor.narrow(dim, 0, 1)

    group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        all_gather=lambda t, dim: torch.cat([t, peer_lse[None]], dim=dim),
        reduce_scatter=reduce_scatter,
    )
    merged = cp_lse_ag_out_rs(
        out,
        lse,
        group,
        rs_dtype=torch.bfloat16,
        weight_in_rs_dtype=weight_in_rs_dtype,
    )

    (sent,) = seen
    weight = torch.exp(lse - torch.logaddexp(lse, peer_lse)).unsqueeze(-1)
    if weight_in_rs_dtype:
        expected = out * weight.to(torch.bfloat16)
    else:
        expected = (out.float() * weight).to(torch.bfloat16)
    expected[1] = 0
    assert sent.dtype == merged.dtype == torch.bfloat16
    torch.testing.assert_close(sent, expected, rtol=0, atol=0)
