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
"""Input contracts: history rows, persistent slots and native pages differ."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from tests.models.qwen4_exp.experimental.qwen38_test_utils import (
    pin_plan,
    q4exp_text_config,
)
from vllm_torchtpu.models.qwen4_exp.experimental.inputs import (
    Qwen4ExpAdapter,
    dummy_query_lengths,
    ngram_context_from_store,
)
from vllm_torchtpu.runner.model_adapters import ModelInputSnapshot, select_model_adapter


@pytest.fixture(autouse=True)
def _plan_off(monkeypatch):
    # Disaggregated input preparation: eager, from the whole device token
    # store (no fused program, no host n-gram window).
    return pin_plan(monkeypatch)


def _h2d_staging():
    """Runner fields `stage_h2d_upload` appends the uploaded host tensors to."""
    return {"_unfenced_h2d_sources": [], "_registered_h2d_sources": set()}


@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("qsa_index", [0, 3])
@pytest.mark.parametrize("pooled", [False, True])
def test_reordered_history_slots_and_group_tables_are_independent(
    monkeypatch, offload, qsa_index, pooled
):
    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", str(int(pooled)))
    store = torch.tensor(
        [[90, 91, 92, 93], [20, 21, 22, 23], [30, 31, 32, 33]], dtype=torch.int32
    )
    ctx = NS(
        query_start_loc=torch.tensor([0, 1, 4, 4], dtype=torch.int32),
        seq_lens=torch.tensor([4, 4, 0], dtype=torch.int32),
        mamba_state_indices=torch.tensor([7, 2, 0], dtype=torch.int32),
    )
    runner = NS(device="cpu", _attn_metadata_builder_ctx=ctx, **_h2d_staging())
    runner.model_config = NS(hf_text_config=q4exp_text_config())
    runner.cache_config = NS(block_size=128)
    runner.model_config.hf_text_config.layer_types[qsa_index] = "full_attention"
    adapter = Qwen4ExpAdapter(runner)
    device_ids = torch.tensor([999, 21, 22, 23, 0, 0, 0, 0], dtype=torch.int32)
    raw = torch.zeros((8, 2560), dtype=torch.int16)
    metadata = {
        f"model.layers.{qsa_index}.self_attn": NS(
            block_tables=torch.tensor([11, 12, 21, 22, 0, 0])
        ),
        f"model.layers.{qsa_index}.self_attn.compressed_k": NS(
            block_tables=torch.tensor([31, 32, 41, 42, 0, 0])
        ),
    }
    actual = adapter.prepare_inputs(
        ModelInputSnapshot(
            token_store=store,
            row_start=0,
            num_requests=2,
            num_tokens_padded=8,
            attention_metadata=metadata,
            input_ids=device_ids,
        )
    )
    assert actual["ngram_context"].tolist() == [
        [91, 92],
        [248044, 20],
        [248044, 248044],
    ]
    assert actual["state_slots"].tolist() == ([0, 1, -1] if pooled else [7, 2, -1])
    assert actual["main_block_table"].tolist()[0] == [11, 12]
    assert actual["compressed_block_table"].tolist()[0] == [31, 32]
    assert actual["valid_tokens"].tolist() == [True] * 4 + [False] * 4
    assert actual["query_start_loc"] is ctx.query_start_loc
    assert "ple_raw_embeddings" not in actual
    # The model owns lookup. Async sampling can leave the current CPU slot
    # stale, so the boundary must consume substituted device IDs and the
    # committed history, not reconstruct the current token from the store.
    from vllm_torchtpu.models.qwen4_exp.experimental.model import Qwen4ExpBackbone

    hidden = torch.zeros((8, 2))
    lookup = Mock(return_value=raw)
    layer = Mock(return_value=hidden, ple=NS(lookup_for_model=lookup))
    backbone = NS(
        host_ple_index=0 if offload else None,
        layers=[layer],
        hc_count=1,
        embed_tokens=Mock(return_value=hidden),
        hyper_connection_mixer=NS(mix=lambda hidden: (hidden, None)),
        emit_mtp_hidden=False,
    )
    Qwen4ExpBackbone.forward(
        backbone, device_ids, torch.zeros_like(device_ids), **actual
    )
    if offload:
        args = lookup.call_args.args
        assert args[0].input_ids is device_ids
        assert args[0].query_start_loc is ctx.query_start_loc
        assert args[0].ngram_context is actual["ngram_context"]
        assert args[1].tolist() == [4]
        assert layer.call_args.args[-1] is raw
    else:
        lookup.assert_not_called()
        assert layer.call_args.args[-1] is None


@pytest.mark.parametrize(
    "tokens,rows,limit",
    [
        (128, 8, 1),
        (128, 8, 8),
        (1, 8, 8),
        (8, 8, 8),
        (128, 64, 64),
        (128, 128, 128),
        (128, 256, 256),
    ],
)
def test_dummy_geometry_exercises_every_token(tokens, rows, limit):
    lengths = dummy_query_lengths(tokens, rows, limit)
    assert len(lengths) == rows
    assert sum(lengths) == tokens
    assert sum(x > 0 for x in lengths) <= limit
    assert (
        lengths
        == sorted(lengths[: min(tokens, rows, limit)])
        + lengths[min(tokens, rows, limit) :]
    )


def test_reset_history_does_not_read_recycled_row():
    store = torch.tensor([[199, 198, 197], [42, 248044, 43]], dtype=torch.int32)
    history = ngram_context_from_store(
        store,
        torch.tensor([1, 0]),
        torch.tensor([3, 0]),
        eos_token_id=248044,
        ngram_size=3,
    )
    assert history.tolist() == [[248044, 43], [248044, 248044]]


def test_old_model_has_no_adapter():
    assert (
        select_model_adapter(NS(model_config=NS(architecture="Qwen3ForCausalLM")))
        is None
    )


@pytest.mark.parametrize("dp_vocab", [False, True])
@pytest.mark.parametrize("tp", [1, 2])
def test_profile_binds_state_and_uses_serving_dtypes_and_full_work(
    monkeypatch, tp, dp_vocab
):
    from contextlib import nullcontext
    from types import MethodType

    from vllm_torchtpu.layers.adapter import token_padding
    from vllm_torchtpu.megakernel.adapter import is_suppressed
    from vllm_torchtpu.models.qwen4_exp.experimental import inputs
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    # This fixture supplies native owners; the pooled scratch sizing is
    # covered by test_pooled_dummy_run_sizes_the_scratch_pool_for_the_prefix.
    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "0")
    captured = {}
    logits = Mock(return_value=torch.zeros((8, 1)))

    def context(metadata, *args, **kwargs):
        captured["metadata"] = metadata
        captured["context_kwargs"] = kwargs
        return nullcontext()

    def forward(input_ids, positions, inputs_embeds, intermediate_tensors, kwargs):
        captured.update(input_ids=input_ids, positions=positions, model_kwargs=kwargs)
        # Dummy and idle forwards run the stock model, never the megakernel.
        captured.setdefault("suppressed", []).append(is_suppressed(runner))
        return torch.zeros((128, 2560)), None

    monkeypatch.setattr(inputs, "set_forward_context", context)
    monkeypatch.setattr(
        inputs, "set_vllm_model_wrapper_context", lambda **kw: nullcontext()
    )
    monkeypatch.setattr(inputs, "synchronize_tensors", lambda tensor: None)
    runner = NS(
        device="cpu",
        **_h2d_staging(),
        parallel_config=NS(tensor_parallel_size=tp),
        scheduler_config=NS(max_num_seqs=1),
        input_batch=NS(
            num_reqs=0, token_ids_cpu_tensor=torch.zeros((8, 4096), dtype=torch.int32)
        ),
        max_model_len=4096,
        vllm_config=NS(),
        mesh=None,
        _dp_num_tokens_across_dp=lambda n: torch.full((8,), n, dtype=torch.int32),
        _forward_model_with_kwargs=forward,
        compute_selected_logits=logits,
        max_num_reqs=64,
        _dp_vocab_logits=dp_vocab,
        _dp_step_max_reqs=20,
        _token_padding_state=token_padding.TokenPaddingState.create(
            128, "cpu", use_device_qsl_mask=True
        ),
    )
    # The generic runner's row rules, so the idle step's logits rows are the
    # ones `TPUModelRunner._dummy_run` uses.
    for name in ("_prompt_logprob_rows_per_call", "_dp_vocab_logits_rows"):
        setattr(runner, name, MethodType(getattr(TPUModelRunner, name), runner))
    runner.model_config = NS(hf_text_config=q4exp_text_config())
    runner.cache_config = NS(block_size=128)
    adapter = Qwen4ExpAdapter(runner)
    allocations = []
    adapter.cache = NS(
        allocate=lambda: allocations.append(True),
        pages=44,
        specs={"gdn": None, "qsa": None, "ple": None},
    )
    adapter.dummy_run(128, 8)
    kwargs = captured["model_kwargs"]
    warmup_is_padding = captured["context_kwargs"]["is_padding"]
    assert isinstance(warmup_is_padding, torch.Tensor)
    assert warmup_is_padding.shape == (128,)
    assert warmup_is_padding.dtype == torch.bool
    assert not warmup_is_padding.any()
    assert allocations == [True]
    assert captured["positions"].dtype == torch.int32
    assert captured["input_ids"].dtype == torch.int32
    assert kwargs["valid_tokens"].sum().item() == 128
    assert kwargs["query_start_loc"].tolist() == [0] + [128] * 8
    assert captured["metadata"]["gdn"].query_start_loc is kwargs["query_start_loc"]
    assert captured["metadata"]["ple"].seq_lens.tolist() == [128] + [0] * 7
    assert kwargs["state_slots"].tolist() == [1] + [-1] * 7
    assert kwargs["main_block_table"].max().item() == 1
    assert adapter.token_store.shape == (8, 4096)
    assert kwargs["ngram_context"].tolist() == [[248044, 248044]] * 8
    assert "ple_raw_embeddings" not in kwargs
    logits.assert_not_called()
    runner.input_batch.num_reqs = 1
    with pytest.raises(AssertionError, match="no live requests"):
        adapter.dummy_run(128, 8)
    # An idle DP may still own active requests and serve remote embedding/
    # expert work. Its synthetic step must neither rebind owners nor replace
    # the history snapshot; explicit physical counts avoid another CPU sync.
    before = adapter.token_store
    before.fill_(123)
    adapter.cache.allocate = lambda: pytest.fail("idle must not allocate/rebind cache")
    adapter.dummy_run(128, 8, dp_lockstep=True)
    idle_is_padding = captured["context_kwargs"]["is_padding"]
    assert isinstance(idle_is_padding, torch.Tensor)
    assert idle_is_padding.shape == (128,)
    assert idle_is_padding.dtype == torch.bool
    assert idle_is_padding.all()
    # An idle DP engine issues the logits call of `TPUModelRunner._dummy_run`
    # at any TP size: busy engines wait on its LM-head (TP) or vocab (DP)
    # collectives. Its rows are the DP-wide bucket under vocab-parallel
    # logits, else the precompiled prompt rows of the token bucket, not the
    # dummy's request count (8).
    logits.assert_called_once()
    hidden, indices = logits.call_args.args
    assert hidden.shape == (128, 2560)
    rows = 32 if dp_vocab else 64  # buckets of 20 DP-wide rows / 64 tokens
    assert indices.shape == (rows,) and indices.dtype == torch.int32
    assert not indices.any()
    assert adapter.token_store is before
    assert (adapter.token_store == 123).all()
    kwargs = captured["model_kwargs"]
    md = captured["metadata"]["gdn"]
    assert not kwargs["valid_tokens"].any()
    assert kwargs["state_slots"].tolist() == [-1] * 8
    assert kwargs["ngram_context"].tolist() == [[248044, 248044]] * 8
    assert "ple_raw_embeddings" not in kwargs
    for value in (
        kwargs["query_start_loc"],
        kwargs["context_lens"],
        kwargs["main_block_table"],
        kwargs["compressed_block_table"],
        md.seq_lens,
        md.request_distribution,
        md.mamba_state_indices,
    ):
        assert not value.any()
    assert captured["context_kwargs"]["num_tokens_across_dp"].tolist() == [128] * 8
    assert captured["suppressed"] == [True, True]
    assert not is_suppressed(runner)


def test_async_history_reads_committed_prefix_after_reorder_and_row_reuse():
    # The runner substitutes the pending token at context on device. PLE's
    # history must stop BEFORE that slot, whose CPU value is still -1.
    host = torch.tensor(
        [[11, 12, 13, -1, 99], [21, 22, -1, 98, 97], [91, 92, 93, 94, 95]],
        dtype=torch.int32,
    )
    order = torch.tensor([1, 2, 0])
    runner = NS(
        device="cpu",
        input_batch=NS(token_ids_cpu_tensor=host[order]),
        **_h2d_staging(),
    )
    runner.model_config = NS(hf_text_config=q4exp_text_config())
    runner.cache_config = NS(block_size=128)
    adapter = Qwen4ExpAdapter(runner)
    snapshot = adapter.begin_step().clone()
    context = torch.tensor([2, 0, 3])
    history = ngram_context_from_store(
        snapshot, torch.arange(3), context, eos_token_id=248044, ngram_size=3
    )
    assert history.tolist() == [[21, 22], [248044, 248044], [12, 13]]
    # End-of-step host commit followed by the next optimistic placeholder.
    # The prior sample now belongs to history, irrespective of row order.
    runner.input_batch.token_ids_cpu_tensor[0, 2:4] = torch.tensor([23, -1])
    runner.input_batch.token_ids_cpu_tensor[2, 3:5] = torch.tensor([14, -1])
    next_snapshot = adapter.begin_step().clone()
    next_history = ngram_context_from_store(
        next_snapshot,
        torch.arange(3),
        torch.tensor([3, 0, 4]),
        eos_token_id=248044,
        ngram_size=3,
    )
    assert next_history.tolist() == [[22, 23], [248044, 248044], [13, 14]]
    assert (
        ngram_context_from_store(
            snapshot, torch.arange(3), context, eos_token_id=248044, ngram_size=3
        ).tolist()
        == history.tolist()
    )


def test_ngram_history_uses_configured_width_and_eos():
    store = torch.tensor([[11, 12, 13, 14]], dtype=torch.int32)
    history = ngram_context_from_store(
        store, torch.tensor([0, 0]), torch.tensor([1, 4]), eos_token_id=7, ngram_size=4
    )
    assert history.tolist() == [[7, 7, 11], [12, 13, 14]]


@pytest.mark.parametrize("spec", [0, 3])
def test_ngram_window_matches_full_store(spec):
    """VLLM_TPU_QWEN4_NGRAM_WINDOW: the per-row host window (width spec + ngram - 1
    before the host
    context) gives the full-store n-gram context for every device context the async
    rejection
    correction can produce (host context minus 0..spec), incl. contexts shorter than the
    n-gram;
    a window one token too narrow is caught."""
    import numpy as np

    from vllm_torchtpu.models.qwen4_exp.experimental.inputs import (
        ngram_context_from_window,
        ngram_window_from_host,
    )

    ngram, eos, rows, n, start = 4, 7, 6, 4, 1
    rng = np.random.default_rng(spec)
    store = rng.integers(100, 999, (8, 64)).astype(np.int32)
    host_ctx = np.array([0, 0, 1, 2, 30, 63, 5, 9], dtype=np.int64)
    width = spec + ngram - 1
    window = torch.from_numpy(
        ngram_window_from_host(store, host_ctx, start, n, rows, width, eos)
    )
    row_ids = torch.arange(rows, dtype=torch.int64) + start
    for r in range(spec + 1):
        dev_ctx = torch.zeros(rows, dtype=torch.int64)
        dev_ctx[:n] = torch.from_numpy(np.maximum(host_ctx[start : start + n] - r, 0))
        ref = ngram_context_from_store(
            torch.from_numpy(store), row_ids, dev_ctx, eos, ngram
        )
        got = ngram_context_from_window(window, dev_ctx, eos, ngram)
        assert torch.equal(got[:n], ref[:n]), (r, got[:n], ref[:n])
    if spec:
        narrow = torch.from_numpy(
            ngram_window_from_host(store, host_ctx, start, n, rows, width - 1, eos)
        )
        dev_ctx = torch.zeros(rows, dtype=torch.int64)
        dev_ctx[:n] = torch.from_numpy(
            np.maximum(host_ctx[start : start + n] - spec, 0)
        )
        ref = ngram_context_from_store(
            torch.from_numpy(store), row_ids, dev_ctx, eos, ngram
        )
        assert not torch.equal(
            ngram_context_from_window(narrow, dev_ctx, eos, ngram)[:n], ref[:n]
        )


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("window", ["0", "1"])
@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("spec", [0, 3])
def test_fused_prepare_inputs_matches_eager(
    monkeypatch, spec, pooled, window, functional
):
    """VLLM_TPU_QWEN4_FUSED_PREP: the one-program input preparation returns the
    eager path's kwargs and leaves the same speculative records, step after step,
    as requests move rows and drop out (FUSED_PREP_FUNCTIONAL: by returning the
    record instead of updating it in place). The program runs as Dynamo traces
    it (`fullgraph=True`, as `tpu_compile` compiles it), and the later steps'
    chunks start past row 0 (`row_start` 2 and 1, an earlier chunk's requests
    first)."""
    import numpy as np

    from vllm_torchtpu.models.qwen4_exp.experimental import inputs as inputs_mod

    rows, max_reqs, max_len, num_tokens = 4, 6, 64, 16
    rng = np.random.default_rng(spec * 10 + pooled)

    def make():
        runner = NS(device="cpu", max_num_reqs=max_reqs, **_h2d_staging())
        runner.model_config = NS(hf_text_config=q4exp_text_config())
        runner.cache_config = NS(block_size=128)
        runner.input_batch = NS(
            token_ids_cpu_tensor=torch.from_numpy(
                rng.integers(100, 999, (max_reqs, max_len)).astype(np.int32)
            ),
            num_computed_tokens_cpu=np.zeros(max_reqs, dtype=np.int64),
            req_ids=[],
        )
        adapter = Qwen4ExpAdapter(runner)
        adapter.pooled = pooled
        adapter.spec_window = spec + 1 if spec else 0
        return runner, adapter

    r_eager, a_eager = make()
    r_fused, a_fused = make()
    r_fused.input_batch.token_ids_cpu_tensor.copy_(
        r_eager.input_batch.token_ids_cpu_tensor
    )
    features = pin_plan(
        monkeypatch,
        VLLM_TPU_QWEN4_NGRAM_WINDOW=window,
        VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL=functional,
    )
    # Each case traces afresh: the parametrized cases' shapes would pass
    # Dynamo's per-function recompile limit.
    torch._dynamo.reset()
    traced = torch.compile(
        inputs_mod.fused_step_inputs, backend="eager", fullgraph=True, dynamic=False
    )
    monkeypatch.setattr(a_fused, "_fused_fn", lambda: traced)
    attention = f"{a_eager.attention_prefix}.self_attn"
    main = torch.arange(rows * 3).reshape(rows, 3)
    compressed = torch.arange(rows * 2).reshape(rows, 2)
    tables = {
        a_eager._main_owner(attention): NS(block_tables=main),
        a_eager._compressed_owner(attention): NS(block_tables=compressed),
    }
    for step, (row_start, req_ids, lengths) in enumerate(
        [
            (0, ["a", "b", "c"], [4, 1, 4]),
            (2, ["c", "a"], [4, 4]),
            (1, ["c", "d", "a"], [1, 4, 4]),
        ]
    ):
        n = len(req_ids)
        batch_ids = ["p0", "p1"][:row_start] + req_ids
        ctx_lens = rng.integers(5, max_len - 8, n)
        starts = torch.zeros(rows + 1, dtype=torch.int32)
        starts[1 : n + 1] = torch.tensor(np.cumsum(lengths), dtype=torch.int32)
        starts[n + 1 :] = starts[n]
        seq_lens = torch.zeros(rows, dtype=torch.int32)
        seq_lens[:n] = torch.tensor(ctx_lens + np.array(lengths), dtype=torch.int32)
        ids = torch.from_numpy(rng.integers(100, 999, num_tokens).astype(np.int32))
        outs = []
        for runner, adapter, fused in (
            (r_eager, a_eager, False),
            (r_fused, a_fused, True),
        ):
            features["VLLM_TPU_QWEN4_FUSED_PREP"] = fused
            runner.input_batch.req_ids = batch_ids
            runner.input_batch.num_computed_tokens_cpu[row_start : row_start + n] = (
                ctx_lens
            )
            runner._attn_metadata_builder_ctx = NS(
                query_start_loc=starts,
                seq_lens=seq_lens,
                mamba_state_indices=torch.tensor([5, 3, 1, 0], dtype=torch.int32),
            )
            store = adapter.begin_step()
            outs.append(
                adapter.prepare_inputs(
                    ModelInputSnapshot(
                        token_store=store,
                        row_start=row_start,
                        num_requests=n,
                        num_tokens_padded=num_tokens,
                        attention_metadata=tables,
                        input_ids=ids,
                    )
                )
            )
        eager, fused = outs
        assert eager.keys() == fused.keys()
        for key in eager:
            assert torch.equal(eager[key], fused[key]), (step, key)
        if spec:
            for got, ref in zip(a_fused._recent[1], a_eager._recent[1]):
                assert torch.equal(got, ref), step


def _bare_adapter(monkeypatch, *, pooled, spec=0, **runner_attrs):
    """A Qwen4ExpAdapter on a stub runner; `pooled` set after construction."""
    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "0")
    runner = NS(
        device="cpu",
        model_config=NS(hf_text_config=q4exp_text_config()),
        cache_config=NS(block_size=128),
        vllm_config=NS(
            speculative_config=NS(num_speculative_tokens=spec) if spec else None
        ),
        **runner_attrs,
    )
    adapter = Qwen4ExpAdapter(runner)
    adapter.pooled = pooled
    return adapter


def test_kv_cache_memory_budget_is_the_pool_budget_only_under_hbm_sizing(
    monkeypatch,
):
    native = _bare_adapter(monkeypatch, pooled=False)
    native.cache = NS(hbm_sizing=True, memory_budget=lambda: 123)
    assert native.kv_cache_memory_budget() is None
    pooled = _bare_adapter(monkeypatch, pooled=True)
    assert pooled.kv_cache_memory_budget() is None  # before bind_model
    pooled.cache = NS(hbm_sizing=False, memory_budget=lambda: 123)
    assert pooled.kv_cache_memory_budget() is None
    pooled.cache = NS(hbm_sizing=True, memory_budget=lambda: 123)
    assert pooled.kv_cache_memory_budget() == 123


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("padding_mask", [False, True])
def test_bind_model_builds_the_cache_and_arms_the_fused_decode(
    monkeypatch, _plan_off, pooled, padding_mask
):
    from vllm_torchtpu.models.qwen4_exp.experimental import (
        inputs,
        moe_decode,
        pooled_cache,
    )

    _plan_off["FUSED_MOE_DECODE_KERNEL_PADDING_MASK"] = padding_mask
    built, armed = [], []
    monkeypatch.setattr(
        inputs, "Qwen4ExpCache", lambda r, m: built.append(("native", r, m)) or "N"
    )
    monkeypatch.setattr(
        pooled_cache,
        "Qwen4ExpPooledCache",
        lambda r, m: built.append(("pooled", r, m)) or "P",
    )
    monkeypatch.setattr(
        moe_decode, "arm_model", lambda m, what, **kw: armed.append((m, what, kw))
    )
    adapter = _bare_adapter(monkeypatch, pooled=pooled)
    model = object()
    adapter.bind_model(model)
    kind = "pooled" if pooled else "native"
    assert built == [(kind, adapter.runner, model)]
    assert adapter.cache == ("P" if pooled else "N")
    assert armed == [(model, "target model", {"padding_mask": padding_mask})]


def test_load_model_arms_the_target_before_the_padding_state(monkeypatch):
    """Through the real `TPUModelRunner.load_model` with the agentx-c32
    profile: `bind_model` arms the target model before the
    TPU_MOE_SKIP_PADDED_TOKENS padding state exists, so the fused decode
    declines FUSED_MOE_DECODE_KERNEL_PADDING_MASK, as the served reference
    does (its `arm_runner_models` also runs before `TokenPaddingState.create`).
    """
    import contextlib

    from vllm_torchtpu import model_loader_patches, rope_in_graph_flag
    from vllm_torchtpu.layers.adapter import (
        dp_vocab_parallel,
        expert_placement,
        moe_skip_policy,
        token_padding,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental import (
        inputs,
        moe_decode,
        profiles,
    )
    from vllm_torchtpu.runner import distributed_sampling, tpu_runner

    pin_plan(
        monkeypatch,
        {slot: picks[0] for slot, picks in profiles.PROFILES["agentx-c32"].items()},
    )
    assert moe_decode.plan.value("FUSED_MOE_DECODE_KERNEL_PADDING_MASK")
    assert moe_decode.plan.value("TPU_MOE_SKIP_PADDED_TOKENS")
    assert moe_decode.plan.value("FUSED_MOE_DECODE_KERNEL_FOLD") != "off"
    monkeypatch.setattr(token_padding, "_padding_state", None)
    model = torch.nn.Linear(1, 1)
    armed = []

    def arm_model(m, what, padding_mask=False):
        state = token_padding._padding_state
        armed.append((what, padding_mask, state, moe_decode._padding_mask_declined()))

    monkeypatch.setattr(moe_decode, "arm_model", arm_model)
    monkeypatch.setattr(inputs, "Qwen4ExpCache", lambda r, m: "cache")
    adapter = _bare_adapter(monkeypatch, pooled=False)
    adapter.on_load = lambda runner: None
    nullctx = lambda *a, **k: contextlib.nullcontext()  # noqa: E731
    real_device = torch.device
    monkeypatch.setattr(
        tpu_runner.torch,
        "device",
        lambda dev, *a, **k: real_device("cpu" if dev == "tpu" else dev, *a, **k),
    )
    monkeypatch.setattr(tpu_runner, "select_model_adapter", lambda runner: adapter)
    monkeypatch.setattr(tpu_runner, "get_tpu_quantization_config", lambda cfg: None)
    monkeypatch.setattr(tpu_runner, "set_vllm_model_wrapper_context", nullctx)
    monkeypatch.setattr(tpu_runner, "set_current_vllm_config", nullctx)
    monkeypatch.setattr(moe_skip_policy, "bf16_policy_scope", nullctx)
    monkeypatch.setattr(expert_placement, "reset_model_state", lambda: None)
    monkeypatch.setattr(expert_placement, "check_routers_permuted", lambda: None)
    monkeypatch.setattr(
        tpu_runner, "get_model_loader", lambda cfg: NS(load_model=lambda **kw: model)
    )
    monkeypatch.setattr(tpu_runner, "validate_online_fp8", lambda *a: None)
    monkeypatch.setattr(
        dp_vocab_parallel, "check_layers_sharded_over_dp", lambda m: False
    )
    monkeypatch.setattr(
        distributed_sampling, "get_vocab_parallel_sampling_config", lambda c: None
    )
    monkeypatch.setattr(rope_in_graph_flag, "in_graph_enabled", lambda c: False)
    monkeypatch.setattr(
        model_loader_patches, "evict_loaded_weights_page_cache", lambda: None
    )
    for flag in (
        "TPU_ROPE_CACHE_TRUNCATE",
        "TPU_ROPE_CACHE_ROW_MAJOR",
        "TPU_MOE_HASH_TABLE_ROW_MAJOR",
        "FUSED_MOE_DECODE_KERNEL",
        "USE_MOE_TP_DECODE_KERNEL",
    ):
        monkeypatch.setattr(tpu_runner.envs, flag, False)
    # The served recipe sets it; the shared runner reads it for the state.
    monkeypatch.setattr(tpu_runner.envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    runner = NS(
        model_config=NS(architecture="Qwen4ExpForCausalLM", quantization=None),
        kv_cache_manager=NS(),
        device_config=NS(),
        vllm_config=NS(
            parallel_config=NS(use_sequence_parallel_moe=False),
            additional_config={},
        ),
        load_config=None,
        mesh=None,
        lora_config=None,
        parallel_config=NS(pipeline_parallel_size=1),
        is_pooling_model=True,
        max_num_tokens=8,
        drafter=None,
        _pp_is_last=True,
        _is_async_drafter=False,
        _two_slot_ckpts=False,
        _check_model_adapter_support=lambda: None,
        _resolve_bf16_moe_skip_policy=lambda: NS(enabled=False),
        _prompt_logprobs_unsupported_reason=lambda: None,
        _resolve_static_pooler=lambda: None,
        _init_token_lookback=lambda: None,
        _initialize_pallas_kernels=lambda: None,
        _install_model_all_reduce=lambda: None,
        _arm_hier_reduce_scatter=lambda: None,
        _update_num_xla_graphs=lambda case: None,
    )
    tpu_runner.TPUModelRunner.load_model(runner)
    assert adapter.cache == "cache"
    assert armed == [
        (
            "target model",
            True,
            None,
            "needs TPU_MOE_SKIP_PADDED_TOKENS=1 (the real-row count is its mask's)",
        )
    ]
    # The state exists once load_model returns: it was created after arming.
    assert token_padding._padding_state is runner._token_padding_state is not None


@pytest.mark.parametrize("pooled", [False, True])
def test_bind_draft_names_the_mtp_qsa_groups_and_arms_the_draft(monkeypatch, pooled):
    from vllm_torchtpu.models.qwen4_exp.experimental import inputs, moe_decode

    armed, bound = [], []
    monkeypatch.setattr(
        moe_decode, "arm_model", lambda m, what, **kw: armed.append((m, what))
    )
    monkeypatch.setattr(
        inputs, "mtp_layer_prefixes", lambda cfg: ["model.mtp.0", "model.mtp.1"]
    )
    adapter = _bare_adapter(monkeypatch, pooled=pooled)
    adapter.cache = NS(
        layout=NS(compressed_owner=lambda a: ("model.layers.3.self_attn", 7)),
        bind_draft=lambda: bound.append(True),
    )
    draft = torch.nn.Linear(2, 2)
    names = {"model.mtp.0.self_attn"}
    adapter.bind_draft(NS(_draft_attn_layer_names=names, draft_model=draft))
    # Only the MTP layer the proposer found gets its QSA groups; packed pools
    # name the compressed keys' owner group.
    owner = (
        "model.layers.3.self_attn" if pooled else "model.mtp.0.self_attn.compressed_k"
    )
    assert names == {
        "model.mtp.0.self_attn",
        "model.mtp.0.self_attn.raw_ring",
        owner,
    }
    assert bound == ([True] if pooled else [])
    assert armed == [(draft, "draft model")]
    # A drafter without attention names or a module draft is left alone.
    armed.clear()
    adapter.bind_draft(NS(draft_model=None))
    assert armed == []


@pytest.mark.parametrize(
    "pooled, functional", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("spec", [0, 3])
def test_precompile_fused_inputs_sweeps_rows_and_token_buckets(
    monkeypatch, _plan_off, window, spec, pooled, functional
):
    """Warmup calls the program with the operands and static args that
    `prepare_inputs` passes: pooled steps send `starts` (rows + 1) as the
    state slots, and `pooled` / `functional` match the served step."""
    from vllm_torchtpu.models.qwen4_exp.experimental import inputs

    _plan_off["VLLM_TPU_QWEN4_FUSED_PREP"] = False
    _plan_off["VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL"] = functional
    monkeypatch.setattr(inputs, "_ngram_window", lambda: window)
    monkeypatch.setattr(inputs, "synchronize_tensors", lambda out: None)
    adapter = _bare_adapter(
        monkeypatch,
        pooled=pooled,
        spec=spec,
        max_num_reqs=4,
        input_batch=NS(token_ids_cpu_tensor=torch.zeros((6, 64), dtype=torch.int32)),
    )
    calls = []

    def fused(starts, seq_lens, slots, store, scalars, prev, cur, ids, **kw):
        assert torch.is_grad_enabled() is False
        calls.append(
            (
                starts.shape[0] - 1,
                ids.shape[0],
                tuple(store.shape),
                scalars.tolist()[:2],
                tuple(scalars.shape),
                prev is None,
                kw["window"],
                kw["spec_window"],
                tuple(slots.shape),
                slots is starts,
                kw["pooled"],
                kw["functional"],
            )
        )
        return (ids,) * 4

    adapter._fused = fused
    adapter.precompile_fused_inputs([8, 16], [0, 2, 2, 1])
    assert calls == []  # VLLM_TPU_QWEN4_FUSED_PREP off: nothing compiles
    _plan_off["VLLM_TPU_QWEN4_FUSED_PREP"] = True
    adapter.precompile_fused_inputs([8, 16], [0, 2, 2, 1])
    ngram = adapter.config.ngram_size
    want = []
    for rows in (1, 2):
        store = (rows, max(spec, 0) + ngram) if window else (6, 64)
        scalars = (2 + (rows if spec else 0),)
        for n in (8, 16):
            want.append(
                (
                    rows,
                    n,
                    store,
                    [0, 0],
                    scalars,
                    not spec,
                    window,
                    spec + 1 if spec else 0,
                    (rows + 1,) if pooled else (rows,),
                    pooled,
                    pooled,
                    functional,
                )
            )
    assert calls == want


@pytest.mark.parametrize("prefix", [None, 300])
def test_pooled_dummy_run_sizes_the_scratch_pool_for_the_prefix(monkeypatch, prefix):
    allocated, dummy_pages, forwards = [], [], []
    adapter = _bare_adapter(
        monkeypatch,
        pooled=True,
        scheduler_config=NS(max_num_seqs=2),
        input_batch=NS(
            num_reqs=0, token_ids_cpu_tensor=torch.zeros((4, 1024), dtype=torch.int32)
        ),
        max_model_len=1024,
    )
    adapter.cache = NS(
        dummy_pages=lambda seq_lens, active: dummy_pages.append((seq_lens, active))
        or 2,
        allocate=lambda n: allocated.append(n),
        pages=64,
    )
    adapter._dummy_forward = lambda ids, positions, kwargs, md, n, pre, **kw: (
        forwards.append((positions, kwargs, pre, kw))
    )
    adapter.dummy_run(256, 4, profile_prefix=prefix)
    # The first row carries the profiling prefix; the pool is the larger of
    # the cache's own count and one page per 128 tokens of each row plus the
    # null page.
    lengths = dummy_query_lengths(256, 4, 2)
    assert sum(q > 0 for q in lengths) == 2
    seq_lens = [lengths[0] + (prefix or 0), *lengths[1:]]
    first = seq_lens[0]
    assert dummy_pages == [(seq_lens, 2)]
    pages = 1 + sum(-(-n // 128) for n in seq_lens)
    assert pages > 2
    assert allocated == [pages]
    positions, kwargs, pre, kw = forwards[0]
    assert pre == prefix and kw == {"active_rows": 2}
    assert kwargs["context_lens"].tolist() == [prefix or 0, 0, 0, 0]
    assert positions[0].item() == (prefix or 0) and positions.shape == (256,)
    assert kwargs["main_block_table"][0].count_nonzero().item() == -(-first // 128)
    with pytest.raises(ValueError, match="exceeds admitted"):
        adapter.dummy_run(256, 4, profile_prefix=1024)
