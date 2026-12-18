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
"""CPU unit tests for Qwen4Exp serving-artifact pool layout and in-graph controls."""

from __future__ import annotations

import os

import pytest
import torch

from vllm_torchtpu.experimental.export.qwen4_exp_pool import (
    KB,
    MANAGER_BLOCKS,
    ROW_SHAPE,
    Qwen4ExpPoolLayout,
    read_ngram_context,
    wholestep_eligible,
    write_ngram_context,
)


def test_pool_layout_geometry_matches_qwen38_defaults() -> None:
    lay = Qwen4ExpPoolLayout()
    assert lay.nb == 1
    assert lay.pairs == 6
    assert lay.comp_groups == 2
    assert lay.kpb == 8
    assert lay.qsa_shape(100) == (100, 8, KB, *ROW_SHAPE)
    assert lay.ring_kb0 == 36 * MANAGER_BLOCKS == 144
    assert lay.ple_kb0 == 156
    assert lay.slot_kb == 160
    assert lay.slot_mb == 40
    assert lay.state_shape(65) == (65, 160, KB, *ROW_SHAPE)
    assert lay.ngram_shape(65) == (65, 2)
    assert lay.mtp_shape(100) == (100, 3, KB, *ROW_SHAPE)


def test_qsa_and_gdn_tables_are_disjoint() -> None:
    lay = Qwen4ExpPoolLayout()
    bt = torch.tensor([[1, 2, 0], [3, 4, 5]], dtype=torch.int32)
    main_blocks = set()
    comp_blocks = set()
    for o in range(lay.n_qsa):
        mt = lay.main_table(bt, o)
        ct = lay.comp_table(bt, o)
        assert mt.shape == (2, 3)
        assert ct.shape == (2, 3)
        main_blocks.update(mt.flatten().tolist())
        comp_blocks.update(ct.flatten().tolist())
    assert main_blocks.isdisjoint(comp_blocks)

    si = torch.tensor([1, 5], dtype=torch.int32)
    ring_blocks = {
        int(lay.ring_ids(si, o)[r, 0]) for o in range(lay.n_qsa) for r in range(2)
    }
    gdn_kbs = {
        int(lay.gdn_state_blocks(si, l)[r]) * MANAGER_BLOCKS + k
        for l in range(lay.n_gdn)
        for r in range(2)
        for k in range(MANAGER_BLOCKS)
    }
    ple_kbs = {
        int(lay.ple_block_ids(si)[r]) * MANAGER_BLOCKS + k
        for r in range(2)
        for k in range(MANAGER_BLOCKS)
    }
    assert ring_blocks.isdisjoint(gdn_kbs)
    assert ring_blocks.isdisjoint(ple_kbs)
    assert gdn_kbs.isdisjoint(ple_kbs)


def test_ngram_context_prefill_decode_and_speculative_rollback() -> None:
    lay = Qwen4ExpPoolLayout()
    num_slots = 10
    ngram_pool = torch.zeros(lay.ngram_shape(num_slots), dtype=torch.int32)

    # Step 1: prefill 5 tokens for req 0 in slot 1 (kv_len=0 -> prev ngram = [0, 0]).
    state_idx = torch.tensor([1, 0], dtype=torch.int32)
    kv_lens = torch.tensor([0, 0], dtype=torch.int32)
    prev = read_ngram_context(ngram_pool, state_idx, kv_lens)
    assert prev.tolist() == [[0, 0], [0, 0]]

    input_ids = torch.tensor([10, 20, 30, 40, 50, 0, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 5, 5], dtype=torch.int32)
    ngram_pool = write_ngram_context(ngram_pool, input_ids, qsl, prev, state_idx)

    # Step 2: verify 4 tokens [60, 70, 80, 90] with ckpt slots [1, 2, 3, 4].
    kv_lens = torch.tensor([5, 0], dtype=torch.int32)
    ckpt = torch.tensor([[1, 2, 3, 4], [0, 0, 0, 0]], dtype=torch.int32)
    ro = torch.zeros(num_slots, dtype=torch.int32)
    prev2 = read_ngram_context(ngram_pool, state_idx, kv_lens, ckpt, ro)
    assert prev2.tolist() == [[40, 50], [0, 0]]

    verify_ids = torch.tensor([60, 70, 80, 90, 0, 0, 0, 0], dtype=torch.int32)
    qsl2 = torch.tensor([0, 4, 4], dtype=torch.int32)
    ngram_pool = write_ngram_context(
        ngram_pool, verify_ids, qsl2, prev2, state_idx, ckpt
    )

    # Rollback to accepted offset 0 (only token 60 accepted -> [50, 60]).
    ro[1] = 0
    assert read_ngram_context(ngram_pool, state_idx, kv_lens, ckpt, ro)[0].tolist() == [
        50,
        60,
    ]
    # Accepted offset 1 (tokens 60, 70 -> [60, 70]).
    ro[1] = 1
    assert read_ngram_context(ngram_pool, state_idx, kv_lens, ckpt, ro)[0].tolist() == [
        60,
        70,
    ]
    # Accepted offset 3 (all 4 tokens -> [80, 90]).
    ro[1] = 3
    assert read_ngram_context(ngram_pool, state_idx, kv_lens, ckpt, ro)[0].tolist() == [
        80,
        90,
    ]
    # Null slot 0 must stay untouched when masked-out requests run.
    assert ngram_pool[0].tolist() == [0, 0]


@pytest.mark.parametrize(
    ("qsl", "kv_lens", "bucket", "expected"),
    [
        ([0, 4, 8, 8, 8], [100, 200, 0, 0], 16, 1),
        ([0, 4, 5, 5, 5], [100, 200, 0, 0], 16, 0),  # non-uniform q_len
        ([0, 0, 4, 4, 4], [0, 100, 0, 0], 16, 0),  # gap before live req
        ([0, 0, 0, 0, 0], [0, 0, 0, 0], 16, 0),  # empty batch
        ([0, 4, 8, 12, 16], [100, 100, 100, 100], 8, 0),  # n_live > bucket // 4
        ([0, 4, 4, 4, 4], [300000, 0, 0, 0], 16, 0),  # exceeds max_cap
    ],
)
def test_wholestep_eligible(
    qsl: list[int], kv_lens: list[int], bucket: int, expected: int
) -> None:
    got = wholestep_eligible(
        torch.tensor(qsl, dtype=torch.int32),
        torch.tensor(kv_lens, dtype=torch.int32),
        bucket_size=bucket,
        max_cap=262144,
    )
    assert int(got.item()) == expected


def test_qwen4_exp_adapter_contract_and_dedup() -> None:
    from types import SimpleNamespace

    from vllm_torchtpu.experimental.export import api, exporter, qwen4_exp_adapter

    class _FakeLayer(torch.nn.Module):
        def __init__(self, layer_type: str, has_ple: bool = False) -> None:
            super().__init__()
            self.layer_type = layer_type
            self.ple = object() if has_ple else None

    class Qwen4ExpForCausalLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.hc_count = 4
            self.model.layers = torch.nn.ModuleList(
                [_FakeLayer("linear_attention", has_ple=(i == 1)) for i in range(3)]
                + [_FakeLayer("full_attention")]
            )
            shared_expert = torch.nn.Parameter(
                torch.zeros((4, 8), dtype=torch.bfloat16)
            )
            self.model.register_parameter("expert_w", shared_expert)
            self.register_buffer("aliased_expert_w", shared_expert)
            self.lm_head = torch.nn.Linear(8, 16, bias=False)
            mtp_draft = torch.nn.Module()
            mtp_draft.fc = torch.nn.Linear(32, 8, bias=False)
            object.__setattr__(self, "_export_mtp_draft", mtp_draft)

    model = Qwen4ExpForCausalLM()
    assert qwen4_exp_adapter.is_qwen4_exp_model(model)

    cfg = api.TextOnlyLLMExportConfig(
        model_name="qwen3.8-flash-test",
        hidden_size=8,
        vocab_size=16,
        num_layers=4,
        block_size=128,
        num_blocks=64,
        max_num_seqs=8,
        max_model_len=1024,
        token_buckets=(4, 8, 16),
        req_buckets=(8,),
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    )
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model, cfg, SimpleNamespace(), enable_megakernel=False
    )

    params = adapter.abstract_params()
    # Shared tensor is deduplicated: only one of expert_w / aliased_expert_w appears.
    assert ("model.expert_w" in params) ^ ("aliased_expert_w" in params)
    assert "mtp.fc.weight" in params

    states = adapter.abstract_states()
    assert len(states) == 3
    assert states[0].shape[0] == cfg.num_blocks
    assert states[1].shape[0] == cfg.num_state_slots
    assert states[2].shape == (cfg.num_state_slots, 2)
    assert states[2].dtype == "i32"
    assert states[2].sharding == [None, None]

    mtp_states = adapter.mtp_abstract_states()
    assert len(mtp_states) == 1
    assert mtp_states[0].shape == (cfg.num_blocks, 3, KB, *ROW_SHAPE)

    assert adapter.req_dist_len() == 6
    assert adapter.forward_extra_outputs() == [
        ("aux_hidden_states", 32),
        ("qsa_last_selection", 512, "i32"),
    ]
    assert adapter.drafter_intermediates() == (
        "aux_hidden_states",
        "qsa_last_selection",
    )
    assert exporter._draft_intermediates(adapter, exporter._DRAFTERS["mtp"], 8)[0][
        0
    ] == ("aux_hidden_states")
    assert adapter.compile_env()["xla_tpu_sink_dma_done"] is True
    assert "--xla_tpu_dvfs_p_state=7" in adapter.libtpu_init_args()


def test_valid_tokens_matches_indexing():
    from vllm_torchtpu.experimental.export import qwen4_exp_adapter

    qsl = torch.tensor([0, 4, 8, 12, 12, 12], dtype=torch.int32)
    req_dist = torch.tensor([0, 3, 3, 0, 3, 3], dtype=torch.int32)
    mask = qwen4_exp_adapter._valid_tokens(qsl, req_dist, 16)
    assert mask.dtype == torch.bool
    assert mask.shape == (16,)
    assert int(mask.sum().item()) == 12
    assert bool(mask[11].item()) and not bool(mask[12].item())


def test_params_read_by_forward_unions_case_branches_and_min_max_buckets(monkeypatch):
    from vllm_torchtpu.experimental.export import api, exporter, tpu_lowering

    class _FakeModel:
        def __init__(self):
            self.export_config = api.TextOnlyLLMExportConfig(
                model_name="fake",
                hidden_size=8,
                vocab_size=16,
                num_layers=2,
                block_size=128,
                num_blocks=8,
                max_num_seqs=4,
                max_model_len=256,
                token_buckets=(4, 128),
                req_buckets=(4,),
            )

        def abstract_states(self):
            return [api.ShapeDtypeStruct((8, 1), "bf16")]

        def forward_case_variants(self, bucket_size: int):
            if bucket_size <= 64:
                return (lambda *a: None, ["layer_branch", "mk_branch"])
            return None

    calls = []

    def _fake_lower(target, *, bucket_size, forward_names, **_kw):
        calls.append((target, bucket_size))
        # Simulate: layer_branch reads w0, mk_branch reads w1, max bucket reads w2.
        used_name = {
            ("layer_branch", 4): "w0",
            ("mk_branch", 4): "w1",
        }.get((target, bucket_size), "w2")
        idx = exporter._NUM_USER_INPUTS + forward_names.index(used_name)
        args = ", ".join(
            f"%arg{i}: tensor<1xf32>"
            for i in range(exporter._NUM_USER_INPUTS + len(forward_names))
        )
        return f"func.func public @main({args}) -> () {{\n  return %arg{idx}\n}}\n"

    monkeypatch.setattr(tpu_lowering, "lower_torch_forward_to_mlir", _fake_lower)
    params = {
        "w0": api.ShapeDtypeStruct((2,), "bf16"),
        "w1": api.ShapeDtypeStruct((2,), "bf16"),
        "w2": api.ShapeDtypeStruct((2,), "bf16"),
        "unused": api.ShapeDtypeStruct((2,), "bf16"),
        "lm_head.weight": api.ShapeDtypeStruct((16, 8), "bf16"),
    }
    kept = exporter._params_read_by_forward(_FakeModel(), params)
    assert set(kept) == {"w0", "w1", "w2", "lm_head.weight"}
    assert len(calls) == 3


def test_mtp_tables_ring_uses_private_state_indices_not_shared_prefix_block() -> None:
    lay = Qwen4ExpPoolLayout(block_tokens=512)
    # Two concurrent requests sharing the same system-prompt prefix block 7.
    bt = torch.tensor([[7, 10, 11], [7, 12, 13]], dtype=torch.int32)
    state_indices = torch.tensor([1, 2], dtype=torch.int32)
    ring, main, comp = lay.mtp_tables(bt, state_indices=state_indices)
    assert ring.shape == (2, 1)
    assert int(ring[0, 0]) != int(ring[1, 0])
    ring_set = set(ring.flatten().tolist())
    assert ring_set.isdisjoint(set(main.flatten().tolist()))
    assert ring_set.isdisjoint(set(comp.flatten().tolist()))


def test_draft_user_inputs_passes_mamba_state_indices_when_accepted() -> None:
    from vllm_torchtpu.experimental.export import api, exporter

    class _HybridModel:
        def __init__(self) -> None:
            self.export_config = api.TextOnlyLLMExportConfig(
                model_name="fake",
                hidden_size=8,
                vocab_size=16,
                num_layers=2,
                block_size=128,
                num_blocks=64,
                max_num_seqs=4,
                max_model_len=256,
                token_buckets=(4,),
                req_buckets=(4,),
                speculative_config={"method": "mtp", "num_speculative_tokens": 3},
            )

        def extra_user_inputs(self):
            return [("mamba_state_indices", (4,))]

        def mtp_draft(self, *args, mamba_state_indices=None, **kwargs):
            del args, mamba_state_indices, kwargs

    names = [n for n, _ in exporter._draft_user_inputs(_HybridModel(), 4)]
    assert "mamba_state_indices" in names


def test_mtp_draft_loop_seq_lens_uses_accepted_position_after_reject() -> None:
    from vllm_torchtpu.experimental.export.qwen4_exp_adapter import (
        _mtp_loop_controls,
    )

    # Req 0: kv_lens=100, verified 4 tokens [100..103], accepted 1 -> idx=0, cur_pos=100.
    # Req 1: kv_lens=50, verified 4 tokens [50..53], accepted all 4 -> idx=7, cur_pos=53.
    # Idle slots 2, 3: q_len=0, spec_draft_inputs sets idx=7 (end - 1 = 7).
    q_lens = torch.tensor([4, 4, 0, 0], dtype=torch.int32)
    positions = torch.tensor([100, 101, 102, 103, 50, 51, 52, 53], dtype=torch.int32)
    idx = torch.tensor([0, 7, 7, 7], dtype=torch.int64)
    live, loop_starts, cur_pos, cur_seq = _mtp_loop_controls(q_lens, positions, idx)
    assert live.tolist() == [True, True, False, False]
    assert loop_starts.tolist() == [0, 1, 2, 2, 2]
    assert cur_pos.tolist() == [100, 53, 0, 0]
    assert cur_seq.tolist() == [101, 54, 0, 0]


def test_draft_case_variants_composes_mk_and_fallback(monkeypatch) -> None:
    from vllm_torchtpu.experimental.export import (
        api,
        case_compose,
        exporter,
        tpu_lowering,
    )

    class _DraftCaseModel:
        def __init__(self) -> None:
            self.export_config = api.TextOnlyLLMExportConfig(
                model_name="fake",
                hidden_size=8,
                vocab_size=16,
                num_layers=2,
                block_size=128,
                num_blocks=64,
                max_num_seqs=4,
                max_model_len=256,
                token_buckets=(4,),
                req_buckets=(4,),
                speculative_config={"method": "mtp", "num_speculative_tokens": 3},
            )

        def mtp_abstract_states(self):
            return [api.ShapeDtypeStruct((64, 1), "bf16")]

        def mtp_draft(self, *args, **kwargs):
            del args, kwargs

        def draft_case_variants(self, bucket_size: int):
            if bucket_size <= 32:
                return (lambda *a: None, ["draft_layers", "draft_mk"])
            return None

    lowered_targets = []
    composed = []

    def _fake_lower_draft(target, **_kw):
        lowered_targets.append(target)
        return "module @branch { func.func public @main() -> () { return } }\n"

    def _fake_lower_sel(fn, specs, *, module_name):
        del fn, specs, module_name
        return "module @sel { func.func public @main() -> () { return } }\n"

    def _fake_compose(branches, sel, *, selector_args):
        composed.append((len(branches), selector_args))
        return "module @composed { func.func public @main() -> () { return } }\n"

    monkeypatch.setattr(tpu_lowering, "lower_torch_draft_to_mlir", _fake_lower_draft)
    monkeypatch.setattr(tpu_lowering, "lower_torch_callable_to_mlir", _fake_lower_sel)
    monkeypatch.setattr(case_compose, "compose_by_selector", _fake_compose)

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        exporter._export_draft(
            _DraftCaseModel(),
            exporter._DRAFTERS["mtp"],
            params_map={},
            layouts={},
            weight_slots={},
            target_dir=tmp,
            subdir="",
            draft_weight_names=[],
            first_state_index=1,
            constants=frozenset(),
        )
    assert lowered_targets == ["draft_layers", "draft_mk"]
    assert len(composed) == 1


def test_build_attn_metadata_uses_total_kv_lens_and_ple_ckpts() -> None:
    from types import SimpleNamespace

    from vllm_torchtpu.experimental.export import api, qwen4_exp_adapter

    class _FakeAttn:
        def __init__(self, prefix: str) -> None:
            self.prefix = prefix
            self.main_cache_name = prefix + ".main"
            self.compressed_cache_name = prefix + ".comp"

    class _FakeLinearAttn:
        def __init__(self, prefix: str) -> None:
            self.prefix = prefix

    class _FakePle:
        def __init__(self, prefix: str) -> None:
            self.prefix = prefix

    class _FakeLayer(torch.nn.Module):
        def __init__(self, layer_type: str, idx: int, has_ple: bool = False) -> None:
            super().__init__()
            self.layer_type = layer_type
            self.self_attn = (
                _FakeAttn(f"l{idx}.qsa") if layer_type == "full_attention" else None
            )
            self.linear_attn = (
                _FakeLinearAttn(f"l{idx}.gdn")
                if layer_type == "linear_attention"
                else None
            )
            self.ple = _FakePle(f"l{idx}.ple") if has_ple else None

    class Qwen4ExpForCausalLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.hc_count = 4
            self.model.layers = torch.nn.ModuleList(
                [_FakeLayer("linear_attention", i, has_ple=(i == 1)) for i in range(4)]
                + [_FakeLayer("full_attention", 4 + i) for i in range(4)]
            )

    cfg = api.TextOnlyLLMExportConfig(
        model_name="qwen3.8-flash-test",
        hidden_size=8,
        vocab_size=16,
        num_layers=4,
        block_size=128,
        num_blocks=64,
        max_num_seqs=4,
        max_model_len=512,
        token_buckets=(4, 128),
        req_buckets=(4,),
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    )
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        Qwen4ExpForCausalLM(), cfg, SimpleNamespace(), enable_megakernel=False
    )
    # Req 0: fresh prefill of 128 tokens (kv_lens = 128, context = 0).
    # Req 1: verify 4 tokens at context 100 (kv_lens = 104, context = 100).
    # Req 2, 3: idle (q_len = 0, kv_lens = 0).
    qsl = torch.tensor([0, 128, 132, 132, 132], dtype=torch.int32)
    kv_lens = torch.tensor([128, 104, 0, 0], dtype=torch.int32)
    positions = torch.zeros((132,), dtype=torch.int32)
    bt = torch.zeros((4 * 4,), dtype=torch.int32)
    req_dist = torch.tensor([0, 2, 2, 0, 2, 2], dtype=torch.int32)
    state_idx = torch.tensor([1, 2, 0, 0], dtype=torch.int32)
    ckpt_idx = torch.tensor(
        [[1, 3, 4, 5], [2, 6, 7, 8], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.int32
    )
    read_off = torch.zeros((cfg.num_state_slots,), dtype=torch.int32)

    md = adapter._build_attn_metadata(
        positions=positions,
        block_tables=bt,
        kv_lens=kv_lens,
        query_start_loc=qsl,
        req_dist=req_dist,
        mamba_state_indices=state_idx,
        mamba_ckpt_indices=ckpt_idx,
        mamba_slot_read_offsets=read_off,
    )
    # kv_lens from runtime is already total seq_lens (context + q_len).
    assert md["l0.gdn"].seq_lens.tolist() == [128, 104, 0, 0]
    assert md["l1.ple"].seq_lens.tolist() == [128, 104, 0, 0]
    # PLE must receive mamba_ckpt_indices so speculative rejection rolls back conv state.
    assert md["l1.ple"].mamba_ckpt_indices is not None
    expected_ple_ck = adapter._layout.ple_block_ids(ckpt_idx)
    assert torch.equal(md["l1.ple"].mamba_ckpt_indices, expected_ple_ck)

    seq_lens, context_lens = qwen4_exp_adapter._step_seq_and_context_lens(kv_lens, qsl)
    assert seq_lens.tolist() == [128, 104, 0, 0]
    assert context_lens.tolist() == [0, 100, 0, 0]


def test_apply_default_mk_env_sets_export_alignment_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.experimental.export import qwen4_exp_adapter

    expected = {
        "TPU_SAMPLER_TOPK_CANDIDATES": "64",
        "RAGGED_GATHER_REDUCE_VERSION": "v3",
        "ONEHOT_MOE_PERMUTE_THRESHOLD": "2048",
    }
    for key in expected:
        monkeypatch.delenv(key, raising=False)
    # Preserve explicit caller override for any already-set key.
    monkeypatch.setenv("TPU_SAMPLER_TOPK_CANDIDATES", "128")

    qwen4_exp_adapter.apply_default_mk_env()

    assert os.environ["TPU_SAMPLER_TOPK_CANDIDATES"] == "128"
    assert os.environ["RAGGED_GATHER_REDUCE_VERSION"] == "v3"
    assert os.environ["ONEHOT_MOE_PERMUTE_THRESHOLD"] == "2048"


def test_apply_default_mk_env_does_not_trigger_overlap_fp8_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu import envs
    from vllm_torchtpu.experimental.export import qwen4_exp_adapter
    from vllm_torchtpu.models.vllm import qwen3_5_patch

    monkeypatch.delenv("TPU_ATTN_MOE_OVERLAP", raising=False)
    monkeypatch.delenv("TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER", raising=False)

    qwen4_exp_adapter.apply_default_mk_env()

    assert envs.TPU_ATTN_MOE_OVERLAP is False
    assert envs.TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER is False
    assert qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(None) is None


def test_qwen4_exp_registers_and_rebinds_module_rank_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType, SimpleNamespace

    from vllm_torchtpu.experimental.export import (
        api,
        checkpoint,
        qwen4_exp_adapter,
    )

    mod_name = "vllm_torchtpu.kernels.experimental.adaptive_fused_moe.vllm_adapter"
    fake_mod = ModuleType(mod_name)
    rank_tensor = torch.tensor([[3]], dtype=torch.int32)
    fake_mod._RANK_BUFFER = rank_tensor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)

    class Qwen4ExpForCausalLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.hc_count = 4
            self.model.layers = torch.nn.ModuleList([])

    model = Qwen4ExpForCausalLM()
    cfg = api.TextOnlyLLMExportConfig(
        model_name="qwen3.8-flash-test",
        num_partitions=8,
        hidden_size=8,
        vocab_size=16,
        num_layers=1,
        block_size=128,
        num_blocks=64,
        max_num_seqs=8,
        max_model_len=1024,
        token_buckets=(4,),
        req_buckets=(8,),
    )
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model, cfg, SimpleNamespace(), enable_megakernel=False
    )

    local = checkpoint.local_tensors(adapter.model)
    rank_names = [k for k, v in local.items() if v is rank_tensor]
    assert len(rank_names) == 1
    buf_name = rank_names[0]

    params = adapter.abstract_params()
    assert buf_name in params
    assert params[buf_name].shape == (1, 1)
    assert params[buf_name].dtype == "i32"
    assert params[buf_name].sharding == ["model", None]

    placeholder = torch.zeros((1, 1), dtype=torch.int32)
    with qwen4_exp_adapter._bind_all_weights(adapter.model, {buf_name: placeholder}):
        assert fake_mod._RANK_BUFFER is placeholder
    assert fake_mod._RANK_BUFFER is rank_tensor


def test_qwen4_exp_disables_dcp_and_xreq_prefetch_on_c32_plan() -> None:
    """Export disables main-KV DCP and xreq_prefetch together so b64 fits SMEM."""
    from types import SimpleNamespace

    from vllm_torchtpu.experimental.export import api, qwen4_exp_adapter
    from vllm_torchtpu.models.qwen4_exp.experimental import plan as qwen4_plan
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import (
        options as mk_options,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_wholestep_call,
    )

    class _FakeLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_type = "full_attention"
            self.self_attn = SimpleNamespace(main_kv_dcp=2)
            self.linear_attn = None
            self.ple = None

    class Qwen4ExpForCausalLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.hc_count = 4
            self.model.layers = torch.nn.ModuleList([_FakeLayer()])

    cfg = api.TextOnlyLLMExportConfig(
        model_name="qwen3.8-flash-test",
        num_partitions=8,
        hidden_size=8,
        vocab_size=16,
        num_layers=1,
        block_size=128,
        num_blocks=64,
        max_num_seqs=32,
        max_model_len=262144,
        token_buckets=(4, 64),
        req_buckets=(8, 32),
    )

    with qwen4_plan.override(
        VLLM_TPU_QSA_MAIN_KV_DCP=2,
        VLLM_TPU_QSA_COMPRESSED_DCP=False,
        VLLM_TPU_QSA_MTP_KV_DCP=False,
        VLLM_TPU_MK_QSA_XREQ_PREFETCH=2,
    ):
        qwen4_exp_adapter.Qwen4ExpExportableLLM(
            Qwen4ExpForCausalLM(), cfg, SimpleNamespace(), enable_megakernel=False
        )
        assert qwen4_plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 0
        assert qwen4_plan.value("VLLM_TPU_MK_QSA_XREQ_PREFETCH") == 0
        assert mk_options.VLLM_TPU_MK_QSA_XREQ_PREFETCH == 0
        assert qwen38_wholestep_call.xreq_prefetch_for(64) == 0


def test_qwen4_exp_enables_sorted_gather_for_rank_ordered_export() -> None:
    """Export locks MOE_FUSED_EP_SORTED_GATHER=1 for rank-ordered EP mesh."""
    from types import SimpleNamespace

    from vllm_torchtpu.experimental.export import api, qwen4_exp_adapter
    from vllm_torchtpu.models.qwen4_exp.experimental import plan as qwen4_plan

    assert qwen4_exp_adapter._DEFAULT_MK_ENV.get("MOE_FUSED_EP_SORTED_GATHER") == "1"

    class _FakeLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_type = "full_attention"
            self.self_attn = SimpleNamespace(main_kv_dcp=1)
            self.linear_attn = None
            self.ple = None

    class Qwen4ExpForCausalLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.hc_count = 4
            self.model.layers = torch.nn.ModuleList([_FakeLayer()])

    cfg = api.TextOnlyLLMExportConfig(
        model_name="qwen3.8-flash-test",
        num_partitions=8,
        hidden_size=8,
        vocab_size=16,
        num_layers=1,
        block_size=128,
        num_blocks=64,
        max_num_seqs=32,
        max_model_len=262144,
        token_buckets=(4,),
        req_buckets=(8,),
    )

    with qwen4_plan.override(MOE_FUSED_EP_SORTED_GATHER=False):
        qwen4_exp_adapter.Qwen4ExpExportableLLM(
            Qwen4ExpForCausalLM(), cfg, SimpleNamespace(), enable_megakernel=False
        )
        assert qwen4_plan.value("MOE_FUSED_EP_SORTED_GATHER") is True


def test_validate_ep_mesh_order_rejects_permuted_ep_rank_order() -> None:
    """Shared export guard fails fast when EP order diverges from device_assignment."""
    from vllm_torchtpu.experimental.export import exporter

    # Identity EP order passes even with non-identity TPU7x device_assignment.
    exporter._validate_ep_mesh_order_for_export(
        device_assignment=[0, 1, 4, 5, 6, 7, 2, 3],
        ep_rank_order=(0, 1, 2, 3, 4, 5, 6, 7),
    )

    # Permuted EP order (MOE_FUSED_EP_SORTED_GATHER=0 on TPU7x) must fail fast.
    with pytest.raises(RuntimeError, match="MOE_FUSED_EP_SORTED_GATHER"):
        exporter._validate_ep_mesh_order_for_export(
            device_assignment=[0, 1, 4, 5, 6, 7, 2, 3],
            ep_rank_order=(0, 1, 6, 7, 2, 3, 4, 5),
        )
