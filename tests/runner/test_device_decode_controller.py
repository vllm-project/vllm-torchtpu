# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The device-decode controller: the flags, the configurations it refuses,
the programs it compiles, the steps it leaves to the stock path, and the
checks that turn it off."""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from device_decode_test_utils import (
    BLOCK,
    FLAG,
    MAX_LOGPROBS,
    MAX_NUM_REQS,
    VOCAB,
    FakeModel,
    SimEngine,
    enable_device_decode,
    make_runner,
    spy_token_substitutions,
)
from vllm import SamplingParams
from vllm.config.aux_output import AuxOutputConfig
from vllm.v1.outputs import LogprobsLists

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.sample.sampler_math import sample_from_logits_impl
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import CANDIDATE_BLOCK
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.device_decode import controller as controller_mod
from vllm_torchtpu.runner.device_decode import head as head_mod
from vllm_torchtpu.runner.device_decode.controller import (
    ENCODER_OR_KV,
    STRUCTURED_OUTPUT,
    VERIFY_TIES,
    DeviceDecodeController,
    DeviceDecodeState,
    stock_uniform,
    stock_uniform_key,
)
from vllm_torchtpu.runner.device_decode.head import (
    LOGPROB_KINDS,
    NO_LOGPROBS,
    SAMPLER_KINDS,
    SamplerVariant,
    head_key,
)
from vllm_torchtpu.runner.device_decode.inputs import DecodeShape
from vllm_torchtpu.runner.device_decode.rng import counter_uniform_impl
from vllm_torchtpu.runner.device_decode.slots import (
    MIRROR_MISMATCH,
    NO_SLOT,
    SLOT_NOT_READY,
    block_append_key,
    block_write_key,
    scalar_write_key,
    write_back_key,
)
from vllm_torchtpu.runner.kernel_block_table import install_kernel_block_tables
from vllm_torchtpu.runner.thinking_budget_tracker import ThinkingBudgetTracker
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import DeviceDecodeInvariantError
from vllm_torchtpu.runner.trace_replay import TraceReplayTracker

VERIFY_FLAG = "VLLM_TPU_DEVICE_DECODE_VERIFY"


def test_the_flag_creates_the_controller(monkeypatch):
    runner = make_runner(monkeypatch)
    monkeypatch.delenv(FLAG, raising=False)
    assert DeviceDecodeController.maybe_create(runner) is None
    monkeypatch.setenv(FLAG, "0")
    assert DeviceDecodeController.maybe_create(runner) is None
    monkeypatch.setenv(FLAG, "1")
    assert isinstance(
        DeviceDecodeController.maybe_create(runner), DeviceDecodeController
    )


@pytest.mark.parametrize(("name", "value"), [(FLAG, "maybe"), (VERIFY_FLAG, "-1")])
def test_bad_flag_values_raise(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        getattr(envs, name)


def test_every_rank_gets_the_flags():
    assert {FLAG, VERIFY_FLAG} <= set(TpuPlatform.additional_env_vars)


def test_the_flags_stay_out_of_the_compile_cache_key(monkeypatch):
    """Neither flag changes a program the compile cache holds, so neither is
    one of the key's env factors."""
    from vllm_torchtpu.compilation import tpu_compiler

    for name, value in ((FLAG, "1"), (VERIFY_FLAG, "4")):
        assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        monkeypatch.setenv(name, value)
        assert name not in tpu_compiler._tpu_compile_env_factors()


EXCLUDED = {
    "pooling": lambda r: setattr(r, "is_pooling_model", True),
    "speculative decoding": lambda r: setattr(r, "speculative_config", object()),
    "pipeline parallelism": lambda r: setattr(
        r.parallel_config, "pipeline_parallel_size", 2
    ),
    "prefill context parallelism": lambda r: setattr(r, "pcp_manager", object()),
    "decode context parallelism": lambda r: setattr(
        r.parallel_config, "decode_context_parallel_size", 2
    ),
    "M-RoPE": lambda r: setattr(r, "uses_mrope", True),
    "multimodal": lambda r: setattr(r, "supports_mm_inputs", True),
    "LoRA": lambda r: setattr(r, "lora_config", object()),
    "KV transfer": lambda r: setattr(r.vllm_config, "kv_transfer_config", object()),
    "DP lockstep": lambda r: (
        setattr(r.parallel_config, "data_parallel_size", 2),
        setattr(r.parallel_config, "enable_expert_parallel", True),
    ),
    "VLLM_TPU_MOST_MODEL_LEN": lambda r: setattr(r, "most_model_len", 64),
    "greedy top tokens": lambda r: setattr(r, "_greedy_head_owner", object()),
    "TPU_DP_VOCAB_PARALLEL": lambda r: setattr(r, "_dp_vocab_logits", True),
    "vocab-parallel sampling": lambda r: setattr(
        r, "_distributed_sampling_owner", object()
    ),
    "routed experts": lambda r: setattr(
        r.vllm_config,
        "aux_output_config",
        AuxOutputConfig(enable_return_routed_experts=True),
    ),
    "enforce_eager": lambda r: setattr(r.model_config, "enforce_eager", True),
    "model adapter": lambda r: setattr(r, "model_adapter", object()),
    "megakernel": lambda r: setattr(r, "_megakernel", object()),
}


@pytest.mark.parametrize("name", sorted(EXCLUDED))
def test_unsupported_configurations_stay_on_the_stock_path(monkeypatch, name):
    runner = make_runner(monkeypatch)
    monkeypatch.setenv(FLAG, "1")
    controller = DeviceDecodeController.maybe_create(runner)
    assert controller.static_gate_failures() == []
    EXCLUDED[name](runner)
    assert controller.static_gate_failures() == [name]
    controller.precompile_heads()
    controller.initialize_and_precompile()
    assert not controller.enabled and name in controller.disabled_reason
    assert controller.registry == set()


def _kv_cache_layers(monkeypatch, num_layers):
    """The KV cache layers the HBM reserve counts before the groups exist."""
    layers = {f"layer.{i}": object() for i in range(num_layers)}
    monkeypatch.setattr(
        controller_mod, "get_layers_from_vllm_config", lambda *_args: layers
    )


def test_the_hbm_reserve_counts_only_when_the_path_can_run(monkeypatch):
    """The KV cache budget leaves room for what the device path allocates
    after the KV cache is sized, only when the flag is set and the
    configuration lets the path run: the slot tensors, one block table per
    KV cache layer, and the program scratch."""
    monkeypatch.setattr(controller_mod, "_PROGRAM_SCRATCH_BYTES", 3 << 30)
    _kv_cache_layers(monkeypatch, 4)
    runner = make_runner(monkeypatch)
    assert runner.post_profile_hbm_reserves().device_decode == 0
    monkeypatch.setenv(FLAG, "1")
    runner._device_decode = DeviceDecodeController.maybe_create(runner)
    slot_bytes = 4 * (MAX_NUM_REQS + 1) * (8 + 4 * runner.max_num_blocks_per_req)
    reserves = runner.post_profile_hbm_reserves()
    assert reserves.device_decode == slot_bytes + (3 << 30)
    assert sum(reserves) == reserves.device_decode
    EXCLUDED["enforce_eager"](runner)
    assert runner.post_profile_hbm_reserves().device_decode == 0


@pytest.mark.parametrize(("num_layers", "split"), [(1, False), (3, False), (3, True)])
def test_the_hbm_reserve_holds_the_slots_the_path_builds(
    monkeypatch, num_layers, split
):
    """Counted before the KV cache groups are final, the slot tensors in the
    reserve hold the ones `initialize_and_precompile` builds after them, also
    when a kernel block size splits the group's blocks in two."""
    _kv_cache_layers(monkeypatch, num_layers)
    runner = make_runner(monkeypatch)
    if split:
        install_kernel_block_tables(runner.input_batch.block_table, [BLOCK // 2])
    controller = enable_device_decode(monkeypatch, runner)
    if split:
        assert controller.slots.config.group_widths == (
            2 * runner.max_num_blocks_per_req,
        )
    reserved = controller._reserve_slot_config()
    assert reserved.group_widths == (runner.max_num_blocks_per_req,) * num_layers
    assert reserved.device_bytes >= controller.slots.config.device_bytes


def test_startup_compiles_every_program_a_step_can_run(monkeypatch):
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    runner, controller = engine.runner, engine.controller
    paddings = runner.num_reqs_paddings
    variants = SamplerVariant.all_variants(runner)
    assert {v.num_logprobs for v in variants} == {-1, 0, MAX_LOGPROBS}
    expected = {head_key(rows, v) for rows in paddings for v in variants}
    expected |= {stock_uniform_key(rows, runner.vocab_size) for rows in paddings}
    expected |= {s.program_key for s in DecodeShape.all_decode_shapes(runner)}
    for rows in paddings:
        expected |= {scalar_write_key(rows), block_write_key(rows)}
        expected.add(block_append_key(rows))
        expected.add(write_back_key(rows))
    assert controller.registry == expected


SAMPLERS = "VLLM_TPU_DEVICE_DECODE_SAMPLERS"
LOGPROBS = "VLLM_TPU_DEVICE_DECODE_LOGPROBS"


@pytest.mark.parametrize(
    ("name", "value", "want"),
    [
        (SAMPLERS, None, None),
        (SAMPLERS, " ", None),
        (LOGPROBS, ",", None),
        (SAMPLERS, " , ,", None),
        (SAMPLERS, "random", ("random",)),
        (SAMPLERS, "Random, greedy,random,", ("greedy", "random")),
        (LOGPROBS, "sampled,NONE", ("none", "sampled")),
        (SAMPLERS, ",".join(SAMPLER_KINDS), tuple(sorted(SAMPLER_KINDS))),
        (LOGPROBS, ",".join(LOGPROB_KINDS), tuple(sorted(LOGPROB_KINDS))),
    ],
)
def test_head_selection_values(monkeypatch, name, value, want):
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert getattr(envs, name) == want


@pytest.mark.parametrize(
    ("name", "value"), [(SAMPLERS, "candidates"), (LOGPROBS, "all"), (LOGPROBS, "0")]
)
def test_unknown_head_selection_names_raise(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        getattr(envs, name)


def test_every_rank_gets_the_head_selection_outside_the_compile_key(monkeypatch):
    """Every rank gets the selection, and it changes no compiled program, so
    it is not one of the compile cache key's env factors."""
    from vllm_torchtpu.compilation import tpu_compiler

    assert {SAMPLERS, LOGPROBS} <= set(TpuPlatform.additional_env_vars)
    assert {SAMPLERS, LOGPROBS} <= tpu_compiler._TPU_COMPILE_ENV_IGNORED
    monkeypatch.setenv(SAMPLERS, "random")
    monkeypatch.setenv(LOGPROBS, "sampled")
    factors = tpu_compiler._tpu_compile_env_factors()
    assert SAMPLERS not in factors and LOGPROBS not in factors


# The head selection (VLLM_TPU_DEVICE_DECODE_SAMPLERS, _LOGPROBS), the
# runner's max_logprobs, and the sampler kinds and logprob widths the head
# compiles for. The test runner's vocabulary has no candidate graph.
HEAD_SELECTIONS = {
    "unset": (None, None, MAX_LOGPROBS, SAMPLER_KINDS, (-1, 0, MAX_LOGPROBS)),
    "unset, max_logprobs 0": (None, None, 0, SAMPLER_KINDS, (-1, 0)),
    "random, sampled logprob": ("random", "sampled", 0, ("random",), (0,)),
    "greedy and random": ("greedy,random", None, 0, ("greedy", "random"), (-1, 0)),
    "no logprobs": (None, "none", MAX_LOGPROBS, SAMPLER_KINDS, (-1,)),
    "top logprobs": (
        "top_k_top_p",
        "top",
        MAX_LOGPROBS,
        ("top_k_top_p",),
        (MAX_LOGPROBS,),
    ),
}


def _start(monkeypatch, samplers, logprobs, max_logprobs):
    """A controller after the startup precompiles, under this selection."""
    for name, value in ((SAMPLERS, samplers), (LOGPROBS, logprobs)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    runner = make_runner(monkeypatch)
    runner.model_config.max_logprobs = max_logprobs
    monkeypatch.setenv(FLAG, "1")
    controller = DeviceDecodeController.maybe_create(runner)
    controller.precompile_heads()
    controller.initialize_and_precompile()
    return runner, controller


@pytest.mark.parametrize("selection", list(HEAD_SELECTIONS))
def test_startup_compiles_the_selected_head_programs_only(monkeypatch, selection):
    samplers, logprobs, max_logprobs, kinds, widths = HEAD_SELECTIONS[selection]
    runner, controller = _start(monkeypatch, samplers, logprobs, max_logprobs)
    assert controller.slots is not None, controller.disabled_reason
    paddings = runner.num_reqs_paddings
    variants = controller.head_variants()
    assert {v.sampler_kind for v in variants} == set(kinds)
    assert {v.num_logprobs for v in variants} == set(widths)
    assert len(variants) == len(kinds) * len(widths)
    heads = {key for key in controller.registry if key[0] == "decode_head"}
    assert heads == {head_key(rows, v) for rows in paddings for v in variants}
    # The selection leaves the other startup programs as they are.
    others = {stock_uniform_key(rows, runner.vocab_size) for rows in paddings}
    others |= {s.program_key for s in DecodeShape.all_decode_shapes(runner)}
    for rows in paddings:
        others |= {scalar_write_key(rows), block_write_key(rows)}
        others.add(block_append_key(rows))
        others.add(write_back_key(rows))
    assert controller.registry - heads == others


def test_startup_logs_a_set_head_selection(monkeypatch):
    log = MagicMock()
    monkeypatch.setattr(controller_mod, "logger", log)
    _start(monkeypatch, "random", "sampled", 0)
    (call,) = log.info_once.call_args_list
    assert call.args[1:] == ("random", "sampled", 1, 6, "random/sampled")
    log.reset_mock()
    _start(monkeypatch, None, None, 0)
    log.info_once.assert_not_called()


def test_a_selection_without_a_head_program_stays_on_the_stock_path(monkeypatch):
    """Only "top" logprobs at max_logprobs 0: no batch needs that width, so
    no head program would compile and the path stays off, with the reason."""
    runner, controller = _start(monkeypatch, None, "top", 0)
    assert controller.static_gate_failures() == ["no head program to compile"]
    assert controller.slots is None
    assert "no head program to compile" in controller.disabled_reason
    assert controller.registry == set()


def test_dry_steps_upload_the_stock_prefill_checkpoint_offsets(monkeypatch):
    """With GDN prefill checkpoints, each warmup device step passes the
    offsets a stock decode step uploads: zeros over the step's `target_rows`,
    whatever an earlier step left in the host buffer, from one upload that
    every shape reuses."""
    from vllm_torchtpu.gdn_pool_layout import PrefillCheckpointUnits

    engine = SimEngine(monkeypatch, async_scheduling=False, device=True, target_rows=12)
    runner, controller = engine.runner, engine.controller
    runner._prefill_ckpt_units = PrefillCheckpointUnits(
        hash_block_size=runner.block_size,
        cache_hit_alignment_tokens=runner.block_size,
        mamba_block_size=runner.block_size,
        alignment=64,
        drop_eagle_block=False,
    )
    # What a stock prefill step can leave in the host buffer.
    runner._prefill_ckpt_offsets_cpu = torch.full(
        (runner.max_num_reqs,), 7, dtype=torch.int32
    )
    offsets = []

    def record(*_args, **_kwargs):
        offsets.append(runner._attn_metadata_builder_ctx.mamba_prefill_ckpt_offsets)
        return contextlib.nullcontext()

    monkeypatch.setattr(controller_mod, "set_forward_context", record)
    shapes = DecodeShape.all_decode_shapes(runner)
    controller._dry_steps(shapes)
    assert len(offsets) == len(shapes)
    _, uploaded, _ = runner._h2d_reuse["prefill_ckpt_offsets"]
    for shape, got in zip(shapes, offsets):
        assert shape.target_rows == 12
        assert got is uploaded
        assert got.tolist() == [0] * shape.target_rows


@pytest.mark.parametrize("sequence_parallel_moe", [False, True], ids=["off", "on"])
def test_dry_steps_pass_the_stock_dp_token_counts(monkeypatch, sequence_parallel_moe):
    """A device step's forward context gets the DP token counts the stock
    forward gets (`_dp_num_tokens_across_dp`): with sequence-parallel MoE at
    DP 1, the runner's persistent [num_tokens_padded] counts; without it,
    none."""
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    runner, controller = engine.runner, engine.controller
    runner.parallel_config.use_sequence_parallel_moe = sequence_parallel_moe
    counts = []

    def record(*_args, num_tokens, num_tokens_across_dp, **_kwargs):
        counts.append((num_tokens, num_tokens_across_dp))
        return contextlib.nullcontext()

    monkeypatch.setattr(controller_mod, "set_forward_context", record)
    shapes = DecodeShape.all_decode_shapes(runner)
    controller._dry_steps(shapes)
    assert [num_tokens for num_tokens, _ in counts] == [
        shape.num_tokens_padded for shape in shapes
    ]
    for num_tokens, across_dp in counts:
        assert across_dp is runner._dp_num_tokens_across_dp(num_tokens)
        if sequence_parallel_moe:
            assert across_dp.tolist() == [num_tokens]
        else:
            assert across_dp is None


def test_dry_steps_run_each_decode_shape_on_the_null_block(monkeypatch):
    """The warmup's device steps (on TPU only) feed the backbone the metadata
    of `num_reqs` one-token requests on the null block, and leave the slots
    as they were."""
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    runner, controller = engine.runner, engine.controller
    slots = controller.slots
    metadata = []

    def record(attn_metadata, *_args, **_kwargs):
        metadata.append(attn_metadata["attn.0"])
        return contextlib.nullcontext()

    monkeypatch.setattr(controller_mod, "set_forward_context", record)
    shapes = DecodeShape.all_decode_shapes(runner)
    before = [t.clone() for t in (slots.num_computed, slots.last_token)]
    controller._dry_steps(shapes)
    assert len(metadata) == len(shapes)
    for shape, md in zip(shapes, metadata):
        num_reqs = shape.num_reqs
        assert md.request_distribution.tolist() == [num_reqs] * 3
        assert md.seq_lens[:num_reqs].tolist() == [1] * num_reqs
        assert not md.seq_lens[num_reqs:].any() and not md.block_tables.any()
    assert all(
        torch.equal(a, b)
        for a, b in zip(before, (slots.num_computed, slots.last_token))
    )


def test_dry_steps_need_no_ascending_shape_order(monkeypatch):
    """Each dry step marks only its own `num_reqs` rows live, so a shape that
    runs after a larger one feeds the backbone no rows left from it."""
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    runner, controller = engine.runner, engine.controller
    metadata = []

    def record(attn_metadata, *_args, **_kwargs):
        metadata.append(attn_metadata["attn.0"])
        return contextlib.nullcontext()

    monkeypatch.setattr(controller_mod, "set_forward_context", record)
    shapes = DecodeShape.all_decode_shapes(runner)[::-1]
    assert shapes[0].num_reqs > shapes[-1].num_reqs
    controller._dry_steps(shapes)
    assert len(metadata) == len(shapes)
    for shape, md in zip(shapes, metadata):
        num_reqs = shape.num_reqs
        assert md.request_distribution.tolist() == [num_reqs] * 3
        assert md.seq_lens[:num_reqs].tolist() == [1] * num_reqs
        assert not md.seq_lens[num_reqs:].any()


def test_every_token_substitution_has_a_warmed_shape(monkeypatch):
    """Under async scheduling, the stock step after a device step substitutes
    the head's tokens, which come as the stock sampler's int64 [rows, 1]. So
    the stock warmup, as initialize_kv_cache runs it, compiles every
    substitution, and the controller's startup compiles none."""
    seen = spy_token_substitutions(monkeypatch)
    engine = SimEngine(monkeypatch, async_scheduling=True, device=True)
    assert seen == []
    with torch.compiler.set_stance("force_eager"):
        engine.runner._precompile_substitute_placeholder_token()
    warmed = set(seen)
    seen.clear()
    engine.add("a", 5, temperature=0.8)
    engine.run(3)
    device_steps = engine.controller.counters().get("device_steps", 0)
    engine.step()
    assert engine.controller.counters()["device_steps"] == device_steps + 1
    next_tokens = engine.runner._pre_async_results.next_tokens_tpu
    assert next_tokens.dtype == torch.int64 and next_tokens.shape[1:] == (1,)
    assert next_tokens.shape[0] in engine.runner.num_reqs_paddings
    # A new request makes the next step a stock one, after device steps.
    engine.add("b", 3, temperature=0.8)
    engine.run_until_done()
    assert seen and set(seen) <= warmed, set(seen) - warmed


def test_stock_noise_is_the_head_noise(monkeypatch):
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    engine.add("a", 5, temperature=0.8)
    engine.add("b", 3, temperature=0.8)
    engine.run(1)
    controller, slots = engine.controller, engine.controller.slots
    runner = engine.runner
    output = engine.sched.schedule()
    runner._update_states(output)
    controller.on_states_updated(output)
    chunk = controller.stock_chunk_plan(output, 0, 2, 8)
    noise = chunk.uniform(runner.vocab_size)
    for row, req_id in enumerate(runner.input_batch.req_ids[:2]):
        slot = slots.slot_of(req_id)
        position = int(runner.input_batch.num_computed_tokens_cpu[row])
        want = counter_uniform_impl(
            slots.seed_lo[slot : slot + 1],
            slots.seed_hi[slot : slot + 1],
            torch.tensor([position], dtype=torch.int32),
            runner.vocab_size,
        )
        assert torch.equal(noise[row : row + 1], want)


def test_the_stock_noise_program_slices_the_plan_itself(monkeypatch):
    """The stock-path noise program takes a chunk's [P, 4] plan whole, as
    uploaded, with the layout its precompile used: no strided column view of
    the plan enters the compiled program."""
    plans = []
    stock_uniform_impl = controller_mod.stock_uniform_impl

    def spy(seed_lo, seed_hi, plan, vocab_size):
        plans.append(plan)
        return stock_uniform_impl(seed_lo, seed_hi, plan, vocab_size)

    monkeypatch.setattr(controller_mod, "stock_uniform_impl", spy)
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    precompiled = {(tuple(p.shape), p.stride(), p.dtype) for p in plans}
    assert {shape[0] for shape, _, _ in precompiled} == set(
        engine.runner.num_reqs_paddings
    )
    plans.clear()
    engine.add("a", 5, temperature=0.8)
    engine.add("b", 3, temperature=0.8)
    engine.run(1)
    assert len(plans) == 1
    plan = plans[0]
    assert plan.is_contiguous() and plan.shape[1] == 4
    assert (tuple(plan.shape), plan.stride(), plan.dtype) in precompiled


@pytest.mark.tpu_test
def test_the_stock_noise_program_draws_the_host_bits_on_tpu(device):
    """The compiled stock_uniform program, which draws a random stock chunk's
    noise when VLLM_TPU_DEVICE_DECODE is on, gives on TPU the bits the host
    draws for each plan row's slot and position, over a whole padded vocabulary."""
    vocab_size = 248320
    gen = torch.Generator().manual_seed(0)
    seed_lo = torch.randint(-(2**31), 2**31, (9,), dtype=torch.int32, generator=gen)
    seed_hi = torch.randint(-(2**31), 2**31, (9,), dtype=torch.int32, generator=gen)
    # A [P, 4] plan as a stock chunk uploads it, each row's slot and position
    # in its first two columns.
    plan = torch.zeros((8, 4), dtype=torch.int32)
    plan[:, 0] = torch.tensor([8, 0, 3, 3, 7, 1, 5, 2])
    plan[:, 1] = torch.tensor([0, 1, 543, 544, 10239, 2**24 + 1, 2**31 - 1, 7])
    got = stock_uniform(
        seed_lo.to(device), seed_hi.to(device), plan.to(device), vocab_size
    )
    rows = plan[:, 0].long()
    want = counter_uniform_impl(
        seed_lo[rows], seed_hi[rows], plan[:, 1].contiguous(), vocab_size
    )
    mismatches = int((got.cpu().view(torch.int32) != want.view(torch.int32)).sum())
    assert mismatches == 0, f"{mismatches} of {want.numel()} uniforms differ"


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_stock_steps_write_their_outcome_into_the_slots(monkeypatch, async_scheduling):
    """Through the runner's real sample_tokens, each stock step writes every
    live row's computed tokens into its slot, and the sampled token of each
    row that produced one: a greedy, a random and a partly prefilled
    request."""
    engine = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    engine.add("g", 5, temperature=0.0)
    engine.add("r", 3, temperature=0.8)
    engine.add("p", 60, temperature=0.8)
    engine.run(1)
    slots, reqs = engine.controller.slots, engine.sched.reqs
    # The 48-token budget prefills 40 of p's 60 prompt tokens: no token yet.
    p = slots.slot_of("p")
    assert int(slots.num_computed[p]) == 40 == reqs["p"].num_computed
    assert not slots.decode_ready(p)
    for _ in range(3):
        engine.run(1)
        for req_id in "grp":
            slot = slots.slot_of(req_id)
            assert int(slots.num_computed[slot]) == reqs[req_id].num_computed
            assert int(slots.last_token[slot]) == engine.tokens[req_id][-1][-1]
            assert slots.decode_ready(slot)


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        ({"min_p": 0.1}, "unsupported_sampling"),
        ({"logit_bias": {3: 2.0}}, "unsupported_sampling"),
        ({"presence_penalty": 0.5}, "unsupported_sampling"),
        ({"repetition_penalty": 1.2}, "unsupported_sampling"),
        ({"prompt_logprobs": 1}, "prompt_logprobs"),
        ({"min_tokens": 3, "stop_token_ids": [5]}, "min_tokens"),
        ({"allowed_token_ids": [1, 2, 3]}, "unsupported_sampling"),
        ({"logprob_token_ids": [1, 2]}, "unsupported_sampling"),
    ],
    ids=[
        "min_p",
        "logit_bias",
        "penalty",
        "repetition_penalty",
        "prompt_logprobs",
        "min_tokens",
        "allowed_token_ids",
        "logprob_token_ids",
    ],
)
def test_sampling_the_head_cannot_apply_runs_on_the_stock_path(
    monkeypatch, params, reason
):
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    engine.add("a", 5, temperature=0.8)
    engine.run(3)
    assert engine.controller.counters()["device_steps"] == 2
    engine.add("b", 4, temperature=0.8, max_tokens=4, **params)
    engine.run(3)
    counters = engine.controller.counters()
    assert counters["device_steps"] == 2 and counters[reason] == 2, counters
    # Without the request the batch decodes on the device again.
    engine.run_until_done()
    assert engine.controller.counters()["device_steps"] > 2


def test_a_bad_words_request_runs_on_the_stock_path(monkeypatch):
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    engine.add("a", 5, temperature=0.8)
    engine.run(3)
    assert engine.controller.counters()["device_steps"] == 2
    # No tokenizer here: set the token ids SamplingParams derives from it.
    params = SamplingParams(temperature=0.8, max_tokens=4, bad_words=["x"])
    params._bad_words_token_ids = [[5]]
    engine.sched.add("b", [3, 4, 6, 7], params)
    engine.tokens["b"] = [[]]
    engine.logprobs["b"] = [[]]
    engine.run(3)
    counters = engine.controller.counters()
    assert counters["device_steps"] == 2, counters
    assert counters["unsupported_sampling"] == 2, counters


def _track_thinking_budgets(runner, start: int, end: int) -> None:
    """The runner's thinking_token_budget tracker, as __init__ builds it,
    for a reasoning config with one-token start and end markers."""
    runner._thinking_budget = ThinkingBudgetTracker(
        SimpleNamespace(
            enabled=True,
            reasoning_start_token_ids=[start],
            reasoning_end_token_ids=[end],
            natural_reasoning_end_token_ids=[end],
        ),
        max_num_reqs=runner.max_num_reqs,
        device=runner.device,
        upload=lambda key, host: runner._upload_unless_unchanged(
            key, host, non_blocking=False
        ),
    )


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_a_thinking_budget_request_runs_on_the_stock_path(
    monkeypatch, async_scheduling
):
    """The stock sampler enforces thinking_token_budget and the head does
    not: while a request with a budget is in the batch, its steps run on the
    stock path, so the budget ends its thinking as on the stock path. Once it
    finishes, the batch decodes on the device again."""
    start, end = 90, 91
    device = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    stock = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    monkeypatch.setattr(stock.controller, "try_execute", lambda *_args: False)
    for engine in (device, stock):
        _track_thinking_budgets(engine.runner, start, end)
        engine.add("p", 4, temperature=0.8)
        # The prompt opens a thinking section; the budget ends it two tokens in.
        params = SamplingParams(temperature=0.8, max_tokens=5, thinking_token_budget=2)
        engine.sched.add("t", [3, 4, start], params)
        engine.tokens["t"] = [[]]
        engine.logprobs["t"] = [[]]
        engine.run_until_done()
    assert device.tokens == stock.tokens
    assert device.tokens["t"][0][2] == end
    counters = device.controller.counters()
    assert counters["unsupported_sampling"] == 4, counters
    assert counters["device_steps"] == 7, counters


def _track_traces(runner) -> None:
    """The runner's trace replay tracker, as __init__ builds it with
    enable_trace_replay."""
    runner._trace_replay = TraceReplayTracker(
        max_num_reqs=runner.max_num_reqs,
        device=runner.device,
        upload=lambda key, host: runner._upload_unless_unchanged(
            key, host, non_blocking=False
        ),
    )


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_a_trace_replay_request_runs_on_the_stock_path(monkeypatch, async_scheduling):
    """The stock sampler forces a request's trace_decode_token_ids and the
    head does not: while a request with a trace is in the batch, its steps run
    on the stock path, so it returns its trace. Once it finishes, the batch
    decodes on the device again."""
    trace = [11, 22, 33, 44, 55]
    device = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    stock = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    monkeypatch.setattr(stock.controller, "try_execute", lambda *_args: False)
    for engine in (device, stock):
        _track_traces(engine.runner)
        engine.add("p", 4, temperature=0.8)
        # vLLM caps max_tokens at the trace's length.
        engine.add(
            "t", 3, temperature=0.8, max_tokens=len(trace), trace_decode_token_ids=trace
        )
        engine.run_until_done()
    assert device.tokens == stock.tokens
    assert device.tokens["t"] == [trace]
    counters = device.controller.counters()
    assert counters["unsupported_sampling"] == 4, counters
    assert counters["device_steps"] == 7, counters


def test_a_step_without_compiled_programs_runs_on_the_stock_path(monkeypatch):
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    engine.add("a", 5, temperature=0.8)
    engine.run(2)
    registry = set(engine.controller.registry)
    engine.controller.registry.clear()
    engine.run(1)
    assert engine.controller.counters()["unregistered_shape"] == 1
    engine.controller.registry.update(registry)
    engine.run(1)
    assert engine.controller.counters()["device_steps"] == 2


def test_a_step_without_its_head_program_counts_as_an_uncompiled_sampler(
    monkeypatch,
):
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    engine.add("a", 5, temperature=0.8)
    engine.run(2)
    heads = {key for key in engine.controller.registry if key[0] == "decode_head"}
    engine.controller.registry -= heads
    log = MagicMock()
    monkeypatch.setattr(controller_mod, "logger", log)
    engine.run(1)
    counters = engine.controller.counters()
    assert counters["uncompiled_sampler"] == 1, counters
    assert "unregistered_shape" not in counters, counters
    # The warning names the batch's sampler graph and logprob width.
    (call,) = log.warning_once.call_args_list
    assert call.args[1:] == ("random", "none")
    engine.controller.registry |= heads
    engine.run(1)
    assert engine.controller.counters()["device_steps"] == 2


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_serving_runs_only_the_head_programs_the_selection_compiled(
    monkeypatch, async_scheduling
):
    """With only random sampling and the sampled token's logprob compiled,
    the head runs only that program; a greedy batch and a batch that asks
    for no logprobs run on the stock path and sample what it samples."""
    monkeypatch.setenv(SAMPLERS, "random")
    monkeypatch.setenv(LOGPROBS, "sampled")
    ran = []
    decode_head = controller_mod.decode_head

    def spy(logits, *args, variant, null_slot):
        ran.append(head_key(logits.shape[0], variant))
        return decode_head(logits, *args, variant=variant, null_slot=null_slot)

    monkeypatch.setattr(controller_mod, "decode_head", spy)
    device = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    stock = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    monkeypatch.setattr(stock.controller, "try_execute", lambda *_args: False)
    for engine in (device, stock):
        engine.add("r", 5, temperature=0.8, logprobs=0)
        engine.run_until_done()
        engine.add("g", 4, temperature=0.0, logprobs=0)
        engine.add("h", 6, temperature=0.0, logprobs=0)
        engine.run_until_done()
        engine.add("n", 3, temperature=0.8)
        engine.run_until_done()
    assert device.tokens == stock.tokens
    assert device.logprobs == stock.logprobs
    compiled = {key for key in device.controller.registry if key[0] == "decode_head"}
    assert {key[2] for key in compiled} == {SamplerVariant(False, 0, False, 0)}
    assert ran and set(ran) <= compiled
    # 3 prompt steps; r's 11 decode steps on the device; the 11 of g and h
    # (greedy) and the 11 of n (no logprobs) on the stock path.
    assert device.controller.counters() == {
        "not_pure_decode": 3,
        "device_steps": 11,
        "uncompiled_sampler": 22,
    }
    assert len(ran) == 11


def test_a_caller_in_inference_mode_still_decodes_on_the_device(monkeypatch):
    """Warmup ran outside inference mode and serving runs inside it: the
    steps are not refused as unregistered shapes, and sample what the stock
    path samples."""
    device = SimEngine(monkeypatch, async_scheduling=True, device=True)
    stock = SimEngine(monkeypatch, async_scheduling=True, device=True)
    monkeypatch.setattr(stock.controller, "try_execute", lambda *_args: False)
    with torch.inference_mode():
        for engine in (device, stock):
            engine.add("a", 5, temperature=0.8, logprobs=0)
            engine.add("b", 3, temperature=0.0)
            engine.run_until_done()
    assert device.tokens == stock.tokens
    assert device.logprobs == stock.logprobs
    counters = device.controller.counters()
    assert "unregistered_shape" not in counters, counters
    assert counters["device_steps"] >= 8, counters


def _decode_ready_step(monkeypatch):
    """An engine whose request "a" decoded on the device once, and its next
    pure-decode step after the state update."""
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    engine.add("a", 5, temperature=0.8)
    engine.run(2)
    assert engine.controller.counters()["device_steps"] == 1
    return engine, engine.sched.schedule()


def test_a_row_with_tokens_left_to_compute_runs_on_the_stock_path(monkeypatch):
    """A device step keeps every row's token; a row whose token the stock
    path would discard (it has tokens to compute after this one) sends the
    step to the stock path before the forward."""
    engine, output = _decode_ready_step(monkeypatch)
    runner, controller = engine.runner, engine.controller
    runner._update_states(output)
    controller.on_states_updated(output)
    assert not isinstance(controller._plan_step(output, 1), str)
    runner.input_batch.num_tokens_no_spec[runner.input_batch.req_id_to_index["a"]] += 1
    assert controller._plan_step(output, 1) == SLOT_NOT_READY


def test_a_negative_max_num_logprobs_runs_on_the_stock_path(monkeypatch):
    """A batch whose max_num_logprobs is below 0 runs on the stock path,
    where main's max_num_logprobs == -1 check applies, as with the flag
    off. No real request gets here: the input batch stores logprobs=-1 as
    the vocab size. The test sets -1 on the batch to keep this guard in
    _unsupported_sampling under test."""
    engine, output = _decode_ready_step(monkeypatch)
    runner, controller = engine.runner, engine.controller
    runner._update_states(output)
    controller.on_states_updated(output)
    assert not isinstance(controller._plan_step(output, 1), str)
    runner.input_batch.num_logprobs["a"] = -1
    assert controller._plan_step(output, 1) == controller_mod.UNSUPPORTED_SAMPLING


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("has_structured_output_requests", True, STRUCTURED_OUTPUT),
        ("scheduled_encoder_inputs", {"a": [0]}, ENCODER_OR_KV),
        ("kv_connector_metadata", object(), ENCODER_OR_KV),
    ],
    ids=["structured_output", "encoder_inputs", "kv_connector"],
)
def test_structured_output_encoder_and_kv_steps_run_on_the_stock_path(
    monkeypatch, field, value, reason
):
    engine, output = _decode_ready_step(monkeypatch)
    runner, controller = engine.runner, engine.controller
    runner._update_states(output)
    controller.on_states_updated(output)
    assert not isinstance(controller._plan_step(output, 1), str)
    setattr(output, field, value)
    assert controller._plan_step(output, 1) == reason
    # Only the KV connector step also turns device steps off.
    assert controller.enabled == (field != "kv_connector_metadata")


@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
def test_a_kv_connector_step_turns_the_path_off(monkeypatch, tensor_parallel_size):
    """The static gates keep KV transfer off. The slots follow a request's
    block ids by their count alone, which holds for vLLM's own block updates
    only, so a step that still carries KV connector metadata runs on the
    stock path and turns device steps off, or stops a tensor parallel
    engine. A step with encoder inputs only runs on the stock path."""
    engine, output = _decode_ready_step(monkeypatch)
    runner, controller = engine.runner, engine.controller
    runner.parallel_config.tensor_parallel_size = tensor_parallel_size
    runner._update_states(output)
    controller.on_states_updated(output)
    output.scheduled_encoder_inputs = {"a": [0]}
    assert controller._plan_step(output, 1) == ENCODER_OR_KV
    assert controller.enabled
    output.scheduled_encoder_inputs = {}
    output.kv_connector_metadata = object()
    if tensor_parallel_size > 1:
        with pytest.raises(DeviceDecodeInvariantError, match="KV connector"):
            controller._plan_step(output, 1)
        return
    assert controller._plan_step(output, 1) == ENCODER_OR_KV
    assert not controller.enabled
    assert "KV connector metadata" in controller.disabled_reason


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_a_two_chunk_step_runs_on_the_stock_path(monkeypatch, async_scheduling):
    """With 12 attention rows, 14 requests decode in two stock chunks. Once
    two of them finish, the other 12 decode on the device, and both paths
    sample the same tokens."""
    device = SimEngine(
        monkeypatch, async_scheduling=async_scheduling, device=True, target_rows=12
    )
    stock = SimEngine(
        monkeypatch, async_scheduling=async_scheduling, device=True, target_rows=12
    )
    monkeypatch.setattr(stock.controller, "try_execute", lambda *_args: False)
    for e in (device, stock):
        for i in range(14):
            e.add(f"r{i:02d}", 3, temperature=0.8, max_tokens=2 if i < 2 else 6)
        e.run_until_done()
    assert device.tokens == stock.tokens
    counters = device.controller.counters()
    assert counters["multi_chunk"] >= 1 and counters["device_steps"] >= 1, counters


def test_a_device_step_that_would_drop_its_token_stops_the_engine(monkeypatch):
    """The step's slot has already advanced, so the step fails closed."""
    engine, output = _decode_ready_step(monkeypatch)
    runner = engine.runner
    with torch.compiler.set_stance("force_eager"):
        assert TPUModelRunner.execute_model(runner, output) is None
        assert isinstance(runner.execute_model_state, DeviceDecodeState)
        runner.requests["a"].output_token_ids.append(0)
        with pytest.raises(DeviceDecodeInvariantError, match="tokens to compute"):
            TPUModelRunner.sample_tokens(runner, None)


def test_a_device_step_reads_no_stale_stock_host_inputs(monkeypatch):
    """Device steps leave the stock path's host query_start_loc as the last
    stock step wrote it. Nothing on a device step reads it (the default
    layout plan reads only the token paddings), so overwriting it before
    every step changes nothing."""
    device = SimEngine(monkeypatch, async_scheduling=True, device=True)
    stock = SimEngine(monkeypatch, async_scheduling=True, device=True)
    monkeypatch.setattr(stock.controller, "try_execute", lambda *_args: False)
    for engine in (device, stock):
        engine.add("a", 5, temperature=0.8, max_tokens=14)
        engine.add("b", 9, temperature=0.8)
    for _ in range(3):
        for engine in (device, stock):
            engine.step()
    for engine in (device, stock):
        engine.add("c", 4, temperature=0.8, max_tokens=8)
    for _ in range(60):
        if not (device.sched.reqs or stock.sched.reqs):
            break
        device.runner.query_start_loc_np[:] = -7
        device.step()
        stock.step()
    else:
        raise AssertionError("requests left after 60 steps")
    assert device.tokens == stock.tokens
    assert device.controller.counters()["device_steps"] >= 8


def test_a_device_step_hands_its_request_count_to_the_padding_mask(monkeypatch):
    """A device step records one token per request for the MoE padding mask
    (`_token_padding_update`), not the count the last stock step left: here
    a prefill of 8 tokens, then a device step of 2 requests."""
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    runner = engine.runner
    runner._token_padding_state = SimpleNamespace(update=MagicMock())
    engine.add("a", 5, temperature=0.8)
    engine.add("b", 3, temperature=0.8)
    engine.run(2)
    assert engine.controller.counters()["device_steps"] == 1
    shape = DecodeShape.for_batch(runner, 2)
    calls = [c.args for c in runner._token_padding_state.update.call_args_list]
    # The prefill's 8 tokens in the 16-token bucket, then the device step's.
    assert calls == [(8, 16), (2, shape.num_tokens_padded)]


@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
def test_a_slot_that_keeps_disagreeing_turns_the_path_off(
    monkeypatch, tensor_parallel_size
):
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    engine.runner.parallel_config.tensor_parallel_size = tensor_parallel_size
    engine.add("a", 5, temperature=0.8)
    engine.run(2)
    slots = engine.controller.slots

    def drifted(runner, num_reqs):
        slots.last_mismatch_req_id = "a"
        return MIRROR_MISMATCH

    monkeypatch.setattr(slots, "mismatch_reason", drifted)
    engine.run(2)
    assert engine.controller.enabled
    if tensor_parallel_size > 1:
        with pytest.raises(DeviceDecodeInvariantError, match="3 checks in a row"):
            engine.step()
        return
    engine.run(1)
    assert not engine.controller.enabled
    assert "3 checks in a row" in engine.controller.disabled_reason
    assert engine.controller.counters()[MIRROR_MISMATCH] == 3


def test_a_check_where_the_mirrors_agree_ends_the_mismatch_run(monkeypatch):
    """Three separate rollbacks of one request keep device steps on when a
    check where every mirror agrees follows each of them, even with no
    device step in between."""
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    engine.add("a", 5, temperature=0.8, max_tokens=20)
    engine.run(2)
    controller = engine.controller
    slots = controller.slots
    agrees = slots.mismatch_reason
    checks = []

    def every_other_check_drifts(runner, num_reqs):
        checks.append(num_reqs)
        if len(checks) % 2:
            slots.last_mismatch_req_id = "a"
            return MIRROR_MISMATCH
        return agrees(runner, num_reqs)

    monkeypatch.setattr(slots, "mismatch_reason", every_other_check_drifts)
    # With no compiled programs, a step whose check passes still runs on the
    # stock path, so no device step ends the run.
    registry = set(controller.registry)
    controller.registry.clear()
    engine.run(6)
    counters = controller.counters()
    assert counters[MIRROR_MISMATCH] == 3, counters
    assert counters["unregistered_shape"] == 3, counters
    assert controller.enabled, controller.disabled_reason
    monkeypatch.setattr(slots, "mismatch_reason", agrees)
    controller.registry.update(registry)
    engine.run(1)
    assert controller.counters()["device_steps"] == 2


def test_a_preempted_request_leaves_the_logits_processor_requests(monkeypatch):
    """A preempted request leaves `_logits_processor_reqs` with its slot, as
    a finished one does, and is back in it once it resumes as a new
    request."""
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    runner, controller = engine.runner, engine.controller

    def update_states():
        output = engine.sched.schedule()
        runner._update_states(output)
        controller.on_states_updated(output)

    engine.add("b", 5, temperature=0.8, min_p=0.1)
    update_states()
    assert controller._logits_processor_reqs == {"b"}
    engine.sched.preempt("b")
    update_states()
    assert controller.slots.slot_of("b") == NO_SLOT
    assert controller._logits_processor_reqs == set()
    update_states()
    assert controller.slots.slot_of("b") != NO_SLOT
    assert controller._logits_processor_reqs == {"b"}


def test_a_zero_token_step_frees_the_slots_it_preempts(monkeypatch):
    engine = SimEngine(monkeypatch, async_scheduling=False, device=True)
    engine.add("a", 5, temperature=0.8)
    engine.run(2)
    assert engine.controller.slots.slot_of("a") != NO_SLOT
    engine.sched.preempt("a")
    output = engine.step()
    assert output.total_num_scheduled_tokens == 0
    assert engine.controller.slots.slot_of("a") == NO_SLOT


def _verify_engine(monkeypatch, *, async_scheduling=False, verify_every=1):
    monkeypatch.setenv(VERIFY_FLAG, str(verify_every))
    engine = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    reference = SimEngine(monkeypatch, async_scheduling=async_scheduling, device=True)
    monkeypatch.setattr(reference.controller, "try_execute", lambda *_args: False)
    for e in (engine, reference):
        # "a" finishes first; "b" then decodes alone, all greedy with one
        # logprob column.
        e.add("a", 5, temperature=0.8, logprobs=2, max_tokens=6)
        e.add("b", 9, temperature=0.0, logprobs=0)
        e.run(3)
    return engine, reference


@pytest.mark.parametrize("verify_every", [0, 1, 3])
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_verify_mode_checks_every_nth_device_step(
    monkeypatch, async_scheduling, verify_every
):
    engine, reference = _verify_engine(
        monkeypatch, async_scheduling=async_scheduling, verify_every=verify_every
    )
    controller = engine.controller
    variants = []
    verify_head = controller._verify_head

    def recording(state, copy_state):
        variants.append(state.variant)
        return verify_head(state, copy_state)

    monkeypatch.setattr(controller, "_verify_head", recording)
    for e in (engine, reference):
        e.run_until_done()
    assert engine.tokens == reference.tokens
    assert engine.logprobs == reference.logprobs
    counters = controller.counters()
    device_steps = counters["device_steps"]
    assert device_steps > 3, counters
    verified = {0: 0, 1: device_steps, 3: (device_steps + 2) // 3}[verify_every]
    assert counters.get("verify_steps", 0) == verified, counters
    assert counters.get("verify_mismatches", 0) == 0
    assert controller.enabled
    if verify_every == 1:
        # Random rows while "a" runs, then all-greedy steps whose one logprob
        # column the stock logprobs are trimmed to.
        assert any(not v.all_greedy for v in variants), variants
        assert any(v.all_greedy and v.num_logprobs == 0 for v in variants), variants


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_verify_mode_after_a_two_chunk_stock_step(monkeypatch, async_scheduling):
    """With 12 attention rows, 14 requests prefill and decode in two stock
    chunks, the first padded to 16 rows. Two requests then finish and the
    other 12 decode on the device: verify mode must look each request's
    previous token up where the stock substitution would, in the padded
    chunks, not in the trimmed host copy."""
    monkeypatch.setenv(VERIFY_FLAG, "1")
    engine = SimEngine(
        monkeypatch, async_scheduling=async_scheduling, device=True, target_rows=12
    )
    reference = SimEngine(
        monkeypatch, async_scheduling=async_scheduling, device=True, target_rows=12
    )
    monkeypatch.setattr(reference.controller, "try_execute", lambda *_args: False)
    for e in (engine, reference):
        for i in range(14):
            e.add(f"r{i:02d}", 3, temperature=0.8, max_tokens=2 if i < 2 else 6)
        e.run_until_done()
    assert engine.tokens == reference.tokens
    counters = engine.controller.counters()
    assert counters["multi_chunk"] >= 1 and counters["device_steps"] >= 1, counters
    assert counters["verify_steps"] == counters["device_steps"], counters
    assert counters.get("verify_mismatches", 0) == 0, counters
    assert engine.controller.enabled, engine.controller.disabled_reason


def test_verify_mode_copies_padded_tensors(monkeypatch):
    """Verify mode copies whole bucketed tensors to the host and trims them
    there: a device slice to the live request count would compile a program
    per count."""
    engine, _ = _verify_engine(monkeypatch)
    controller = engine.controller
    copies: list[tuple[int, tuple[int, ...]]] = []
    live: list[int] = []
    tensor_cpu = torch.Tensor.cpu

    def cpu(self, *args, **kwargs):
        if live:
            copies.append((live[-1], tuple(self.shape)))
        return tensor_cpu(self, *args, **kwargs)

    def recording(method):
        def run(*args, **kwargs):
            live.append(engine.runner.input_batch.num_reqs)
            try:
                return method(*args, **kwargs)
            finally:
                live.pop()

        return run

    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    for name in ("_input_mismatch", "_verify_head"):
        monkeypatch.setattr(controller, name, recording(getattr(controller, name)))
    engine.run_until_done()
    assert controller.counters().get("verify_mismatches", 0) == 0
    assert copies
    # Every copy keeps a bucketed leading dimension (8 rows or more), above
    # the live request count.
    assert all(shape[0] >= 8 > num_reqs for num_reqs, shape in copies), copies


@pytest.mark.parametrize(
    ("corrupt", "reason"),
    [("last_token", "input token"), ("block_table", "stale block table row")],
)
def test_verify_mode_catches_a_corrupt_slot_before_the_forward(
    monkeypatch, corrupt, reason
):
    engine, reference = _verify_engine(monkeypatch)
    slots = engine.controller.slots
    slot = slots.slot_of("a")
    if corrupt == "last_token":
        slots.last_token[slot] += 1
    else:
        slots.block_tables[0][slot, 0] += 1
    for e in (engine, reference):
        e.run_until_done()
    # The step ran on the stock path, which samples what the slots would have.
    assert engine.tokens == reference.tokens
    assert engine.logprobs == reference.logprobs
    assert not engine.controller.enabled
    assert reason in engine.controller.disabled_reason
    counters = engine.controller.counters()
    assert counters["verify_mismatches"] == counters["verify_input_mismatch"] == 1


def _sample_a_wrong_first_token(monkeypatch, engine):
    """Makes every device step sample a wrong token for its first row, kept
    wherever a device step keeps its tokens: the copied buffer, the tokens
    the next step substitutes and the slot."""
    decode_head = controller_mod.decode_head

    def wrong_first_token(*args, **kwargs):
        tokens, packed = decode_head(*args, **kwargs)
        wrong = (int(packed[0, 0]) + 1) % engine.runner.vocab_size
        packed[0, 0] = wrong
        tokens[0] = wrong
        engine.controller.slots.last_token[int(args[1][0])] = wrong
        return tokens, packed

    monkeypatch.setattr(controller_mod, "decode_head", wrong_first_token)


def _return_a_wrong_first_logprob(monkeypatch, bit: int = 22):
    """Makes every device step return a wrong logprob for its first row: one
    bit of the sampled token's logprob value flipped in the copied buffer.
    Bit 22, the top mantissa bit, moves it by a quarter or more; bit 0 by one
    ULP, which verify mode allows."""
    decode_head = controller_mod.decode_head

    def wrong_first_logprob(*args, **kwargs):
        tokens, packed = decode_head(*args, **kwargs)
        cols = (packed.shape[1] - 3) // 2
        assert cols > 0, "the step returns no logprobs"
        packed[0, 2 + cols] ^= 1 << bit
        return tokens, packed

    monkeypatch.setattr(controller_mod, "decode_head", wrong_first_logprob)


@pytest.mark.parametrize("kind", ["token", "logprobs"])
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_verify_mode_returns_the_stock_results_after_a_wrong_sample(
    monkeypatch, async_scheduling, kind
):
    engine, reference = _verify_engine(monkeypatch, async_scheduling=async_scheduling)
    if kind == "token":
        _sample_a_wrong_first_token(monkeypatch, engine)
    else:
        _return_a_wrong_first_logprob(monkeypatch)
    for _ in range(10):
        engine.step()
        if engine.controller.counters().get("verify_mismatches"):
            break
    else:
        raise AssertionError("no verify mismatch in 10 steps")
    # The mismatch step wrote the stock token into the slot of its first row.
    slots = engine.controller.slots
    req_id = engine.runner.input_batch.req_ids[0]
    assert int(slots.last_token[slots.slot_of(req_id)]) == engine.tokens[req_id][0][-1]
    for e in (engine, reference):
        e.run_until_done()
    assert engine.tokens == reference.tokens
    assert engine.logprobs == reference.logprobs
    assert engine.controller.counters()["verify_mismatches"] == 1
    assert not engine.controller.enabled
    reason = "sampled token" if kind == "token" else "logprobs differ"
    assert reason in engine.controller.disabled_reason


def test_a_verify_mismatch_parks_the_stock_tokens_in_a_warmed_shape(monkeypatch):
    """Under async scheduling, the step after a verify mismatch substitutes
    the stock tokens the mismatch step returned. They keep the stock
    sampler's int64 [P, 1] shape, which the stock warmup compiled."""
    seen = spy_token_substitutions(monkeypatch)
    engine, _ = _verify_engine(monkeypatch, async_scheduling=True)
    seen.clear()
    with torch.compiler.set_stance("force_eager"):
        # The stock warmup, as initialize_kv_cache runs it.
        engine.runner._precompile_substitute_placeholder_token()
    warmed = set(seen)
    _sample_a_wrong_first_token(monkeypatch, engine)
    for _ in range(10):
        engine.step()
        if engine.controller.counters().get("verify_mismatches"):
            break
    else:
        raise AssertionError("no verify mismatch in 10 steps")
    seen.clear()
    engine.run_until_done()
    assert engine.controller.counters()["verify_mismatches"] == 1
    assert seen and set(seen) <= warmed, set(seen) - warmed


def test_verify_mode_stops_a_tensor_parallel_engine(monkeypatch):
    engine, _ = _verify_engine(monkeypatch)
    engine.runner.parallel_config.tensor_parallel_size = 2
    slots = engine.controller.slots
    slots.last_token[slots.slot_of("a")] += 1
    with pytest.raises(DeviceDecodeInvariantError, match="input token"):
        engine.step()


def test_a_wrong_sample_stops_a_tensor_parallel_engine(monkeypatch):
    engine, _ = _verify_engine(monkeypatch)
    engine.runner.parallel_config.tensor_parallel_size = 2
    _sample_a_wrong_first_token(monkeypatch, engine)
    with pytest.raises(DeviceDecodeInvariantError, match="not a tie"):
        engine.run_until_done()


def _tie_the_top_logit_of_every_row(monkeypatch):
    """Gives each row's top logit a twin at another token, so that a greedy
    row has two argmaxes."""
    compute_logits = FakeModel.compute_logits

    def tied(self, hidden_states):
        logits = compute_logits(self, hidden_states)
        top = logits.max(dim=-1, keepdim=True)
        twin = (top.indices + VOCAB // 2) % VOCAB
        return logits.scatter(-1, twin, top.values)

    monkeypatch.setattr(FakeModel, "compute_logits", tied)


def _break_ties_at_the_last_index(monkeypatch):
    """Makes the head take the last of tied maxima, not the first as the stock
    sampler does: the same sampler on the vocabulary reversed."""
    sample = head_mod.sample_from_logits_impl

    def last_index_on_ties(logits, temperatures, u, *args, **kwargs):
        flipped = sample(logits.flip(-1), temperatures, u.flip(-1), *args, **kwargs)
        return logits.shape[-1] - 1 - flipped

    monkeypatch.setattr(head_mod, "sample_from_logits_impl", last_index_on_ties)


@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
def test_verify_mode_takes_a_greedy_tie(monkeypatch, tensor_parallel_size):
    """A greedy row whose two top logits are equal may sample either. Here
    the head takes the other one than the stock sampler on every greedy row:
    the token, its logprob and its rank differ only by the tie, so no check
    fails and the path stays on, with tensor parallelism too."""
    _tie_the_top_logit_of_every_row(monkeypatch)
    engine, _ = _verify_engine(monkeypatch)
    engine.runner.parallel_config.tensor_parallel_size = tensor_parallel_size
    _break_ties_at_the_last_index(monkeypatch)
    engine.run_until_done()
    counters = engine.controller.counters()
    assert counters.get("verify_mismatches", 0) == 0, engine.controller.disabled_reason
    assert counters[VERIFY_TIES] > 0, counters
    assert engine.controller.enabled
    # "b" is greedy. From the fourth step on the head takes the later of each
    # row's two tied tokens, which is in the upper half of the vocabulary.
    later = engine.tokens["b"][0][3:]
    assert later and all(token >= VOCAB // 2 for token in later), engine.tokens


def test_verify_mode_takes_a_logprob_one_ulp_off(monkeypatch):
    """A device step whose sampled-token logprob is one ULP off the stock
    one is no mismatch (`_LOGPROB_ULPS`): the device results stand and the
    path stays on."""
    engine, reference = _verify_engine(monkeypatch)
    verified_before = engine.controller.counters()["verify_steps"]
    _return_a_wrong_first_logprob(monkeypatch, bit=0)
    log = MagicMock()
    monkeypatch.setattr(controller_mod, "logger", log)
    for e in (engine, reference):
        e.run_until_done()
    assert engine.tokens == reference.tokens
    assert engine.logprobs != reference.logprobs
    counters = engine.controller.counters()
    assert counters.get("verify_mismatches", 0) == 0, engine.controller.disabled_reason
    # Every step verified after the change differs by that ULP.
    verified = counters["verify_steps"] - verified_before
    assert counters[VERIFY_TIES] == verified > 1, counters
    assert engine.controller.enabled
    # The first tie is logged once, at info level; the later ones only count.
    ties = [c for c in log.info.call_args_list if "verify_ties" in c.args[0]]
    assert len(ties) == 1, log.info.call_args_list


def test_verify_scores_draw_the_stock_noise_again(monkeypatch):
    """On a random step, the scores verify mode checks a tie on use the
    noise and sampling params the stock sampler got, row for row: the host
    draws each row's noise from its slot's seed and its position."""
    engine, _ = _verify_engine(monkeypatch)
    runner = engine.runner
    sample = runner.sample_from_logits_func
    stock_inputs = []

    def recording(logits, temperatures, u, top_k, top_p, **kwargs):
        stock_inputs.append((logits, temperatures, u, top_k, top_p))
        return sample(logits, temperatures, u, top_k, top_p, **kwargs)

    monkeypatch.setattr(runner, "sample_from_logits_func", recording)
    head_mismatch = controller_mod._head_mismatch
    checked = []

    def checking(copy_state, stock_tokens, stock_logprobs, scores):
        if not scores.variant.all_greedy:
            logits, temperatures, u, top_k, top_p = stock_inputs[-1]
            rows = np.arange(stock_tokens.shape[0])
            live = torch.from_numpy(rows)
            want = controller_mod._sampling_scores(
                logits[live],
                temperatures[live],
                u[live],
                top_k[live],
                top_p[live],
                scores.variant,
            )
            assert torch.equal(scores.noise_rows(rows, logits.shape[-1]), u[live])
            assert torch.equal(scores.score_rows(rows), want)
            checked.append(rows.size)
        return head_mismatch(copy_state, stock_tokens, stock_logprobs, scores)

    monkeypatch.setattr(controller_mod, "_head_mismatch", checking)
    engine.run_until_done()
    assert checked and engine.controller.counters().get("verify_mismatches", 0) == 0


# Per-row (temperature, top_k, top_p) and the variant the stock sampler picks:
# no top-k/top-p, top-k/top-p, and top-k candidates.
_SCORE_CASES = {
    "random": ([(0.7, 0, 1.0), (0.0, 0, 1.0), (1.3, 0, 1.0)], (False, 0, False)),
    "top_k_top_p": ([(0.7, 5, 1.0), (0.0, 0, 0.9), (1.0, 3, 0.8)], (False, 0, True)),
    "candidates": ([(0.7, 1, 1.0), (1.0, 2, 0.9), (0.0, 2, 1.0)], (False, 4, True)),
}


@pytest.mark.parametrize("case", list(_SCORE_CASES))
def test_sampling_scores_take_the_stock_samplers_argmax(case):
    """`_sampling_scores` is the stock sampler's math up to its argmax."""
    rows, flags = _SCORE_CASES[case]
    variant = SamplerVariant(*flags, NO_LOGPROBS)
    gen = torch.Generator().manual_seed(len(case))
    num_rows, vocab = 48, 8 * CANDIDATE_BLOCK
    params = [rows[i % len(rows)] for i in range(num_rows)]
    temperatures = torch.tensor([[t] for t, _, _ in params], dtype=torch.bfloat16)
    top_k = torch.tensor([[k] for _, k, _ in params], dtype=torch.int32)
    top_p = torch.tensor([[p] for _, _, p in params])
    logits = (torch.randn(num_rows, vocab, generator=gen) * 3).to(torch.bfloat16)
    u = torch.rand(num_rows, vocab, generator=gen)
    scores = controller_mod._sampling_scores(
        logits, temperatures, u, top_k, top_p, variant
    )
    tokens = sample_from_logits_impl(
        logits,
        temperatures,
        u,
        top_k,
        top_p,
        all_greedy=False,
        topk_candidates=variant.topk_candidates,
        apply_topk_topp=variant.apply_topk_topp,
    )
    assert torch.equal(scores.argmax(dim=-1, keepdim=True), tokens)


def _copied(tokens, logprobs=None):
    """The parts of a landed device-step copy that `_head_mismatch` reads."""
    return SimpleNamespace(
        wait=lambda: None,
        sampled_token_ids_cpu=torch.tensor(tokens, dtype=torch.int64).view(-1, 1),
        packed_logprobs=lambda: logprobs,
    )


def _random_scores(logits, temperature=0.7):
    """`_StockScores` of a random step without top-k/top-p over `logits`,
    every row at `temperature`."""
    rows = logits.shape[0]
    scores = controller_mod._StockScores(
        logits, SamplerVariant(False, 0, False, NO_LOGPROBS)
    )
    scores.set_sampler_inputs(
        (
            torch.full((rows, 1), temperature, dtype=logits.dtype),
            torch.zeros((rows, 1), dtype=torch.int32),
            torch.ones((rows, 1)),
        ),
        (torch.zeros(rows + 1, dtype=torch.int32),) * 2,
        np.arange(rows, dtype=np.int32),
        np.zeros(rows, dtype=np.int32),
    )
    return scores


def test_a_sampled_row_is_a_tie_only_where_its_scores_tie(monkeypatch):
    """A sampled row may differ where both tokens' scores, the tempered
    logits plus the noise, equal the row's maximum: here two tokens of equal
    logits draw equal noise. Where the noise differs, so do the scores, and
    the row must match."""
    vocab = 16
    logits = torch.zeros((8, vocab), dtype=torch.bfloat16)
    logits[0, [3, 9]] = 4.0
    scores = _random_scores(logits)
    u = torch.full((1, vocab), 0.5)
    u[0, [3, 9]] = 0.999
    monkeypatch.setattr(scores, "noise_rows", lambda rows, vocab_size: u)
    stock = torch.tensor([[3]])
    assert controller_mod._head_mismatch(_copied([9]), stock, None, scores) == (
        None,
        True,
    )
    assert controller_mod._head_mismatch(_copied([3]), stock, None, scores) == (
        None,
        False,
    )
    u[0, 9] = 0.998
    mismatch, differs = controller_mod._head_mismatch(_copied([9]), stock, None, scores)
    assert differs and "sampled token 9 on the device and 3" in mismatch
    # A token outside the vocabulary is no tie either.
    mismatch, _ = controller_mod._head_mismatch(_copied([vocab]), stock, None, scores)
    assert "not a tie" in mismatch


def test_a_token_outside_the_vocabulary_is_reported_on_its_own_row(monkeypatch):
    """Row 0 differs from the stock token by a tie and row 1 sampled a token
    outside the vocabulary: the mismatch names row 1, not the tied row 0."""
    vocab = 16
    logits = torch.zeros((8, vocab), dtype=torch.bfloat16)
    logits[0, [5, 7]] = 4.0
    scores = _random_scores(logits)
    u = torch.full((1, vocab), 0.5)
    u[0, [5, 7]] = 0.999
    monkeypatch.setattr(scores, "noise_rows", lambda rows, vocab_size: u)
    stock = torch.tensor([[7], [3]])
    # Row 0 alone is a tie.
    assert controller_mod._head_mismatch(_copied([5, 3]), stock, None, scores) == (
        None,
        True,
    )
    mismatch, differs = controller_mod._head_mismatch(
        _copied([5, -1]), stock, None, scores
    )
    assert differs
    assert mismatch == (
        "request row 1 sampled token -1 on the device and 3 on the stock path, "
        "not a tie"
    )


def _logprob_lists(ids, values, ranks):
    return LogprobsLists(
        logprob_token_ids=np.array(ids, dtype=np.int32),
        logprobs=np.array(values, dtype=np.float32),
        sampled_token_ranks=np.array(ranks, dtype=np.int32),
    )


def _greedy_logprob_case(top=5):
    """One greedy row of logits with ties at 8 and at 6, its stock logprobs
    (the sampled token 1, then the top `top`) and the scores over it."""
    logits = torch.zeros((8, 16), dtype=torch.bfloat16)
    logits[0, 1:8] = torch.tensor([9, 8, 8, 7, 6, 6, 6], dtype=torch.bfloat16)
    logprobs = torch.log_softmax(logits[0].float(), dim=-1).numpy()
    ids = [1, *range(1, top + 1)]
    stock = _logprob_lists([ids], [logprobs[ids]], [1])
    scores = controller_mod._StockScores(logits, SamplerVariant(True, 0, True, top))
    return logprobs, stock, scores


@pytest.mark.parametrize(
    ("ids", "reason"),
    [
        ([1, 1, 3, 2, 4, 5], None),  # 2 and 3 tie at 8
        ([1, 1, 2, 3, 4, 7], None),  # 5, 6 and 7 tie at 6, at the cut
        ([1, 2, 1, 3, 4, 5], "top logprob ids"),  # 9 and 8
        ([1, 1, 2, 3, 4, 0], "top logprob ids"),  # token 0's logit is 0
        ([1, 1, 2, 3, 4, 99], "top logprob ids"),  # outside the vocabulary
        ([2, 1, 2, 3, 4, 5], "the sampled token's id"),
        ([1, 1, 2, 2, 4, 5], "top logprob ids"),  # 2 twice in the tie at 8
        # The top 6: 5 and 6 tie at 6, at the cut.
        ([1, 1, 2, 3, 4, 5, 7], None),  # 7 ties with 6
        ([1, 1, 2, 3, 4, 5, 5], "top logprob ids"),  # 5 twice at the cut
    ],
)
def test_logprob_ids_may_move_only_among_equal_logits(ids, reason):
    logprobs, stock, scores = _greedy_logprob_case(len(ids) - 1)
    values = [logprobs[i] if i < 16 else 0.0 for i in ids]
    dev = _logprob_lists([ids], [values], [1])
    mismatch, differs = controller_mod._head_mismatch(
        _copied([1], dev), torch.tensor([[1]]), stock, scores
    )
    assert differs
    if reason is None:
        assert mismatch is None
    else:
        assert f"logprobs differ from the stock gather_logprobs ({reason})" in mismatch


@pytest.mark.parametrize(
    ("shift", "rank", "reason"),
    [
        (2.0**-17, 1, None),
        (-(2.0**-17), 1, None),
        (2.0**-16, 1, "values"),
        (0.0, 2, "the sampled token's rank"),
    ],
)
def test_logprob_values_may_differ_by_a_few_ulps(shift, rank, reason):
    """The tolerance is `_LOGPROB_ULPS` = 8 float32 ULPs at |row max| +
    ln(vocab size) = 9 + ln 16: 8 * 2**-20 = 2**-17. A value moved by twice
    that, or a wrong rank, is a mismatch."""
    logprobs, stock, scores = _greedy_logprob_case()
    values = stock.logprobs.astype(np.float64)
    values[0, 2] += shift
    dev = _logprob_lists(stock.logprob_token_ids, values, [rank])
    mismatch, differs = controller_mod._head_mismatch(
        _copied([1], dev), torch.tensor([[1]]), stock, scores
    )
    assert differs
    if reason is None:
        assert mismatch is None
    else:
        assert f"({reason})" in mismatch


def test_tied_tokens_compare_logprobs_under_the_stock_normalizer(monkeypatch):
    """Where a sampled row's tokens tie in score but not in logit, the
    device's sampled-token logprob and rank are its own token's: the stock
    row's normalizer applied to that token's logit, and its rank."""
    logits = torch.zeros((8, 16), dtype=torch.bfloat16)
    logits[0, [3, 9, 11]] = torch.tensor([5.0, 4.0, 4.5], dtype=torch.bfloat16)
    scores = _random_scores(logits)
    tie = torch.zeros((1, 16))
    tie[0, [3, 9]] = 7.0
    monkeypatch.setattr(scores, "score_rows", lambda rows: tie)
    logprobs = torch.log_softmax(logits[0].float(), dim=-1).numpy()
    stock = _logprob_lists([[3, 3]], [[logprobs[3], logprobs[3]]], [1])

    def check(value, rank):
        dev = _logprob_lists([[9, 3]], [[value, logprobs[3]]], [rank])
        return controller_mod._head_mismatch(
            _copied([9], dev), torch.tensor([[3]]), stock, scores
        )

    assert check(logprobs[9], 3) == (None, True)
    assert "(values)" in check(logprobs[3], 3)[0]
    assert "(the sampled token's rank)" in check(logprobs[9], 1)[0]
