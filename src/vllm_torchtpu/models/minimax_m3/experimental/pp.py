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
"""MiniMax M3 pipeline parallelism: the stage layer split and the DSpark
context a pipeline hands on (model plan slots pp_layer_partition and
pp_dspark_carry).

Stage split. Each stage runs a contiguous slice of the 60 decoder layers.
"cost" balances `layer_costs` (relative per-token forward cost: a MoE layer
1, a dense layer `DENSE_LAYER_COST`, a target layer of the DSpark context
plus its fc product) with the last stage's extra work (`tail_cost`) by
minimizing the costliest stage. The weights are first-order MAC ratios;
replace them with measured per-layer times once a stage profile exists.

DSpark context. The drafter's context is ``hidden_norm(fc(concat(h_i)))``
over the residual streams ``h_i`` of the target layers
(`dspark_target_entries`); fc is linear and bias-free, so ``fc(concat(h_i))
= sum_i fc_i(h_i)`` with ``fc_i`` the i-th ``hidden``-wide column block of
fc's weight. With carry "fc_partial" each stage adds ``fc_i(h_i)`` for the
target layers it owns to one running ``[T, hidden]`` f32 sum that travels
with the activations, and the last stage hands that sum to the drafter as
its single aux state (`MiniMaxM3DSparkModel.store_context_kv` then skips
fc). With carry "aux" the residual streams themselves travel, one slot per
target layer before the last stage (every stage carries the same slots: the
hand-off sends one tensor set around all stages).
"""

import dataclasses
import functools
from typing import Any

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

PARTITION_SLOT = "pp_layer_partition"
CARRY_SLOT = "pp_dspark_carry"
DRAFT_KV_SLOT = "pp_draft_kv_head_major"
REGISTER_AHEAD_SLOT = "pp_register_ahead"
PACKED_SLOTS_SLOT = "pp_packed_staging_slots"
MAX_INFLIGHT_SENDS_SLOT = "pp_stage3_max_inflight_sends"
PACK_AFTER_FORWARD_SLOT = "pp_stage3_pack_after_forward"
HANDOFF_ASYNC_SLOT = "pp_dspark_handoff_async"
LEASE_BLOCKS_SLOT = "pp_stage3_staging_lease_blocks"
PULL_CHUNK_TOKENS_SLOT = "pp_stage3_pull_chunk_tokens"
RING_EXTRA_STEPS_SLOT = "pp_ring_extra_steps"
MAX_LONG_RUNNING_SLOT = "pp_max_long_running"
LONG_PROMPT_TOKENS_SLOT = "pp_long_prompt_tokens"
PULL_INFLIGHT_SLOT = "stage3_pull_inflight_mib"
REGISTER_ASYNC_SLOT = "pp_stage3_register_async"
REGISTER_WORKERS_SLOT = "pp_stage3_register_workers"
PACK_SYNC_DEFERRED_SLOT = "pp_stage3_pack_sync_deferred"
ASYNC_CLEANUP_SLOT = "pp_stage3_async_cleanup"
CHUNK_STAGING_SLOT = "pp_stage3_chunk_staging"
DRAFT_KV_WINDOW_SLOT = "pp_draft_kv_window"
SCHED_FINISH_SLOT = "staging_sched_finish"
# Intermediate-tensor keys (besides hidden_states / residual).
CONTEXT_PARTIAL_KEY = "dspark_context_partial"
AUX_KEY_PREFIX = "dspark_aux_"

# Relative per-token cost of a dense layer (SwiGLU 12288 wide) to a MoE
# layer (top-4 of 3072-wide experts plus a 3072-wide shared expert), both
# with the same attention: (3 * 6144 * 12288 + attn) / (5 * 3 * 6144 * 3072
# + attn) ~ 0.85; the dense FFN also runs one dense matmul, not routed GMMs.
DENSE_LAYER_COST = 0.8
# One ``hidden x hidden`` fc product on a target layer's stage (fc_partial).
FC_PART_COST = 0.1
# The last stage's DSpark context work beyond fc: 5 draft layers' K/V
# projections, norms, rope and cache writes.
DRAFT_KV_COST = 0.08
# The whole fc (5 x hidden -> hidden) on the last stage (carry "aux").
FC_COST = 0.5


def num_stages(vllm_config: Any) -> int:
    return int(vllm_config.parallel_config.pipeline_parallel_size)


def dspark_target_entries(vllm_config: Any) -> tuple[int, ...]:
    """Residual-stream entries the DSpark context reads (entry ``k`` = the
    output of layer ``k - 1``, as `set_aux_hidden_state_layers` counts),
    from the draft config; () without DSpark."""
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None or getattr(spec, "method", None) != "dspark":
        return ()
    hf_config = spec.draft_model_config.hf_config
    hf_config = getattr(hf_config, "text_config", None) or hf_config
    ids = getattr(hf_config, "dspark_target_layer_ids", None) or ()
    return tuple(int(i) + 1 for i in ids)


def carry(vllm_config: Any) -> str:
    """The plan's DSpark carry on a pipeline with a DSpark draft, else "off"."""
    if num_stages(vllm_config) <= 1 or not dspark_target_entries(vllm_config):
        return "off"
    return model_plan.value(CARRY_SLOT)


def layer_costs(num_layers: int, moe_layer_freq: Any, targets: tuple[int, ...],
                mode: str) -> list[float]:  # fmt: skip
    """Per-layer relative cost; a target layer of the DSpark context adds
    its fc product under "fc_partial"."""
    costs = [
        1.0 if moe_layer_freq is None or moe_layer_freq[i] else DENSE_LAYER_COST
        for i in range(num_layers)
    ]
    if mode == "fc_partial":
        for entry in targets:
            if 1 <= entry <= num_layers:
                costs[entry - 1] += FC_PART_COST
    return costs


def tail_cost(mode: str, has_targets: bool) -> float:
    """The last stage's work beyond its layers (the LM head runs on the
    sampled rows only, a few per request: not counted)."""
    if not has_targets:
        return 0.0
    if mode == "aux":
        return FC_COST + DRAFT_KV_COST
    return DRAFT_KV_COST


def balanced_partition(costs: list[float], stages: int, tail: float = 0.0) -> list[int]:
    """Layers per stage minimizing the costliest stage (the last one also
    pays `tail`); among optimal splits the earliest stages take the most
    layers. Every stage gets at least one layer."""
    n = len(costs)
    if not 1 <= stages <= n:
        raise ValueError(f"cannot split {n} layers over {stages} stages")
    prefix = [0.0]
    for c in costs:
        prefix.append(prefix[-1] + c)

    @functools.cache
    def best(start: int, k: int) -> tuple[float, tuple[int, ...]]:
        # Layers [start, n) over k stages: (max stage cost, layers per stage).
        if k == 1:
            return prefix[n] - prefix[start] + tail, (n - start,)
        top = None
        for end in range(n - k + 1, start, -1):  # largest first stage first
            head = prefix[end] - prefix[start]
            rest, split = best(end, k - 1)
            cand = (max(head, rest), (end - start, *split))
            if top is None or cand[0] < top[0] - 1e-9:
                top = cand
        assert top is not None
        return top

    return list(best(0, stages)[1])


def parse_partition(spec: str, num_layers: int, stages: int) -> list[int]:
    try:
        parts = [int(x) for x in spec.split(",")]
    except ValueError:
        raise ValueError(f"{PARTITION_SLOT}: bad partition {spec!r}") from None
    if len(parts) != stages or sum(parts) != num_layers or min(parts) < 1:
        raise ValueError(
            f"{PARTITION_SLOT}={spec!r}: need {stages} positive counts summing "
            f"to {num_layers} layers"
        )
    return parts


@dataclasses.dataclass(frozen=True)
class StagePlan:
    """Layers per stage and what the stages hand on for DSpark."""

    partition: tuple[int, ...]
    carry: str  # "off" / "aux" / "fc_partial"
    targets: tuple[int, ...]  # residual-stream entries of the DSpark context

    @property
    def num_stages(self) -> int:
        return len(self.partition)

    def bounds(self, rank: int) -> tuple[int, int]:
        start = sum(self.partition[:rank])
        return start, start + self.partition[rank]

    @property
    def last_start(self) -> int:
        return sum(self.partition[:-1])

    @property
    def aux_slots(self) -> tuple[int, ...]:
        """Entries carried as "aux" slots: those produced before the last
        stage (an entry k is produced by layer k - 1)."""
        if self.carry != "aux":
            return ()
        return tuple(e for e in self.targets if e <= self.last_start)

    def owned_targets(self, rank: int) -> tuple[int, ...]:
        """Target entries whose producing layer runs on stage `rank` (entry
        0, the embedding, on the first stage)."""
        start, end = self.bounds(rank)
        lo = 0 if rank == 0 else start + 1
        return tuple(e for e in self.targets if lo <= e <= end)

    def intermediate_keys(self) -> tuple[str, ...]:
        """Side tensors (besides hidden_states / residual) every stage
        hands on, in order."""
        if self.carry == "fc_partial":
            return (CONTEXT_PARTIAL_KEY,)
        return tuple(f"{AUX_KEY_PREFIX}{e}" for e in self.aux_slots)


def stage_plan(vllm_config: Any) -> StagePlan:
    """The pipeline's `StagePlan` (one stage holding every layer without a
    pipeline)."""
    hf = vllm_config.model_config.hf_text_config
    num_layers = int(hf.num_hidden_layers)
    stages = num_stages(vllm_config)
    mode = carry(vllm_config)
    targets = dspark_target_entries(vllm_config) if mode != "off" else ()
    if stages <= 1:
        return StagePlan((num_layers,), "off", ())
    spec = model_plan.value(PARTITION_SLOT)
    if not spec:
        raise NotImplementedError(
            "MiniMax M3 pipeline parallelism needs a stage split "
            f"({PARTITION_SLOT}); use the agentx-disagg-prefill-pp profile."
        )
    if spec == "vllm":
        from vllm.distributed.utils import get_pp_indices

        partition = [
            (lambda b: b[1] - b[0])(get_pp_indices(num_layers, r, stages))
            for r in range(stages)
        ]
    elif spec == "cost":
        costs = layer_costs(
            num_layers, getattr(hf, "moe_layer_freq", None), targets, mode
        )
        partition = balanced_partition(costs, stages, tail_cost(mode, bool(targets)))
    else:
        partition = parse_partition(spec, num_layers, stages)
    return StagePlan(tuple(partition), mode, targets)


# The draft checkpoint's context projection (dspark.CHECKPOINT_PREFIX + fc).
_FC_WEIGHT = "dspark.fc.weight"
_FC_SCALE = "dspark.fc.weight_scale_inv"


def fc_parts(fc_weight: Any, targets: tuple[int, ...], owned: tuple[int, ...]) -> Any:
    """``[len(owned), hidden, hidden]``: per owned target entry, its column
    block of fc's ``[hidden, len(targets) * hidden]`` weight, transposed so
    that ``h @ part`` is that entry's term of ``fc(concat(h_i))`` (the
    concat runs in `targets` order)."""
    import torch

    hidden = fc_weight.shape[0]
    if fc_weight.shape[1] != len(targets) * hidden:
        raise ValueError(
            f"DSpark fc weight {tuple(fc_weight.shape)} does not take "
            f"{len(targets)} x {hidden} inputs"
        )
    blocks = [targets.index(e) for e in owned]
    return torch.stack(
        [fc_weight[:, j * hidden : (j + 1) * hidden].t() for j in blocks]
    ).contiguous()


def load_fc_parts(vllm_config: Any, owned: tuple[int, ...], device: Any) -> Any:
    """This stage's fc column blocks (`fc_parts`), read from the draft
    checkpoint: the draft itself loads on the last stage only. MXFP8 weights
    are dequantized to bf16, as the draft's own linears are (`quant.py`)."""
    import torch
    from vllm.model_executor.model_loader import get_model_loader
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    from vllm_torchtpu.models.minimax_m3.experimental import quant

    draft = vllm_config.speculative_config.draft_model_config
    loader = get_model_loader(vllm_config.load_config)
    if not isinstance(loader, DefaultModelLoader):
        raise NotImplementedError(
            "pp_dspark_carry=fc_partial reads the draft's fc with the default "
            f"model loader, not {type(loader).__name__}."
        )
    wanted = (_FC_WEIGHT, _FC_SCALE)
    source = DefaultModelLoader.Source(
        draft.model,
        draft.revision,
        prefix="",
        fall_back_to_pt=False,
        is_unused_weight=lambda name: not name.endswith(wanted),
    )
    found: dict[str, torch.Tensor] = {}
    for name, tensor in loader._get_weights_iterator(source):
        for key in wanted:
            if name.endswith(key):
                found[key] = tensor
    if _FC_WEIGHT not in found:
        raise RuntimeError(f"no {_FC_WEIGHT} in the draft checkpoint {draft.model!r}")
    weight = found[_FC_WEIGHT]
    if weight.dtype == torch.float8_e4m3fn:
        weight = quant.dequantize_mxfp8(weight, found[_FC_SCALE])
    parts = fc_parts(
        weight.to(torch.bfloat16), dspark_target_entries(vllm_config), owned
    )
    return parts.to(device)


def admits_dspark_producer(vllm_config: Any) -> bool:
    """`pp_validation.register_pp_dspark_producer` predicate: the plan
    carries the DSpark context across the stages (read from the config's
    profile: the platform check runs before the plan is activated)."""
    return num_stages(vllm_config) > 1 and (
        model_plan.knob_values(vllm_config)[CARRY_SLOT] != "off"
    )


def draft_kv_head_major(vllm_config: Any) -> bool:
    """Whether a pipeline producer stores its DSpark draft KV head-major
    (`kernels.draft_kv_head_major`), read from the config's profile so the
    connector sees it before the plan is activated."""
    return num_stages(vllm_config) > 1 and bool(
        model_plan.knob_values(vllm_config)[DRAFT_KV_SLOT]
    )


def stage3_register_ahead(vllm_config: Any) -> bool:
    """`pp_validation.register_pp_stage3_register_ahead` predicate: a
    pipeline producer registers its Stage-3 sends in the prompt-completing
    step (read from the config's profile: the connector's scheduler half
    runs in a process that never activates the plan)."""
    return num_stages(vllm_config) > 1 and bool(
        model_plan.knob_values(vllm_config)[REGISTER_AHEAD_SLOT]
    )


def dspark_handoff_async(vllm_config: Any) -> bool:
    """`pp_validation.register_pp_dspark_handoff_async` predicate, read from
    the config's profile like `stage3_register_ahead`."""
    return num_stages(vllm_config) > 1 and bool(
        model_plan.knob_values(vllm_config)[HANDOFF_ASYNC_SLOT]
    )


def stage3_register_async(vllm_config: Any) -> bool:
    """`pp_validation.register_pp_stage3_register_async` predicate, read from
    the config's profile like `stage3_register_ahead`."""
    return num_stages(vllm_config) > 1 and bool(
        model_plan.knob_values(vllm_config)[REGISTER_ASYNC_SLOT]
    )


def stage3_pack_sync_deferred(vllm_config: Any) -> bool:
    """`pp_validation.register_pp_stage3_pack_sync_deferred` predicate, read
    from the config's profile like `stage3_register_ahead`."""
    return num_stages(vllm_config) > 1 and bool(
        model_plan.knob_values(vllm_config)[PACK_SYNC_DEFERRED_SLOT]
    )


def stage3_async_cleanup(vllm_config: Any) -> bool:
    """`pp_validation.register_pp_stage3_async_cleanup` predicate, read from
    the config's profile like `stage3_register_ahead`."""
    return num_stages(vllm_config) > 1 and bool(
        model_plan.knob_values(vllm_config)[ASYNC_CLEANUP_SLOT]
    )


def stage3_chunk_staging(vllm_config: Any) -> int:
    """`pp_validation.register_pp_stage3_chunk_staging` value: the window of
    a request's packed-but-not-terminal Stage-3 pull chunks, 0 = off (read
    from the config's profile, like `stage3_register_ahead`)."""
    if num_stages(vllm_config) <= 1:
        return 0
    return max(0, int(model_plan.knob_values(vllm_config)[CHUNK_STAGING_SLOT]))


def staging_sched_finish(vllm_config: Any) -> bool:
    """`pp_validation.register_staging_sched_finish` predicate, read from the
    config's profile like `stage3_register_ahead`. Not pipeline-specific: the
    staged offload's scheduler finishes host loads itself at any depth."""
    return bool(model_plan.knob_values(vllm_config)[SCHED_FINISH_SLOT])


def draft_kv_window(vllm_config: Any) -> int:
    """`pp_validation.register_pp_draft_kv_window` value: the finished
    windows the draft stage's side pool keeps, 0 = off (read from the
    config's profile, like `stage3_register_ahead`)."""
    if num_stages(vllm_config) <= 1:
        return 0
    return max(0, int(model_plan.knob_values(vllm_config)[DRAFT_KV_WINDOW_SLOT]))


def stage3_register_workers(vllm_config: Any) -> int:
    """`pp_validation.register_pp_stage3_register_workers` value: the
    Stage-3 register worker threads, 0 = one (read from the config's
    profile, like `stage3_register_ahead`)."""
    if num_stages(vllm_config) <= 1:
        return 0
    return max(0, int(model_plan.knob_values(vllm_config)[REGISTER_WORKERS_SLOT]))


def stage3_staging_lease_blocks(vllm_config: Any) -> int:
    """`pp_validation.register_pp_stage3_staging_lease_blocks` value: the
    cap on a Stage-3 packed pool's host staging blocks per lease, 0 = none
    (read from the config's profile, like `stage3_register_ahead`)."""
    if num_stages(vllm_config) <= 1:
        return 0
    return max(0, int(model_plan.knob_values(vllm_config)[LEASE_BLOCKS_SLOT]))


def stage3_pull_chunk_tokens(vllm_config: Any) -> int:
    """`pp_validation.register_pp_stage3_pull_chunk_tokens` value: the
    tokens per chunk registration of a chunked Stage-3 pull, 0 = one
    registration per request (read from the config's profile)."""
    if num_stages(vllm_config) <= 1:
        return 0
    return max(0, int(model_plan.knob_values(vllm_config)[PULL_CHUNK_TOKENS_SLOT]))


def stage3_pull_inflight_mib(vllm_config: Any) -> int:
    """`pp_validation.register_stage3_pull_inflight_mib` value: a chunked
    Stage-3 pull destination's in-flight MiB per source controller, 0 = it
    takes no chunked pulls."""
    return max(0, int(model_plan.knob_values(vllm_config)[PULL_INFLIGHT_SLOT]))


def ring_extra_steps(vllm_config: Any) -> int:
    """`pp_validation.register_pp_ring_extra_steps` value: the steps the
    engine keeps in flight beyond the stages under the ring hand-off, 0 =
    half the stage count (read from the config's profile)."""
    if num_stages(vllm_config) <= 1:
        return 0
    return max(0, int(model_plan.knob_values(vllm_config)[RING_EXTRA_STEPS_SLOT]))


def long_prompt_cap(vllm_config: Any) -> tuple[int, int]:
    """`pp_validation.register_prefill_long_prompt_cap` value: (at most this
    many long prompts prefilling at once, tokens above which an uncached
    prompt is long); (0, 0) = no cap (read from the config's profile)."""
    if num_stages(vllm_config) <= 1:
        return 0, 0
    values = model_plan.knob_values(vllm_config)
    cap = max(0, int(values[MAX_LONG_RUNNING_SLOT]))
    if cap == 0:
        return 0, 0
    return cap, max(0, int(values[LONG_PROMPT_TOKENS_SLOT]))


def stage3_packed_staging_slots(vllm_config: Any) -> int:
    """`pp_validation.register_pp_stage3_packed_slots` value: how many
    separate packed staging buffers a pipeline producer packs its Stage-3
    sends into (read from the config's profile, like
    `stage3_register_ahead`)."""
    if num_stages(vllm_config) <= 1:
        return 1
    return max(1, int(model_plan.knob_values(vllm_config)[PACKED_SLOTS_SLOT]))


def stage3_send_policy(vllm_config: Any) -> tuple[int, bool]:
    """`pp_validation.register_pp_stage3_send_policy` value: (max Stage-3
    sends in flight per stage, 0 = no cap; pack only after the forward),
    read from the config's profile like `stage3_packed_staging_slots`."""
    if num_stages(vllm_config) <= 1:
        return 0, False
    values = model_plan.knob_values(vllm_config)
    return (
        max(0, int(values[MAX_INFLIGHT_SENDS_SLOT])),
        bool(values[PACK_AFTER_FORWARD_SLOT]),
    )
