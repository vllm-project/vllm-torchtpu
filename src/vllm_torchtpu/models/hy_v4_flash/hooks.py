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
"""Runner hooks for Hy4-Flash: IndexPool side caches and Engram host inputs.

- `on_kv_cache_config`: allocates each DSA layer's IndexPool caches, addressed
  by the MLA block table, once the block count is known.
- `try_forward`: before every forward, stages where each token's older
  n-gram ids are (`engram_sources`) and copies that to the device buffer the
  compiled forward hashes from. It always returns None (the stock forward
  runs). Under async scheduling with speculative decoding, `VerifyWindows`
  then corrects on the device the lookbacks the host cannot know yet.
- `verify_logits`, `sample_verify_chunk`: plain-temperature verify chunks
  sample from the lm_head's vocab shards (`vocab_verify`).
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.hy_v4_flash import settings
from vllm_torchtpu.models.hy_v4_flash.all_reduce import PallasAllReduce
from vllm_torchtpu.models.hy_v4_flash.kernels.engram_hash import (
    EngramStaging,
)
from vllm_torchtpu.models.hy_v4_flash.ops import engram as engram_ops
from vllm_torchtpu.models.hy_v4_flash.tree import TreeStep, stage_second_request
from vllm_torchtpu.models.hy_v4_flash.vocab_verify import VocabParallelVerify
from vllm_torchtpu.runner.model_adapters import ForwardInputs, ModelHooks, VerifyChunk

logger = init_logger(__name__)


def indexpool_bytes_per_block(block_size: int, ratio: int, vllm_config: Any) -> int:
    """HBM bytes the IndexPool caches of one DSA layer take per KV block:
    one bf16 pooled key per group plus the f32 ring of keys, or with
    `Settings.indexpool_fp8` the FP8 pool page and the bf16 ring."""
    from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_indexer import (  # noqa: E501
        static_verify_q_len,
    )
    from vllm_torchtpu.models.hy_v4_flash.kernels import indexpool

    ring = indexpool.ring_rows(static_verify_q_len(vllm_config))
    if settings.from_config(vllm_config).indexpool_fp8:
        rows, lanes = indexpool.pool_page_shape(block_size // ratio, True)
        return rows * lanes + ring * indexpool.DIM * 2
    pool = block_size // ratio * indexpool.DIM * 2
    return pool + ring * indexpool.DIM * 4


def register_cache_key() -> None:
    """Hash the parameter banks' source into the compile cache key.

    `on_load` moves the small per-layer tensors into stacks after loading, so
    a compiled forward reads its inputs from the layout `param_bank` builds;
    one compiled for another layout fails on its first call.
    """
    from vllm_torchtpu.compilation.tpu_compiler import register_compile_cache_key

    register_compile_cache_key(
        "hy_v4_flash",
        paths=("vllm_torchtpu/models/hy_v4_flash/param_bank.py",),
    )


def _backbone(runner: Any):
    from vllm_torchtpu.models.hy_v4_flash.model import HYV4FlashModel

    for module in runner.model.modules():
        if isinstance(module, HYV4FlashModel):
            return module
    raise RuntimeError("Hy4-Flash hooks found no HYV4FlashModel")


def kv_cache_tensor_count(config: Any, window_kv: bool) -> int:
    """The KV cache arrays a block spans: one per layer, or with `window_kv`
    (`Settings.window_kv`) the layers of one vLLM KV cache group (vLLM's
    `_get_kv_cache_groups_uniform_page_size` rule: the smallest layer count
    of the two attention types, or the largest when it is under 1.5 times
    the smallest), as the sliding-window groups share the DSA layers' arrays.
    """
    layers = len(config.layer_types)
    if not window_kv:
        return layers
    window = sum(config.is_window_layer(i) for i in range(layers))
    small, large = sorted((window, layers - window))
    return large if large < small * 1.5 else small


class HYV4FlashHooks(ModelHooks):
    def __init__(self) -> None:
        # Host copy of the backbone's `engram_inputs`.
        self._staging: np.ndarray | None = None
        self._windows: VerifyWindows | None = None
        self._vocab_verify: VocabParallelVerify | None = None
        # The second-path steps (`tree.TreeStep`, with `Settings.dfly_tree`),
        # once built.
        self._tree: Any = None

    def on_load(self, runner: Any) -> None:
        # 648 fewer forward inputs, each costing the host time at every launch
        # (`param_bank`). Last, once loading has placed every tensor.
        from vllm_torchtpu.models.hy_v4_flash.param_bank import bank_small_tensors

        bank_small_tensors(runner.model)
        self._vocab_verify = VocabParallelVerify.resolve(runner)

    def get_model_all_reduce(self, runner: Any) -> PallasAllReduce:
        # Decode all-reduces run the Pallas kernels; every rank gives one.
        return PallasAllReduce()

    def after_warmup(self, runner: Any) -> None:
        # The warm-up's synthetic steps went through the DFly drafter's
        # routing and token memory.
        from vllm_torchtpu.models.hy_v4_flash.dfly_proposer import DFlyProposer

        drafter = getattr(runner, "drafter", None)
        if isinstance(drafter, DFlyProposer):
            drafter.reset_routing()

    def verify_logits(
        self,
        runner: Any,
        scheduler_output: Any,
        hidden_states: torch.Tensor,
        logits_indices: torch.Tensor,
        md: Any = None,
        cur_start_idx: int = 0,
        cur_end_idx: int = 0,
    ) -> Any | None:
        if self._vocab_verify is None:
            return None
        return self._vocab_verify.logits(
            runner, hidden_states, logits_indices, cur_start_idx, cur_end_idx
        )

    def sample_verify_chunk(self, runner: Any, chunk: VerifyChunk) -> Any | None:
        if self._vocab_verify is None:
            return None
        return self._vocab_verify.sample(runner, chunk)

    def on_kv_cache_config(self, runner: Any, kv_cache_config: Any) -> None:
        backbone = _backbone(runner)
        block_size = kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
        num_blocks = kv_cache_config.num_blocks
        indexers = backbone.indexers()
        for indexer in indexers:
            indexer.allocate_caches(num_blocks, block_size, runner.device)
        if indexers:
            per_layer = indexpool_bytes_per_block(
                block_size, indexers[0].ratio, runner.vllm_config
            )
            per_layer *= num_blocks
            logger.info(
                "Hy4-Flash IndexPool caches: %d layers x %.1f MiB (%d blocks of %d)",
                len(indexers),
                per_layer / 2**20,
                num_blocks,
                block_size,
            )

    def connector_kv_caches(self, runner: Any) -> dict[str, Any]:
        """The IndexPool caches, so a KV offload saves and restores each
        block's pooled keys and tail ring with its MLA entries."""
        caches = {}
        for i, indexer in enumerate(_backbone(runner).indexers()):
            if indexer.tail_cache is not None:
                caches[f"hy_v4_flash.indexpool.{i}.tail"] = indexer.tail_cache
                caches[f"hy_v4_flash.indexpool.{i}.pool"] = indexer.pool_cache
        return caches

    def kv_cache_budget(self, runner: Any, available: int) -> int:
        """Leave room for the IndexPool caches, which hold per-block state
        outside the MLA KV cache spec (see `on_kv_cache_config`)."""
        from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend

        backbone = _backbone(runner)
        indexers = backbone.indexers()
        if not indexers:
            return available
        config = backbone.config
        block_size = runner.cache_config.block_size
        served = settings.from_config(runner.vllm_config)
        # With `Settings.dsa_kv_shards` a page holds a rank's 1/n of a block.
        shards = max(served.dsa_kv_shards, 1)
        mla_block = PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes(
            block_size // shards,
            config.kv_lora_rank + config.qk_rope_head_dim,
            runner.cache_config.cache_dtype,
        ) * kv_cache_tensor_count(config, served.window_kv)
        index_block = len(indexers) * indexpool_bytes_per_block(
            block_size, indexers[0].ratio, runner.vllm_config
        )
        budget = available - index_block
        budget = budget * mla_block // (mla_block + index_block)
        logger.info(
            "Hy4-Flash: KV budget %.2f GiB of %.2f GiB; the rest holds the "
            "IndexPool caches.",
            budget / 2**30,
            available / 2**30,
        )
        return max(budget, 0)

    def try_forward(self, runner: Any, inputs: ForwardInputs) -> tuple | None:
        backbone = _backbone(runner)
        num_tokens = int(inputs.positions.shape[-1])
        tree = self._tree
        path = None if tree is None else tree.path(runner, num_tokens)
        windows = target = None
        if backbone.engram_layers():
            target = backbone.engram_inputs
            layout = backbone.engram_staging
            if self._staging is None:
                self._staging = np.zeros(target.shape, dtype=np.int32)
            engram_sources(runner, num_tokens, layout, self._staging)
            windows = self._verify_windows(runner, backbone)
            if windows is not None:
                windows.stage(runner, layout, self._staging)
            if tree is not None and path is not None:
                stage_second_request(self._staging, layout, num_tokens, tree.q)
            target.copy_(
                torch.from_numpy(self._staging).to(target.device, non_blocking=True)
            )
            if windows is not None and path is None:
                assert inputs.input_ids is not None, "Engram needs the input ids"
                windows.step(runner, target, layout, inputs.input_ids)
        if tree is None or path is None:
            return None
        assert inputs.input_ids is not None and inputs.inputs_embeds is None
        return tree.run(
            runner,
            inputs.input_ids,
            inputs.positions,
            path,
            functools.partial(
                runner._run_model,
                inputs.input_ids,
                inputs.positions,
                None,
                inputs.intermediate_tensors,
                inputs.model_kwargs,
            ),
            target,
        )

    def _tree_step(self, runner: Any, backbone: Any) -> TreeStep | None:
        """The second-path steps (`Settings.dfly_tree`), once the DFly
        drafter has loaded and the caches are bound (`precompile` builds
        them)."""
        if self._tree is None and settings.active().dfly_tree:
            from vllm_torchtpu.models.hy_v4_flash.dfly_proposer import DFlyProposer

            drafter = getattr(runner, "drafter", None)
            if isinstance(drafter, DFlyProposer) and drafter.tree_drafts:
                self._tree = TreeStep(
                    runner,
                    drafter,
                    backbone,
                    self._verify_windows(runner, backbone),
                    backbone.engram_staging if backbone.engram_layers() else None,
                )
        return self._tree

    def precompile(self, runner: Any) -> None:
        if self._vocab_verify is not None:
            self._vocab_verify.precompile(runner)
        backbone = _backbone(runner)
        tree = self._tree_step(runner, backbone)
        if tree is not None:
            tree.precompile(runner)
        windows = self._verify_windows(runner, backbone)
        if windows is not None:
            windows.precompile(
                runner,
                backbone.engram_inputs,
                backbone.engram_staging,
                list(runner.num_tokens_paddings),
            )

    def _verify_windows(self, runner: Any, backbone: Any) -> VerifyWindows | None:
        """Speculative decoding under async scheduling only."""
        spec = runner.speculative_config
        if (
            self._windows is None
            and spec is not None
            and runner.scheduler_config.async_scheduling
            and backbone.engram_layers()
        ):
            self._windows = VerifyWindows(
                spec.num_speculative_tokens + 1, backbone.engram_staging
            )
        return self._windows


def engram_sources(
    runner: Any, num_tokens: int, layout: EngramStaging, staging: np.ndarray
) -> None:
    """Stage the chunk that `_prepare_inputs` just built for the Engram hash
    kernel, in `staging` (`layout`'s words; `EngramStaging`).

    Token `t`'s sources hold, for its positions `p-1, p-2, ...`, the index
    of that id in `input_ids` (an earlier token of its request's chunk) or
    else in its request's lookback (`num_tokens + r * orders + m`), `-1` for
    none; then 1 for real tokens. Request `r`'s lookback holds its ids
    before its chunk, `-1` before the sequence start.

    The device reads every id of the chunk itself: under async scheduling
    the previous step's tokens are still in flight. Without drafts the
    lookback is settled, ending a step before the chunk's newest in-flight
    token; after a verify window `VerifyWindows` replaces it.
    """
    orders = layout.orders
    tokens = staging[: layout.lookback].reshape(orders + 1, layout.max_tokens)
    lookbacks = staging[layout.lookback : layout.requests].reshape(
        layout.max_reqs, orders
    )
    requests = staging[layout.requests : layout.num_reqs].reshape(2, -1)
    tokens[:, :num_tokens] = -1
    tokens[orders, :num_tokens] = 0
    lookbacks[:] = -1
    requests[:] = 0
    staging[layout.num_reqs] = 0
    batch = runner.input_batch
    start = runner.chunk_start_index
    if start is None or batch.num_reqs == 0:
        return
    max_reqs = min(batch.num_reqs - start, runner.query_start_loc_np.shape[0] - 1)
    if max_reqs <= 0:
        return
    assert max_reqs <= layout.max_reqs, "more requests than lookbacks"
    starts = runner.query_start_loc_np[: max_reqs + 1].astype(np.int64)
    total = int(starts[-1])
    if total == 0 or total > num_tokens:
        return
    counts = np.diff(starts)
    requests[0, :max_reqs] = starts[:-1]
    requests[1, :max_reqs] = counts
    staging[layout.num_reqs] = max_reqs
    request = np.repeat(np.arange(max_reqs), counts)
    token = np.arange(total)
    offset = token - starts[request]
    for k in range(1, orders + 1):
        lookback = num_tokens + request * orders + (k - offset - 1)
        tokens[k - 1, :total] = np.where(offset >= k, token - k, lookback)
    tokens[orders, :total] = 1
    # Each scheduled request's ids before its chunk.
    scheduled = np.flatnonzero(counts)
    first = runner.positions_np[starts[scheduled]].astype(np.int64)
    rows = start + scheduled
    for m in range(orders):
        source = first - 1 - m
        ids = batch.token_ids_cpu[rows, np.maximum(source, 0)]
        lookbacks[scheduled, m] = np.where(source >= 0, ids, -1)


class VerifyWindows:
    """The Engram lookbacks of requests that continue a verify window under
    async scheduling, carried on the device.

    When the host stages a step, the previous step's verify windows are in
    flight: how many drafts each accepted, so where its next chunk starts
    and which ids precede it, is known on the device only. The carry kernel
    (`engram_hash.engram_carry`) keeps each request's ids around its chunk,
    `orders` before it and its first `width` tokens, and at the next step
    replaces the staged lookback of each request that had a chunk of at
    most `width` tokens with the ids before its new chunk: the old chunk's
    first `accepted + 1` tokens, `accepted` its scheduled drafts (its tokens
    but one) less the runner's rejected count, which is 0 without drafts.
    After a longer chunk (a prefill) the host's lookback is settled.
    """

    def __init__(self, width: int, layout: EngramStaging) -> None:
        self.width = width
        self._windows: torch.Tensor | None = None
        self._no_rejected: torch.Tensor | None = None
        # Request id -> (row, tokens) of the last step's chunks.
        self._rows: dict[str, tuple[int, int]] = {}
        # The carry kernel, which `tree.TreeStep` runs inside its programs.
        self.op = engram_ops.carry_op(layout, width)
        op = self.op

        def carry(staged, windows, rejected, ids):
            return op(staged, windows, rejected, ids)

        self._carry = tpu_compile(carry)

    def stage(self, runner: Any, layout: EngramStaging, staging: np.ndarray) -> None:
        """Stage the carry fields (`EngramStaging`) of this step's chunk."""
        batch = runner.input_batch
        start = runner.chunk_start_index
        fields = staging[layout.carry :].reshape(-1, layout.max_reqs)
        fields[:] = 0
        rows: dict[str, tuple[int, int]] = {}
        if start is not None and batch.num_reqs > start:
            if start != 0:
                raise NotImplementedError(
                    "Hy4-Flash Engram carries verify windows within one chunk"
                )
            num_reqs = min(batch.num_reqs, runner.query_start_loc_np.shape[0] - 1)
            starts = runner.query_start_loc_np[: num_reqs + 1].astype(np.int64)
            pre = runner._pre_async_results
            carries = (
                pre is not None and pre.spec_decode_num_rejected_tokens is not None
            )
            for r in range(num_reqs):
                count = int(starts[r + 1] - starts[r])
                req_id = batch.req_ids[r]
                if count == 0 or req_id is None:
                    continue
                if count <= self.width:
                    rows[req_id] = (r, count)
                previous = self._rows.get(req_id)
                if previous is None or not carries:
                    continue
                index = pre.req_id_to_index_copy.get(req_id)
                if index is not None:
                    fields[:, r] = (1, previous[0], index, previous[1] - 1)
        self._rows = rows

    def step(
        self,
        runner: Any,
        inputs: torch.Tensor,
        layout: EngramStaging,
        input_ids: torch.Tensor,
    ) -> None:
        """Put the carried lookbacks in `inputs` (`engram_inputs`, staged),
        and keep this step's windows."""
        windows, rejected = self.start_step(runner, layout, inputs.device)
        lookback, self._windows = self._carry(
            inputs, windows, rejected, input_ids.to(torch.int32)
        )
        inputs[layout.lookback : layout.requests].copy_(lookback)

    def start_step(
        self, runner: Any, layout: EngramStaging, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The carry's inputs for this step: the windows the last step left
        and the runner's rejected counts."""
        pre = runner._pre_async_results
        rejected = None if pre is None else pre.spec_decode_num_rejected_tokens
        if rejected is None:
            rejected = self._zeros(runner, device)
        windows = self._windows
        if windows is None:
            windows = self._start(layout, device)
        return windows, rejected

    def carry_inputs(
        self, runner: Any, layout: EngramStaging, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero windows and rejected counts shaped like a step's."""
        return self._start(layout, device), self._zeros(runner, device)

    def keep(self, windows: torch.Tensor) -> None:
        """The windows of a step that carried in a program of its own."""
        self._windows = windows

    def _zeros(self, runner: Any, device: torch.device) -> torch.Tensor:
        if self._no_rejected is None:
            rows = runner._async_spec_source_rows()
            self._no_rejected = torch.zeros(rows, dtype=torch.int32, device=device)
        return self._no_rejected

    def _start(self, layout: EngramStaging, device: torch.device) -> torch.Tensor:
        size = layout.max_reqs * (layout.orders + self.width)
        return torch.zeros(size, dtype=torch.int32, device=device)

    @torch.no_grad()
    def precompile(
        self,
        runner: Any,
        inputs: torch.Tensor,
        layout: EngramStaging,
        buckets: list[int],
    ) -> None:
        """Warm the carry at every token bucket: on a v6e, a compile
        mid-serving allocated HBM scratch next to a full KV cache
        (observed)."""
        from vllm_torchtpu.utils import synchronize_tensors

        device = inputs.device
        windows = self._start(layout, device)
        rejected = self._zeros(runner, device)
        with runner._precompile_timed("Hy4-Flash Engram verify windows"):
            for num_tokens in buckets:
                ids = torch.zeros(num_tokens, dtype=torch.int32, device=device)
                synchronize_tensors(list(self._carry(inputs, windows, rejected, ids)))
