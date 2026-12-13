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

# Provenance: copied from src/vllm_torchtpu/models/vllm/qwen4_exp/inputs.py at
# 6279bac3155fb52dbbac163048bbe786c7c92572.
#   Owned by models/qwen4_exp from this copy on.
"""One reordered token snapshot and shared GDN/QSA/PLE ragged geometry."""

import math
import time
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.forward_context import set_forward_context
from vllm.sequence import IntermediateTensors

from vllm_torchtpu import envs as top_envs
from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.kv_cache_materializer import LayerKVCache
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    stage_h2d_upload,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.models.qwen4_exp.experimental.compilation.direct_dispatch import (
    tpu_compile,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner import adapt_carry as _adapt_carry
from vllm_torchtpu.runner import l6_fskip as _l6_fskip
from vllm_torchtpu.runner.model_adapters import ModelAdapter
from vllm_torchtpu.utils import synchronize_tensors

from . import plan, ple_offload
from .cache import Qwen4ExpCache
from .config import (
    QSA_LAYER_TYPES,
    first_qsa_layer_index,
    mtp_layer_prefixes,
    num_speculative_tokens,
    use_unified_pool,
)
from .pp import stage_layers
from .runner.metadata import build_attention_metadata

if TYPE_CHECKING:
    from .pooled_cache import Qwen4ExpPooledCache

logger = init_logger(__name__)
# VLLM_TPU_QWEN4_FUSED_PREP_CHECK logs its running counts every this many checks.
FUSED_CHECK_LOG_EVERY = 500


def _ngram_window() -> bool:
    """The plan's VLLM_TPU_QWEN4_NGRAM_WINDOW: prepare only each row's n-gram
    window on the host instead of uploading the whole token store."""
    return plan.value("VLLM_TPU_QWEN4_NGRAM_WINDOW") == "1"


def ngram_context_from_store(
    token_store, row_indices, context_lens, eos_token_id, ngram_size
):
    columns = context_lens[:, None] + torch.arange(
        1 - ngram_size, 0, dtype=torch.int64, device=token_store.device
    )
    gathered = token_store[row_indices[:, None], columns.clamp(min=0)]
    return torch.where(columns >= 0, gathered.to(torch.int64), eos_token_id)


def ngram_window_from_host(
    token_ids,
    num_computed,
    row_start,
    num_requests,
    rows,
    width,
    eos_token_id,
    dtype=None,
):
    """Host side of the windowed n-gram context: per live row the last ``width``
    host-store tokens
    before its host context ``num_computed[row_start + i]`` (async spec decoding
    advances the host
    context optimistically; the device context is at most ``width - ngram_size + 1``
    tokens shorter),
    as one ``[rows, width + 1]`` int64 (or ``dtype``) array whose last column is the
    window's first position."""
    import numpy as np

    out = np.zeros((rows, width + 1), dtype=dtype or np.int64)
    if num_requests:
        ctx = np.asarray(
            num_computed[row_start : row_start + num_requests], dtype=np.int64
        )
        lo = ctx - width
        cols = lo[:, None] + np.arange(width)
        vals = token_ids[
            np.arange(row_start, row_start + num_requests)[:, None],
            np.clip(cols, 0, None),
        ]
        out[:num_requests, :width] = np.where(cols >= 0, vals, eos_token_id)
        out[:num_requests, width] = lo
    return out


def ngram_context_from_window(window, context_lens, eos_token_id, ngram_size):
    """``ngram_context_from_store`` over ``ngram_window_from_host``'s device copy."""
    width = window.shape[1] - 1
    columns = context_lens[:, None] + torch.arange(
        1 - ngram_size, 0, dtype=context_lens.dtype, device=window.device
    )
    index = (columns - window[:, width:]).clamp(0, width - 1)
    gathered = torch.gather(window[:, :width], 1, index)
    return torch.where(columns >= 0, gathered, eos_token_id)


def pack_recent_record(tokens, context, lengths):
    """One record row per batch row: ``tokens`` [rows, ngram - 1 + spec window]
    (the chunk's n-gram context, then its first tokens), its context length
    and its chunk length, as one [rows, tokens + 2] tensor in ``tokens``'
    dtype (one gather or scatter moves a whole row)."""
    return torch.cat(
        [tokens, context[:, None].to(tokens.dtype), lengths[:, None].to(tokens.dtype)],
        dim=1,
    )


def merge_recent_ngram_context(history, recent, previous_rows, context):
    """Replace host-store context tokens the previous step saw on device only.

    With async scheduling and speculative decoding, the drafts a step accepts
    reach the host token store only after the following step has prepared its
    inputs, so the store holds placeholders at positions ``(c, c + accepted]``
    of the previous chunk ``c``. ``recent[r]`` (``pack_recent_record``) holds
    that previous chunk's n-gram context followed by its first chunk tokens
    (as verified on device), its context length and how many chunk tokens it
    holds. Context positions inside that span read it; all others keep the
    host value.

    ``previous_rows[i]`` is current row ``i``'s row in the previous step's
    record, or -1 when the request did not run in the previous step.
    """
    width = history.shape[1]
    record = recent[previous_rows.clamp(min=0)]
    num_tokens = record.shape[1] - 2
    tokens = record[:, :num_tokens]
    base = record[:, num_tokens].to(context.dtype)
    lengths = record[:, num_tokens + 1].to(context.dtype)
    columns = torch.arange(width, device=history.device, dtype=context.dtype)
    positions = context[:, None] - width + columns[None]
    index = positions - base[:, None] + width
    usable = (
        (previous_rows >= 0)[:, None]
        & (positions >= 0)
        & (index >= 0)
        & (index < width + lengths[:, None])
    )
    gathered = torch.gather(tokens, 1, index.clamp(0, num_tokens - 1))
    return torch.where(usable, gathered, history)


def fused_step_inputs(
    starts,
    seq_lens,
    state_indices,
    store,
    scalars,
    previous,
    current,
    ids,
    *,
    window: bool,
    pooled: bool,
    spec_window: int,
    eos_token_id: int,
    ngram_size: int,
    functional: bool = False,
    substitution: tuple | None = None,
):
    """``Qwen4ExpAdapter.prepare_inputs``'s device work as one function, so it
    compiles to one program (VLLM_TPU_QWEN4_FUSED_PREP) instead of ~20 eager
    launches per step.

    ``scalars`` = [row_start, num_requests, previous_rows...] (one upload);
    ``store`` is the device token store, or with ``window`` the uploaded
    ``ngram_window_from_host`` array. ``previous`` / ``current`` are the
    packed records (``pack_recent_record``); ``current`` is updated in place
    exactly like ``_speculative_ngram_context``. Returns
    (context, history, slots, valid_tokens), context and history as int64.
    The bookkeeping runs in ``scalars``' dtype: int32 from the adapter, with
    the window and the records int32 too (token ids, positions and row
    numbers; int64 compiles to paired 32-bit ops on the TPU). With ``functional``
    (VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL) ``current`` is left alone and its
    updated record is returned as a fifth item instead: input mutations cost a
    per-tensor eager copy-back after the program.

    ``substitution`` (VLLM_TPU_SUBST_IN_STEP_INPUTS) = (source, logits
    indices, target logits indices): ``ids`` only gives the step's token
    count and dtype, and the program first runs the runner's steady-decode
    substitution (``_subst_prefix_extract_impl``: the ids are the source's
    first tokens, the verified drafts their gather), then appends the ids
    and the drafts to its outputs.
    """
    if substitution is not None:
        from .runner.subst import _subst_prefix_extract_impl

        source, logits_indices, target_indices = substitution
        ids, drafts = _subst_prefix_extract_impl(
            source, ids.shape[0], ids.dtype, logits_indices, target_indices
        )
    rows = starts.shape[0] - 1
    index_dtype = scalars.dtype
    row_start = scalars[0]
    num_requests = scalars[1]
    lengths_now = (starts[1:] - starts[:-1]).to(index_dtype)
    context = seq_lens.to(index_dtype) - lengths_now
    row_range = torch.arange(rows, dtype=index_dtype, device=starts.device)
    valid_rows = row_range < num_requests
    if pooled:
        state_indices = row_range.to(torch.int32)
    slots = torch.where(valid_rows, state_indices, -1).to(torch.int32)
    if window:
        history = ngram_context_from_window(
            store, context.to(store.dtype), eos_token_id, ngram_size
        )
    else:
        row_ids = (row_range.to(torch.int64) + row_start).clamp(max=store.shape[0] - 1)
        history = ngram_context_from_store(
            store, row_ids, context, eos_token_id, ngram_size
        )
    if spec_window:
        history = merge_recent_ngram_context(
            history, previous, scalars[2 : 2 + rows], context
        )
        offsets = torch.arange(spec_window, dtype=index_dtype, device=ids.device)
        chunk = ids[
            (starts[:-1, None].to(index_dtype) + offsets).clamp(0, ids.shape[0] - 1)
        ]
        target = torch.where(valid_rows, row_range + row_start, current.shape[0] - 1)
        new = pack_recent_record(
            torch.cat([history, chunk.to(history.dtype)], dim=1).to(current.dtype),
            context,
            lengths_now.clamp(max=spec_window),
        )
        # index_put, not index_copy: index_copy takes int64 indices only.
        if functional:
            record = current.index_put((target,), new)
        else:
            current.index_put_((target,), new)
    valid_tokens = (
        torch.arange(ids.shape[0], dtype=starts.dtype, device=ids.device) < starts[-1]
    )
    out = (context.to(torch.int64), history.to(torch.int64), slots, valid_tokens)
    if functional:
        out += (record if spec_window else None,)
    if substitution is not None:
        out += (ids, drafts)
    return out


def dummy_query_lengths(num_tokens, num_reqs, max_active):
    active = min(num_tokens, num_reqs, max_active)
    lengths = [1] * active + [0] * (num_reqs - active)
    lengths[active - 1] += num_tokens - active
    return lengths


class Qwen4ExpAdapter(ModelAdapter):
    supports_pipeline_parallel = True

    def __init__(self, runner):
        self.runner = runner
        self.pooled = use_unified_pool()
        self.config = runner.model_config.hf_text_config
        self.block_size = runner.cache_config.block_size
        # Every QSA layer reads the same main/compressed block tables (one
        # scheduler group each); take them from this pipeline stage's first
        # full-attention layer, whose metadata the stage builds.
        vllm_config = getattr(runner, "vllm_config", None)
        if (
            vllm_config is not None
            and getattr(vllm_config, "parallel_config", None) is not None
        ):
            stage = stage_layers(vllm_config)
            first_qsa = next(
                (i for i in stage if self.config.layer_types[i] in QSA_LAYER_TYPES),
                None,
            )
            if first_qsa is None:
                raise ValueError(
                    f"Pipeline stage with layers {stage.start}..{stage.stop - 1} "
                    "owns no full-attention (QSA) layer; adjust "
                    "VLLM_PP_LAYER_PARTITION so every stage includes at least one "
                    "full-attention layer."
                )
            self.attention_prefix = f"model.layers.{first_qsa}"
        else:
            self.attention_prefix = (
                f"model.layers.{first_qsa_layer_index(self.config.layer_types)}"
            )
        self.cache: Qwen4ExpCache | Qwen4ExpPooledCache | None = None
        self.token_store = None
        # Speculative decoding: each step's verified chunk tokens and n-gram
        # context, kept on device for the next step's n-gram history (see
        # merge_recent_ngram_context). Rows are batch rows of that step.
        spec = num_speculative_tokens(getattr(runner, "vllm_config", None))
        self.spec_window = spec + 1 if spec else 0
        # Two records (pack_recent_record): the previous step's (read) and
        # this step's (written), so a later chunk of this step never reads
        # this step's rows.
        self._recent: list[torch.Tensor] = []
        self._previous_rows: dict[str, int] = {}
        self._current_rows: dict[str, int] = {}
        # The previous fused call's device n-gram window (see `_steady_window`).
        self._window_prev: torch.Tensor | None = None

    def build_attention_metadata(self, ctx, num_reqs_padded):
        """The runner's attention metadata walk, from this directory's copy
        (runner/metadata.py) instead of the shared builder."""
        return build_attention_metadata(self.runner, ctx, num_reqs_padded)

    def bind_model(self, model):
        self._host_ple = None
        if ple_offload.host_ids_enabled():
            for module in model.modules():
                index = getattr(module, "host_ple_index", None)
                if index is not None:
                    self._host_ple = module.layers[index].ple
                    break
            logger.info(
                "PLE host ids: %s",
                f"on for {self._host_ple.prefix}"
                if self._host_ple is not None
                else "no host-offloaded PLE on this stage",
            )
        if self.pooled:
            from .pooled_cache import Qwen4ExpPooledCache

            self.cache = Qwen4ExpPooledCache(self.runner, model)
        else:
            self.cache = Qwen4ExpCache(self.runner, model)
        # Deferred: the fused decode adapter loads its kernel copy.
        # pyrefly: ignore[missing-import]
        from .moe_decode import arm_model, fp4_experts_requested

        arm_model(
            model,
            "target model",
            padding_mask=envs.FUSED_MOE_DECODE_KERNEL_PADDING_MASK,
            fp4_experts=fp4_experts_requested(),
        )
        from .ops import qsa_dcp_decode, tp_ar_decode

        tp_ar_decode.arm(self.runner)
        qsa_dcp_decode.arm(self.runner)

    def bind_draft(self, drafter):
        """Attach the MTP proposer once the draft model has loaded.

        The draft's QSA layer reads its compressed-key and raw-ring group
        metadata by name, so the proposer must carry those entries (in step
        0's target metadata and through its loop-step rebuilds); it only
        discovers the main attention name on its own.
        """
        names = getattr(drafter, "_draft_attn_layer_names", None)
        if names is not None:
            for prefix in mtp_layer_prefixes(self.runner.vllm_config):
                attention = prefix + ".self_attn"
                if attention in names:
                    names.update(
                        {self._compressed_owner(attention), attention + ".raw_ring"}
                    )
        if self.pooled and self.cache is not None:
            cast("Qwen4ExpPooledCache", self.cache).bind_draft()
        draft = getattr(drafter, "draft_model", None)
        if isinstance(draft, torch.nn.Module):
            # pyrefly: ignore[missing-import]
            from .moe_decode import arm_model, mark_lean_draft

            arm_model(draft, "draft model")
            from . import hxsmall

            if hxsmall.on("VLLM_TPU_HXS_LEAN_DRAFT"):
                mark_lean_draft(draft)

    def _compressed_owner(self, attention: str) -> str:
        """Cache group name addressing a QSA layer's compressed keys.

        Packed pools (``QWEN4_EXP_PACK_COMPRESSED_K``) store the MTP draft's
        keys in a group shared with target layers.
        """
        layout = getattr(self.cache, "layout", None) if self.pooled else None
        if layout is None:
            return attention + ".compressed_k"
        return layout.compressed_owner(attention)[0]

    def _main_owner(self, attention: str) -> str:
        """Cache group name addressing a QSA layer's main KV.

        Paired pools (``QWEN4_EXP_PACK_MAIN_KV``) store a layer's main KV in
        the group of the first layer of its pair.
        """
        layout = getattr(self.cache, "layout", None) if self.pooled else None
        if layout is None:
            return attention
        return layout.main_owner(attention)[0]

    def get_kv_cache_spec(self):
        assert self.cache is not None
        return self.cache.get_specs()

    def initialize_kv_cache(self, config) -> dict[str, LayerKVCache] | None:
        assert self.cache is not None
        return self.cache.initialize(config)

    def kv_cache_memory_budget(self) -> int | None:
        """Bytes to report for the KV cache after profiling, or None.

        The unified pool under HBM sizing reports its own budget; every
        other configuration keeps the worker's default accounting.
        """
        cache = self.cache
        if not self.pooled or cache is None:
            return None
        pooled = cast("Qwen4ExpPooledCache", cache)
        return pooled.memory_budget() if pooled.hbm_sizing else None

    def begin_step(self):
        # Exactly one immutable H2D snapshot after runner request reordering.
        # Row numbers in this store are unrelated to state slots/page IDs.
        batch = self.runner.input_batch
        if _ngram_window():
            # Windowed n-gram context: prepare_inputs copies only the rows' windows.
            self.token_store = batch.token_ids_cpu_tensor
        else:
            _l6_fskip.S.n += 1
            self.token_store = batch.token_ids_cpu_tensor.to(
                self.runner.device, non_blocking=True
            )
        if self.spec_window:
            self._previous_rows, self._current_rows = self._current_rows, {}
            self._recent.reverse()
        return self.token_store

    def _recent_buffers(self, device):
        """(previous step's record, this step's record)."""
        if not self._recent:
            # One spare row absorbs the writes of padded batch rows. Token ids
            # and positions fit int32 (see fused_step_inputs).
            rows = self.runner.max_num_reqs + 1
            width = self.config.ngram_size - 1 + self.spec_window + 2
            self._recent = [
                torch.zeros((rows, width), dtype=torch.int32, device=device)
                for _ in range(2)
            ]
        return self._recent[0], self._recent[1]

    def _speculative_ngram_context(self, snapshot, history, context, starts):
        """Correct and record n-gram context across speculative steps."""
        runner = self.runner
        rows = starts.shape[0] - 1
        req_ids = runner.input_batch.req_ids
        previous_np = torch.full((rows,), -1, dtype=torch.int64)
        for i in range(snapshot.num_requests):
            req_id = req_ids[snapshot.row_start + i]
            previous_np[i] = self._previous_rows.get(req_id, -1)
            self._current_rows[req_id] = snapshot.row_start + i
        previous, current = self._recent_buffers(runner.device)
        history = merge_recent_ngram_context(
            history,
            previous,
            stage_h2d_upload(runner, previous_np),
            context,
        )
        # Record this chunk for the next step: corrected context, then its
        # first spec_window tokens (all a verify window can accept).
        ids = snapshot.input_ids.to(torch.int64)
        offsets = torch.arange(self.spec_window, device=ids.device)
        chunk = ids[
            (starts[:-1, None].to(torch.int64) + offsets).clamp(0, ids.shape[0] - 1)
        ]
        live = torch.arange(rows, device=ids.device) < snapshot.num_requests
        target = torch.where(
            live,
            torch.arange(rows, device=ids.device) + snapshot.row_start,
            current.shape[0] - 1,
        )
        lengths_now = (starts[1:] - starts[:-1]).to(torch.int64)
        current.index_copy_(
            0,
            target,
            pack_recent_record(
                torch.cat([history, chunk], dim=1).to(current.dtype),
                context,
                lengths_now.clamp(max=self.spec_window),
            ),
        )
        return history

    def prepare_inputs(self, snapshot):
        if plan.value("VLLM_TPU_QWEN4_FUSED_PREP"):
            return self._prepare_inputs_fused(snapshot)
        assert getattr(snapshot, "substitution", None) is None
        return self._prepare_inputs_eager(snapshot)

    def accepts_substitution(self) -> bool:
        """VLLM_TPU_SUBST_IN_STEP_INPUTS: `prepare_inputs` can run the
        runner's steady-decode substitution in its input program (the fused
        path without its eager cross-check). It then returns the substituted
        ids and the verified drafts under `substituted_input_ids` /
        `verified_draft_token_ids`, for the runner to take out of the model
        kwargs."""
        return bool(
            envs.VLLM_TPU_SUBST_IN_STEP_INPUTS
            and plan.value("VLLM_TPU_QWEN4_FUSED_PREP")
            and plan.value("VLLM_TPU_QWEN4_NGRAM_WINDOW") != "check"
            and not envs.VLLM_TPU_QWEN4_FUSED_PREP_CHECK
            and not _adapt_carry.on()
        )

    def _prepare_inputs_eager(self, snapshot, current_override=None):
        runner = self.runner
        ctx = runner._attn_metadata_builder_ctx
        starts = ctx.query_start_loc
        rows = starts.shape[0] - 1
        context = (ctx.seq_lens - (starts[1:] - starts[:-1])).to(torch.int64)
        valid_rows = torch.arange(rows, device=runner.device) < snapshot.num_requests
        state_indices = (
            torch.arange(rows, dtype=torch.int32, device=runner.device)
            if self.pooled
            else ctx.mamba_state_indices
        )
        slots = torch.where(valid_rows, state_indices, -1).to(torch.int32)
        row_ids = (
            torch.arange(rows, dtype=torch.int64, device=runner.device)
            + snapshot.row_start
        )
        row_ids = row_ids.clamp(max=snapshot.token_store.shape[0] - 1)
        if _ngram_window():
            # Device context >= host context - spec tokens: a window of spec + ngram - 1
            # tokens.
            width = max(self.spec_window - 1, 0) + self.config.ngram_size - 1
            window = ngram_window_from_host(
                runner.input_batch.token_ids_cpu_tensor.numpy(),
                runner.input_batch.num_computed_tokens_cpu,
                snapshot.row_start,
                snapshot.num_requests,
                rows,
                width,
                self.config.eos_token_id,
            )
            history = ngram_context_from_window(
                stage_h2d_upload(runner, torch.from_numpy(window)),
                context,
                self.config.eos_token_id,
                self.config.ngram_size,
            )
        else:
            history = ngram_context_from_store(
                snapshot.token_store,
                row_ids,
                context,
                self.config.eos_token_id,
                self.config.ngram_size,
            )
        if self.spec_window:
            history = self._speculative_ngram_context(
                snapshot, history, context, starts
            )
        tables = []
        attention = f"{self.attention_prefix}.self_attn"
        for name in (self._main_owner(attention), self._compressed_owner(attention)):
            # Metadata uses the genuine native group table, never state slots.
            table = snapshot.attention_metadata[name].block_tables.reshape(rows, -1)
            tables.append(table)
        kwargs = dict(
            query_start_loc=starts,
            ngram_context=history,
            state_slots=slots,
            context_lens=context,
            valid_tokens=torch.arange(snapshot.num_tokens_padded, device=runner.device)
            < starts[-1],
            main_block_table=tables[0],
            compressed_block_table=tables[1],
        )
        host_ple = self.__dict__.get("_host_ple")
        if host_ple is not None:
            self._stash_host_ple_ids(host_ple, snapshot, rows)
        return kwargs

    def _stash_host_ple_ids(self, ple, snapshot, rows):
        """VLLM_TPU_PLE_HOST_IDS: compute this chunk's PLE table rows on the host."""
        ple_offload.clear_host_ids()
        runner = self.runner
        if (
            snapshot.row_start != 0
            or snapshot.num_requests != runner.input_batch.num_reqs
            or self.spec_window
            or runner.scheduler_config.async_scheduling
            or plan.value("VLLM_TPU_PLE_HOST_FAST_LOOKUP")
            or plan.value("VLLM_TPU_PLE_HOST_OVERLAP")
        ):
            return
        qsl = runner.query_start_loc_cpu[: rows + 1]
        seq = runner.seq_lens_cpu[:rows]
        context = (seq - (qsl[1:] - qsl[:-1])).to(torch.int64)
        store = runner.input_batch.token_ids_cpu_tensor
        row_ids = torch.arange(rows, dtype=torch.int64) + snapshot.row_start
        row_ids = row_ids.clamp(max=store.shape[0] - 1)
        history = ngram_context_from_store(
            store, row_ids, context, self.config.eos_token_id, self.config.ngram_size
        )
        ids = ple.host_ids(
            runner.input_ids_cpu[: snapshot.num_tokens], qsl, history, qsl[-1:]
        )
        if ids is not None:
            ple_offload.stash_host_ids(ple.prefix, ids)

    def _block_tables(self, snapshot, rows):
        attention = f"{self.attention_prefix}.self_attn"
        # Metadata uses the genuine native group table, never state slots.
        sources = [
            snapshot.attention_metadata[name].block_tables
            for name in (self._main_owner(attention), self._compressed_owner(attention))
        ]
        if not (_l6_ab.ACTIVE and _l6_ab.on("steady")):
            return [table.reshape(rows, -1) for table in sources]
        # q38 L6-STEADY: the same source tensors (a steady step reuses the last
        # full walk's tables) give the same views; skip the two reshapes.
        prev = self.__dict__.get("_l6_steady_tables")
        if (
            prev is not None
            and prev[0] == rows
            and prev[1] is sources[0]
            and prev[2] is sources[1]
        ):
            _l6_ab.note("steady", "tbl_reuse")
            return list(prev[3])
        views = [table.reshape(rows, -1) for table in sources]
        self._l6_steady_tables = (rows, sources[0], sources[1], tuple(views))
        return views

    def _host_upload(self, array):
        """Upload a small host array, owned by the runner until a staging
        fence covers the non-blocking copy (see `stage_h2d_upload`)."""
        return stage_h2d_upload(self.runner, torch.from_numpy(array))

    def _scalars_upload(self, scalars):
        """The step's [row_start, num_requests, previous rows] upload, reused
        while its values repeat (steady decode of the same request set)."""
        key = scalars.tobytes()
        prev = getattr(self, "_scalars_prev", None)
        if prev is not None and prev[0] == key:
            return prev[1]
        dev = self._host_upload(scalars)
        self._scalars_prev = (key, dev)
        return dev

    def _prepare_inputs_fused(self, snapshot):
        """VLLM_TPU_QWEN4_FUSED_PREP: ``prepare_inputs`` with its device work in
        one compiled program (``fused_step_inputs``) fed by at most two uploads."""
        import numpy as np

        if self.__dict__.get("_host_ple") is not None:
            ple_offload.clear_host_ids()

        if _adapt_carry.on():
            adc_out = _adapt_carry.adapter_prepare(self, snapshot)
            if adc_out is not None:
                return adc_out

        runner = self.runner
        ctx = runner._attn_metadata_builder_ctx
        starts = ctx.query_start_loc
        rows = starts.shape[0] - 1
        scalars = np.full(2 + (rows if self.spec_window else 0), -1, dtype=np.int32)
        scalars[0] = snapshot.row_start
        scalars[1] = snapshot.num_requests
        if self.spec_window:
            req_ids = runner.input_batch.req_ids
            for i in range(snapshot.num_requests):
                req_id = req_ids[snapshot.row_start + i]
                scalars[2 + i] = self._previous_rows.get(req_id, -1)
                self._current_rows[req_id] = snapshot.row_start + i
            previous, current = self._recent_buffers(runner.device)
        else:
            previous = current = None
        window = _ngram_window()
        if window:
            store = self._steady_window(snapshot, ctx, rows, scalars)
            if store is None:
                width = max(self.spec_window - 1, 0) + self.config.ngram_size - 1
                store = self._host_upload(
                    ngram_window_from_host(
                        runner.input_batch.token_ids_cpu_tensor.numpy(),
                        runner.input_batch.num_computed_tokens_cpu,
                        snapshot.row_start,
                        snapshot.num_requests,
                        rows,
                        width,
                        self.config.eos_token_id,
                        dtype=np.int32,
                    )
                )
            self._window_prev = store
        else:
            store = snapshot.token_store
        state_indices = starts if self.pooled else ctx.mamba_state_indices
        check = envs.VLLM_TPU_QWEN4_FUSED_PREP_CHECK
        reference = None
        if check and snapshot.num_requests:
            # Reference first, on copies of this step's record: the eager path
            # as it would run without the flag.
            clones = current.clone() if current is not None else None
            reference = (self._prepare_inputs_eager(snapshot, clones), clones)
        seq_lens = ctx.seq_lens - 1 if check == "fault" else ctx.seq_lens
        functional = bool(plan.value("VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL"))
        out = self._fused_fn()(
            starts,
            seq_lens,
            state_indices,
            store,
            self._scalars_upload(scalars),
            previous,
            current,
            snapshot.input_ids,
            window=window,
            pooled=self.pooled,
            spec_window=self.spec_window,
            eos_token_id=self.config.eos_token_id,
            ngram_size=self.config.ngram_size,
            functional=functional,
            substitution=getattr(snapshot, "substitution", None),
        )
        context, history, slots, valid_tokens = out[:4]
        if functional and current is not None:
            # pyrefly: ignore[bad-index, unsupported-operation]
            current = self._recent[1] = out[4]
        substituted = (
            out[-2:] if getattr(snapshot, "substitution", None) is not None else None
        )
        if reference is not None:
            self._check_fused(
                snapshot.num_requests,
                reference,
                current,
                context,
                history,
                slots,
                valid_tokens,
            )
        tables = self._block_tables(snapshot, rows)
        kwargs = dict(
            query_start_loc=starts,
            ngram_context=history,
            state_slots=slots,
            context_lens=context,
            valid_tokens=valid_tokens,
            main_block_table=tables[0],
            compressed_block_table=tables[1],
        )
        if substituted is not None:
            kwargs["substituted_input_ids"], kwargs["verified_draft_token_ids"] = (
                substituted
            )
        return kwargs

    def _steady_window(self, snapshot, ctx, rows, scalars):
        """The previous call's device n-gram window, when this step's live
        rows read none of its values; None when the window must be built.

        On a steady-decode step (the previous step ran the same requests with
        the same token counts) where every live row ran in the previous step
        and both steps verify ``spec_window`` tokens per row, a row's context
        ``c`` is ``base + 1 + accepted``, with ``base`` the previous step's
        context. `merge_recent_ngram_context` then replaces every context
        position ``[c - ngram_size + 1, c - 1]`` that is >= 0 from the
        previous step's record (it covers ``[base - ngram_size + 1,
        base + spec_window)``), and positions < 0 read eos either way. Padded
        rows read the zeros the original upload of the same shape held.
        The previous step's counts come from the runner: its steady cache
        (`_steady_decode_lookup`) holds one entry, keyed on the request ids and
        per-request token counts, so a hit means the previous step ran these
        rows with the counts checked here.
        """
        import numpy as np

        prev = self._window_prev
        n = snapshot.num_requests
        if (
            prev is None
            or prev.shape[0] != rows
            or not getattr(ctx, "steady_hit", False)
            or not self.spec_window
            or not n
            or (scalars[2 : 2 + n] < 0).any()
        ):
            return None
        starts = self.runner.query_start_loc_np[: n + 1]
        if (np.diff(starts) != self.spec_window).any():
            return None
        return prev

    def _check_fused(
        self, n, reference, current, context, history, slots, valid_tokens
    ):
        """VLLM_TPU_QWEN4_FUSED_PREP_CHECK=check (``fault``: the fused program
        reads context - 1, its positive control): on every step with live
        requests compare the fused outputs and this step's speculative record
        with the eager path's. Counts stay on device; one host read every
        ``FUSED_CHECK_LOG_EVERY`` checks logs them."""
        ref, ref_current = reference
        bad = (history[:n] != ref["ngram_context"][:n]).any(dim=1).sum()
        bad = bad + (context[:n] != ref["context_lens"][:n]).sum()
        bad = bad + (slots[:n] != ref["state_slots"][:n]).sum()
        bad = bad + (valid_tokens != ref["valid_tokens"]).sum()
        if current is not None:
            bad = bad + (current != ref_current).any(dim=1).sum()
        if getattr(self, "_fused_check_bad", None) is None:
            self._fused_check_bad = torch.zeros(
                (), dtype=torch.int64, device=bad.device
            )
            self._fused_check_steps = self._fused_check_rows = 0
            self._fused_check_multi = self._fused_check_max_rows = 0
        self._fused_check_bad += bad
        self._fused_check_steps += 1
        self._fused_check_rows += n
        self._fused_check_multi += n > 1
        self._fused_check_max_rows = max(self._fused_check_max_rows, n)
        if self._fused_check_steps % FUSED_CHECK_LOG_EVERY == 1:
            logger.info(
                "qwen4 fused prep check: %d mismatches in %d checked steps (%d rows, "
                "%d steps with >1 row, max %d rows)",
                int(self._fused_check_bad.item()),
                self._fused_check_steps,
                self._fused_check_rows,
                self._fused_check_multi,
                self._fused_check_max_rows,
            )

    def _fused_fn(self):
        fn = getattr(self, "_fused", None)
        if fn is None:
            fn = self._fused = tpu_compile(fused_step_inputs)
        return fn

    def precompile_fused_inputs(
        self, num_tokens_paddings, rows_options, substitution_sources=()
    ):
        """Compile ``fused_step_inputs`` for every (rows, num_tokens) bucket a
        step can reach, under no_grad like execute_model, before serving; with
        ``substitution_sources`` ((length, dtype) of the runner's steady-decode
        substitution sources) also the substitution variant at every bucket a
        source covers (VLLM_TPU_SUBST_IN_STEP_INPUTS)."""
        if not plan.value("VLLM_TPU_QWEN4_FUSED_PREP"):
            return
        runner = self.runner
        if not substitution_sources and hasattr(runner, "_step_substitution_sources"):
            # The shared capture passes none: take Qwen38Runner's.
            substitution_sources = runner._step_substitution_sources()
        device = runner.device
        window = _ngram_window()
        store_rows = runner.input_batch.token_ids_cpu_tensor.shape[0]
        with torch.no_grad():
            for rows in sorted({r for r in rows_options if r}):
                starts = torch.zeros(rows + 1, dtype=torch.int32, device=device)
                seq_lens = torch.zeros(rows, dtype=torch.int32, device=device)
                state = torch.zeros(rows, dtype=torch.int32, device=device)
                if window:
                    width = max(self.spec_window - 1, 0) + self.config.ngram_size - 1
                    store = torch.zeros(
                        (rows, width + 1), dtype=torch.int32, device=device
                    )
                else:
                    store = torch.zeros(
                        (store_rows, runner.input_batch.token_ids_cpu_tensor.shape[1]),
                        dtype=runner.input_batch.token_ids_cpu_tensor.dtype,
                        device=device,
                    )
                scalars = torch.full(
                    (2 + (rows if self.spec_window else 0),), -1, dtype=torch.int32
                ).to(device)
                scalars[:2] = 0
                if self.spec_window:
                    previous, current = self._recent_buffers(device)
                else:
                    previous = current = None
                for num_tokens in num_tokens_paddings:
                    ids = torch.zeros(num_tokens, dtype=torch.int32, device=device)
                    # Steady verify: both index vectors are the padded logits
                    # length, = num_tokens (as the runner's substitution warmup).
                    idx = torch.zeros(num_tokens, dtype=torch.int32, device=device)
                    substitutions = [None] + [
                        (torch.zeros(n, dtype=dtype, device=device), idx, idx)
                        for n, dtype in substitution_sources
                        if n >= num_tokens and self.accepts_substitution()
                    ]
                    for substitution in substitutions:
                        out = self._fused_fn()(
                            starts,
                            seq_lens,
                            starts if self.pooled else state,
                            store,
                            scalars,
                            previous,
                            current,
                            ids,
                            window=window,
                            pooled=self.pooled,
                            spec_window=self.spec_window,
                            eos_token_id=self.config.eos_token_id,
                            ngram_size=self.config.ngram_size,
                            functional=bool(
                                plan.value("VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL")
                            ),
                            substitution=substitution,
                        )
                        synchronize_tensors(out[:4])
        logger.info(
            "Compiled fused qwen4 step inputs for rows %s x %d token buckets",
            sorted({r for r in rows_options if r}),
            len(num_tokens_paddings),
        )

    def dummy_run(
        self,
        num_tokens,
        num_reqs,
        profile_prefix=None,
        *,
        dp_lockstep=False,
        through_handoff=False,
    ):
        runner = self.runner
        if dp_lockstep:
            assert not through_handoff
            return self._idle_run(num_tokens, num_reqs)
        assert runner.input_batch.num_reqs == 0, (
            "S1 dummy calls require no live requests"
        )
        assert self.cache is not None
        lengths = dummy_query_lengths(
            num_tokens, num_reqs, runner.scheduler_config.max_num_seqs
        )
        if self.pooled:
            # Before the KV cache is planned this sizes the profiling
            # scratch pool to exactly what the dummy forward addresses.
            seq_lens = [
                q + (profile_prefix or 0) * (i == 0) for i, q in enumerate(lengths)
            ]
            pooled = cast("Qwen4ExpPooledCache", self.cache)
            pooled.allocate(
                max(
                    pooled.dummy_pages(seq_lens, sum(q > 0 for q in lengths)),
                    1 + sum(math.ceil(n / self.block_size) for n in seq_lens),
                )
            )
        else:
            self.cache.allocate()
        starts_cpu = torch.tensor(
            [0] + lengths, dtype=torch.int32, device="cpu"
        ).cumsum(0, dtype=torch.int32)
        context_cpu = torch.zeros(num_reqs, dtype=torch.int64, device="cpu")
        if profile_prefix is not None:
            context_cpu[0] = profile_prefix
        if (
            max(context_cpu.tolist()[i] + q for i, q in enumerate(lengths))
            > runner.max_model_len
        ):
            raise ValueError("Dummy context exceeds admitted Qwen4Exp context")
        active = sum(q > 0 for q in lengths)
        slots_cpu = torch.tensor(
            list(range(1, active + 1)) + [-1] * (num_reqs - active),
            dtype=torch.int32,
            device="cpu",
        )
        positions_cpu = torch.cat(
            [
                torch.arange(
                    int(context_cpu[i]),
                    int(context_cpu[i]) + q,
                    dtype=torch.int32,
                    device="cpu",
                )
                for i, q in enumerate(lengths)
            ]
        )
        pages_per_req = math.ceil(runner.max_model_len / self.block_size)
        tables_cpu = torch.zeros(
            (num_reqs, pages_per_req), dtype=torch.int32, device="cpu"
        )
        next_page = 1
        for i, q in enumerate(lengths):
            count = math.ceil((int(context_cpu[i]) + q) / self.block_size)
            tables_cpu[i, :count] = torch.arange(
                next_page, next_page + count, dtype=torch.int32, device="cpu"
            )
            next_page += count
        assert next_page <= self.cache.pages, (
            "Dummy pages exceed allocated scratch capacity"
        )
        starts, context, slots, positions, table = [
            t.to(runner.device)
            for t in (starts_cpu, context_cpu, slots_cpu, positions_cpu, tables_cpu)
        ]
        seq_lens = (context + starts[1:] - starts[:-1]).to(torch.int32)
        # All profile/capture tokens do real work. Fresh requests use prefill
        # recurrence; a one-token query remains a valid mixed-path query.
        distribution = torch.tensor(
            [0, 0, active], dtype=torch.int32, device=runner.device
        )
        metadata = AttentionMetadata(
            input_positions=positions,
            block_tables=table.reshape(-1),
            seq_lens=seq_lens,
            query_start_loc=starts,
            request_distribution=distribution,
            mamba_state_indices=slots.clamp(min=0),
        )
        self.token_store = torch.zeros_like(
            runner.input_batch.token_ids_cpu_tensor, device="cpu"
        ).to(runner.device)
        history = ngram_context_from_store(
            self.token_store,
            torch.arange(num_reqs, device=runner.device, dtype=torch.int64),
            context,
            self.config.eos_token_id,
            self.config.ngram_size,
        )
        kwargs = dict(
            query_start_loc=starts,
            ngram_context=history,
            state_slots=slots,
            context_lens=context,
            valid_tokens=torch.ones(num_tokens, dtype=torch.bool, device=runner.device),
            main_block_table=table,
            compressed_block_table=table,
        )
        ids = (
            torch.arange(num_tokens, dtype=torch.int32, device=runner.device) * 37 + 17
        ) % self.config.vocab_size
        return self._dummy_forward(
            ids,
            positions,
            kwargs,
            metadata,
            num_tokens,
            profile_prefix,
            active_rows=active,
            through_handoff=through_handoff,
        )

    def _idle_run(self, num_tokens, num_reqs):
        """Participate in remote work without touching local live owners."""
        device = self.runner.device
        starts = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
        context = torch.zeros(num_reqs, dtype=torch.int64, device=device)
        slots = torch.full((num_reqs,), -1, dtype=torch.int32, device=device)
        positions = torch.zeros(num_tokens, dtype=torch.int32, device=device)
        table = torch.zeros(
            (num_reqs, math.ceil(self.runner.max_model_len / self.block_size)),
            dtype=torch.int32,
            device=device,
        )
        metadata = AttentionMetadata(
            input_positions=positions,
            block_tables=table.reshape(-1),
            seq_lens=torch.zeros(num_reqs, dtype=torch.int32, device=device),
            query_start_loc=starts,
            request_distribution=torch.zeros(3, dtype=torch.int32, device=device),
            mamba_state_indices=torch.zeros_like(slots),
        )
        kwargs = dict(
            query_start_loc=starts,
            ngram_context=torch.full(
                (num_reqs, self.config.ngram_size - 1),
                self.config.eos_token_id,
                dtype=torch.int64,
                device=device,
            ),
            state_slots=slots,
            context_lens=context,
            valid_tokens=torch.zeros(num_tokens, dtype=torch.bool, device=device),
            main_block_table=table,
            compressed_block_table=table,
        )
        return self._dummy_forward(
            torch.zeros_like(positions),
            positions,
            kwargs,
            metadata,
            num_tokens,
            None,
            dp_lockstep=True,
        )

    def _dummy_forward(
        self,
        ids,
        positions,
        kwargs,
        metadata,
        num_tokens,
        profile_prefix,
        *,
        dp_lockstep=False,
        active_rows=0,
        through_handoff=False,
    ):
        runner = self.runner
        assert self.cache is not None
        # Pipeline stages, as the generic runner's _dummy_run: a hand-off
        # forward takes its input from the previous stage and passes its
        # output on; otherwise a later stage runs on stand-in streams.
        handoff = getattr(runner, "_pp_forward_handoff", None)
        if handoff is None:
            handoff = getattr(runner, "_pp_handoff", None)
        intermediate_tensors = None
        if through_handoff:
            assert handoff is not None and profile_prefix is None
            intermediate_tensors = handoff.start_forward(num_tokens)
            take_topk = getattr(runner, "_pp_take_topk_indices", None)
            if take_topk is not None:
                take_topk(intermediate_tensors, num_tokens)
        elif not getattr(runner, "_pp_is_first", True):
            intermediate_tensors = runner._pp_intermediate_tensors(
                num_tokens,
                zeros=profile_prefix is None,
                random=profile_prefix is not None,
            )
            take_topk = getattr(runner, "_pp_take_topk_indices", None)
            if take_topk is not None:
                take_topk(intermediate_tensors, num_tokens)
        per_layer = (
            cast("Qwen4ExpPooledCache", self.cache).dummy_metadata(
                metadata, active_rows
            )
            if self.pooled
            else {name: metadata for name in self.cache.specs}
        )
        with (
            set_forward_context(
                per_layer,
                runner.vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh, vllm_config=runner.vllm_config
            ),
        ):
            if profile_prefix is not None:
                # The inputs reach the device before the clock starts.
                if intermediate_tensors is not None:
                    synchronize_tensors(list(intermediate_tensors.tensors.values()))
                elif (
                    top_envs.TPU_PP_PROFILE_ROBUST_SLOPE
                    or top_envs.TPU_PP_PROFILE_AUTO_ROBUST
                ):
                    synchronize_tensors(
                        [
                            ids,
                            positions,
                            *(
                                v
                                for v in kwargs.values()
                                if isinstance(v, torch.Tensor)
                            ),
                        ]
                    )
            started = time.perf_counter()
            forward_kwargs: dict[str, Any] = {
                "input_ids": ids,
                "positions": positions,
                "model_kwargs": kwargs,
            }
            if intermediate_tensors is not None:
                forward_kwargs["intermediate_tensors"] = intermediate_tensors
            out, _ = runner.forward_model(**forward_kwargs)
            if isinstance(out, IntermediateTensors):
                tensors = list(out.tensors.values())
                if through_handoff:
                    # Leaves padded to the hand-off buffer, without waiting,
                    # as between serving steps.
                    assert handoff is not None
                    handoff.end_forward(
                        runner._pp_outgoing_tensors(out.tensors, num_tokens),
                        num_tokens,
                    )
                    synchronize_tensors(None, wait=False)
                    return None
                # A stage before the last produces no logits.
                synchronize_tensors(tensors)
                runner._hidden_states_dtype = tensors[0].dtype
                return (
                    (time.perf_counter() - started) * 1000
                    if profile_prefix is not None
                    else None
                )
            if through_handoff:
                assert handoff is not None
                handoff.end_forward(None, num_tokens)
            if dp_lockstep and runner.parallel_config.tensor_parallel_size > 1:
                # Match the generic runner's idle-DP protocol. The LM head
                # has a TP collective even when this DP has no live tokens;
                # omitting it leaves busy DP engines waiting on their logits.
                indices = torch.zeros(
                    kwargs["state_slots"].shape[0], dtype=torch.int32, device=out.device
                )
                runner.compute_selected_logits(out, indices)
            else:
                synchronize_tensors(out)
        runner._hidden_states_dtype = out.dtype
        return (
            (time.perf_counter() - started) * 1000
            if profile_prefix is not None
            else None
        )
