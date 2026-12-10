# SPDX-License-Identifier: Apache-2.0
"""One reordered token snapshot and shared GDN/QSA/PLE ragged geometry."""

import math
import time
from typing import TYPE_CHECKING, cast

import torch
from vllm.forward_context import set_forward_context

from vllm_torchtpu import envs
from vllm_torchtpu.compilation.direct_dispatch import tpu_compile
from vllm_torchtpu.kv_cache_materializer import LayerKVCache
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    stage_h2d_upload,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel_runtime.qwen38_glue_cuts import glue_cut
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.utils import synchronize_tensors

from .cache import Qwen4ExpCache
from .config import (
    first_qsa_layer_index,
    mtp_layer_prefixes,
    num_speculative_tokens,
    use_unified_pool,
)

if TYPE_CHECKING:
    from .pooled_cache import Qwen4ExpPooledCache

logger = init_logger(__name__)

# VLLM_TPU_QWEN4_FUSED_PREP_CHECK: log the accumulated mismatches every N checks.
FUSED_CHECK_LOG_EVERY = 500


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
    as one ``[rows, width + 1]`` int64 array whose last column is the window's first
    position."""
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


def merge_recent_ngram_context(
    history, recent_tokens, recent_context, recent_lengths, previous_rows, context
):
    """Replace host-store context tokens the previous step saw on device only.

    With async scheduling and speculative decoding, the drafts a step accepts
    reach the host token store only after the following step has prepared its
    inputs, so the store holds placeholders at positions ``(c, c + accepted]``
    of the previous chunk ``c``. ``recent_tokens[r]`` is that previous chunk's
    n-gram context followed by its first chunk tokens (as verified on
    device), ``recent_context[r]`` its context length and ``recent_lengths[r]``
    how many chunk tokens it holds. Context positions inside that span read
    it; all others keep the host value.

    ``previous_rows[i]`` is current row ``i``'s row in the previous step's
    record, or -1 when the request did not run in the previous step.
    """
    width = history.shape[1]
    rows = previous_rows.clamp(min=0)
    tokens = recent_tokens[rows]
    base = recent_context[rows]
    columns = torch.arange(width, device=history.device, dtype=context.dtype)
    positions = context[:, None] - width + columns[None]
    index = positions - base[:, None] + width
    usable = (
        (previous_rows >= 0)[:, None]
        & (positions >= 0)
        & (index >= 0)
        & (index < width + recent_lengths[rows][:, None])
    )
    gathered = torch.gather(tokens, 1, index.clamp(0, tokens.shape[1] - 1))
    return torch.where(usable, gathered, history)


def pack_recent_record(tokens, context, lengths):
    """VLLM_TPU_GLUE_CUTS=ngrampack: one record row per batch row: ``tokens``
    [rows, ngram - 1 + spec window] (the chunk's n-gram context, then its first
    tokens), its context length and its chunk length, as one [rows, tokens + 2]
    tensor in ``tokens``' dtype (one gather or scatter moves a whole row)."""
    return torch.cat(
        [tokens, context[:, None].to(tokens.dtype), lengths[:, None].to(tokens.dtype)],
        dim=1,
    )


def merge_recent_ngram_context_packed(history, recent, previous_rows, context):
    """``merge_recent_ngram_context`` on a packed record (``pack_recent_record``):
    one row gather instead of three. Same values."""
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


def merge_recent_record(history, recent, previous_rows, context):
    """``merge_recent_ngram_context`` for either record form: a (tokens, context,
    lengths) tuple or a packed tensor."""
    if isinstance(recent, torch.Tensor):
        return merge_recent_ngram_context_packed(history, recent, previous_rows, context)
    return merge_recent_ngram_context(history, *recent, previous_rows, context)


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
):
    """``Qwen4ExpAdapter.prepare_inputs``'s device work as one function, so it
    compiles to one program (VLLM_TPU_QWEN4_FUSED_PREP) instead of ~20 eager
    launches per step.

    ``scalars`` = [row_start, num_requests, previous_rows...] (one upload);
    ``store`` is the device token store, or with ``window`` the uploaded
    ``ngram_window_from_host`` array. ``current``'s three record tensors are
    updated in place exactly like ``_speculative_ngram_context``. Returns
    (context, history, slots, valid_tokens). With ``functional``
    (VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL) ``current`` is left alone and its
    updated record is returned as a fifth item instead: input mutations cost a
    per-tensor eager copy-back after the program.
    """
    if scalars.dtype != torch.int64:
        return _fused_step_inputs_narrow(
            starts, seq_lens, state_indices, store, scalars, previous, current, ids,
            window=window, pooled=pooled, spec_window=spec_window,
            eos_token_id=eos_token_id, ngram_size=ngram_size, functional=functional,
        )
    rows = starts.shape[0] - 1
    row_start = scalars[0]
    num_requests = scalars[1]
    lengths_now = starts[1:] - starts[:-1]
    context = (seq_lens - lengths_now).to(torch.int64)
    row_range = torch.arange(rows, device=starts.device)
    valid_rows = row_range < num_requests
    if pooled:
        state_indices = row_range.to(torch.int32)
    slots = torch.where(valid_rows, state_indices, -1).to(torch.int32)
    if window:
        history = ngram_context_from_window(store, context, eos_token_id, ngram_size)
    else:
        row_ids = (row_range.to(torch.int64) + row_start).clamp(max=store.shape[0] - 1)
        history = ngram_context_from_store(
            store, row_ids, context, eos_token_id, ngram_size
        )
    if spec_window:
        prev_tokens, prev_context, prev_lengths = previous
        history = merge_recent_ngram_context(
            history,
            prev_tokens,
            prev_context,
            prev_lengths,
            scalars[2 : 2 + rows],
            context,
        )
        tokens, recent_context, recent_lengths = current
        ids64 = ids.to(torch.int64)
        offsets = torch.arange(spec_window, device=ids.device)
        chunk = ids64[
            (starts[:-1, None].to(torch.int64) + offsets).clamp(0, ids.shape[0] - 1)
        ]
        target = torch.where(valid_rows, row_range + row_start, tokens.shape[0] - 1)
        new_tokens = torch.cat([history, chunk], dim=1)
        new_lengths = lengths_now.to(torch.int64).clamp(max=spec_window)
        if functional:
            record = (
                tokens.index_copy(0, target, new_tokens),
                recent_context.index_copy(0, target, context),
                recent_lengths.index_copy(0, target, new_lengths),
            )
        else:
            tokens.index_copy_(0, target, new_tokens)
            recent_context.index_copy_(0, target, context)
            recent_lengths.index_copy_(0, target, new_lengths)
    valid_tokens = torch.arange(ids.shape[0], device=ids.device) < starts[-1]
    if functional:
        return context, history, slots, valid_tokens, (record if spec_window else None)
    return context, history, slots, valid_tokens


def _fused_step_inputs_narrow(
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
    functional: bool,
):
    """``fused_step_inputs`` with the bookkeeping in ``scalars``' dtype
    (VLLM_TPU_GLUE_CUTS=inputs32: int32 uploads, window and records; token ids,
    positions and row numbers fit, and int64 compiles to paired 32-bit ops on the
    TPU). Same values; context and history are still returned as int64."""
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
        history = merge_recent_record(history, previous, scalars[2 : 2 + rows], context)
        packed = isinstance(current, torch.Tensor)  # VLLM_TPU_GLUE_CUTS=ngrampack
        offsets = torch.arange(spec_window, dtype=index_dtype, device=ids.device)
        chunk = ids[
            (starts[:-1, None].to(index_dtype) + offsets).clamp(0, ids.shape[0] - 1)
        ]
        rec0 = current if packed else current[0]
        target = torch.where(valid_rows, row_range + row_start, rec0.shape[0] - 1)
        new_tokens = torch.cat([history, chunk.to(history.dtype)], dim=1)
        new_lengths = lengths_now.clamp(max=spec_window)
        # index_put, not index_copy: index_copy takes int64 indices only.
        if packed:
            updates = (
                (current, pack_recent_record(
                    new_tokens.to(current.dtype), context, new_lengths
                )),
            )
        else:
            updates = (
                (current[0], new_tokens),
                (current[1], context),
                (current[2], new_lengths),
            )
        if functional:
            record = tuple(
                rec.index_put((target,), new.to(rec.dtype)) for rec, new in updates
            )
            if packed:
                (record,) = record
        else:
            for rec, new in updates:
                rec.index_put_((target,), new.to(rec.dtype))
    valid_tokens = (
        torch.arange(ids.shape[0], dtype=starts.dtype, device=ids.device) < starts[-1]
    )
    out = (context.to(torch.int64), history.to(torch.int64), slots, valid_tokens)
    if functional:
        out += (record if spec_window else None,)
    return out


def dummy_query_lengths(num_tokens, num_reqs, max_active):
    active = min(num_tokens, num_reqs, max_active)
    lengths = [1] * active + [0] * (num_reqs - active)
    lengths[active - 1] += num_tokens - active
    return lengths


class Qwen4ExpAdapter:
    def __init__(self, runner):
        self.runner = runner
        self.pooled = use_unified_pool()
        self.config = runner.model_config.hf_text_config
        self.block_size = runner.cache_config.block_size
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
        # Two records: the previous step's (read) and this step's (written),
        # so a later chunk of this step never reads this step's rows.
        self._recent: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._previous_rows: dict[str, int] = {}
        self._current_rows: dict[str, int] = {}

    def bind_model(self, model):
        if self.pooled:
            from .pooled_cache import Qwen4ExpPooledCache

            self.cache = Qwen4ExpPooledCache(self.runner, model)
        else:
            self.cache = Qwen4ExpCache(self.runner, model)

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
        mode = envs.VLLM_TPU_QWEN4_NGRAM_WINDOW
        if mode == "1" or (
            mode == "check" and getattr(self, "_ngram_check_left", 200) <= 0
        ):
            # Windowed n-gram context: prepare_inputs copies only the rows' windows
            # (`check`:
            # once its comparisons are done, it runs exactly like `1`).
            self.token_store = batch.token_ids_cpu_tensor
        else:
            self.token_store = batch.token_ids_cpu_tensor.to(
                self.runner.device, non_blocking=True
            )
        if self.spec_window:
            self._previous_rows, self._current_rows = self._current_rows, {}
            self._recent.reverse()
        return self.token_store

    @staticmethod
    def _index_dtype():
        """The fused step-input program's bookkeeping dtype: int32 with
        VLLM_TPU_GLUE_CUTS=inputs32 (uploads, window and records), else int64."""
        return torch.int32 if glue_cut("inputs32") else torch.int64

    def _packed_record(self):
        """VLLM_TPU_GLUE_CUTS=ngrampack (with inputs32): the speculative n-gram
        record as one packed int32 tensor (``pack_recent_record``)."""
        return glue_cut("ngrampack") and self._index_dtype() == torch.int32

    def _recent_buffers(self, device):
        """(previous step's record, this step's record)."""
        if not self._recent:
            # One spare row absorbs the writes of padded batch rows. Token ids
            # and positions fit int32 (VLLM_TPU_GLUE_CUTS=inputs32).
            rows = self.runner.max_num_reqs + 1
            width = self.config.ngram_size - 1 + self.spec_window
            dt = self._index_dtype()
            if self._packed_record():
                self._recent = [
                    torch.zeros((rows, width + 2), dtype=dt, device=device)
                    for _ in range(2)
                ]
                return self._recent[0], self._recent[1]
            self._recent = [
                (
                    torch.zeros((rows, width), dtype=dt, device=device),
                    torch.zeros(rows, dtype=dt, device=device),
                    torch.zeros(rows, dtype=dt, device=device),
                )
                for _ in range(2)
            ]
        return self._recent[0], self._recent[1]

    def _speculative_ngram_context(
        self, snapshot, history, context, starts, current_override=None
    ):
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
        if current_override is not None:
            current = current_override
        history = merge_recent_record(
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
            (current if isinstance(current, torch.Tensor) else current[0]).shape[0] - 1,
        )
        lengths_now = (starts[1:] - starts[:-1]).to(torch.int64)
        if isinstance(current, torch.Tensor):  # VLLM_TPU_GLUE_CUTS=ngrampack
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
        tokens, recent_context, lengths = current
        tokens.index_copy_(
            0, target, torch.cat([history, chunk], dim=1).to(tokens.dtype)
        )
        recent_context.index_copy_(0, target, context.to(recent_context.dtype))
        lengths.index_copy_(
            0, target, lengths_now.clamp(max=self.spec_window).to(lengths.dtype)
        )
        return history

    def prepare_inputs(self, snapshot):
        folded = (
            getattr(self.runner, "_prep_fold_out", None)
            if envs.VLLM_TPU_PREFWD_PREP_FOLD
            else None
        )
        if folded is not None:
            return self._finish_prep_fold(snapshot, folded)
        if (
            envs.VLLM_TPU_QWEN4_FUSED_PREP
            and envs.VLLM_TPU_QWEN4_NGRAM_WINDOW != "check"
        ):
            return self._prepare_inputs_fused(snapshot)
        return self._prepare_inputs_eager(snapshot)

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
        mode = envs.VLLM_TPU_QWEN4_NGRAM_WINDOW
        if mode in ("1", "check"):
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
            if mode == "check" and snapshot.token_store.device.type != "cpu":
                self._check_ngram_window(snapshot, row_ids, context, history)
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
                snapshot, history, context, starts, current_override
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
            valid_tokens=torch.arange(snapshot.num_tokens, device=runner.device)
            < starts[-1],
            main_block_table=tables[0],
            compressed_block_table=tables[1],
        )
        return kwargs

    def _block_tables(self, snapshot, rows):
        attention = f"{self.attention_prefix}.self_attn"
        return [
            # Metadata uses the genuine native group table, never state slots.
            snapshot.attention_metadata[name].block_tables.reshape(rows, -1)
            for name in (self._main_owner(attention), self._compressed_owner(attention))
        ]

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

    def _fused_host_args(self, row_start, num_requests, rows, token_store):
        """``fused_step_inputs``'s host-built inputs for one chunk: the scalars
        array (recording this chunk's rows for the next step), the speculative
        record pair and the n-gram store (with the window, its upload)."""
        import numpy as np

        runner = self.runner
        np_dtype = np.int32 if self._index_dtype() == torch.int32 else np.int64
        scalars = np.full(2 + (rows if self.spec_window else 0), -1, dtype=np_dtype)
        scalars[0] = row_start
        scalars[1] = num_requests
        if self.spec_window:
            req_ids = runner.input_batch.req_ids
            for i in range(num_requests):
                req_id = req_ids[row_start + i]
                scalars[2 + i] = self._previous_rows.get(req_id, -1)
                self._current_rows[req_id] = row_start + i
            previous, current = self._recent_buffers(runner.device)
        else:
            previous = current = None
        window = envs.VLLM_TPU_QWEN4_NGRAM_WINDOW == "1"
        if window:
            width = max(self.spec_window - 1, 0) + self.config.ngram_size - 1
            store = self._host_upload(
                ngram_window_from_host(
                    runner.input_batch.token_ids_cpu_tensor.numpy(),
                    runner.input_batch.num_computed_tokens_cpu,
                    row_start,
                    num_requests,
                    rows,
                    width,
                    self.config.eos_token_id,
                    dtype=np_dtype,
                )
            )
        else:
            store = token_store
        return scalars, previous, current, window, store

    def prep_fold_supported(self):
        """VLLM_TPU_PREFWD_PREP_FOLD: ``prepare_inputs`` runs the functional
        fused program, the only form the runner's folded prep reproduces."""
        return bool(
            self.spec_window
            and envs.VLLM_TPU_QWEN4_FUSED_PREP
            and envs.VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL
            and envs.VLLM_TPU_QWEN4_NGRAM_WINDOW != "check"
            and not envs.VLLM_TPU_QWEN4_FUSED_PREP_CHECK
        )

    def _prep_fold_static(self, window):
        return dict(
            window=window,
            pooled=self.pooled,
            spec_window=self.spec_window,
            eos_token_id=self.config.eos_token_id,
            ngram_size=self.config.ngram_size,
        )

    def prep_fold_args(self, row_start, num_requests, starts, state_indices):
        """VLLM_TPU_PREFWD_PREP_FOLD: ``fused_step_inputs``'s inputs other than
        seq_lens and the ids, as (tensors, static kwargs), for the runner's
        folded prep program. Records this chunk's rows exactly as
        ``_prepare_inputs_fused`` does (idempotent, so an unfolded fallback
        repeating it is harmless); ``prepare_inputs`` then takes the folded
        outputs (``_finish_prep_fold``)."""
        rows = starts.shape[0] - 1
        scalars, previous, current, window, store = self._fused_host_args(
            row_start, num_requests, rows, self.token_store
        )
        tensors = (
            starts,
            starts if self.pooled else state_indices,
            store,
            self._scalars_upload(scalars),
            previous,
            current,
        )
        return tensors, self._prep_fold_static(window)

    def prep_fold_warm_args(self, starts, state_indices):
        """``prep_fold_args``'s shapes and dtypes, without the bookkeeping, for
        warmup (as ``precompile_fused_inputs`` builds them)."""
        runner = self.runner
        device = runner.device
        rows = starts.shape[0] - 1
        window = envs.VLLM_TPU_QWEN4_NGRAM_WINDOW == "1"
        if window:
            width = max(self.spec_window - 1, 0) + self.config.ngram_size - 1
            store = torch.zeros((rows, width + 1), dtype=self._index_dtype()).to(device)
        else:
            host = runner.input_batch.token_ids_cpu_tensor
            store = torch.zeros(tuple(host.shape), dtype=host.dtype).to(device)
        scalars = torch.full((2 + rows,), -1, dtype=self._index_dtype())
        scalars[:2] = 0
        previous, current = self._recent_buffers(device)
        tensors = (
            starts,
            starts if self.pooled else state_indices,
            store,
            scalars.to(device),
            previous,
            current,
        )
        return tensors, self._prep_fold_static(window)

    def _finish_prep_fold(self, snapshot, folded):
        """``_prepare_inputs_fused``'s result from the folded prep program's
        outputs: only the block tables are left to read."""
        assert folded["ids"] is snapshot.input_ids
        assert folded["row_start"] == snapshot.row_start
        assert folded["num_requests"] == snapshot.num_requests
        context, history, slots, valid_tokens, record = folded["prepped"]
        self._recent[1] = record
        starts = self.runner._attn_metadata_builder_ctx.query_start_loc
        tables = self._block_tables(snapshot, starts.shape[0] - 1)
        return dict(
            query_start_loc=starts,
            ngram_context=history,
            state_slots=slots,
            context_lens=context,
            valid_tokens=valid_tokens,
            main_block_table=tables[0],
            compressed_block_table=tables[1],
        )

    def _prepare_inputs_fused(self, snapshot):
        """VLLM_TPU_QWEN4_FUSED_PREP: ``prepare_inputs`` with its device work in
        one compiled program (``fused_step_inputs``) fed by at most two uploads."""
        runner = self.runner
        ctx = runner._attn_metadata_builder_ctx
        starts = ctx.query_start_loc
        rows = starts.shape[0] - 1
        scalars, previous, current, window, store = self._fused_host_args(
            snapshot.row_start, snapshot.num_requests, rows, snapshot.token_store
        )
        state_indices = starts if self.pooled else ctx.mamba_state_indices
        check = envs.VLLM_TPU_QWEN4_FUSED_PREP_CHECK
        reference = None
        if check and snapshot.num_requests:
            # Reference first, on copies of this step's record: the eager path
            # as it would run without the flag.
            if current is None:
                clones = None
            elif isinstance(current, torch.Tensor):
                clones = current.clone()
            else:
                clones = tuple(t.clone() for t in current)
            reference = (self._prepare_inputs_eager(snapshot, clones), clones)
        seq_lens = ctx.seq_lens - 1 if check == "fault" else ctx.seq_lens
        functional = envs.VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL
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
        )
        context, history, slots, valid_tokens = out[:4]
        if functional and current is not None:
            current = self._recent[1] = out[4]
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
        return dict(
            query_start_loc=starts,
            ngram_context=history,
            state_slots=slots,
            context_lens=context,
            valid_tokens=valid_tokens,
            main_block_table=tables[0],
            compressed_block_table=tables[1],
        )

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
        if isinstance(current, torch.Tensor):
            bad = bad + (current != ref_current).any(dim=1).sum()
        elif current is not None:
            for got, want in zip(current, ref_current):
                bad = bad + (got != want).reshape(got.shape[0], -1).any(dim=1).sum()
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

    def precompile_fused_inputs(self, num_tokens_paddings, rows_options):
        """Compile ``fused_step_inputs`` for every (rows, num_tokens) bucket a
        step can reach, under no_grad like execute_model, before serving."""
        if not envs.VLLM_TPU_QWEN4_FUSED_PREP:
            return
        runner = self.runner
        device = runner.device
        window = envs.VLLM_TPU_QWEN4_NGRAM_WINDOW == "1"
        store_rows = runner.input_batch.token_ids_cpu_tensor.shape[0]
        with torch.no_grad():
            for rows in sorted({r for r in rows_options if r}):
                starts = torch.zeros(rows + 1, dtype=torch.int32, device=device)
                seq_lens = torch.zeros(rows, dtype=torch.int32, device=device)
                state = torch.zeros(rows, dtype=torch.int32, device=device)
                if window:
                    width = max(self.spec_window - 1, 0) + self.config.ngram_size - 1
                    store = torch.zeros(
                        (rows, width + 1), dtype=self._index_dtype(), device=device
                    )
                else:
                    store = torch.zeros(
                        (store_rows, runner.input_batch.token_ids_cpu_tensor.shape[1]),
                        dtype=runner.input_batch.token_ids_cpu_tensor.dtype,
                        device=device,
                    )
                scalars = torch.full(
                    (2 + (rows if self.spec_window else 0),), -1,
                    dtype=self._index_dtype(),
                ).to(device)
                scalars[:2] = 0
                if self.spec_window:
                    previous, current = self._recent_buffers(device)
                else:
                    previous = current = None
                for num_tokens in num_tokens_paddings:
                    ids = torch.zeros(num_tokens, dtype=torch.int32, device=device)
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
                        functional=envs.VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL,
                    )
                    synchronize_tensors(out[:4])
        logger.info(
            "Compiled fused qwen4 step inputs for rows %s x %d token buckets",
            sorted({r for r in rows_options if r}),
            len(num_tokens_paddings),
        )

    def _check_ngram_window(self, snapshot, row_ids, context, history):
        """``VLLM_TPU_QWEN4_NGRAM_WINDOW=check``: compare the windowed context with the
        full-store
        one on the live rows for the first 200 steps (one sync each), log the
        mismatches."""
        left = getattr(self, "_ngram_check_left", 200)
        if left <= 0 or snapshot.num_requests == 0:
            return
        self._ngram_check_left = left - 1
        ref = ngram_context_from_store(
            snapshot.token_store,
            row_ids,
            context,
            self.config.eos_token_id,
            self.config.ngram_size,
        )
        n = snapshot.num_requests
        bad = int((ref[:n] != history[:n]).any(dim=1).sum().item())
        self._ngram_check_bad = getattr(self, "_ngram_check_bad", 0) + bad
        if bad or left in (200, 1):
            logger.info(
                "qwen4 ngram window check: %d of %d rows differ this step, %d total, "
                "%d checks left",
                bad,
                n,
                self._ngram_check_bad,
                left - 1,
            )

    def dummy_run(
        self, num_tokens, num_reqs, profile_prefix=None, *, dp_lockstep=False
    ):
        runner = self.runner
        if dp_lockstep:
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
    ):
        runner = self.runner
        assert self.cache is not None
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
            started = time.perf_counter()
            out, _ = runner.forward_model(
                input_ids=ids, positions=positions, model_kwargs=kwargs
            )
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
