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
"""An MTP draft's loop steps 1..K-1 as one compiled program.

Each loop step used to be two host dispatches -- the draft forward and the
lm-head + argmax -- plus a metadata build, so K=3 paid for four programs and
two builds between step 0 and the verify. The steps differ only in values the
device can derive itself: positions and attention seq_lens advance by one, and
the input ids are the previous step's argmax. This program unrolls the steps
and advances both on device, so the host builds step 1's metadata once and
dispatches once.

seq_lens reaches the attention kernel through the forward context, not as an
argument, so the program is handed the same tensor the step-1 metadata holds
and bumps it in place between steps; the traced attention then reads the
bumped value. The caller must pass a tensor built for this call alone.

IndexShare (GLM-5.2 / DeepSeek-V3.2 DSA drafts): draft step 0 computes the
sparse top-k and steps 1..K-1 reuse it, read from the draft's one shared
``topk_indices_buffer``. The next chunk's step-0 indexer overwrites that
buffer, so the per-step loop puts each chunk's saved rows back from the host
before every step. With ``topk_indices_buffer`` the rows come in as
``shared_topk_indices`` and the program stores them into the buffer itself
before each unrolled step (#1517). Eagle3Proposer does not use that form: the
in-graph store is a mutation of a captured buffer, and the compiled program
copies the whole buffer back on every call (s32[4096, 2048], ~68 us/step on
tpu7x). It builds the program without the buffer and restores the chunk's
rows eagerly right before the call instead; no step writes the buffer while
``skip_topk`` is set, so every unrolled step reads those rows. Like every vLLM
program this one is compiled once with its guards dropped, so its first trace
must run with ``skip_topk`` True.

With ``first_step=0`` the program also runs draft step 0 on one row per request
(the two-pass step 0's second pass, see ``Eagle3Proposer._run_mtp_fused_draft``)
and its LM head, so a propose runs one program from step 0 to the last draft
token. Under IndexShare it sets ``skip_topk`` itself while it traces: off for
step 0, whose indexer writes the chunk's top-k rows to the front of the table,
on for steps 1..K-1, which read those rows in the same program. No save,
restore or install of the rows is needed.

With ``kv_rows`` (the KV-only pass's writer, ``mtp_kv_only._KvOnlyWriteOp``)
the program also runs the KV-only pass: it fuses every row of the chunk, writes
their MLA KV and indexer-K entries with the chunk's own step-0 metadata, and
gathers the drafting rows of the fused rows itself, so a two-pass chunk drafts
in one dispatch from its step-0 inputs. Its row count T is a static shape (the
loop bucket p, from ``gather_indices``, is the one dynamic dim), so one program
is built per T.

This lives outside eagle3.py because that module uses postponed annotations,
which ``support_torch_compile`` cannot read.
"""

from typing import Any, Protocol

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.sequence import IntermediateTensors


class MtpDraftModel(Protocol):
    """What the loop calls on the MTP draft. The draft is an nn.Module, but
    nn.Module types its attributes as Tensor | Module, so name the calls."""

    # The predictor (DeepSeekMultiTokenPredictor), whose set_skip_topk the
    # program calls under IndexShare from step 0.
    model: Any

    def forward(self, *args: Any, **kwargs: Any) -> Any: ...

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor: ...


# `shared_topk_indices` is [p, index_topk]: one saved top-k row per request of
# the loop bucket p, so its dim 0 is the same token dimension the draft marks
# dynamic on every other argument. Left static, the first trace's p would be
# baked into the store, and with the guards dropped every other bucket would
# be handed a program built for the wrong row count.
SHARED_TOPK_DYNAMIC_ARG_DIMS = {"shared_topk_indices": 0}

# With `kv_rows` the step-0 inputs hold all T rows of the chunk, a static shape
# per program; the [p] gather indices carry the loop bucket.
KV_ROWS_DYNAMIC_ARG_DIMS = {"gather_indices": 0}


class _MtpFusedLoop(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        mtp: MtpDraftModel,
        num_steps: int,
        topk_indices_buffer: torch.Tensor | None = None,
        first_step: int = 1,
        index_share: bool = False,
        step0_from_fusion: bool = False,
        kv_rows: Any = None,
    ) -> None:
        super().__init__()
        # Own compile-cache folder, as in MtpLoopStepModel.
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        # The draft step the program starts at: 1 (steps 1..num_steps) or 0
        # (steps 0..num_steps - 1, step 0 on one row per request).
        self.first_step = first_step
        # first_step 0 under IndexShare: the program sets the draft's skip_topk
        # before each step it traces (off at step 0, on after it).
        self.index_share = index_share
        # first_step 0: `hidden_states` is step 0's layer input, which the
        # KV-only pass fused (mtp_kv_only.mtp_layer_fusion), so step 0 starts
        # at the decoder layer and skips the embedding and eh_proj.
        self.step0_from_fusion = step0_from_fusion or kv_rows is not None
        # The KV-only pass's writer, run in this program on every row before
        # step 0 (see the module docstring). A plain attribute: the KV-only
        # model owns it.
        self.kv_rows = kv_rows
        # TPU_SAMPLER_VOCAB_PARALLEL: set (before the first call traces) when
        # the draft's compute_logits returns this rank's logit shard; the
        # step's token is then `vocab_parallel_argmax` of it, as in
        # Eagle3Proposer._draft_propose_token. None: plain argmax.
        self.vocab_parallel_argmax = None
        # IndexShare only: the draft's top-k table -- the very tensor its MLA
        # layer reads while skip_topk is set. A plain attribute, not a
        # registered buffer: the draft owns it, and this module must not
        # save, move or cast it.
        self.topk_indices_buffer = topk_indices_buffer

    def _install_shared_topk(self, step: int, rows: torch.Tensor) -> None:
        """Put the chunk's step-0 top-k rows at the front of the table before
        loop step `step` reads it: the in-graph twin of
        `Eagle3Proposer._mtp_restore_topk`."""
        assert self.topk_indices_buffer is not None
        self.topk_indices_buffer[: rows.shape[0]] = rows

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_lens: torch.Tensor,
        shared_topk_indices: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        gather_indices: torch.Tensor | None = None,
        rows_seq_lens: torch.Tensor | None = None,
        rows_query_start_loc: torch.Tensor | None = None,
        rows_idx_seq_lens: torch.Tensor | None = None,
        rows_idx_query_start_loc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """`positions` and `seq_lens` are those of step `first_step`.
        `shared_topk_indices` is the chunk's compacted step-0 top-k rows,
        [p, index_topk]; it is required exactly when the program was built
        with a top-k buffer. Returns one [p] int32 draft token per step.

        With `kv_rows`, `input_ids`, `positions` and `hidden_states` are the
        chunk's T step-0 rows, `gather_indices` [p] picks the drafting row of
        each request, and the four `rows_*` tensors are the step-0 seq_lens
        and query_start_loc of the MLA layer and of the indexer cache, which
        the KV write uses; `seq_lens` stays step 0's one-query-per-request
        seq_lens."""
        if (shared_topk_indices is None) != (self.topk_indices_buffer is None):
            raise ValueError(
                "shared_topk_indices must be passed exactly when the fused MTP "
                "loop was built with a topk_indices_buffer (IndexShare)."
            )
        if self.kv_rows is not None:
            assert gather_indices is not None
            assert rows_seq_lens is not None and rows_query_start_loc is not None
            assert rows_idx_seq_lens is not None
            assert rows_idx_query_start_loc is not None
            from vllm_torchtpu.spec_decode.mtp_kv_only import mtp_layer_fusion

            layer, fused = mtp_layer_fusion(
                self.mtp, input_ids, positions, hidden_states
            )
            self.kv_rows(
                positions,
                layer.mtp_block.input_layernorm(fused),
                (
                    rows_seq_lens,
                    rows_query_start_loc,
                    rows_idx_seq_lens,
                    rows_idx_query_start_loc,
                ),
            )
            positions = torch.index_select(
                positions, positions.ndim - 1, gather_indices
            )
            hidden_states = torch.index_select(fused, 0, gather_indices)
        tokens = []
        for i in range(self.num_steps):
            step = self.first_step + i
            if i > 0:
                positions = positions + 1
                seq_lens.add_(1)
            if shared_topk_indices is not None:
                self._install_shared_topk(step, shared_topk_indices)
            if self.first_step == 0 and self.index_share:
                # Read while tracing: step 0 runs the indexer and writes the
                # table's front rows, the later steps read them.
                self.mtp.model.set_skip_topk(step > 0)
            if step == 0 and self.step0_from_fusion:
                from vllm_torchtpu.spec_decode.mtp_kv_only import (
                    mtp_layer_from_fusion,
                )

                out = mtp_layer_from_fusion(self.mtp, positions, hidden_states)
            else:
                out = type(self.mtp).forward(
                    self.mtp,
                    input_ids,
                    positions,
                    hidden_states,
                    intermediate_tensors,
                    inputs_embeds,
                    spec_step_idx=step,
                )
            # Same normalisation as EagleProposer._unwrap_model_out.
            if isinstance(out, (list, tuple)) and len(out) == 1:
                out = out[0]
            if isinstance(out, (list, tuple)):
                last_hidden, hidden_states = out
            else:
                last_hidden = hidden_states = out
            logits = self.mtp.compute_logits(last_hidden)
            if self.vocab_parallel_argmax is not None:
                from vllm_torchtpu.spec_decode.utils import vocab_parallel_argmax

                input_ids = vocab_parallel_argmax(
                    logits, self.vocab_parallel_argmax
                ).clone()
            else:
                input_ids = logits.argmax(dim=-1).to(torch.int32).clone()
            tokens.append(input_ids)
        return tuple(tokens)


def build_mtp_fused_loop(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    dynamic_arg_dims: dict,
    topk_indices_buffer: torch.Tensor | None = None,
    first_step: int = 1,
    index_share: bool = False,
    step0_from_fusion: bool = False,
    kv_rows: Any = None,
) -> nn.Module:
    """Compile `_MtpFusedLoop` with the draft's own dynamic dims (Qwen3.5's
    MTP marks positions -1, DeepSeek's 0), so both programs specialise the
    token dimension the same way. With `topk_indices_buffer` (IndexShare) the
    program also takes the chunk's top-k rows, dynamic on the same dim. With
    `first_step` 0 it starts at draft step 0 (`index_share`: the draft's
    attention toggles skip_topk per step; `step0_from_fusion`: step 0 takes
    the KV-only pass's fused rows as its layer input; `kv_rows`: the program
    runs the KV-only pass too, and only `gather_indices` is dynamic)."""
    dims = dict(dynamic_arg_dims)
    if kv_rows is not None:
        # T stays static; the loop bucket p comes from the gather indices.
        dims = dict(KV_ROWS_DYNAMIC_ARG_DIMS)
    if topk_indices_buffer is not None:
        dims.update(SHARED_TOPK_DYNAMIC_ARG_DIMS)
    cls = support_torch_compile(dynamic_arg_dims=dims)(
        type("MtpFusedLoop", (_MtpFusedLoop,), {})
    )
    return cls(
        vllm_config=vllm_config,
        prefix=prefix,
        mtp=mtp,
        num_steps=num_steps,
        topk_indices_buffer=topk_indices_buffer,
        first_step=first_step,
        index_share=index_share,
        step0_from_fusion=step0_from_fusion,
        kv_rows=kv_rows,
    )
