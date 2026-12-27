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
"""TPU_VOCAB_EMBED_REPLICATED: every TP rank looks token rows up in a whole
copy of the vocab embedding, with no all-reduce.

A vocab-parallel lookup gathers the rows of this rank's vocab shard, zeroes
the others and all-reduces the [tokens, hidden] result. At decode that
all-reduce is a latency-bound collective on the step's critical path (the
target's input embedding and the draft's), and in an int8 payload mode it
also rounds the rows. With the whole table on every rank the lookup is one
local gather of exact rows, for vocab x hidden x 2 bytes more HBM a rank
(2.46 GB for a 200064 x 6144 bf16 table).

`arm` (once after load, before the KV cache is allocated) all-gathers each
unquantized `VocabParallelEmbedding` shard (LM heads excluded) into a
`tpu_replicated_weight` buffer that the TPU forward of the module reads
(`vllm_torchtpu._patch_vllm_vocab_parallel_embedding`). The copy is taken
once: a later rewrite of the shard (weight reload) does not reach it. Ids
outside the vocab look up a zero row, as in the vocab-parallel lookup.
"""

import torch
from vllm.distributed import get_tp_group
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

BUFFER = "tpu_replicated_weight"
# HBM a rank must keep free past the tables and the KV cache it will
# allocate: room for the compiled programs' temporaries, which no API reports
# at load time. A margin, not a measurement: an OOM past it fails loudly.
HEADROOM_BYTES = 6 << 30


def lookup(full: torch.Tensor, input_: torch.Tensor) -> torch.Tensor:
    """Rows of the whole table `full` for token ids `input_`. Ids outside the
    table (padding sentinels) give a zero row, as in the masked vocab-parallel
    lookup."""
    vocab = full.shape[0]
    outside = (input_ < 0) | (input_ >= vocab)
    ids = input_.clamp(0, vocab - 1)
    rank = pallas_all_reduce.armed_rank(get_tp_group().ranks)
    if rank is not None:
        # The vocab-parallel lookup's all-reduce is the armed rank's first
        # reader in every warmup trace. Without it the first reader moves with
        # the token count (graph inputs follow first use), and shape_variants
        # refuses to hand buckets between traces whose inputs differ. Read it
        # here instead; `* 0` folds away in the compiled program.
        ids = ids + rank.view(()) * 0
    rows = torch.nn.functional.embedding(ids, full)
    return rows.masked_fill_(outside.unsqueeze(-1), 0)


def _embeddings(models) -> list[VocabParallelEmbedding]:
    """Each input embedding module of `models` once (a draft may share the
    target's module)."""
    seen, out = set(), []
    for model in models:
        for m in model.modules():
            if (
                isinstance(m, VocabParallelEmbedding)
                and not isinstance(m, ParallelLMHead)
                and id(m) not in seen
            ):
                seen.add(id(m))
                out.append(m)
    return out


def _refusal(m: VocabParallelEmbedding, tp_size: int) -> str | None:
    s = m.shard_indices
    if tp_size < 2:
        return "TP size 1"
    if m.tp_size != tp_size:
        return f"sharded {m.tp_size} ways, not over the {tp_size}-rank TP group"
    if type(m.quant_method) is not UnquantizedEmbeddingMethod:
        return f"quant method {type(m.quant_method).__name__}"
    if s.num_added_elements:
        return f"{s.num_added_elements} added vocab rows"
    if m.weight.dim() != 2 or m.weight.shape[0] != s.num_elements_padded:
        return f"weight shape {tuple(m.weight.shape)}"
    return None


def _gather(m: VocabParallelEmbedding, tp) -> torch.Tensor:
    """The [org_vocab, hidden] table on every rank, from the shards' org rows
    (gathered on the host over the TP group's CPU group)."""
    s = m.shard_indices
    rows = s.org_vocab_end_index - s.org_vocab_start_index
    part = m.weight.data.narrow(0, 0, s.num_org_elements_padded).cpu()
    parts = [torch.empty_like(part) for _ in range(tp.world_size)]
    torch.distributed.all_gather(parts, part, group=tp.cpu_group)
    # Shard r holds vocab rows [r * per, r * per + rows_r): its org rows come
    # first, then its padding.
    per = s.num_org_elements_padded
    sizes = [min(per, m.org_vocab_size - r * per) for r in range(tp.world_size)]
    assert sizes[tp.rank_in_group] == rows, (sizes, rows)
    full = torch.cat([p.narrow(0, 0, n) for p, n in zip(parts, sizes) if n > 0])
    return full.to(m.weight.device)


def _own_rows_match(m: VocabParallelEmbedding, full: torch.Tensor) -> bool:
    s = m.shard_indices
    rows = s.org_vocab_end_index - s.org_vocab_start_index
    mine = full.narrow(0, s.org_vocab_start_index, rows)
    return bool(torch.equal(mine.cpu(), m.weight.data.narrow(0, 0, rows).cpu()))


def arm(models, kv_bytes: int) -> int:
    """Replicate every input embedding of `models` (all or none); returns how
    many. ``kv_bytes``: the KV cache the server will allocate after this
    (--kv-cache-memory-bytes), 0 when it is sized from what is left.
    Collective over the TP group."""
    tp = get_tp_group()
    mods = _embeddings(models)
    refusal = None
    for m in mods:
        refusal = _refusal(m, tp.world_size)
        if refusal:
            break
    need = sum(
        m.org_vocab_size * m.embedding_dim * m.weight.element_size() for m in mods
    )
    if not refusal and mods:
        free, _limit = torch.accelerator.get_memory_info(mods[0].weight.device)
        if free < need + kv_bytes + HEADROOM_BYTES:
            refusal = (
                f"{free / 2**30:.1f} GiB HBM free < {need / 2**30:.2f} GiB of"
                f" tables + {kv_bytes / 2**30:.1f} GiB KV cache + headroom"
            )
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, refusal, group=tp.cpu_group)
    if not mods or any(seen):
        if mods:
            logger.warning("TPU_VOCAB_EMBED_REPLICATED not armed: %s", seen)
        return 0
    fulls = [_gather(m, tp) for m in mods]
    ok = all(_own_rows_match(m, f) for m, f in zip(mods, fulls))
    oks = [None] * tp.world_size
    torch.distributed.all_gather_object(oks, ok, group=tp.cpu_group)
    if not all(oks):
        logger.warning("TPU_VOCAB_EMBED_REPLICATED: gathered tables differ %s", oks)
        return 0
    for m, full in zip(mods, fulls):
        m.register_buffer(BUFFER, full, persistent=False)
    logger.info(
        "TPU_VOCAB_EMBED_REPLICATED=1: %d input embedding(s) looked up in a"
        " whole %s table on every rank, no all-reduce (+%.2f GiB HBM a rank)",
        len(mods),
        tuple(fulls[0].shape),
        need / 2**30,
    )
    return len(mods)
