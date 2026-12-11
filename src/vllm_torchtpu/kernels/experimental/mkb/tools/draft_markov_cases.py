# SPDX-License-Identifier: Apache-2.0
"""MKB drafter (S6b) Markov-chain cases for the MKB harness (aot_sweep.py / mb.py plug-ins, "pkg.mod:attr").

- draft_markov_served: the served DSpark greedy chain (markov_argmax, TPU_DSPARK_MARKOV_KERNEL=1 with
  TPU_DSPARK_MARKOV_KERNEL_LANES=1: one pallas_call, K = 7 drafts per request, pair exchange over the 8 TP ranks).
- draft_markov_stage: the same chain as one MKB parent (draft_stage_markov.markov_standalone, REGULAR barrier
  semaphore, no collective id).
Both compare the drafts [rows, K] int32. Rows = T // 8 (8 verify rows per request), the drafter's request bucket.
Shapes: the served MiniMax-M3.1 shard (vocab 200064 over 8 ranks = 25008 columns, padded to 25088; Markov rank
256, so w2p is the 12.85 MB of markov_argmax's comment). Greedy: no RNG operand.
"""

import jax.numpy as jnp
from jax import lax
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import markov_argmax as mk
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as cs
from vllm_torchtpu.kernels.experimental.mkb.tools.cases import BF16, Case, Operand

K = 7
VS = 25008
RANK_DIM = 256
LANES = True


def _interpret(cfg):
    """The remote-DMA interpreter on CPU (the chain exchanges pairs with every rank); None = compiled."""
    return pltpu.InterpretParams() if cfg.interpret else None


def _rows(t):
    return max(1, t // 8)


def _operands(t, cfg):
    rows, vocab = _rows(t), cfg.n * VS
    return [
        Operand("logits", (rows, K, VS), BF16, True, cs.normal(2.0)),
        Operand("prev0", (rows,), jnp.int32, False, cs.randint(0, vocab)),
        Operand("markov_w1", (vocab, RANK_DIM), BF16, False, cs.normal(0.05), weight=True),
        Operand("markov_w2p", (mk.padded_vocab(VS), RANK_DIM), BF16, True, cs.normal(0.05), weight=True),
    ]


def _rank_start():
    rank = lax.axis_index("x").astype(jnp.int32).reshape(1)
    return rank, rank * VS


def _args(o):
    rank, start = _rank_start()
    return o["logits"], o["prev0"], o["markov_w1"], o["markov_w2p"], rank, start


def draft_markov_served(t, cfg):
    def fn(o):
        return {"drafts": mk.markov_argmax(*_args(o), cfg.n, VS, interpret=_interpret(cfg), lanes=LANES)}
    return Case("draft_markov_served", t, cfg, _operands(t, cfg), fn, ("drafts",), {}, compare=("drafts",),
                family="draft_markov")


def draft_markov_stage(t, cfg):
    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import draft_stage_markov as dm
        parts = dm.markov_parts(*_args(o), n=cfg.n, vs=VS, lanes=LANES)
        return {"drafts": dm.markov_standalone(parts, interpret=_interpret(cfg) or False)}
    return Case("draft_markov_stage", t, cfg, _operands(t, cfg), fn, ("drafts",), {}, compare=("drafts",),
                family="draft_markov")
