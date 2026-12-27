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
"""The DSpark greedy Markov chain as one torch op (TPU_DSPARK_MARKOV_KERNEL).

`arm` runs once when the draft loads, collectively over the TP group: it builds
the op over the EP mesh (the mesh of every other Pallas kernel in the step,
which must span the TP group), keeps the Markov rows the kernel reads, and
runs the kernel once on integer-valued inputs whose answer every rank can
compute exactly. A rank that disagrees fails the self-test and nothing arms.
`FusedMarkov.draft` then replaces the K-step loop of
`markov_argmax_shard` calls in the compiled draft step. With
TPU_DSPARK_MARKOV_KERNEL_FAST, `arm_fast` (once the KV cache is allocated, so
its self-test leaves the KV pool's size alone) swaps in the fast kernel only if
its drafts equal the lanes kernel's, bit for bit, on every rank.
"""

import dataclasses

import jax
import numpy as np
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas
from vllm.distributed import parallel_state

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh, ep_mesh_index, get_ep_group
from vllm_torchtpu.kernels import lm_head_stream
from vllm_torchtpu.kernels.collectives import markov_argmax as kernel
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Hold markov_w1 in f32 for the kernel (a copy) instead of reading the bf16
# weight in place.
W1_F32 = False
_SELFTEST_ROWS = 2
# Rows the fast kernel is checked at: the most of each exchange (keys, pairs).
# Each row count compiles its own kernel; the others are checked by tests,
# not at load.
_FAST_SELFTEST_ROWS = (kernel.KEY_EXCHANGE_MAX_ROWS, kernel.MAX_ROWS)


@dataclasses.dataclass(frozen=True)
class FusedMarkov:
    op: object
    rank: torch.Tensor  # [1, 1] int32 mesh index
    start: torch.Tensor  # [1, 1] int32 first global id of this rank's shard
    w1: torch.Tensor  # [vocab, r]
    w2t: torch.Tensor  # [r, padded_vocab(vs)] bf16
    vs: int
    k: int
    # The LM head fused in front of the chain (lanes only), or None, and the
    # VMEM budget its weight tiles are sized against.
    head_op: object = None
    head_vmem_budget: int = 0
    # The EP mesh the ops run over (`arm_fast` builds its ops on it).
    mesh: object = None

    def head_block(self, hidden: torch.Tensor) -> int | None:
        """The fused LM head's weight tile for ``hidden [rows * k, h]``
        (`_make_head_op`), or None when none fits VMEM."""
        m, h = hidden.shape
        out_rows = kernel.padded_rows(m // self.k) * self.k
        return lm_head_stream.block_v(m, h, self.head_vmem_budget, out_rows)

    def draft_from_hidden(
        self, hidden: torch.Tensor, head_weight: torch.Tensor, prev0: torch.Tensor
    ) -> torch.Tensor:
        """`draft` of the logits ``hidden [rows * k, hidden] @ head_weight.T``
        (request-major rows, this rank's ``[vs, hidden]`` LM head shard),
        computed by the streaming LM head straight into the kernel's layout."""
        assert self.head_op is not None
        ids = self.head_op(
            hidden.contiguous(),
            head_weight,
            prev0.to(torch.int32),
            self.w1,
            self.w2t,
            self.rank,
            self.start,
        )
        return ids.to(torch.int64)

    def draft(self, logits: torch.Tensor, prev0: torch.Tensor) -> torch.Tensor:
        """``[rows, k]`` int64 greedy drafts from this rank's ``[rows, k, vs]``
        vocab shard of the draft logits and each row's anchor id ``prev0``."""
        ids = self.op(
            logits.contiguous(),
            prev0.to(torch.int32),
            self.w1,
            self.w2t,
            self.rank,
            self.start,
        )
        return ids.to(torch.int64)


def _make_op(mesh, vs: int, lanes: bool = False, fast: bool = False):
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    specs = (P(axis),) * 6

    def body(logits, prev0, w1, w2t, rank, start):
        return kernel.markov_argmax(
            logits, prev0, w1, w2t, rank, start, n, vs, lanes=lanes, fast=fast
        )

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(
        logits: jax.Array,
        prev0: jax.Array,
        w1: jax.Array,
        w2t: jax.Array,
        rank: jax.Array,
        start: jax.Array,
    ) -> jax.Array:
        args = (logits, prev0, w1, w2t, rank, start)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::dspark_markov_argmax"
        + ("_fast" if fast else "_lanes" if lanes else ""),
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(
        lambda logits, prev0, w1, w2t, rank, start: logits.new_empty(
            logits.shape[:2], dtype=torch.int32
        )
    )
    return op


def _make_head_op(mesh, vs: int, k: int, vmem_budget: int, fast: bool = False):
    """`_make_op` (lanes, or fast) with the draft LM head in front of the chain:
    `lm_head_stream.lm_head_logits_slots` writes the slot-major, -inf padded
    logits the kernel reads, in place of the request-major logits and their
    transpose and pads."""
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    specs = (P(axis),) * 7

    def body(hidden, head_w, prev0, w1, w2t, rank, start):
        rows = prev0.shape[0]
        rp = kernel.padded_rows(rows)
        bv = lm_head_stream.block_v(*hidden.shape, vmem_budget, k * rp)
        assert bv is not None, "callers check FusedMarkov.head_block"
        logits = lm_head_stream.lm_head_logits_slots(
            hidden, head_w, k, rp, w2t.shape[1], bv
        )
        return kernel.markov_argmax_slots(
            logits, prev0, w1, w2t, rank, start, n, vs, lanes=not fast, fast=fast
        )

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(
        hidden: jax.Array,
        head_w: jax.Array,
        prev0: jax.Array,
        w1: jax.Array,
        w2t: jax.Array,
        rank: jax.Array,
        start: jax.Array,
    ) -> jax.Array:
        args = (hidden, head_w, prev0, w1, w2t, rank, start)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::dspark_markov_argmax_head" + ("_fast" if fast else ""),
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(
        lambda hidden, head_w, prev0, w1, w2t, rank, start: prev0.new_empty(
            (prev0.shape[0], k), dtype=torch.int32
        )
    )
    return op


def _bf16(x: np.ndarray) -> np.ndarray:
    return torch.from_numpy(x).to(torch.bfloat16).float().numpy()


def selftest_inputs(
    n: int, vs: int, vocab: int, rank_dim: int, k: int, rows: int = _SELFTEST_ROWS
):
    """Integer-valued inputs (every sum exact in f32) and their drafts.

    Returns (logits [n, rows, k, vs] int8, w1 [vocab, r], w2 [n * vs, r], prev0
    [rows], expected [rows, k]); the expectation rounds bias and score to bf16
    as the kernel does, and breaks ties to the lowest id. w1 and w2 do not
    depend on ``rows``."""
    v = np.arange(vocab, dtype=np.int32)[:, None]
    c = np.arange(rank_dim, dtype=np.int32)[None, :]
    w1 = (((v * 7 + c * 3) % 5) - 2).astype(np.float32) / 4
    g = np.arange(n * vs, dtype=np.int32)[:, None]
    w2 = (((g * 11 + c * 5) % 5) - 2).astype(np.float32) / 8
    rng = np.random.default_rng(1234)
    # int8: every rank's logits, ~90 MB at 64 rows and the served shard.
    logits = rng.integers(-3, 4, size=(n, rows, k, vs), dtype=np.int8)
    prev0 = rng.integers(0, vocab, size=(rows,)).astype(np.int64)
    prev = prev0.copy()
    expected = []
    for i in range(k):
        bias = _bf16(w1[prev] @ w2.T)  # [rows, n * vs]
        lg_i = logits[:, :, i, :].transpose(1, 0, 2).reshape(rows, -1)
        scores = _bf16(lg_i.astype(np.float32) + bias)
        prev = scores.argmax(-1)  # first max = lowest id
        expected.append(prev)
    return logits, w1, w2, prev0, np.stack(expected, 1)


def _head_drafts(test: FusedMarkov, logits: np.ndarray, prev0) -> np.ndarray:
    """`test.draft_from_hidden` for this rank's self-test ``logits [rows, k,
    vs]``: one-hot hidden rows against a head whose columns are those logits
    make the same logits, exactly."""
    rows, k, vs = logits.shape
    m = rows * k
    hidden = -(-m // 128) * 128
    x = np.zeros((m, hidden), np.float32)
    x[np.arange(m), np.arange(m)] = 1.0
    head = np.zeros((vs, hidden), np.float32)
    head[:, :m] = logits.reshape(m, vs).T  # request-major rows, as served
    device = test.w2t.device
    got = test.draft_from_hidden(
        torch.from_numpy(x).to(torch.bfloat16).to(device),
        torch.from_numpy(head).to(torch.bfloat16).to(device),
        torch.from_numpy(prev0).to(device),
    )
    return got.cpu().numpy()


def _fast_selftest(
    served: FusedMarkov, fast: FusedMarkov, tp_rank: int, n: int, k: int
) -> bool:
    """Whether the fast ops draft what the served ops draft, bit for bit, and
    the exact answer, on this rank's self-test inputs at `_FAST_SELFTEST_ROWS`
    (``served`` and ``fast`` hold the self-test weights). Runs every op
    whatever it finds: the ops are collective."""
    vocab, rank_dim = served.w1.shape
    device = served.w2t.device
    ok = True
    for rows in _FAST_SELFTEST_ROWS:
        lg, _, _, p0, expected = selftest_inputs(n, served.vs, vocab, rank_dim, k, rows)
        logits = torch.from_numpy(lg[tp_rank]).to(torch.bfloat16).to(device)
        prev0 = torch.from_numpy(p0).to(device)
        pairs = [
            (
                served.draft(logits, prev0).cpu().numpy(),
                fast.draft(logits, prev0).cpu().numpy(),
            )
        ]
        if fast.head_op is not None:
            pairs.append(
                (
                    _head_drafts(served, lg[tp_rank], p0),
                    _head_drafts(fast, lg[tp_rank], p0),
                )
            )
        for want, got in pairs:
            ok &= np.array_equal(want, expected) and np.array_equal(got, want)
    return bool(ok)


def _gather(obj) -> list:
    tp = parallel_state.get_tp_group()
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, obj, group=tp.cpu_group)
    return seen


def _refusal() -> str | None:
    tp = parallel_state.get_tp_group()
    ep = get_ep_group()
    if tp.world_size == 1:
        return "TP is 1"
    if ep is None:
        return "no EP group"
    if tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
        return "the TP and EP groups differ"
    if len(tp.ranks) != torch.distributed.get_world_size():
        return "the TP group is not the whole world"
    return None


def _shape_refusal(vocab: int) -> str | None:
    if vocab % 16:
        return f"the vocab ({vocab}) is not a multiple of the 16-row tile"
    return None


def arm(
    w1: torch.Tensor,
    w2_shard: torch.Tensor,
    vs: int,
    vocab_start: int,
    k: int,
) -> FusedMarkov | None:
    """Build and self-test the op; None when it cannot serve this deployment.
    Collective over the TP group.

    w1 [vocab, r] is markov_w1 (replicated), w2_shard [>= vs, r] this rank's
    rows of markov_w2 from ``vocab_start`` on, vs the shard width."""
    tp = parallel_state.get_tp_group()
    refusal = _refusal() or _shape_refusal(w1.shape[0])
    mesh = None if refusal else build_ep_mesh()  # collective
    mesh_index = -1 if mesh is None else ep_mesh_index()
    seen = _gather(dict(refusal=refusal, mesh_index=mesh_index))
    if any(s["refusal"] for s in seen):
        logger.warning(
            "TPU_DSPARK_MARKOV_KERNEL=1 not armed: %s", [s["refusal"] for s in seen]
        )
        return None
    if sorted(s["mesh_index"] for s in seen) != list(range(tp.world_size)):
        raise RuntimeError(f"dspark markov kernel: mesh indices {seen}")
    n = int(mesh.size)
    device = w2_shard.device
    vocab, rank_dim = w1.shape
    vp = kernel.padded_vocab(vs)
    # Lane-accumulated scoring (same ids); pad columns stay -inf because the
    # w2t pad columns below are zeros.
    lanes = bool(envs.TPU_DSPARK_MARKOV_KERNEL_LANES)
    op = _make_op(mesh, vs, lanes)
    rank_t = torch.tensor([[mesh_index]], dtype=torch.int32, device=device)
    tp_rank = tp.rank_in_group

    # Self-test on this deployment's shapes: catches a wrong mesh index,
    # vocab start or exchange before serving. The answer needs no peer.
    lg, tw1, tw2, p0, expected = selftest_inputs(n, vs, vocab, rank_dim, k)
    w1_dtype = torch.float32 if W1_F32 else torch.bfloat16
    t_start = torch.tensor([[tp_rank * vs]], dtype=torch.int32, device=device)
    t_w2 = torch.zeros((rank_dim, vp), dtype=torch.bfloat16)
    t_w2[:, :vs] = torch.from_numpy(tw2[tp_rank * vs : (tp_rank + 1) * vs]).T
    test = FusedMarkov(
        op,
        rank_t,
        t_start,
        torch.from_numpy(tw1).to(torch.bfloat16).to(w1_dtype).to(device),
        t_w2.to(device),
        vs,
        k,
    )
    got = test.draft(
        torch.from_numpy(lg[tp_rank]).to(torch.bfloat16).to(device),
        torch.from_numpy(p0).to(device),
    ).cpu().numpy()
    ok = bool(np.array_equal(got, expected))
    # The fused LM head writes -inf pad columns, the lanes kernel's layout.
    budget = lm_head_stream.vmem_budget()
    stream = lanes and envs.TPU_LM_HEAD_STREAM
    head_op = _make_head_op(mesh, vs, k, budget) if stream else None
    test = dataclasses.replace(test, head_op=head_op, head_vmem_budget=budget)
    head_ok = head_op is not None and np.array_equal(
        _head_drafts(test, lg[tp_rank], p0), expected
    )
    results = _gather((ok, head_ok))
    if not all(r[0] for r in results):
        logger.warning(
            "TPU_DSPARK_MARKOV_KERNEL=1 not armed: self-test failed on ranks %s",
            [i for i, r in enumerate(results) if not r[0]],
        )
        return None
    if head_op is not None and not all(r[1] for r in results):
        logger.warning(
            "TPU_DSPARK_MARKOV_KERNEL=1: the draft LM head stays outside the "
            "Markov op: its self-test failed on ranks %s",
            [i for i, r in enumerate(results) if not r[1]],
        )
        head_op = None
    del test

    w2t = torch.zeros((rank_dim, vp), dtype=torch.bfloat16, device=device)
    w2t[:, : min(vs, w2_shard.shape[0])] = w2_shard[:vs].to(torch.bfloat16).T
    fused = FusedMarkov(
        op,
        rank_t,
        torch.tensor([[vocab_start]], dtype=torch.int32, device=device),
        w1.detach().to(w1_dtype).contiguous(),
        w2t,
        vs,
        k,
        head_op,
        budget,
        mesh,
    )
    logger.info(
        "TPU_DSPARK_MARKOV_KERNEL=1: fused DSpark Markov kernel armed over %d "
        "ranks (mesh index %d, vocab start %d, shard %d -> %d cols, k=%d, "
        "w1 %s, lanes %s); self-test passed",
        n,
        mesh_index,
        vocab_start,
        vs,
        vp,
        k,
        w1_dtype,
        lanes,
    )
    return fused


def arm_fast(fused: FusedMarkov) -> FusedMarkov:
    """TPU_DSPARK_MARKOV_KERNEL_FAST: ``fused`` with the fast kernel's ops if
    their drafts equal the lanes ops' on every rank, else ``fused`` unchanged.
    Call after the KV cache is allocated, so the test's buffers and programs
    are not counted against the KV pool. Collective over the TP group."""
    if not envs.TPU_DSPARK_MARKOV_KERNEL_LANES:
        logger.warning(
            "TPU_DSPARK_MARKOV_KERNEL_FAST=1 ignored: it needs "
            "TPU_DSPARK_MARKOV_KERNEL_LANES=1"
        )
        return fused
    mesh, vs, k = fused.mesh, fused.vs, fused.k
    n = int(mesh.size)
    tp_rank = parallel_state.get_tp_group().rank_in_group
    device = fused.w2t.device
    vocab, rank_dim = fused.w1.shape
    _, tw1, tw2, _, _ = selftest_inputs(n, vs, vocab, rank_dim, k)
    t_w2 = torch.zeros((rank_dim, fused.w2t.shape[1]), dtype=torch.bfloat16)
    t_w2[:, :vs] = torch.from_numpy(tw2[tp_rank * vs : (tp_rank + 1) * vs]).T
    # Against the ops that serve otherwise; every rank runs both.
    test = dataclasses.replace(
        fused,
        start=torch.tensor([[tp_rank * vs]], dtype=torch.int32, device=device),
        w1=torch.from_numpy(tw1).to(fused.w1.dtype).to(device),
        w2t=t_w2.to(device),
    )
    fast_test = dataclasses.replace(
        test,
        op=_make_op(mesh, vs, fast=True),
        head_op=fused.head_op
        and _make_head_op(mesh, vs, k, fused.head_vmem_budget, fast=True),
    )
    results = _gather(_fast_selftest(test, fast_test, tp_rank, n, k))
    if not all(results):
        logger.warning(
            "TPU_DSPARK_MARKOV_KERNEL_FAST=1 not armed: its drafts differ "
            "from the lanes kernel's on ranks %s",
            [i for i, r in enumerate(results) if not r],
        )
        return fused
    logger.info(
        "TPU_DSPARK_MARKOV_KERNEL_FAST=1: fast DSpark Markov kernel armed "
        "(head fused: %s); self-test passed",
        fast_test.head_op is not None,
    )
    return dataclasses.replace(fused, op=fast_test.op, head_op=fast_test.head_op)
