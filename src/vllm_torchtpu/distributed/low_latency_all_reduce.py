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
"""A Pallas all-reduce for the decode-sized TP all-reduces of a model.

XLA's TPU all-reduce runs a ring: 2 (n - 1) dependent steps, which at decode
payloads (tens of KiB) are all latency. The butterfly all-reduce of
`kernels/collectives/butterfly_all_reduce.py` takes log2(n) exchanges.
`LowLatencyAllReduce` runs a model's compiled bf16 [tokens, hidden] TP
all-reduces on it from the smallest compiled bucket the kernel fits up to
`MAX_KERNEL_STEP_BYTES` / log2(n) bytes per rank (at least
`butterfly.PAIR_MAX_BYTES` where the pair form fits, and
`butterfly.SCATTER_MAX_BYTES` where the pair scatter-gather form does), and leaves
the others to vLLM's all-reduce.
The choice is a guard on the token count, which the backbone warmup traces
each side of (compilation/shape_variants.py); the kernel reads its rank from
the mesh, so the traces have the same inputs. When the runner keeps a
token-padding mask (`TPU_LOW_LATENCY_ALL_REDUCE_LIVE_ROWS`, on by default, or
TPU_MOE_SKIP_PADDED_TOKENS) the op also takes it and moves only the rows up to
the step's live ones (the kernel's live-row buckets): padded rows past the
bucket come out 0. A decode step of 4 requests in the 16-row bucket then moves
a quarter of the bytes. The traces must also read the mask in the same order,
so this op then takes every bucket, with no guard, and runs XLA's all-reduce
inside it for the buckets the kernel does not serve: with the mask, the
prefill all-reduces of the backbone also run in this op (psum) instead of
vLLM's all-reduce. A model opts in through `SupportsModelAllReduce`;
`TPU_LOW_LATENCY_ALL_REDUCE=0` keeps XLA's all-reduce for every call.

Every rank holds the same bf16 result, but not the ring's: outputs are not
bit-identical to XLA's all-reduce.
"""

import faulthandler
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas
from vllm.config import VllmConfig
from vllm.distributed import parallel_state

import vllm_torchtpu.envs as envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh, ep_mesh_index, get_ep_group
from vllm_torchtpu.kernels.collectives import butterfly_all_reduce as butterfly
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::low_latency_all_reduce"
# A wrong rank or mesh hangs the self-test's all-reduce: dump every stack and
# exit instead.
SELFTEST_TIMEOUT_S = 300

# The butterfly moves the whole payload once per step (log2(n) steps), so its
# cutoff shrinks with the rank count: steps x payload <= this. Measured on tpu7x
# (chained bf16 [m, h] calls; XLA's ring vs the kernel): 4 ranks over 2 chips
# cross near 390 KiB (XLA 10.4 us + 8.4 ns/KiB, kernel 4.1 us + 24.5 ns/KiB);
# 8 ranks over 4 chips between 128 KiB (kernel ahead) and 256 KiB (XLA ahead);
# 2 ranks still favour the kernel 1.8x at 512 KiB. Where the kernel's pair
# form fits (4 and 8 ranks) it cuts the cross-chip bytes per peer and serves
# up to `butterfly.PAIR_MAX_BYTES`; where the pair scatter-gather form fits (8
# ranks), up to `butterfly.SCATTER_MAX_BYTES`.
MAX_KERNEL_STEP_BYTES = 512 * 1024

# One jax_op per (mesh, takes the padding mask, kernel token counts): torch_tpu
# registers each name once.
_OPS: dict[Any, Any] = {}


def _unsupported_reason() -> str | None:
    """Why the kernel cannot serve this deployment, or None. Read from the
    config alone, so every rank decides alike before any collective."""
    if not envs.TPU_LOW_LATENCY_ALL_REDUCE:
        return "TPU_LOW_LATENCY_ALL_REDUCE is off"
    tp = parallel_state.get_tp_group()
    if tp.world_size < 2:
        return "the TP group has one device"
    ep = get_ep_group()
    if ep is None:
        # The kernel addresses its peers on the EP mesh.
        return "expert parallelism is off"
    tp_ranks = tuple(int(r) for r in tp.ranks)
    if tp_ranks != tuple(int(r) for r in ep.ranks):
        return f"the TP ranks {tp_ranks} are not the EP ranks (needs dp 1, pcp 1)"
    if len(tp_ranks) != torch.distributed.get_world_size():
        return "the TP group does not span the whole torch.distributed world"
    return None


def _kernel_rows(vllm_config: VllmConfig, n: int, hidden: int) -> list[int] | str:
    """The compiled token buckets the butterfly all-reduce serves: from the
    smallest it fits to the largest within its cutoff, every bucket between
    them fitting too; or why it serves none."""
    info = pltpu.get_tpu_info()
    cap = MAX_KERNEL_STEP_BYTES // (n.bit_length() - 1)
    if butterfly.pairs_fit(n, hidden, info.num_lanes):
        cap = max(cap, butterfly.PAIR_MAX_BYTES)
    if butterfly.scatter_fits(n, hidden, info.num_lanes):
        cap = max(cap, butterfly.SCATTER_MAX_BYTES)
    sizes = vllm_config.compilation_config.compile_sizes or []
    rows = sorted(int(m) for m in sizes if int(m) * hidden * 2 <= cap)
    fits = [m for m in rows if butterfly.supported(n, m, hidden, info)]
    if not fits:
        return f"no compiled bucket of [tokens, {hidden}] fits {n} ranks in {cap} B"
    served = [m for m in rows if fits[0] <= m <= fits[-1]]
    if served != fits:
        gaps = sorted(set(served) - set(fits))
        return f"[{gaps}, {hidden}] does not fit {n} ranks"
    return served


def _get_op(mesh: Any, masked: bool, rows: tuple[int, ...]) -> Any:
    """The op over `mesh`: op(x) or, `masked`, op(x, padding_mask) with the
    replicated bool padding mask of the step's rows (True: padding). It runs
    the kernel at the token counts in `rows` and XLA's all-reduce at any
    other. torch_tpu exports a program per input shape, so the kernel's
    geometry, and the choice, are static in each."""
    key = (mesh, masked, rows)
    op = _OPS.get(key)
    if op is not None:
        return op
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    lanes = pltpu.get_tpu_info().num_lanes

    def body(x, *mask):
        # Per rank: x is this rank's [m, h] partial.
        m, h = x.shape
        if m not in rows:
            return jax.lax.psum(x, axis)
        if mask:
            live = (m - jnp.sum(mask[0][:m].astype(jnp.int32))).reshape(1)
        else:
            live = jnp.full((1,), m, jnp.int32)
        call = butterfly.all_reduce_call(axis, n, m, h, lanes, live_rows=masked)
        return call(live, x)

    specs = (P(axis), P()) if masked else (P(axis),)
    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array) -> jax.Array:
        return sharded(jax.device_put(x, NamedSharding(mesh, P(axis))))

    def masked_fn(x: jax.Array, mask: jax.Array) -> jax.Array:
        return sharded(
            jax.device_put(x, NamedSharding(mesh, P(axis))),
            jax.device_put(mask, NamedSharding(mesh, P())),
        )

    op = pallas.jax_op(
        OP_NAME + (f"_{len(_OPS)}" if _OPS else ""),
        masked_fn if masked else fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    # vLLM traces with a dynamic token dimension; rows in == rows out.
    op.register_fake(lambda x, *mask: torch.empty_like(x))
    _OPS[key] = op
    return op


def wants_padding_mask() -> bool:
    """Whether the runner should keep a token-padding mask for this op's live
    rows. Read from the config alone, before the model's all-reduce is set up."""
    return envs.TPU_LOW_LATENCY_ALL_REDUCE and envs.TPU_LOW_LATENCY_ALL_REDUCE_LIVE_ROWS


def _reads_padding_mask(model: torch.nn.Module) -> bool:
    """Whether the op takes the token-padding mask at every all-reduce. It
    then lifts it at the same point in every trace, its own first call
    (shape_variants refuses traces whose inputs differ), so the traces stay
    aligned whatever else reads it.

    With TPU_MOE_SKIP_PADDED_TOKENS the MoE layers read it too: every path of
    the FP8 MoE method (the fused decode and EP kernels, moe_tp_decode, the
    GMM path) except the adaptive fused EP kernel, chosen at weight load,
    before this runs, so the op keeps to the FP8 methods there.
    """
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

    if token_padding._padding_state is None:
        return False
    if not envs.TPU_MOE_SKIP_PADDED_TOKENS:
        return wants_padding_mask()
    methods = [m._quant_method for m in model.modules() if isinstance(m, MoERunner)]
    return bool(methods) and all(
        isinstance(qm, VllmFp8MoEMethodTPU)
        and not getattr(qm, "_use_adaptive_fused_moe", False)
        for qm in methods
    )


def _gather(obj) -> list:
    """all_gather_object over the TP group's CPU group."""
    tp = parallel_state.get_tp_group()
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, obj, group=tp.cpu_group)
    return seen


class LowLatencyAllReduce:
    """`tpu_communicator.ModelAllReduce` for the TP group's compiled bf16
    [tokens, hidden] all-reduces: the butterfly all-reduce for the buckets
    `_kernel_rows` admits, XLA's for the others."""

    def __init__(self) -> None:
        self._op: Any = None
        self._rows: tuple[int, ...] = ()
        # The largest compiled bucket under the served ones, if any.
        self._below: int | None = None
        self._hidden = 0
        # Whether the op takes the token-padding mask (its rows go by the
        # live ones).
        self._masked = False

    def setup(
        self, model: torch.nn.Module, vllm_config: VllmConfig, device: torch.device
    ) -> Sequence[int] | None:
        reason = _unsupported_reason()
        if reason is not None:
            logger.info("Low-latency all-reduce is off: %s.", reason)
            return None
        n = parallel_state.get_tp_group().world_size
        hidden = int(vllm_config.model_config.get_hidden_size())
        rows = _kernel_rows(vllm_config, n, hidden)
        if isinstance(rows, str):
            logger.warning_once("Low-latency all-reduce is off: %s.", rows)
            return None
        mesh = build_ep_mesh()  # collective: every rank gets here or none does
        mesh_index = ep_mesh_index()
        assert mesh is not None and mesh_index is not None
        indices = sorted(_gather(mesh_index))
        if indices != list(range(n)):
            # The kernel addresses its partners by mesh index.
            raise RuntimeError(f"low-latency all-reduce: mesh indices {indices}")
        self._masked = _reads_padding_mask(model)
        self._rows = tuple(rows)
        self._op = _get_op(mesh, self._masked, self._rows)
        sizes = vllm_config.compilation_config.compile_sizes or []
        self._below = max((int(m) for m in sizes if int(m) < rows[0]), default=None)
        self._hidden = hidden
        failures = self._selftest(mesh_index, device, sizes)
        seen = _gather(failures)
        if any(seen):
            raise RuntimeError(
                "low-latency all-reduce: the self-test failed (per rank, failing "
                f"(token, live row) counts): {seen}"
            )
        logger.info(
            "Low-latency all-reduce serves the TP all-reduces of %s tokens "
            "(hidden %d, %d ranks, mesh index %d, %s).",
            rows,
            hidden,
            n,
            mesh_index,
            "live rows from the padding mask" if self._masked else "every row",
        )
        return tuple(int(r) for r in parallel_state.get_tp_group().ranks)

    def _selftest(
        self, mesh_index: int, device, sizes: Sequence[int]
    ) -> list[tuple[int, int]]:
        """Run the op on partials whose sums are exact in bf16 at every served
        token count and, with the padding mask, at live-row counts on either
        side of each live-row bucket, and at the next compiled size up, which
        the masked op reduces with XLA's all-reduce; returns this rank's failing
        (tokens, live) pairs. Collective: every rank makes the same calls. A
        wrong mesh hangs instead."""
        n = parallel_state.get_tp_group().world_size
        lanes = pltpu.get_tpu_info().num_lanes
        counts = list(self._rows)
        above = [int(m) for m in sizes if int(m) > self._rows[-1]]
        if self._masked and above:
            counts.append(min(above))
        failures = []
        faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
        try:
            for m in counts:
                x = butterfly.selftest_inputs(n, m, self._hidden)
                mine = torch.from_numpy(x[mesh_index]).to(torch.bfloat16).to(device)
                lives = {m}
                if self._masked and m in self._rows:
                    for b in butterfly.fold_rows(m, self._hidden, lanes):
                        lives |= {1, b, b + 1}
                for live in sorted(lives):
                    args = [mine]
                    if self._masked:
                        # As TokenPaddingState writes it: padding on [live, m).
                        mask_len = (
                            token_padding._padding_state.local_padding_mask.shape[0]
                        )
                        mask = torch.zeros(mask_len, dtype=torch.bool)
                        mask[live:m] = True
                        args.append(mask.to(device))
                    out = self._op(*args).to(torch.float32).cpu().numpy()
                    rows = (
                        butterfly.bucket_rows(m, self._hidden, lanes, live)
                        if m in self._rows
                        else m
                    )
                    if not butterfly.selftest_ok(x, out, rows):
                        failures.append((m, live))
        finally:
            faulthandler.cancel_dump_traceback_later()
        return failures

    def all_reduce(self, ranks: Sequence[int], x: torch.Tensor) -> torch.Tensor | None:
        # Only inside the backbone warmup, where each side of the token-count
        # guard gets its own trace; eager callers (a vision tower) and other
        # compiles (a drafter) keep vLLM's all-reduce.
        if not torch.compiler.is_compiling() or shape_variants.aot_cache_tag() is None:
            return None
        if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != self._hidden:
            return None
        if self._masked:
            # Every bucket, so every trace first reads the mask here (_get_op).
            return self._op(x, token_padding._padding_state.local_padding_mask)
        # Every compiled bucket in (below, rows[-1]] is served (setup). The
        # bounds are buckets on either side, so a trace serving one bucket
        # does not pin the token count to a constant.
        if x.shape[0] > self._rows[-1]:
            return None
        if self._below is not None and x.shape[0] <= self._below:
            return None
        return self._op(x)
