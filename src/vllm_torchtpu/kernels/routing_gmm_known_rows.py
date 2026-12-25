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
"""tokamax's fused remote-scatter routing_gmm pipeline, for a kernel that
knows how many rows land on each device.

With remote scatter, routing_gmm (tokamax 0.0.19.dev20261210,
routing_moe/gmm) writes each result row straight into the output of the
device that owns the row's token. tokamax's kernel then ends by exchanging
row counts with every peer, so each device learns how many rows to wait
for. `run_pipeline` is tokamax's pipeline (gmm/pipeline.py outer_pipeline)
with that exchange left out: the caller says how many rows land on this
device, and the pipeline waits for exactly those, inside the caller's own
kernel. It calls tokamax's private pipeline steps and mirrors outer_pipeline,
so a tokamax version bump needs it re-checked (the fused-front bitwise test
in tests/layers/adapter/test_routing_moe.py compares it with routing_gmm).
"""

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from tokamax._src.ops.experimental.routing_moe.common import arg, extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import (
    out_format as out_format_lib,
)
from tokamax._src.ops.experimental.routing_moe.gmm import config, memory_ref, plan
from tokamax._src.ops.experimental.routing_moe.gmm import pipeline as tk_pipeline
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class _KnownRowsRef(memory_ref.RemoteBranchlessBufferedRef):
    """tokamax's remote-scatter output ref without the closing exchange of
    row counts (`run_pipeline` waits for the rows it is told of), whose
    entry barrier the kernel signalled before the pipeline (`signal_peers`):
    the prologue only waits for the peers."""

    def epilogue(self, dst_ref) -> None:
        del dst_ref

    def prologue(self) -> None:
        @pl.loop(0, self.cfg.spec.size_ep)
        def init_count_ref(i: jax.Array) -> None:
            for count_ref in self.sent_counts:
                count_ref[i] = jnp.int32(0)

        pl.semaphore_wait(pltpu.get_barrier_semaphore(), self.cfg.spec.size_ep)


def signal_peers(cfg: config.RoutingGmmConfig) -> None:
    """Signals the entry barrier of the remote scatter on every peer, as
    tokamax's prologue does, before `run_pipeline`: a kernel that does other
    work first lets the signals fly meanwhile."""
    axis = cfg.spec.scatter.remote_axis
    barrier_sem = pltpu.get_barrier_semaphore()
    for i in range(cfg.spec.size_ep):
        pl.semaphore_signal(barrier_sem, 1, device_id={axis: jnp.int32(i)})


def run_pipeline(
    metadata_in_ref,
    in_hbm_ref,
    out_hbm_ref,
    metadata_ref,
    *,
    cfg: config.RoutingGmmConfig,
    received_rows: Callable[[], jax.Array],
    recv_sem,
    before_prologue: Callable[[], None] | None = None,
) -> None:
    """tokamax's pipeline.outer_pipeline, then a wait for the rows that land
    on this device (`received_rows`, evaluated after the last copy-out).

    The kernel signalled the entry barrier itself (`signal_peers`), so the
    prologue only waits for the peers. `recv_sem` is a DMA semaphore of the
    whole kernel: a peer that passes its barrier while this device still
    works before the pipeline lands its rows on it, which no scratch of that
    earlier work can share. `before_prologue`, when given, runs in the
    pipeline's scope after the first grid step's weight DMAs have started
    (`_prefetch_first_weights`) and before tokamax's prologue gathers x: work
    that x needs (the caller's input pack) then overlaps the pipeline fill."""
    num_gm = metadata_ref.fill_metadata_and_return_num_gm(metadata_in_ref)

    allocs = memory_ref.PipelineAllocs.create(in_hbm_ref, metadata_ref, cfg)
    fields = {
        f.name: getattr(allocs.out, f.name) for f in dataclasses.fields(allocs.out)
    }
    allocs = dataclasses.replace(
        allocs, out=_KnownRowsRef(**{**fields, "recv_sem": None})
    )
    in_hbm_ref = in_hbm_ref.transform_for_pipeline(cfg)

    @functools.partial(pl.run_scoped, final_allocs=allocs)
    def _run(final_allocs: memory_ref.PipelineAllocs) -> None:
        final_allocs = dataclasses.replace(
            final_allocs,
            out=dataclasses.replace(final_allocs.out, recv_sem=recv_sem),
        )
        final_allocs = final_allocs.bind_idx_refs(in_hbm_ref)
        if before_prologue is not None:
            final_allocs = _prefetch_first_weights(final_allocs, in_hbm_ref, num_gm)
            before_prologue()
        tk_pipeline._prologue(final_allocs, in_hbm_ref, cfg=cfg)
        pipeline_in_ref = (
            dataclasses.replace(in_hbm_ref, gather_idx=None, scatter_idx=None)
            if cfg.plan.smem_indices
            else in_hbm_ref
        )
        pltpu.emit_pipeline(
            functools.partial(
                tk_pipeline._inner_pipeline,
                cfg=cfg,
                metadata_ref=metadata_ref,
                x_bref=final_allocs.x_bref,
                out_bref=final_allocs.out,
                x_hbm_ref=in_hbm_ref.x,
                out_hbm_ref=out_hbm_ref,
                out_acc_ref=final_allocs.out_acc,
            ),
            in_specs=(allocs.in_specs,),
            out_specs=allocs.out_spec,
            grid=(cfg.num_n, num_gm, cfg.num_k2, cfg.num_k),
            _explicit_indices=True,
        )(pipeline_in_ref, out_hbm_ref, allocations=final_allocs.all_tree)
        tk_pipeline._epilogue(
            final_allocs, in_hbm_ref, out_hbm_ref, num_gm=num_gm, cfg=cfg
        )
        recv = out_hbm_ref.at[pl.ds(0, received_rows())]
        pltpu.make_async_copy(recv, recv, final_allocs.out.recv_sem).wait()


def _prefetch_first_weights(allocs, in_hbm_ref, num_gm: jax.Array):
    """Starts the first grid step's expert-weight DMAs into the weights'
    first pipeline slots, and returns the allocations with those buffers
    marked prefetched: the pipeline then waits for these DMAs at its first
    step instead of issuing them itself (jax pipeline.py, `prefetched_count`
    with `await_prefetch`: jax 0.12's initialize_step skips the step-0 copy
    of such a buffer and wait_in still waits for it; a jax bump re-checks
    this, as the fused-front bitwise test does). A device with no rows runs
    no step, so it starts none."""
    brefs, tree = jax.tree.flatten(
        (allocs.inputs.w, allocs.inputs.w2),
        is_leaf=lambda node: isinstance(node, pltpu.BufferedRef),
    )
    srcs = tree.flatten_up_to((in_hbm_ref.w, in_hbm_ref.w2))

    @pl.when(num_gm > 0)
    def _():
        for bref, src in zip(brefs, srcs, strict=True):
            bref.initialize_slots().copy_in(src, (0, 0, 0, 0))

    w, w2 = tree.unflatten(
        [dataclasses.replace(b, prefetched_count=1, await_prefetch=True) for b in brefs]
    )
    inputs = dataclasses.replace(allocs.inputs, w=w, w2=w2)
    return dataclasses.replace(allocs, inputs=inputs)


def configure(
    x_spec,
    w: arg.SingleWeightWrapper[jax.Array],
    w2: arg.SingleWeightWrapper[jax.Array],
    gather_spec,
    scatter_spec,
    num_global_groups: int,
    *,
    fuse_act: str | None,
    out_format: out_format_lib.ActivationFormatLike | None,
    custom_plan: plan.RoutingGmmPlan | None,
    extra_vmem_bytes: int,
) -> config.RoutingGmmConfig | None:
    """tokamax's routing_gmm config (tokamax gmm/kernel.py, step 1) for the
    fused gate/up and down projections with remote scatter, from the specs
    of its operands; or None when tokamax runs the call otherwise (unfused
    projections, or not remote scatter). The caller's kernel holds
    `extra_vmem_bytes` of its own VMEM beside the pipeline: tokamax plans the
    pipeline in the VMEM limit it would use, less those bytes
    (`compiler_params` adds them back); None also when that changes the
    pipeline's tiles."""
    tpu_info = extended_tpu_info.get_extended_tpu_info()
    gmm_spec = gmm_spec_lib.RoutingGmmSpec(
        x=x_spec,
        w=w.spec,
        w2=w2.spec,
        gather=gather_spec,
        scatter=scatter_spec,
        num_global_groups=num_global_groups,
        fuse_act=fuse_act,
        size_ep=jax.lax.axis_size(scatter_spec.remote_axis),
        size_row_group=0,
    )
    resolved_out_format = out_format_lib.ResolvedActivationFormat.create(
        out_format,
        default_dtype=plan.inter_dtype(x_spec),
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )

    def make_cfg(custom_plan):
        resolved_plan = plan.ResolvedGmmPlan.create(
            custom_plan,
            spec=gmm_spec,
            out_format=resolved_out_format,
            tpu_info=tpu_info,
        )
        return config.RoutingGmmConfig.create(
            spec=gmm_spec,
            out_format=resolved_out_format,
            plan=resolved_plan,
            tpu_info=tpu_info,
        )

    cfg = make_cfg(custom_plan)
    if not cfg.plan.fuse_up_and_down or cfg.out.mode != config.RoutingMode.REMOTE:
        return None
    fitted = make_cfg(
        dataclasses.replace(
            custom_plan or plan.RoutingGmmPlan(),
            vmem_limit_bytes=cfg.plan.vmem_limit_bytes - extra_vmem_bytes,
        )
    )
    # Other tiles would change the arithmetic (the order of the sums).
    tiles = ("tile_m", "tile_k", "tile_k2", "tile_n", "bucket_base")
    if any(getattr(fitted.plan, t) != getattr(cfg.plan, t) for t in tiles):
        return None
    if not fitted.plan.fuse_up_and_down:
        return None
    return fitted


def compiler_params(cfg: config.RoutingGmmConfig, extra_vmem_bytes: int):
    """tokamax's compiler parameters for the pipeline of `cfg`, in a kernel
    that holds `extra_vmem_bytes` of VMEM beside it (`configure`)."""
    return pltpu.CompilerParams(
        vmem_limit_bytes=cfg.plan.vmem_limit_bytes + extra_vmem_bytes,
        disable_bounds_checks=True,
        # The peer barrier uses the collective barrier semaphore.
        collective_id=0,
        flags={"XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True},
    )
