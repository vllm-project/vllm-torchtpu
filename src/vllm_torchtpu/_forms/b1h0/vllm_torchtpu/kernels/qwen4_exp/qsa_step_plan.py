# SPDX-License-Identifier: Apache-2.0
"""q38 QSAGLUE-2: the QSA step plan (VLLM_TPU_QSA_STEP_PLAN, default off).

On a decode / verify step that takes the row-sharded owned-group indexer
(VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD), every target QSA layer recomputes the
same integer metadata from the step's request layout: token metadata, the row
shard's re-based layout, the request window and StreamIndex's step metadata and
pass schedules. None of it reads a block table, a cache or an activation. The
plan computes it ONCE per step (``qsa_step_plan_step``, one jax_op before the
layer loop) and each layer's select op takes it as operands
(``pooled_qsa_token_select_compressed_dcp_plan_step``).

Both sides run the same code: the per-layer path calls ``_plan_site(plan, name,
compute)`` at each site. ``plan`` None (the key off) evaluates ``compute`` as
before. A recording plan (the plan op) evaluates it and keeps the value; a
consuming plan (a layer) returns the kept value instead. The plan op reaches
the StreamIndex site through the layer's own ``select_blocks`` path with
value-free stand-ins for the query, the pool and the table (only their static
shapes are read on the way there), so every static decision on the way is the
layer's own. Integer / bool math only: the consumed values are bit-identical
to the per-layer ones.

Field layout: the recorded dict's ``jax.tree_util`` leaves in order. A consumer
recomputes the layout with ``jax.eval_shape`` of the same builder over its own
operands and statics and raises on any shape / dtype / count difference.
"""

import functools

import jax
import jax.numpy as jnp

# Dtypes a plan leaf may have (operands of a torch custom op).
_LEAF_DTYPES = (jnp.dtype(jnp.int32), jnp.dtype(jnp.bool_))


class StepPlan:
    """Trace-time holder of a step plan's fields (Python only, never traced).

    ``fields`` None: recording (``site`` computes and keeps). Else consuming
    (``site`` returns ``fields[name]``)."""

    def __init__(self, fields: dict | None = None):
        self.record = fields is None
        self.fields: dict = {} if fields is None else dict(fields)
        self.used: set = set()

    def site(self, name: str, compute):
        if self.record:
            if name in self.fields:
                raise ValueError(f"step plan site {name!r} recorded twice")
            value = compute()
            self.fields[name] = value
            return value
        if name not in self.fields:
            raise ValueError(f"step plan has no site {name!r}")
        self.used.add(name)
        return self.fields[name]

    def keep(self, name: str, value):
        """Record a value produced elsewhere (the StreamIndex metadata)."""
        if not self.record:
            raise ValueError("keep() on a consuming step plan")
        if name in self.fields:
            raise ValueError(f"step plan site {name!r} recorded twice")
        self.fields[name] = value
        return value

    def take(self, name: str):
        if self.record:
            raise ValueError("take() on a recording step plan")
        if name not in self.fields:
            raise ValueError(f"step plan has no site {name!r}")
        self.used.add(name)
        return self.fields[name]

    def check_all_used(self) -> None:
        """Fail closed if a consuming layer did not reach every site: its path
        differs from the one the plan recorded."""
        if not self.record and self.used != set(self.fields):
            raise ValueError(
                "step plan sites not consumed: "
                f"{sorted(set(self.fields) - self.used)}"
            )


def _plan_site(plan: "StepPlan | None", name: str, compute):
    """``compute()`` without a plan, else ``plan.site(name, compute)``."""
    if plan is None:
        return compute()
    return plan.site(name, compute)


def build_fields(
    starts,
    context,
    positions,
    pool,
    compressed_table,
    shard_index,
    dcp_rank,
    *,
    compress_ratio: int,
    token_topk: int,
    shard_size: int,
    dcp_size: int,
    compressed_slot: int,
    main_slot: int,
    max_query_len: int,
    index_heads: int,
    index_dim: int,
) -> dict:
    """The plan's fields for one step, recorded through the layer's own sites
    (``pooled_qsa``). ``pool`` / ``compressed_table`` give static shapes only;
    their values are never read. ``shard_index`` is the pair's shard (TP rank
    // DCP), as the layer's select op takes it."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.qwen4_exp import fused_kv_write as fkw
    from vllm_torchtpu.kernels.qwen4_exp import pooled_qsa as pq
    from vllm_torchtpu.kernels.qwen4_exp import qsa as qk

    plan = StepPlan()
    tokens, slots = len(positions), len(context)
    dcp = (dcp_rank, dcp_size)
    _, _, req, logical, valid, main_valid, main_rows = plan.site(
        "tokmeta",
        lambda: pq._token_fields(tokens, starts, context, slots, pool.shape[1], dcp),
    )
    lengths = plan.site("lengths", lambda: pq._plan_lengths(valid, logical))
    # (d) The cache writers' table-free lists: _indexer_updates' ``complete``,
    # compressed_pairs' write / mask / value index and the LEAN writer's lists,
    # on the layer's own fused-writer decision (qsa_cache_writes).
    complete = plan.site("complete", lambda: qk.complete_mask(valid, logical, compress_ratio))
    fused = (
        envs.VLLM_TPU_QSA_FUSED_KV_WRITE
        and tokens <= slots * max_query_len
        and fkw.fused_write_supported(pool, tokens, slots, main_slot if main_slot >= 0 else None)
    )
    if fused:
        write, _, mask, _ = plan.site(
            "pairs",
            lambda: pq._pair_fields(
                complete, req, logical, starts, context, compress_ratio, pool.shape[1], dcp,
                tokens,
            ),
        )
        if fkw.lean_writer_enabled():
            plan.site(
                "lean_main",
                lambda: fkw.lean_main_fields(
                    main_rows, main_valid, starts[:-1], starts[1:] - starts[:-1],
                    max_query_len, tokens, pool.shape[1],
                ),
            )
            plan.site("lean_comp", lambda: fkw.lean_comp_fields(write, mask, pool.shape[-1]))
    width = tokens // shard_size
    _, sub_starts, sub_context, own_lengths, own_req = plan.site(
        "shard",
        lambda: pq._shard_fields(starts, context, shard_index, width, lengths, req),
    )
    # Value-free stand-ins: one pool page, a zero table and a zero index query
    # of the layer's shapes; the select path below reads their shapes only and
    # stops at the StreamIndex site, before any kernel.
    table = jnp.zeros((slots, compressed_table.size // slots), compressed_table.dtype)
    pq.select_blocks(
        jnp.zeros((width, index_heads, index_dim), jnp.bfloat16),
        jnp.zeros((1, *pool.shape[1:]), pool.dtype),
        own_lengths,
        table,
        own_req,
        sub_starts,
        sub_context,
        ratio=compress_ratio,
        block_topk=token_topk // compress_ratio,
        slot=compressed_slot,
        max_query_len=max_query_len,
        dcp=dcp,
        step_plan=plan,
    )
    for name in ("window", "sidx"):
        if name not in plan.fields:
            raise ValueError(
                f"step plan: the select path did not reach site {name!r} (a single "
                "decode window on the owned-group StreamIndex path is required)"
            )
    return plan.fields


def _check_leaves(leaves) -> None:
    for leaf in leaves:
        if jnp.dtype(leaf.dtype) not in _LEAF_DTYPES:
            raise ValueError(f"step plan leaf of dtype {leaf.dtype}: int32 / bool only")


def qsa_step_plan_step(
    starts: jax.Array,
    context: jax.Array,
    positions: jax.Array,
    pool: jax.Array,
    compressed_table: jax.Array,
    shard_index: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    shard_size: int,
    dcp_size: int,
    compressed_slot: int,
    main_slot: int,
    max_query_len: int,
    index_heads: int,
    index_dim: int,
) -> list[jax.Array]:
    """The plan op (``qwen4_exp::qsa_step_plan``): the fields' leaves in order
    (a list: the op returns ``Tensor[]``)."""
    from vllm_torchtpu.kernels.qwen4_exp import qsa_glue_keys

    qsa_glue_keys.engaged(
        "STEP_PLAN",
        "plan built: tokens %d slots %d shards %d DCP %d rows per request %d ratio %d",
        len(positions), len(context), shard_size, dcp_size, max_query_len, compress_ratio,
    )
    fields = build_fields(
        starts, context, positions, pool, compressed_table, shard_index, dcp_rank,
        compress_ratio=compress_ratio, token_topk=token_topk, shard_size=shard_size,
        dcp_size=dcp_size, compressed_slot=compressed_slot, main_slot=main_slot,
        max_query_len=max_query_len, index_heads=index_heads, index_dim=index_dim,
    )
    leaves = jax.tree_util.tree_leaves(fields)
    _check_leaves(leaves)
    return list(leaves)


def plan_specs(starts, context, positions, pool, compressed_table, shard_index, dcp_rank, **statics):
    """``(leaf ShapeDtypeStructs, treedef)`` of the plan for these operands
    (arrays or ShapeDtypeStructs) and statics; no computation."""
    operands = tuple(
        jax.ShapeDtypeStruct(tuple(x.shape), x.dtype)
        for x in (starts, context, positions, pool, compressed_table, shard_index, dcp_rank)
    )
    out = jax.eval_shape(functools.partial(build_fields, **statics), *operands)
    leaves, treedef = jax.tree_util.tree_flatten(out)
    _check_leaves(leaves)
    return leaves, treedef


def consume(plan_leaves, starts, context, positions, pool, compressed_table, shard_index,
            dcp_rank, **statics) -> StepPlan:
    """A consuming ``StepPlan`` from the plan op's leaves, checked against the
    layout this layer's own operands and statics give (fail closed)."""
    specs, treedef = plan_specs(
        starts, context, positions, pool, compressed_table, shard_index, dcp_rank, **statics
    )
    plan_leaves = list(plan_leaves)
    if len(plan_leaves) != len(specs):
        raise ValueError(f"step plan has {len(plan_leaves)} leaves, this layer needs {len(specs)}")
    for i, (leaf, spec) in enumerate(zip(plan_leaves, specs)):
        if tuple(leaf.shape) != tuple(spec.shape) or jnp.dtype(leaf.dtype) != jnp.dtype(spec.dtype):
            raise ValueError(
                f"step plan leaf {i}: {leaf.dtype}{tuple(leaf.shape)}, this layer needs "
                f"{spec.dtype}{tuple(spec.shape)}"
            )
    return StepPlan(jax.tree_util.tree_unflatten(treedef, plan_leaves))
