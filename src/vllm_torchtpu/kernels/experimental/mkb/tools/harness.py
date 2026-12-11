# SPDX-License-Identifier: Apache-2.0
"""Programs of a bench Case (cases.py): `one` = a single call, `chain` = `reps` dependent calls in one jit
(fori_loop with a traced trip count, so one executable serves every reps), plus operand construction for
the AOT sweep (ShapeDtypeStructs) and the microbench (device arrays, shared across cases by name).

Mesh (make_mesh): 1-D "x" over the n ranks, or with cfg.dcp_mesh = d (0 < d < n) the served DCP mesh ("lane",
"dcp") of shape (n / d, d) (distributed/dcp.py get_or_create_dcp_mesh: DCP groups = runs of d consecutive ranks).
Per-rank (sharded) operands are split on axis 0 over every mesh axis (row_spec), so the global layout is the same
either way. Case.meta["env"]: environment overrides applied while the case fn traces (per-arm flags read at trace
time); Operand.derive_spmd: an operand built once by a per-rank SPMD program (collectives allowed)."""

import contextlib
import os
import zlib

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.mkb.tools.cases import Case


def make_mesh(devices, cfg):
    from jax.sharding import Mesh
    devs = np.array(devices)
    d = getattr(cfg, "dcp_mesh", 0)
    if d and d < devs.size:
        return Mesh(devs.reshape(devs.size // d, d), ("lane", "dcp"))
    return Mesh(devs, ("x",))


def row_spec(mesh=None):
    """Spec of a per-rank operand: axis 0 over every mesh axis (rank-major)."""
    if mesh is None or len(mesh.axis_names) == 1:
        return P("x") if mesh is None else P(mesh.axis_names[0])
    return P(tuple(mesh.axis_names))


def specs(case: Case, mesh=None):
    return [row_spec(mesh) if o.sharded else P() for o in case.operands]


@contextlib.contextmanager
def env_override(env):
    """os.environ overrides (value None: unset) for the duration of the block."""
    if not env:
        yield
        return
    old = {k: os.environ.get(k) for k in env}
    try:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def global_shape(case: Case, o):
    """Sharded operands are the n per-rank blocks concatenated on axis 0 (no leading rank dim: a [1, ...]
    per-rank view relayouts XLA-consumed weights, e.g. a copy of the o_proj weight per call)."""
    return (case.cfg.n * o.shape[0], *o.shape[1:]) if o.sharded else tuple(o.shape)


def _outputs(case):
    return list(dict.fromkeys([*case.outputs, *case.compare]))


def _call(case, arrs):
    """Per rank: the case fn on the operand dict (under the case's env overrides: this runs while JAX traces)."""
    with env_override(case.meta.get("env")):
        return case.fn({o.name: a for o, a in zip(case.operands, arrs)})


def _link_index(case):
    """Cases without a carry chain through their first sharded float operand (+ out * 0), so the chained calls
    stay dependent (no loop-invariant hoisting)."""
    for i, o in enumerate(case.operands):
        if o.sharded and jnp.issubdtype(o.dtype, jnp.floating) and o.init is not None:
            return i
    return None


def programs(case: Case, mesh, *, donate=True):
    """(one, chain). one(*arrs) -> tuple of outputs (per rank, P("x")); chain(reps, *arrs) -> tuple of the
    carried operands after reps calls (reps: i32 scalar)."""
    names = case.names()
    sp = specs(case, mesh)
    rs = row_spec(mesh)
    outs = _outputs(case)
    carry_idx = [(k, names.index(v)) for k, v in case.carry.items()]
    donate_idx = tuple(i for i, o in enumerate(case.operands) if o.donate) if donate else ()
    link = None if carry_idx else _link_index(case)

    def one_body(*arrs):
        r = _call(case, arrs)
        return tuple(r[k] for k in outs)

    one = jax.jit(jax.shard_map(one_body, mesh=mesh, in_specs=tuple(sp), out_specs=(rs,) * len(outs),
                                check_vma=False), donate_argnums=donate_idx)

    chained = [i for _, i in carry_idx] if carry_idx else [link]

    def chain_body(reps, *arrs):
        arrs = list(arrs)

        def body(_, cur):
            a = list(arrs)
            for j, i in enumerate(chained):
                a[i] = cur[j]
            r = _call(case, a)
            if carry_idx:
                new = {i: r[k] for k, i in carry_idx}
                return tuple(new[i] for i in chained)
            first = r[outs[0]].reshape(-1)[0]
            x = cur[0]
            return (x + (first * 0).astype(x.dtype),)

        res = lax.fori_loop(0, reps[0], body, tuple(arrs[i] for i in chained))
        return tuple(res)

    chain = jax.jit(jax.shard_map(chain_body, mesh=mesh, in_specs=(P(),) + tuple(sp),
                                  out_specs=tuple(sp[i] for i in chained), check_vma=False),
                    donate_argnums=tuple(i + 1 for i in donate_idx))
    return one, chain, outs, chained


def abstract_args(case: Case, mesh):
    return [jax.ShapeDtypeStruct(global_shape(case, o), o.dtype, sharding=NamedSharding(mesh, s))
            for o, s in zip(case.operands, specs(case, mesh))]


def _key(seed, name):
    return jax.random.fold_in(jax.random.PRNGKey(seed), zlib.crc32(name.encode()) & 0x7FFFFFFF)


class Pool:
    """Device arrays by (name, global shape, dtype), shared by the cases of one T (the per-layer weights of
    served_layer / ka_seq are the same arrays; a stack is built from them, so its layers are bitwise equal)."""

    def __init__(self, mesh, seed=0):
        self.mesh, self.seed, self.arrays = mesh, seed, {}

    def _key(self, case: Case, o):
        # a stack / derived operand is keyed by its parts too: parts can differ per case (e.g. the served routing bias
        # per T bucket) while the stack's own name / shape do not, so the first case's stack was reused for later T
        parts = tuple(self._key(case, x) for x in (o.stack or (o.derive[1] if o.derive else ())))
        return (o.name, global_shape(case, o), jnp.dtype(o.dtype).name,
                zlib.crc32(o.init.tobytes()) if isinstance(o.init, np.ndarray) else None, parts)

    def get(self, case: Case, o):
        shp = global_shape(case, o)
        key = self._key(case, o)
        if key in self.arrays:
            return self.arrays[key]
        sh = NamedSharding(self.mesh, row_spec(self.mesh) if o.sharded else P())
        if getattr(o, "derive_spmd", ()):
            fn, srcs = o.derive_spmd
            parts = [self.get(case, x) for x in srcs]
            in_specs = tuple(row_spec(self.mesh) if x.sharded else P() for x in srcs)
            f = jax.jit(jax.shard_map(fn, mesh=self.mesh, in_specs=in_specs,
                                      out_specs=row_spec(self.mesh) if o.sharded else P(), check_vma=False))
            with env_override(case.meta.get("env")):
                arr = f(*parts)
            assert arr.shape == shp and arr.dtype == jnp.dtype(o.dtype), (o.name, arr.shape, shp, arr.dtype)
        elif o.stack:
            parts = [self.get(case, x) for x in o.stack]
            n = case.cfg.n

            def stk(*xs):
                if not o.sharded:
                    return jnp.stack(xs)
                y = jnp.stack([x.reshape(n, -1, *x.shape[1:]) for x in xs], axis=1)  # [n, L, s0, ...]
                return y.reshape(-1, *y.shape[2:])
            arr = jax.jit(stk, out_shardings=sh)(*parts)
        elif o.derive:
            fn, srcs = o.derive
            parts = [self.get(case, x) for x in srcs]
            n = case.cfg.n

            def der(*xs):
                if not o.sharded:
                    return fn(*xs)
                per = [x.reshape(n, -1, *x.shape[1:]) for x in xs]  # [n, per-rank block...]
                y = jax.vmap(fn)(*per)
                return y.reshape(-1, *y.shape[2:])
            arr = jax.jit(der, out_shardings=sh)(*parts)
            assert arr.shape == shp and arr.dtype == jnp.dtype(o.dtype), (o.name, arr.shape, shp, arr.dtype)
        elif isinstance(o.init, np.ndarray):
            v = o.init
            if o.sharded:  # one rank's block for every rank, or [n, *shape]
                v = np.broadcast_to(v, (case.cfg.n, *o.shape)).reshape(shp)
            arr = jax.device_put(jnp.asarray(v).astype(o.dtype), sh)
        else:
            init = o.init
            arr = jax.jit(lambda k: init(k, shp, o.dtype), out_shardings=sh)(_key(self.seed, o.name))
        self.arrays[key] = arr
        return arr

    def args(self, case: Case):
        """The case's operands; donated ones as fresh copies (the pool keeps its own)."""
        out = []
        for o in case.operands:
            a = self.get(case, o)
            out.append(jnp.copy(a) if o.donate else a)
        return out

    def clear(self):
        self.arrays.clear()
