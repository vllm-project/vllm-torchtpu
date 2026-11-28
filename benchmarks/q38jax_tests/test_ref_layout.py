"""The reference on the DCP-paged QSA caches computes what the replicated-cache reference did.

OLD_REF: path of the pre-change reference.py (git show aa00cdffb6:src/q38jax/reference.py).
"""
import importlib.util
import os
import sys
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
os.environ.setdefault("JAX_PLATFORMS", "cpu")
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_HERE, "../../src")); sys.path.insert(0, _HERE)
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh
from q38jax import layout, reference as R, config as C
from synth import synth

spec = importlib.util.spec_from_file_location("reference_old", os.environ["OLD_REF"])
OLD = importlib.util.module_from_spec(spec); spec.loader.exec_module(OLD)
mesh = Mesh(np.array(jax.devices()), ("x",))
L, E, T, ML = 8, 16, 1024, 4096  # two QSA layers
w = synth(layout.weight_specs(mesh, L, E, replicas=1), jax.random.key(0))
for k in ("w13_s", "w2_s"): w["moe"][k] = jnp.full(w["moe"][k].shape, 0.02 / 16, jnp.float32)
w["moe"] = jax.jit(lambda m: layout.mirror_moe(m, layout.moe_replicas()), out_shardings=jax.tree.map(
    lambda s: s.sharding, layout.weight_specs(mesh, L, E)["moe"]))(w["moe"])  # mirrored experts
nq, _ = layout.n_types(L)
rnd = lambda i, s, d: (jax.random.normal(jax.random.key(i), s) * 0.05).astype(d)
toks = [(rnd(10 + q, (ML, C.NKV, C.HD), C.FP8), rnd(20 + q, (ML, C.NKV, C.HD), C.FP8)) for q in range(nq)]
groups = [rnd(30 + q, (ML // 4, C.DIDX), C.BF16) for q in range(nq)]
specs = layout.state_specs(mesh, ML, L)
st = {k: jax.tree.map(lambda s, i=i: jax.device_put(rnd(i, s.shape, s.dtype), s.sharding), specs[k],
                      is_leaf=lambda x: isinstance(x, jax.ShapeDtypeStruct))
      for i, k in enumerate(specs)}
for q in range(nq):
    st["kv"][q] = layout.kv_write(st["kv"][q], *toks[q], 0)
    st["kc"][q] = layout.kc_write(st["kc"][q], groups[q], 0)
for q in range(nq):  # views read back what was written
    k, v = layout.kv_tokens(st["kv"][q])
    assert bool(jnp.all(k == toks[q][0]) & jnp.all(v == toks[q][1])), q
    assert bool(jnp.all(layout.kc_groups(st["kc"][q]) == groups[q])), q
old_st = {k: v for k, v in st.items() if k not in ("kv", "kc")}
old_st["kv_k"] = jnp.stack([t[0].reshape(-1, C.KV_ROW) for t in toks])
old_st["kv_v"] = jnp.stack([t[1].reshape(-1, C.KV_ROW) for t in toks])
old_st["kc"] = jnp.stack(groups)
one = lambda tree: jax.device_put(tree, jax.devices()[0])  # GSPMD on 8 CPU devices would replicate 8x
w, st, old_st = one(w), one(st), one(old_st)
ids = (jnp.arange(T, dtype=jnp.int32) * 7919) % C.VOCAB
ple_e = (jax.random.normal(jax.random.key(1), (T, C.H)) * 0.02).astype(C.BF16)
if True:
    for c0 in (0, 2048, ML - T):
        hn, sn = jax.jit(R.prefill)(w, st, ids, ple_e, jnp.int32(c0))
        ho, so = jax.jit(OLD.prefill)(w, old_st, ids, ple_e, jnp.int32(c0))
        same = [bool(jnp.all(hn == ho))]
        for q in range(nq):
            k, v = layout.kv_tokens(sn["kv"][q])
            same += [bool(jnp.all(k.reshape(-1, C.KV_ROW) == so["kv_k"][q])),
                     bool(jnp.all(v.reshape(-1, C.KV_ROW) == so["kv_v"][q])),
                     bool(jnp.all(layout.kc_groups(sn["kc"][q]) == so["kc"][q]))]
        print(f"c0={c0} bit-identical h, (k, v, kc) per layer: {same}")
