"""qsa_select.select_groups (Pallas interpret) vs lax.top_k exact selection (ties: lower index).

Integer-valued qi/kc make every score exact in f32, so the check is order-independent and
produces heavy ties; random normal checks the generic case.
"""
import os, sys
os.environ["Q38JAX_PALLAS_INTERPRET"] = "1"
os.environ.setdefault("JAX_PLATFORMS", "cpu")
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_HERE, "../../src"))
import jax, jax.numpy as jnp, numpy as np
from q38jax import config as C, qsa_select as S

G = int(os.environ.get("G", 8192))


def check(name, qi, pos, kc, nv):
    g, ok, bits = jax.jit(S.select_groups)(qi, pos, kc, nv)
    gr, okr = jax.jit(S.reference_select)(qi, pos, kc, nv)
    g, ok, bits, gr, okr = map(np.asarray, (g, ok, bits, gr, okr))
    bad = int(np.sum((ok != okr) | (ok & (g != gr))))
    # Bitset [blocks, words, 128] -> per-query group mask, must equal the index list.
    m = (bits.transpose(0, 2, 1).reshape(len(pos), -1)[:, :, None] >> np.arange(32)) & 1
    ref = np.zeros((len(pos), kc.shape[0]), bool)
    ref[np.nonzero(okr)[0], gr[okr]] = True
    bad += int(np.sum(m.reshape(len(pos), -1).astype(bool) != ref))
    print(f"{name}: queries {len(pos)} mismatched slots {bad} selected {int(ok.sum())}")
    assert bad == 0, name


ks = jax.random.split(jax.random.key(0), 6)
tq = 384
# Positions: block 0 all small (vis <= 512, partial), block 1 mixed around 512, block 2 large.
pos = jnp.concatenate([jnp.arange(128) * 13, 2040 + jnp.arange(128) * 3,
                       4 * G - 1 - jnp.arange(128) * 37]).astype(jnp.int32)
nv = G - 5  # last groups of the cache not yet valid
qn = jax.random.normal(ks[0], (tq, C.NIDX, C.DIDX)).astype(C.BF16)
kn = jax.random.normal(ks[1], (G, C.DIDX)).astype(C.BF16)
check("normal", qn, pos, kn, nv)
qint = jax.random.randint(ks[2], (tq, C.NIDX, C.DIDX), -2, 3).astype(C.BF16)
kint = jax.random.randint(ks[3], (G, C.DIDX), -1, 2).astype(C.BF16)
check("int (ties)", qint, pos, kint, nv)
kz = jnp.where(jnp.arange(G)[:, None] % 3 == 0, kint, 0).astype(C.BF16)
check("2/3 zero rows", qint, pos, kz, nv)
check("all-zero scores", qint, pos, jnp.zeros_like(kint), nv)
kc1 = jnp.where(jnp.arange(G)[:, None] % 7 == 0, 1.0, 0.0) * jnp.ones((1, C.DIDX))
check("two-valued scores", jnp.ones_like(qint), pos, kc1.astype(C.BF16), nv)
check("n_valid small", qn, pos, kn, 300)
