import os
import sys

import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.pop("DSV41_ROUTING_TAP_OUT", None)
H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H, os.path.join(H, "../../server_steps")]


def test_ring_and_alignment():
    import jax
    import jax.numpy as jnp
    from convert import align
    from decode_tap import count_fn, unroll

    rng = np.random.default_rng(0)
    for experts, rows, topk in ((384, 128, 6), (128, 96, 6)):
        fn = jax.jit(count_fn(topk=topk, ring=4))
        ref, ranks = [], []
        for rank_calls in (7, 6):  # one rank dumped a step earlier
            buf, r2 = jnp.zeros((5, experts), jnp.int32), np.random.default_rng(1)
            seen = []
            for _ in range(rank_calls):
                lg = r2.standard_normal((rows, experts)).astype(np.float32)
                lg[rows - 9 :] = -np.inf
                bias = np.linspace(0, 0.1, experts, dtype=np.float32)
                buf = fn(buf, jnp.asarray(lg), jnp.asarray(bias))
                s = np.sqrt(np.logaddexp(0, lg[: rows - 9])) + bias
                seen.append(np.bincount(np.argsort(-s, 1)[:, :topk].ravel(), minlength=experts))
            assert (np.asarray(fn(buf, jnp.zeros((2048, experts)), jnp.zeros(experts))) == np.asarray(buf)).all()
            ref.append(seen)
            ranks.append(unroll(np.asarray(buf), 4))
        got = align(ranks)  # rank 0 holds calls 3-6, rank 1 calls 2-5: common 3-5
        assert got.shape == (3, 2, experts)
        assert (got[:, 0] == np.stack(ref[0][3:6])).all() and (got[:, 1] == np.stack(ref[1][3:6])).all()
