import jax, jax.numpy as jnp
def synth(specs, key):
    leaves, td = jax.tree.flatten_with_path(specs)
    ks = jax.random.split(key, len(leaves))
    out = []
    for k, (path, s) in zip(ks, leaves):
        name = jax.tree_util.keystr(path)
        if name.endswith("_s']"):
            a = jnp.ones(s.shape, s.dtype)
        else:
            a = (jax.random.normal(k, s.shape, jnp.float32) * 0.02).astype(s.dtype)
        out.append(jax.device_put(a, s.sharding))
    return jax.tree.unflatten(jax.tree.structure(specs), out)

