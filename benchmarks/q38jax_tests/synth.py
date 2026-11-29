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
import jax
import jax.numpy as jnp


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
