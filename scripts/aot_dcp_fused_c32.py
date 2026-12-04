import os, sys
import jax, jax.numpy as jnp, numpy as np
from jax.experimental import topologies
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_attention_lse, msa_fp4
msa_attention_lse.MAX_FREE = msa_attention_lse.MXU_MASK = True
topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
mesh = Mesh(np.array(topo.devices[:2]), ("dcp",))
hl, d, topk, pages, pps, seqs = 8, 128, 16, 16384, 4096, 32
sh, rep = P("dcp"), P()
def s(shape, dt, spec): return jax.ShapeDtypeStruct(shape, dt, sharding=NamedSharding(mesh, spec))
for opt in sys.argv[1:]:
    os.environ[msa_dcp_fused.FUSED_OPT_ENV] = opt
    for tokens in (8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256):
        args = [s((2,), jnp.int32, sh), s((2*hl, tokens, d), jnp.bfloat16, sh), s((2*pages, 16, 4, 2*d), jnp.uint8, sh),
                s((2*tokens, 2*topk), jnp.float32, sh), s((seqs,), jnp.int32, rep), s((seqs*pps,), jnp.int32, rep),
                s((seqs+1,), jnp.int32, rep), s((2*pages, 8, 128), jnp.float32, sh), s((d, d), jnp.bfloat16, rep)]
        f = jax.jit(jax.shard_map(lambda *a: msa_dcp_fused.fused_attend_and_merge(*a[:7], msa_fp4.with_row0(a[7], 4), a[8],
            axis="dcp", dcp=2, sm_scale=d**-0.5, topk=topk), mesh=mesh, in_specs=(sh,)*4 + (rep,)*3 + (sh, rep), out_specs=sh, check_vma=False))
        try:
            ok = "minimax_m3_msa_dcp_fused_decode" in f.lower(*args).compile().as_text()
        except Exception as e:
            ok = f"ERR {type(e).__name__}: {str(e)[:200]}"
        print("AOT", opt, tokens, ok, flush=True)
