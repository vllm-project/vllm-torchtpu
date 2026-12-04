"""Run the new b11 device test on a 4-chip host (module pins EP=8)."""
import os, sys
sys.path.insert(0, "/workspace/b11/tests/kernels/fused_moe")
import test_fused_ep_moe_v2 as t
t.EP = 4
class MP:
    def setenv(self, k, v): os.environ[k] = v
t.test_fp4_b11_activations_track_the_dense_reference(MP())
print("TEST PASS test_fp4_b11_activations_track_the_dense_reference (EP=4)")
os.environ["VLLM_TPU_MOE_FP4_B11"] = "0"
t.test_fp4_block512_tracks_dense_reference_and_routing_plan()
print("TEST PASS test_fp4_block512_tracks_dense_reference_and_routing_plan (EP=4, flag off)")
