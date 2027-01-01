// The runtime and inputs of the Qwen3.8-2.4T v7 prefill dashboard points: the src/ tree of yinlin/q38-max-baseline at
// 430ba8770 as the overlay on the CI image of origin/main 33c2fc151 (vLLM 0.34.0, jax 0.12.0),
// torch_tpu 0.3.0.dev20261231200816 and libtpu 0.0.56.dev20261231 installed over the image, every other value at the
// harness default. make_mapdir.sh writes a map-dir with exactly these file names; the presets fix these values.
local inputs = '/root/inputs';
local switches_head = '@TPU_PP_STEP_FLOOR=1@TPU_PP_LAST_STAGE_ASYNC_OUTPUT=1@TPU_GDN_VECTOR_METADATA=1'
                      + '@TPU_GDN_NORM_QUANT_FUSED=kernel';
local switches_tail = '@TPU_GDN_PCP_PROJECTION_TOKENS=256@TPU_PCP_ATTN_CAUSAL_FAST_BLOCKS=1'
                      + '@TPU_PCP_ATTN_CAUSAL_KV_GROUPS=2@TPU_PCP_ATTN_DENSE_STATE=1'
                      + '@TPU_GDN_PCP_PROJECTION_WEIGHT_SLOTS=3@ACFG=tpu_pcp_attn_kv_pages:4';
{
  common: {
    PLATFORM: 'ghostfish',
    STACK: 'main',
    IMAGE_SRC_COMMIT: '33c2fc1513ebc06d4734fcb8106272583f70652c',
    IMAGE: 'us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu-ci/vllm-torchtpu:'
           + '33c2fc1513ebc06d4734fcb8106272583f70652c-v0.34.0',
    OVERLAY: inputs + '/overlay/src-q38pf-430ba8770.tgz',
    WHEELS: std.join(' ', [
      inputs + '/wheel/libtpu-0.0.56.dev20261231-cp312-abi3-manylinux_2_31_x86_64.whl',
      inputs + '/wheel/torch_tpu-0.3.0.dev20261231200816-cp312-cp312-manylinux_2_31_x86_64.whl',
    ]),
    TOOLS: inputs + '/tools',
    WORKLOADS: 'w2 w1',
    CONCS: '1 2 4 8 16 32 64',
    NMULT: '16',
    NMIN: '64',
    MAXSEQS: '64',
    SEED: '4242',
    CLIENT: 'ids',
    SC_OFFLOAD: '67108864',
    TPU_VMODULE: 'tpu_pjrt_client=1,fa4=1',
    EXPECT_VLLM: '0.34.0',
    EXPECT_JAX: '0.12.0',
    EXPECT_TORCH_TPU: '0.3.0.dev20261231200816',
    EXPECT_LIBTPU: '0.0.56.dev20261231',
  },
  model(name):: inputs + '/model/' + name + '.tgz',
  // The switches of every chart point: the pipeline step floor, the last stage's asynchronous output, the GDN
  // vector metadata, the GDN gated norm + FP8 quantize in one kernel, 256-row GDN QKVZ projection steps, the
  // causal attention pass's fast blocks and two-group KV blocks, the history pass's lane-dense running sum, the
  // GDN QKVZ weight streamed through three VMEM slots, and 4-page history blocks (an --additional-config key:
  // ACFG=).
  switches: switches_head + switches_tail,
  // FP8 points add the streamed FP8 expert weights of fused EP MoE v2 (FP8 experts only; not on NVFP4 arms).
  switches_fp8: switches_head + '@MOE_FUSED_EP_V2_FP8_STREAM=4' + switches_tail,
}
