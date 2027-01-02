// Copyright 2027 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// q38-decode-fp8: the FP8 rows of the decode baseline in src/vllm_torchtpu/models/qwen3_5/README.md, on SLICE=2x4x4
// (32 chips, DP16xTP4, 416 requests):
//   arm F26            dummy weights;
//   arms R26ho, R26ho2 real weights (the Qwen3.8-2.4T-A95B-FP8 checkpoint from gs://, a second random draw of MMLU prompts, EP64
//                      expert placement); the row is their mean, and R26ho adds a greedy token-id check.
// WEIGHTS=all (default) runs all three, WEIGHTS=dummy only F26, WEIGHTS=real only R26ho and R26ho2.
// WORKLOAD=8k1k: 8,192-token inputs instead of 131,072 (1,024 output tokens either way), dummy weights only (F26k8). Any value of
// q38-decode.libsonnet can still be given as KEY=VALUE. Usage (docs/qwen38-baseline/decode/README.md):
//   CDK_ROOT_DIR=<cdk-recipes> cdk job create --cluster cdk-tpu-exos --map-dir <dir>:server:/root/inputs q38-decode-fp8 [WEIGHTS=dummy|real] [WORKLOAD=8k1k]

local cdk = import 'cdk.common';

local workload = cdk.var('WORKLOAD', '128k1k');
assert std.member(['128k1k', '8k1k'], workload) : 'q38-decode-fp8 runs WORKLOAD=128k1k or 8k1k, got %s' % workload;
local wl = if workload == '8k1k' then { suffix: 'k8', env: ['BENCH_INPUT=8192'] } else { suffix: '', env: [] };
local weights = cdk.var('WEIGHTS', if workload == '8k1k' then 'dummy' else 'all');
assert workload == '128k1k' || weights == 'dummy' : 'q38-decode-fp8 WORKLOAD=8k1k runs dummy weights only, got WEIGHTS=%s' % weights;
local ov = cdk.var('OV', 'q38-branch');
assert std.length(std.findSubstr(':', ov) + std.findSubstr('+', ov) + std.findSubstr(' ', ov)) == 0 :
       'OV is an overlay name (overlays/overlay-<OV>.tgz) without ":", "+" or spaces, got %s' % ov;
local inputs = '/root/inputs';

// The arm environment of the baseline rows, the arm's own values, then MNBT (4 tokens x 26 requests per engine) and
// the sampling.
local switches = std.join('+', [
  'EXPERT_BLOCK=256',
  'TPU_MOE_SKIP_PADDED_TOKENS=1',
  'EXCH_CFG=1',
  'A2A_SC_OFFLOAD=1',
  'DFP=1',
  'TPU_GDN_TWO_SLOT_CKPT=1',
  'EMBED_SHARD=ep',
  'LM_HEAD_HIDDEN_MAJOR=cfg',
  'VP_SAMPLING=all',
  'EXTRA_LIBTPU_ARGS=--xla_mosaic_unsafe_allow_multicore_remote_dma=true',
  'EMBED_ROWS=cfg',
  'MODEL_PLAN=qwen3.8-2.4t-decode',
]);
local run = 'MNBT=104+BENCH_TEMPERATURE=0.7+BENCH_TOP_P=0.8+BENCH_TOP_K=20+VLLM_ENGINE_READY_TIMEOUT_S=5400';
// NAME:OVERLAY:GLOBAL_SEQS:KV_BYTES:ENV; KV_BYTES = (64 blocks x 26 requests + 2) x 28,311,552 B per TensorCore.
local arm(name, extra) =
  std.join(':', [name + wl.suffix, ov, '416', '47167045632', std.join('+', [switches] + extra + wl.env + [run])]);

local dummy = ['MODEL_PATH=' + inputs + '/model/dummy-92L-fp8', 'ARM_BOOT_TIMEOUT=1500'];
// The last BENCH_PROMPTS_NPZ (the held-out prompts) is the one used.
local real = [
  'MODEL_PATH=gs://cloud-devkit/ckpt/hf/Qwen/Qwen3.8-2.4T-A95B-FP8',
  'LOAD_FORMAT=runai_streamer',
  'WEIGHTS=real',
  'KV_MODE=normal',
  'TOKENIZER=' + inputs + '/model/fp8-tokenizer',
  'BENCH_PROMPTS_NPZ=' + inputs + '/prompts/mmlu-16x122880-416x8192.npz',
  'BENCH_WARM=1',
  'BENCH_INPUT=129025',
  'BENCH_OUTPUT=4096',
  'BENCH_TIMEOUT=3600',
  'TPU_EXPERT_PLACEMENT=' + inputs + '/placement-ep64-q38fp8.json',
  'BENCH_PROMPTS_NPZ=' + inputs + '/prompts/mmlu-heldout-16x122880-416x8192.npz',
  'ARM_BOOT_TIMEOUT=3600',
];
local presets = {
  all: { ARMS: std.join(' ', [arm('F26', dummy), arm('R26ho', real), arm('R26ho2', real)]), GREEDY_ARMS: 'R26ho' },
  dummy: { ARMS: arm('F26', dummy), GREEDY_ARMS: '' },
  real: { ARMS: std.join(' ', [arm('R26ho', real), arm('R26ho2', real)]), GREEDY_ARMS: 'R26ho' },
};
assert std.objectHas(presets, weights) : 'q38-decode-fp8 runs WEIGHTS=all, dummy or real, got WEIGHTS=%s' % weights;

// MODEL_URL feeds make_prompts.py; each arm's MODEL_PATH names the model its servers load.
(import 'q38-decode.libsonnet')(presets[weights] {
  SLICE: '2x4x4',
  OVDIR: inputs + '/overlays',
  MODEL_URL: inputs + '/model/dummy-92L-nvfp4',
  WHEEL_URL: inputs + '/wheels/libtpu-0.0.56.dev20261229-cp312-abi3-manylinux_2_31_x86_64.whl',
  NUMACTL_DEBS: inputs + '/debs',
  TRACE: '0',
  TRACE_ARMS: 'none',
  BOOT_TIMEOUT: '6000',
  TPU_VMODULE: 'tpu_pjrt_client=1',
})
