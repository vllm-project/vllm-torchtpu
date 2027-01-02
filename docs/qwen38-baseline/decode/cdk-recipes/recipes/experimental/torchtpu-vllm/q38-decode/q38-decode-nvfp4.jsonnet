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

// q38-decode-nvfp4: the NVFP4 dummy-weight rows of the decode baseline in src/vllm_torchtpu/models/qwen3_5/README.md.
//   CHIPS=16 (default)  SLICE=4x4, DP8xTP4, 208 requests: arm R208.
//   CHIPS=32            SLICE=2x4x4, DP16xTP4, 416 requests: arm N26.
//   WORKLOAD=8k1k       8,192-token inputs instead of 131,072 (1,024 output tokens either way): arms R208k8 / N26k8.
// Any value of q38-decode.libsonnet can still be given as KEY=VALUE. Usage (docs/qwen38-baseline/decode/README.md):
//   CDK_ROOT_DIR=<cdk-recipes> cdk job create --cluster cdk-tpu-exos --map-dir <dir>:server:/root/inputs q38-decode-nvfp4 [CHIPS=32] [WORKLOAD=8k1k]

local cdk = import 'cdk.common';

local chips = cdk.var('CHIPS', '16');
local workload = cdk.var('WORKLOAD', '128k1k');
assert std.member(['128k1k', '8k1k'], workload) : 'q38-decode-nvfp4 runs WORKLOAD=128k1k or 8k1k, got %s' % workload;
local wl = if workload == '8k1k' then { suffix: 'k8', env: ['BENCH_INPUT=8192'] } else { suffix: '', env: [] };
local ov = cdk.var('OV', 'q38-branch');
assert std.length(std.findSubstr(':', ov) + std.findSubstr('+', ov) + std.findSubstr(' ', ov)) == 0 :
       'OV is an overlay name (overlays/overlay-<OV>.tgz) without ":", "+" or spaces, got %s' % ov;
local inputs = '/root/inputs';

// The arm environment of the baseline rows; MNBT = 4 tokens x 26 requests per engine.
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
local arm(name, seqs, extra) =
  std.join(':', [name + wl.suffix, ov, std.toString(seqs), '47167045632', std.join('+', [switches] + extra + wl.env + [run])]);

local presets = {
  '16': { SLICE: '4x4', ARMS: arm('R208', 208, []) },
  '32': { SLICE: '2x4x4', ARMS: arm('N26', 416, ['ARM_BOOT_TIMEOUT=1500']) },
};
assert std.objectHas(presets, chips) : 'q38-decode-nvfp4 runs CHIPS=16 or CHIPS=32, got CHIPS=%s' % chips;

(import 'q38-decode.libsonnet')(presets[chips] {
  OVDIR: inputs + '/overlays',
  MODEL_URL: inputs + '/model/dummy-92L-nvfp4',
  WHEEL_URL: inputs + '/wheels/libtpu-0.0.56.dev20261229-cp312-abi3-manylinux_2_31_x86_64.whl',
  NUMACTL_DEBS: inputs + '/debs',
  TRACE: '0',
  TRACE_ARMS: 'none',
  BOOT_TIMEOUT: '6000',
  TPU_VMODULE: 'tpu_pjrt_client=1',
  GREEDY_ARMS: '',
})
