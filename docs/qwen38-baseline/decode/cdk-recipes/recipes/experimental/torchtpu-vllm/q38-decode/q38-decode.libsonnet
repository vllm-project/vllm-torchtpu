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

// q38-decode.libsonnet: the base recipe of q38-decode-nvfp4 and q38-decode-fp8, a function of the preset's defaults.
// Every value is cdk.var(KEY, preset default, else the default below), so KEY=VALUE on the command line overrides it.
// q38-decode.sh runs the arms of ARMS in turn on one Exos ghostfish slice (--cluster cdk-tpu-exos; two TP4 engines
// per host) with the harness of docs/qwen38-baseline/decode; host 0 logs one RESULT line per arm, and the job
// outputs hold each arm's logs and bench summary under <arm>/.
//
// Values:
//   ARMS          space-separated arms NAME:OVERLAY:GLOBAL_SEQS:KV_BYTES:ENV; GLOBAL_SEQS counts all engines,
//                 KV_BYTES is per TensorCore, ENV is KEY=VALUE pairs joined by '+'. No single quotes.
//   OVDIR         directory with overlay-<OVERLAY>.tgz (src/vllm_torchtpu, and this harness at docs/native-vllm-decode-20261030).
//   MODEL_URL     model directory for make_prompts.py and the servers; an arm's MODEL_PATH overrides the latter.
//   WHEEL_URL     space-separated wheels installed over the image's.
//   NUMACTL_DEBS  directory with the numactl .deb; empty = no NUMA interleave.
//   GREEDY_ARMS   arms that add a greedy run logging a token-id digest (GREEDY_OUTPUT tokens per request).
//   TRACE         1 = a profiled run after each timed run; the presets set 0.
//   BOOT_TIMEOUT  seconds per server boot; an arm's ARM_BOOT_TIMEOUT overrides it.
//   SLICE         4x4 (4 hosts), 2x4x4 (8 hosts) or 4x4x4 (16 hosts). Also IMAGE, RUNNER_GROUP_ID, TPU_VMODULE.
// Local paths are copied (ship them with --map-dir <dir>:server:/root/inputs); gs:// and https:// URLs are downloaded.

local cdk = import 'cdk.common';

function(defaults={})
  // A value: KEY=VALUE from the job, else the preset's default, else d.
  local v(k, d) = cdk.var(k, std.get(defaults, k, d));
  assert cdk.isTpuExos : 'q38-decode needs --cluster cdk-tpu-exos';

  local exos = import 'cdk.exos';

  // EXOS: ghostfish hosts of 2,2,1 chips; the harness knows 4, 8 and 16 hosts (dp8tp4, dp16tp4, dp32tp4).
  local platform = v('PLATFORM', 'ghostfish');
  local slice = v('SLICE', '2x4x4');
  local topo = exos.resolveTopology(platform, slice);
  assert platform == 'ghostfish' && std.member([4, 8, 16], topo.hosts) && topo.chipsPerHost == 4 :
         'q38-decode needs PLATFORM=ghostfish and a 4-, 8- or 16-host slice (SLICE=4x4, 2x4x4 or 4x4x4), got %s %s'
         % [platform, slice];
  // The slice's 3-D topology (2x2x4 / 2x4x4 / 4x4x4), which the script checks against the host count and reports.
  local sliceTopology = exos.cloudTopology(platform, slice).topology;
  local runnerGroupId = v('RUNNER_GROUP_ID', v('RUNNER_GROUP', ''));

  local image = v('IMAGE', 'us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu-ci/vllm-torchtpu:'
                           + 'f65982e8d4f6747ef262c273d55119efd7a3d71e-v0.34.0');

  // The script's {{ .KEY | default "D" }} template values and their defaults (D as written in q38-decode.sh).
  local templateDefaults = {
    ARMS: '',
    OVDIR: '',
    MODEL_URL: '',
    WHEEL_URL: '',
    REPLAY_URL: '',
    DATA_URL: '',
    TRACE: '1',
    TRACE_S: '2.5',
    TRACE_KEEP: '0',
    TRACE_ARMS: '',
    BOOT_TIMEOUT: '6000',
    NUMACTL_DEBS: '',
    TPU_VMODULE: 'tpu_pjrt_client=1',
    GREEDY_ARMS: '',
    GREEDY_OUTPUT: '128',
  };
  // q38-decode.sh without its leading comment block (license and lint directives): the pod script starts at the
  // first other line.
  local shLines = std.split(importstr 'q38-decode.sh', '\n');
  local bodyStart = [
    i
    for i in std.range(0, std.length(shLines) - 1)
    if shLines[i] != '' && !std.startsWith(shLines[i], '#')
  ][0];
  local script = std.foldl(
    function(s, k) std.strReplace(s, '{{ .%s | default "%s" }}' % [k, templateDefaults[k]], v(k, templateDefaults[k])),
    std.objectFields(templateDefaults),
    std.join('\n', shLines[bodyStart:]),
  );
  assert std.length(std.findSubstr('{{', script)) == 0 : 'q38-decode.sh has a template value this recipe does not substitute';
  assert std.length(std.findSubstr("'", v('ARMS', ''))) == 0 : 'ARMS must not contain single quotes';

  local env = {
    // EXOS: the host index comes from TPU_WORKER_ID (runner-injected); the JobSet job index is checked against it.
    JOBSET_JOB_INDEX: { valueFrom: { fieldRef: { fieldPath: "metadata.labels['jobset.sigs.k8s.io/job-index']" } } },
    NODE_NAME: { valueFrom: { fieldRef: { fieldPath: 'spec.nodeName' } } },
    VLLM_LOGGING_LEVEL: 'INFO',
    HF_HUB_OFFLINE: '1',
    // EXOS: airgapped runners.
    TRANSFORMERS_OFFLINE: '1',
    PYTHONUNBUFFERED: '1',
    TPU_STDERR_LOG_LEVEL: '0',
    TPU_VMODULE: 'tpu_pjrt_client=1',
    // The slice's host count and topology: the script's host list, barriers, layout and chip count follow them.
    Q38_NHOST: std.toString(topo.hosts),
    Q38_SLICE_TOPOLOGY: sliceTopology,
  }
  // EXOS: torch_tpu's slice-builder ports start at TORCH_TPU_BASE_PORT (default 8070, blocked on Exos) -> 29000-29007.
  + exos.sliceBuilderPortEnv();

  // EXOS: exos.tpuJobs = one replicated Job of one pod per host on linked runners (hostNetwork, no TPU / cpu / memory
  // requests, /dev/shm is the runner's tmpfs), with the IPv6 environment and the preamble that builds and preloads
  // /var/tmp/exos_ipv6_preload.so.
  local jobs = exos.tpuJobs(
    name='server',
    containerName='server',
    image=image,
    script=script,
    platform=platform,
    slice=slice,
    runnerGroupId=runnerGroupId,
    extraEnv=env,
    ipv6Preload=true,
  );

  cdk.jobSet(
    'q38-decode-%dh' % topo.hosts,
    jobs=jobs,
    successPolicy=cdk.succeedWhen(['server']),
    failurePolicy=cdk.neverRestart,
    network={ enableDNSHostnames: true },
  )
