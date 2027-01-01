// q38pb-prefill.libsonnet: the q38pb-prefill recipe (derived from an Exos Case 4 recipe) as a function of the values a
// preset fixes: q38pb-prefill.exos.jsonnet fixes none, q38-prefill-nvfp4.exos.jsonnet and q38-prefill-fp8.exos.jsonnet
// fix the measured configurations. Qwen3.8 92-layer dummy-weight PREFILL runs of vllm-torchtpu on one Exos tpu7x
// slice, NVFP4 and FP8 checkpoints. One vLLM engine spans the slice (mp backend, --nnodes = hosts); the ARMS run one
// after another. STACK picks the image and the overlay name:
//   b78  (default) b78ca1156 (main c67527fd8 + the fused EP MoE v2 commits) overlay src-q38pb-*.tgz on the
//        c67527fd8 CI image (vLLM 0.33.0, jax 0.11.2), gate list tools/expected_ovdiff.txt;
//   main a tree on origin/main 33c2fc151 or later (yinlin/q38-max-baseline) overlay src-q38pf-*.tgz on the
//        33c2fc151 CI image (vLLM 0.34.0, jax 0.12.0), gate list tools/expected_ovdiff.main.txt
//        (make_mapdir.sh writes both the list and the overlay, with tools/mk_expected_ovdiff.sh).
// IMAGE / IMAGE_SRC_COMMIT override the stack's image and its source commit (the image tag must hold the commit).
// Workloads per arm (prefill only, output length 1, prefix caching on, token-id client):
//   W2 = Part 2 Case 4 of the PCP16xTP2 vs PP4xPCP8 report: eight 122,880-token prefixes warmed, then pure prefix
//        hits with 8,192 new tokens (8-request warm pass at c8 before each cell; gate hit share 1.0000);
//   W1 = Part 2 Case 2: fresh unique 8,192-token prompts (one 16-prompt warm pass at c16, then fresh prompts per
//        cell; gate hit share < 0.01).
// Steady window = completions K+1..N-K, K = max(10, c), 8,192 counted tokens per request (tools/steady_cell.py).
//
// Slice: PLATFORM=ghostfish, SLICE=4x4 (2x2x4, 4 hosts, 16 chips, default) or SLICE=2x4x4 (8 hosts, 32 chips).
// An arm is LAYOUT[@LABEL][@KEY=VALUE...] (tools/q38pb_plan.py validates every arm on every host before any boot):
//   layouts (PP PCP TP, default MNBT / KV blocks, hosts): pp4pcp8 4 8 1 32768/2048 4h, pcp16tp2 1 16 2 65536/1024 4h,
//   pp8pcp8 8 8 1 32768/2048 8h, pp4pcp16 4 16 1 65536/2048 8h, pcp16tp4 1 16 4 65536/2048 8h,
//   pcp32tp2 1 32 2 65536/1536 8h, pp2pcp32 2 32 1 65536/2048 8h;
//   pp2pcp16 2 16 1 65536/2048 4h;
//   keys: MOE=v2|adaptive|gmm, FLAGS=gxd|doc, SCOFF=1, XFLAGS=--a=1,--b=2, MODEL=<model dir>, LAYERS=<n>, W=w2,w1,
//   CONCS=16,64, KV=, MNBT=, MAXSEQS=, ATTN=default|base|kv2|auto (all but default need STACK=main; default leaves
//   the PCP attention switches to the overlay; kv2 / base run their cells only if the history kernel logs the block
//   they set), NODE_ORDER=0,2,1,3,...|auto (the worker of each node rank, worker 0 first; default the worker order;
//   auto = placement.py's suggestion over an earlier arm's chip placement, which must decode into one 2x2x1 box per
//   worker; an auto arm without one, the job's first arm included, boots in worker order and its own placement
//   decides, below), PROFILE=prefill (STACK=main: the overlay's qwen3.8-2.4t-prefill model plan profile arms fused
//   EP v2 instead of the MoE env preset; PCP stages at TP1; PROFILE_GATE) with
//   PROFILE_OFF=feature,... (its off list), ACFG=key:value,... (keys added to the servers' --additional-config,
//   e.g. ACFG=tpu_pcp_attn_kv_pages:4, which runs the arm's cells only if the history kernel logs that block; the
//   overlay must name each key); any other KEY=VALUE is server environment (TPU_PCP_ATTN_DENSE_STATE on runs the
//   arm's cells only if every history kernel keeps the lane-dense sum, kernel name suffix _dl).
//   Arm names (LAYOUT or LAYOUT-LABEL) are unique; an FP8 checkpoint needs SLICE=2x4x4 (its experts do not fit 16
//   chips) unless LAYERS <= 46. On STACK=main a pipeline arm also needs the overlay's admission fix installed
//   (ADMIT_GATE) and PP x PCP arms need the overlay's stage gate (the planner refuses them on plain main).
// Node order check at boot: once every host has logged its chips (libtpu's "current host id", about a minute into the
// boot), host 0 checks the arm's pipeline stages of several hosts under its node order. A stage that is not a chip box
// hangs in its first backbone run after the compile (an FP8 job's first arm waited out BOOT_TIMEOUT), so: an arm
// without NODE_ORDER or with NODE_ORDER=auto restarts once in placement.py's suggested order (ARM_REORDER; every host
// reads it from host 0's phase server); an explicit NODE_ORDER, or a restart whose stages are still not boxes, ends the
// arm at once (ARM_PLACEMENT_FAIL with the PLACEMENT lines) and the next arm runs. An auto arm that booted in worker
// order (no earlier map) also restarts once when placement.py's order gives better boxes (2x2x2 cubes, not 2x4x1
// planes), as an earlier map would have given it; if its placement does not decode it is skipped (ARM_SKIPPED, and
// later auto arms with stages of several hosts before they boot) unless AUTO_ORDER_FALLBACK=1. PLACEMENT_CHECK logs a
// passing (or undecodable) check; stages of one host (pp8pcp8 on 8 hosts, pp4pcp8 on 4) are boxes in any order: not
// checked, and an auto arm with such stages keeps the worker order when no earlier map decodes.
// RESULT lines carry stack=, node_order= (the order the cells ran on), stages= (each stage's chip box from the logged
// placement, or unknown), attn=<ATTN>:<block the history kernel ran> and admit=on|off|na besides the arm, workload,
// model and layout.
//
// Inputs (Exos runners cannot read private buckets; make_mapdir.sh builds the directory):
//   --map-dir <dir>:server:/root/inputs with
//   OVERLAY    source tarball (src/) that replaces the image's tree
//   WHEELS     space-separated wheels installed over the image (torch_tpu and libtpu nightlies)
//   MODELS     space-separated tarballs of dummy model directories (config + tokenizer), <dir>.tgz holding <dir>/;
//              the first is the default arm model and the client tokenizer
//   TOOLS      directory with the tools (gen_case4.py, gen_w1.py, ids_client.py, steady_cell.py, ...)
// Other values: ARMS, WORKLOADS, CONCS, NMULT / NMIN (timed requests per concurrency c = max(NMIN, NMULT * c), rounded
// up to a multiple of 8), MAXSEQS (--max-num-seqs of arms without MAXSEQS=), SEED, BOOT_TIMEOUT (per-arm boot budget
// in seconds, shared by an arm's boot and its restart; also vLLM's VLLM_ENGINE_READY_TIMEOUT_S), TPU_VMODULE, CLIENT,
// PROF*, EXPECT_* (version gates; vLLM / jax default to the stack's image), SC_OFFLOAD, AUTO_ORDER_FALLBACK (a
// NODE_ORDER=auto arm with stages of several hosts and no earlier placement that decodes boots in worker order; when
// its own placement does not decode either, 0 skips it (ARM_SKIPPED, and later such auto arms before they boot) and 1
// keeps it running in worker order).

local cdk = import 'cdk.common';
local exos = import 'cdk.exos';
// The cdk-recipes library this recipe needs (checkouts from 2026-12-17 or later): cdk.common's cluster (from
// --cluster) and cdk.exos's slice helpers. Older checkouts lack them (their isTpuExos reads the profile instead).
local libMissing = [f for f in ['cluster'] if !std.objectHasAll(cdk, f)]
                   + [f for f in ['tpuJobs', 'resolveTopology', 'cloudTopology', 'sliceBuilderPortEnv']
                      if !std.objectHasAll(exos, f)];

// preset: the values a preset recipe fixes (q38-prefill-nvfp4.exos.jsonnet, q38-prefill-fp8.exos.jsonnet). A job may
// repeat a fixed value but not change it, so the preset's job runs the measured configuration. recipe: the recipe name
// in messages.
function(preset={}, recipe='q38pb-prefill')
assert libMissing == [] :
  '%s needs a cloud-devkit-recipes checkout from 2026-12-17 or later; the recipes/lib of this one lacks %s' % [
    recipe, std.join(', ', libMissing)];
assert cdk.isTpuExos : '%s needs --cluster cdk-tpu-exos' % recipe;
local notGiven = '<not given>';
local var(k, d) =
  if std.objectHas(preset, k) then
    local given = cdk.var(k, notGiven);
    assert given == notGiven || given == preset[k] :
      '%s fixes %s=%s, got %s=%s (leave it out, or use q38pb-prefill)' % [recipe, k, preset[k], k, given];
    preset[k]
  else cdk.var(k, d);

// EXOS: ghostfish SLICE=4x4 = 2x2x4 (4 hosts of 2,2,1 chips); SLICE=2x4x4 = 8 hosts (host bounds 1,2,4).
local platform = var('PLATFORM', 'ghostfish');
local slice = var('SLICE', '4x4');
local topo = exos.resolveTopology(platform, slice);
assert platform == 'ghostfish' && std.member(['4x4', '2x4x4'], slice) && std.member([4, 8], topo.hosts) && topo.chipsPerHost == 4 :
  'q38pb-prefill needs PLATFORM=ghostfish and SLICE=4x4 (4 hosts) or SLICE=2x4x4 (8 hosts), got %s %s' % [platform, slice];
// The slice's 3-D topology (2x2x4 / 2x4x4), which the script checks against the host count.
local sliceTopology = exos.cloudTopology(platform, slice).topology;
local runnerGroupId = var('RUNNER_GROUP_ID', var('RUNNER_GROUP', ''));

// Per stack: the CI image of the overlay's base commit, that commit, the image's vLLM / jax, the overlay name prefix.
//   b78: vLLM 0.33.0 / jax 0.11.2 / torch 2.13.0 image of c67527fd8 (b78ca1156's base; a -v0.34.0 image cannot run it).
//   main: vLLM 0.34.0 / jax 0.12.0 / torch 2.13.0 image of origin/main 33c2fc151 (the frontier branch's base).
local ciImage = 'us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu-ci/vllm-torchtpu:';
local stacks = {
  b78: { IMAGE_SRC_COMMIT: 'c67527fd8a74dd3f00ff52aec49163d15247badc', suffix: '-v0.33.0', EXPECT_VLLM: '0.33.0',
         EXPECT_JAX: '0.11.2', overlayPrefix: 'src-q38pb-' },
  main: { IMAGE_SRC_COMMIT: '33c2fc1513ebc06d4734fcb8106272583f70652c', suffix: '-v0.34.0', EXPECT_VLLM: '0.34.0',
          EXPECT_JAX: '0.12.0', overlayPrefix: 'src-q38pf-' },
};
local stack = var('STACK', 'b78');
assert std.objectHas(stacks, stack) : 'STACK must be b78 or main, got %s' % stack;
local sd = stacks[stack];

local templateDefaults = {
  STACK: 'b78',
  IMAGE_SRC_COMMIT: '',
  ARMS: 'pp4pcp8 pcp16tp2',
  OVERLAY: '',
  WHEELS: '',
  MODELS: '',
  TOOLS: '',
  WORKLOADS: 'w2 w1',
  CONCS: '1 2 4 8 16 32 64',
  NMULT: '16',
  NMIN: '64',
  MAXSEQS: '64',
  SEED: '4242',
  BOOT_TIMEOUT: '5400',
  TPU_VMODULE: 'tpu_pjrt_client=1,fa4=1',
  CLIENT: 'ids',
  PROF: '0',
  PROF_CONC: '16',
  PROF_N: '96',
  PROF_DELAY: '15',
  PROF_S: '5',
  EXPECT_VLLM: '',
  EXPECT_JAX: '',
  EXPECT_TORCH_TPU: '0.3.0.dev20261231200816',
  EXPECT_LIBTPU: '0.0.56.dev20261231',
  SC_OFFLOAD: '67108864',
  AUTO_ORDER_FALLBACK: '0',
};
// An empty stack-dependent value takes the stack's default.
local value(k) = local v = var(k, templateDefaults[k]); if v == '' && std.objectHas(sd, k) then sd[k] else v;
local image = var('IMAGE', ciImage + value('IMAGE_SRC_COMMIT') + sd.suffix);
assert std.length(std.findSubstr(value('IMAGE_SRC_COMMIT'), image)) > 0 :
  'IMAGE %s does not name IMAGE_SRC_COMMIT %s (the overlay gate compares against that commit)' % [image, value('IMAGE_SRC_COMMIT')];
// The overlay must be the stack's (src-q38pb-* for b78, src-q38pf-* for main).
local overlayParts = std.split(value('OVERLAY'), '/');
assert value('OVERLAY') == '' || std.startsWith(overlayParts[std.length(overlayParts) - 1], sd.overlayPrefix) :
  'STACK=%s needs an overlay named %s*.tgz, got %s' % [stack, sd.overlayPrefix, value('OVERLAY')];
local script = std.foldl(
  function(s, k) std.strReplace(s, '{{ .%s | default "%s" }}' % [k, templateDefaults[k]], value(k)),
  std.objectFields(templateDefaults),
  importstr 'q38pb-prefill.exos.sh',
);
assert std.length(std.findSubstr('{{', script)) == 0 : 'q38pb-prefill.exos.sh has a template value this recipe does not substitute';
assert std.length(std.findSubstr("'", std.join('', [value(k) for k in std.objectFields(templateDefaults)]))) == 0 :
  'template values must not contain single quotes';
// The wheels must carry the versions the script's VERSIONS gate expects (it fails the job otherwise).
assert value('WHEELS') == '' || (
  std.length(std.findSubstr('torch_tpu-%s-' % value('EXPECT_TORCH_TPU'), value('WHEELS'))) == 1 &&
  std.length(std.findSubstr('libtpu-%s-' % value('EXPECT_LIBTPU'), value('WHEELS'))) == 1
) : 'WHEELS must hold torch_tpu-%s-*.whl and libtpu-%s-*.whl (or set EXPECT_TORCH_TPU / EXPECT_LIBTPU)' % [value('EXPECT_TORCH_TPU'), value('EXPECT_LIBTPU')];
// Every arm's layout must exist and fit this slice (same table as tools/q38pb_plan.py LAYOUTS): checked here so a
// wrong slice fails at job creation, not after the queue.
local layoutHosts = { pp4pcp8: 4, pcp16tp2: 4, pp2pcp16: 4, pp8pcp8: 8, pp4pcp16: 8, pcp16tp4: 8, pcp32tp2: 8, pp2pcp32: 8 };
local armSpecs = [a for a in std.split(value('ARMS'), ' ') if a != ''];
local armLayouts = [std.split(a, '@')[0] for a in armSpecs];
assert std.length(armLayouts) > 0 : 'ARMS is empty';
assert std.length([l for l in armLayouts if !(std.objectHas(layoutHosts, l) && layoutHosts[l] == topo.hosts)]) == 0 :
  'every ARMS layout must be one of %s with %d hosts for SLICE=%s, got %s' % [
    std.join(' ', [l for l in std.objectFields(layoutHosts) if layoutHosts[l] == topo.hosts]), topo.hosts, slice,
    std.join(' ', armLayouts)];
// Arm names (LAYOUT or LAYOUT-LABEL) must be unique, as tools/q38pb_plan.py requires.
local armName(a) = local f = std.split(a, '@');
  f[0] + (if std.length(f) > 1 && f[1] != '' && std.length(std.findSubstr('=', f[1])) == 0 then '-' + f[1] else '');
local armNames = [armName(a) for a in armSpecs];
assert std.length(std.set(armNames)) == std.length(armNames) :
  'arm names must be unique (label a repeat: LAYOUT@LABEL), got %s' % std.join(' ', armNames);
// Every MODEL= must name one of the MODELS tarballs (<dir>.tgz holds <dir>/, which the script checks): a model the
// job does not carry (e.g. the FP8 checkpoint, which launch.sh leaves out of 16-chip jobs) fails here.
local stripSuffix(s, suf) = if std.endsWith(s, suf) then std.substr(s, 0, std.length(s) - std.length(suf)) else s;
local modelNames = [
  local parts = std.split(t, '/'); stripSuffix(stripSuffix(parts[std.length(parts) - 1], '.tgz'), '.tar.gz')
  for t in std.split(value('MODELS'), ' ') if t != ''
];
local armModels = [std.substr(f, 6, std.length(f) - 6) for a in armSpecs for f in std.split(a, '@') if std.startsWith(f, 'MODEL=')];
assert value('MODELS') == '' || std.length([m for m in armModels if !std.member(modelNames, m)]) == 0 :
  'every MODEL= must be one of the MODELS tarballs (%s), got %s' % [std.join(' ', modelNames), std.join(' ', armModels)];
// ATTN=base|kv2|auto needs the frontier branch's PCP attention switches (STACK=main); NODE_ORDER is auto or a permutation
// of the slice's workers starting with worker 0 (tools/q38pb_plan.py checks both again on every host).
local armValues(key) = [std.substr(f, std.length(key) + 1, std.length(f) - std.length(key) - 1)
                        for a in armSpecs for f in std.split(a, '@') if std.startsWith(f, key + '=')];
assert stack == 'main' || std.length([v for v in armValues('ATTN') if v != 'default']) == 0 :
  'ATTN=%s needs STACK=main' % std.join(',', armValues('ATTN'));
assert stack == 'main' || std.length(armValues('PROFILE')) == 0 :
  'PROFILE=%s needs STACK=main' % std.join(',', armValues('PROFILE'));
local workerList = std.join(',', [std.toString(i) for i in std.range(0, topo.hosts - 1)]);
local isOrder(v) = v == 'auto' || (
  std.length(std.findSubstr(',', v)) == topo.hosts - 1 && std.split(v, ',')[0] == '0' &&
  std.join(',', std.sort(std.split(v, ','), function(t) std.parseInt(t))) == workerList);
assert std.length([v for v in armValues('NODE_ORDER') if !isOrder(v)]) == 0 :
  'NODE_ORDER must be auto or a permutation of %s starting with 0, got %s' % [workerList, std.join(' ', armValues('NODE_ORDER'))];
assert std.member(['0', '1'], value('AUTO_ORDER_FALLBACK')) : 'AUTO_ORDER_FALLBACK must be 0 or 1';

local env = {
  JOBSET_JOB_INDEX: { valueFrom: { fieldRef: { fieldPath: "metadata.labels['jobset.sigs.k8s.io/job-index']" } } },
  NODE_NAME: { valueFrom: { fieldRef: { fieldPath: 'spec.nodeName' } } },
  HF_HUB_OFFLINE: '1',
  // EXOS: airgapped runners.
  TRANSFORMERS_OFFLINE: '1',
  PYTHONUNBUFFERED: '1',
  TPU_STDERR_LOG_LEVEL: '0',
  TPU_VMODULE: value('TPU_VMODULE'),
  // The slice's host count and topology: the script's host list, layout check and --nnodes follow them.
  Q38PB_NHOST: std.toString(topo.hosts),
  Q38PB_SLICE_TOPOLOGY: sliceTopology,
  Q38PB_IMAGE: image,
}
// EXOS: torch_tpu's slice-builder ports start at TORCH_TPU_BASE_PORT (default 8070, blocked on Exos) -> 29000-29007.
+ exos.sliceBuilderPortEnv();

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
  'q38pb-prefill-%dh' % topo.hosts,
  jobs=jobs,
  successPolicy=cdk.succeedWhen(['server']),
  failurePolicy=cdk.neverRestart,
  network={ enableDNSHostnames: true },
)
// No Kueue queue/priority labels here: cdk job create adds them.
