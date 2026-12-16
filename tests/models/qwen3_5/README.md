# Qwen3.5 MoE tests (`tests/models/qwen3_5`)

Unit and kernel tests for `src/vllm_torchtpu/models/qwen3_5/`. Tests for
`experimental/` code go in `experimental/` here. The tests of the settings
parser, the config hook, the validation entries and the other InferenceX
AgentX submission points (`scripts/vllm/benchmark/inferencex/qwen3.5/agentx/`)
run on CPU.

- **Owners**: `@mshrihari3`, `@benliangw`, `@caojx-google`,
  `@kyuyeunk`, `@xuefgu`, `@lxhfirenking`, `@Caslyn`, `@Lumosis`,
  `@patemotter`, `@hmhsu`
- **Tracking issue**:
  [#3210](https://github.com/vllm-project/vllm-torchtpu/issues/3210)
