"""Parallel plans as plain data: onboard check-model reads PLANS with ast.literal_eval
and compares each one with validation/plan_snapshots/<plan>.json."""

PLANS = {'tp16_ep16': {'accelerator': 'tpu7x',
               'topology': '2x2x2',
               'tp': 16,
               'dp': 1,
               'ep': 16,
               'pp': 1,
               'enable_expert_parallel': True,
               'kv_cache_dtype': 'auto',
               'quantization': 'nvfp4',
               'variant': 'default'}}
