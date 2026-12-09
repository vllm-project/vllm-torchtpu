"""Parallel plans as plain data: onboard check-model reads PLANS with ast.literal_eval
and compares each one with validation/plan_snapshots/<plan>.json."""

PLANS = {'tp8_ep8': {'accelerator': 'tpu7x',
             'topology': '2x2x1',
             'tp': 8,
             'dp': 1,
             'ep': 8,
             'pp': 1,
             'enable_expert_parallel': True,
             'kv_cache_dtype': 'auto',
             'quantization': 'modelopt',
             'variant': 'default'}}
