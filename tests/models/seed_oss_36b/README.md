# Seed-OSS tests (`tests/models/seed_oss_36b`)

CPU tests for `src/vllm_torchtpu/models/seed_oss_36b/`: the registration over
upstream's Transformers-backend entry, the released checkpoint's tensors
filling every parameter of the full-size model, and every plan in `plans.py`
matching its snapshot.
