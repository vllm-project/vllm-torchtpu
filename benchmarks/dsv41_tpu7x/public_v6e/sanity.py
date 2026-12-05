"""Generation sanity on a decode server: arithmetic, the 50-states answer, speculative acceptance."""
import hashlib
import sys
import time

sys.path.insert(0, "/workspace/vllm-torchtpu/benchmarks/dsv41_tpu7x/scripts/pd")
import pd_gates as G  # noqa: E402

dec = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9400"
t = time.time()
a = [G.chat(dec, "What is 2+2? Answer with just the number.", 8) for _ in range(4)]
print(f"[SANITY] 2+2 x4 -> {a} ({time.time() - t:.1f}s)", flush=True)

m0 = G.scrape_spec_metrics(dec)
t = time.time()
usa = G.chat(dec, "what is usa? how many states it has? list all the states by name", 512)
dt = time.time() - t
m1 = G.scrape_spec_metrics(dec)
d = m1["num_drafts"] - m0["num_drafts"]
acc = m1["num_accepted"] - m0["num_accepted"]
n = sum(s.lower() in usa.lower() for s in G.US_STATES)
sha = hashlib.sha256(usa.encode()).hexdigest()[:12]
print(
    f"[SANITY] USA states={n}/50 chars={len(usa)} sha256={sha} "
    f"time={dt:.1f}s drafts={d:.0f} accepted={acc:.0f} tau={1 + acc / d if d else 0:.3f}",
    flush=True,
)
