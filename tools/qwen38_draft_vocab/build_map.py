"""Token-frequency ranking of the Qwen3.8 vocab from benchmark-independent corpora (no agentx data).
Writes counts.npy (int64 [vocab]) + stats. Usage: build_map.py <tokenizer.json> <corpus dir> <out dir>"""
import json, os, sys, collections
import numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1]); D = sys.argv[2]; O = sys.argv[3]
V = tok.get_vocab_size(); counts = np.zeros(300000, dtype=np.int64); stats = collections.Counter()
def feed(name, texts):
    buf = []
    for t in texts:
        if not t: continue
        buf.append(t)
        if len(buf) >= 64: flush(name, buf); buf = []
    if buf: flush(name, buf)
def flush(name, buf):
    for e in tok.encode_batch(buf, add_special_tokens=False):
        a = np.asarray(e.ids, dtype=np.int64); np.add.at(counts, a, 1); stats[name] += len(a)
def chunks(path, size=1 << 16):
    with open(path, encoding="utf-8", errors="ignore") as f:
        while True:
            s = f.read(size)
            if not s: return
            yield s
feed("compass_codebase", chunks(f"{D}/target_codebase.txt"))
feed("compass_literature", chunks(f"{D}/target_literature_english.txt"))
feed("speed_bench_mix_prompts", (json.loads(l).get("prompt", "") for l in open(f"{D}/requests.jsonl")))
for n in ("math_reasoning", "qa", "rag", "summarization", "translation"):
    feed("spec_bench_custom", (json.dumps(json.loads(l), ensure_ascii=False) for l in open(f"{D}/{n}.jsonl")))
t = pq.read_table(f"{D}/mmlupro.parquet").to_pylist()
feed("mmlu_pro", (r["question"] + "\n" + "\n".join(r["options"]) + "\n" + (r.get("cot_content") or "") for r in t))
lb = json.load(open(f"{D}/longbench.json")); cap = int(os.environ.get("LB_CHARS", str(150_000_000))); used = 0
def lbtexts():
    global used
    for r in lb:
        if used >= cap: return
        s = r["question"] + "\n" + r["context"][: 400_000]
        used += len(s)
        for i in range(0, len(s), 1 << 16): yield s[i:i + (1 << 16)]
feed("longbench_v2", lbtexts()); del lb
np.save(f"{O}/counts.npy", counts[:V])
json.dump(dict(stats, total=int(sum(stats.values())), distinct=int((counts > 0).sum()), vocab=V), open(f"{O}/stats.json", "w"), indent=1)
print(dict(stats), "total", sum(stats.values()), "distinct", int((counts > 0).sum()))
