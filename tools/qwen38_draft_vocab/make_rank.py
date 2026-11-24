"""counts.npy -> ranking (added/special tokens first, then count desc, ties by id), top N as gzip <u4."""
import gzip, json, sys
import numpy as np
counts = np.load("counts.npy"); tj = json.load(open(sys.argv[1])); N = int(sys.argv[3])
special = sorted({t["id"] for t in tj.get("added_tokens", [])})
order = np.lexsort((np.arange(len(counts)), -counts))
rank = special + [int(i) for i in order if int(i) not in set(special)]
rank = np.asarray(rank[:N], dtype="<u4")
with gzip.GzipFile(sys.argv[2], "wb", mtime=0) as f: f.write(rank.tobytes())
print("special", len(special), "written", len(rank))
