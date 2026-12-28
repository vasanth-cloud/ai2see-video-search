"""Time repeated search:  python scripts/benchmark.py --index index --queries queries.json --out bench.json

cold  a new process answers one question, from launch to exit (imports, model loading, search)
warm  one process answers the whole list `passes` times after one unmeasured pass

Each question is timed alone and includes text encoding, ranking and verification.
`--code` points at another checkout, so an older version is measured by this same script.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--index", required=True)
p.add_argument("--queries", required=True)
p.add_argument("--out", required=True)
p.add_argument("--passes", type=int, default=3)
p.add_argument("--cold-runs", type=int, default=3)
p.add_argument("--cold-queries", nargs="+", default=["Q01"], help="IDs, each timed in new processes")
p.add_argument("--code", default=str(Path(__file__).resolve().parents[1]))
a = p.parse_args()
sys.path.insert(0, a.code)

import torch

from vsearch.encoder import Encoder
from vsearch.index import Index
from vsearch.search import answer
from vsearch.verify import Verifier

queries = json.loads(Path(a.queries).read_text(encoding="utf-8-sig"))


def stats(ms):
    return {"n": len(ms), "median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
            "max_ms": round(max(ms), 1)}


cold = {}
with tempfile.TemporaryDirectory() as tmp:
    one = Path(tmp) / "q.json"
    for run in range(a.cold_runs * len(a.cold_queries)):
        name = a.cold_queries[run % len(a.cold_queries)]
        one.write_text(json.dumps([q for q in queries if q["id"] == name]), encoding="utf-8")
        t0 = time.perf_counter()
        subprocess.run([sys.executable, str(Path(a.code) / "main.py"), "search", "--index", a.index, "--queries", str(one),
                        "--out", str(Path(tmp) / "a.json")], check=True, stdout=subprocess.DEVNULL)
        cold.setdefault(name, []).append(round((time.perf_counter() - t0) * 1000))

index = Index(a.index)
encoder = Encoder(index.meta["model"], "text")
verifier = Verifier(encoder.device)


def one_pass():
    ms, results = [], []
    for q in queries:
        t0 = time.perf_counter()
        results.append(answer(index, encoder, verifier, q["text"]))
        if encoder.device == "cuda":
            torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000)
    return ms, results


_, reference = one_pass()  # warm-up
passes, same = [], True
for _ in range(a.passes):
    ms, results = one_pass()
    passes.append(ms)
    same &= results == reference
folder = Path(a.index)
out = {
    "device": encoder.device, "threads": torch.get_num_threads(), "cpu_count": os.cpu_count(),
    "queries": len(queries), "frames": len(index.times), "crops": len(index.crops), "vectors": len(index.emb),
    "index_mb": round(sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6, 1),
    "cold_start_ms": cold,
    "warm": stats([m for p in passes for m in p]),
    "warm_by_pass": [stats(p) for p in passes],
    "median_ms_by_query": {q["id"]: round(float(np.median(m)), 1) for q, m in zip(queries, zip(*passes))},
    "every_pass_gave_the_same_answers": bool(same),
}
Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "median_ms_by_query"}, indent=2))
