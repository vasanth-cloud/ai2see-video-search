"""Does event order help? Ranking only, on labelled queries with a before/after clause.

    python scripts/evaluate_order.py --index index

"order ignored" drops the clause, as Checkpoint 3 did.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.encoder import Encoder
from vsearch.index import Index
from vsearch.order import split_order
from vsearch.search import answer, clean

p = argparse.ArgumentParser()
p.add_argument("--index", required=True)
p.add_argument("--labels", default="dev/labels.json")
a = p.parse_args()
index = Index(a.index)
enc = Encoder(index.meta["model"], "text")
groups = {}
for l in json.loads(Path(a.labels).read_text(encoding="utf-8")):
    if not l["video_id"] or not split_order(l["text"])[1]:
        continue
    row = []
    for text in (clean(l["text"]), l["text"]):
        r = answer(index, enc, None, text)
        row.append(r["video_id"] == l["video_id"] and any(s <= r["time_s"] <= e for s, e in l["spans"]))
        row.append(f"{r['video_id']}@{r['time_s']:.0f}")
    groups.setdefault(l.get("split", "official"), []).append((l["id"], row))
print("right moment      order ignored   order used")
for name, rows in groups.items():
    print(f"{name:<18}{sum(r[0] for _, r in rows):>5}/{len(rows):<10}{sum(r[2] for _, r in rows):>5}/{len(rows)}")
    for i, (was, before, now, after) in rows:
        if was != now or not now:
            print(f"    {i}  {before} {'right' if was else 'wrong'} -> {after} {'right' if now else 'wrong'}")
