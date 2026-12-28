"""Compare scoring variants on hand-labelled queries, reusing saved indexes.

    python scripts/evaluate.py index [more_indexes ...] [--detail]

hit@1: is the returned frame inside a labelled span?
AP:    average precision over all frames. Less noisy than hit@1 with this few queries.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.encoder import Encoder
from vsearch.index import Index
from vsearch.search import clean, frame_scores


def average_precision(scores, truth):
    hits = truth[np.argsort(-scores, kind="stable")]
    return float((np.cumsum(hits) / np.arange(1, len(hits) + 1))[hits].mean())


p = argparse.ArgumentParser()
p.add_argument("indexes", nargs="+")
p.add_argument("--labels", default="dev/labels.json")
p.add_argument("--detail", action="store_true")
a = p.parse_args()
labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))

print(f"{'index':<20}{'text':<10}{'scoring':<14}{'hit@1':>7}{'mean AP':>9}")
for folder in a.indexes:
    ix = Index(folder)
    enc = Encoder(ix.meta["model"], "text")
    vid = np.array(ix.ids)[ix.video]
    truth = [(vid == l["video_id"]) & np.any([(ix.times >= s) & (ix.times <= e) for s, e in l["spans"]], axis=0)
             for l in labels]
    for tname, fn in {"raw": lambda t: t, "cleaned": clean}.items():
        q = enc.texts([fn(l["text"]) for l in labels])
        for w in (0, 0.25, 0.5, 0.75, 1) if ix.emb.shape[1] > 1 else (0,):
            hit, ap, rows = [], [], []
            for l, e, y in zip(labels, q, truth):
                s, _ = frame_scores(ix.emb, e, w)
                i = int(s.argmax())
                hit.append(bool(y[i]))
                ap.append(average_precision(s, y))
                rows.append(f"    {l['id']} {'ok  ' if y[i] else 'MISS'} {vid[i]} {ix.times[i]:6.2f}s AP {ap[-1]:.2f}  {l['text']}")
            print(f"{folder:<20}{tname:<10}{'tile_w=' + str(w):<14}{sum(hit):>4}/{len(hit)}{np.mean(ap):>9.3f}")
            if a.detail:
                print("\n".join(rows))
