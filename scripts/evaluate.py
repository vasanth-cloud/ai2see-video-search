"""Compare scoring variants on hand-labelled queries, reusing saved indexes.

    python scripts/evaluate.py index [more_indexes ...] [--detail] [--held-out]

hit@1: is the returned frame inside a labelled span?
AP:    average precision over all frames. Less noisy than hit@1 with this few queries.
Queries marked held_out in the labels were never used to choose settings.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.encoder import Encoder
from vsearch.index import MOVING, TILE, Index
from vsearch.search import clean, frame_scores

VARIANTS = {"whole frame": (), "tiles": (TILE,), "tiles+moving": (TILE, MOVING)}


def average_precision(scores, truth):
    hits = truth[np.argsort(-scores, kind="stable")]
    return float((np.cumsum(hits) / np.arange(1, len(hits) + 1))[hits].mean())


p = argparse.ArgumentParser()
p.add_argument("indexes", nargs="+")
p.add_argument("--labels", default="dev/labels.json")
p.add_argument("--weights", type=float, nargs="+", default=[0.5, 0.75, 1.0])
p.add_argument("--held-out", action="store_true", help="also report the held-out queries")
p.add_argument("--detail", action="store_true")
a = p.parse_args()
# Ranking of single events only: absent and before/after queries belong to evaluate_rejection.py.
labels = [l for l in json.loads(Path(a.labels).read_text(encoding="utf-8"))
          if l["video_id"] and not l.get("split", "").startswith("order")]
groups = {"official": [l["id"][0] == "Q" for l in labels],
          "extra": [l["id"][0] != "Q" and not l.get("held_out") for l in labels]}
if a.held_out:
    groups["held-out"] = [bool(l.get("held_out")) for l in labels]

print(f"{'index':<14}{'crops used':<15}{'weight':<8}" + "".join(f"{g + ' hit@1, AP':<24}" for g in groups))
for folder in a.indexes:
    ix = Index(folder)
    vid = np.array(ix.ids)[ix.video]
    q = Encoder(ix.meta["model"], "text").texts([clean(l["text"]) for l in labels])
    present = set(ix.crops[:, 2])
    for name, kinds in VARIANTS.items():
        if not set(kinds) <= present:
            continue
        for w in a.weights if kinds else (0,):
            hit, ap, rows = [], [], []
            for l, e in zip(labels, q):
                y = (vid == l["video_id"]) & np.any([(ix.times >= s) & (ix.times <= t) for s, t in l["spans"]], axis=0)
                s, _ = frame_scores(ix, e, w, kinds)
                i = int(s.argmax())
                hit.append(bool(y[i]))
                ap.append(average_precision(s, y))
                rows.append(f"    {l['id']} {'ok  ' if y[i] else 'MISS'} {vid[i]} {ix.times[i]:6.2f}s AP {ap[-1]:.2f}  {l['text'][:90]}")
            cells = ""
            for g in groups.values():
                m = np.array(g)
                cells += f"{np.array(hit)[m].sum():>3}/{m.sum():<4}{np.array(ap)[m].mean():<17.3f}"
            print(f"{Path(folder).name:<14}{name:<15}{w:<8}{cells}")
            if a.detail:
                print("\n".join(r for r, l in zip(rows, labels) if a.held_out or not l.get("held_out")))
