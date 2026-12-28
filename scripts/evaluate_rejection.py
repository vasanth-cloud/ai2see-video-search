"""End-to-end accuracy, including NOT_FOUND and event order. Uses the labels in dev/labels.json.

    python scripts/evaluate_rejection.py --index index --split official --detail

Splits: settings were fitted on calibration and order-calibration, and the final order rule was
chosen after seeing order-test and official. test and order-test-2 were opened after the rules were fixed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.encoder import Encoder
from vsearch.index import Index
from vsearch.search import answer
from vsearch.verify import Verifier

p = argparse.ArgumentParser()
p.add_argument("--index", required=True)
p.add_argument("--split", nargs="+", default=["official"], choices=["calibration", "test", "official", "order-calibration", "order-test", "order-test-2"])
p.add_argument("--labels", default="dev/labels.json")
p.add_argument("--min-confidence", type=float, default=0.5)
p.add_argument("--only", nargs="+", help="only these query IDs")
p.add_argument("--detail", action="store_true")
p.add_argument("--full-check", action="store_true", help="never stop checking early")
p.add_argument("--save", help="write every answer to this file")
a = p.parse_args()
index = Index(a.index)
enc = Encoder(index.meta["model"], "text")
verifier = Verifier(enc.device)
saved = {}
labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
print("present kept = real matches still answered; right moment = kept and inside a labelled span")
for split in a.split:
    rows = []
    for l in (l for l in labels if l.get("split", "official") == split and (not a.only or l["id"] in a.only)):
        r = answer(index, enc, verifier, l["text"], full_check=a.full_check)
        saved[l["id"]] = {"status": "FOUND" if r["confidence"] >= a.min_confidence else "NOT_FOUND", **r}
        present = l["video_id"] is not None
        right = present and r["video_id"] == l["video_id"] and any(s <= r["time_s"] <= e for s, e in l["spans"])
        rows.append((present, right, r["confidence"] >= a.min_confidence))
        if a.detail:
            verdict = "FOUND" if rows[-1][2] else "NOT_FOUND"
            good = rows[-1][2] == present and (right or not present)
            print(f"  {l['id']} {'ok   ' if good else 'WRONG'} {verdict:<9} conf {r['confidence']:.2f} {r['confidence_is']} objects {r['objects']} subject {r['subject']} "
                  f"standout {r['standout']:.1f} {r['video_id']}@{r['time_s']:.0f} {'right' if right else 'wrong' if present else 'absent'} | {l['text'][:70]}")
    pres, right, kept = np.array(rows, bool).T
    print(f"{split:<12} baseline: right moment {right.sum()}/{pres.sum()}, absent rejected 0/{(~pres).sum()}"
          f"  ->  with rejection: present kept {(pres & kept).sum()}/{pres.sum()}, right moment {(right & kept).sum()}/{pres.sum()}, "
          f"absent rejected {(~pres & ~kept).sum()}/{(~pres).sum()}", flush=True)
if a.save:
    Path(a.save).write_text(json.dumps(saved, indent=1), encoding="utf-8")
