"""Draw the chosen frame for every answer, with a zoom on the crop that matched best.

    python scripts/contact_sheet.py --index index --videos videos --queries queries.json \
        --answers answers.json --out contact_sheet.jpg

NOT_FOUND answers have no frame. Pass the file written by `search --details` as --answers to
also see the frame that was rejected.
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.encoder import Encoder
from vsearch.index import Index
from vsearch.search import clean, frame_scores
from vsearch.video import list_videos

p = argparse.ArgumentParser()
for name in ("index", "videos", "queries", "answers", "out"):
    p.add_argument("--" + name, required=True)
a = p.parse_args()

index = Index(a.index)
queries = {q["id"]: q["text"] for q in json.loads(Path(a.queries).read_text(encoding="utf-8-sig"))}
answers = json.loads(Path(a.answers).read_text(encoding="utf-8"))
paths = {v.stem: v for v in list_videos(a.videos)}
enc = Encoder(index.meta["model"], "text")
H, FONT = 360, cv2.FONT_HERSHEY_SIMPLEX

rows = []
for ans in answers:
    rejected = ans["status"] == "NOT_FOUND"
    if "video_id" not in ans:
        head = np.full((62, 1008, 3), 32, np.uint8)
        cv2.putText(head, f"{ans['id']}   NOT_FOUND", (10, 24), FONT, 0.65, (90, 90, 255), 2, cv2.LINE_AA)
        cv2.putText(head, textwrap.shorten(queries[ans["id"]], 105), (10, 50), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(head)
        continue
    # Seek by the returned timestamp, not by index position, so this also checks time_s.
    cap = cv2.VideoCapture(str(paths[ans["video_id"]]))
    cap.set(cv2.CAP_PROP_POS_MSEC, ans["time_s"] * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Cannot read {ans['video_id']} at {ans['time_s']}")
    h, w = frame.shape[:2]
    vid = index.ids.index(ans["video_id"])
    row = np.flatnonzero(index.video == vid)
    row = row[np.abs(index.times[row] - ans["time_s"]).argmin()]
    _, best = frame_scores(index, enc.texts([clean(queries[ans["id"]])])[0])
    x0, y0, x1, y1 = index.crops[best[row], 3:]
    tile = cv2.resize(frame[y0:y1, x0:x1], (H, H))
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 255), 4)
    pics = np.hstack([cv2.resize(frame, (640, H)), np.full((H, 8, 3), 255, np.uint8), tile])
    head = np.full((62, pics.shape[1], 3), 32, np.uint8)
    title = f"{ans['id']}   {ans['video_id']} @ {ans['time_s']:.2f}s   score {ans['score']:.3f}"
    if ans.get("confidence") is not None:
        title += f"   confidence {ans['confidence']:.2f}"
    if rejected:
        title = title.replace(ans["id"], ans["id"] + "   NOT_FOUND, rejected:", 1)
    cv2.putText(head, title, (10, 24), FONT, 0.65, (90, 90, 255) if rejected else (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(head, textwrap.shorten(queries[ans["id"]], 105), (10, 50), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    rows += [head, pics]
width = max(r.shape[1] for r in rows)
rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("wrote", a.out)
